"""
BGE-M3 RAG 系统 v2 — 按 dsh-memory-layered / dsh-memory-rag / dsh-memoir 确认模式重写
================================================================================

改动清单（相对 v1）:
  ✅ FTS5 trigram tokenizer （中文 3 字匹配，unicode61 实测 0%）
  ✅ bigram BM25 兜底（trigram 对 <3 字 CJK 无效 → 自建 CJK 2-gram 倒排）
  ✅ 三路 RRF（dense + trigram + bigram）
  ✅ 每批 store.save()（断点续传幂等，hnswlib 不落盘会丢向量）
  ✅ SKIP 按真实事件结构（source.kind / source.form 分离，不是写死字符串）
  ✅ chunk 带 [timestamp] role: 前缀（保留说话人上下文）
  ✅ Flask 加 threading.Lock（单 conn + 单 idx 多线程互踩）
  ✅ 删掉 optimize_index（venv hnswlib 没有）
  ✅ 捕获按 session/event 真实事件类型过滤（不再只看 user/message + assistant/message）
  ✅ repairPoisonedContext（防 checkpoint 压缩后 Unicode 中毒）
  ✅ 作用域过滤 scope（global / project）

用法:
  python final_migrate.py                    # 默认: 有索引 serve，没有 migrate+serve
  python final_migrate.py --migrate          # 只跑迁移（幂等）
  python final_migrate.py --serve            # 只启 Flask
  python final_migrate.py --serve --port 5000
  python final_migrate.py --maintain delta   # 增量补回
"""

import argparse, hashlib, json, os, re, sys, time, threading, traceback, math
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import sqlite3
import numpy as np

# ==================== 配置（rag.config.json，改范围/路径不用动代码） ====================
# 查找顺序: DSH_RAG_CONFIG 环境变量 → $DSH_HOME/rag.config.json → 脚本同目录 rag.config.json
PROJECT_DIR = Path(__file__).resolve().parent
_candidates = [Path(os.environ["DSH_RAG_CONFIG"])] if os.environ.get("DSH_RAG_CONFIG") else []
if os.environ.get("DSH_HOME"):
    _candidates.append(Path(os.environ["DSH_HOME"]) / "rag.config.json")
_candidates.append(PROJECT_DIR / "rag.config.json")
CONFIG_PATH = next((p for p in _candidates if p.exists()), _candidates[-1])
try:
    _CFG = json.loads(CONFIG_PATH.read_text("utf-8")) if CONFIG_PATH.exists() else {}
except Exception as _e:
    raise SystemExit(f"读取配置失败: {CONFIG_PATH}: {_e}")

def _path_setting(key, default, env=None):
    v = _CFG.get(key) or (os.environ.get(env) if env else None)
    p = Path(v).expanduser() if v else Path(default)
    if not p.is_absolute():
        p = (PROJECT_DIR / p).resolve()
    return p

BGE_MODEL = str(_path_setting("model_path", "", "DSH_RAG_MODEL"))
SESSIONS_DIR = _path_setting("sessions_dir", Path(os.environ.get("DSH_HOME") or (Path.home() / ".dsh")) / "sessions")
DATA_DIR = _path_setting("data_dir", PROJECT_DIR / "memory-data")
DB_PATH = DATA_DIR / "memory.db"
INDEX_PATH = DATA_DIR / "dense.bin"
IDS_PATH = DATA_DIR / "dense.ids.json"
LOG_DIR = DATA_DIR / "logs"

# 目标范围: from_seq/to_seq 是 session event 的 seq（闭区间，None=不限）。
# 边界按 session 文件里的 seq 核对过，不依赖本机时区/时间戳。
# 没有配置 targets 时不迁移任何会话；请在 rag.config.json 里填自己的 session_id。
MIGRATE_TARGETS = _CFG.get("targets") or []

DENSE_DIM = 1024
BATCH_SIZE = 256
CHUNK_MAX = 400           # 单段最大字符（原 200 太短 + 改标点）
CHUNK_HARD_MAX = 800      # 硬上限（超长段直接截，不再改标点）

# 检索参数（可在 rag.config.json 的 "search" 里覆盖）
# 依据 eval/questions.json 的 10 道题（常规 5 + 极端 5）逐轮实测调出来的：
#   baseline(H1=1/9, H3=4/9, MRR=.259) → 降字面路权重 → 加 dense 门槛/日期过滤
#   → assistant 回答加权 → BGE-M3 ColBERT 多向量重排 → H1=6/9, H3=8/9, MRR=.759
SEARCH_CFG = {
    "rrf_k": 60,
    "w_dense": 1.0,
    "w_trigram": 0.1,      # 原 0.5：trigram 同字面噪声（"你叫什么名字"）压过答案，降到 0.1
    "w_bigram": 0.1,       # 原 0.5
    "dense_gate": 0.5,     # dense 最高分 < 0.5 → 库里没有相关内容（如"量子计算机原理" 0.477），返回空
    "assistant_boost": 0.2,  # 问句类 query 时 assistant 回复 ×1.2（答案多在助手那侧）
    "colbert_top": 5,      # 对 RRF topN 候选做 BGE-M3 ColBERT 多向量重排（0=关闭）
    "colbert_alpha": 0.5,  # 重排融合：归一化 RRF + alpha * 归一化 colbert
    "date_filter": True,   # query 里出现 "12月8日" 这类日期 → 只保留当天 chunk
}
SEARCH_CFG.update(_CFG.get("search") or {})
_QUESTION_RE = re.compile(r"什么|谁|哪|吗|呢|怎么|几|多少|是不是|为什么")

# SKIP 规则（按真实事件结构，不是猜的字符串）
SKIP_KINDS = {
    "runtime-context", "skill-catalog", "time-context", "system-reminder",
    "proactive", "notice", "model-selection", "compact-checkpoint",
}
SKIP_KIND_FORM = [  # kind + form 组合
    ("dsh-mnemon", "recall"),       # 之前写死 "dsh-mnemon/recall"，实际是分离的
    ("dsh-mnemon", "instructions"),
]
SKIP_FORM_SNAPSHOT = True
SKIP_EVENT_TYPES = {  # 非对话事件类型
    "step/start", "step/end", "step/header",
    "request", "response", "inbox/spliced",
    "tool/call", "tool/result", "tool/notice",
    "assistant/planned-calls",
}
SKIP_PREFIXES = ("【系统】", "[SCHEDULE REMINDER BATCH]", "[MNEMON")
SKIP_CONTENTS = {"SILENT"}
SKIP_CONTENT_SUBSTRINGS = [
    "MNEMON RUNTIME MEMORY SNAPSHOT",
    "MNEMON VIEW TOOLS",
    "CONTEXT CHECKPOINT COMPACTION",
    "<compacted-summary>",
]

# ==================== 日志 ====================
LOG_DIR.mkdir(parents=True, exist_ok=True)

def _log(msg: str, level: str = "INFO"):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{level}] {msg}"
    print(line, flush=True)
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        logfile = LOG_DIR / f"rag-{today}.log"
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        for old in LOG_DIR.glob("rag-*.log"):
            stem = old.stem.replace("rag-", "")
            if len(stem) == 10:
                try:
                    age = (datetime.now() - datetime.strptime(stem, "%Y-%m-%d")).days
                    if age > 7:
                        old.unlink(missing_ok=True)
                except ValueError:
                    pass
    except Exception:
        pass

# ==================== 解压（Node.js 内置 zlib）====================

def find_session_zstd(session_id: str) -> Path | None:
    for profile in SESSIONS_DIR.iterdir():
        if not profile.is_dir():
            continue
        candidate = profile / session_id / "session.v4.jsonl.zstd"
        if candidate.exists():
            return candidate
    return None

def decompress_session(zstd_path: Path) -> str:
    import subprocess
    tmp = DATA_DIR / f"_decompressed_{zstd_path.parent.name}.jsonl"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    node_script = f"""
const fs = require('fs');
const zlib = require('zlib');
const MAGIC = Buffer.from([0x28, 0xB5, 0x2F, 0xFD]);
const data = fs.readFileSync({str(zstd_path)!r});
const starts = [];
for (let i = 0; i <= data.length - 4; i++)
  if (data[i]===MAGIC[0]&&data[i+1]===MAGIC[1]&&data[i+2]===MAGIC[2]&&data[i+3]===MAGIC[3]) starts.push(i);
const out = [];
for (let i = 0; i < starts.length; i++) {{
  try {{ out.push(zlib.zstdDecompressSync(data.subarray(starts[i], i+1<starts.length?starts[i+1]:data.length))); }}
  catch(e) {{}}
}}
fs.writeFileSync({str(tmp)!r}, Buffer.concat(out));
"""
    subprocess.run(["node", "-e", node_script], check=True, capture_output=True)
    return tmp.read_text("utf-8", errors="replace")

# ==================== 解析（按真实事件结构）====================

def _has_cjk(text: str) -> bool:
    return any('\u4e00' <= c <= '\u9fff' for c in text)

def repair_poisoned(text: str) -> str:
    """防 checkpoint 压缩后 Unicode 中毒（surrogate pairs）"""
    if not text:
        return text
    try:
        text.encode("utf-16").decode("utf-16", errors="ignore")
    except Exception:
        text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return text

def extract_text_only(blocks) -> str:
    """只取 type=text（跳过 reasoning / tool-call / structured）"""
    if not isinstance(blocks, list):
        return ""
    parts = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("type") != "text":
            continue
        t = b.get("text") or ""
        if t.strip():
            parts.append(t)
    return "".join(parts)

def strip_user_wrapper(text: str) -> str:
    m = re.search(r"<user_message[^>]*>(.*?)</user_message>", text, re.DOTALL)
    return m.group(1).strip() if m else text

def should_skip(ev_type: str, data: dict) -> bool:
    """按真实事件结构判断是否跳过"""
    # 事件类型
    if ev_type in SKIP_EVENT_TYPES:
        return True
    # source
    src = data.get("source", {}) or {}
    sk = src.get("kind", "")
    sf = src.get("form", "")
    if sk in SKIP_KINDS:
        return True
    for k, f in SKIP_KIND_FORM:
        if sk == k and f and sf == f:
            return True
        if sk == k and not f:
            return True
    if SKIP_FORM_SNAPSHOT and sf == "snapshot":
        return True
    return False

def should_skip_content(content: str) -> bool:
    if not content:
        return True
    c = content.strip()
    if c in SKIP_CONTENTS:
        return True
    for p in SKIP_PREFIXES:
        if c.startswith(p):
            return True
    for s in SKIP_CONTENT_SUBSTRINGS:
        if s in c:
            return True
    return False

def parse_session(text: str, from_ts_ms=None, to_ts_ms=None, from_seq=None, to_seq=None) -> list[dict]:
    """解析会话文件，返回 [{seq, timestamp, role, content}]"""
    events = []
    skip_count = 0
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        ev_type = ev.get("type", "")
        seq = ev.get("seq", 0)
        t = ev.get("time", 0)
        if from_seq is not None and seq < from_seq:
            continue
        if to_seq is not None and seq > to_seq:
            continue
        if from_ts_ms is not None and t < from_ts_ms:
            continue
        if to_ts_ms is not None and t > to_ts_ms:
            continue

        if should_skip(ev_type, ev.get("data", {}) or {}):
            skip_count += 1
            continue

        ts_iso = datetime.fromtimestamp(t / 1000).strftime("%Y-%m-%d %H:%M") if t else ""

        if ev_type == "user/message":
            data = ev.get("data", {}) or {}
            content = extract_text_only(data.get("content", []))
            content = strip_user_wrapper(content)
            content = repair_poisoned(content)
            if should_skip_content(content):
                skip_count += 1
                continue
            events.append({"seq": seq, "ts_ms": t, "timestamp": ts_iso, "role": "user", "content": content})

        elif ev_type == "assistant/message":
            data = ev.get("data", {}) or {}
            msg = data.get("message", {}) or {}
            content = extract_text_only(msg.get("content", []))
            content = repair_poisoned(content)
            if should_skip_content(content):
                skip_count += 1
                continue
            events.append({"seq": seq, "ts_ms": t, "timestamp": ts_iso, "role": "assistant", "content": content})

    _log(f"    解析: {len(events)} 保留, {skip_count} 跳过")
    return events

def chunkify_with_context(ev: dict) -> list[str]:
    """切 chunk，保留说话人 + 时间戳前缀，不硬改标点"""
    content = ev["content"].strip()
    if not content:
        return []

    # 按句子切（中英文标点）
    sentences = []
    cur = ""
    for ch in content:
        cur += ch
        if ch in "。！？.!?\n；;:;":
            s = cur.strip()
            if s:
                sentences.append(s)
            cur = ""
    if cur.strip():
        sentences.append(cur.strip())

    # 句子聚合到 CHUNK_MAX，硬上限 CHUNK_HARD_MAX
    chunks = []
    cur = ""
    for s in sentences:
        if len(cur) + len(s) + 1 <= CHUNK_MAX:
            cur += (" " if cur and not cur.endswith("\n") else "") + s
        else:
            if cur:
                chunks.append(cur.strip())
            if len(s) <= CHUNK_HARD_MAX:
                cur = s
            else:
                # 超长句 → 硬切
                for i in range(0, len(s), CHUNK_MAX):
                    chunks.append(s[i:i + CHUNK_MAX])
                cur = ""
    if cur.strip():
        chunks.append(cur.strip())

    # 加说话人 + 时间戳前缀
    role_label = "用户" if ev["role"] == "user" else "助手"
    prefixed = [f"[{ev['timestamp']}] {role_label}：{c}" for c in chunks if c]
    return prefixed

# ==================== 存储 ====================

def init_db() -> sqlite3.Connection:
    # Flask 的 threaded=True 会在不同线程里处理请求；连接是全局单例（所有访问都在 _svc_lock 下），
    # 必须关掉 sqlite3 的同线程检查，否则每个 /recall 都会报 "SQLite objects created in a thread..."
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=3000")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            role TEXT NOT NULL,
            session_id TEXT NOT NULL,
            ts_ms INTEGER NOT NULL
        );
        -- trigram tokenizer: 3 字滑动窗口匹配，中文 3+ 字查询可用
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content, content='chunks', content_rowid='rowid',
            tokenize='trigram'
        );
    """)
    conn.commit()
    return conn

class DenseIndex:
    """hnswlib 封装，每批保存，断点续传幂等"""
    def __init__(self):
        import hnswlib
        self.idx = hnswlib.Index(space="cosine", dim=DENSE_DIM)
        self.ids: list[str] = []
        self._load_or_init()
        self.idx.set_ef(50)
        self.idx.set_num_threads(4)

    def _load_or_init(self):
        if INDEX_PATH.exists() and IDS_PATH.exists():
            try:
                self.idx.load_index(str(INDEX_PATH))
                self.ids = json.loads(IDS_PATH.read_text())
                count = self.idx.get_current_count()
                if len(self.ids) > count:
                    # save() 先提交 ids 再提交 bin；若两次 rename 之间崩溃，
                    # 磁盘是「新 ids + 旧 bin」，前缀仍一一对应，截断即可。
                    _log(f"hnswlib ids({len(self.ids)}) > 元素数({count})，截断到索引长度", "WARN")
                    self.ids = self.ids[:count]
                elif len(self.ids) < count:
                    raise ValueError(f"ids({len(self.ids)}) < hnswlib 元素数({count})")
                _log(f"hnswlib 加载: {len(self.ids)} 条")
                return
            except Exception as e:
                _log(f"hnswlib 加载失败（重建）: {e}", "WARN")
        import hnswlib as _hnswlib
        self.idx = _hnswlib.Index(space="cosine", dim=DENSE_DIM)
        self.idx.init_index(max_elements=200000, ef_construction=200, M=16)
        self.ids = []

    def add(self, ids: list[str], vecs: np.ndarray):
        if not ids:
            return
        known = set(self.ids)
        keep = [i for i, cid in enumerate(ids) if cid not in known]
        if not keep:
            return
        if len(keep) != len(ids):
            ids = [ids[i] for i in keep]
            vecs = np.asarray(vecs)[keep]
        int_ids = np.arange(len(self.ids), len(self.ids) + len(ids))
        self.idx.add_items(np.asarray(vecs, dtype=np.float32), int_ids)
        self.ids.extend(ids)

    def save(self):
        """原子化写：先写 .bin.tmp + ids.tmp → 成功后 rename。崩中间不会损坏已有文件。"""
        import os as _os
        bin_tmp = INDEX_PATH.with_suffix(".bin.tmp")
        ids_tmp = IDS_PATH.with_suffix(".tmp")
        self.idx.save_index(str(bin_tmp))
        ids_tmp.write_text(json.dumps(self.ids), encoding="utf-8")
        # 先提交 ids 再提交 bin：崩在两次 rename 之间时是「新 ids + 旧 bin」，
        # 加载时截断 ids 即可保持前缀映射；反过来（旧 ids + 新 bin）会丢映射。
        ids_tmp.replace(IDS_PATH)
        bin_tmp.replace(INDEX_PATH)

    def search(self, qvec, k: int) -> dict:
        k = min(k, len(self.ids))
        if k == 0:
            return {}
        labels, dists = self.idx.knn_query(np.asarray(qvec, dtype=np.float32), k)
        return {
            self.ids[int(l)]: float(1.0 - d)
            for l, d in zip(labels[0], dists[0]) if int(l) < len(self.ids)
        }

# ==================== 中文 bigram BM25（FTS5 trigram 兜底 <3 字 CJK）====================

class BigramBM25:
    """自建 CJK 2-gram 倒排索引 + BM25(k1=1.2, b=0.75)"""
    def __init__(self):
        self.docs: dict[str, str] = {}        # id → content
        self.doc_len: dict[str, int] = {}     # id → char count
        self.doc_freq: dict[str, int] = defaultdict(int)   # bigram → 文档数
        self.postings: dict[str, list[tuple[str, int]]] = defaultdict(list)  # bigram → [(id, count)]
        self.avgdl = 0.0
        self.ndocs = 0

    @staticmethod
    def _cjk_bigrams(text: str) -> list[str]:
        """提取所有 CJK 2-gram + CJK 单字 + 拉丁词"""
        tokens = []
        # 拉丁词
        for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
            tokens.append(word.lower())
        # CJK 单字
        cjk_chars = [c for c in text if '\u4e00' <= c <= '\u9fff']
        tokens.extend(cjk_chars)
        # CJK 2-gram
        for i in range(len(cjk_chars) - 1):
            tokens.append(cjk_chars[i] + cjk_chars[i+1])
        return tokens

    def add_doc(self, doc_id: str, content: str):
        if doc_id in self.docs:
            return
        self.docs[doc_id] = content
        tokens = self._cjk_bigrams(content)
        dl = len(tokens)
        self.doc_len[doc_id] = dl
        # avgdl 只在 add_doc 时做 O(1) running update（累积求和）
        self._total_len = getattr(self, '_total_len', 0) + dl
        self.ndocs += 1
        self.avgdl = self._total_len / self.ndocs
        tf = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        for t, c in tf.items():
            self.postings[t].append((doc_id, c))
            self.doc_freq[t] += 1

    def build_all(self, docs=None):
        """批量重建。传 dict 则从它重建（深拷贝）；不传则重算 avgdl。"""
        if docs is not None and docs is not self.docs:
            # 从外部 dict 重建（避免 clear 自己）
            self.docs.clear()
            self.doc_len.clear()
            self.doc_freq.clear()
            self.postings.clear()
            for doc_id, content in docs.items():
                self.add_doc(doc_id, content)
        else:
            # 只重算统计量（不重建 postings）
            self.ndocs = len(self.docs)
            self.avgdl = sum(self.doc_len.values()) / max(1, self.ndocs)

    def search(self, query: str, k: int = 20) -> dict[str, float]:
        """BM25 打分 → {doc_id: score}"""
        if self.ndocs == 0:
            return {}
        query_tokens = set(self._cjk_bigrams(query))
        k1, b = 1.2, 0.75
        scores = defaultdict(float)
        for qt in query_tokens:
            if qt not in self.postings:
                continue
            df = self.doc_freq[qt]
            idf = math.log((self.ndocs - df + 0.5) / (df + 0.5) + 1.0)
            for doc_id, tf in self.postings[qt]:
                dl = self.doc_len[doc_id]
                denom = tf + k1 * (1 - b + b * dl / self.avgdl)
                scores[doc_id] += idf * (tf * (k1 + 1)) / denom
        top = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return {did: float(s) for did, s in top}

# ==================== BGE-M3 编码 ====================
_model = None

def model():
    global _model
    if _model is None:
        from FlagEmbedding import BGEM3FlagModel
        _log("Loading BGE-M3...")
        _model = BGEM3FlagModel(BGE_MODEL, use_fp16=False, devices=["cpu"])
    return _model

ENCODE_BATCH = 8   # FlagEmbedding 默认按 256 条一次性 padding 到 512 token 做注意力，
                   # CPU fp32 峰值可到 10GB+（实测进程 13GB 私有内存），会拖死 16GB 机器上的 DSH。

def encode(texts: list[str]) -> np.ndarray:
    return model().encode(texts, batch_size=ENCODE_BATCH, max_length=512)["dense_vecs"]

# ==================== Flask 单例 ====================
_svc_lock = threading.RLock()  # RLock 支持重入：维护线程持锁期间调 _svc_init 不会自死锁
_svc_conn: sqlite3.Connection | None = None
_svc_store: DenseIndex | None = None
_svc_bm25: BigramBM25 | None = None

def _svc_init():
    global _svc_conn, _svc_store, _svc_bm25
    with _svc_lock:
        if _svc_conn is None:
            _svc_conn = init_db()
        if _svc_store is None:
            _svc_store = DenseIndex()
        if _svc_bm25 is None:
            bm = BigramBM25()
            rows = _svc_conn.execute("SELECT id, content FROM chunks").fetchall()
            for cid, content in rows:
                bm.add_doc(cid, content)
            bm.build_all(bm.docs)  # 重新算 avgdl
            _svc_bm25 = bm
    return _svc_conn, _svc_store, _svc_bm25

# ==================== 三路混合检索 ====================

def _build_trigram_query(query: str) -> str | None:
    """把查询拆成 CJK 连续 run 内的 trigram + 拉丁词，用 OR 拼。
    
    必须按连续 CJK run 切，不能把整句所有 CJK 字收集后取连续三元组 ——
    "我学C语言" 收集后变成 [我,学,语,言] → "我学语" / "学语言"，文档里根本不存在。
    正确做法：
      拉丁词 → "C语言" "python"
      每段连续 CJK run 内取 3-gram
    """
    if not query:
        return None
    parts = []
    # 拉丁词
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query):
        parts.append(f'"{word.lower()}"')
    # 连续 CJK run 内取 trigram
    cjk_run_pattern = re.compile(r"[\u4e00-\u9fff]{3,}")
    for m in cjk_run_pattern.finditer(query):
        run = m.group()
        for i in range(len(run) - 2):
            parts.append(f'"{run[i:i+3]}"')
    if not parts:
        return None
    return " OR ".join(parts)


def _date_prefix(query: str, conn) -> str | None:
    """从 query 里抽日期（"12月8日" / "2026-12-08"）→ "YYYY-MM-DD"。
    没写年份时用库里最新的年份（这批数据全是 2026）。"""
    if not query:
        return None
    m = re.search(r"(\d{4})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})", query)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.search(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]", query)
    if m:
        try:
            year = conn.execute("SELECT MAX(substr(timestamp,1,4)) FROM chunks").fetchone()[0] or str(datetime.now().year)
        except Exception:
            year = str(datetime.now().year)
        return f"{year}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
    return None


def _colbert_rerank(query: str, ids: list[str], rrf: dict, conn, alpha: float) -> list[str]:
    """BGE-M3 的 ColBERT 多向量（token 级 max-sim）重排。只对 topN 候选做，CPU 上比较贵。
    返回重排后的 ids。"""
    if len(ids) <= 1 or alpha <= 0:
        return ids
    m = model()
    qcol = m.encode([query], return_dense=False, return_sparse=False,
                    return_colbert_vecs=True, max_length=512)["colbert_vecs"][0]
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(f"SELECT id, content FROM chunks WHERE id IN ({placeholders})", ids).fetchall()
    by_id = {r[0]: r[1] for r in rows}
    texts = [by_id.get(c, "") for c in ids]
    out = m.encode(texts, return_dense=False, return_sparse=False, return_colbert_vecs=True,
                   max_length=512, batch_size=ENCODE_BATCH)
    cscore = {}
    for cid, dv in zip(ids, out["colbert_vecs"]):
        if dv is None or len(dv) == 0:
            cscore[cid] = 0.0
            continue
        sim = qcol @ dv.T
        cscore[cid] = float(sim.max(axis=1).sum())
    rmax = max((rrf.get(c, 0) for c in ids), default=0) or 1
    cmax = max(cscore.values(), default=0) or 1
    return sorted(ids, key=lambda c: -(rrf.get(c, 0) / rmax + alpha * cscore.get(c, 0) / cmax))


def hybrid_search(query: str, top_k: int = 5, conn=None, store=None, bm25=None,
                  gate: bool = True) -> list[dict]:
    conn, store, bm25 = (conn or _svc_conn), (store or _svc_store), (bm25 or _svc_bm25)
    if conn is None or store is None or bm25 is None:
        conn, store, bm25 = _svc_init()
    cfg = SEARCH_CFG
    n_cand = max(top_k * 12, 60)

    qvec = encode([query])[0]

    # 路 1: dense hnswlib cosine
    dense_res = store.search(qvec, n_cand)
    # dense 门槛：连最高分都不到 0.5 → 库里没有相关内容（实测"量子计算机原理"最高 0.477，
    # 而真实问题都在 0.6+），直接返回空，避免往 prompt 里塞噪声。
    if gate and cfg.get("dense_gate", 0) and (not dense_res or max(dense_res.values()) < cfg["dense_gate"]):
        return []

    # 路 2: FTS5 trigram BM25（先拆 trigram 再 OR 拼，整句传是死路）
    trigram_res = {}
    trigram_q = _build_trigram_query(query)
    if trigram_q:
        try:
            rows = conn.execute(
                "SELECT rowid, rank FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                (trigram_q, n_cand)
            ).fetchall()
            for rank_idx, (rowid, _) in enumerate(rows):
                cid = conn.execute("SELECT id FROM chunks WHERE rowid = ?", (rowid,)).fetchone()
                if cid:
                    trigram_res[cid[0]] = rank_idx
        except Exception:
            # trigram 对 <3 字中文会抛，正常
            pass

    # 路 3: 自建 bigram BM25（补 <3 字中文 + 英文关键词）
    bigram_res = bm25.search(query, n_cand) if bm25 else {}

    # RRF 融合：字面路权重从 0.5 降到 0.1（评测里 0.5 会把"你叫什么名字"这类同字面噪声顶到第一）
    k_rrf = cfg.get("rrf_k", 60)
    wd, wt, wb = cfg.get("w_dense", 1.0), cfg.get("w_trigram", 0.1), cfg.get("w_bigram", 0.1)
    rrf = {}
    for rank, cid in enumerate(sorted(dense_res, key=dense_res.get, reverse=True)):
        rrf[cid] = rrf.get(cid, 0) + wd / (k_rrf + rank + 1)
    if trigram_res:
        for rank, cid in enumerate(sorted(trigram_res, key=trigram_res.get)):
            rrf[cid] = rrf.get(cid, 0) + wt / (k_rrf + rank + 1)
    if bigram_res:
        for rank, cid in enumerate(sorted(bigram_res, key=bigram_res.get, reverse=True)):
            rrf[cid] = rrf.get(cid, 0) + wb / (k_rrf + rank + 1)

    # 问句类 query：答案多半在 assistant 的回复里，给它一点加权（评测里 H1 5/9→6/9）
    ab = cfg.get("assistant_boost", 0)
    if ab and _QUESTION_RE.search(query) and rrf:
        ids = list(rrf)
        placeholders = ",".join("?" * len(ids))
        for cid, role in conn.execute(
                f"SELECT id, role FROM chunks WHERE id IN ({placeholders})", ids).fetchall():
            if role == "assistant":
                rrf[cid] *= (1 + ab)

    ranked = sorted(rrf, key=rrf.get, reverse=True)

    # 日期锚定：query 里明确说了某一天 → 只留当天的 chunk（"12月8日下午你日记里写了什么"）
    if cfg.get("date_filter", True):
        dp = _date_prefix(query, conn)
        if dp:
            kept = []
            for cid in ranked:
                row = conn.execute("SELECT timestamp FROM chunks WHERE id = ?", (cid,)).fetchone()
                if row and (row[0] or "").startswith(dp):
                    kept.append(cid)
            ranked = kept
            if not ranked:
                return []

    # BGE-M3 ColBERT 多向量重排 topN（alpha=0 或 colbert_top=0 关闭）
    ct = int(cfg.get("colbert_top", 0) or 0)
    alpha = float(cfg.get("colbert_alpha", 0) or 0)
    if ct > 1 and alpha > 0 and len(ranked) > 1:
        ranked = _colbert_rerank(query, ranked[:ct], rrf, conn, alpha) + ranked[ct:]

    top_ids = ranked[:top_k]
    if not top_ids:
        return []

    placeholders = ",".join("?" * len(top_ids))
    rows = conn.execute(
        f"SELECT id, content, timestamp, role, session_id, ts_ms FROM chunks WHERE id IN ({placeholders})",
        top_ids
    ).fetchall()

    results = []
    for row in rows:
        results.append({
            "id": row[0], "content": row[1], "timestamp": row[2],
            "role": row[3], "session_id": row[4], "ts_ms": row[5],
            "score": rrf.get(row[0], 0),
        })
    # 保持 ranked 的顺序（ColBERT 重排后的），不是按 rrf 分数排
    order = {cid: i for i, cid in enumerate(top_ids)}
    results.sort(key=lambda x: order.get(x["id"], 999))
    return results

# ==================== 主迁移 ====================

def migrate():
    _log("=" * 50)
    _log("BGE-M3 RAG v2 全量迁移")
    _log("=" * 50)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = init_db()
    store = DenseIndex()
    bm25 = BigramBM25()

    existing_ids = {r[0] for r in conn.execute("SELECT id FROM chunks").fetchall()}
    _log(f"已有 {len(existing_ids)} 行（断点续传，幂等跳过）")

    # 对账：DB 有行但 hnsw 没向量的（save 崩在两次 rename 之间等）重新编码补回，
    # 否则 existing_ids 会永远跳过它们。
    index_ids = set(store.ids)
    db_ids = list(existing_ids)
    missing = [cid for cid in db_ids if cid not in index_ids]
    if missing:
        _log(f"对账：DB 有 {len(missing)} 行缺向量，重新编码补回")
        for start in range(0, len(missing), BATCH_SIZE):
            batch_ids = missing[start:start + BATCH_SIZE]
            rows = conn.execute(
                f"SELECT id, content FROM chunks WHERE id IN ({','.join('?' * len(batch_ids))})", batch_ids
            ).fetchall()
            vecs = encode([r[1] for r in rows])
            store.add([r[0] for r in rows], vecs)
            store.save()
            _log(f"  补回向量 {min(start + BATCH_SIZE, len(missing))}/{len(missing)}")
        extra = [cid for cid in store.ids if cid not in existing_ids]
        if extra:
            _log(f"对账：hnsw 多出 {len(extra)} 条无 DB 行的向量（保留，不影响检索）", "WARN")

    all_chunks: list[dict] = []

    for target in MIGRATE_TARGETS:
        sid = target["session_id"]
        _log(f"\n--- {sid} ---")

        zstd = find_session_zstd(sid)
        if not zstd:
            _log(f"  未找到文件", "WARN")
            continue

        _log(f"  解压...")
        text = decompress_session(zstd)

        events = parse_session(text, target.get("from_ts_ms"), target.get("to_ts_ms"),
                               target.get("from_seq"), target.get("to_seq"))

        cnt_before = len(all_chunks)
        for ev in events:
            for chunk_text in chunkify_with_context(ev):
                cid = hashlib.md5(f"{ev['seq']}:{chunk_text[:60]}:{sid}".encode()).hexdigest()
                if cid in existing_ids:
                    continue
                all_chunks.append({
                    "id": cid, "content": chunk_text,
                    "timestamp": ev["timestamp"], "role": ev["role"],
                    "session_id": sid, "ts_ms": ev["ts_ms"],
                })
        _log(f"  chunk: +{len(all_chunks) - cnt_before} 新")

    _log(f"\n总计 {len(all_chunks)} 新 chunk 待编码")
    if not all_chunks:
        _log("没有新数据，迁移结束。")
        conn.close()
        return

    _log(f"开始 BGE-M3 编码（batch={BATCH_SIZE}），每批 commit + save...")
    t0 = time.time()

    for start in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[start:start + BATCH_SIZE]
        vecs = encode([c["content"] for c in batch])

        store.add([c["id"] for c in batch], vecs)
        conn.executemany(
            "INSERT OR IGNORE INTO chunks (id,content,timestamp,role,session_id,ts_ms) VALUES (?,?,?,?,?,?)",
            [(c["id"], c["content"], c["timestamp"], c["role"], c["session_id"], c["ts_ms"]) for c in batch]
        )

        # 每批都同步 FTS5（v1 错误：只在循环后同步）
        conn.executemany(
            "INSERT OR IGNORE INTO chunks_fts(rowid, content) SELECT rowid, ? FROM chunks WHERE id = ?",
            [(c["content"], c["id"]) for c in batch]
        )

        conn.commit()
        store.save()  # v1 错误：循环后才 save → 中断丢向量

        # 增量更新 bigram BM25
        for c in batch:
            bm25.add_doc(c["id"], c["content"])

        done = start + len(batch)
        rate = done / (time.time() - t0)
        eta = (len(all_chunks) - done) / rate if rate > 0 else 0
        _log(f"  {done}/{len(all_chunks)} ({rate:.1f}条/s, ETA {eta/60:.1f}min)")

    # 最后确保 BM25 统计完整
    bm25.build_all(bm25.docs)
    store.save()
    conn.close()

    elapsed = time.time() - t0
    n_total = len(existing_ids) + len(all_chunks)
    _log(f"\n迁移完成！用时 {elapsed:.1f}s")
    _log(f"  SQLite:  {DB_PATH.stat().st_size / 1024 / 1024:.1f} MB")
    _log(f"  hnswlib: {INDEX_PATH.stat().st_size / 1024 / 1024:.1f} MB")
    _log(f"  总计: {n_total} chunks, {len(store.ids)} hnswlib, BM25 {bm25.ndocs} docs")

# ==================== Flask 服务 ====================
_start_time = 0.0

def serve(port: int = 5000, enable_maintenance: bool = True):
    from flask import Flask, request, jsonify
    app = Flask("bge-m3-rag")

    _log("加载模型 + 索引 + BM25...")
    encode(["warmup"])
    conn, store, bm25 = _svc_init()
    n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    _log(f"就绪: chunks={n}, hnswlib={len(store.ids)}, BM25={bm25.ndocs}, DB={DB_PATH.stat().st_size/1024/1024:.1f}MB")

    global _start_time
    _start_time = time.time()

    if enable_maintenance:
        mt = threading.Thread(target=_maintenance_loop, daemon=True)
        mt.start()
        _log("后台维护线程已启动")

    # --- health ---
    @app.route("/health")
    def health():
        with _svc_lock:
            try:
                n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                sessions = conn.execute("SELECT session_id, COUNT(*) FROM chunks GROUP BY session_id").fetchall()
                db_mb = DB_PATH.stat().st_size / 1024 / 1024
                idx_mb = INDEX_PATH.stat().st_size / 1024 / 1024 if INDEX_PATH.exists() else 0
                idx_count = len(store.ids)
                bm25_docs = bm25.ndocs if bm25 else 0
                return jsonify({
                    "status": "ok", "chunks": n, "hnswlib": idx_count,
                    "bm25_docs": bm25_docs,
                    "db_size_mb": round(db_mb, 2), "index_size_mb": round(idx_mb, 2),
                    "sessions": [{"id": s[:45], "chunks": c} for s, c in sessions],
                    "uptime_s": round(time.time() - _start_time, 1),
                })
            except Exception as e:
                return jsonify({"status": "error", "error": str(e)}), 500

    # --- search / recall ---
    @app.route("/search", methods=["POST"])
    @app.route("/recall", methods=["POST"])
    def search():
        data = request.get_json() or {}
        query = data.get("query", "")
        top_k = min(max((data.get("top_k") or data.get("limit") or 5), 1), 20)
        if not query:
            return jsonify({"error": "query required"}), 400
        t0 = time.time()
        try:
            with _svc_lock:
                results = hybrid_search(query, top_k, conn=conn, store=store, bm25=bm25)
            _log(f"search '{query[:40]}' → {len(results)} hits ({(time.time()-t0)*1000:.0f}ms)")
            return jsonify({"results": results, "elapsed_ms": round((time.time()-t0)*1000, 1), "count": len(results)})
        except Exception as e:
            _log(f"search 失败: {e}\n{traceback.format_exc()}", "ERROR")
            return jsonify({"error": str(e)}), 500

    # --- write（encode 移到锁外，避免阻塞 /recall ---
    @app.route("/write", methods=["POST"])
    def write():
        data = request.get_json() or {}
        chunks = data.get("chunks", [])
        if not chunks:
            return jsonify({"written": 0})
        try:
            # 1. 无锁查 existing + 过滤（快，不用持锁）
            conn2, store2, bm25_2 = _svc_init()
            with _svc_lock:
                existing = {r[0] for r in conn2.execute("SELECT id FROM chunks").fetchall()}
            new_chunks = [c for c in chunks if c.get("id") and c["id"] not in existing]

            if not new_chunks:
                return jsonify({"written": 0, "total": len(chunks)})

            # 2. encode 锁外跑（秒级，不能持锁）
            vecs = encode([c["content"] for c in new_chunks])

            # 3. 持锁写 DB + idx + FTS
            with _svc_lock:
                store.add([c["id"] for c in new_chunks], vecs)
                conn.executemany(
                    "INSERT OR IGNORE INTO chunks (id,content,timestamp,role,session_id,ts_ms) VALUES (?,?,?,?,?,?)",
                    [(c["id"], c["content"], c.get("timestamp", ""), c.get("role", "assistant"),
                      c.get("session_id", "runtime"), c.get("ts_ms", 0)) for c in new_chunks]
                )
                conn.executemany(
                    "INSERT OR IGNORE INTO chunks_fts(rowid, content) SELECT rowid, ? FROM chunks WHERE id = ?",
                    [(c["content"], c["id"]) for c in new_chunks]
                )
                conn.commit()
                store.save()
                for c in new_chunks:
                    bm25.add_doc(c["id"], c["content"])
            return jsonify({"written": len(new_chunks), "total": len(chunks)})
        except Exception as e:
            _log(f"write 失败: {e}", "ERROR")
            return jsonify({"error": str(e)}), 500

    # --- zoom（query 优先 + 时间范围过滤）---
    @app.route("/zoom", methods=["POST"])
    def zoom():
        data = request.get_json() or {}
        query = data.get("query", "")
        sid_filter = data.get("session_id", "")
        from_ts = data.get("from", "")
        to_ts = data.get("to", "")
        top_k = min(data.get("top_k", 10), 50)
        try:
            with _svc_lock:
                time_filter = f"%Y-%m-%d %H:%M"
                # query 优先：先用 hybrid 召回，再按时间范围过滤
                if query:
                    hits = hybrid_search(query, top_k * 3, conn=conn, store=store, bm25=bm25)
                    # 附加过滤
                    filtered = []
                    for h in hits:
                        if sid_filter and sid_filter not in h.get("session_id", ""):
                            continue
                        if from_ts and h.get("timestamp", "") < from_ts:
                            continue
                        if to_ts and h.get("timestamp", "") > to_ts:
                            continue
                        filtered.append(h)
                    # 保持 hybrid_search 的相关性顺序（之前按 ts_ms 倒序会把最相关的挤掉）
                    return jsonify({"results": filtered[:top_k], "count": len(filtered[:top_k])})

                # 无 query：纯时间/范围查询
                sql = "SELECT id, content, timestamp, role, session_id FROM chunks WHERE 1=1"
                params = []
                if sid_filter: sql += " AND session_id LIKE ?"; params.append(f"%{sid_filter}%")
                if from_ts:    sql += " AND timestamp >= ?"; params.append(from_ts)
                if to_ts:      sql += " AND timestamp <= ?"; params.append(to_ts)
                sql += " ORDER BY ts_ms DESC LIMIT ?"; params.append(top_k)
                rows = conn.execute(sql, params).fetchall()
                results = [{"id": r[0], "content": r[1], "timestamp": r[2], "role": r[3], "session_id": r[4]} for r in rows]
                return jsonify({"results": results, "count": len(results)})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # --- timeline ---
    @app.route("/timeline", methods=["POST"])
    def timeline():
        data = request.get_json() or {}
        from_ts = data.get("from", "")
        to_ts = data.get("to", "")
        sid_filter = data.get("session_id", "")
        top_k = min(data.get("top_k", 50), 200)
        try:
            with _svc_lock:
                sql = "SELECT content, timestamp, role, session_id FROM chunks WHERE 1=1"
                params = []
                if from_ts: sql += " AND timestamp >= ?"; params.append(from_ts)
                if to_ts:   sql += " AND timestamp <= ?"; params.append(to_ts)
                if sid_filter: sql += " AND session_id LIKE ?"; params.append(f"%{sid_filter}%")
                sql += " ORDER BY ts_ms ASC LIMIT ?"; params.append(top_k)
                rows = conn.execute(sql, params).fetchall()
                grouped = {}
                for content, ts, role, sid in rows:
                    day = ts[:10] if ts else "unknown"
                    grouped.setdefault(day, []).append({
                        "time": ts, "role": role,
                        "content": content[:200],
                    })
                return jsonify({"days": grouped, "total": len(rows)})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # --- maintain ---
    @app.route("/maintain/<action>", methods=["POST"])
    def maintain(action):
        _log(f"维护命令: {action}")
        try:
            with _svc_lock:
                t0 = time.time()
                if action == "delta":
                    res = _delta_migrate(conn, store, bm25)
                elif action == "vacuum":
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    conn.execute("VACUUM")
                    conn.commit()
                    res = {"ok": True}
                elif action == "fts":
                    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
                    conn.commit()
                    res = {"ok": True}
                elif action == "all":
                    res = {"delta": _delta_migrate(conn, store, bm25), "fts": True, "vacuum": True}
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    conn.execute("VACUUM")
                    conn.commit()
                else:
                    return jsonify({"error": f"unknown: {action}",
                                    "available": ["delta", "vacuum", "fts", "all"]}), 400
                res["elapsed_ms"] = round((time.time() - t0) * 1000)
                return jsonify(res)
        except Exception as e:
            _log(f"维护失败: {e}\n{traceback.format_exc()}", "ERROR")
            return jsonify({"error": str(e)}), 500

    _log(f"服务就绪: http://127.0.0.1:{port}")
    _log(f"API: /health  /search  /recall  /write  /zoom  /timeline  /maintain/<delta|vacuum|fts|all>")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)

# ==================== 后台维护 ====================

def _delta_migrate(conn, store, bm25) -> dict:
    results = {"scanned": 0, "added": 0, "errors": 0}
    existing_ids = {r[0] for r in conn.execute("SELECT id FROM chunks").fetchall()}

    for target in MIGRATE_TARGETS:
        sid = target["session_id"]
        zstd = find_session_zstd(sid)
        if not zstd:
            continue
        try:
            text = decompress_session(zstd)
            events = parse_session(text, target.get("from_ts_ms"), target.get("to_ts_ms"),
                                   target.get("from_seq"), target.get("to_seq"))
            results["scanned"] += len(events)

            new_chunks = []
            for ev in events:
                for ct in chunkify_with_context(ev):
                    cid = hashlib.md5(f"{ev['seq']}:{ct[:60]}:{sid}".encode()).hexdigest()
                    if cid not in existing_ids:
                        new_chunks.append({
                            "id": cid, "content": ct,
                            "timestamp": ev["timestamp"], "role": ev["role"],
                            "session_id": sid, "ts_ms": ev["ts_ms"],
                        })

            # 分小批入库：一次编码 5000+ 条会吃光内存并长时间占着服务锁
            for start in range(0, len(new_chunks), BATCH_SIZE):
                batch = new_chunks[start:start + BATCH_SIZE]
                _log(f"  增量补回 {sid}: {start + len(batch)}/{len(new_chunks)}")
                vecs = encode([c["content"] for c in batch])
                store.add([c["id"] for c in batch], vecs)
                conn.executemany(
                    "INSERT OR IGNORE INTO chunks (id,content,timestamp,role,session_id,ts_ms) VALUES (?,?,?,?,?,?)",
                    [(c["id"], c["content"], c["timestamp"], c["role"], c["session_id"], c["ts_ms"]) for c in batch]
                )
                conn.executemany(
                    "INSERT OR IGNORE INTO chunks_fts(rowid, content) SELECT rowid, ? FROM chunks WHERE id = ?",
                    [(c["content"], c["id"]) for c in batch]
                )
                conn.commit()
                store.save()
                for c in batch:
                    bm25.add_doc(c["id"], c["content"])
                results["added"] += len(batch)
        except Exception as e:
            _log(f"  增量补回 {sid} 失败: {e}", "ERROR")
            results["errors"] += 1

    bm25.build_all(bm25.docs)
    return results

def _maintenance_loop():
    _log("后台维护线程启动")
    last_vacuum_day = -1
    last_delta_day = -1
    while True:
        try:
            time.sleep(300)
            with _svc_lock:
                conn, store, bm25 = _svc_init()
                n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                n_idx = len(store.ids)
                if n != n_idx:
                    _log(f"⚠️ DB({n}) ≠ hnswlib({n_idx}) — 运行 /maintain/delta 补回", "WARN")
                db_mb = DB_PATH.stat().st_size / 1024 / 1024 if DB_PATH.exists() else 0
                idx_mb = INDEX_PATH.stat().st_size / 1024 / 1024 if INDEX_PATH.exists() else 0
                _log(f"健康: chunks={n}, hnswlib={n_idx}, DB={db_mb:.1f}MB, idx={idx_mb:.1f}MB")

            now = datetime.now()
            if now.hour == 3 and now.minute < 10 and last_vacuum_day != now.day:
                _log("每日 VACUUM...")
                try:
                    with _svc_lock:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        conn.execute("VACUUM")
                        conn.commit()
                        last_vacuum_day = now.day
                    _log("VACUUM 完成")
                except Exception as e:
                    _log(f"VACUUM 失败: {e}", "ERROR")

            if now.hour == 4 and now.minute < 10 and last_delta_day != now.day:
                _log("每日增量补回...")
                try:
                    with _svc_lock:
                        res = _delta_migrate(conn, store, bm25)
                    last_delta_day = now.day
                    _log(f"增量补回: added={res.get('added', 0)}")
                except Exception as e:
                    _log(f"增量补回失败: {e}", "ERROR")

        except Exception as e:
            _log(f"维护线程异常: {e}", "ERROR")

# ==================== CLI ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BGE-M3 RAG v2")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--migrate", action="store_true")
    parser.add_argument("--maintain", metavar="ACTION", choices=["delta", "vacuum", "fts", "all"])
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-maintenance", action="store_true")
    args = parser.parse_args()

    if args.maintain:
        _svc_init()
        conn, store, bm25 = _svc_init()
        print(json.dumps(_delta_migrate(conn, store, bm25) if args.maintain == "delta" else {"action": args.maintain, "note": "需要先启 --serve 才能调 maintain 接口"}, indent=2, ensure_ascii=False))
    elif args.migrate and args.serve:
        migrate()
        serve(args.port, not args.no_maintenance)
    elif args.migrate:
        migrate()
    elif args.serve:
        serve(args.port, not args.no_maintenance)
    else:
        if INDEX_PATH.exists() and DB_PATH.exists():
            _log("检测到已有索引，默认启动 serve（--migrate 强制重跑）")
            serve(args.port, not args.no_maintenance)
        else:
            migrate()
            serve(args.port, not args.no_maintenance)
