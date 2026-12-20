# bge-m3-rag

这是 `dsh-auto-rag` DSH 插件的 Python 检索后端。它将长期对话记忆存储在 SQLite + FTS5 + hnswlib 中，并在 `127.0.0.1:5000` 上提供 Flask HTTP API。

**本仓库仅包含代码。** BGE-M3 模型、Python 依赖项以及任何对话数据均**未打包在内**——请自行安装模型，并将配置指向你自己的会话数据。

## API

| 端点 | 方法 | 使用方 |
|---|---|---|
| `/health` | GET | 设置页面的"测试连接" |
| `/recall` | POST | `rag_recall` / 自动注入 |
| `/write` | POST | 回合结束时的捕获 |
| `/zoom` | POST | `rag_zoom` |
| `/timeline` | POST | `rag_timeline` |
| `/search` | POST | 原始搜索 |

## 安装与配置

### 1. Python 环境

建议使用 Python 3.10 及以上版本。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. BGE-M3 模型

将 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 下载到本地文件夹（例如 `./bge-m3-model`）。在 `rag.config.json` 中将 `"model_path"` 设置为该文件夹。你也可以设置 `DSH_RAG_MODEL` 环境变量来覆盖它。

### 3. 配置

复制/编辑 `rag.config.json`：

- `data_dir` —— SQLite 数据库和向量索引的存放位置（自动创建）。
- `model_path` —— 本地 BGE-M3 模型文件夹。
- `sessions_dir` —— 你的 DSH 会话文件夹（默认 `~/.dsh/sessions`）。
- `python_exe` —— 可选；Python 解释器的绝对路径（留空 = 使用 PATH 中的 `python` 或 `DSH_RAG_PYTHON` 环境变量）。
- `targets` —— 要迁移的 `{"session_id": "...", "from_seq": 0, "to_seq": null}` 条目列表。留空则只提供服务而不进行迁移。
- `search` —— 检索调优参数（已与插件默认值匹配）。

配置的读取顺序为：`DSH_RAG_CONFIG` 环境变量 → `$DSH_HOME/rag.config.json` → 脚本旁边的 `./rag.config.json`。

### 4. 启动

```powershell
# Windows
.\start_rag.ps1               # migrate (if needed) then serve
.\start_rag.ps1 -SkipMigrate  # serve only
.\start_rag.ps1 -MigrateOnly  # migration only
```

或者直接运行：

```bash
python final_migrate.py            # migrate if index missing, then serve
python final_migrate.py --migrate  # migration only (idempotent)
python final_migrate.py --serve --port 5000
```

服务默认监听 `127.0.0.1:5000`。在插件设置页面中将 `serviceUrl` 设置为该地址。

## 迁移说明

迁移会从 `sessions_dir` 读取压缩的 DSH 会话文件（`session.v4.jsonl.zstd`），提取纯文本对话轮次，将其分块，使用 BGE-M3 编码，并将 `memory.db` + `dense.bin` 写入 `data_dir`。该过程可断点续传：每批数据都会提交，跳过已处理的分块是幂等的。

`to_seq: null` 表示"直到最新事件"。仅捕获来自已知用户来源的 `user` 和 `assistant` 消息；系统注入的来源会被过滤掉。

## 隐私

本仓库不包含任何对话数据、会话 ID、模型文件或特定机器的绝对路径。`rag.config.json` 仅是包含占位值的模板。

## 许可证

MIT —— 参见 [LICENSE](LICENSE)。
