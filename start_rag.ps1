# 启动 BGE-M3 RAG 服务（python/模型/数据/范围都在 rag.config.json，脚本本身不写死路径）
# 用法: .\start_rag.ps1              → 没有索引则 migrate+serve，有则直接 serve
#       .\start_rag.ps1 -SkipMigrate → 直接 serve
#       .\start_rag.ps1 -MigrateOnly → 只跑迁移

param([switch]$SkipMigrate, [switch]$MigrateOnly)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ConfigPath = if ($env:DSH_RAG_CONFIG) { $env:DSH_RAG_CONFIG } else { Join-Path $ScriptDir "rag.config.json" }
$MigrateScript = Join-Path $ScriptDir "final_migrate.py"

if (-not (Test-Path $ConfigPath)) { Write-Host "找不到配置文件: $ConfigPath" -ForegroundColor Red; exit 1 }
$cfg = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json

# Python: 配置里的 python_exe → 环境变量 DSH_RAG_PYTHON → PATH 里的 python
$Python = $cfg.python_exe
if (-not $Python) { $Python = $env:DSH_RAG_PYTHON }
if (-not $Python) { $Python = "python" }

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  BGE-M3 RAG 启动脚本" -ForegroundColor Cyan
Write-Host "  config: $ConfigPath" -ForegroundColor DarkGray
Write-Host "========================================" -ForegroundColor Cyan

if (-not (Get-Command $Python -ErrorAction SilentlyContinue) -and -not (Test-Path $Python)) {
    Write-Host "Python 不存在: $Python（在 rag.config.json 的 python_exe 里改）" -ForegroundColor Red
    exit 1
}

if ($MigrateOnly) {
    & $Python -u $MigrateScript --migrate
} elseif ($SkipMigrate) {
    Write-Host "跳过迁移，直接启动 Flask serve..." -ForegroundColor Yellow
    & $Python -u $MigrateScript --serve
} else {
    & $Python -u $MigrateScript
}
