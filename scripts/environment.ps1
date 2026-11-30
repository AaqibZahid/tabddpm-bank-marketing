# Dot-source from PowerShell before installs, training, or website builds.
$TermDiffRoot = Split-Path -Parent $PSScriptRoot
$TermDiffCache = "$TermDiffRoot\.cache"
New-Item -ItemType Directory -Force "$TermDiffCache\tmp" | Out-Null
$env:UV_CACHE_DIR = "$TermDiffCache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$TermDiffCache\python"
$env:TORCH_HOME = "$TermDiffCache\torch"
$env:HF_HOME = "$TermDiffCache\huggingface"
$env:npm_config_cache = "$TermDiffCache\npm"
$env:MPLCONFIGDIR = "$TermDiffCache\matplotlib"
$env:TEMP = "$TermDiffCache\tmp"
$env:TMP = $env:TEMP
$env:NEXT_TELEMETRY_DISABLED = '1'
$env:PYTHONHASHSEED = '42'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
