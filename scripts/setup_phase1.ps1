[CmdletBinding()]
param(
    [switch]$IncludeMoonshineStt,
    [switch]$SkipOllama,
    [string]$OllamaModel = 'qwen2.5:1.5b'
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/'
}
if (-not $SkipOllama -and -not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw 'Ollama is required. Install it from https://ollama.com/download/windows, or pass -SkipOllama for a remote LLM.'
}

Push-Location -LiteralPath $projectRoot
try {
    if (-not $env:UV_CACHE_DIR) {
        $env:UV_CACHE_DIR = Join-Path $projectRoot '.uv-cache'
    }
    foreach ($name in @('whisper', 'moonshine', 'wake')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot "models/$name") | Out-Null
    }
    if (-not (Test-Path -LiteralPath 'config.yaml')) {
        Copy-Item -LiteralPath 'config.example.yaml' -Destination 'config.yaml'
        Write-Host 'Created config.yaml from config.example.yaml.'
    }

    & uv sync --frozen
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed with exit code $LASTEXITCODE" }

    $downloadArgs = @('run', '--frozen', 'python', 'scripts/download_models.py')
    if ($IncludeMoonshineStt) { $downloadArgs += '--include-moonshine-stt' }
    & uv @downloadArgs
    if ($LASTEXITCODE -ne 0) { throw "Speech model download failed with exit code $LASTEXITCODE" }

    if (-not $SkipOllama) {
        & ollama pull $OllamaModel
        if ($LASTEXITCODE -ne 0) { throw "Ollama pull failed with exit code $LASTEXITCODE" }
        Write-Host "Ollama model ready: $OllamaModel"
        Write-Host 'Set llm.model in config.yaml to this name if you chose a different model.'
    }
    Write-Host 'Phase 1 assets are ready. Check audio devices, then run: uv run jitai-voice --voice'
}
finally {
    Pop-Location
}
