# Build portable Windows package for VoiceDrop (lightweight Audio Mode, zero ML models)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvDir = Join-Path $PSScriptRoot ".venv"
if (-not (Test-Path (Join-Path $venvDir "Scripts\python.exe"))) {
    Write-Host "[1/4] Creating clean .venv with uv..."
    uv venv $venvDir --python 3.12
}

Write-Host "[2/4] Installing minimal runtime + PyInstaller..."
uv pip install --python (Join-Path $venvDir "Scripts\python.exe") -r requirements.txt pyinstaller

$py = Join-Path $venvDir "Scripts\python.exe"

Write-Host "[3/4] Generating full-size voicedrop.ico..."
& $py -c "import app; im = app.render_app_icon_rgba(256, '#7c6cf6'); im.save('voicedrop.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])"

Write-Host "[4/4] Building dist\VoiceDrop\VoiceDrop.exe..."
& $py -m PyInstaller --noconfirm --clean VoiceDrop.spec

Write-Host "Build complete: $(Join-Path $PSScriptRoot 'dist\VoiceDrop\VoiceDrop.exe')"
