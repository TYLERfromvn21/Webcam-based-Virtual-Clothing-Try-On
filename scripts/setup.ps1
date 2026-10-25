# One-time setup for Windows (PowerShell). Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

Write-Host "==> Python backend"
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
& .\.venv\Scripts\python.exe scripts\download_models.py
& .\.venv\Scripts\python.exe scripts\generate_sample_garments.py

Write-Host "==> Flutter frontend"
if (-not ((Test-Path frontend\windows) -or (Test-Path frontend\macos) -or (Test-Path frontend\linux))) {
    $Tmp = Join-Path $env:TEMP ("tryon_" + [guid]::NewGuid())
    New-Item -ItemType Directory $Tmp | Out-Null
    Copy-Item frontend\lib, frontend\test -Destination $Tmp -Recurse
    Copy-Item frontend\pubspec.yaml, frontend\analysis_options.yaml -Destination $Tmp
    Push-Location frontend
    flutter create --platforms=windows,macos,linux --project-name virtual_tryon .
    Pop-Location
    Remove-Item frontend\lib, frontend\test -Recurse -Force
    Copy-Item "$Tmp\lib", "$Tmp\test" -Destination frontend -Recurse
    Copy-Item "$Tmp\pubspec.yaml", "$Tmp\analysis_options.yaml" -Destination frontend -Force
}
& .\.venv\Scripts\python.exe scripts\configure_platform_permissions.py
Push-Location frontend; flutter pub get; Pop-Location

Write-Host ""
Write-Host "Setup done. Start the app:"
Write-Host "  1) .\.venv\Scripts\activate ; cd backend ; python run.py"
Write-Host "  2) cd frontend ; flutter run -d windows"
