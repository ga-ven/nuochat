$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

if (Test-Path ".venv\Scripts\python.exe") {
    $python = ".venv\Scripts\python.exe"
} else {
    $python = "python"
}

$buildInfo = @(& $python -c "from nuochat import __exe_name__, __version__; print(__exe_name__); print(__version__)")
if ($LASTEXITCODE -ne 0 -or $buildInfo.Count -ne 2) {
    throw "Failed to read build metadata"
}
$exeStem = $buildInfo[0].Trim()
$version = $buildInfo[1].Trim()
if ([string]::IsNullOrWhiteSpace($exeStem) -or [string]::IsNullOrWhiteSpace($version)) {
    throw "Build metadata is empty"
}

$distDir = Join-Path $PSScriptRoot "dist"
if (Test-Path $distDir) {
    Remove-Item $distDir -Recurse -Force
}

& $python -m PyInstaller --noconfirm --clean NuoChat.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed"
}

$exe = Join-Path $distDir "$exeStem.exe"
if (-not (Test-Path $exe)) {
    throw "Build output not found: $exe"
}

$outputs = @(Get-ChildItem $distDir -File)
if ($outputs.Count -ne 1 -or $outputs[0].FullName -ne $exe) {
    throw "Expected exactly one executable: $exe"
}

$hash = Get-FileHash $exe -Algorithm SHA256
Write-Output "Built: $exe"
Write-Output "Version: $version"
Write-Output "SHA256: $($hash.Hash)"
