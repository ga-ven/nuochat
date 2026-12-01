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
$stagingDir = Join-Path $PSScriptRoot "dist-v$version"
$workDir = Join-Path $PSScriptRoot "build-v$version"
# 工作资料区是用户资料，构建过程只能清理版本化临时目录，绝不碰它。
$sourceWorkDir = Join-Path $PSScriptRoot "工作资料区"
$distWorkDir = Join-Path $distDir "工作资料区"
foreach ($dir in @($stagingDir, $workDir)) {
    if (Test-Path $dir) {
        try {
            Remove-Item $dir -Recurse -Force
        } catch {
            Write-Warning "临时目录清理失败（不影响构建）：$dir"
        }
    }
}

# 先构建到版本化临时目录；运行中的旧版可能锁定 dist 目录本身，
# 但不能阻止新 EXE 构建，也不需要在构建前强杀用户进程。
& $python -m PyInstaller --noconfirm --clean --distpath $stagingDir --workpath $workDir NuoChat.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed"
}

$stagedExe = Join-Path $stagingDir "$exeStem.exe"
if (-not (Test-Path $stagedExe)) {
    throw "Build output not found: $stagedExe"
}

New-Item -ItemType Directory -Force -Path $distDir | Out-Null
$exe = Join-Path $distDir "$exeStem.exe"
Move-Item $stagedExe $exe -Force
# 只清理 dist 根目录下的旧 exe 文件；目录（尤其是工作资料区）一律保留。
$staleOutputs = @(Get-ChildItem $distDir -File | Where-Object { $_.FullName -ne $exe })
foreach ($stale in $staleOutputs) {
    try {
        Remove-Item $stale.FullName -Force
    } catch {
        Write-Warning "旧产物清理失败（不影响新版本）：$($stale.FullName)"
    }
}
# 把项目里的工作资料同步到 EXE 旁；已存在的同名文件不覆盖，避免冲掉用户新放的资料。
$synced = 0
if (Test-Path $sourceWorkDir) {
    New-Item -ItemType Directory -Force -Path $distWorkDir | Out-Null
    foreach ($item in Get-ChildItem $sourceWorkDir -File) {
        $target = Join-Path $distWorkDir $item.Name
        if (-not (Test-Path $target)) {
            Copy-Item $item.FullName $target -Force
            $synced++
        }
    }
}
foreach ($dir in @($stagingDir, $workDir)) {
    if (Test-Path $dir) {
        try {
            Remove-Item $dir -Recurse -Force
        } catch {
            Write-Warning "临时目录清理失败（不影响构建）：$dir"
        }
    }
}

$outputs = @(Get-ChildItem $distDir -File)
if ($outputs.Count -ne 1 -or $outputs[0].FullName -ne $exe) {
    throw "Expected exactly one executable: $exe"
}

$hash = Get-FileHash $exe -Algorithm SHA256
Write-Output "Built: $exe"
Write-Output "Version: $version"
Write-Output "SHA256: $($hash.Hash)"
Write-Output "WorkData: $synced file(s) synced to $distWorkDir"
