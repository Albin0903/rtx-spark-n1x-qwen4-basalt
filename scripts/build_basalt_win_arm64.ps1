[CmdletBinding()]
param(
    [string]$SourceDir = $(if ($env:BASALT_SOURCE_DIR) { $env:BASALT_SOURCE_DIR } else { 'C:/AI/tools/basalt-v072-source' }),
    [string]$BuildDir,
    [string]$CudaRoot = $(if ($env:CUDA_PATH) { $env:CUDA_PATH } elseif ($env:BASALT_CUDA_ROOT) { $env:BASALT_CUDA_ROOT } else { 'C:/AI/tools/basalt-sdk/cuda' }),
    [ValidateRange(1, 128)]
    [int]$Jobs = [Environment]::ProcessorCount
)

$ErrorActionPreference = 'Stop'

if (-not $BuildDir) {
    $BuildDir = Join-Path $SourceDir 'build-win-arm64-cuda135'
}
if (-not (Test-Path -LiteralPath (Join-Path $SourceDir 'CMakeLists.txt') -PathType Leaf)) {
    throw "Basalt source tree not found: $SourceDir"
}
if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne [System.Runtime.InteropServices.Architecture]::Arm64) {
    throw 'Run this build on Windows ARM64.'
}
if ($env:VSCMD_ARG_TGT_ARCH -ine 'arm64') {
    throw 'Open an ARM64 Visual Studio Developer PowerShell before building.'
}

$cmake = Get-Command cmake -ErrorAction Stop
$ninja = Get-Command ninja -ErrorAction Stop
$cl = Get-Command cl -ErrorAction Stop
$nvccPath = Join-Path $CudaRoot 'bin/nvcc.exe'
if (-not (Test-Path -LiteralPath $nvccPath -PathType Leaf)) {
    throw "CUDA compiler not found: $nvccPath"
}

$nvccOutput = (& $nvccPath --version 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0 -or $nvccOutput -notmatch 'release 13\.5') {
    throw "CUDA Toolkit 13.5 is required. Compiler reported: $nvccOutput"
}
$cmakeVersion = (& $cmake.Source --version 2>&1 | Select-Object -First 1)
if ($cmakeVersion -notmatch '(\d+)\.(\d+)\.') {
    throw "Cannot parse CMake version: $cmakeVersion"
}
$major = [int]$Matches[1]
$minor = [int]$Matches[2]
if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 24)) {
    throw "CMake 3.24 or newer is required. Found: $cmakeVersion"
}

Write-Host "Using MSVC: $($cl.Source)"
Write-Host "Using Ninja: $($ninja.Source)"
Write-Host "Using CUDA: $nvccPath"

& $cmake.Source -S $SourceDir -B $BuildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_CUDA_COMPILER=$nvccPath" `
    "-DCUDAToolkit_ROOT=$CudaRoot" `
    -DCMAKE_CUDA_ARCHITECTURES=121 `
    -DBASALT_MODELS=all `
    -DBUILD_TESTING=ON
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE"
}

& $cmake.Source --build $BuildDir --parallel $Jobs
if ($LASTEXITCODE -ne 0) {
    throw "Basalt build failed with exit code $LASTEXITCODE"
}
