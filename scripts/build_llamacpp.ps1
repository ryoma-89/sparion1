# Build llama.cpp (CPU only) on Windows with the CMake + Ninja bundled with Visual Studio (no admin rights needed).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_llamacpp.ps1 -Src <path-to-llama.cpp> [-Vs <VS install dir>] [-Jobs 8]
# Targets: llama-quantize, llama-bench, llama-server, llama-perplexity, llama-completion, llama-tokenize. GPU backends OFF.
# On Linux/macOS use the upstream instructions instead: cmake -B build -DGGML_NATIVE=ON && cmake --build build --config Release -j
# ASCII only (Windows PowerShell 5.1).
param(
    [Parameter(Mandatory = $true)][string]$Src,
    [string]$Vs = "",
    [int]$Jobs = 8
)
if ($Vs -eq "") {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { Write-Output "vswhere not found; pass -Vs <Visual Studio install dir>"; exit 1 }
    $Vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
$bld = Join-Path $Src "build"
$cmake = "$Vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ninja = "$Vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
$log = Join-Path $bld "build.log"
New-Item -ItemType Directory -Force $bld | Out-Null
$cfg = "`"$cmake`" -S `"$Src`" -B `"$bld`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$ninja`" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF"
$bt = "`"$cmake`" --build `"$bld`" --config Release -j $Jobs --target llama-quantize llama-bench llama-server llama-perplexity llama-completion llama-tokenize"
cmd /c "`"$Vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && $cfg && $bt" 2>&1 | Out-File -Encoding utf8 $log
$code = $LASTEXITCODE
Get-Content $log -Tail 5
if ($code -ne 0) { Write-Output "BUILD FAILED exit=$code (log: $log)"; exit 1 }
Get-ChildItem "$bld\bin\*.exe" | Select-Object Name, Length
Write-Output "BUILD OK (set LLAMA_CPP_BIN=$bld\bin)"
