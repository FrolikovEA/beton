@echo off
rem Standalone HIP build of one source file for gfx1200: build_roof.cmd <src.cpp> <out.exe> [extra clang flags]
setlocal EnableDelayedExpansion
set "SRC=%~dp0..\.."
set "ROCM_VENV=%SRC%\.rocm-win"
for /f "delims=" %%R in ('"%ROCM_VENV%\Scripts\rocm-sdk.exe" path --root') do set "ROCM=%%R"
set "BITCODE=%ROCM:\=/%/lib/llvm/amdgcn/bitcode"
set "VSWHERE=C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS="
for /f "delims=" %%V in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%V"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"
set "IN=%~1"
set "OUT=%~2"
shift
shift
"%ROCM%\lib\llvm\bin\clang++.exe" -x hip --offload-arch=gfx1200 -O3 -std=c++17 --rocm-path="%ROCM%" --rocm-device-lib-path="%BITCODE%" %1 %2 %3 %4 %5 "%IN%" -o "%OUT%" -L"%ROCM%\lib" -lamdhip64 || exit /b 1
echo COMPILE_OK
