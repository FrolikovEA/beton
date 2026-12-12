@echo off
setlocal EnableDelayedExpansion
set "SRC=%~dp0..\.."
for /f "delims=" %%R in ('"%SRC%\.rocm-win\Scripts\rocm-sdk.exe" path --root') do set "ROCM=%%R"
set "BITCODE=%ROCM:\=/%/lib/llvm/amdgcn/bitcode"
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"
set "E=%SRC%\engine"
"%ROCM%\lib\llvm\bin\clang++.exe" -x hip --offload-arch=gfx1200 -O3 -DNDEBUG -std=c++20 --rocm-path="%ROCM%" --rocm-device-lib-path="%BITCODE%" ^
  -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 ^
  -I"%E%\third_party\ggml" -I"%E%\include" -I"%E%\include\strata\hip_compat" -include "%E%\include\strata\hip_compat\cuda_runtime.h" ^
  -Wno-unused-function -Wno-unused-variable -Wno-unused-parameter %EXTRA% %3 %4 "%~1" -o "%~2" -L"%ROCM%\lib" -lamdhip64 || exit /b 1
echo COMPILE_OK
