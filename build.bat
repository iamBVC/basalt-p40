@echo off
setlocal
set "source=."
set "build_dir=build-p40"
set "target=--target basalt"
set "model=-DBASALT_MODELS=qwen4exp"
set "pull=1"
set "tests=0"

:parse
if "%~1"=="" goto configure
if /i "%~1"=="--help" goto usage
if /i "%~1"=="--no-pull" (
    set "pull=0"
    shift /1
    goto parse
)
if /i "%~1"=="--tests" (
    set "source=tests/models/qwen4exp/pascal"
    set "build_dir=build-p40-tests"
    set "target="
    set "model="
    set "tests=1"
    shift /1
    goto parse
)
echo Unknown argument: %~1 >&2
exit /b 2

:usage
echo Usage: build.bat [--tests] [--no-pull]
echo   Default: build the experimental Qwen4 engine for CUDA 12.9 and sm_61.
echo   --tests: build and run the standalone Pascal tests on the selected CUDA device.
echo   --no-pull: use the current checkout without updating it.
echo   Set BASALT_CUDA_PATH to override CUDA toolkit detection.
exit /b 0

:configure
pushd "%~dp0" || exit /b 1
if "%pull%"=="1" (
    where git.exe >nul 2>nul || (
        echo Git is required for the update. >&2
        goto failed
    )
    git branch --show-current >nul || goto failed
    git rev-parse --verify "@{upstream}" >nul 2>nul
    if errorlevel 1 (
        echo No upstream configured for this branch. Building the local checkout.
    ) else (
        git pull --ff-only || goto failed
    )
)

if not defined BASALT_CUDA_PATH if defined CUDA_PATH_V12_9 set "BASALT_CUDA_PATH=%CUDA_PATH_V12_9%"
if not defined BASALT_CUDA_PATH if exist "..\Strata\CUDA\bin\nvcc.exe" for %%I in ("..\Strata\CUDA") do set "BASALT_CUDA_PATH=%%~fI"
if not defined BASALT_CUDA_PATH if exist "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe" set "BASALT_CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not defined BASALT_CUDA_PATH set "BASALT_CUDA_PATH=%CUDA_PATH%"
if not exist "%BASALT_CUDA_PATH%\bin\nvcc.exe" (
    echo CUDA toolkit not found. Set BASALT_CUDA_PATH to the CUDA 12.9 toolkit directory. >&2
    goto failed
)
"%BASALT_CUDA_PATH%\bin\nvcc.exe" --version | findstr /c:"release 12.9," >nul
if errorlevel 1 (
    echo This build requires a CUDA 12.9 toolkit. Check BASALT_CUDA_PATH. >&2
    goto failed
)
set "CUDA_PATH=%BASALT_CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"

where cl.exe >nul 2>nul
if errorlevel 1 (
    call :visual_studio || goto failed
)
if exist "%VSINSTALLDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" set "PATH=%VSINSTALLDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
if defined VSINSTALLDIR set "PATH=%PATH%;%VSINSTALLDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
where cmake.exe >nul 2>nul || (
    echo CMake 3.24 or newer is required. >&2
    goto failed
)
where ninja.exe >nul 2>nul || (
    echo Ninja is required. Add it to PATH or install the Visual Studio CMake tools. >&2
    goto failed
)

if not defined CMAKE_BUILD_PARALLEL_LEVEL set "CMAKE_BUILD_PARALLEL_LEVEL=4"
cmake -S "%source%" -B "%build_dir%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61 "-DCMAKE_CUDA_COMPILER=%CUDA_PATH:\=/%/bin/nvcc.exe" %model% || goto failed
cmake --build "%build_dir%" %target% || goto failed
if "%tests%"=="1" (
    ctest --test-dir "%build_dir%" --output-on-failure || goto failed
)
popd
exit /b 0

:visual_studio
set "vs="
set "vs_installer=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
if not exist "%vs_installer%\vswhere.exe" goto no_visual_studio
pushd "%vs_installer%" || exit /b 1
for /f "delims=" %%I in ('.\vswhere.exe -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "vs=%%I"
popd
if not defined vs goto no_visual_studio
call "%vs%\VC\Auxiliary\Build\vcvars64.bat"
exit /b %errorlevel%

:no_visual_studio
echo Visual Studio 2022 with the C++ toolchain is required. >&2
exit /b 1

:failed
popd
exit /b 1
