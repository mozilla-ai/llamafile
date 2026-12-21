@echo off
setlocal enabledelayedexpansion
:: Compiles distributable DLL for Vulkan GPU support
::
:: Requires the Vulkan SDK (LunarG) for the headers and vulkan-1.lib, plus
:: CMake 3.22.1 or newer and Python 3: the DLL embeds Shaderc, built here from
:: the sources pinned by llama.cpp (downloaded on the first build, or taken
:: from SHADERC_SOURCE_DIR, a Shaderc checkout populated with
:: utils\git-sync-deps). Shader variants are compiled from the embedded GLSL
:: the first time a device needs them.
:: The artifact will depend on vulkan-1.dll (provided by GPU drivers).
::
:: Usage:
::   llamafile\vulkan.bat              Build ggml-vulkan.dll
::   llamafile\vulkan.bat --clean      Clean and rebuild
::   llamafile\vulkan.bat -j8          Use 8 parallel jobs
::   llamafile\vulkan.bat --output X   Specify output path
::
:: Output: ggml-vulkan.dll in the repo root (default)

:: -------- directories --------
:: Capture %~dp0 BEFORE any goto (goto corrupts %~dp0 in batch)
for %%I in ("%~dp0.") do set "LLAMAFILE_DIR=%%~fI"
for %%I in ("%~dp0..") do set "REPO_DIR=%%~fI"

:: -------- parse arguments --------
set "CLEAN=0"
set "OUTPUT="
set "JOBS=%NUMBER_OF_PROCESSORS%"
if not defined JOBS set "JOBS=4"

:parse_args
if "%~1"=="" goto done_args
if /i "%~1"=="--clean"  (set "CLEAN=1"     & shift & goto parse_args)
if /i "%~1"=="--output" (set "OUTPUT=%~2"   & shift & shift & goto parse_args)
if /i "%~1"=="--help" (
    echo Usage: vulkan.bat [-jN] [--clean] [--output PATH]
    exit /b 0
)
:: Handle -jN
set "ARG=%~1"
if "!ARG:~0,2!"=="-j" (
    set "JOBS=!ARG:~2!"
    shift
    goto parse_args
)
echo Unknown option: %~1
exit /b 1
:done_args

set "LLAMA_CPP_DIR=%REPO_DIR%\llama.cpp"
set "GGML_SRC_DIR=%LLAMA_CPP_DIR%\ggml\src"
set "GGML_INC_DIR=%LLAMA_CPP_DIR%\ggml\include"
set "GGML_VULKAN_DIR=%LLAMA_CPP_DIR%\ggml\src\ggml-vulkan"
set "SHADERS_DIR=%GGML_VULKAN_DIR%\vulkan-shaders"

if not exist "%GGML_VULKAN_DIR%" (
    echo Error: Vulkan source directory not found: %GGML_VULKAN_DIR%
    exit /b 1
)

:: -------- build configuration --------
set "BUILD_DIR=%USERPROFILE%\.cache\llamafile-vulkan-build"
set "SHADERC_DIR=%BUILD_DIR%\vk-shaderc"
set "SHADERC_CMAKE_DIR=%GGML_VULKAN_DIR%\cmake\shaderc"
set "SHADERC_LIB=%SHADERC_DIR%\lib\Release\shaderc_combined.lib"
if "%OUTPUT%"=="" set "OUTPUT=%REPO_DIR%\ggml-vulkan.dll"

:: -------- clean --------
if "%CLEAN%"=="1" (
    if exist "%BUILD_DIR%" (
        echo Cleaning build directory...
        rmdir /s /q "%BUILD_DIR%"
    )
)
if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"

:: -------- find Vulkan SDK --------
if not defined VULKAN_SDK (
    for /d %%d in ("C:\VulkanSDK\*") do set "VULKAN_SDK=%%d"
)
if not defined VULKAN_SDK (
    echo Error: VULKAN_SDK not set and Vulkan SDK not found in C:\VulkanSDK\
    echo Please install the Vulkan SDK from https://vulkan.lunarg.com/
    exit /b 1
)

if not exist "%VULKAN_SDK%\Lib\vulkan-1.lib" (
    echo Error: vulkan-1.lib not found at %VULKAN_SDK%\Lib\
    exit /b 1
)

:: -------- record the toolchain --------
set "SHADERC_ORIGIN=unknown"
if defined SHADERC_SOURCE_DIR (
    set "SHADERC_ORIGIN=%SHADERC_SOURCE_DIR%"
) else (
    for /f "tokens=6 delims=/" %%a in ('findstr /c:"google/shaderc/tar.gz/" "%SHADERC_CMAKE_DIR%\sources.json" 2^>nul') do set "SHADERC_REV=%%a"
    if defined SHADERC_REV set "SHADERC_ORIGIN=google/shaderc@!SHADERC_REV:~0,40!"
)
set "VK_HEADER_FILE=%VULKAN_SDK%\Include\vulkan\vulkan_core.h"
set "VK_HEADER_VERSION="
for /f "tokens=3" %%v in ('findstr /r /c:"^#define VK_HEADER_VERSION " "%VK_HEADER_FILE%" 2^>nul') do set "VK_HEADER_VERSION=%%v"

:: -------- find Visual Studio / Build Tools --------
where cl >nul 2>&1
if errorlevel 1 (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if not exist "!VSWHERE!" (
        echo Error: cl.exe not found in PATH and vswhere.exe not found
        echo Please run from a Visual Studio Developer Command Prompt
        exit /b 1
    )
    for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VS_PATH=%%i"
    )
    if not defined VS_PATH (
        echo Error: Visual Studio with C++ tools not found
        exit /b 1
    )
    call "!VS_PATH!\VC\Auxiliary\Build\vcvarsall.bat" x64
)

:: -------- build parallel job runner --------
set "PARALLEL=%BUILD_DIR%\parallel.exe"
if not exist "%PARALLEL%" (
    echo Building parallel job runner...
    cl /nologo /O2 /Fe:"%PARALLEL%" "%LLAMAFILE_DIR%\parallel.c"
    if errorlevel 1 (echo Error: failed to build parallel.exe & exit /b 1)
    del /q parallel.obj 2>nul
    echo.
)

:: -------- find CMake and Python (the Shaderc build needs both) --------
where cmake >nul 2>&1
if errorlevel 1 (
    echo Error: cmake not found in PATH. It builds the Shaderc library the DLL embeds.
    echo Install CMake 3.22.1 or newer, or the Visual Studio "C++ CMake tools for Windows" component.
    exit /b 1
)
where python >nul 2>&1
if errorlevel 1 (
    where python3 >nul 2>&1
    if errorlevel 1 (
        echo Error: python not found in PATH. The Shaderc build requires Python 3.
        exit /b 1
    )
)

:: -------- extract GGML version --------
set "GGML_VERSION=unknown"
set "GGML_COMMIT=unknown"
set "CMAKE_FILE=%LLAMA_CPP_DIR%\ggml\CMakeLists.txt"
if exist "%CMAKE_FILE%" (
    for /f "tokens=2 delims=()" %%a in ('findstr /c:"set(GGML_VERSION_MAJOR" "%CMAKE_FILE%"') do (
        for /f "tokens=2" %%v in ("%%a") do set "GGML_VER_MAJOR=%%v"
    )
    for /f "tokens=2 delims=()" %%a in ('findstr /c:"set(GGML_VERSION_MINOR" "%CMAKE_FILE%"') do (
        for /f "tokens=2" %%v in ("%%a") do set "GGML_VER_MINOR=%%v"
    )
    for /f "tokens=2 delims=()" %%a in ('findstr /c:"set(GGML_VERSION_PATCH" "%CMAKE_FILE%"') do (
        for /f "tokens=2" %%v in ("%%a") do set "GGML_VER_PATCH=%%v"
    )
    set "GGML_VERSION=!GGML_VER_MAJOR!.!GGML_VER_MINOR!.!GGML_VER_PATCH!"
)
pushd "%LLAMA_CPP_DIR%\ggml" 2>nul && (
    for /f %%h in ('git rev-parse --short HEAD 2^>nul') do set "GGML_COMMIT=%%h"
    popd
)

echo Building ggml-vulkan.dll...
echo   Version:    !GGML_VERSION! (commit: !GGML_COMMIT!)
echo   Source:     %GGML_VULKAN_DIR%
echo   Output:     %OUTPUT%
echo   Build:      %BUILD_DIR%
echo   Jobs:       %JOBS%
echo   Vulkan SDK: %VULKAN_SDK%
echo   Shaderc:    !SHADERC_ORIGIN!
if defined VK_HEADER_VERSION (echo   Headers:    VK_HEADER_VERSION !VK_HEADER_VERSION! from !VK_HEADER_FILE!) else (echo   Headers:    VK_HEADER_VERSION unknown - could not parse !VK_HEADER_FILE!)
echo.

:: ========================================================================
:: Phase 1: Build Shaderc
:: ========================================================================
:: Driven by llama.cpp's own cmake\shaderc project, so the DLL gets the
:: Shaderc, glslang and SPIRV-Tools revisions upstream builds and tests with.
:: /MT below needs the static CRT in Shaderc too.
echo Phase 1: Building Shaderc...

set "SHADERC_ARGS=-S "%SHADERC_CMAKE_DIR%" -B "%SHADERC_DIR%" -DCMAKE_BUILD_TYPE=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"
if defined SHADERC_SOURCE_DIR set "SHADERC_ARGS=!SHADERC_ARGS! -DGGML_VULKAN_SHADERC_SOURCE_DIR="!SHADERC_SOURCE_DIR:\=/!""

cmake !SHADERC_ARGS! > "%BUILD_DIR%\shaderc-configure.log" 2>&1
if errorlevel 1 (
    echo Error: configuring Shaderc failed, see %BUILD_DIR%\shaderc-configure.log
    exit /b 1
)
cmake --build "%SHADERC_DIR%" --config Release -j %JOBS% > "%BUILD_DIR%\shaderc-build.log" 2>&1
if errorlevel 1 (
    echo Error: building Shaderc failed, see %BUILD_DIR%\shaderc-build.log
    exit /b 1
)
if not exist "%SHADERC_LIB%" (
    echo Error: %SHADERC_LIB% was not built, see %BUILD_DIR%\shaderc-build.log
    exit /b 1
)
for %%f in ("%SHADERC_LIB%") do echo   %%~zf bytes %%~ff
echo.

:: ========================================================================
:: Phase 2: Build vulkan-shaders-gen.exe and generate the shader variants
:: ========================================================================
:: The generator writes one recipe per shader variant (source file, SPIR-V
:: version, macro definitions); ggml_vk_compile_shader() compiles a recipe on
:: first use.
echo Phase 2: Generating shader variants...

set "SHADERS_GEN=%BUILD_DIR%\vulkan-shaders-gen.exe"
set "SHADERS_GEN_SRC=%SHADERS_DIR%\vulkan-shaders-gen.cpp"
set "SHADERS_HPP=%BUILD_DIR%\ggml-vulkan-shaders.hpp"
set "SHADER_VARIANTS_CPP=%BUILD_DIR%\ggml-vulkan-shader-variants.cpp"

if not exist "%SHADERS_GEN%" (
    echo   Compiling vulkan-shaders-gen.cpp...
    cl /nologo /EHsc /O2 /std:c++17 /Fe:"%SHADERS_GEN%" "%SHADERS_GEN_SRC%"
    if errorlevel 1 (echo Error: failed to build vulkan-shaders-gen.exe & exit /b 1)
    :: Clean up .obj left by cl
    del /q vulkan-shaders-gen.obj 2>nul
) else (
    echo   vulkan-shaders-gen.exe is up to date
)

set "GENERATE_VARIANTS=0"
if not exist "%SHADERS_HPP%" set "GENERATE_VARIANTS=1"
if not exist "%SHADER_VARIANTS_CPP%" set "GENERATE_VARIANTS=1"
if "!GENERATE_VARIANTS!"=="1" (
    echo   Generating ggml-vulkan-shaders.hpp and ggml-vulkan-shader-variants.cpp...
    "%SHADERS_GEN%" "%SHADERS_HPP%" "%SHADER_VARIANTS_CPP%"
    if errorlevel 1 (echo Error: failed to generate the shader variants & exit /b 1)
) else (
    echo   Shader variants already exist
)
echo.

:: ========================================================================
:: Phase 3: Embed the shader sources
:: ========================================================================
echo Phase 3: Embedding shader sources...

set "SHADER_SOURCES_CPP=%BUILD_DIR%\ggml-vulkan-shader-sources.cpp"
set "EMBED_INPUT_DIR=%SHADERS_DIR:\=/%"
set "EMBED_OUTPUT=%SHADER_SOURCES_CPP:\=/%"
if not exist "%SHADER_SOURCES_CPP%" (
    echo   Generating ggml-vulkan-shader-sources.cpp...
    cmake -DINPUT_DIR="%EMBED_INPUT_DIR%" -DOUTPUT="%EMBED_OUTPUT%" -P "%GGML_VULKAN_DIR%\cmake\embed-shader-sources.cmake"
    if errorlevel 1 (echo Error: failed to embed the shader sources & exit /b 1)
) else (
    echo   Shader sources already embedded
)
echo.

:: ========================================================================
:: Phase 4: Compile the backend sources
:: ========================================================================
:: Since b11100 the backend is split over several translation units
:: (ggml-vulkan.cpp plus ggml-vulkan-buffers.cpp, ggml-vulkan-shaderc.cpp, ...),
:: so compile every .cpp at the top of ggml-vulkan\ rather than naming one,
:: plus the two generated files. vulkan-shaders\ is a subdirectory, so the
:: wildcard leaves it alone.
echo Phase 4: Compiling backend sources...

set "CXX_FLAGS=/c /nologo /EHsc /O2 /GR /MT /std:c++17 /Zc:preprocessor"
set "CXX_FLAGS=%CXX_FLAGS% /I"%GGML_INC_DIR%" /I"%GGML_SRC_DIR%" /I"%GGML_VULKAN_DIR%" /I"%BUILD_DIR%""
set "CXX_FLAGS=%CXX_FLAGS% /I"%SHADERC_DIR%\include" /I"%VULKAN_SDK%\Include""
set "CXX_FLAGS=%CXX_FLAGS% /DNDEBUG /DGGML_BUILD=1 /DGGML_SHARED=1 /DGGML_BACKEND_SHARED=1 /DGGML_BACKEND_BUILD=1 /DGGML_MULTIPLATFORM"

set "CPP_CMD_FILE=%BUILD_DIR%\cpp_cmds.txt"
type nul > "%CPP_CMD_FILE%"
set /a CPP_CMD_COUNT=0

for %%f in ("%GGML_VULKAN_DIR%\*.cpp" "%SHADER_VARIANTS_CPP%" "%SHADER_SOURCES_CPP%") do (
    set "BASE=%%~nf"
    set "OBJ=%BUILD_DIR%\!BASE!.obj"
    if not exist "!OBJ!" (
        echo !BASE!:::cl %CXX_FLAGS% /Fo"!OBJ!" "%%~f">> "%CPP_CMD_FILE%"
        set /a CPP_CMD_COUNT+=1
    )
)

if !CPP_CMD_COUNT! gtr 0 (
    echo   Compiling !CPP_CMD_COUNT! backend sources with %JOBS% parallel jobs...
    "%PARALLEL%" -j%JOBS% "%CPP_CMD_FILE%"
    if errorlevel 1 (
        echo Error: backend compilation failed
        exit /b 1
    )
) else (
    echo   All backend sources up to date.
)
echo.

:: ========================================================================
:: Phase 5: Compile core GGML sources
:: ========================================================================
echo Phase 5: Compiling core GGML sources...

set "HOST_FLAGS=/nologo /EHsc /O2 /GR /MT /Zc:preprocessor /DNDEBUG"
set "HOST_FLAGS=%HOST_FLAGS% /DGGML_BUILD=1 /DGGML_SHARED=1 /DGGML_BACKEND_SHARED=1 /DGGML_BACKEND_BUILD=1 /DGGML_MULTIPLATFORM"
set "HOST_FLAGS=%HOST_FLAGS% /DGGML_VERSION=\"!GGML_VERSION!\" /DGGML_COMMIT=\"!GGML_COMMIT!\""
set "HOST_FLAGS=%HOST_FLAGS% /I"%GGML_INC_DIR%" /I"%GGML_SRC_DIR%""

:: C sources
for %%f in (ggml.c ggml-alloc.c ggml-quants.c) do (
    set "SRC=%GGML_SRC_DIR%\%%f"
    set "BASE=%%~nf"
    set "OBJ=%BUILD_DIR%\ggml-core-!BASE!.obj"
    if not exist "!OBJ!" (
        echo   Compiling: %%f
        cl /c %HOST_FLAGS% /Fo"!OBJ!" "!SRC!"
        if errorlevel 1 (echo Error compiling %%f & exit /b 1)
    ) else (
        echo   Skipping: %%f (up to date^)
    )
)

:: C++ sources
for %%f in (ggml-backend.cpp ggml-backend-meta.cpp ggml-threading.cpp) do (
    set "SRC=%GGML_SRC_DIR%\%%f"
    set "BASE=%%~nf"
    set "OBJ=%BUILD_DIR%\ggml-core-!BASE!.obj"
    if not exist "!OBJ!" (
        echo   Compiling: %%f
        cl /c %HOST_FLAGS% /std:c++17 /Fo"!OBJ!" "!SRC!"
        if errorlevel 1 (echo Error compiling %%f & exit /b 1)
    ) else (
        echo   Skipping: %%f (up to date^)
    )
)

echo.

:: ========================================================================
:: Phase 6: Link ggml-vulkan.dll
:: ========================================================================
echo Phase 6: Linking ggml-vulkan.dll...

:: Collect all .obj files into a response file (command line too long for cmd.exe)
set "LINK_RSP=%BUILD_DIR%\link_objects.rsp"
type nul > "%LINK_RSP%"
for %%f in ("%BUILD_DIR%\ggml-vulkan*.obj" "%BUILD_DIR%\ggml-core-*.obj") do echo "%%f">> "%LINK_RSP%"

link /nologo /DLL /OUT:"%OUTPUT%" @"%LINK_RSP%" "%SHADERC_LIB%" vulkan-1.lib /LIBPATH:"%VULKAN_SDK%\Lib"
if errorlevel 1 (
    echo Error: linking failed
    exit /b 1
)

echo.
echo Successfully built: %OUTPUT%
for %%f in ("%OUTPUT%") do echo   Size: %%~zf bytes
echo.
echo Toolchain:
echo   Shaderc:         !SHADERC_ORIGIN!
if defined VK_HEADER_VERSION (echo   Vulkan headers:  VK_HEADER_VERSION !VK_HEADER_VERSION! from !VK_HEADER_FILE!) else (echo   Vulkan headers:  VK_HEADER_VERSION unknown - could not parse !VK_HEADER_FILE!)
echo.

endlocal
exit /b 0
