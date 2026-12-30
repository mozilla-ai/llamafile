#!/bin/bash
#
# Vulkan build script for llamafile (parallel compilation)
#
# This script compiles the GGML Vulkan backend into a shared library.
# Unlike CUDA/ROCm, Vulkan uses standard C++ compilers (g++/clang++),
# not vendor-specific compilers.
#
# Build process:
#   1. Build Shaderc (libshaderc_combined.a) from the sources pinned by
#      llama.cpp, with CMake
#   2. Build vulkan-shaders-gen and generate the shader variant recipes
#   3. Embed the GLSL shader sources in a C++ file
#   4. Compile the ggml-vulkan backend sources with the generated files
#   5. Compile core GGML sources
#   6. Link into ggml-vulkan.so
#
# The module carries its own shader compiler: every shader variant is
# compiled from the embedded GLSL the first time a device needs it, so the
# shader extensions it can use do not depend on the build host's toolchain.
#
# Requirements:
#   - C++17 compatible compiler (g++ or clang++)
#   - CMake 3.22.1 or newer and Python 3 (for the Shaderc build)
#   - Network access on the first build, to download the pinned Shaderc,
#     glslang, SPIRV-Tools and SPIRV-Headers sources; or SHADERC_SOURCE_DIR
#     pointing at a Shaderc checkout populated with utils/git-sync-deps
#   - Vulkan headers (vulkan/vulkan.hpp) and libvulkan development files
#
# Usage:
#   ./vulkan.sh              # Build with auto-detected parallelism
#   ./vulkan.sh -j16         # Build with 16 parallel jobs
#   ./vulkan.sh --clean      # Clean and rebuild
#   ./vulkan.sh --output /path/to/output.so
#
# Output: ~/ggml-vulkan.so (default)
#

set -e

# Source shared build functions
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/build-functions.sh"

# Parse arguments (sets JOBS, CLEAN)
parse_build_args "$@"

#
# Vulkan-specific configuration
#

# Determine library extension based on platform
# Cosmopolitan's cosmo_dlopen expects .dylib on macOS, .so on Linux
if [ "$(uname -s)" = "Darwin" ]; then
    DSO_EXT="dylib"
else
    DSO_EXT="so"
fi

OUTPUT="${OUTPUT:-${HOME}/ggml-vulkan.${DSO_EXT}}"

# Find compilers
CXX="${CXX:-$(command -v g++ 2>/dev/null || command -v clang++ 2>/dev/null)}"
CC="${CC:-$(command -v gcc 2>/dev/null || command -v clang 2>/dev/null)}"

if [ -z "$CXX" ]; then
    echo "Error: No C++ compiler found (g++ or clang++)"
    exit 1
fi

# The Shaderc build needs CMake and Python 3
CMAKE="${CMAKE:-$(command -v cmake 2>/dev/null)}"
if [ -z "$CMAKE" ]; then
    echo "Error: cmake not found. It builds the Shaderc library the module embeds."
    exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 not found. The Shaderc build (SPIRV-Tools) requires it."
    exit 1
fi

# Find the Vulkan headers. The SPIR-V headers and the Shaderc headers come from
# the Shaderc build below.
VULKAN_INCLUDE=""
for base in "$VULKAN_SDK/include" /usr/include /usr/local/include /opt/homebrew/include; do
    if [ -f "$base/vulkan/vulkan.hpp" ]; then
        VULKAN_INCLUDE="-I$base"
        break
    fi
done
if [ -z "$VULKAN_INCLUDE" ]; then
    echo "Error: Vulkan headers not found (vulkan/vulkan.hpp)."
    echo "  Linux (Ubuntu/Debian): sudo apt install libvulkan-dev"
    echo "  Linux (Fedora): sudo dnf install vulkan-headers vulkan-loader-devel"
    echo "  Linux (Arch): sudo pacman -S vulkan-headers vulkan-icd-loader"
    echo "  macOS: brew install vulkan-headers vulkan-loader molten-vk"
    echo "  Or install the LunarG Vulkan SDK and set VULKAN_SDK."
    exit 1
fi

# Directory setup
LLAMAFILE_DIR="$SCRIPT_DIR"
LLAMA_CPP_DIR="$SCRIPT_DIR/../llama.cpp"
GGML_VULKAN_DIR="$LLAMA_CPP_DIR/ggml/src/ggml-vulkan"
SHADERS_DIR="$GGML_VULKAN_DIR/vulkan-shaders"

if [ ! -d "$GGML_VULKAN_DIR" ]; then
    echo "Error: Vulkan source directory not found: $GGML_VULKAN_DIR"
    exit 1
fi

# Get version info (sets GGML_VERSION, GGML_COMMIT)
get_ggml_version "$LLAMA_CPP_DIR"

# Build directory
BUILD_DIR="${HOME}/.cache/llamafile-vulkan-build"
setup_build_dir "$BUILD_DIR" "$CLEAN"

SHADERC_DIR="$BUILD_DIR/vk-shaderc"
SHADERC_CMAKE_DIR="$GGML_VULKAN_DIR/cmake/shaderc"
SHADERC_LIB="$SHADERC_DIR/lib/Release/libshaderc_combined.a"

if [ -n "$SHADERC_SOURCE_DIR" ]; then
    SHADERC_ORIGIN="$SHADERC_SOURCE_DIR"
else
    SHADERC_ORIGIN=$(sed -n 's|.*google/shaderc/tar.gz/\([0-9a-f]*\)".*|google/shaderc@\1|p' \
        "$SHADERC_CMAKE_DIR/sources.json" 2>/dev/null)
fi
VK_HEADER_FILE="${VULKAN_INCLUDE#-I}/vulkan/vulkan_core.h"
VK_HEADER_VERSION=$(grep -m1 'define VK_HEADER_VERSION ' "$VK_HEADER_FILE" 2>/dev/null | awk '{print $3}' || true)

echo "Building ggml-vulkan.so (parallel)..."
echo "  Version: $GGML_VERSION (commit: $GGML_COMMIT)"
echo "  Source:  $GGML_VULKAN_DIR"
echo "  Output:  $OUTPUT"
echo "  Build:   $BUILD_DIR"
echo "  Jobs:    $JOBS"
echo "  CXX:     $CXX"
echo "  Shaderc: ${SHADERC_ORIGIN:-unknown}"
echo "  Vulkan headers: VK_HEADER_VERSION ${VK_HEADER_VERSION:-unknown} ($VK_HEADER_FILE)"
echo ""

START_TIME=$(date +%s)

#
# Phase 1: Build Shaderc
#
# Driven by llama.cpp's own cmake/shaderc project, so the module gets the
# Shaderc, glslang and SPIRV-Tools revisions upstream builds and tests with.
#
echo "Phase 1: Building Shaderc..."

SHADERC_CMAKE_ARGS=(
    -S "$SHADERC_CMAKE_DIR"
    -B "$SHADERC_DIR"
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CXX_COMPILER="$CXX"
    -DGGML_VK_SHADERC_ARCHIVE_PREFIX=lib
)
if [ -n "$CC" ]; then
    SHADERC_CMAKE_ARGS+=(-DCMAKE_C_COMPILER="$CC")
fi
if [ -n "$SHADERC_SOURCE_DIR" ]; then
    SHADERC_CMAKE_ARGS+=(-DGGML_VULKAN_SHADERC_SOURCE_DIR="$SHADERC_SOURCE_DIR")
fi
"$CMAKE" "${SHADERC_CMAKE_ARGS[@]}" > "$BUILD_DIR/shaderc-configure.log" 2>&1 || {
    tail -n 40 "$BUILD_DIR/shaderc-configure.log"
    echo "Error: configuring Shaderc failed (full log: $BUILD_DIR/shaderc-configure.log)"
    exit 1
}
"$CMAKE" --build "$SHADERC_DIR" --config Release -j "$JOBS" > "$BUILD_DIR/shaderc-build.log" 2>&1 || {
    tail -n 40 "$BUILD_DIR/shaderc-build.log"
    echo "Error: building Shaderc failed (full log: $BUILD_DIR/shaderc-build.log)"
    exit 1
}
if [ ! -f "$SHADERC_LIB" ]; then
    echo "Error: $SHADERC_LIB was not built (see $BUILD_DIR/shaderc-build.log)"
    exit 1
fi
echo "  $(ls -lh "$SHADERC_LIB" | awk '{print $5}') $SHADERC_LIB"

SHADERC_TIME=$(date +%s)
echo "Shaderc build took $((SHADERC_TIME - START_TIME)) seconds"

#
# Phase 2: Build vulkan-shaders-gen and generate the shader variant recipes
#
# The generator writes one recipe per shader variant (source file, SPIR-V
# version, macro definitions); ggml_vk_compile_shader() compiles a recipe on
# first use.
#
echo ""
echo "Phase 2: Generating shader variants..."

SHADERS_GEN_SRC="$SHADERS_DIR/vulkan-shaders-gen.cpp"
SHADERS_GEN_BIN="$BUILD_DIR/vulkan-shaders-gen"
SHADERS_HPP="$BUILD_DIR/ggml-vulkan-shaders.hpp"
SHADER_VARIANTS_CPP="$BUILD_DIR/ggml-vulkan-shader-variants.cpp"

if [ ! -f "$SHADERS_GEN_BIN" ] || [ "$SHADERS_GEN_SRC" -nt "$SHADERS_GEN_BIN" ]; then
    echo "  Compiling vulkan-shaders-gen.cpp..."
    $CXX -std=c++17 -O2 -o "$SHADERS_GEN_BIN" "$SHADERS_GEN_SRC" -lpthread
else
    echo "  vulkan-shaders-gen is up to date"
fi

if [ ! -f "$SHADERS_HPP" ] || [ ! -f "$SHADER_VARIANTS_CPP" ] || [ "$SHADERS_GEN_BIN" -nt "$SHADERS_HPP" ]; then
    echo "  Generating ggml-vulkan-shaders.hpp and ggml-vulkan-shader-variants.cpp..."
    "$SHADERS_GEN_BIN" "$SHADERS_HPP" "$SHADER_VARIANTS_CPP"
else
    echo "  Shader variants are up to date"
fi

#
# Phase 3: Embed the shader sources
#
echo ""
echo "Phase 3: Embedding shader sources..."

SHADER_SOURCES_CPP="$BUILD_DIR/ggml-vulkan-shader-sources.cpp"
NUM_SHADERS=$(find "$SHADERS_DIR" -maxdepth 1 \( -name "*.comp" -o -name "*.glsl" \) -type f | wc -l | tr -d ' ')
"$CMAKE" -DINPUT_DIR="$SHADERS_DIR" -DOUTPUT="$SHADER_SOURCES_CPP.tmp" \
    -P "$GGML_VULKAN_DIR/cmake/embed-shader-sources.cmake"
if cmp -s "$SHADER_SOURCES_CPP.tmp" "$SHADER_SOURCES_CPP"; then
    rm -f "$SHADER_SOURCES_CPP.tmp"
    echo "  $NUM_SHADERS shader source files, unchanged"
else
    mv "$SHADER_SOURCES_CPP.tmp" "$SHADER_SOURCES_CPP"
    echo "  $NUM_SHADERS shader source files embedded"
fi

#
# Phase 4: Compile the backend sources
#
# Since b11100 the backend is split over several translation units
# (ggml-vulkan.cpp plus ggml-vulkan-buffers.cpp, ggml-vulkan-shaderc.cpp, ...),
# so take every .cpp at the top of ggml-vulkan/ rather than naming one, plus
# the two generated files. The shader generator under vulkan-shaders/ is built
# in phase 2 and excluded by -maxdepth 1.
#
echo ""
echo "Phase 4: Compiling backend sources..."

CXX_FLAGS="-O2 -fPIC -std=c++17 \
    -I$LLAMA_CPP_DIR/ggml/include \
    -I$LLAMA_CPP_DIR/ggml/src \
    -I$GGML_VULKAN_DIR \
    -I$BUILD_DIR \
    -I$SHADERC_DIR/include \
    $VULKAN_INCLUDE \
    -DNDEBUG \
    -DGGML_BUILD=1 \
    -DGGML_SHARED=1 \
    -DGGML_MULTIPLATFORM"

VULKAN_SRCS=$(find "$GGML_VULKAN_DIR" -maxdepth 1 -name "*.cpp" -type f | sort)
if [ -z "$VULKAN_SRCS" ]; then
    echo "Error: no backend sources found in $GGML_VULKAN_DIR"
    exit 1
fi

VULKAN_OBJS=""
COMPILE_PIDS=""
for src in $VULKAN_SRCS "$SHADER_VARIANTS_CPP" "$SHADER_SOURCES_CPP"; do
    base=$(basename "$src" .cpp)
    obj="$BUILD_DIR/${base}.o"
    VULKAN_OBJS="$VULKAN_OBJS $obj"

    if [ -f "$obj" ] && [ "$obj" -nt "$src" ] && [ "$obj" -nt "$SHADERS_HPP" ] && [ "$obj" -nt "$SHADERC_LIB" ]; then
        echo "  Skipping: $base (up to date)"
        continue
    fi

    echo "  Compiling: $base"
    $CXX -c $CXX_FLAGS -o "$obj" "$src" &
    COMPILE_PIDS="$COMPILE_PIDS $!"

    # Limit parallel jobs
    running=$(jobs -r | wc -l)
    while [ "$running" -ge "$JOBS" ]; do
        sleep 0.1
        running=$(jobs -r | wc -l)
    done
done

for pid in $COMPILE_PIDS; do
    if ! wait "$pid"; then
        echo "Error: compiling the backend sources failed"
        exit 1
    fi
done

#
# Phase 5: Compile core GGML sources
#
echo ""
echo "Phase 5: Compiling core GGML sources..."
compile_ggml_core "$LLAMA_CPP_DIR" "$BUILD_DIR"

#
# Phase 6: Link
#
echo ""
echo "Phase 6: Linking..."

OBJ_FILES="$VULKAN_OBJS $(find "$BUILD_DIR" -maxdepth 1 -name "ggml-core-*.o" -type f | tr '\n' ' ')"
NUM_OBJS=$(echo $OBJ_FILES | wc -w | tr -d ' ')
echo "  Linking $NUM_OBJS object files with $(basename "$SHADERC_LIB")..."

# Platform-specific link flags
LINK_FLAGS="-shared -fPIC"
if [ "$(uname -s)" = "Darwin" ]; then
    # On macOS, set rpath so libvulkan can be found at runtime
    # Check common locations for Vulkan SDK
    if [ -n "$VULKAN_SDK" ] && [ -d "$VULKAN_SDK/lib" ]; then
        VULKAN_LIB_PATH="$VULKAN_SDK/lib"
    elif [ -d "/usr/local/lib" ] && [ -f "/usr/local/lib/libvulkan.dylib" ]; then
        VULKAN_LIB_PATH="/usr/local/lib"
    elif [ -d "/opt/homebrew/lib" ] && [ -f "/opt/homebrew/lib/libvulkan.dylib" ]; then
        VULKAN_LIB_PATH="/opt/homebrew/lib"
    else
        echo "Warning: Could not find libvulkan location for rpath"
        VULKAN_LIB_PATH="/usr/local/lib"
    fi
    LINK_FLAGS="$LINK_FLAGS -Wl,-rpath,$VULKAN_LIB_PATH -L$VULKAN_LIB_PATH"
elif [ "$(uname -s)" = "Linux" ]; then
    # Statically link libstdc++/libgcc so the shipped .so does not depend on
    # the build host's GLIBCXX version. See link_shared_library in
    # build-functions.sh for the full rationale.
    LINK_FLAGS="$LINK_FLAGS -static-libstdc++ -static-libgcc"
fi

$CXX $LINK_FLAGS -o "$OUTPUT" $OBJ_FILES "$SHADERC_LIB" -lvulkan -lpthread

# Done
END_TIME=$(date +%s)
echo ""
echo "Total time: $((END_TIME - START_TIME)) seconds"
echo ""
echo "Successfully built: $OUTPUT"
ls -lh "$OUTPUT"
echo ""
echo "Toolchain:"
echo "  Shaderc:         ${SHADERC_ORIGIN:-unknown}"
echo "  Vulkan headers:  VK_HEADER_VERSION ${VK_HEADER_VERSION:-unknown} ($VK_HEADER_FILE)"
