# Building Llamafile

Complete guide to the llamafile build system and toolchain.

## Prerequisites

### Cosmopolitan Toolchain

Llamafile uses Cosmopolitan C/C++ compiler (cosmocc) to create Actually Portable Executables (APE). The toolchain 
is downloaded automatically when `make setup` is called but can be fetched manually too with:

```sh
build/download-cosmocc.sh .cosmocc/5.1.0 5.1.0 5b315854a1700760dbb9bd4b0278e924b55cbc368d233cce429c7e6d0ea2ca69
```

Arguments:
1. Destination directory (`.cosmocc/5.1.0`)
2. Version (`5.1.0`)
3. SHA256 checksum for verification

### Git Submodules

Three main dependencies are git submodules:
- llama.cpp - LLM inference engine
- whisper.cpp - Speech-to-text engine
- stable-diffusion.cpp - Image generation engine

## Initial Setup

Before first build, initialize and configure dependencies:

```sh
make setup
```

This command:
1. Initializes git submodules (clones if needed)
2. Applies llamafile-specific patches from `<submodule>.patches/` directories
3. Modifies submodules in-place for llamafile integration

**Important:** Run `make setup` after:
- Fresh clone
- Updating submodules
- Pulling changes that modify patch files

## Build Commands

### Full Build

```sh
.cosmocc/5.1.0/bin/gmake -j $(nproc)  # or: llamafile:build
```

The `-j $(nproc)` flag enables parallel compilation (adjust based on CPU cores).
Adapt `nproc` to the OS where you are building, (e.g. `sysctl -n hw.physicalcpu` on mac)

**Critical:** Always use `.cosmocc/5.1.0/bin/gmake`, not system make. The cosmocc toolchain includes its own make with Cosmopolitan-specific behavior. The only exceptions are `make setup` and `make reset-repo`, which use bare `make` — `setup` bootstraps cosmocc on a fresh clone, and both are exempt from the version check.

### Clean Build

Remove build outputs:

```sh
.cosmocc/5.1.0/bin/gmake clean  # or: llamafile:clean
```

This removes the `o/` directory containing all compiled objects and binaries.

### Install compiled binaries

```sh
sudo .cosmocc/5.1.0/bin/gmake install PREFIX=/usr/local
```

Installs binaries and man pages.

## Build System Architecture

### Directory Structure

```
build/
├── config.mk          # Compiler, flags, toolchain version
├── rules.mk           # Generic build patterns
├── download-cosmocc.sh    # Toolchain download script
├── llamafile-convert      # Model conversion script
└── llamafile-upgrade-engine   # Engine update script
```

### Configuration (build/config.mk)

Defines:
- Compiler paths (CC, CXX pointing to cosmocc)
- Compiler flags (optimization, warnings)
- Toolchain version
- Platform-specific settings

### Build Rules (build/rules.mk)

Generic patterns for:
- `.c` → `.o` compilation
- `.a` archive creation
- `.zip.o` asset bundling (embed files into executables)

### BUILD.mk Files

Each major component has a BUILD.mk file defining:
- Source files to compile
- Dependencies
- Build targets
- Test targets

The top-level Makefile includes all BUILD.mk files to orchestrate the build.

## Build Outputs

All outputs go to `o/$(MODE)/`:

```
o/
└── $(MODE)/
    ├── llamafile/
    │   ├── llamafile          # Main executable
    │   ├── *.o                # Object files
    │   └── *.a                # Static libraries
    ├── llama.cpp/
    ├── whisper.cpp/
    ├── stable-diffusion.cpp/
    └── third_party/
        └── zipalign/
            └── zipalign       # Asset bundling tool
```

## Multi-Architecture Support

The build system creates universal binaries supporting:
- x86_64 (Intel/AMD)
- aarch64 (ARM64)

Both architectures are compiled simultaneously and combined into single APE binaries.

### Runtime Dispatch

Binaries detect CPU features at runtime and select optimal code paths:
- AVX, AVX2, AVX-512 (x86_64)
- ARM NEON (aarch64)

## Asset Bundling

Files can be embedded into executables using the `.zip.o` pattern:

```makefile
o/$(MODE)/path/to/asset.zip.o: path/to/asset
```

The `zipalign` tool handles bundling. Embedded assets are accessible at runtime through the Cosmopolitan virtual filesystem.

## GPU Support

GPU acceleration (CUDA/ROCm/Vulkan) uses dynamic loading:
- Shared libraries (.so/.dll) are not linked at compile time
- Libraries are loaded at runtime if available
- Can be bundled into executables using zipalign

### Building the GPU dylibs

The host `make` does **not** build the GPU backends. They are separate,
prebuilt shared libraries produced by per-backend scripts in `llamafile/`:

- `llamafile/cuda.sh`   → `ggml-cuda.so`   (needs `nvcc`; `CUDA_PATH`, default `/usr/local/cuda`)
- `llamafile/rocm.sh`   → `ggml-rocm.so`   (needs `hipcc`; `ROCM_PATH`, default `/opt/rocm`)
- `llamafile/vulkan.sh` → `ggml-vulkan.so` (needs CMake ≥ 3.22.1 + Python 3 + Vulkan headers + libvulkan;
  downloads the pinned Shaderc sources on the first build)
- `.bat` / `*_parallel.bat` variants build the Windows DLLs.

`make_dylibs.sh` (if present) just wraps these for a release (writes to a
versioned `gpulibs/<VERSION>/`, passes `--clean`, and `--minimize-size` for
CUDA). **Run the scripts one at a time**, always with `--clean` — a stale
`~/.cache/llamafile-{cuda,rocm,vulkan}-build` is the usual "first build fails"
cause (leftover objects that reference symbols upstream removed, e.g. the b10052
CUDA split-buffer removal). All three scripts share `build-functions.sh`.
For Vulkan, `--clean` also removes the Shaderc build, which lives in the same
directory, so a clean build downloads and builds Shaderc again.

### Verifying a GPU build actually succeeded (do not trust "Successfully built")

The parallel compile launches each `nvcc`/`hipcc` in the background.
`compile_gpu_sources_parallel` (cuda/rocm) reaps each job and fails loudly, and
`vulkan.sh` waits on each backend compile and stops at the first failure. Still
confirm, don't assume:

```bash
llamafile/cuda.sh --clean --output /tmp/ggml-cuda.so --minimize-size 2>&1 | tee /tmp/b.log
grep -c 'error:' /tmp/b.log          # must be 0
grep 'Linking'   /tmp/b.log          # object count should match the source count
```

If a source fails to compile, fix the root cause (a new upstream cuBLAS call
missing from TinyBLAS is a recurring one — see `update_llamacpp.md`), never let
the "success" line stand in for a green build.

### The Vulkan module embeds its shader compiler

Since llama.cpp v1.2.0 the Vulkan backend compiles its shaders **at run
time**: the module embeds the GLSL sources and a static Shaderc, and
`ggml_vk_compile_shader()` compiles a shader variant the first time a device
needs it. `vulkan.sh`/`vulkan.bat` therefore:

1. build `shaderc_combined` with CMake from llama.cpp's own
   `ggml/src/ggml-vulkan/cmake/shaderc` project, which downloads the Shaderc,
   glslang, SPIRV-Tools and SPIRV-Headers revisions pinned in its
   `sources.json` (set `SHADERC_SOURCE_DIR` to a Shaderc checkout populated
   with `utils/git-sync-deps` to build offline);
2. run `vulkan-shaders-gen <header> <source>` for the variant recipes
   (`ggml-vulkan-shaders.hpp`, `ggml-vulkan-shader-variants.cpp`);
3. run `cmake -P cmake/embed-shader-sources.cmake` for
   `ggml-vulkan-shader-sources.cpp`;
4. compile every `ggml-vulkan/*.cpp` plus the two generated sources and link
   them with the Shaderc archive.

`glslc` and the system SPIR-V headers are not used: the shader extensions the
module supports (coopmat, coopmat2, integer-dot, bf16, fp4/fp8) are decided
by the pinned Shaderc and by the device at run time, not by the build host.
The Vulkan headers (`vulkan/vulkan.hpp`) still come from the host or the
LunarG SDK and decide which extension code paths `ggml-vulkan.cpp` compiles,
so the build log prints their `VK_HEADER_VERSION`. On Windows the Shaderc
build must use the static CRT like the DLL (`vulkan.bat` passes
`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`).

When a bump changes `ggml-vulkan/CMakeLists.txt` or `cmake/shaderc*`, diff them
against the two scripts: they mirror that build by hand.

### CUDA `--minimize-size` drops IQ-quant kernels (CPU fallback)

The release CUDA dylib is built with `--minimize-size`, which (among the size
options) passes `-DGGML_CUDA_NO_IQ_QUANTS`. That compiles out most IQ-quant
CUDA paths — the MMQ/MMVQ matmul kernels in `mmq.cu`/`mmvq.cu`, the bf16/fp16
dequant converters in `convert.cu`, and the `f32→iq4_nl` copy in `cpy.cu`
(`ggml_get_to_fp32_cuda`'s IQ cases stay unguarded, so the `float` dequant
instantiations still compile — a minor size cost).
The payoff is a much smaller `.so`; the cost is that it cannot run IQ-quantized
tensors on the GPU.

`ggml_backend_cuda_device_supports_op` is guarded by the same macro: the IQ
cases in the `MUL_MAT`/`MUL_MAT_ID` and `CPY` switches sit inside
`#ifndef GGML_CUDA_NO_IQ_QUANTS`. So a minimized build honestly reports those
ops unsupported and the scheduler runs them on the CPU backend — correct
output, just slower for the IQ layers. **Without that guard the op is
dispatched to a kernel that was never compiled and aborts at
`GGML_ASSERT(convert_func != nullptr)` (`ggml-cuda.cu`)** — this is exactly
what `backend_ops_test` hit on `iq2_xxs` MUL_MAT. If you add or bump IQ
handling, keep the `supports_op` cases and their kernels behind the same macro
or the mismatch reappears. (ROCm shares `ggml-cuda.cu`, but its build does not
define the macro, so IQ stays enabled there.)

For a CUDA dylib that runs IQ quants on the GPU, build without the flag — drop
`--minimize-size` (or use its other pieces like `--minimal-archs`/`--strip`
without `--no-iq-quants`) — at the cost of a larger library. The ROCm, Vulkan,
and Metal builds are not size-minimized, so none of them strips IQ the way the
CUDA build does: ROCm shares this file with the macro undefined, so it keeps the
full IQ mul_mat set; Metal and Vulkan keep whatever IQ ops their own backends
implement (Vulkan's `supports_op` still declines some IQ mul_mat/cpy shapes, but
it declines cleanly and falls back to CPU rather than crashing — which, after
this fix, is exactly how CUDA behaves too).

## Troubleshooting

### "make: command not found" or Wrong Make

Ensure using the cosmocc make:

```sh
# Wrong
make -j $(nproc)

# Correct
.cosmocc/5.1.0/bin/gmake -j $(nproc)

# Or use the command directly:
# llamafile:build
```

### Submodule Not Initialized

If build fails with missing files in llama.cpp/whisper.cpp/stable-diffusion.cpp:

```sh
make setup
```

### Stale Object Files

After significant changes, clean and rebuild:

```sh
.cosmocc/5.1.0/bin/gmake clean          # or: llamafile:clean
.cosmocc/5.1.0/bin/gmake -j $(nproc)   # or: llamafile:build
```

### Toolchain Checksum Mismatch

If `download-cosmocc.sh` fails verification, check:
1. Correct version specified
2. Correct checksum for that version
3. Network connectivity
