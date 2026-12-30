# llama.cpp Patches for Llamafile

This directory contains patches that adapt llama.cpp for use with Llamafile and Cosmopolitan libc. These patches enable llama.cpp to run as a portable, single-file executable across Windows, macOS, Linux, and BSD without installation.

## Directory Structure

```
llama.cpp.patches/
├── README.md              # This file
├── apply-patches.sh       # Script to apply all patches to llama.cpp submodule
├── fetch-ui-assets.sh     # Downloads + validates the prebuilt web UI (see Server Integration)
├── ui-embed.sh            # Renders upstream's ui.{cpp,h}.in templates (see Server Integration)
├── renames.sh             # Script for file renames/moves (if any)
├── llamafile-files/       # Additional files to copy into llama.cpp
│   ├── BUILD.mk           # Makefile for building llama.cpp with cosmocc
│   ├── README.llamafile   # License and modification notes
│   └── common/
│       └── license.cpp    # Llama.cpp's license file (cmake creates this at build time)
└── patches/               # Patch files for upstream sources
```

## Applying Patches

To apply all patches to the llama.cpp submodule:

```sh
./llama.cpp.patches/apply-patches.sh
```

To reset the submodule to its clean state:

```sh
cd llama.cpp && git reset --hard && git clean -fdx
```

## Patch Index

### Windows/macOS ABI Compatibility (`GGML_CALL`)

GPU backends (CUDA, Vulkan, Metal) are compiled as shared libraries (`.dll`/`.so`/`.dylib`) using native compilers, but the llamafile host binary is built with Cosmopolitan libc which uses System V AMD64 ABI everywhere — including on Windows. When the host calls function pointers inside backend interface structs, the calling convention must match.

The `GGML_CALL` macro (defined as `__attribute__((__ms_abi__))` when `GGML_MULTIPLATFORM` is set) annotates all function pointers in the backend interface structs and their implementations, so the correct calling convention is used on every platform.

| Patch | Description |
|-------|-------------|
| `ggml_include_ggml-backend.h.patch` | Defines the `GGML_CALL` macro; adds it to the five `get_proc_address` return typedefs (`ggml_backend_split_buffer_type_t`, `ggml_backend_set_n_threads_t`, `ggml_backend_dev_get_extra_bufts_t`, `ggml_backend_set_abort_callback_t`, `ggml_backend_get_features_t`) |
| `ggml_include_ggml-cpu.h.patch` | Adds `GGML_CALL` to declarations of `ggml_backend_cpu_set_n_threads` and `ggml_backend_cpu_set_abort_callback` (returned via `get_proc_address`) |
| `ggml_include_ggml-cuda.h.patch` | Adds `GGML_CALL` to the declaration of `ggml_backend_cuda_register_host_buffer` (upstream removed the row-split multi-GPU buffer in b10052, so the former `ggml_backend_cuda_split_buffer_type` annotation is gone) |
| `src_llama-moe-cache.cpp.patch` | Adds `GGML_CALL` to the two pointers through which the MoE cache (new in v1.2.0) calls `ggml_backend_register_host_buffer` and `ggml_backend_unregister_host_buffer`, which it gets from the CUDA module's `get_proc_address` to page-lock mmap'd experts in place. The module side was already annotated (rows above and below), but v1.1.1 had no host code that called them. A host that calls a `GGML_CALL` module function through a plain function pointer passes its arguments in the wrong registers; `get_proc_address` returns a `void *`, so nothing warns. Also selects upstream's two Windows-only inputs of the pin budget with `IsWindows()` instead of `_WIN32`: the budget is divided among the GPUs, and the "leave 4 GiB free" bound reads the available memory from `sysconf(_SC_AVPHYS_PAGES)`, because the CPU device reports it only in a `_WIN32` build (under cosmocc it reports free = total on every OS) |
| `ggml_src_ggml-backend-impl.h.patch` | Adds `GGML_CALL` to all 49+ function pointers across the five interface structs (`ggml_backend_buffer_type_i`, `ggml_backend_buffer_i`, `ggml_backend_i`, `ggml_backend_device_i`, `ggml_backend_reg_i`), including the optional `alloc_buffer_n`/`get_alloc_size_n` buffer-type members added in v0.8.0 and the `set_tensor_n`/`get_tensor_n`/`cpy_tensor_n` buffer members added in v1.1.1; also adds `free_struct` callback (see Cross-Module Memory below) |
| `ggml_src_ggml-backend.cpp.patch` | Adds `GGML_CALL` to CPU buffer, buffer type, and multi-buffer callback implementations; also adds `free_struct` support (see Cross-Module Memory below) and the named graph-optimize callbacks (see Graph-optimize allocation dependencies below) |
| `ggml_src_ggml-cpu_ggml-cpu.cpp.patch` | Adds `GGML_CALL` to all CPU backend, device, and registry callback implementations, plus `get_proc_address`-returned functions (`set_n_threads`, `set_abort_callback`, `get_extra_buffers_type`, `get_features`) |
| `ggml_src_ggml-cpu_amx_amx.cpp.patch` | Adds `GGML_CALL` to all AMX buffer and buffer type callback implementations (10 functions) |
| `ggml_src_ggml-cpu_repack.cpp.patch` | Adds `GGML_CALL` to CPU repack buffer and buffer type callback implementations (5 functions); also compiles out upstream's no-dotprod Q4_0/Q8_0 repack branches (`q4_0_4x8_q8_0`, `q8_0_4x8_q8_0`) under `GGML_CPU_GENERIC`, whatever the CPU: `ggml_cpu_has_dotprod()` answers from compile flags, so a baseline build would take them on every AArch64 CPU, with generic kernels (`arch/arm/repack.cpp` is not compiled) and bypassing `llamafile_sgemm` |
| `ggml_src_ggml-cuda_ggml-cuda.cu.patch` | Adds `GGML_CALL` to all CUDA backend callback implementations (60+ functions, including the pinned host buffer type's `get_max_size`, new in v0.8.0, and the buffer's `set_tensor_n`/`get_tensor_n`/`cpy_tensor_n`, new in v1.1.1); also adds `free_struct` and the TinyBLAS FP8 guard (see below) |
| `ggml_src_ggml-metal_ggml-metal.cpp.patch` | Adds `GGML_CALL` to all Metal backend callback implementations (including the shared and private buffers' `set_tensor_n`/`get_tensor_n`/`cpy_tensor_n`, new in v1.1.1); also adds `free_struct` (see below) |
| `ggml_src_ggml-vulkan_ggml-vulkan.cpp.patch` | Adds `GGML_CALL` to all Vulkan backend callback implementations, including `ggml_backend_vk_get_features` (new in v1.2.0, returned through `get_proc_address` as a `ggml_backend_get_features_t`); also adds `free_struct` (see below) |
| `ggml_src_ggml-vulkan_ggml-vulkan-common.h.patch` | Adds `GGML_CALL` to the backend callback declarations. b11100 split the Vulkan backend into several translation units and moved the interface structs into `ggml-vulkan-buffers.cpp`, so the callbacks it holds became non-static and are declared here; declaration and definition must agree on the convention |
| `ggml_src_ggml-vulkan_ggml-vulkan-buffers.cpp.patch` | Adds the `free_struct` entry to `ggml_backend_vk_buffer_interface`, which b11100 moved into this new file; also makes the memory-type retry in `ggml_vk_create_buffer` non-throwing (see Bug Fixes below) |
| `ggml_src_ggml-metal_ggml-metal-fusion.h.patch` / `.cpp.patch` | Adds `GGML_CALL` to the `add_alloc_dep` function pointer these pass through (see Graph-optimize allocation dependencies below), and includes `ggml-backend.h` for the macro |
| `ggml_src_ggml-backend-meta.cpp.patch` | Adds `GGML_CALL` to all meta-device, meta-buffer-type (including its `alloc_buffer_n`, new in v0.8.0), meta-buffer, and meta-backend callback implementations (the meta backend aggregates several simple backends behind one interface, so its callbacks are reached through the same function-pointer structs) |

### Cross-Module Memory Management

When GPU backends (CUDA, Vulkan, Metal) are loaded as dynamic libraries, memory allocated by the DSO must be freed by the DSO's allocator, not the main executable's.

| Patch | Description |
|-------|-------------|
| `ggml_src_ggml-backend-impl.h.patch` | Adds `free_struct` callback to `ggml_backend_buffer_i` interface for cross-module buffer cleanup. It is the struct's **last** member (after `cpy_tensor_n` since v1.1.1): every backend initializes the interface positionally (`/* .name = */ value,`), so each one lists its `free_struct` entry (or `NULL`) last; when upstream appends members, move `free_struct` after them and add the new entries before it in every interface |
| `ggml_src_ggml-backend.cpp.patch` | Implements `free_struct` callback support in `ggml_backend_buffer_free()` — calls DSO's `free_struct` instead of `delete` when set |
| `ggml_src_ggml-cuda_ggml-cuda.cu.patch` | Adds `free_struct` implementation for CUDA buffers (regular and host; upstream removed the split buffer in b10052); sets it on fallback CPU buffers allocated within the DSO |
| `ggml_src_ggml-metal_ggml-metal.cpp.patch` | Adds `free_struct` implementation for Metal shared and private buffers |
| `ggml_src_ggml-vulkan_ggml-vulkan.cpp.patch` | Adds `free_struct` implementation for Vulkan buffers and host buffer fallback path |
| `ggml_src_ggml-vulkan_ggml-vulkan-buffers.cpp.patch` | Wires that `free_struct` into `ggml_backend_vk_buffer_interface`, which lives in this file since b11100 |

### Graph-optimize allocation dependencies

b11100 gave `graph_optimize` a `ggml_backend_graph_optimize_params *`, through
which a backend tells the scheduler to keep a tensor alive until a later node
(`params->add_alloc_dep(...)`); v1.1.1 added a second callback, `add_scratch`,
through which a backend asks the scheduler for a scratch tensor. The callbacks
are *the host's*, and the CUDA, Vulkan and Metal backends call them from inside
their DSO, so they cross the ABI boundary in the opposite direction to the
backend interface structs and need `GGML_CALL` just the same.

| Patch | Description |
|-------|-------------|
| `ggml_src_ggml-backend-impl.h.patch` | Adds `GGML_CALL` to the `add_alloc_dep` and `add_scratch` members of `ggml_backend_graph_optimize_params` |
| `ggml_src_ggml-backend.cpp.patch` | Replaces upstream's captureless lambdas for `add_alloc_dep` and `add_scratch` with named `ggml_backend_sched_add_alloc_dep()` / `ggml_backend_sched_add_scratch()` — a lambda cannot carry the attribute. Both read their state from `user_data`, which upstream's function-local `optimize_state` struct provided; it moves to file scope as `ggml_backend_sched_optimize_state` so the named functions can see it |
| `ggml_src_ggml-metal_ggml-metal-fusion.h.patch` / `.cpp.patch` | Annotates the same pointer where `ggml_metal_fusion_add_alloc_deps()` passes it on, and includes `ggml-backend.h` so the macro is in scope |

### Generated version headers

Since b11100 `ggml/src/ggml.c` includes `ggml-version.h` and `src/llama.cpp`
includes `llama-version.h`; both are produced by CMake's `configure_file()`
from the `.in` templates next to them, and hold the `GGML_VERSION`/`GGML_COMMIT`
and `LLAMA_VERSION`/`LLAMA_COMMIT` macros that used to arrive as `-D` flags.
Since v1.1.1 `ggml-version.h.in` also carries `GGML_VERSION_MAJOR`/`_MINOR`/`_PATCH`
(`ggml.c` static-asserts the major version), substituted from the
`set(GGML_VERSION_*)` lines in `ggml/CMakeLists.txt`; a placeholder the script
does not substitute surfaces as *stray '@' in program* when compiling `ggml.c`.
There is no CMake step in the cosmocc build, so **`apply-patches.sh` generates
both headers** (with the same values `build/config.mk` computes) straight into
the source tree rather than into `o/`. That single location covers every
consumer: the make build, `llamafile/*.sh` and `*.bat`, which compile `ggml.c`
with `-I ggml/src`, and `llamafile/metal.c`, which extracts `ggml-version.h`
alongside `ggml.c` for the runtime Metal build.

They are generated, not patched: keep them out of `llamafile-files/` (delete
both before running `generate-patches`, which would otherwise pick them up as
new files and freeze one bump's commit hash into the repo).

### Cosmopolitan Libc Compatibility

These patches address compatibility issues when building with Cosmopolitan libc (cosmocc).

| Patch | Description |
|-------|-------------|
| `common_common.cpp.patch` | Adds platform-aware cache directory detection for Cosmopolitan (`fs_get_cache_directory`: checks `LOCALAPPDATA`, `XDG_CACHE_HOME`, falls back to `~/.cache/`) and the same for the config directory (`fs_get_config_directory`: `APPDATA`, `XDG_CONFIG_HOME`, `~/.config/`). cosmocc defines none of `__linux__`/`__APPLE__`/`_WIN32`; until v0.8.0 that hit `#error Unknown architecture`, and since then it falls to upstream's generic XDG branch, which compiles but would move a Windows host's cache out of `%LOCALAPPDATA%` and orphan models already downloaded there, so the `COSMOCC` branch stays. (Until v0.8.0 it also added the mmproj file size to every device's fit target. Upstream's server reserves the projector itself since #21489, per device, and llamafile's `--cli`/`--chat` load models without fit, so that hunk only double-counted: on a 24 GB GPU, Gemma-4-31B + mmproj lost 3 offloaded layers. Dropped. Upstream finds a device's fit target by the device's index in ggml's registry, which holds the GPUs before the CPU in its own builds: `gpu_backend_register_reg()` in `llamafile/gpu_backend.c` keeps that order when a GPU module is loaded.) |
| `common_download.cpp.patch` | Adds `COSMOCC` platform detection for `PATH_MAX` (`common_arg.cpp.patch` did the same for `arg.cpp` until v1.1.1, which removed that `PATH_MAX` block upstream, #31417). Runs each download that `common_download_run_tasks()` starts (the `-hf` and URL files) on a pthread with an 8 MiB stack instead of `std::async`: Cosmopolitan threads get 80 KiB, and since v1.1.1 (#32398) the server's progress callback runs at the bottom of httplib's redirect chain and builds JSON there, so `--server -hf` crashed (SIGSEGV on Linux, SIGBUS on macOS). The router's download worker passes the same callback. Results and errors are unchanged: every thread is joined before the function returns or throws, as `std::async`'s futures do. Two kinds of download run on the calling thread instead, with that thread's stack: one whose `pthread_create` fails (where `std::async` would throw `std::system_error`), and a Docker registry model (`-dr`), which `common_docker_resolve_model()` fetches with `common_download_file_single()` directly, as upstream does, with no progress callback. Every caller that downloads does so on a process's main thread (`--cli`, single-model `--server`, and the router's download worker, which is a child process), so that stack is ample today; a caller on a Cosmopolitan worker thread would get 80 KiB there |
| `common_common.h.patch` | Keeps the server's default `--port` at **8080**, llamafile's documented default (help text, docs, integration tests, users' scripts). Upstream moved it to 9931 in v0.8.0 (#30159); this is a deliberate product choice, not a portability fix |
| `vendor_sheredom_subprocess.h.patch` | Under `__COSMOPOLITAN__`, decodes the child's exit status on Windows, where Cosmopolitan's `waitpid()` returns the NT exit code as the wait status: Cosmopolitan children exit with `code << 8`, native ones (`cmd.exe`) with the plain code, so upstream's `WIFEXITED`/`WEXITSTATUS` turned `exit 3` into 1 and `exit 128` into 0. A status with its low byte set is now taken as a native exit code (#1066). The header only enters the build when `LLAMA_SUBPROCESS` is set (see Server Integration) |
| `tools_server_server-tools.cpp.patch` | Under `__COSMOPOLITAN__`, picks the shell for the built-in `exec_shell_command` and `get_info` tools at run time with `IsWindows()`: `cmd.exe /c` on Windows, `sh -c` / `uname -a` elsewhere (and always inside a `--tools-runtime` isolate), the same choice upstream makes at compile time with `_WIN32`, which the cosmocc build never defines. The name is spelled `cmd.exe` because Cosmopolitan's `posix_spawnp()` does not try the `.exe` suffix when it searches `PATH`. Without it both tools fail on Windows with *"failed to spawn process"* (#1066). Since v1.1.1 upstream runs `cmd /d /s /c "..."` on Windows, with that command line as written; the patch uses the same args, but Cosmopolitan's `posix_spawnp()` builds the command line from argv and writes each `"` as `"""`, which `cmd.exe` does not undo (`echo "a b"` printed `"""a b"""`). So on Windows `run_job()` puts the command line in the `LLAMAFILE_CMD_LINE` environment variable and runs `cmd.exe /d /v:off /c %LLAMAFILE_CMD_LINE%`, with a caret before each `cmd` special character outside quotes: that `cmd` expands the variable once and removes the carets, and the inner `cmd` gets upstream's command line. v1.1.1 also replaced the subprocess runner with a POSIX `run_job()` (`posix_spawnp` into its own process group, `poll()` on the pipes, `kill(-pid)` on timeout); the patch decodes the Windows exit status there the same way as in `vendor_sheredom_subprocess.h.patch` (a status with its low byte set is a native exit code). On Windows `kill(-pid)` ends only `pid` (NT has no process groups), which left both the inner `cmd` and what it started running: `run_job()` also puts the child in a Windows Job Object (`llamafile_job_attach()` in `llamafile/llamafile.c`) and ends the job wherever it ends the group, as upstream's `_WIN32` `run_job()` does. Where there is a job, `run_job()` leaves the kill to it on Windows: the pid is Cosmopolitan's own number there, and once the child has exited `kill()` would end whatever Windows process has that id. `run_job()` learns that the command exited from `waitpid(WNOHANG)` after each `poll()`, and once both pipes are closed nothing wakes that `poll()`: a command whose output ends before its exit can be collected would return a full 100 ms period later. The patch starts that wait at 1 ms and doubles it up to the period (not specific to Cosmopolitan) |

### Threading and Signal Handling

Cosmopolitan libc has specific behaviors with condition variables and signals that require workarounds.

| Patch | Description |
|-------|-------------|
| `common_log.cpp.patch` | Adds `#include <csignal>`; blocks `SIGINT`/`SIGTERM` on logger thread via `pthread_sigmask` to prevent `EINTR` exceptions; replaces the untimed `cv.wait()` calls with `wait_for(30s)` loops (the worker's `cv_new` wait, plus the queue-full `cv_full` waits in `add()` and in `add_json()`, new upstream in b11100) to work around XNU futex timeout bug (~72 minute expiry). The `add*()` waits run on the logging caller's thread, so the signal mask does not cover them |
| `tools_server_server-common.cpp.patch` | Makes the byte that `server_fd_waiter::wake()` writes to the self-pipe `static`. The signal handler calls `wake()`, and with the masks in this table the kernel hands `SIGINT`/`SIGTERM` to the first thread that does not block them, which with a GPU module loaded can be a thread the driver created (the CUDA driver's, on Linux). Cosmopolitan's `write()` checks the buffer against its own memory map and returns `EFAULT`, without making the system call, for a buffer on the stack of a thread it did not create, so the watcher thread was never woken and the server kept running until a second signal. Can be dropped once `write()` accepts such buffers |
| `tools_server_server-models.cpp.patch` | Adds `#include <csignal>`; blocks signals via `pthread_sigmask` on `server_monitor`'s thread (b11100 replaced the per-model `stopping_thread` this used to cover with one monitor thread watching every child); replaces untimed `cv.wait()` with `wait_for(30s)` loops on every model-lifecycle wait (the reload-drain wait, `unload_all`, the `is_reloading` guards in `load` and in `spawn` (new in v1.2.0), and the generic `wait()` predicate helper) to work around the XNU futex timeout bug |
| `tools_server_server-models-sched.cpp.patch` | Same `wait_for(30s)` treatment for the two waits in `server_models_sched::make_room()` (the memory-measurement wait and the LRU-unload wait). v0.8.0 moved the LRU eviction out of `server_models::unload_lru()` into this new scheduler |
| `tools_server_server-queue.cpp.patch` | Adds missing includes (`<cerrno>`, `<system_error>`, `<csignal>`); blocks `SIGINT`/`SIGTERM` on queue thread (the `yield_to_queue` worker thread is spawned after this, so it inherits the mask); replaces `wait()` with `wait_for(30s)` loops in five locations (`wait_until_no_sleep`, main loop, `recv`, plus `worker_loop` and `yield_to_queue`, both new upstream in b10441) |
| `tools_server_server-stream.cpp.patch` | Adds `#include <csignal>`; blocks signals on the stream-session GC thread via `pthread_sigmask`. Without it, Ctrl+C on `llama-server` aborts with *"libc++abi: terminating due to uncaught exception ... condition_variable timed_wait failed: Interrupted system call"* instead of shutting down: `SIGINT` is delivered to that thread while it sits in `gc_wake_cv.wait_for(60s)`, `pthread_cond_timedwait()` returns `EINTR`, and libcxx rethrows it as `std::system_error` that nothing catches. This thread was the last one in the server with a condition-variable wait and no signal mask (the log worker, task queue, model-stopping thread and httplib pool were already covered). Pre-existing, not introduced by b10441; combined TUI mode is unaffected |
| `vendor_cpp-httplib_httplib.cpp.patch` | Fixes httplib thread pool with `wait_for()` instead of `wait()` for XNU futex compatibility; passes the full `sockaddr_un` for a pathname Unix socket, since Cosmopolitan's `bind()`/`connect()` reject addresses shorter than `struct sockaddr` and a `--host` socket path under 14 bytes failed with `EINVAL`; also see HTTPS / TLS Support below |

v1.2.0 no longer runs the server's shutdown from the signal handler: the handler
writes to a self-pipe (`server_fd_waiter`) and a thread started by
`server_signal_handlers::install()` runs `shutdown_handler`. That thread blocks
in `poll()`, whose `EINTR` upstream handles, and waits on no condition
variable, so it needs no signal mask. cosmocc defines `__unix__`, so llamafile
takes this path on every OS, Windows included, instead of upstream's
`SetConsoleCtrlHandler` branch. The handler itself can run on a thread that a
GPU driver created (see `tools_server_server-common.cpp.patch` above), so what
it passes to system calls must not live on the stack.

### HTTPS / TLS Support

Upstream llama.cpp gets TLS from cpp-httplib's OpenSSL backend
(`CPPHTTPLIB_OPENSSL_SUPPORT`, satisfied by system OpenSSL or vendored
BoringSSL/LibreSSL at cmake time). None of those is available in the
cosmocc make build, so llamafile instead enables cpp-httplib's **Mbed TLS
backend** (`CPPHTTPLIB_MBEDTLS_SUPPORT`) against the mbedtls fork already
vendored in `third_party/mbedtls` — the same TLS stack llamafile <= 0.9.3
used. `third_party/mbedtls/include/` maps the canonical `<mbedtls/*.h>`
include paths onto the fork's headers, and `BUILD.mk` sets the macro on
every object that can reach `httplib.h` (the macro changes httplib class
layouts, so all TUs must agree) and links `mbedtls.a` into `llama-server`.
This enables HTTPS model downloads (`-hf`, `--model-url`), https clients
in server-models, and TLS serving via `--ssl-cert-file`/`--ssl-key-file`.

**Keep-in-sync on a bump:** `third_party/mbedtls/include/mbedtls/` holds one
forwarding header per `<mbedtls/*.h>` that the vendored `httplib.h` includes.
When upstream refreshes cpp-httplib and it reaches for a new one, the build
fails with `fatal error: 'mbedtls/<x>.h' file not found` — add the matching
one-line forwarder (b10441 needed `version.h`, which httplib now uses to gate
its 2.x/3.x/4.x API branches; the vendored fork is 2.26, so
`MBEDTLS_VERSION_MAJOR` is 2 and the 2.x path stays selected).

Since cpp-httplib 0.69 (v1.1.1), `httplib.h` refuses to build against an Mbed
TLS without `MBEDTLS_THREADING_C`, which the vendored fork does not have, unless
`CPPHTTPLIB_MBEDTLS_SINGLE_THREADED` is defined. `BUILD.mk` (and
`llamafile/BUILD.mk`, `agentfile/BUILD.mk`) define it next to
`CPPHTTPLIB_MBEDTLS_SUPPORT`; it only silences the check and changes no class
layout. Every `SSLClient` owns its own entropy/DRBG context, so concurrent
downloads stay independent; only `SSLServer` (`--ssl-cert-file`) shares one
context across HTTP worker threads, as it already did before the check.

| Patch | Description |
|-------|-------------|
| `common_http.h.patch` | `#ifndef CPPHTTPLIB_OPENSSL_SUPPORT` -> `#ifndef CPPHTTPLIB_SSL_ENABLED` for the "HTTPS is not supported" guard, so any cpp-httplib TLS backend counts (candidate for upstreaming) |
| `tools_server_server-http.cpp.patch` | Same macro fix for the `httplib::SSLServer` (`--ssl-cert-file`/`--ssl-key-file`) guard (candidate for upstreaming) |
| `tools_server_server-models.cpp.patch` | Same macro fix for the direct `httplib::SSLClient` construction in `server_http_proxy` (candidate for upstreaming) |
| `vendor_cpp-httplib_httplib.cpp.patch` | Under `__COSMOPOLITAN__`: appends `/zip/third_party/mbedtls/sslroot` to `system_ca_dirs()` as the trust-store fallback (essential on Windows hosts, where the `_WIN32` cert-store branches are not compiled into an APE), and `__static_yoink("ssl_root_support")` so the Mozilla root PEMs bundled by `third_party/mbedtls/BUILD.mk` are pulled into the executable's zip |

### TinyBLAS Integration

Llamafile uses TinyBLAS as a lightweight replacement for cuBLAS, enabling GPU support without CUDA SDK dependencies.

| Patch | Description |
|-------|-------------|
| `ggml_src_ggml-cuda_vendors_cuda.h.patch` | Includes TinyBLAS headers (`tinyblas.h`, `tinyblas-compat.h`) instead of `cublas_v2.h` and `cublasLt.h` (included upstream since v1.1.1) when `GGML_USE_TINYBLAS` is defined; guards backward-compat `CUBLAS_*` defines so they don't conflict with TinyBLAS's own definitions |
| `ggml_src_ggml-cuda_common-arch.cuh.patch` | Makes `bf16_mma_hardware_available()` return false when using TinyBLAS (TinyBLAS would incorrectly interpret BF16 as FP16). v1.2.0 split `common.cuh` into several headers; this function moved here |
| `ggml_src_ggml-cuda_common-context.cuh.patch` | Excludes `GGML_USE_TINYBLAS` from the two FP8 guards (`CUDART_VERSION >= 11080`) around the cuBLASLt handle array and `cublaslt_handle()` in `ggml_backend_cuda_context`, which v1.2.0 moved here from `common.cuh`. They belong to v1.1.1's cuBLASLt FP8 matmul, which TinyBLAS cannot provide |
| `ggml_src_ggml-cuda_fp8.cu.patch` | Same FP8 guard in `fp8.cu`, so the cuBLASLt FP8 path is compiled out and FP8 weights go through the regular conversion path |
| `ggml_src_ggml-cuda_ggml-cuda.cu.patch` | Same FP8 guard around the cuBLASLt handle teardown in the CUDA context destructor (the FP8 matmul itself is compiled out in `fp8.cu`) |
| `ggml_src_ggml-cuda_mm.cu.patch` | v1.2.0 moved the matmul dispatch out of `ggml-cuda.cu` into this new file. Makes `ggml_cuda_mul_mat_cublas` fall back from BF16 to F32 compute when using TinyBLAS (upstream's `ggml_cuda_mul_mat_via_type` then converts the result into a BF16 `dst`); compiles out the per-tensor weight scale passed as a device-memory `alpha` in `ggml_cuda_mul_mat_cublas_impl` (`cublasSetPointerMode(..., CUBLAS_POINTER_MODE_DEVICE)`, new in v1.2.0), as upstream does for HIP and MUSA: TinyBLAS reads `alpha`/`beta` as host pointers, and with the block compiled out the function reports the scale as not applied, so the caller applies it after the GEMM |

### Optional IQ-Quant Exclusion (CUDA)

The IQ ("importance") quantization formats (`IQ1_S`, `IQ2_XXS`/`XS`/`S`, `IQ3_S`/`XXS`, `IQ4_NL`/`XS`) pull in a large amount of CUDA template instantiation that inflates compile time and binary size. These patches gate the IQ code paths behind `#ifndef GGML_CUDA_NO_IQ_QUANTS` — the MMQ/MMVQ matmul kernels, the `f32 → IQ4_NL` copy, and the IQ dequant cases in `ggml_get_to_bf16_cuda`/`ggml_get_to_fp16_cuda` — so a build can compile them out by defining `GGML_CUDA_NO_IQ_QUANTS`. (`ggml_get_to_fp32_cuda`'s IQ cases are not guarded, so the `float` dequant-template instantiations still compile — a minor size cost, harmless because `ggml_backend_cuda_device_supports_op` gates the same IQ ops, so those tensors fall back to CPU in a minimized build regardless.) When the macro is undefined (the default), behavior is unchanged.

| Patch | Description |
|-------|-------------|
| `ggml_src_ggml-cuda_convert.cu.patch` | Guards IQ dequantization cases in `ggml_get_to_bf16_cuda` and `ggml_get_to_fp16_cuda` |
| `ggml_src_ggml-cuda_cpy.cu.patch` | Guards the `f32 → IQ4_NL` copy helper and its dispatch case |
| `ggml_src_ggml-cuda_mmq.cu.patch` | Guards IQ cases in `ggml_cuda_mul_mat_q_switch_type` and in the `ggml_cuda_should_use_mmq` support/heuristic switches (including the `IQ2_XS`/`IQ2_S` RDNA case, which v1.1.1 extended to RDNA4_M). v1.1.1's `mmq-few.cu` instantiates its own IQ templates and is not guarded |
| `ggml_src_ggml-cuda_mmq-config.cuh.patch` | Guards the `extern DECL_MMQ_CASE(...)` declarations for IQ types (in `mmq.cuh` until v1.2.0 moved them here) |
| `ggml_src_ggml-cuda_mmvq.cu.patch` | Guards IQ cases in `get_vec_dot_q_cuda` and `get_vdr_mmvq` |

### CPU Performance Optimizations (llamafile #975)

These patches restore llamafile's optimized CPU kernels (TinyBLAS matmul, AVX-512 flash-attention helpers) on top of upstream's CPU backend, and tune CPU-only defaults. The hooks call into symbols exported from `llamafile/sgemm.cpp` and are compiled only when `GGML_USE_LLAMAFILE` is defined.

| Patch | Description |
|-------|-------------|
| `ggml_src_ggml-cpu_ggml-cpu.c.patch` | Routes MoE matmul (`ggml_compute_forward_mul_mat_id`) through `llamafile_mixmul` / `llamafile_mixmul_iqk`, mirroring the dense-matmul `llamafile_sgemm` hook; reserves work-buffer space for the MoE kernel in `ggml_graph_plan` via `llamafile_mixmul_needs` (in the `GGML_OP_MUL_MAT_ID` case, after upstream's tiled workspace; on the v0.8.0 bump the hunk's context drifted and `patch` silently placed it in `GGML_OP_OUT_PROD`, so check its position on each bump). v0.8.0 replaced the IQ panel path (`iqp.cpp`) with a tiled k-quant matmul (`ggml-cpu/tiled/`) that runs before these hooks, but it is compiled only under `__AVX__`/`__AVX2__`/`__AVX512VNNI__` and the cosmocc build compiles `ggml-cpu` at baseline ISA, so in llamafile it always declines and the TinyBLAS hooks keep handling those matmuls. v1.1.1 added an optional weight scale to `ggml_mul_mat_id_ext` (`src[3]`, applied after the expert loop by `ggml_compute_forward_mul_mat_id_scale`), so when `llamafile_mixmul` takes the op the hook applies the scale before returning, as upstream's `llamafile_sgemm` hook in `ggml_compute_forward_mul_mat` does for `ggml_compute_forward_mul_mat_scale`. Also routes dense BF16 matmul (`ggml_compute_forward_mul_mat`) through `llamafile_mul_mat_sme` on CPUs with ARM SME2, and reserves its work-buffer space via `llamafile_mul_mat_sme_needs` in the `GGML_OP_MUL_MAT` case |
| `ggml_src_ggml-cpu_ops.cpp.patch` | Routes flash-attention inner loops through llamafile's AVX-512 helpers (`llamafile_fa_vec_dot_f16`, `llamafile_fa_fp16_to_fp32_row`, `llamafile_fa_simd_gemm`) in both the one-chunk and tiled FA paths. Until v0.8.0 it also made the one-chunk path accumulate VKQ in f32; v1.1.1 does that upstream (`ggml_vec_mad_f16_f32`, no more `VKQ16`), so for V the patch now converts an f16 row with `llamafile_fa_fp16_to_fp32_row` and accumulates with `ggml_vec_mad_f32` when that helper is available, falling back to upstream's `ggml_vec_mad_f16_f32` otherwise |
| `src_llama-context.cpp.patch` | Defaults `-fa auto` to **off** on CPU-only setups (no GPU devices), since the CPU flash-attention path is slower than the non-FA path on x86; users can still force `-fa on` for memory savings on long contexts |

### Llamafile File Handling

These patches integrate llamafile's file handling APIs for loading models from bundled zip archives and `.llamafile` containers.

| Patch | Description |
|-------|-------------|
| `src_llama-mmap.h.patch` | Adds `has_premapped_content()`, `premapped_content()`, and `get_llamafile()` methods to `llama_file` class |
| `src_llama-mmap.cpp.patch` | Under `COSMOCC`, redirects file open/read/seek/tell/close through llamafile API (`llamafile_open_gguf`, `llamafile_read`, etc.); adds premapped content support to `llama_mmap` using llamafile reference counting (`llamafile_ref`/`llamafile_unref`); skips `munmap` for premapped content; on Windows makes `unmap_fragment()` a no-op, as upstream's `_WIN32` branch does (cosmocc never defines `_WIN32`, so llamafile runs the POSIX branch everywhere, and Windows can only unmap a whole view: cosmo's `munmap` fails with `ENOTSUP`/`EINVAL` on a sub-range, which printed "munmap failed" warnings and left the view mapped at exit). Memory use then matches the official llama.cpp Windows build: the whole file stays mapped after GPU offload in both |
| `ggml_src_gguf.cpp.patch` | Adds `tell()`/`seek()` to `gguf_reader`; under `COSMOCC`, adds `gguf_llamafile_reader` that reads via llamafile API; templatizes `gguf_init_from_reader_impl` so both readers work; redirects `gguf_init_from_file` through `llamafile_open_gguf` (supports `/zip/` paths, `.llamafile` containers) |

### Server Integration

| Patch | Description |
|-------|-------------|
| `tools_server_server.cpp.patch` | Makes `server_main()` the real entry point (upstream's `llama_server(argc, argv)` becomes a thin wrapper around it) and adds `on_ready`/`on_shutdown_available` callbacks for combined TUI+server mode. v0.8.0 (#31113) split the server into `server_run_router()` / `server_run_instance()` / `server_run()`; the callbacks (and `argv`, for `--rpc` detection) now travel in upstream's `server_run_opts`, and `on_ready`, `on_shutdown_available`, and the sandbox all live in `server_run_instance()` (the router stays unsandboxed, as before). The sandbox is also skipped under `--connect` (new in v0.8.0), which spawns `llama-connect` after the lock and would otherwise fail to start; adds Metal/GPU backend trigger before `common_init()`; installs the sandbox (`llamafile_sandbox_server()`, issue #930) — the mechanism lives in `llamafile/sandbox.c`; the patch fills a `llamafile_sandbox_spec` with the on-disk paths the loader opens after the lock (model, mmproj, media dir, LoRA, draft model, control vectors, public path as read; slot-save and prompt cache as read-write), detects outbound-needing features (`--rpc` via argv/env, MCP proxy, server tools) to relax `anet`→`inet`, passes `FLAG_confine_reads` for opt-in unveil(), binds the listening sockets first (`ctx_http.bind_socket()`, so a `--host /path.sock` Unix socket exists before `anet` forbids creating one, issue #971), quiesces the log worker (`common_log_pause`/`resume`, so no thread escapes the per-thread filter) around the call, before the HTTP listener spawns and before model load, and skips it in combined/GPU modes; adds Cosmopolitan-specific standalone `main()` with `cosmo_args`, verbose flag handling, `--unsecure` consumption (`llamafile_consume_flag`), and GPU pre-initialization; handles `LLAMAFILE_TUI` exit to avoid Metal cleanup crashes; adds `llamafile_server_decide()`, which answers one `POST /v1/systemone` request in-process with no HTTP listener, for `llamafile --cli` with a decision model (`llamafile/decision.cpp`): it reuses `server_prepare_params()`, `server_context`, `server_routes` and `ex_wrapper()` so the answers and errors are the server's, runs `start_loop()` on the calling thread and the handler on a second one, which calls `terminate()` once the handler returns (since v1.2.0 the queue honors a `terminate()` that arrives before `start_loop()`, so a request rejected before any task is queued ends the loop as well; through v1.1.1 the second thread first had to wait for the loop to answer a metrics task). It returns the HTTP status, or -1 for parameters the server rejects and -2 for a model that fails to load |
| `tools_server_server.cpp.patch` (startup order) | v1.1.1 (#32398) starts the HTTP server *before* resolving `-hf`/`--model-url` downloads, so `/health` answers during the download. That would spawn the HTTP thread pool before the sandbox, whose per-thread filter must be installed while the process is single-threaded, and the download needs outbound network that `anet` forbids. Under `COSMOCC` the early `ctx_http.start()` is compiled out and the server starts after the model is resolved and the sandbox installed (resolve → sandbox → start), as in v0.8.0: no `/health` during an `-hf` download |
| `tools_server_server-http.h.patch` / `tools_server_server-http.cpp.patch` | Splits the bind out of `server_http_context::start()` into `bind_socket()`, which `start()` calls if it hasn't run yet, so the server can bind before installing the sandbox (issue #971). Since v0.8.0 `start()` binds every listener (one per `--host`) before spawning the HTTP thread pool, and `bind_socket()` does exactly that first part |

**Bitmap hashing needs `vendor/hash`** (added to `BUILD.mk`, not a patch).
b11100 made `mtmd-helper.cpp` derive a bitmap's ID from `hash_sha256_hex()` in
the vendored `vendor/hash`, which upstream links into mtmd as `vendor::hash`.
`BUILD.mk` builds `hash.cpp` and `sha256/sha256.c` into `MTMD_OBJS` (with
`-iquote llama.cpp/vendor/hash`, since `sha256.c` reaches for
`"rotate-bits/rotate-bits.h"`). Upstream's target also builds `xxhash` and
`sha1`; nothing here calls either, and `sha1` would have to be compiled as C++
despite its `.c` extension (its declarations sit in a namespace, and upstream
forces `LANGUAGE CXX` on it), so neither is built. A future caller shows up as
an undefined reference at link.

**Image decoding needs `vendor/wuffs`** (added to `BUILD.mk`, not a patch).
v1.2.0 replaced the vendored `stb_image.h` with Wuffs: `mtmd-helper.cpp`
decodes through the `wuffs_image_*()` wrappers in `vendor/wuffs/wuffs-image.c`,
which upstream links into mtmd as `vendor::wuffs`. `BUILD.mk` builds
`wuffs-image.c` and `wuffs-v0.4-impl.c` into `MTMD_OBJS`. The second one
compiles Wuffs' drop-in replacement for the stb_image API
(`WUFFS_CONFIG__ENABLE_DROP_IN_REPLACEMENT__STB`), which defines
`stbi_load_from_memory()`, `stbi_image_free()` and the rest as external
symbols: `llamafile/image.cpp` calls those and resolves them here, as it
resolved them to `mtmd-helper.cpp`'s `STB_IMAGE_IMPLEMENTATION` before, and a
binary that links mtmd must not also link `third_party/stb`'s `stb_image.o`.
Two things differ from stb. Upstream's `wuffs-config.h` enables the PNG, JPEG,
GIF, BMP, TGA and PNM decoders, so Radiance HDR, PSD and PIC files, which stb
decoded, are no longer images to mtmd, `is_image()` or `/upload`. And asked for
three channels the drop-in scales the colors by alpha where stb dropped the
alpha channel: `print_image()` asks for four and drops it, as `wuffs-image.c`
does for the copy the model gets. `tests/print_image_test.cpp` links this
decoder and checks both.
Wuffs' license is appended to `llamafile-files/common/license.cpp`, and so is
`licenses/LICENSE-shaderc` (Shaderc, glslang and SPIRV-Tools, which the Vulkan
module links since v1.2.0), as upstream's generated list has it.

**The MoE cache reads its experts through mmap.** v1.2.0's
`llama-moe-cache.cpp` can read the experts it uploads with direct I/O from a
pool of worker threads, when they are larger than the available memory or
`LLAMA_MOE_CACHE_DIRECT_IO=1` is set. The reader and the available-memory
probe are compiled only under `__linux__`, `_WIN32` or `__APPLE__`, none of
which cosmocc defines, so a llamafile never switches to it on its own and reads
through mmap; with `LLAMA_MOE_CACHE_DIRECT_IO=1` it logs *"direct I/O is not
supported on this platform"*. Its other path, page-locking the mmap'd experts
through the CUDA module, does run in a llamafile (see
`src_llama-moe-cache.cpp.patch` under `GGML_CALL` above). Enabling direct I/O would take a platform patch, and its workers wait on
untimed condition variables (`cv_work`, `cv_done`), which would then need the
`wait_for(30s)` treatment described under Threading and Signal Handling.

**Subprocess support needs `-DLLAMA_SUBPROCESS`** (set in `BUILD.mk`, not a
patch). b10441 moved child-process spawning into `common_subproc`
(`common/subproc.*`, wrapping the vendored `sheredom/subprocess.h`) and put it
behind a build gate; before that `server-models.cpp` included `subprocess.h`
unconditionally, so the cosmocc build got it for free. Upstream's CMake
defaults the option ON except on iOS/Android/WASM. It gates three server
features, all reachable from llamafile since `args.cpp` strips only
llamafile's own flags and passes the rest to `common_params_parse`:

- **MCP stdio servers** (`--mcp-servers-config`, `--mcp-servers-json`) —
  `server-mcp.cpp` spawns them and, unlike the other two, does **not** check
  `common_subproc::is_supported()`, so without the define they fail silently
  rather than reporting an error.
- **`--tools`** — `server-tools.cpp` throws *"subprocess is not enabled
  on this build"*, caught into a clean `return 1`.
- **Router mode** — `llama-server` with no model; `init_routes()` throws the
  same message, and the server exits at startup.

The macro also switches `subprocess_s` between its real and dummy definition
in `subproc.h`, so every object that can reach that header must be compiled
with it. Enabling it pulls `subprocess.h` into the build, which needs the
Cosmopolitan fix in the patch table above.

The web UI moved upstream from prebuilt `tools/server/public/*` assets to
a Svelte/PWA project, embedded into the binary at build time; it lived under
`tools/ui/` until v1.1.1 moved it to `ui/apps/chat/`. cosmocc has no JS toolchain, so `fetch-ui-assets.sh`
(run by `apply-patches.sh` / `make setup`) downloads the prebuilt site
**tarball** `dist.tar.gz` (plus its `.sha256`) from the `ggml-org/llama-ui`
Hugging Face bucket — picking the newest `bNNNN` tag `<=` our pinned build —
verifies it, and extracts the whole static site into
`llama.cpp/ui/apps/chat/dist/` (gitignored upstream). The modern site is no longer four flat files
(`bundle.css`/`bundle.js`/`index.html`/`loading.html`) but a hashed tree
(`_app/immutable/bundle.HASH.js`, a service worker, manifest, icons, splash
screens). To keep the embedded payload small, the script also builds a
`dist/_gzip/` mirror with every file gzip-compressed under its original name.

b11100 deleted upstream's standalone `tools/ui/embed.cpp` and replaced it with
`scripts/ui-assets.cmake`, which provisions the assets and renders
`ui.{cpp,h}.in` (in `ui/apps/chat/` since v1.1.1) into `ui.cpp`/`ui.h` inside
a CMake build. There is no
CMake step in the cosmocc build, so **`ui-embed.sh` does that rendering** — a
translation of that script's `emit_files()`, in the same spirit as `BUILD.mk`
being a translation of llama.cpp's CMake build.

The important property is that it renders **upstream's own templates**, so the
generated interface (`llama_ui_find_asset` / `llama_ui_get_assets` /
`llama_ui_use_gzip` and `LLAMA_UI_HAS_ASSETS` — all that the unpatched
`server-http.cpp` consumes) tracks upstream automatically and cannot drift.
Only the substitutions live on our side: `@ASSET_ARRAYS@`, `@ASSET_TABLE@`,
`@N_ASSETS@`, `@USE_GZIP@` and the `#cmakedefine`. ETags are the SHA-256 of the
embedded bytes, as upstream computes them; the MIME table mirrors
`mime_from_ext()`, and an extension missing from it degrades to
`application/octet-stream` rather than breaking anything.

At build time `llama.cpp/BUILD.mk` runs `ui-embed.sh <out_cpp> <out_h> [dist]`,
which walks `dist/` (using the `dist/_gzip/` mirror when present, so the
embedded bytes are gzip-compressed) and writes
`o/$(MODE)/llama.cpp/tools/ui/ui.{cpp,h}`, compiled like any other C++ source
and linked into `llama-server` and `llamafile`. `server-http.cpp` registers a
route per embedded asset (`index.html` at `/`) and serves them with
`Content-Encoding: gzip`. If the download fails (offline, version not yet on
HF) the fetch script leaves `dist/` empty; `ui-embed.sh` then emits the
no-asset stub and the `LLAMA_UI_HAS_ASSETS` guard keeps the UI routes
unregistered, so the REST API still works. A zero-length asset takes the same
path, with a warning — upstream hard-errors there, but aborting a whole build
over a corrupt UI tarball is the wrong trade for us.

`ui-embed.sh` embeds whatever it is given without validating the set, so the
**one** required-asset check lives in `fetch-ui-assets.sh` (`ui_missing_assets`:
`index.html`, `manifest.webmanifest`, `sw.js`, `build.json`, `version.json`, a
service worker — `service-worker.js`, or `workbox*.js` in older builds — and the
app entry — `_app/immutable/entry/start.*.js` plus a CSS file under
`_app/immutable/assets/` since v1.1.1's split SvelteKit build, or the
single-bundle `bundle*.js`/`bundle*.css` before it). When a downloaded tarball
is partial or has drifted it clears `dist/` and takes the UI-less path. That
list mirrors `ui_validate_assets()` in `scripts/ui-assets.cmake`, which is
upstream's definition of a complete tree and the only remaining sync point in
the UI path — when upstream changes it on a bump, update `ui_missing_assets` to
match, or we will accept a tree upstream considers incomplete (silently broken
UI) or reject one it considers fine (UI-less build).

### Upstream fixes carried ahead of a release

Patches that are **not** llamafile's own: an upstream fix we need before it
lands in a tagged llama.cpp. Drop each one at the bump that first includes it,
rather than reconciling it — `check_patches.sh` will flag it as conflicting
once upstream has the same change.

| Patch | Description |
|-------|-------------|
| *(none at v1.2.0)* | [PR #25584](https://github.com/ggml-org/llama.cpp/pull/25584) (Vulkan "tensor not allocated" on state save/restore with views after a tensor larger than the buffer type's `max_size`, upstream #29221) was carried in `ggml_src_ggml-backend.cpp.patch` through v0.8.0. Upstream fixed the same bug differently in v1.1.1 (a89559540: the planner skips zero-sized ranges, `this_size > 0 &&`), so the carried hunks were dropped in favor of upstream's code |

### Apertus 1.5 image and audio input (upstream PR #33438, carried)

Text support for [swiss-ai/Apertus-v1.5-8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B) is upstream since v1.1.1
(#32880: converter, `vocab_size_out`, chat template and parser). Image and audio input is the open
[PR #33438](https://github.com/ggml-org/llama.cpp/pull/33438) (head `0b740174ca`), carried here so that mmproj files
converted with it work in llamafile. Drop these patches at the bump that includes it.

Apertus 1.5 has no projector: its image tokenizer (EMU3.5 IBQ) and audio tokenizer (WavTokenizer) turn an image or a clip
into discrete codes of the text vocabulary, which the language model embeds like any other token. #33438 adds a
discrete-token output to mtmd (`mtmd_get_output_tokens()`, `mtmd_batch_get_output_tokens()`), a helper that decodes those
tokens (`mtmd_helper_decode_tokens_chunk()`, used by `mtmd_helper_eval_chunk_single()` and so by the TUI and `--cli`), and
the server path that calls it from `process_mtmd_chunk()`, on the thread that runs the model. The mmproj is always F32. Its
changes to files llamafile does not build are left out: `tools/mtmd/CMakeLists.txt`, `tools/mtmd/README-dev.md`,
`tools/mtmd/mtmd-cli.cpp`, `tests/test-mtmd-impl.cpp`, `tests/test-mtmd-c-api.c`.

| Patch | Description |
|-------|-------------|
| `conversion___init__.py.patch`, `conversion_apertus.py.patch`, `gguf-py_gguf_constants.py.patch`, `gguf-py_gguf_gguf_writer.py.patch` | `convert_hf_to_gguf.py --mmproj` for `Apertus1p5ForConditionalGeneration`: the vision and audio tokenizer tensors (`v.encoder.*`, `v.quant_conv`, `v.codebook.weight`, `a.encoder.layers.*`, `a.codebook.weight`) and their hparams (codebook size and dimension, token offsets, channel multipliers, attention levels, image pixel limits, audio downsampling ratios, LSTM layers) |
| `tools_mtmd_mtmd.h.patch`, `tools_mtmd_mtmd.cpp.patch`, `tools_mtmd_mtmd-helper.h.patch`, `tools_mtmd_mtmd-helper.cpp.patch` | The discrete-token output of the encoders and the helper that decodes it |
| `tools_mtmd_mtmd-impl.h.patch`, `tools_mtmd_mtmd-model.h.patch`, `tools_mtmd_mtmd-model.cpp.patch`, `tools_mtmd_mtmd-graph.cpp.patch`, `tools_mtmd_mtmd-subcontext.h.patch`, `tools_mtmd_mtmd-subcontext.cpp.patch`, `tools_mtmd_models_models.h.patch` + `llamafile-files/tools/mtmd/models/apertus-vision.cpp`, `apertus-audio.cpp` | Projector types `apertus_vision` and `apertus_audio`: hparams, tensors, and the two encoder graphs (vision: GroupNorm/SiLU resblocks, attention, then an argmax over the codebook in chunks of 64 positions; audio: strided 1D convs, LSTM, codebook argmax). The audio graph grows with the clip, so `ensure_graph_capacity()` makes a new scheduler when a clip needs more nodes; `reset_sched()` gives it v1.2.0's reallocation callback and clears the graph signature that `alloc_graph()` keeps |
| `tools_mtmd_mtmd-image.h.patch`, `tools_mtmd_mtmd-image.cpp.patch`, `tools_mtmd_mtmd-audio.h.patch`, `tools_mtmd_mtmd-audio.cpp.patch` | Preprocessing as `Apertus1p5Processor`: image smart resize within the pixel limits; the audio waveform (24 kHz) peak-normalized to -3 dBFS |
| `tools_server_server-context.cpp.patch` | `process_mtmd_chunk()` decodes a chunk with discrete tokens through `mtmd_helper_decode_tokens_chunk()`, and passes the tokens on to the draft model when speculative decoding is on |
| `llamafile-files/BUILD.mk` | Compiles `apertus-vision.cpp` and `apertus-audio.cpp` |

Changes on top of #33438 (checked against the transformers tokenizers: same codes for PNG images and 24 kHz audio,
except a few near-tie argmaxes on Metal):

| Patch | Description |
|-------|-------------|
| `conversion_apertus.py.patch` (pixel limits) | #33438 reads the image pixel limits from `size` in `preprocessor_config.json`, else from its top level. The checkpoint has no `size` and a top-level `min_pixels` of 65536, which `Apertus1p5ImageProcessor` ignores: it uses `size` or its defaults, 128x128 to 1400x1400. With 65536, images under 256x256 were upscaled and got more codes than in transformers. The converter falls back to the processor's defaults |
| `tools_mtmd_mtmd-model.cpp.patch` (memory estimate) | The vision encoder runs at full image resolution, so its compute buffer grows with the image area. For `apertus_vision`, `mtmd_get_memory_usage()` (`no_alloc`, which the server uses to fit the context) measures it with the largest image (`image_max_pixels`), so the context leaves room for it (8.4 GB on Metal at 1392x1392). The real warmup stays small and the buffer grows when an image needs it; the CLI and TUI do not fit |
| `llamafile-files/tools/mtmd/models/apertus-vision.cpp` (convolutions) | #33438 computes the 2D convolutions as an F32 `ggml_im2col` and a matmul. im2col holds KW*KH copies of the input, 21.9 GB of compute buffer for the largest image, more than most GPUs have. Each convolution is a sum of matmuls, one per kernel tap: a stride 1 tap reads a contiguous run of the padded input (the output is computed on the padded width and cropped once), and the taps of the strided convolutions are copied to be contiguous, so that the CPU matmuls keep TinyBLAS (with a strided `src1` the CPU backend falls back to ggml's generic dot product, built for the baseline ISA in llamafile). The taps are independent, so Vulkan's graph optimizer runs several of them together and keeps all their outputs (2 GB each at full resolution) alive; each tap's weights therefore get `0 * out[0]` of the previous sum added, a data dependency that keeps the taps in order (largest image on Vulkan: 14.3 GB instead of 19.9 GB). Largest image: 8.4 GB, codes unchanged |
| `tools_mtmd_mtmd-model.cpp.patch` (image token limits) | `--image-min-tokens` and `--image-max-tokens` set the pixel limits of `apertus_vision` as for the other projectors (tokens x 16 x 16): #33438 used only the limits from the GGUF. A limit given alone that crosses the other one moves it, so `--image-max-tokens` below the model's minimum still loads. The memory estimate follows the new maximum. `tools_mtmd_mtmd-image.cpp.patch`: when the limits are close, rounding the grid up to the minimum could exceed the maximum (a 16x16 image with `--image-max-tokens 32` got 36 codes); the grid now shrinks to fit, the longer side first, so the maximum wins over the minimum. A maximum smaller than one 16x16 cell is rejected at load. With the model's own limits this never happens, so the codes stay those of transformers |
| `tools_mtmd_mtmd-model.cpp.patch` (attention levels) | `clip.vision.attention_levels` is optional: the converter writes no key for an empty list (`GGUFWriter.add_array()` skips it), and #33438's loader required it |

### Bug Fixes

| Patch | Description |
|-------|-------------|
| `ggml_src_ggml-backend-reg.cpp.patch` | Suppresses debug log noise for non-existent backend search paths (irrelevant for llamafile's DSO loading approach). Since v0.8.0 (#28367) a missing path surfaces as a `directory_iterator` `ENOENT`, so only that error is silenced; other enumeration failures are still logged |
| `ggml_src_ggml.c.patch` | Makes the `ggml_time_ms()`/`ggml_time_us()` call `ggml_time_init()` lazily. The Windows dylibs link their own copy of `ggml.c`, so the DLL's `timer_freq` is never set by the executable's `ggml_init()` and any `ggml_time_*()` call made from inside the DLL divides by zero (`0xC0000094`, surfaced by Cosmopolitan as SIGFPE). First hit when #1051 enabled `-DGGML_CUDA_USE_GRAPHS`, calling `ggml_time_us()` in `ggml-cuda`. Linux/macOS are unaffected (`clock_gettime`, no static divisor). v0.8.0 (#30969) made the division floating-point, so it no longer traps, but `inf` cast to `int64_t` is undefined (INT64_MIN on x86) and every DLL-side timing would be garbage, so the lazy init is still needed.  |
| `src_llama-memory-hybrid-idx.cpp.patch` | Moves the definition of `llama_memory_hybrid_idx::kpool_layout` above the constructor. The constructor instantiates `~unique_ptr<kpool_layout>`, which is `constexpr` with `-std=gnu++23`, so clang instantiates it on the spot and rejects the incomplete type that upstream defines further down the file |
| `ggml_src_ggml-vulkan_ggml-vulkan-buffers.cpp.patch` | `ggml_vk_create_buffer` tries each requested memory type in turn. A failed attempt used to throw a `vk::SystemError` that the loop caught to move on. The patch makes every attempt but the last return a `vk::Result` instead; the last attempt still throws, as upstream does. On Windows the host binary's Cosmopolitan vectored exception handler runs before any `catch` and turns a C++ exception raised in a GPU DLL into SIGSEGV, even one the DLL would catch itself, so a failed first attempt killed llamafile. Hit with v0.8.0 on a GPU without ReBAR (Quadro RTX 6000, 214 MiB BAR heap): once the KV cache filled the BAR heap, the next buffer's BAR attempt failed and llamafile died at "initializing context" for some `-c` values (`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` avoided it). v1.1.1 (#31658) no longer tries BAR memory first on GPUs without ReBAR, but ReBAR GPUs, UMA devices and `GGML_VK_ALLOW_SYSMEM_FALLBACK` still retry. Other exceptions thrown in the DLL, such as an allocation that fails on its last attempt, still end the process on Windows |

A related clang `-std=gnu++23` problem used to need patches for `eagle3.cpp` and
`dflash.cpp`; b11100 defines `build_arch_graph` at the end of both files, after
the specializations, so those two patches were dropped as obsolete. `t5.cpp`
needed one too (forward declarations of its `graph<false>`/`graph<true>`
constructor specializations); v1.1.1 defines its `build_arch_graph` after them
as well, and the unpatched file compiles, so that patch was dropped too. A new model
file that defines `build_arch_graph` before its `graph<...>` specializations
will reintroduce the error, and wants the same treatment.

## Creating New Patches

Files in `llama.cpp` are usually modified in-place for development and testing.
Once they are ready to be committed, you can update all files in the `llama.cpp.patches` directory by running the following:

```sh
# echo y answers the prompt; the subshell restores the cwd even on failure
( cd llama.cpp && echo y | ../tools/generate_patches.sh --output-dir ../llama.cpp.patches )
```

Patch filenames will automatically reflect the file path with underscores replacing slashes (e.g., `common_arg.cpp.patch` for `common/arg.cpp`).
