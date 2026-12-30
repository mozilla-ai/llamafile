# transcribe.cpp Patches for Llamafile

This directory contains the patches and extra files that adapt
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) for
transcribefile: a cosmocc build, and the cross-DSO ABI annotations that
let the host load GPU backends built from llama.cpp's ggml. Only
transcribefile links transcribe.cpp; none of these patches touch
llama.cpp or the llamafile binary.

## ggml alignment with llama.cpp

| tree | ggml |
|---|---|
| transcribe.cpp v0.6.0 (`ggml/UPSTREAM`: ggml-org/ggml `2ca3266` plus transcribe.cpp's own `patches/ggml/`) | 1.1.0 |
| llama.cpp v1.2.0 | 1.3.0 |

transcribefile builds its graphs with transcribe.cpp's own ggml but
runs them on Metal through a dylib built from **llama.cpp's** ggml
sources (`llamafile/metal.c`, `LLAMAFILE_METAL_SOURCES`). The two trees
must agree on everything that crosses that boundary: the backend
interface structs, `struct ggml_tensor`, `struct ggml_cgraph`, the
op-params layout of each op, and the numbering of `enum ggml_op`,
`enum ggml_type`, and `enum ggml_unary_op`/`enum ggml_glu_op` (whose
values travel in `op_params`). The host side (transcribe.cpp's scheduler
and allocator) must also expect what the dylib's backend does, such as
which ops it may over-allocate (`ggml_op_alloc_size_may_expand()`).

Between ggml 1.1.0 and 1.3.0 all of that is identical, with two
exceptions. The first comes from transcribe.cpp rather than from ggml:

- **`ggml_backend_dev_props::device_uuid`.** transcribe.cpp's ggml patch
  `0006-dev-props-device-uuid.patch` adds this member in front of
  `caps`. A dylib built from llama.cpp's ggml has no such member: its
  `get_props()` would write `caps` where the host reads `device_uuid`,
  and the host would read `caps` from bytes the dylib never wrote.
  `ggml_include_ggml-backend.h.patch` moves the member behind `caps`, so
  the struct llama.cpp's ggml knows is a prefix of transcribe.cpp's.
  `ggml_backend_dev_get_props()` zeroes the struct before calling the
  backend, so a GPU device reports no UUID (`--list-devices` prints
  `(none)`); the CPU device is unaffected.
- **`enum ggml_type`.** ggml 1.3.0 adds `GGML_TYPE_PTQ1_0 = 143` and
  moves `GGML_TYPE_COUNT` from 44 to 144. No existing type is renumbered,
  and transcribe.cpp never creates a tensor of the new type, so every
  type that crosses the boundary has the same value on both sides.

What ggml 1.2.0 and 1.3.0 add on top is opt-in for the code that builds
the graph, and transcribe.cpp's ggml never builds it: scale tensors on
`MUL_MAT`/`MUL_MAT_ID` (`ggml_mul_mat_ext`, extra `src` slots that stay
`NULL`), dense flash-attention bias (`ggml_flash_attn_ext_set_bias` with
no indices; the indexed form uses the same `src[6]`/`src[7]` slots in
both versions), internal ops (`GGML_OP_CUSTOM` with a `NULL`
function), and from 1.3.0 BF16 activations (`ggml_set_compute_type()`,
`ggml_set_type()`; without them every result stays F32).

transcribe.cpp also calls ggml-metal's own API, in
`src/transcribe-load-common.cpp`, under `TRANSCRIBE_HAS_METAL` (defined
in `llamafile-files/BUILD.mk`): `ggml_backend_is_metal()`,
`ggml_backend_metal_supports_family()` and
`ggml_backend_metal_set_abort_callback()`. The last one sets a no-op
abort callback on each Metal backend, which keeps graphs under 256
nodes (a decoder's per-token step) on ggml-metal's overlapped commit
path. `llamafile/metal.c` defines the three as wrappers around the
dylib's functions. A bump that calls another `ggml_backend_metal_*`
function fails to link until `metal.c` forwards it too.

GPU support stays "best effort" while the two trees are different ggml
versions: compare the Metal and CPU transcripts when trying a new model
family.

### Re-checking after a bump

Run this whenever **either** submodule is bumped. After `make setup`
(both trees patched), from the repository root:

```sh
ext() { awk -v b="$1" 'index($0, b) { f = 1 } f { print } f && /^ *};/ { exit }' "$2"; }
cmp_block() {  # <file under ggml/> <first line of the block>
    [ -n "$(ext "$2" llama.cpp/ggml/$1)" ] || echo "!!! '$2' not found"
    diff <(ext "$2" transcribe.cpp/ggml/$1) <(ext "$2" llama.cpp/ggml/$1) || echo "^^^ $2"
}
for b in 'enum ggml_type {' 'enum ggml_op {' 'enum ggml_unary_op {' \
         'enum ggml_glu_op {' 'struct ggml_tensor {'; do
    cmp_block include/ggml.h "$b"
done
for b in 'struct ggml_backend_dev_caps {' 'struct ggml_backend_dev_props {'; do
    cmp_block include/ggml-backend.h "$b"
done
for f in ggml-backend-impl.h ggml-impl.h; do
    diff transcribe.cpp/ggml/src/$f llama.cpp/ggml/src/$f || echo "^^^ $f"
done
m='/^bool ggml_op_alloc_size_may_expand(/,/^}/p'
[ -n "$(sed -n "$m" llama.cpp/ggml/src/ggml-backend.cpp)" ] || echo "!!! may_expand not found"
diff <(sed -n "$m" transcribe.cpp/ggml/src/ggml-backend.cpp) \
     <(sed -n "$m" llama.cpp/ggml/src/ggml-backend.cpp) || echo "^^^ may_expand"
```

A `!!!` line means a pattern no longer matches and the check proved
nothing. The expected differences today are:

- `enum ggml_type`: `GGML_TYPE_PTQ1_0` and the `GGML_TYPE_COUNT` that
  follows it (llama.cpp only, see above).
- `struct ggml_backend_dev_props`: the trailing `device_uuid` member
  (transcribe.cpp only, see above).
- `ggml-backend-impl.h`: the inline `ggml_backend_format_device_uuid()`
  helper (transcribe.cpp only).
- `ggml-impl.h`: the inline helpers of the 1.2.0 features listed above
  (`ggml_get_src_scale`, `ggml_flash_attn_ext_has_bias`,
  `ggml_flash_attn_ext_bias_is_indexed`, `ggml_internal_op_id`) and the
  declaration of `ggml_gallocr_buf_pool_shared()` (1.3.0); llama.cpp
  only. No struct in that file differs.

Then skim a full `diff` of the two `ggml/include/ggml.h` and
`ggml/src/ggml.c`: today they show only the API of those 1.2.0 and 1.3.0
features, doc comments and transcribe.cpp's registration filter. A changed
op-params layout (the `ggml_set_op_params*()` calls in `ggml/src/ggml.c`)
or a changed meaning of a `src` slot of an op transcribe.cpp uses has no
mechanical check; comparing Metal and CPU transcripts is the backstop.

If anything else differs, either mirror it with a patch here or set
`kMetalEnabled = false` in `transcribefile/main.cpp` until transcribe.cpp
catches up (the llama.cpp v0.8.0 and v1.1.1 syncs both shipped that
way, ahead of the transcribe.cpp sync that followed). A new op shifts the
`ggml_op` numbering and crashes in the Metal graph optimizer; a value
inserted into `ggml_unary_op` or `ggml_glu_op` is worse: nothing
crashes, Metal just dispatches the wrong kernels and the transcripts
come out wrong.

When testing Metal after any of these changes, make sure the dylib is
rebuilt: `metal.c` reuses `~/.transcribefile/v/<llamafile version>/ggml-metal.dylib`
whenever it exists, without checking it against the bundled sources.
Remove that directory, or run with `HOME` pointed at an empty directory.

## Directory Structure

```
transcribe.cpp.patches/
├── README.md          # This file
├── apply-patches.sh   # Applies everything below to the transcribe.cpp submodule
├── renames.sh         # File renames/moves (none yet)
├── llamafile-files/   # Files copied into transcribe.cpp
│   └── BUILD.mk       # cosmocc build of transcribe.cpp and its vendored ggml
└── patches/           # Patches for upstream sources
```

`apply-patches.sh` also generates `ggml/src/ggml-version.h` from
upstream's `ggml-version.h.in` (version from `ggml/CMakeLists.txt`,
commit from `ggml/UPSTREAM`), as CMake's `configure_file()` would. It is
a build artifact, not a patch: if `generate_patches.sh` copies it into
`llamafile-files/`, delete that copy.

## Applying Patches

`make setup` applies them. To do it by hand:

```sh
./transcribe.cpp.patches/apply-patches.sh
```

To reset the submodule to its clean state:

```sh
cd transcribe.cpp && git reset --hard && git clean -fdx
```

Regenerate the patches from in-place edits with `tools/generate_patches.sh`
(see `docs/commands/generate-patches.md`).

## Patch Index

### Windows/macOS ABI compatibility (`GGML_CALL`)

Same scheme as `llama.cpp.patches` (see its README for the background):
GPU backends are native shared libraries, while the host is built with
cosmocc, so every function pointer in the backend interface structs and
every implementation stored in one carries `GGML_CALL`
(`__ms_abi__` on x86-64 when `GGML_MULTIPLATFORM` is set, a no-op on
aarch64). As of transcribe.cpp v0.6.0, the patched `ggml-cpu.h` is
byte-identical to llama.cpp v1.2.0's patched copy and
`ggml-backend-impl.h` differs only by transcribe.cpp's inline UUID
helper, so the llama.cpp patch for the same file is the reference when
one of these stops applying. `ggml-backend.cpp` was byte-identical to
llama.cpp's through v1.1.1; ggml 1.3.0 (llama.cpp v1.2.0) changed that
file upstream, so its llama.cpp patch now shows where the `GGML_CALL`
annotations go without applying as is. `ggml-cpu/repack.cpp` gets
the same `GGML_CALL` hunks but not llama.cpp's `GGML_CPU_GENERIC` guard
on the ARM Q4_0/Q8_0 repack: transcribe.cpp loads its weights into the
default CPU buffer type and never requests the repack one.

| Patch | Description |
|-------|-------------|
| `ggml_include_ggml-backend.h.patch` | Defines `GGML_CALL`; adds it to the `get_proc_address` return typedefs. Also moves `ggml_backend_dev_props::device_uuid` behind `caps` (see "ggml alignment with llama.cpp" above) |
| `ggml_include_ggml-cpu.h.patch` | Adds `GGML_CALL` to `ggml_backend_cpu_set_n_threads` and `ggml_backend_cpu_set_abort_callback` (returned via `get_proc_address`) |
| `ggml_src_ggml-backend-impl.h.patch` | Adds `GGML_CALL` to every function pointer of the interface structs and of `ggml_backend_graph_optimize_params`; adds the `free_struct` buffer callback (cross-module memory: a buffer allocated by a dylib is freed by it). Same hunks as the llama.cpp patch for the same file |
| `ggml_src_ggml-backend.cpp.patch` | `GGML_CALL` on the CPU buffer, buffer-type and multi-buffer callbacks; `free_struct` support in `ggml_backend_buffer_free`; turns the scheduler's `add_alloc_dep` and `add_scratch` lambdas into named `GGML_CALL` functions with file-scope state (a lambda cannot carry the attribute; the Metal backend calls them from the dylib). Also carries an upstream fix (see "Upstream fixes" below) |
| `ggml_src_ggml-backend-meta.cpp.patch` | `GGML_CALL` on all meta device/buffer/backend callbacks |
| `ggml_src_ggml-cpu_ggml-cpu.cpp.patch` | `GGML_CALL` on the CPU backend, device and registry callbacks and on the `get_proc_address`-returned functions |
| `ggml_src_ggml-cpu_repack.cpp.patch` | `GGML_CALL` on the repack buffer and buffer-type callbacks |

### Upstream fixes

An upstream fix we need before it lands in transcribe.cpp's ggml. Drop
it at the bump that first includes it (the patched file then stops
being different from upstream on that line).

| Patch | Description |
|-------|-------------|
| `ggml_src_ggml-backend.cpp.patch` (part) | [PR #25584](https://github.com/ggml-org/llama.cpp/pull/25584) as merged upstream (`a89559540`, in ggml 1.2.0 but not in 1.1.0): one line in `ggml_backend_buft_alloc_buffer_n_plan()`. When a buffer type has a `max_size`, a zero-size item (a view) that follows a tensor larger than `max_size` used to start a new range; a range made only of views is never planned, and those views kept `data == NULL`. Since the Metal backend leaves `alloc_buffer_n` unset, this host-side code allocates for every backend. Not reachable today (CPU's `max_size` is `SIZE_MAX`, Metal's is the device's `maxBufferLength`); it becomes reachable once a backend with a small `max_size`, such as Vulkan (1 GiB), is wired up |

### transcribefile entry point

| Patch | Description |
|-------|-------------|
| `examples_cli_main.cpp.patch` | Renames the CLI's `main()` to `transcribe_cli_main()` and drops the standalone `main()` under `-DTRANSCRIBEFILE`, so `transcribefile/main.cpp` owns the entry point (bundled `/zip/.args`, GPU loading) |

## Build Notes (`llamafile-files/BUILD.mk`)

- transcribe.cpp ships its own ggml (see `ggml/UPSTREAM`); it is built
  here CPU-only with `-DGGML_CPU_GENERIC` (one fat binary for x86-64 and
  aarch64), like llama.cpp's.
- The transcribe library is compiled as C++17, as upstream's CMake does
  (`CMAKE_CXX_STANDARD 17`), overriding the global `-std=gnu++23`: it
  relies on C++17 semantics such as `std::filesystem::path::u8string()`
  returning `std::string`.
- Source lists mirror `src/CMakeLists.txt`,
  `ggml/src/CMakeLists.txt` and `ggml/src/ggml-cpu/CMakeLists.txt`;
  the CLI sources (`examples/cli/*.cpp`) are listed in
  `transcribefile/BUILD.mk`.
