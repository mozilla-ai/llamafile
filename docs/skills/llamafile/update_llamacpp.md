# Keeping llamafile updated with upstream llama.cpp

llamafile relies on llama.cpp for many of its functionalities. Keeping it up-to-date
with the latest version upstream is generally a good practice, as it brings both
bugfixes and support for recent models and features.

This document is the canonical procedure for a llama.cpp bump. It is built by
**composing small, single-purpose tools** — do not improvise around them.

## Tools and their one job each

| Tool | One job | Run from |
|------|---------|----------|
| `make reset-repo` | Clean slate: drop all local changes, reset submodules | repo root |
| `make setup` | Pull submodules **and** apply patches (+ fetch UI assets). Needs a clean tree (can't pull onto a dirty one). Doubles as the patch-**application** test. | repo root |
| `tools/check_patches.sh` | Triage **only**: of the pre-existing patches, which still apply to the freshly-bumped submodule (line-number fuzz tolerated) and which need hand-work. Prints the conflicting patch's name and file:line. | repo root |
| `apply-patches.sh --tolerant` | Reconcile-apply during a bump: apply every patch that fits, leave one `.rej` per drifted hunk (instead of aborting like strict `setup`), and do the non-patch steps (copy `llamafile-files/`, remove Makefile, fetch UI). | repo root |
| `llamafile:generate-patches` | Regenerate **all** patches from in-place submodule edits. The only sanctioned way to produce patches. | (wraps the `cd`) |
| `llamafile:verify-clean` | Clean round-trip: `reset-repo` → `setup` → clean build → `check`. The post-generate verification. | repo root |
| `llamafile:build` / `llamafile:check` | Build all targets / run unit tests. | repo root |

### DO / DON'T

- **DON'T** craft or edit patches with `git diff` / `git apply`. Patch *production*
  is `llamafile:generate-patches`; patch *triage* is `check_patches.sh`; patch
  *round-trip verification* is `llamafile:verify-clean`.
- **DON'T** hand-roll `for p in patches/*.patch; do git apply --check ...` loops.
  That is what `check_patches.sh` (forward, pre-edit) and `verify-clean` (full
  round-trip, post-generate) already do.
- **DON'T** rebuild incrementally after a reset/setup — always clean build
  (`verify-clean` does this). Stale objects link silently otherwise.
- **DON'T** run `generate-patches` until the in-place edits are *proven* (clean
  build succeeds and llamafile runs as expected).
- **DO** use `git diff $OLD_ID..$COMMIT_ID` for **upstream-drift recon only**
  (seeing what changed upstream to drive BUILD.mk / integration work). That is
  the one legitimate ad-hoc `git diff` use.
- **DO** reconcile with `apply-patches.sh --tolerant` for the whole set at once,
  or `git apply --reject <patch>` for a single drifted patch (Step 3):
  each applies every hunk that still fits and drops only the stragglers as `.rej`
  files, so a 50-hunk mechanical patch (e.g. the `GGML_CALL` ones) collapses to
  hand-editing the 1–2 hunks that actually moved. This is distinct from — and
  doesn't violate — the DON'Ts above: `check_patches.sh` triages (file-level,
  pre-edit), `generate-patches` produces, and `--reject` is just a precise way to
  *apply* during reconciliation. Delete the `.rej` files once reconciled (they'd
  otherwise be picked up as untracked files).

## The procedure

### Step 0 — Starting state (fresh clone vs. already-set-up worktree)

The steps below assume a **clean** tree: submodules at their pinned commits with
no patches applied. A fresh clone is clean; a worktree you (or a previous
session) already ran `make setup` on is **not** — the applied patches live as
uncommitted working-tree changes inside the submodules (`git status` shows
`m llama.cpp`, `m whisper.cpp`, …), and Step 1's `git submodule update` will not
run over them.

If the tree is already set up, reset to a clean slate first — this is the common
case when resuming a bump in an existing worktree:

```bash
make reset-repo   # drops applied patches, resets all submodules
```

`reset-repo` and `setup` use **bare** `make` — both are exempt from the cosmocc
version check, and `setup` must run bare on a fresh clone since it downloads
cosmocc (every *other* target uses `.cosmocc/5.1.0/bin/gmake`). `reset-repo` is
destructive (it `rm -rf`s each submodule dir before restoring it), so a
permission-gated environment may prompt or block it; if bare `make` is blocked,
the equivalent `.cosmocc/5.1.0/bin/gmake reset-repo` usually goes through.

### Step 1 — Bump the submodule

Creates a new branch with the submodule at its latest commit. The tree is now
clean and patches are **not** yet applied (fresh upstream code).

```bash
git submodule update --init llama.cpp

cd llama.cpp
OLD_ID=`git rev-parse HEAD`
git fetch origin master
COMMIT_ID=`git rev-parse origin/master`
git checkout origin/master
cd ..

git checkout -b llamacpp_$COMMIT_ID
git add llama.cpp
git commit -m "Update llama.cpp submodule to $COMMIT_ID"
```

**To bump to a specific tag/release** (e.g. syncing to `b10083`) instead of the
latest master, resolve the tag to a commit for `$COMMIT_ID` — replace the
`fetch`/`checkout` lines above with:

```bash
git -C llama.cpp fetch origin --tags
COMMIT_ID=`git -C llama.cpp rev-list -n1 b10083`   # <tag> -> commit sha
git -C llama.cpp checkout $COMMIT_ID
```

Branch/commit naming: the repo convention is release-based, not raw-SHA — branch
`llamacpp-bNNNN` and commit `Update llama.cpp to bNNNN (<short-sha>)` (e.g.
`llamacpp-b10083`, `Update llama.cpp to b10083 (846e991)`). Use that in place of
the `llamacpp_$COMMIT_ID` form above when bumping to a tagged release; the branch
may already exist, in which case just switch to it instead of `checkout -b`.

Keep `$OLD_ID` and `$COMMIT_ID` — you need them for drift recon below.

### Step 2 — Triage the existing patches

Run `tools/check_patches.sh` from the repo root. It reports, for each existing
patch, whether it still applies to the bumped submodule. This is *triage only*:
it tells you which patches are free and which need reconciliation. A patch may
be accepted despite line shifts — that fuzz is fine and welcome.

`check_patches.sh` uses `git apply --check`, which tolerates line **offset** but
not changed context — stricter than the actual apply (`patch -p1`, via `setup` or
`--tolerant`, which applies with fuzz). So triage tends to *over*-report: a patch
flagged here may still apply cleanly under `--tolerant` and leave no `.rej`.

A patch that **fails** triage has three possible fates, not one — decide which
before editing:
- **Reconcile** — upstream moved the code; reproduce the patch's intent against
  the new source (the common case).
- **Drop as obsolete** — upstream **absorbed** the change, so the patch is now
  redundant (this bump: upstream added the `<algorithm>` include `ngram-mod`
  patched in, and replaced the async shader-compile the Vulkan patch was
  rewriting). Applying it would duplicate/conflict. Don't reconcile it — delete
  it (see Step 5 for the cleanup gotcha).
- **Split** — part still applies, part is obsolete; keep the live hunks, drop the
  rest (`git apply --reject` makes this visible).

### Step 3 — Reconcile (edit llama.cpp in place)

Make the submodule build and work against the new upstream, editing files
**in place** (never editing patch files):

- Apply the patches that triage showed as clean; for the conflicting ones,
  hand-edit the new llama.cpp code to reproduce each patch's intent (use
  `git apply --reject` to isolate just the drifted hunks — see DO/DON'T).
- **BUILD.mk source lists:** add new upstream sources, drop deleted ones, fix
  renames. Drive this from drift recon:
  `cd llama.cpp && git diff --stat --summary $OLD_ID..$COMMIT_ID -- src/ common/ ggml/ tools/ ':(exclude)tools/ui'`
  (exclude `tools/ui` — the web UI ships via `fetch-ui-assets.sh`, not patches or
  BUILD.mk, and its churn otherwise dominates the diff; since v1.1.1 the UI
  lives in top-level `ui/apps/chat/`, outside these paths anyway)
  and cross-check against `llama.cpp/CMakeLists.txt` (the `src/models/` and
  `tools/mtmd/models/` dirs are globbed there, so *every* new `.cpp` is a real
  TU). A new source usually has to be listed in **more than one place** — see the
  "keep-in-sync" list under "Recurring breakage". Missing one fails as a
  link-time `undefined reference`, often only at `verify-clean`, not as a compile
  error.
- **llamafile integration:** reconcile any upstream API change that llamafile's
  **own** code calls — these live outside the patch set (in `llamafile/`) and
  surface as *compile errors at build*, not in triage. The usual suspects are the
  `chatbot_*` files and the server bridge; this bump, `mtmd_helper_bitmap_init_*`
  gained a `placeholder` arg and changed return type, breaking
  `chatbot_eval.cpp`/`chatbot_cli.cpp`. When the build errors in a `llamafile/`
  file, grep `llamafile/` for the changed symbol.
- **Buildable dirty tree:** `make setup` does more than apply patches — it copies
  `llamafile-files/` into the submodule (`BUILD.mk`, `common/license.cpp`),
  removes the upstream `Makefile`, and fetches the UI. If you reconcile by hand
  (applying patches directly rather than via `setup`, e.g. because some patches
  don't yet apply), replicate those steps or the build fails on a missing
  `BUILD.mk`/`license.cpp`. Also: a full build needs **all** submodules
  initialized (`reset-repo` deinits them all); to prove *just* llama.cpp,
  `.cosmocc/5.1.0/bin/gmake o/$(MODE)/llama.cpp`.

Reconcile with the pre-built tools — don't hand-roll `git apply` loops. After
the bump the tree is pristine upstream with **none** of llamafile's changes;
re-applying the patch set *replays* those changes onto the new base (a rebase),
and Step 5 regenerates the patches from the result. Run on the clean, freshly
bumped tree:

- **Triage** already named (Step 2) the conflicting patches and their file:line —
  `check_patches.sh` prints the `git apply --check` diagnostic under each failing
  patch's name.
- **No conflicts (the common case):** just run `make setup`. It applies every
  patch and does the non-patch steps (copies `llamafile-files/`, removes the
  Makefile, fetches the UI) deterministically.
- **Conflicts:** strict `make setup`/`apply-patches.sh` is fail-early (aborts on
  the first reject), so use the tolerant variant, which applies every hunk that
  fits, does the same non-patch steps, and leaves one `*.rej` per drifted hunk
  (listing them at the end):

  ```bash
  ./llama.cpp.patches/apply-patches.sh --tolerant
  ```

  Edit each `*.rej` into place — the one irreducibly-manual step (see the
  `git apply --reject` note in DO/DON'T) — then delete them:

  ```bash
  find llama.cpp -name '*.rej' -delete
  ```

### Step 4 — Prove the reconciliation works (on the dirty tree)

Before generating any patches, prove the in-place edits actually work:

- Clean build (`llamafile:clean` then `llamafile:build`) and `llamafile:check`.
- Run llamafile as expected — ideally the integration tests. Runtime / GPU /
  platform validation is your hardware's job (see handoff checklist).
- **Capturing build output:** a full clean build takes minutes — run it
  backgrounded. Never write logs or relevant artifacts under `o/`: the clean
  step does `rm -rf o`, so a redirect to `o/build.log` fails *before* the build
  starts and reads like a build failure (and any other artifact left there is
  wiped). Keep them in a scratch dir outside `o/`.

Only proceed past this gate once the build is green and llamafile runs. Patches
generated from unproven edits bake in breakage.

### Step 5 — Regenerate the patches

Run `llamafile:generate-patches`. It rewrites the full patch set from your
proven in-place edits (refreshing line numbers — this resilience is welcome).
New/untracked files (including `BUILD.mk`) are routed to `llamafile-files/`.

**Gotcha — it only writes, never deletes.** A patch you dropped as obsolete
(Step 2) has no corresponding edit, so `generate-patches` simply doesn't
regenerate it — but the **old `.patch` file lingers** and keeps getting applied
by `setup`. Manually `git rm llama.cpp.patches/patches/<dropped>.patch` for each
one. Sanity-check: `ls llama.cpp.patches/patches | wc -l` should equal what you
expect (old count − dropped + added).

Update `llama.cpp.patches/README.md` for any patch added/removed/materially
reworked.

### Step 6 — Verify by clean round-trip

Run `llamafile:verify-clean`. `reset-repo` → `setup` re-applies the **new**
patches onto a clean tree (erroring if any patch is broken), then a clean build
and `check`. A green round-trip proves the committed patch set is internally
consistent.

## Host verification is necessary, not sufficient

`verify-clean` only exercises the CPU build on the host. It does **not** cover
the things that broke in every past bump. Hand these off for testing on real
hardware/platforms and report them in the PR:

- [ ] CUDA / ROCm smoke test on a Linux GPU box
- [ ] Windows smoke test (incl. GPU DSO extraction — see "Permission denied" class)
- [ ] macOS Metal runtime compile + run — first bump the llamafile version or
      `rm -rf ~/.llamafile/v/<VERSION>`, else you test a **stale cached Metal
      dylib** from before the bump (looks like a Metal regression; see
      testing.md "stale per-version cache"). In-session, run with `HOME` set to
      an empty scratch directory instead (one per build when comparing against
      a baseline binary of the same llamafile version)
- [ ] Web UI serves — **host-checkable, do it in-session**: `llama-server` starts
      in *router mode with no model*, so launch it and `curl` the routes. `GET /`
      → 200 `index.html`; the hashed bundles under `/_app/immutable/...` (read the
      paths out of `index.html` — they're content-hashed, not `/bundle.js`) → 200.
      With a gzip build (`llama_ui_use_gzip()`), send `Accept-Encoding: gzip` or
      assets return **415**, and expect `Content-Encoding: gzip` on the response.
- [ ] Server shutdown — **host-checkable**: once `/health` answers 200, `SIGINT`
      and `SIGTERM` each end `llamafile --server` with exit code 0
      (`tests/test_server.py::TestServerShutdown`). Repeat it on Linux with
      `--gpu nvidia`: there the handler runs on a thread of the CUDA driver,
      which is where v1.2.0 kept running (see "Signal handlers on GPU driver
      threads" below). Start the
      server in the foreground of a script, or reset the disposition first
      (`perl -e '$SIG{INT}="DEFAULT"; exec @ARGV' ...`): a shell without job
      control starts `&` jobs with `SIGINT` ignored, so the server ignores it
      until it installs its own handlers after the model load, which looks like
      a hang. On Windows the same check is Ctrl+C in a console, which
      Cosmopolitan delivers as `SIGINT`: the server exits 0, and a second
      Ctrl+C ends it at once with exit code 1. A process started under `sshd`
      inherits the "ignore Ctrl+C" attribute, so a test has to clear it
      (`SetConsoleCtrlHandler(NULL, FALSE)`) before it starts the server in its
      own console (`CREATE_NEW_CONSOLE`), and send the event from a helper
      attached to that console (`AttachConsole`, then
      `GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0)`); otherwise the event never
      arrives and every build looks stuck
- [ ] Long-run stability (the `cv.wait` / futex class only shows after hours)

**Reconciled a GPU-only patch?** The host build compiles none of the GPU backends
— CUDA, Vulkan, and Metal DSOs build at runtime on the target — so any hunk you
hand-edited in `ggml-cuda/*`, `ggml-vulkan/*`, or `ggml-metal/*` is **not**
exercised by `verify-clean`; a green round-trip only proves the CPU-path patches.
Call such reconciliations out in the PR and make sure the matching GPU smoke test
above is run before merge.

## Recurring breakage (check these proactively)

Distilled from PRs #941, #951, #983 — these recur almost every bump and are the
bulk of the manual follow-up. Check them in Step 3/4 instead of waiting for them
to surface during your testing:

- **Keep-in-sync coupling points** — a new/renamed source often must be declared
  in several places that don't validate each other. When you touch BUILD.mk
  source lists, walk this whole registry:
  - **`llamafile/BUILD.mk`** — the TUI binary (`o/$(MODE)/llamafile/llamafile`)
    relinks an *explicit* server-object list (`LLAMAFILE_SERVER_SUPPORT_OBJS`)
    that is **separate** from llama.cpp's `TOOL_SERVER_SRCS`. A new
    `tools/server/*` (or mtmd) source must be added to **both**; missing the
    second is a link-time `undefined reference` that only shows at the
    `verify-clean` link step, not as a compile error (this bump:
    `server-schema.cpp`). `agentfile/BUILD.mk` has a third explicit list,
    `AGENTFILE_SERVER_OBJS` (the server-tools objects plus whatever they
    reach): v1.1.1 needed `server-stream.cpp` and `server-task.cpp` there.
  - **GPU runtime build scripts** — the host build never exercises them (GPU DSOs
    compile at runtime on the target). The cuda/rocm scripts collect sources by
    glob (`collect_gpu_sources` over `ggml-cuda/*.cu`) and `vulkan.sh`/`.bat`
    glob `ggml-vulkan/*.cpp`, so *top-level* sources are auto-picked — but
    verify the glob still covers any new **subdir** / non-globbed path, and
    mirror anything explicit into `build-functions.sh`, `cuda.sh`/`.bat`,
    `rocm.sh`/`.bat`, `vulkan.sh`/`.bat`, and the Metal runtime-compile bundle
    (`LLAMAFILE_METAL_SOURCES` in `llamafile/BUILD.mk` plus the yoinks and the
    source table in `llamafile/metal.c`: v1.2.0 added two `fa_*_f8_e4m3.metal`
    kernels, and a missing one fails the Metal compile on the user's machine).
    The Vulkan scripts are a hand translation of
    `ggml/src/ggml-vulkan/CMakeLists.txt`: since v1.2.0 the module compiles its
    shaders at run time, so they build the pinned Shaderc
    (`ggml-vulkan/cmake/shaderc`), run `vulkan-shaders-gen` for the variant
    recipes and `cmake/embed-shader-sources.cmake` for the GLSL sources, and
    link `shaderc_combined` into the module (see building.md). Diff that
    `CMakeLists.txt` and `cmake/` against the old tag on every bump.
    Flash attention is the one CMake-generated piece: `fattn.cu` tests a
    `GGML_CUDA_FA_<K>_<V>` macro for **every** K/V type pair, which upstream's
    `ggml_cuda_fattn_instances()` in `ggml/cmake/common.cmake` defines from its
    `FA_TYPES` list and the `GGML_CUDA_FA_QUANTS` default in
    `ggml/CMakeLists.txt`. Compare both with `FA_TYPES` /
    `FA_DEFAULT_COMBINATIONS` in `build-functions.sh` and the `FA_TYPES` /
    `FA_COMBINATIONS` / fattn-vec file lists in `cuda.bat`,
    `cuda_parallel.bat`, `rocm.bat` and `rocm_parallel.bat` (v1.1.1 added
    `f8_e4m3`; a missing type is `identifier "GGML_CUDA_FA_..." is undefined`).
    Build at least `cuda.sh` on a Linux box before calling a sync done.
  - **`fetch-ui-assets.sh` ↔ `scripts/ui-assets.cmake`** — fetch's
    `ui_missing_assets` must mirror upstream's `ui_missing_assets` /
    `ui_validate_assets` (upstream's `tools/ui/embed.cpp` is gone since b11100;
    see Web UI below and `llama.cpp.patches/README.md`).
  - **`gpu_backend_register_reg()` ↔ `ggml_backend_registry()`** — upstream's
    registry constructor (`ggml/src/ggml-backend-reg.cpp`) registers every GPU
    backend before the CPU one, and upstream code may count on that order (the
    server's mmproj `--fit` reservation does). llamafile loads its GPU module
    after the built-in CPU backend, so `llamafile/gpu_backend.c` moves the CPU
    backend behind it. If the constructor's order changes, change the helper.
- **Upstream splits a patched file.** The patch then conflicts or finds no
  file, and its hunks have to follow the code: grep the new tree for the
  function the hunk touched. v1.2.0 split `ggml-cuda/common.cuh` (into
  `common-arch.cuh`, `common-context.cuh` and others) and `mmq.cuh`
  (`mmq-config.cuh`), and moved the matmul dispatch from `ggml-cuda.cu` to
  `mm.cu`. `generate-patches` writes a patch per modified file, so the split
  shows up as new patch files plus stale ones: `git rm` every patch whose
  target file no longer carries a change, and move its README row.
- **Platform macros under cosmocc.** cosmocc 5.1.0 defines `__unix__` and
  `__COSMOPOLITAN__`, and none of `__linux__`, `__APPLE__`, `_WIN32`. An
  upstream feature gated on the last three silently compiles to its fallback
  (v1.2.0: the MoE cache's direct-I/O reader), and a `__unix__` branch is the
  one llamafile runs on Windows too (v1.2.0: the server's signal handling).
  Grep the upstream diff for new `#if` platform gates and decide each one.
- **Signal handlers on GPU driver threads.** The patches under "Threading and
  Signal Handling" block signals on the main thread and on every thread that
  waits on a condition variable, so the kernel gives `SIGINT`/`SIGTERM` to the
  first thread that leaves them unblocked. With a GPU module loaded that can
  be a thread the driver created (CUDA on Linux; Vulkan's driver threads are
  merely later in the list). Cosmopolitan gives such a thread a TLS block on
  first use, so `errno` and atomics work there, but its `read()`/`write()`
  return `EFAULT` without making the system call when the buffer is on that
  thread's stack, which Cosmopolitan's memory map does not know (v1.2.0: the
  byte `server_fd_waiter::wake()` writes to the self-pipe, so the server
  ignored the first signal). Read what new code reachable from a signal
  handler passes to system calls.
- **`stbi_*` symbols.** `llamafile/image.cpp` calls the stb_image API and
  resolves it to whatever mtmd links: `mtmd-helper.cpp`'s
  `STB_IMAGE_IMPLEMENTATION` through v1.1.1, Wuffs' stb drop-in
  (`vendor/wuffs`, built in `BUILD.mk`) since v1.2.0.
- **`llamafile_server_decide()`** (in `tools_server_server.cpp.patch`) drives
  `server_context` without the HTTP listener, so it depends on the task
  queue's start/terminate ordering. Re-read `server_queue::start_loop()` and
  `terminate()` on each bump and run `test_decision.py` (v1.2.0 made
  the queue honor a `terminate()` that comes before `start_loop()`, which
  removed a workaround).
- **Web UI shipping** changes upstream most cycles, but the *structure* is
  durable. The serve half is upstream's `tools/server/server-http.cpp`, which
  llamafile does not patch: it serves what the generated `ui.{cpp,h}` embed.
  Upstream renders those from its own templates, `ui.{cpp,h}.in` (in
  `ui/apps/chat/` since v1.1.1), with `scripts/ui-assets.cmake`; its old
  `tools/ui/embed.cpp` is gone since b11100. The cosmocc build has no CMake
  step, so **three llamafile glue pieces** stand in for that script:
  `fetch-ui-assets.sh` (downloads, verifies and extracts the HF `dist.tar.gz`,
  checks the tree with `ui_missing_assets`, and builds a `dist/_gzip/` mirror
  so the assets are embedded gzip-encoded: ~5MB of binary growth vs ~17MB
  raw), `ui-embed.sh` (a translation of the cmake script's `emit_files()` that
  fills the templates' `@...@` placeholders) and the UI block in
  `llamafile-files/BUILD.mk` (runs `ui-embed.sh`). Each bump, diff
  `scripts/ui-assets.cmake` and the templates against the old tag:
  - `ui_missing_assets()` / `ui_validate_assets()` changed: update
    `ui_missing_assets` in `fetch-ui-assets.sh` to match. It is the only
    completeness check, as `ui-embed.sh` embeds whatever it is given.
  - `emit_files()` or the templates' placeholders changed: update
    `ui-embed.sh`.
  - The HF bucket layout or the UI directory moved: update
    `fetch-ui-assets.sh` and the `UI_*` paths in `BUILD.mk` (v1.1.1 moved the
    UI from `tools/ui/` to `ui/apps/chat/`).
  Details are in the web UI section of `llama.cpp.patches/README.md`. Symptom
  of a missed bump: `fetch-ui-assets.sh` 404s or rejects the tree, and the
  server builds UI-less. That degrades gracefully, so it is easy to miss:
  check `make setup` for the `fetched + extracted UI assets` line.
- **Other consumers of llama.cpp's ggml.** `stable-diffusion.cpp` compiles
  against llama.cpp's ggml headers, so an API ggml prunes breaks it (v1.1.1:
  `ggml_mul_mat_set_prec`/`ggml_flash_attn_ext_set_prec` → `ggml_prec_set_acc`,
  carried in `stable-diffusion.cpp.patches`). `transcribefile`'s Metal dylib is
  built from llama.cpp's ggml-metal but runs graphs from transcribe.cpp's own
  ggml: run the re-check in `transcribe.cpp.patches/README.md` and test
  `transcribefile --backend metal` with an empty `HOME`; if the boundary drifted,
  set `kMetalEnabled = false` in `transcribefile/main.cpp` (v0.8.0 and v1.1.1
  both did) until transcribe.cpp catches up. `agentfile`'s tools subclass
  `server_tool`, so an `invoke()` signature change fails there first.
- **Cosmopolitan libc gaps**: a libm function cosmocc declares but does not
  define links fine in `llamafile` (if its object is never pulled) and fails in
  another tool (v1.1.1: `llround` in `llama-quant.cpp`, so `llama-quantize`;
  defined since cosmocc 5.0.0). Build *all* targets, not just
  `o//llamafile/llamafile`.
- **Cosmopolitan thread stacks are 80 KiB**: `std::thread`, `std::async` and a
  default pthread get 81,920 bytes (glibc gives 8 MiB, macOS 512 KiB), so an
  overflow upstream never sees can crash llamafile. Suspect it when upstream
  moves work onto a worker thread (callbacks that build JSON or log, especially
  under httplib's redirect chain). Symptom: SIGSEGV on Linux, SIGBUS on macOS,
  with the fault address in the guard page right below a 0x14000-byte stack.
  v1.1.1's download-progress callback (#32398) hit it: `--server -hf` crashed,
  and `common_download.cpp.patch` now gives each download an 8 MiB stack, as
  `llamafile/main.cpp` does for the TUI thread. Run the `online` integration
  tests on at least one platform: deselecting them hid this one on macOS. To
  get a backtrace on macOS, launch under lldb (attaching fails):
  `lldb -- ~/.ape-1.10 <abs path to APE> <args>`, then symbolize the frames
  with `.cosmocc/5.1.0/bin/aarch64-linux-cosmo-addr2line -f -C -e
  o//llamafile/llamafile.aarch64.elf` (return addresses minus 4).
- **cpp-httplib vs the vendored Mbed TLS** (2.x fork, no `MBEDTLS_THREADING_C`):
  new httplib versions add compile-time checks against it (v1.1.1: the
  threading check, silenced with `CPPHTTPLIB_MBEDTLS_SINGLE_THREADED`).
- **TinyBLAS vs ggml quant block formats / cuBLAS API** (`QK*` block sizes,
  strided-batched gemm). Diff ggml quant headers and cuBLAS call sites.
- **`GGML_CALL` annotations** on any new/renamed backend callback (the
  meta-backend / vulkan callback breakage). Check the callers too: list the
  host code that calls `ggml_backend_reg_get_proc_address` in the old and the
  new tree, and make every new cast of its result match the function it
  reaches. A function that lives in a GPU module needs the attribute on the
  cast and on the module's definition (v1.2.0: the MoE cache's
  `ggml_backend_register_host_buffer` pointers, annotated in the module since
  long before but never called by the host until then). A function the host's
  own CPU backend returns (`ggml_threadpool_new`, `ggml_backend_cpu_numa_init`,
  `ggml_backend_cpu_set_threadpool`) is plain on both sides and stays plain.
  The result is a `void *`, so a mismatch compiles and passes arguments in the
  wrong registers.
- **Untimed `cv.wait()`** added upstream on server threads → needs the
  `wait_for(30s)` loop + widened sigmask treatment (the futex/EINTR family,
  hit in both #941 and #983). Only reproduces after a long run — your bug, not
  the build's.
- **chat-template / reasoning refactors** → re-check llamafile's
  `--reasoning`/thinking wiring in `chatbot_*`, and agent.cpp's parsing in
  `src/model.cpp`. Since v1.1.1 (#29307, token-aware parsing) the PEG parser
  matches a special token only where its `common_chat_input` carries the token
  id: feed the output with `append(piece, id)` and tokenize the generation
  prompt with `common_chat_input_tokenize()`. Plain `common_chat_input(text)`
  still compiles but leaves tool calls (Qwen3.5's `<tool_call>`) as raw text —
  the agentfile tests catch it, the 0.8B server tests do not.

When a runtime bug can't be reproduced in-session (GPU / long-run / platform),
state hypotheses *as* hypotheses, don't turn guessed numbers into evidence, and
propose a measurement/instrumentation step before a fix.

## Reference

- **Upstream changes:** https://github.com/ggerganov/llama.cpp/compare/$OLD_ID...$COMMIT_ID
- **Example PRs:** [#941](https://github.com/mozilla-ai/llamafile/pull/941),
  [#951](https://github.com/mozilla-ai/llamafile/pull/951),
  [#983](https://github.com/mozilla-ai/llamafile/pull/983)
