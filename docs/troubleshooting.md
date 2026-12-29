


## Gotchas and troubleshooting

On any platform, if your llamafile process is immediately killed, check
if you have CrowdStrike and then ask to be whitelisted.

### Mac

On macOS with Apple Silicon you need to have Xcode Command Line Tools
installed for llamafile to be able to bootstrap itself.

If you use zsh and have trouble running llamafile, try saying `sh -c
./llamafile`. This is due to a bug that was fixed in zsh 5.9+. The same
is the case for Python `subprocess`, old versions of Fish, etc.

#### Mac warning "Metal is unavailable: the APE loader that started this program is older than the program"

llamafile starts through a small loader program, which it builds on its
first run and keeps as `.ape-1.10` in `$TMPDIR` (in your home directory
when `TMPDIR` is not set). Using the GPU needs the loader of this
release. A llamafile that finds an older one in that place builds the
new one, puts it there and says so once. Three things can stop it.
llamafile then runs on the CPU, or stops with a fatal error when
`--gpu apple` was given:

- The `cc` command does not work, which is common after a macOS upgrade:
  run `xcode-select --install`.
- The directory that holds the loader is not writable.
- An `ape` command is installed on your `PATH`, which is used first:
  update that command or remove it.


#### Mac error "... cannot be opened because the developer cannot be verified"

1. Immediately launch System Settings, then go to Privacy & Security. llamafile should be listed at the bottom, with a button to Allow.
2. If not, then change your command in the Terminal to be `sudo spctl --master-disable; [llama launch command]; sudo spctl --master-enable`. This is because `--master-disable` disables _all_ checking, so you need to turn it back on after quitting llama.

### Linux

On some Linux systems, you might get errors relating to `run-detectors`
or WINE. This is due to `binfmt_misc` registrations. You can fix that by
adding an additional registration for the APE file format llamafile
uses:

```sh
sudo wget -O /usr/bin/ape https://cosmo.zip/pub/cosmos/bin/ape-$(uname -m).elf
sudo chmod +x /usr/bin/ape
sudo sh -c "echo ':APE:M::MZqFpD::/usr/bin/ape:' >/proc/sys/fs/binfmt_misc/register"
sudo sh -c "echo ':APE-jart:M::jartsr::/usr/bin/ape:' >/proc/sys/fs/binfmt_misc/register"
```

#### Linux error "failed to compile dlopen support, please install the system compiler"

To load a GPU module, llamafile needs a small helper program. It builds
the helper with the system's C compiler (`cc`) the first time, and keeps
it in the `.cosmo` directory of `$TMPDIR` (of your home directory when
`TMPDIR` is not set). A helper built by an earlier release of llamafile
is not reused, so a system that already ran llamafile on its GPU builds
a new one after an upgrade.

Without a C compiler the helper cannot be built and no GPU module is
loaded. llamafile prints the line above and runs on the CPU, or stops
with a fatal error when a GPU was requested with `--gpu`. To fix it:

- Install a C compiler, for example `sudo apt install gcc`, and start
  llamafile again.
- On a system with a read-only root file system, such as SteamOS, start
  llamafile once inside a container that has a compiler and shares your
  home directory (distrobox, toolbox). The helper built there is then
  used outside the container too. This was tested with an Ubuntu 24.04
  distrobox on SteamOS 3.9.

### Windows
As mentioned above, on Windows you may need to rename your llamafile by
adding `.exe` to the filename.

Also as mentioned above, Windows also has a maximum file size limit of 4GB
for executables. The LLaVA server executable above is just 30MB shy of
that limit, so it'll work on Windows, but with larger models like
WizardCoder 13B, you need to store the weights in a separate file. An
example is provided above; see "Using llamafile with external weights."

On WSL, there are many possible gotchas. One thing that helps solve them
completely is this:

```
[Unit]
Description=cosmopolitan APE binfmt service
After=wsl-binfmt.service

[Service]
Type=oneshot
ExecStart=/bin/sh -c "echo ':APE:M::MZqFpD::/usr/bin/ape:' >/proc/sys/fs/binfmt_misc/register"

[Install]
WantedBy=multi-user.target
```

Put that in `/etc/systemd/system/cosmo-binfmt.service`.

Ensure that the APE loader is installed to `/usr/bin/ape`:

```sh
sudo wget -O /usr/bin/ape https://cosmo.zip/pub/cosmos/bin/ape-$(uname -m).elf
sudo chmod +x /usr/bin/ape
```

Then run `sudo systemctl enable --now cosmo-binfmt`.

Another thing that's helped WSL users who experience issues, is to
disable the WIN32 interop feature:

```sh
sudo sh -c "echo -1 > /proc/sys/fs/binfmt_misc/WSLInterop"
```

In Windows 11 with WSL 2 the location of the interop flag has changed, as such
the following command be required instead/additionally:

```sh
sudo sh -c "echo -1 > /proc/sys/fs/binfmt_misc/WSLInterop-late"
```

In the instance of getting a `Permission Denied` on disabling interop
through CLI, it can be permanently disabled by adding the following in
`/etc/wsl.conf`

```sh
[interop]
enabled=false
```

### Windows: crash while loading a multimodal model with Vulkan

If llamafile exits with `SIGSEGV` while loading a model with `--gpu vulkan`
and `--mmproj`, try keeping the projector on the CPU. Add
`--no-mmproj-offload` to your command:

```powershell
.\llamafile.exe --gpu vulkan -m model.gguf --mmproj mmproj.gguf --no-mmproj-offload
```

This leaves Vulkan available for the language model. If your executable
already bundles the model and projector, pass just `--no-mmproj-offload`
provided the [embedded arguments](creating_llamafiles.md) include `...`.
See [#1083](https://github.com/mozilla-ai/llamafile/issues/1083) for the
Windows configuration and models where this worked.

### Vulkan on NVIDIA GPUs

When llamafile runs on Vulkan with some NVIDIA GPUs (with `--gpu vulkan`,
or with `--gpu auto` when the CUDA module cannot be loaded), answers to
long prompts (images, audio, long documents) can come out wrong or
degraded, while short chats look fine. The cause is the "flip"
flash-attention shader that llama.cpp's Vulkan backend uses on NVIDIA GPUs
([ggml-org/llama.cpp#31323](https://github.com/ggml-org/llama.cpp/pull/31323),
in llamafile since the llama.cpp v1.1.1 update).
On an NVIDIA L40S it fails 27 of llama.cpp's 6028 flash-attention tests,
and raises the KL divergence of an 8B Q8_0 model against BF16 from 0.004
to 0.036. Until it is fixed upstream, turn it off with an environment
variable:

```sh
GGML_VK_DISABLE_FA_FLIP=1 ./llamafile --gpu vulkan -m model.gguf
```

On Windows, run `set GGML_VK_DISABLE_FA_FLIP=1` (cmd) or
`$env:GGML_VK_DISABLE_FA_FLIP="1"` (PowerShell) before starting llamafile.

Without the flip, prompt processing can be slower on models where every
layer uses attention (on the L40S, an 8B model's 2048-token prompts went
from about 5400 to 3500 tokens per second). CUDA is not affected: with a
working CUDA module, `--gpu auto` and `--gpu nvidia` avoid the problem
without the slowdown (see [Supported Systems](support.md) for setting up
CUDA).
