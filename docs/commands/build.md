---
description: Build llamafile using the cosmocc toolchain
---

# Build Llamafile

Build the project using the Cosmopolitan toolchain.

First, ensure the toolchain is available:

```bash
if [ ! -d .cosmocc/5.0.0 ]; then
  build/download-cosmocc.sh .cosmocc/5.0.0 5.0.0 a452a98100902479a8f36eda9c2b5f99556784127799609b01bb4cffc345efe0
fi
```

Then build:

```bash
.cosmocc/5.0.0/bin/make -j $(nproc)
```
Adapt `nproc` to the OS where you are building, (e.g. `sysctl -n hw.physicalcpu` on mac)

Build outputs will be in `o/$(MODE)/`.
