---
description: Build llamafile using the cosmocc toolchain
---

# Build Llamafile

Build the project using the Cosmopolitan toolchain.

First, ensure the toolchain is available:

```bash
if [ ! -d .cosmocc/5.1.0 ]; then
  build/download-cosmocc.sh .cosmocc/5.1.0 5.1.0 5b315854a1700760dbb9bd4b0278e924b55cbc368d233cce429c7e6d0ea2ca69
fi
```

Then build:

```bash
.cosmocc/5.1.0/bin/gmake -j $(nproc)
```
Adapt `nproc` to the OS where you are building, (e.g. `sysctl -n hw.physicalcpu` on mac)

Build outputs will be in `o/$(MODE)/`.
