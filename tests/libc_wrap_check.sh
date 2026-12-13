#!/usr/bin/env bash
# libc_wrap_check.sh — checks that the link-time adaptations to Cosmopolitan
# (llamafile/BUILD.mk, LLAMAFILE_LIBC_LDFLAGS) took hold in an executable.
#
# On Linux x86-64 a native module's libc owns the %fs register on the thread
# that loaded it (llamafile/host_tls.c). That only works while
#   1. no instruction reads %fs outside Cosmopolitan's thread-local routines,
#      our wrappers for them, and vfork(), which has a wrapper too; and
#   2. every reference to one of those routines, to __set_tls() and to
#      posix_spawn() (llamafile/spawn.c) reaches its wrapper.
# A new Cosmopolitan release, a new compiler flag or a new dependency can
# break either one without any build error: the first by reading %fs directly,
# the second by adding a routine that has no wrapper.
#
# It also checks that the posix_spawn() in the executable is the one that asks
# __has_vfork() (third_party/cosmopolitan/posix_spawn.c), not the libc's own,
# which would make every child with fork().
#
# Usage:
#   tests/libc_wrap_check.sh <x86_64 objdump> <x86-64 ELF>...
#
# The x86-64 ELF of an executable built by cosmocc is <executable>.com.dbg.

set -euo pipefail

OBJDUMP="${1:-}"
if [ -z "$OBJDUMP" ] || [ $# -lt 2 ]; then
    echo "usage: $0 <x86_64 objdump> <x86-64 ELF>..." >&2
    exit 2
fi
shift

status=0
for ELF in "$@"; do
    if [ ! -f "$ELF" ]; then
        echo "FAIL: $ELF not found" >&2
        exit 2
    fi
    if ! "$OBJDUMP" -d --no-show-raw-insn "$ELF" | awk -v elf="$ELF" '
        /^[0-9a-f]+ <[^>]+>:$/ {
            sym = substr($2, 2, length($2) - 3)
            if (sym == "__wrap___set_tls") have_wrap = 1
            next
        }
        sym == "posix_spawn" && /<__has_vfork(\+0x[0-9a-f]+)?>/ { have_vfork_spawn = 1 }
        /%fs:|fsbase/ {
            if (sym !~ /^(__wrap_)?__(get|add)_tls_[a-z0-9]+$/ && sym != "vfork" && sym != "__wrap_vfork") {
                printf "FAIL: %s: %%fs used in %s:%s\n", elf, sym, $0
                bad = 1
            }
        }
        match($0, /<(__(get|add)_tls_[a-z0-9]+|__set_tls|vfork|posix_spawn)(\+0x[0-9a-f]+)?>/) {
            target = substr($0, RSTART + 1, RLENGTH - 2)
            sub(/\+0x[0-9a-f]+$/, "", target)
            if (sym != target && sym != "__wrap_" target) {
                printf "FAIL: %s: %s refers to %s, not to its wrapper\n", elf, sym, target
                bad = 1
            }
        }
        END {
            if (!have_wrap) {
                printf "FAIL: %s: __wrap___set_tls is missing\n", elf
                bad = 1
            }
            if (!have_vfork_spawn) {
                printf "FAIL: %s: posix_spawn does not ask __has_vfork\n", elf
                bad = 1
            }
            exit bad
        }' >&2; then
        status=1
    else
        echo "ok: $ELF"
    fi
done
exit $status
