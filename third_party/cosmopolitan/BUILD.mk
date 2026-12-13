#-*-mode:makefile-gmake;indent-tabs-mode:t;tab-width:8;coding:utf-8-*-┐
#── vi: set noet ft=make ts=8 sw=8 fenc=utf-8 :vi ────────────────────┘

# Files of Cosmopolitan Libc with fixes the pinned cosmocc does not have yet
# (see README.llamafile). An executable gets one by listing its object: the
# object is linked ahead of the libc and takes the place of the libc's own.
#
# This is not a package (no PKGS entry, no _SRCS variable) on purpose: the
# files include only headers that live inside cosmocc, which mkdeps cannot
# resolve, and one unresolved include makes it write no o/$(MODE)/depend at
# all. The objects are rebuilt when a file here or the cosmocc release changes.
LIBCFIX_FILES := $(wildcard third_party/cosmopolitan/*.c)
LIBCFIX_OBJS := $(LIBCFIX_FILES:%.c=o/$(MODE)/%.o)

# The libc is GNU C23 and is built with GCC. Its __get_tls() reads x28 through
# a local register variable on AArch64, which Clang leaves undefined.
$(LIBCFIX_OBJS): private CCFLAGS += -mgcc
$(LIBCFIX_OBJS): private CFLAGS += -std=gnu23
$(LIBCFIX_OBJS): third_party/cosmopolitan/BUILD.mk

.PHONY: o/$(MODE)/third_party/cosmopolitan
o/$(MODE)/third_party/cosmopolitan: $(LIBCFIX_OBJS)
