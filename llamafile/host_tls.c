// -*- mode:c;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=c ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Copyright 2026 Mozilla.ai
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Host thread pointer for native modules on Linux x86-64.
//
// A GPU module is a native library loaded with cosmo_dlopen(). Its libc finds
// its thread state through the %fs register, and so does Cosmopolitan: on
// Linux x86-64 both want %fs for a different block of memory. llamafile calls
// into a module through function pointers held in ggml's structs, and the
// module calls back the same way, so there is no single place where the
// register could be switched on the way in and out.
//
// An executable that links this file with LLAMAFILE_HOSTTLS_LDFLAGS (see
// llamafile/BUILD.mk) leaves %fs to the host libc on the thread that loaded
// the first module, and gives Cosmopolitan its own block on that thread
// another way:
//
//   - cosmo_dlopen() starts the host's dynamic loader once, which sets %fs,
//     and then calls __set_tls() to take %fs back. __wrap___set_tls() notes
//     both pointers there and leaves the register as the host set it.
//
//   - Code built by cosmocc never reads %fs itself: every thread-local access
//     goes through one of 30 routines, __get_tls_<reg> and __add_tls_<reg>
//     (APE specification, "Thread Local Storage"). Their wrappers answer with
//     the noted block when %fs holds the noted host pointer, and jump to the
//     real routine otherwise: our other threads, other operating systems, and
//     a process that loaded no module.
//
//   - A module starts threads of its own with the host's pthread_create().
//     Our code runs on one of those when the kernel picks it for a signal
//     sent to the process, and the handler needs a block too. %fs holds a
//     host block there, which the wrappers tell from Cosmopolitan's by the
//     copy of its own address that Cosmopolitan's keeps at offset 0x30
//     (tib_self2) as well as at 0. Such a thread is lent the noted block.
//
//   - vfork() is the one routine in Cosmopolitan that reads %fs directly, so
//     its wrapper gives %fs to Cosmopolitan for the call.
//
// tests/libc_wrap_check.sh fails the build's checks if the linked program has
// any other instruction that reads %fs.
//
// The host pointer is valid on the loading thread only, so module calls stay
// on it (see "GPU decode must stay on the main thread" in
// llama.cpp.patches/README.md). Nothing here runs on AArch64, where
// Cosmopolitan keeps its block in x28 and the host keeps tpidr_el0; the
// wrappers there only pass through, because the linker flags apply to both
// halves of the executable.

#define _COSMO_SOURCE
#include <libc/dce.h>
#include <libc/thread/tls.h>

void __real___set_tls(struct CosmoTib *);
void __wrap___set_tls(struct CosmoTib *);

#ifdef __x86_64__

#define NR_ARCH_PRCTL 158
#define ARCH_SET_FS_ 0x1002
#define ARCH_GET_FS_ 0x1003

// the host libc's thread pointer, and Cosmopolitan's block for that thread
unsigned long llamafile_host_tls_tp;
unsigned long llamafile_host_tls_tib;
unsigned long llamafile_host_tls_vfork_ret;

// Cosmopolitan also calls __set_tls() twice while it starts, before
// __tls_enabled is set, and those calls must reach the register. This function
// runs before thread-local storage exists, so it may not use any.
__attribute__((__no_instrument_function__)) void __wrap___set_tls(struct CosmoTib *tib) {
    if (__tls_enabled && IsLinux()) {
        unsigned long fs = 0;
        long ax = NR_ARCH_PRCTL;
        __asm__ volatile("syscall"
                         : "+a"(ax)
                         : "D"((long)ARCH_GET_FS_), "S"(&fs)
                         : "rcx", "r11", "memory");
        if (fs && fs != (unsigned long)tib) {
            llamafile_host_tls_tib = (unsigned long)tib;
            llamafile_host_tls_tp = fs;
            return;
        }
    }
    __real___set_tls(tib);
}

// The routines keep every register but their own, flags excepted, like the
// ones they wrap. %fs:0 holds the thread pointer itself in a host libc's
// thread block and in Cosmopolitan's.
__asm__(".macro llamafile_host_tls_get reg:req\n"
        "\t.section .privileged.__wrap___get_tls_\\reg,\"ax\",@progbits\n"
        "\t.globl\t__wrap___get_tls_\\reg\n"
        "\t.type\t__wrap___get_tls_\\reg,@function\n"
        "\t.align\t16\n"
        "__wrap___get_tls_\\reg:\n"
        "\tcmpq\t$0,llamafile_host_tls_tp(%rip)\n"
        "\tje\t__real___get_tls_\\reg\n"
        "\tmov\t%fs:0,%\\reg\n"
        "\tcmp\tllamafile_host_tls_tp(%rip),%\\reg\n"
        "\tje\t1f\n"
        "\tcmp\t%fs:0x30,%\\reg\n"
        "\tje\t__real___get_tls_\\reg\n"
        "1:\tmov\tllamafile_host_tls_tib(%rip),%\\reg\n"
        "\tret\n"
        "\t.size\t__wrap___get_tls_\\reg,.-__wrap___get_tls_\\reg\n"
        ".endm\n"
        ".macro llamafile_host_tls_add reg:req tmp:req\n"
        "\t.section .privileged.__wrap___add_tls_\\reg,\"ax\",@progbits\n"
        "\t.globl\t__wrap___add_tls_\\reg\n"
        "\t.type\t__wrap___add_tls_\\reg,@function\n"
        "\t.align\t16\n"
        "__wrap___add_tls_\\reg:\n"
        "\tcmpq\t$0,llamafile_host_tls_tp(%rip)\n"
        "\tje\t__real___add_tls_\\reg\n"
        "\tpush\t%\\tmp\n"
        "\tmov\t%fs:0,%\\tmp\n"
        "\tcmp\tllamafile_host_tls_tp(%rip),%\\tmp\n"
        "\tje\t1f\n"
        "\tcmp\t%fs:0x30,%\\tmp\n"
        "\tpop\t%\\tmp\n"
        "\tje\t__real___add_tls_\\reg\n"
        "\tjmp\t2f\n"
        "1:\tpop\t%\\tmp\n"
        "2:\tadd\tllamafile_host_tls_tib(%rip),%\\reg\n"
        "\tret\n"
        "\t.size\t__wrap___add_tls_\\reg,.-__wrap___add_tls_\\reg\n"
        ".endm\n"
        "\tllamafile_host_tls_get rax\n"
        "\tllamafile_host_tls_get rbx\n"
        "\tllamafile_host_tls_get rcx\n"
        "\tllamafile_host_tls_get rdx\n"
        "\tllamafile_host_tls_get rdi\n"
        "\tllamafile_host_tls_get rsi\n"
        "\tllamafile_host_tls_get rbp\n"
        "\tllamafile_host_tls_get r8\n"
        "\tllamafile_host_tls_get r9\n"
        "\tllamafile_host_tls_get r10\n"
        "\tllamafile_host_tls_get r11\n"
        "\tllamafile_host_tls_get r12\n"
        "\tllamafile_host_tls_get r13\n"
        "\tllamafile_host_tls_get r14\n"
        "\tllamafile_host_tls_get r15\n"
        "\tllamafile_host_tls_add rax rcx\n"
        "\tllamafile_host_tls_add rbx rax\n"
        "\tllamafile_host_tls_add rcx rax\n"
        "\tllamafile_host_tls_add rdx rax\n"
        "\tllamafile_host_tls_add rdi rax\n"
        "\tllamafile_host_tls_add rsi rax\n"
        "\tllamafile_host_tls_add rbp rax\n"
        "\tllamafile_host_tls_add r8 rax\n"
        "\tllamafile_host_tls_add r9 rax\n"
        "\tllamafile_host_tls_add r10 rax\n"
        "\tllamafile_host_tls_add r11 rax\n"
        "\tllamafile_host_tls_add r12 rax\n"
        "\tllamafile_host_tls_add r13 rax\n"
        "\tllamafile_host_tls_add r14 rax\n"
        "\tllamafile_host_tls_add r15 rax\n"
        // vfork() returns twice on the caller's stack frame, so the return
        // address is kept in memory across it, as Cosmopolitan's own does
        // in a register. The child keeps Cosmopolitan's %fs until it execs.
        "\t.section .privileged.__wrap_vfork,\"ax\",@progbits\n"
        "\t.globl\t__wrap_vfork\n"
        "\t.type\t__wrap_vfork,@function\n"
        "\t.align\t16\n"
        "__wrap_vfork:\n"
        "\tcmpq\t$0,llamafile_host_tls_tp(%rip)\n"
        "\tje\t__real_vfork\n"
        "\tmov\t%fs:0,%rax\n"
        "\tcmp\tllamafile_host_tls_tp(%rip),%rax\n"
        "\tjne\t__real_vfork\n"
        "\tpopq\tllamafile_host_tls_vfork_ret(%rip)\n"
        "\tmov\t$158,%eax\n"
        "\tmov\t$0x1002,%edi\n"
        "\tmov\tllamafile_host_tls_tib(%rip),%rsi\n"
        "\tsyscall\n"
        "\tcall\t__real_vfork\n"
        "\ttest\t%eax,%eax\n"
        "\tjz\t1f\n"
        "\tpush\t%rax\n"
        "\tmov\t$158,%eax\n"
        "\tmov\t$0x1002,%edi\n"
        "\tmov\tllamafile_host_tls_tp(%rip),%rsi\n"
        "\tsyscall\n"
        "\tpop\t%rax\n"
        "1:\tjmp\t*llamafile_host_tls_vfork_ret(%rip)\n"
        "\t.size\t__wrap_vfork,.-__wrap_vfork\n"
        "\t.text\n");

#else

__attribute__((__no_instrument_function__)) void __wrap___set_tls(struct CosmoTib *tib) {
    __real___set_tls(tib);
}

__asm__("\t.text\n"
        "\t.globl\t__wrap_vfork\n"
        "\t.type\t__wrap_vfork,%function\n"
        "__wrap_vfork:\n"
        "\tb\t__real_vfork\n"
        "\t.size\t__wrap_vfork,.-__wrap_vfork\n");

#endif
