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

// Plain exit codes on Windows (issue #1084).
//
// On Windows, Cosmopolitan's _Exit() ends the process with (code << 8): the NT
// exit code doubles as a POSIX wait status, which a Cosmopolitan parent decodes
// with WEXITSTATUS(). Every other parent (PowerShell, cmd, Python, CI runners)
// reads the NT code as it is, so exit(1) shows up as 256, and Git Bash, which
// keeps only the low 8 bits, sees 0.
//
// An executable that links this file with -Wl,--wrap=_Exit (LLAMAFILE_EXIT_OBJS
// and LLAMAFILE_EXIT_LDFLAGS in llamafile/BUILD.mk) sends every _Exit() call
// here, those made by exit() and by a return from main() included, and on
// Windows ends with the plain code. A binary that links it without the flag
// fails to link (__real__Exit is undefined), so the two go together.
//
// The GPU probe child keeps Cosmopolitan's encoding: its parent is this same
// program, which reads the device count with waitpid() and WEXITSTATUS(). Any
// other Cosmopolitan parent now sees a plain code, which waitpid() takes for a
// signal; llama.cpp's router decodes both forms (subprocess.h patch).

#include "gpu_backend.h"
#include <cosmo.h>
#include <stdint.h>

void TerminateThisProcess(uint32_t) __attribute__((__noreturn__));
void __real__Exit(int) __attribute__((__noreturn__));
void __wrap__Exit(int) __attribute__((__noreturn__));

void __wrap__Exit(int code) {
#ifdef __x86_64__
    // TerminateThisProcess() is what Cosmopolitan's _Exit() ends with: it
    // removes the process's signal file, then calls TerminateProcess().
    if (IsWindows() && !gpu_backend_is_probe_child())
        TerminateThisProcess(code & 255);
#endif
    __real__Exit(code);
}
