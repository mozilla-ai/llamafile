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

// Child processes without fork().
//
// Cosmopolitan's posix_spawn() makes the child with fork() unless the caller
// sets POSIX_SPAWN_USEVFORK. fork() copies the page tables of this process,
// which takes 0.4 s on Linux when it holds 16 GiB of private memory, and on
// Windows it starts a second copy of this program, copies this one's memory
// into it, and has that copy start the command. With the flag the child comes
// from vfork() where the system has one, and on Windows this process creates
// the command's process itself.
//
// An executable that links LLAMAFILE_LIBC_OBJS with LLAMAFILE_LIBC_LDFLAGS
// (llamafile/BUILD.mk) sets the flag for every posix_spawn() and
// posix_spawnp() call, those in llama.cpp and in vendored code included: the
// GPU probe, the commands server tools run, MCP servers and the router's
// children. That list also carries third_party/cosmopolitan/posix_spawn.c,
// because the posix_spawn() of cosmocc 5.0.0 honours the flag on Windows only.

#define _COSMO_SOURCE
#include <stdbool.h>
#include <libc/proc/posix_spawn.h>
#include <libc/proc/posix_spawn.internal.h>

int __real_posix_spawn(int *, const char *, const posix_spawn_file_actions_t *,
                       const posix_spawnattr_t *, char *const[], char *const[]);
int __wrap_posix_spawn(int *, const char *, const posix_spawn_file_actions_t *,
                       const posix_spawnattr_t *, char *const[], char *const[]);

int __wrap_posix_spawn(int *pid, const char *path, const posix_spawn_file_actions_t *actions,
                       const posix_spawnattr_t *attrp, char *const argv[], char *const envp[]) {
    // a zeroed struct is what posix_spawnattr_init() makes
    struct _posix_spawna attr = {0};
    if (attrp && *attrp)
        attr = **attrp;
    attr.flags |= POSIX_SPAWN_USEVFORK;
    posix_spawnattr_t with_vfork = &attr;
    return __real_posix_spawn(pid, path, actions, &with_vfork, argv, envp);
}
