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

//
// posix_spawn() as llamafile's executables link it (LLAMAFILE_LIBC_OBJS):
//
//   - no child is made with fork() where the libc has a real vfork(), so
//     starting a command does not cost more as the process grows;
//   - the child gets its file actions, process group, signal mask and
//     default signal actions, and a failed exec is reported to the caller;
//   - the parent keeps its signal handlers, pid and thread-local storage.
//
// The commands are run with /bin/sh, so the test skips on Windows, where
// tests/integration/tests/test_builtin_tools.py covers process creation.
//

#include <errno.h>
#include <fcntl.h>
#include <libc/dce.h>
#include <libc/proc/vfork.internal.h>  // __has_vfork
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_failures;
static atomic_int g_forks;
static volatile sig_atomic_t g_usr1;
static _Thread_local int tl_value = 41;

#define CHECK(ok, ...) \
    do { \
        if (!(ok)) { \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            ++g_failures; \
        } \
    } while (0)

// the libc's fork without the pthread_atfork() handlers, which is what its
// posix_spawn() and vfork() fall back to. Linked with -Wl,--wrap=sys_fork.
int __real_sys_fork(void);
int __wrap_sys_fork(void);

int __wrap_sys_fork(void) {
    ++g_forks;
    return __real_sys_fork();
}

static void on_usr1(int sig) {
    (void)sig;
    ++g_usr1;
}

static int spawn_sh(pid_t *pid, const posix_spawn_file_actions_t *fa, short flags,
                    const char *script) {
    char *argv[] = {"sh", "-c", (char *)script, NULL};
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawnattr_setflags(&attr, flags);
    if (flags & POSIX_SPAWN_SETPGROUP)
        posix_spawnattr_setpgroup(&attr, 0);
    if (flags & POSIX_SPAWN_SETSIGMASK) {
        sigset_t none;
        sigemptyset(&none);
        posix_spawnattr_setsigmask(&attr, &none);
    }
    if (flags & POSIX_SPAWN_SETSIGDEF) {
        sigset_t all;
        sigfillset(&all);
        posix_spawnattr_setsigdefault(&attr, &all);
    }
    int err = posix_spawn(pid, "/bin/sh", fa, &attr, argv, environ);
    posix_spawnattr_destroy(&attr);
    return err;
}

// exit status, or 1000 + the signal that ended the child
static int wait_code(pid_t pid) {
    int status = -1;
    if (waitpid(pid, &status, 0) != pid)
        return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1000 + WTERMSIG(status);
}

static void *spawner(void *arg) {
    intptr_t id = (intptr_t)arg;
    for (int i = 0; i < 25; ++i) {
        char script[32];
        int want = (int)(id * 25 + i);
        snprintf(script, sizeof(script), "exit %d", want);
        pid_t pid;
        if (spawn_sh(&pid, NULL, 0, script))
            return (void *)1;
        if (wait_code(pid) != want)
            return (void *)2;
    }
    return NULL;
}

int main(void) {
    if (IsWindows()) {
        fprintf(stderr, "spawn_test: SKIP (no /bin/sh on Windows)\n");
        return 0;
    }

    pid_t self = getpid();
    signal(SIGUSR1, on_usr1);
    signal(SIGUSR2, SIG_IGN);
    tl_value = 42;

    pid_t pid;
    errno = EDOM;
    int err = spawn_sh(&pid, NULL, 0, "exit 7");
    CHECK(!err, "posix_spawn: %s", strerror(err));
    CHECK(errno == EDOM, "posix_spawn changed errno to %d", errno);
    if (!err)
        CHECK(wait_code(pid) == 7, "exit status");

    // a program that does not exist is reported to the caller, and no child is left
    char *nope_argv[] = {"nope", NULL};
    err = posix_spawn(&pid, "/nonexistent/program", NULL, NULL, nope_argv, environ);
    CHECK(err == ENOENT, "missing program gave %d (%s)", err, strerror(err));
    CHECK(waitpid(-1, NULL, WNOHANG) == -1 && errno == ECHILD, "a child was left behind");

    // file actions: dup2, close, chdir
    int fds[2];
    CHECK(!pipe(fds), "pipe: %s", strerror(errno));
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    posix_spawn_file_actions_addclose(&fa, fds[1]);
    posix_spawn_file_actions_addchdir_np(&fa, "/");
    err = spawn_sh(&pid, &fa, 0, "echo hi; pwd");
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    CHECK(!err, "posix_spawn with file actions: %s", strerror(err));
    char buf[64] = {0};
    size_t got = 0;
    ssize_t n;
    while ((n = read(fds[0], buf + got, sizeof(buf) - 1 - got)) > 0)
        got += n;
    close(fds[0]);
    CHECK(!strcmp(buf, "hi\n/\n"), "the pipe gave \"%s\"", buf);
    if (!err)
        CHECK(wait_code(pid) == 0, "status after file actions");

    // file actions: open
    const char *tmpdir = getenv("TMPDIR");
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/spawn_test.XXXXXX", tmpdir && *tmpdir ? tmpdir : "/tmp");
    int tmp = mkstemp(path);
    CHECK(tmp != -1, "mkstemp %s: %s", path, strerror(errno));
    if (tmp != -1) {
        close(tmp);
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_addopen(&fa, 1, path, O_WRONLY | O_TRUNC, 0);
        err = spawn_sh(&pid, &fa, 0, "echo opened");
        posix_spawn_file_actions_destroy(&fa);
        CHECK(!err, "posix_spawn with addopen: %s", strerror(err));
        if (!err)
            CHECK(wait_code(pid) == 0, "status after addopen");
        memset(buf, 0, sizeof(buf));
        tmp = open(path, O_RDONLY);
        if (tmp == -1 || read(tmp, buf, sizeof(buf) - 1) < 0)
            buf[0] = 0;
        if (tmp != -1)
            close(tmp);
        unlink(path);
        CHECK(!strcmp(buf, "opened\n"), "the file holds \"%s\"", buf);
    }

    // what the server's tool runner asks for
    err = spawn_sh(&pid, NULL,
                   POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF,
                   "sleep 0.3; exit 3");
    CHECK(!err, "posix_spawn with attributes: %s", strerror(err));
    if (!err) {
        CHECK(getpgid(pid) == pid, "the child is not in a process group of its own");
        CHECK(wait_code(pid) == 3, "status with attributes");
    }

    // a handler of ours is not inherited, an ignored signal stays ignored
    err = spawn_sh(&pid, NULL, 0, "kill -USR1 $$; exit 5");
    CHECK(!err, "posix_spawn: %s", strerror(err));
    if (!err)
        CHECK(wait_code(pid) == 1000 + SIGUSR1, "the child did not get the default action");
    err = spawn_sh(&pid, NULL, 0, "kill -USR2 $$; exit 6");
    CHECK(!err, "posix_spawn: %s", strerror(err));
    if (!err)
        CHECK(wait_code(pid) == 6, "the child lost SIG_IGN");

    pthread_t th[4];
    for (intptr_t i = 0; i < 4; ++i)
        CHECK(!pthread_create(&th[i], NULL, spawner, (void *)i), "pthread_create");
    for (int i = 0; i < 4; ++i) {
        void *res = (void *)9;
        pthread_join(th[i], &res);
        CHECK(res == NULL, "spawning thread %d failed (%ld)", i, (long)(intptr_t)res);
    }

    CHECK(getpid() == self, "getpid() changed");
    CHECK(tl_value == 42, "thread-local storage changed");
    g_usr1 = 0;
    raise(SIGUSR1);
    CHECK(g_usr1 == 1, "our SIGUSR1 handler is gone");
    CHECK(signal(SIGUSR2, SIG_IGN) == SIG_IGN, "our SIGUSR2 disposition changed");

    if (__has_vfork())
        CHECK(g_forks == 0, "posix_spawn() forked %d times on a system with vfork()", (int)g_forks);
    else
        fprintf(stderr, "note: no vfork() here, %d children came from fork()\n", (int)g_forks);

    if (g_failures) {
        fprintf(stderr, "spawn_test: %d check(s) failed\n", g_failures);
        return 1;
    }
    fprintf(stderr, "spawn_test: all checks passed\n");
    return 0;
}
