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
// Verifies what llamafile relies on once a native library is loaded with
// cosmo_dlopen(), which is how GPU modules are loaded:
//
//   - the host C library works on the thread that loaded it, which needs the
//     host's thread pointer;
//   - Cosmopolitan keeps working on that thread and on new ones: thread-local
//     storage, signal handlers (also while host code runs, and on a thread
//     that the host library started), fork(), vfork() and posix_spawn();
//   - llamafile_read() fills memory that the host library allocated;
//   - gpu_backend_link() names the required symbol that a module lacks.
//
// The library it loads is the host's own C library, so it needs no GPU. Where
// that cannot be loaded (cosmo_dlopen() builds a helper with the system's C
// compiler on Linux and the BSDs) it reports SKIP and exits 0, or fails when
// HOST_MODULE_TEST_REQUIRE is set.
//

#include "llamafile/gpu_backend.h"
#include "llamafile/llamafile.h"

#include <cosmo.h>
#include <dlfcn.h>
#include <errno.h>
#include <libc/dce.h>
#include <libc/intrin/kprintf.h>  // kisdangerous
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_failures;

#define CHECK(ok, ...) \
    do { \
        if (!(ok)) { \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            ++g_failures; \
        } \
    } while (0)

static _Thread_local int tl_value = 41;
static _Thread_local volatile long tl_calls;
static volatile sig_atomic_t g_signals;

static void on_signal(int sig) {
    (void)sig;
    // thread-local storage from a handler, possibly entered from host code
    if (tl_value == 42)
        ++g_signals;
}

static void *thread_main(void *arg) {
    (void)arg;
    if (tl_value != 41)
        return (void *)1;
    tl_value = 7;
    errno = ENOENT;
    return (void *)(intptr_t)(errno == ENOENT && tl_value == 7 ? 0 : 2);
}

static int compare_ints(const void *a, const void *b) {
    // runs on the host's stack, called by the host's qsort()
    int x = *(const int *)a, y = *(const int *)b;
    ++tl_calls;
    return (x > y) - (x < y);
}

// the host's calling convention is not ours on Windows
static void *host_symbol(void *lib, const char *name) {
    void *sym = cosmo_dlsym(lib, name);
    return sym && IsWindows() ? cosmo_dltramp(sym) : sym;
}

static char g_host_libc[PATH_MAX];

static void *open_host_library(const char *path) {
    void *lib = cosmo_dlopen(path, RTLD_LAZY);
    if (lib)
        snprintf(g_host_libc, sizeof(g_host_libc), "%s", path);
    return lib;
}

static void *open_host_libc(void) {
    if (IsWindows()) {
        // a bare name is looked up in the current folder there
        const char *root = getenv("SYSTEMROOT");
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s/System32/msvcrt.dll", root && *root ? root : "C:/Windows");
        void *lib = open_host_library(path);
        if (lib)
            return lib;
    }
    static const char *const names[] = {
        "libc.so.6",
        "libc.musl-x86_64.so.1",
        "libc.musl-aarch64.so.1",
        "/usr/lib/libSystem.B.dylib",
        "msvcrt.dll",
        "libc.so.7",
        "libc.so",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        void *lib = open_host_library(names[i]);
        if (lib)
            return lib;
    }
    return NULL;
}

static int exit_code(int status) {
    // a native Windows child reports its plain exit code as the wait status
    if (IsWindows() && (status & 0xff))
        return status;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static void test_host_calls(void *lib) {
    void *(*host_malloc)(size_t) = host_symbol(lib, "malloc");
    void (*host_free)(void *) = host_symbol(lib, "free");
    long (*host_strtol)(const char *, char **, int) = host_symbol(lib, "strtol");
    int *(*host_errno)(void) = host_symbol(lib, "__errno_location");
    if (!host_errno)
        host_errno = host_symbol(lib, "__error");
    if (!host_errno)
        host_errno = host_symbol(lib, "_errno");
    CHECK(host_malloc && host_free && host_strtol && host_errno, "host symbols not found");
    if (!host_malloc || !host_free || !host_strtol || !host_errno)
        return;

    // the host's errno lives in its thread-local storage
    for (int i = 0; i < 1000; ++i) {
        *host_errno() = 0;
        errno = EBADF;
        long v = host_strtol("999999999999999999999999", NULL, 10);
        CHECK(v != 0, "host strtol returned 0");
        CHECK(*host_errno() == ERANGE, "host errno is %d after overflow", *host_errno());
        CHECK(errno == EBADF, "our errno changed to %d across a host call", errno);
        if (g_failures)
            return;
    }

    if (IsLinux()) {
        unsigned long (*host_pthread_self)(void) = host_symbol(lib, "pthread_self");
        CHECK(host_pthread_self && host_pthread_self() != 0, "host pthread_self() is 0");
    }

    char *p = host_malloc(1 << 20);
    CHECK(p != NULL, "host malloc failed");
    if (p) {
        memset(p, 0x5a, 1 << 20);
        host_free(p);
    }
}

static void test_cosmo_after_load(void *lib) {
    tl_value = 42;
    errno = EDOM;
    CHECK(tl_value == 42 && errno == EDOM, "thread-local storage on the loading thread");

    pthread_t th;
    void *res = (void *)9;
    CHECK(!pthread_create(&th, NULL, thread_main, NULL), "pthread_create");
    CHECK(!pthread_join(th, &res), "pthread_join");
    CHECK(res == NULL, "thread-local storage on a new thread (%ld)", (long)(intptr_t)res);
    CHECK(tl_value == 42, "the new thread changed our thread-local storage");

    signal(SIGUSR1, on_signal);
    g_signals = 0;
    raise(SIGUSR1);
    CHECK(g_signals == 1, "signal handler ran %d times", (int)g_signals);

    // a signal that arrives while the host's code runs, and a callback from
    // it. The host calls compare_ints() with its own calling convention, which
    // on Windows is not ours. On AArch64 the host's code is free to use x28,
    // where Cosmopolitan keeps its thread block, so only a library built with
    // -ffixed-x28 may call back (llamafile/metal.c builds the Metal module so).
#ifdef __x86_64__
    if (!IsWindows()) {
        void (*host_qsort)(void *, size_t, size_t, int (*)(const void *, const void *)) =
            host_symbol(lib, "qsort");
        CHECK(host_qsort != NULL, "host qsort not found");
        if (host_qsort) {
            enum { N = 400000 };
            int *v = malloc(N * sizeof(int));
            unsigned x = 1;
            signal(SIGALRM, on_signal);
            g_signals = 0;
            struct itimerval every = {{0, 2000}, {0, 2000}}, off = {{0, 0}, {0, 0}};
            setitimer(ITIMER_REAL, &every, NULL);
            for (int round = 0; round < 50 && g_signals < 3; ++round) {
                for (int i = 0; i < N; ++i)
                    v[i] = (int)((x = x * 1103515245u + 12345u) >> 8);
                host_qsort(v, N, sizeof(int), compare_ints);
            }
            setitimer(ITIMER_REAL, &off, NULL);
            for (int i = 1; i < N; ++i) {
                if (v[i - 1] > v[i]) {
                    CHECK(0, "host qsort left the array unsorted at %d", i);
                    break;
                }
            }
            CHECK(g_signals >= 3, "only %d timer signals during host calls", (int)g_signals);
            CHECK(tl_calls > N, "thread-local storage in host callbacks (%ld)", (long)tl_calls);
            CHECK(tl_value == 42, "thread-local storage after host callbacks");
            free(v);
        }
    }
#else
    (void)lib;
#endif

    int status = -1;
    pid_t pid = fork();
    CHECK(pid != -1, "fork: %s", strerror(errno));
    if (!pid)
        _exit(tl_value == 42 ? 3 : 4);
    if (pid > 0) {
        CHECK(waitpid(pid, &status, 0) == pid, "waitpid after fork: %s", strerror(errno));
        CHECK(exit_code(status) == 3, "fork child status %#x", status);
    }

    status = -1;
    pid = vfork();
    CHECK(pid != -1, "vfork: %s", strerror(errno));
    if (!pid)
        _exit(5);
    if (pid > 0) {
        CHECK(waitpid(pid, &status, 0) == pid, "waitpid after vfork: %s", strerror(errno));
        CHECK(exit_code(status) == 5, "vfork child status %#x", status);
        CHECK(tl_value == 42, "thread-local storage after vfork");
    }

    char *sh_argv[] = {"sh", "-c", "exit 7", NULL};
    char *cmd_argv[] = {"cmd.exe", "/c", "exit 7", NULL};
    status = -1;
    int err = IsWindows() ? posix_spawnp(&pid, "cmd.exe", NULL, NULL, cmd_argv, environ)
                          : posix_spawn(&pid, "/bin/sh", NULL, NULL, sh_argv, environ);
    CHECK(!err, "posix_spawn: %s", strerror(err));
    if (!err) {
        CHECK(waitpid(pid, &status, 0) == pid, "waitpid after posix_spawn: %s", strerror(errno));
        CHECK(exit_code(status) == 7, "posix_spawn child status %#x", status);
    }
}

#ifdef __x86_64__
static volatile sig_atomic_t g_host_thread_up;
static volatile sig_atomic_t g_host_thread_stop;
static volatile sig_atomic_t g_host_signals;
static volatile sig_atomic_t g_host_signal_tid;
static volatile sig_atomic_t g_host_signal_value;

// thread-local storage from a handler on a thread that we did not make
static void on_host_thread_signal(int sig) {
    (void)sig;
    g_host_signal_tid = gettid();
    g_host_signal_value = tl_value;
    ++g_host_signals;
}

// runs on a thread made by the host's pthread_create(), as a driver's are
static void *host_thread_main(void *arg) {
    int (*host_usleep)(unsigned) = arg;
    g_host_thread_up = 1;
    while (!g_host_thread_stop)
        host_usleep(1000);
    return NULL;
}
#endif

// A signal sent to the process is handled by a thread of the host library
// when all of ours block it, which is where a server stopped with SIGTERM
// finds itself once a GPU driver has started threads.
static void test_signal_on_host_thread(void *lib) {
#ifdef __x86_64__
    if (!IsLinux())
        return;
    int (*host_pthread_create)(unsigned long *, const void *, void *(*)(void *), void *) =
        host_symbol(lib, "pthread_create");
    int (*host_pthread_join)(unsigned long, void **) = host_symbol(lib, "pthread_join");
    int (*host_usleep)(unsigned) = host_symbol(lib, "usleep");
    if (!host_pthread_create || !host_pthread_join || !host_usleep) {
        fprintf(stderr, "note: the host C library has no pthread_create here\n");
        return;
    }

    unsigned long th = 0;
    g_host_thread_up = 0;
    g_host_thread_stop = 0;
    int err = host_pthread_create(&th, NULL, host_thread_main, host_usleep);
    CHECK(!err, "host pthread_create: %s", strerror(err));
    if (err)
        return;
    for (int i = 0; i < 5000 && !g_host_thread_up; ++i)
        usleep(1000);
    CHECK(g_host_thread_up, "the host thread did not start");

    sigset_t block, old;
    sigemptyset(&block);
    sigaddset(&block, SIGUSR2);
    signal(SIGUSR2, on_host_thread_signal);
    g_host_signals = 0;
    CHECK(!pthread_sigmask(SIG_BLOCK, &block, &old), "pthread_sigmask");
    CHECK(!kill(getpid(), SIGUSR2), "kill: %s", strerror(errno));
    for (int i = 0; i < 5000 && !g_host_signals; ++i)
        usleep(1000);
    CHECK(g_host_signals == 1, "signal handler on a host thread ran %d times",
          (int)g_host_signals);
    CHECK(g_host_signal_tid != gettid(), "the signal was handled on our own thread");
    CHECK(g_host_signal_value == 41, "a host thread's thread-local storage held %d",
          (int)g_host_signal_value);
    signal(SIGUSR2, SIG_IGN);
    pthread_sigmask(SIG_SETMASK, &old, NULL);

    g_host_thread_stop = 1;
    CHECK(!host_pthread_join(th, NULL), "host pthread_join");
    CHECK(tl_value == 42, "thread-local storage after a signal on a host thread");
#else
    (void)lib;
#endif
}

static void test_read_into_host_memory(void *lib) {
    enum { N = 3 * 1024 * 1024 + 123 };
    void *(*host_malloc)(size_t) = host_symbol(lib, "malloc");
    void (*host_free)(void *) = host_symbol(lib, "free");
    if (!host_malloc || !host_free)
        return;

    const char *tmpdir = "/tmp";
    static const char *const vars[] = {"TMPDIR", "TMP", "TEMP"};
    for (size_t i = 0; i < sizeof(vars) / sizeof(vars[0]); ++i) {
        const char *dir = getenv(vars[i]);
        if (dir && *dir) {
            tmpdir = dir;
            break;
        }
    }
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/host_module_test.XXXXXX", tmpdir);
    int fd = mkstemp(path);
    CHECK(fd != -1, "mkstemp %s: %s", path, strerror(errno));
    if (fd == -1)
        return;
    unsigned char *want = malloc(4 + N);
    memcpy(want, "GGUF", 4);
    for (int i = 0; i < N; ++i)
        want[4 + i] = (unsigned char)(i * 31 + (i >> 11) + 7);
    CHECK(write(fd, want, 4 + N) == 4 + N, "write %s: %s", path, strerror(errno));
    close(fd);

    unsigned char *host = host_malloc(N);
    CHECK(host != NULL, "host malloc failed");
    struct llamafile *file = llamafile_open_gguf(path, "rb");
    CHECK(file != NULL, "llamafile_open_gguf %s: %s", path, strerror(errno));
    if (host && file) {
        if (!kisdangerous(host))
            fprintf(stderr, "note: the libc accepts the host's memory here, so these reads "
                            "go through fread() and not through pread()\n");

        memset(host, 0, N);
        CHECK(llamafile_seek(file, 4, SEEK_SET), "seek");
        long rc = llamafile_read(file, host, N);
        CHECK(rc == N, "large read into host memory returned %ld (%s)", rc, strerror(errno));
        CHECK(!memcmp(host, want + 4, N), "large read into host memory: wrong bytes");

        memset(host, 0, 64);
        CHECK(llamafile_seek(file, 4 + 1000, SEEK_SET), "seek");
        rc = llamafile_read(file, host, 16);
        CHECK(rc == 16, "small read into host memory returned %ld (%s)", rc, strerror(errno));
        CHECK(!memcmp(host, want + 4 + 1000, 16), "small read into host memory: wrong bytes");

        rc = llamafile_read(file, host + 16, 16);
        CHECK(rc == 16, "next read into host memory returned %ld (%s)", rc, strerror(errno));
        CHECK(!memcmp(host + 16, want + 4 + 1016, 16),
              "next read into host memory did not continue where the last one ended");

        CHECK(llamafile_seek(file, 4 + N - 10, SEEK_SET), "seek");
        rc = llamafile_read(file, host, 4096);
        CHECK(rc == 0, "read past the end returned %ld", rc);
    }
    if (file)
        llamafile_close(file);
    if (host)
        host_free(host);
    free(want);
    unlink(path);
}

// gpu_backend_link() rejects a module that lacks a required symbol and names
// the first one that is missing, also when the lookups after it succeed.
static void test_link_names_first_missing_symbol(void) {
    static const GpuBackendDesc desc = {
        .tag = "test",
        .name = "Test",
        .init = "host_module_test_no_such_symbol",
        .reg = "malloc",
        .get_device_count = "free",
    };
    static GpuBackend b;
    CHECK(!gpu_backend_link(&b, g_host_libc, &desc), "linked a module that has no %s", desc.init);
    CHECK(strstr(b.load_error, desc.init) != NULL, "the reason does not name %s: %s", desc.init,
          b.load_error);
    CHECK(!b.lib_handle && !b.backend_init && !b.backend_reg && !b.get_device_count,
          "a rejected module left its pointers behind");
}

int main(void) {
    void *lib = open_host_libc();
    if (!lib) {
        const char *why = cosmo_dlerror();
        bool required = getenv("HOST_MODULE_TEST_REQUIRE") != NULL;
        fprintf(stderr, "host_module_test: %s (no host C library could be loaded: %s)\n",
                required ? "FAIL" : "SKIP", why ? why : "unknown error");
        return required ? 1 : 0;
    }

    test_host_calls(lib);
    test_cosmo_after_load(lib);
    test_signal_on_host_thread(lib);
    test_host_calls(lib);
    test_read_into_host_memory(lib);
    test_link_names_first_missing_symbol();

    if (g_failures) {
        fprintf(stderr, "host_module_test: %d check(s) failed\n", g_failures);
        return 1;
    }
    fprintf(stderr, "host_module_test: all checks passed\n");
    return 0;
}
