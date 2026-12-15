// -*- mode:c;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=c ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Copyright 2023 Mozilla Foundation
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

#define _COSMO_SOURCE  // exposes cosmo extensions like makedirs()

#include "llamafile.h"
#include "version.h"
#include "zip.h"
#include <cosmo.h>
#include <libc/assert.h>
#include <libc/intrin/kprintf.h>
#include <libc/str/str.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define Min(a, b) ((a) < (b) ? (a) : (b))

__notice(llamafile_notice, "\
llamafile (Apache 2.0)\n\
Copyright 2023 Mozilla Foundation\n\
\n\
Licensed under the Apache License, Version 2.0 (the \"License\");\n\
you may not use this file except in compliance with the License.\n\
You may obtain a copy of the License at\n\
\n\
    http://www.apache.org/licenses/LICENSE-2.0\n\
\n\
Unless required by applicable law or agreed to in writing, software\n\
distributed under the License is distributed on an \"AS IS\" BASIS,\n\
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n\
See the License for the specific language governing permissions and\n\
limitations under the License.\"");

struct llamafile {
    FILE *fp;
    size_t size;
    char *content;
    size_t position;
    void *mapping;
    size_t mapsize;
    char fname[PATH_MAX];
    atomic_int refs;
};

static struct llamafile *llamafile_open_zip(const char *prog, const char *fname, const char *mode) {
    int fd = -1;
    uint8_t *bufdata = NULL;
    size_t cdirsize = 0;
    uint8_t *cdirdata = NULL;
    struct llamafile *file = NULL;

    if (!(file = calloc(1, sizeof(struct llamafile))))
        return 0;
    strlcpy(file->fname, prog, PATH_MAX);

    // try opening from this executable's zip store
    if ((fd = open(prog, O_RDONLY | O_CLOEXEC)) == -1) {
        free(file);
        return 0;
    }
    ssize_t rc;
    if ((rc = lseek(fd, 0, SEEK_END)) == -1)
        goto Failure;
    file->size = rc;

    // the true extent of the file on disk. file->size is overwritten below with
    // the size the zip central directory *claims*, so keep the real one to
    // validate that claim against.
    const uint64_t zipsize = (uint64_t)rc;

    // read the last 64kb of file
    // the zip file format magic can be anywhere in there
    int amt;
    uint64_t off;
    if (file->size <= 65536) {
        off = 0;
        amt = file->size;
    } else {
        off = file->size - 65536;
        amt = file->size - off;
    }
    if (!(bufdata = gc(malloc(65536))))
        goto Failure;
    if (pread(fd, bufdata, amt, off) != amt) {
        fprintf(stderr, "%s: warning: failed to read last 64kb of file: %s\n", prog,
                strerror(errno));
        goto Failure;
    }

    // search backwards for the end-of-central-directory record
    // the eocd (cdir) says where the central directory (cfile) array is located
    // we consistency check some legacy fields, to be extra sure that it is eocd
    unsigned cnt = 0;
    for (int i = amt - Min(kZipCdirHdrMinSize, kZipCdir64LocatorSize); i >= 0; --i) {
        uint32_t magic = ZIP_READ32(bufdata + i);
        if (magic == kZipCdir64LocatorMagic && i + kZipCdir64LocatorSize <= amt &&
            pread(fd, bufdata, kZipCdir64HdrMinSize, ZIP_LOCATE64_OFFSET(bufdata + i)) ==
                (long)kZipCdir64HdrMinSize &&
            ZIP_READ32(bufdata) == kZipCdir64HdrMagic &&
            ZIP_CDIR64_RECORDS(bufdata) == ZIP_CDIR64_RECORDSONDISK(bufdata) &&
            ZIP_CDIR64_RECORDS(bufdata) &&
            ZIP_CDIR64_SIZE(bufdata) >= kZipCfileHdrMinSize &&
            ZIP_CDIR64_SIZE(bufdata) <= INT_MAX) {
            cnt = ZIP_CDIR64_RECORDS(bufdata);
            off = ZIP_CDIR64_OFFSET(bufdata);
            amt = ZIP_CDIR64_SIZE(bufdata);
            break;
        }
        if (magic == kZipCdirHdrMagic && i + kZipCdirHdrMinSize <= amt &&
            ZIP_CDIR_RECORDS(bufdata + i) == ZIP_CDIR_RECORDSONDISK(bufdata + i) &&
            ZIP_CDIR_RECORDS(bufdata + i) && ZIP_CDIR_SIZE(bufdata + i) >= kZipCfileHdrMinSize &&
            ZIP_CDIR_SIZE(bufdata + i) <= INT_MAX &&
            ZIP_CDIR_OFFSET(bufdata + i) != 0xffffffffu) {
            cnt = ZIP_CDIR_RECORDS(bufdata + i);
            off = ZIP_CDIR_OFFSET(bufdata + i);
            amt = ZIP_CDIR_SIZE(bufdata + i);
            break;
        }
    }
    if (cnt <= 0) {
        // this executable isn't a zip file
        fprintf(stderr, "%s: warning: not a pkzip archive\n", prog);
        goto Invalid;
    }

    // read the central directory
    cdirsize = amt;
    if (!(cdirdata = gc(malloc(cdirsize))))
        goto Failure;
    if (pread(fd, cdirdata, cdirsize, off) != (long)cdirsize) {
        fprintf(stderr, "%s: warning: failed to pread zip cdir: %s\n", prog, strerror(errno));
        goto Failure;
    }
    if (ZIP_READ32(cdirdata) != kZipCfileHdrMagic) {
        fprintf(stderr, "%s: warning: failed to locate zip central directory\n", prog);
        goto Invalid;
    }

    // look for filename in the directory
    int found = 0;
    char *zip_name = 0;
    unsigned cdir_offset;
    int fname_len = fname ? strlen(fname) : 0;
    unsigned entry_index, entry_offset;
    for (entry_index = entry_offset = 0;
         entry_index < cnt && entry_offset + kZipCfileHdrMinSize <= cdirsize &&
         entry_offset + ZIP_CFILE_HDRSIZE(cdirdata + entry_offset) <= cdirsize;
         ++entry_index, entry_offset += ZIP_CFILE_HDRSIZE(cdirdata + entry_offset)) {
        if (ZIP_CFILE_MAGIC(cdirdata + entry_offset) != kZipCfileHdrMagic) {
            fprintf(stderr, "error: corrupted zip central directory entry magic: %s\n", prog);
            errno = EINVAL;
            goto Failure;
        }
        int entry_name_len = ZIP_CFILE_NAMESIZE(cdirdata + entry_offset);
        const char *entry_name_bytes = ZIP_CFILE_NAME(cdirdata + entry_offset);
        if ((fname ? (fname_len == entry_name_len && !memcmp(fname, entry_name_bytes, fname_len))
                   : (entry_name_len > 5 &&
                      !memcasecmp(entry_name_bytes + entry_name_len - 5, ".gguf", 5)))) {
            zip_name = gc(strndup(entry_name_bytes, entry_name_len));
            // both accessors return int64_t and use -1 to signal failure, e.g. a
            // zip64 sentinel size with no zip64 extra field to satisfy it.
            // Assigning that straight into uint64_t/size_t yields UINT64_MAX and
            // makes the mapsize arithmetic below wrap.
            int64_t entry_off = get_zip_cfile_offset(cdirdata + entry_offset);
            int64_t entry_size = get_zip_cfile_compressed_size(cdirdata + entry_offset);
            if (entry_off < 0 || entry_size < 0) {
                fprintf(stderr, "%s: warning: zip entry has an unreadable offset or size\n", prog);
                goto Invalid;
            }
            // the declared window must lie inside the file. written as a
            // subtraction so it cannot overflow.
            if ((uint64_t)entry_size > zipsize ||
                (uint64_t)entry_off > zipsize - (uint64_t)entry_size) {
                fprintf(stderr, "%s: warning: zip entry extends past the end of the file\n", prog);
                goto Invalid;
            }
            off = (uint64_t)entry_off;
            file->size = (size_t)entry_size;
            cdir_offset = entry_offset;
            ++found;
        }
    }
    if (!found) {
        fprintf(stderr, "%s: error: no %s file found in zip archive\n", prog,
                fname ? fname : ".gguf");
        goto Invalid;
    }
    if (found != 1) {
        // TODO: Support opening LLaVA llamafiles.
        fprintf(stderr, "%s: error: multiple %s files found in zip archive\n", prog,
                fname ? fname : ".gguf");
        goto Invalid;
    }
    strlcat(file->fname, "@", PATH_MAX);
    strlcat(file->fname, zip_name, PATH_MAX);
    if (ZIP_CFILE_COMPRESSIONMETHOD(cdirdata + cdir_offset) != kZipCompressionNone) {
        fprintf(
            stderr,
            "%s: error: weights stored in the zip executable can't be stored using compression\n",
            file->fname);
        goto Invalid;
    }

    // read the zip local file header
    // this is needed to determine offset of file content
    uint8_t lfile[kZipLfileHdrMinSize];
    if (pread(fd, lfile, kZipLfileHdrMinSize, off) != kZipLfileHdrMinSize) {
        fprintf(stderr, "%s: error: failed to pread lfile\n", file->fname);
        goto Failure;
    }
    if (ZIP_LFILE_MAGIC(lfile) != kZipLfileHdrMagic) {
        fprintf(stderr, "%s: error: corrupted zip local file magic\n", file->fname);
        goto Invalid;
    }
    off += ZIP_LFILE_HDRSIZE(lfile);

    // the local header's name and extra fields are attacker controlled (two
    // uint16s, up to 131100 bytes total), so the window has to be revalidated
    // after skipping them. written as a subtraction so it cannot overflow.
    if (off > zipsize || (uint64_t)file->size > zipsize - off) {
        fprintf(stderr, "%s: warning: zip entry data extends past the end of the file\n",
                file->fname);
        goto Invalid;
    }

    // perform sanity check
    // mapping weights for apple metal gpu requires 16kb alignment
    if (off & 16383)
        fprintf(stderr, "%s: warning: use zipalign (rather than zip) to create llamafiles\n",
                file->fname);

    // map the file into memory
    long pagesz = sysconf(_SC_GRANSIZE);
    off_t mapoff = off & -pagesz;
    long skew = off - mapoff;
    file->mapsize = skew + file->size;
    file->mapping = mmap(0, file->mapsize, PROT_READ, MAP_SHARED, fd, mapoff);
    if (file->mapping == MAP_FAILED) {
        fprintf(stderr, "%s: warning: failed to map zip file: %s\n", file->fname, strerror(errno));
        goto Failure;
    }

    errno_t err;
    if ((err = posix_fadvise(fd, mapoff, file->mapsize, POSIX_FADV_SEQUENTIAL)) && err != ENOSYS)
        fprintf(stderr, "%s: warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                file->fname, strerror(err));

    // setup our synthetic file
    file->position = 0;
    file->content = (char *)file->mapping + skew;

    // return object
    close(fd);
    return file;

Invalid:
    errno = EINVAL;
Failure:
    free(file);
    close(fd);
    return 0;
}

static struct llamafile *llamafile_open_file(const char *fname, const char *mode) {
    struct llamafile *file;
    if (!(file = calloc(1, sizeof(struct llamafile))))
        return 0;
    strlcpy(file->fname, fname, PATH_MAX);
    if ((file->fp = fopen(fname, mode))) {
        if (!llamafile_seek(file, 0, SEEK_END)) {
            llamafile_close(file);
            return 0;
        }
        file->size = llamafile_tell(file);
        llamafile_seek(file, 0, SEEK_SET);
        return file;
    }
    free(file);
    return 0;
}

struct llamafile *llamafile_open_gguf(const char *fname, const char *mode) {

    // support filenames like `foo.zip@weights.gguf`
    const char *p;
    if ((p = strchr(fname, '@')))
        return llamafile_open_zip(gc(strndup(fname, p - fname)), p + 1, mode);

    // support Cosmopolitan /zip/ paths by routing through llamafile_open_zip
    // this is necessary because mmap() doesn't work on Cosmopolitan's /zip/ fds
    if (startswith(fname, "/zip/"))
        return llamafile_open_zip(GetProgramExecutableName(), fname + 5, mode);

    // open from file or from our own executable if it doesn't exist
    struct llamafile *file;
    if (!(file = llamafile_open_file(fname, mode))) {
        // ENOENT: the path isn't a real file (e.g. a bare basename
        // embedded by llamafile-convert). EACCES/EPERM: the sandbox
        // (unveil/pledge) denies opening it directly; the embedded copy
        // in our own /zip/ store is still reachable via the executable.
        int open_errno = errno;
        if (open_errno == ENOENT || open_errno == EACCES || open_errno == EPERM) {
            if (!(file = llamafile_open_zip(GetProgramExecutableName(), fname, mode))) {
                // no embedded copy either: report why the real open failed
                // (e.g. "Permission denied" for a sandbox/mode denial, not a
                // misleading "No such file or directory")
                errno = open_errno;
                return 0;
            }
            return file;
        } else {
            return 0;
        }
    }

    // check that this is a .gguf file
    ssize_t rc;
    char buf[8];
    if ((rc = pread(fileno(file->fp), buf, 8, 0)) == -1) {
        llamafile_close(file);
        return 0;
    }
    if (rc != 8) {
        llamafile_close(file);
        errno = EIO;
        return 0;
    }
    if (ZIP_READ32(buf) == ZIP_READ32("GGUF") || ZIP_READ32(buf) == ZIP_READ32("ggml")) {
        errno = EINVAL;
        return file;
    }

    // otherwise assume user opened a .zip or .llamafile
    llamafile_close(file);
    return llamafile_open_zip(fname, 0, mode);
}

FILE *llamafile_fp(struct llamafile *file) {
    return file->fp;
}

size_t llamafile_size(struct llamafile *file) {
    return file->size;
}

size_t llamafile_position(struct llamafile *file) {
    return file->position;
}

bool llamafile_eof(struct llamafile *file) {
    if (file->fp)
        return feof(file->fp);
    return file->position >= file->size;
}

void *llamafile_content(struct llamafile *file) {
    return file->content;
}

size_t llamafile_tell(struct llamafile *file) {
    if (!file->fp)
        return file->position;
    long ret = ftell(file->fp);
    assert(ret != -1); // shouldn't fail because we seeked earlier
    return (size_t)ret;
}

bool llamafile_seek(struct llamafile *file, size_t offset, int whence) {
    if (!file->fp) {
        switch (whence) {
        case SEEK_SET:
            file->position = offset;
            break;
        case SEEK_CUR:
            file->position += offset;
            break;
        case SEEK_END:
            file->position = file->size + offset;
            break;
        }
        return true;
    }
    return !fseek(file->fp, (long)offset, whence);
}

// Cosmopolitan's read() fails with EFAULT when the buffer is memory it did not
// map itself, such as the pinned buffers a GPU module allocates, and fread()
// hands large reads straight to it. pread() has no such check, so that kind of
// destination is filled with it, and what it does not deliver goes through a
// buffer of our own. Returns the number of bytes read, or -1 with errno set
// for a failure that leaves no error in the stream.
static ssize_t llamafile_read_foreign(FILE *fp, char *ptr, size_t len) {
    size_t done = 0;
    int saved_errno = errno;
    off_t pos = ftello(fp);
    if (pos != -1) {
        while (done < len) {
            ssize_t got = pread(fileno(fp), ptr + done, len - done, pos + done);
            if (got <= 0)
                break;
            done += got;
        }
        if (done && fseeko(fp, pos + done, SEEK_SET))
            return -1;
    }
    errno = saved_errno;
    if (done == len)
        return done;
    size_t cap = Min(len - done, (size_t)1 << 20);
    char *buf = malloc(cap);
    if (!buf)
        return -1;
    while (done < len) {
        size_t got = fread(buf, 1, Min(cap, len - done), fp);
        if (!got)
            break;
        memcpy(ptr + done, buf, got);
        done += got;
    }
    free(buf);
    return done;
}

long llamafile_read(struct llamafile *file, void *ptr, size_t len) {
    if (len == 0)
        return 0;
    if (!file->fp) {
        if (file->position > file->size)
            return 0;
        size_t remain = file->size - file->position;
        size_t amt = Min(len, remain);
        memcpy(ptr, file->content + file->position, amt);
        file->position += amt;
        return amt;
    }
    errno = 0;
    size_t ret;
    if (kisdangerous(ptr)) {
        ssize_t got = llamafile_read_foreign(file->fp, ptr, len);
        if (got == -1)
            return -1;
        ret = (size_t)got == len;
    } else {
        ret = fread(ptr, len, 1, file->fp);
    }
    if (ferror(file->fp))
        return -1;
    if (ret != 1)
        return 0;
    return len;
}

long llamafile_write(struct llamafile *file, const void *ptr, size_t len) {
    if (len == 0)
        return 0;
    if (!file->fp) {
        errno = EROFS;
        return -1;
    }
    errno = 0;
    size_t ret = fwrite(ptr, len, 1, file->fp);
    if (ferror(file->fp))
        return -1;
    if (ret != 1)
        return 0;
    return len;
}

static void llamafile_close_impl(struct llamafile *file) {
    if (file->fp)
        fclose(file->fp);
    if (file->mapping && file->mapping != MAP_FAILED) {
        munmap(file->mapping, file->mapsize);
    }
    free(file);
}

void llamafile_ref(struct llamafile *file) {
    atomic_fetch_add(&file->refs, 1);
}

void llamafile_unref(struct llamafile *file) {
    if (!atomic_fetch_sub(&file->refs, 1)) {
        llamafile_close_impl(file);
    }
}

void llamafile_close(struct llamafile *file) {
    llamafile_unref(file);
}

// ==============================================================================
// FLAG variable definitions
// ==============================================================================

bool FLAG_ascii = false;
bool FLAG_log_disable = false;
bool FLAG_nocompile = false;
bool FLAG_nologo = false;
bool FLAG_nothink = false;
bool FLAG_precise = false;
bool FLAG_recompile = false;
int FLAG_gpu = LLAMAFILE_GPU_AUTO;
int FLAG_verbose = 0;

// ==============================================================================
// Utility functions
// ==============================================================================

bool llamafile_has(char **a, const char *x) {
    for (int i = 0; a[i]; ++i)
        if (!strcmp(a[i], x))
            return true;
    return false;
}

bool llamafile_consume_flag(int *argc, char **argv, const char *flag) {
    bool found = false;
    int w = 1;
    for (int r = 1; r < *argc; ++r) {
        if (!strcmp(argv[r], flag)) {
            found = true;
        } else {
            argv[w++] = argv[r];
        }
    }
    argv[w] = 0;
    *argc = w;
    return found;
}

static const char *llamafile_get_home_dir(void) {
    const char *homedir;
    if (!(homedir = getenv("HOME")) || !*homedir)
        homedir = ".";
    return homedir;
}

// Basename of the per-app dot directory under $HOME. Defaults to
// "llamafile"; other products (e.g. transcribefile) override it via
// llamafile_set_app_name() so their cached artifacts — compiled GPU
// dylibs, extracted ggml sources — live in their own tree and can
// diverge from llamafile's without overwriting anything.
static const char *g_app_name = "llamafile";

void llamafile_set_app_name(const char *name) {
    if (name && *name)
        g_app_name = name;
}

/**
 * Returns path of directory for app-specific files.
 * Path includes version number: ~/.<app>/v/<major>.<minor>.<patch>/
 * where <app> defaults to "llamafile" (see llamafile_set_app_name).
 * This ensures different versions don't overwrite each other's compiled dylibs.
 */
void llamafile_get_app_dir(char *path, size_t size) {
    snprintf(path, size, "%s/.%s/v/%d.%d.%d/",
             llamafile_get_home_dir(),
             g_app_name,
             LLAMAFILE_MAJOR,
             LLAMAFILE_MINOR,
             LLAMAFILE_PATCH);
}

static int copy_file_contents(int fdin, int fdout) {
    char buf[8192];
    ssize_t nread;
    while ((nread = read(fdin, buf, sizeof(buf))) > 0) {
        char *ptr = buf;
        while (nread > 0) {
            ssize_t nwritten = write(fdout, ptr, nread);
            if (nwritten < 0) return -1;
            nread -= nwritten;
            ptr += nwritten;
        }
    }
    return nread < 0 ? -1 : 0;
}

/**
 * Returns true if `zip` was successfully copied to `to`.
 *
 * Copying happens atomically. The `zip` argument is a file system path,
 * which may reside under `/zip/...` to relocate a compressed executable
 * asset to the local filesystem.
 */
bool llamafile_extract(const char *zip, const char *to) {
    int fdin, fdout;
    char stage[PATH_MAX];
    if (FLAG_verbose)
        fprintf(stderr, "extracting %s to %s\n", zip, to);
    strlcpy(stage, to, sizeof(stage));
    if (strlcat(stage, ".XXXXXX", sizeof(stage)) >= sizeof(stage)) {
        errno = ENAMETOOLONG;
        perror(to);
        return false;
    }
    if ((fdout = mkstemp(stage)) == -1) {
        perror(stage);
        return false;
    }
    if ((fdin = open(zip, O_RDONLY | O_CLOEXEC)) == -1) {
        perror(zip);
        close(fdout);
        unlink(stage);
        return false;
    }
    if (copy_file_contents(fdin, fdout) == -1) {
        perror(zip);
        close(fdin);
        close(fdout);
        unlink(stage);
        return false;
    }
    if (close(fdout)) {
        perror(to);
        close(fdin);
        unlink(stage);
        return false;
    }
    if (close(fdin)) {
        perror(zip);
        unlink(stage);
        return false;
    }
    if (rename(stage, to)) {
        perror(to);
        unlink(stage);
        return false;
    }
    return true;
}

static int is_file_newer_than_time(const char *path, const char *other) {
    struct stat st1, st2;
    if (stat(path, &st1)) {
        perror(path);
        return -1;
    }
    if (stat(other, &st2)) {
        if (errno == ENOENT) {
            return true;
        } else {
            perror(other);
            return -1;
        }
    }
    return timespec_cmp(st1.st_mtim, st2.st_mtim) > 0;
}

static int is_file_newer_than_bytes(const char *path, const char *other) {
    int other_fd;
    if ((other_fd = open(other, O_RDONLY | O_CLOEXEC)) == -1) {
        if (errno == ENOENT) {
            return true;
        } else {
            perror(other);
            return -1;
        }
    }
    int path_fd;
    if ((path_fd = open(path, O_RDONLY | O_CLOEXEC)) == -1) {
        perror(path);
        close(other_fd);
        return -1;
    }
    int res;
    off_t i = 0;
    for (;;) {
        char path_buf[512];
        ssize_t path_rc = pread(path_fd, path_buf, sizeof(path_buf), i);
        if (path_rc == -1) {
            perror(path);
            res = -1;
            break;
        }
        char other_buf[512];
        ssize_t other_rc = pread(other_fd, other_buf, sizeof(other_buf), i);
        if (other_rc == -1) {
            perror(other);
            res = -1;
            break;
        }
        if (!path_rc || !other_rc) {
            if (!path_rc && !other_rc)
                res = false;
            else
                res = true;
            break;
        }
        size_t size = path_rc;
        if (other_rc < path_rc)
            size = other_rc;
        if (memcmp(path_buf, other_buf, size)) {
            res = true;
            break;
        }
        i += size;
    }
    if (close(path_fd)) {
        perror(path);
        res = -1;
    }
    if (close(other_fd)) {
        perror(other);
        res = -1;
    }
    return res;
}

/**
 * Returns 1 if `path` should replace `other`, 0 if not, -1 on error.
 *
 * For /zip/ paths, compares file contents byte-by-byte.
 * For regular paths, compares modification timestamps.
 */
int llamafile_is_file_newer_than(const char *path, const char *other) {
    if (startswith(path, "/zip/"))
        return is_file_newer_than_bytes(path, other);
    else
        return is_file_newer_than_time(path, other);
}

/**
 * Returns the platform-specific dynamic library extension.
 */
const char *llamafile_get_dso_extension(void) {
    if (IsWindows())
        return "dll";
    else if (IsXnu())
        return "dylib";
    else
        return "so";
}

/**
 * Returns true if the file at path exists.
 */
bool llamafile_file_exists(const char *path) {
    struct stat st;
    return !stat(path, &st);
}

// Probe `path`, and if it exists, hand it to link_fn. Logs both the probe
// and the success at INFO level. Returns true only if link_fn loaded it.
static bool try_link_dso_from(const char *path, const char *backend_name,
                              const char *location, llamafile_link_dso_fn link_fn) {
    if (!llamafile_file_exists(path))
        return false;
    llamafile_info(backend_name, "probing library %s (%s)", path, location);
    if (!link_fn(path))
        return false;
    llamafile_info(backend_name, "loaded library %s from %s", path, location);
    return true;
}

/**
 * Try to load a prebuilt DSO from standard locations.
 *
 * Search order:
 *   1. <exe_dir>/<name> (next to the llamafile executable)
 *   2. /zip/<name> (bundled in executable, extracted to app dir)
 *   3. ~/.llamafile/v/<version>/<name> (app directory)
 *   4. ~/<name> (home directory)
 *
 * Returns true if link_fn successfully loaded the DSO.
 */
bool llamafile_try_load_prebuilt_dso(const char *name, const char *backend_name,
                                     llamafile_link_dso_fn link_fn) {
    char dso[PATH_MAX];
    char app_dir[PATH_MAX];

    // Try loading from the directory containing the executable. This lets
    // users drop a custom DSO next to the llamafile binary and have it take
    // precedence over the bundled and home-directory copies.
    const char *exe = GetProgramExecutableName();
    if (exe && *exe) {
        const char *slash = strrchr(exe, '/');
        if (slash && slash > exe) {
            size_t dir_len = (size_t)(slash - exe) + 1;  // include trailing '/'
            if (dir_len + strlen(name) < PATH_MAX) {
                memcpy(dso, exe, dir_len);
                memcpy(dso + dir_len, name, strlen(name) + 1);
                if (try_link_dso_from(dso, backend_name, "executable directory", link_fn))
                    return true;
            }
        }
    }

    // Try loading from /zip/ (bundled in executable). cosmo_dlopen can't load
    // from /zip/, so we extract to the app dir first and link from there.
    snprintf(dso, PATH_MAX, "/zip/%s", name);
    if (llamafile_file_exists(dso)) {
        llamafile_get_app_dir(app_dir, PATH_MAX);
        // Use cosmo's makedirs(), which recurses back-to-front via dirname()
        // and stops at the first existing ancestor. That matters on Windows: a
        // front-to-back mkdir -p of e.g. "/C/Users/Shadow/..." would try to
        // mkdir("/C") (the drive root C:\), which fails with EACCES and looks
        // like a spurious "Permission denied" when extracting bundled GPU DSOs.
        if (makedirs(app_dir, 0755) != 0) {
            perror(app_dir);
            return false;
        }
        char extracted[PATH_MAX];
        if (snprintf(extracted, PATH_MAX, "%s%s", app_dir, name) >= PATH_MAX) {
            fprintf(stderr, "%s: path too long: %s%s\n", backend_name, app_dir, name);
            return false;
        }
        switch (llamafile_is_file_newer_than(dso, extracted)) {
        case -1:
            return false;
        case 0:
            break;
        case 1:
            if (!llamafile_extract(dso, extracted))
                return false;
            break;
        }
        if (try_link_dso_from(extracted, backend_name, "bundled", link_fn))
            return true;
    }

    // Try loading from app directory
    llamafile_get_app_dir(app_dir, PATH_MAX);
    snprintf(dso, PATH_MAX, "%s%s", app_dir, name);
    if (try_link_dso_from(dso, backend_name, "app directory", link_fn))
        return true;

    // Try loading from home directory (common build location)
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(dso, PATH_MAX, "%s/%s", home, name);
        if (try_link_dso_from(dso, backend_name, "home directory", link_fn))
            return true;
    }

    return false;
}

// ==============================================================================
// Logging
// ==============================================================================

void llamafile_log_callback_null(int level, const char *text, void *user_data) {
    (void)level;
    (void)text;
    (void)user_data;
}

void llamafile_info(const char *backend, const char *fmt, ...) {
    if (!FLAG_verbose)
        return;
    fprintf(stderr, "%s: INFO: ", backend);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

// ==============================================================================
// GPU support
// ==============================================================================
// llamafile_has_metal() is defined in metal.c with full dynamic loading support
// llamafile_has_cuda() and llamafile_has_amd_gpu() are defined in cuda.c

bool llamafile_has_gpu(void) {
    return llamafile_has_metal() || llamafile_has_cuda() || llamafile_has_amd_gpu() || llamafile_has_vulkan();
}

const char *llamafile_describe_gpu(void) {
    switch (FLAG_gpu) {
    case LLAMAFILE_GPU_AUTO:
        return "auto";
    case LLAMAFILE_GPU_AMD:
        return "amd";
    case LLAMAFILE_GPU_APPLE:
        return "apple";
    case LLAMAFILE_GPU_NVIDIA:
        return "nvidia";
    case LLAMAFILE_GPU_VULKAN:
        return "vulkan";
    case LLAMAFILE_GPU_DISABLE:
        return "disabled";
    default:
        return "error";
    }
}

int llamafile_gpu_parse(const char *s) {
    if (!strcasecmp(s, "disable") || !strcasecmp(s, "disabled"))
        return LLAMAFILE_GPU_DISABLE;
    if (!strcasecmp(s, "auto"))
        return LLAMAFILE_GPU_AUTO;
    if (!strcasecmp(s, "amd") || !strcasecmp(s, "rocblas") || !strcasecmp(s, "rocm") || !strcasecmp(s, "hip"))
        return LLAMAFILE_GPU_AMD;
    if (!strcasecmp(s, "apple") || !strcasecmp(s, "metal"))
        return LLAMAFILE_GPU_APPLE;
    if (!strcasecmp(s, "nvidia") || !strcasecmp(s, "cublas"))
        return LLAMAFILE_GPU_NVIDIA;
    if (!strcasecmp(s, "vulkan") || !strcasecmp(s, "vk"))
        return LLAMAFILE_GPU_VULKAN;
    return LLAMAFILE_GPU_ERROR;
}

int parse_ngl(const char* str) {
    if (!str || !*str) return 0;

    char* end;
    errno = 0;
    long val;

    if (strcmp(str, "auto") == 0) {
        val = -1;
    } else if (strcmp(str, "all") == 0) {
        val = -2;
    } else {
        val = strtol(str, &end, 10);
        if (end == str || *end != '\0' || errno == ERANGE ||
            val < INT_MIN || val > INT_MAX) {
            return 0;
        }
    }

    return (int)(val);
}

/**
 * Scans command-line arguments to determine if GPU should be disabled.
 *
 * This function must be called BEFORE any GPU initialization code runs.
 * By default, FLAG_gpu remains AUTO (GPU auto-enabled). This function
 * only disables GPU when explicitly requested via --gpu disable or -ngl 0.
 *
 * The logic:
 * 1. If --gpu <value> is found, parse it and set FLAG_gpu accordingly
 * 2. If -ngl 0 is found, disable GPU
 * 3. Otherwise, keep FLAG_gpu as AUTO (default)
 */
void llamafile_early_gpu_init(char **argv) {
    // Check for explicit --gpu flag first (takes precedence)
    for (int i = 0; argv[i]; ++i) {
        if (!strcmp(argv[i], "--gpu") && argv[i + 1]) {
            FLAG_gpu = llamafile_gpu_parse(argv[i + 1]);
            return;
        }
    }

    // Check for -ngl 0 which explicitly disables GPU
    for (int i = 0; argv[i]; ++i) {
        if ((!strcmp(argv[i], "-ngl") ||
             !strcmp(argv[i], "--gpu-layers") ||
             !strcmp(argv[i], "--n-gpu-layers")) && argv[i + 1]) {
            int n_gpu_layers = parse_ngl(argv[i + 1]);

            // Only disable if explicitly set to 0
            if (n_gpu_layers == 0) {
                FLAG_gpu = LLAMAFILE_GPU_DISABLE;
                return;
            }
        }
    }

    // Default: keep FLAG_gpu as AUTO (GPU auto-enabled)
}

// ==============================================================================
// Windows: the console of child processes
// ==============================================================================

#ifdef __x86_64__
#include <libc/nt/console.h>
#include <libc/nt/enum/processcreationflags.h>
#include <libc/proc/ntspawn.h>
#include <libc/sysv/pib.h>

// Takes the place of the libc's function of this name, which makes every
// child of a process without a console window a detached one. A detached
// cmd.exe hands the programs it starts a new console in place of the pipes
// it was given, so a tool command's output never comes back. Here a child
// shares our console when we have one, with or without a window, and gets
// one without a window when we have none: either way the pipes are kept and
// no window opens.
uint32_t __get_creation_flags_nt(void) {
    uint32_t flags = __get_pib()->dwCreationFlags;
    if (!(flags & kNtDetachedProcess) && !GetConsoleCP())
        flags |= kNtCreateNoWindow;
    return flags;
}
#endif

// ==============================================================================
// Windows Job Objects (see llamafile.h)
// ==============================================================================

#ifdef __x86_64__
#include <libc/nt/dll.h>
#include <libc/nt/enum/jobobjectinfoclass.h>
#include <libc/nt/enum/processaccess.h>
#include <libc/nt/process.h>
#include <libc/nt/runtime.h>
#include <libc/proc/proc.h>
#include <pthread.h>
#include <signal.h>

// kernel32 exports these, but Cosmopolitan does not import them
static struct {
    pthread_once_t once;
    int64_t(__attribute__((__ms_abi__)) * create)(void *, const void *);
    int32_t(__attribute__((__ms_abi__)) * assign)(int64_t, int64_t);
    int32_t(__attribute__((__ms_abi__)) * terminate)(int64_t, uint32_t);
    int32_t(__attribute__((__ms_abi__)) * set_info)(int64_t, int, const void *, uint32_t);
} g_job = {PTHREAD_ONCE_INIT};

// JOBOBJECT_EXTENDED_LIMIT_INFORMATION, which Cosmopolitan does not define
struct NtJobExtendedLimits {
    int64_t PerProcessUserTimeLimit;
    int64_t PerJobUserTimeLimit;
    uint32_t LimitFlags;
    uint64_t MinimumWorkingSetSize;
    uint64_t MaximumWorkingSetSize;
    uint32_t ActiveProcessLimit;
    uint64_t Affinity;
    uint32_t PriorityClass;
    uint32_t SchedulingClass;
    uint64_t IoCounters[6];
    uint64_t ProcessMemoryLimit;
    uint64_t JobMemoryLimit;
    uint64_t PeakProcessMemoryUsed;
    uint64_t PeakJobMemoryUsed;
};
_Static_assert(sizeof(struct NtJobExtendedLimits) == 144, "x86-64 layout");
#define kNtJobObjectLimitKillOnJobClose 0x2000

static void llamafile_job_init(void) {
    int64_t kernel32 = GetModuleHandle("kernel32.dll");
    if (!kernel32)
        return;
    *(void **)&g_job.create = GetProcAddress(kernel32, "CreateJobObjectW");
    *(void **)&g_job.assign = GetProcAddress(kernel32, "AssignProcessToJobObject");
    *(void **)&g_job.terminate = GetProcAddress(kernel32, "TerminateJobObject");
    *(void **)&g_job.set_info = GetProcAddress(kernel32, "SetInformationJobObject");
}

// Cosmopolitan's pids are its own numbers on Windows, so the Windows process
// id comes from the libc's entry for the child. When posix_spawn() returns,
// the execve() of its vfork() child has put the process in hProcess2, and
// hProcess still holds an event, until the libc's process thread moves the
// process into hProcess; it does so under the same lock.
static uint32_t llamafile_job_winpid(int pid) {
    uint32_t winpid = 0;
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    __proc_lock();
    for (struct Dll *e = dll_first(__proc.list); e; e = dll_next(__proc.list, e)) {
        struct Proc *pr = PROC_CONTAINER(e);
        if (pr->pid == pid) {
            winpid = GetProcessId(pr->hProcess2 ? pr->hProcess2 : pr->hProcess);
            break;
        }
    }
    __proc_unlock();
    pthread_sigmask(SIG_SETMASK, &old, 0);
    return winpid;
}
#endif

intptr_t llamafile_job_attach(int pid) {
#ifdef __x86_64__
    if (!IsWindows() || pid <= 0 || pid == getpid())
        return 0;
    pthread_once(&g_job.once, llamafile_job_init);
    if (!g_job.create || !g_job.assign || !g_job.terminate)
        return 0;
    uint32_t winpid = llamafile_job_winpid(pid);
    if (!winpid)
        return 0;
    int64_t job = g_job.create(0, 0);
    if (!job)
        return 0;
    // Windows ends what is still in the job when its last handle closes, at
    // the latest when this process exits
    if (g_job.set_info) {
        struct NtJobExtendedLimits limits = {.LimitFlags = kNtJobObjectLimitKillOnJobClose};
        g_job.set_info(job, kNtJobObjectExtendedLimitInformation, &limits, sizeof(limits));
    }
    // the id is still the child's: Cosmopolitan holds its handle until it is
    // waited for, and NT does not reuse the id of a process with open handles
    int64_t process = OpenProcess(kNtProcessSetQuota | kNtProcessTerminate, false, winpid);
    bool ok = process && g_job.assign(job, process);
    if (process)
        CloseHandle(process);
    if (ok)
        return job;
    CloseHandle(job);
#else
    (void)pid;
#endif
    return 0;
}

void llamafile_job_kill(intptr_t job) {
#ifdef __x86_64__
    // 9 is the exit code Cosmopolitan's kill(SIGKILL) gives a process on
    // Windows, so the child's wait status reads the same
    if (job)
        g_job.terminate(job, 9);
#else
    (void)job;
#endif
}

void llamafile_job_close(intptr_t job) {
#ifdef __x86_64__
    if (job)
        CloseHandle(job);
#else
    (void)job;
#endif
}
