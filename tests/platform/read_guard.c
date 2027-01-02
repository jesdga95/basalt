// tests/program/read_guard.c - an LD_PRELOAD shim that ends the process when it reads a byte of one file outside the
// ranges it may read. READ_GUARD_FILE names the file; READ_GUARD_RANGES lists the allowed byte ranges as
// "begin-end,begin-end" (end exclusive). pread, pread64 and read (from the descriptor's offset) are checked as they return;
// a mapping of the file keeps every page outside the ranges unreadable, and a touch of one ends the process from its fault.
// A violation prints "read_guard: ..." on stderr and exits with code 86. With READ_GUARD_TALLY set, the exit prints the
// bytes read in each range, one "read_guard tally: begin-end bytes" line a range.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define MAX_RANGES 256
static uint64_t g_lo[MAX_RANGES], g_hi[MAX_RANGES], g_read[MAX_RANGES];
static int g_n = -1;
static dev_t g_dev;
static ino_t g_ino;

static void load(void) {
    if (g_n >= 0) return;
    g_n = 0;
    const char* file = getenv("READ_GUARD_FILE");
    const char* ranges = getenv("READ_GUARD_RANGES");
    struct stat st;
    if (!file || !ranges || stat(file, &st) != 0) return;
    g_dev = st.st_dev;
    g_ino = st.st_ino;
    const char* p = ranges;
    while (*p && g_n < MAX_RANGES) {
        char* end = NULL;
        g_lo[g_n] = strtoull(p, &end, 10);
        if (*end != '-') break;
        g_hi[g_n] = strtoull(end + 1, &end, 10);
        ++g_n;
        if (*end != ',') break;
        p = end + 1;
    }
}

static int guarded(int fd) {
    load();
    struct stat st;
    return g_n > 0 && fstat(fd, &st) == 0 && st.st_dev == g_dev && st.st_ino == g_ino;
}

static void check(int fd, uint64_t off, uint64_t n, const char* how) {
    if (n == 0 || !guarded(fd)) return;
    uint64_t at = off;
    while (at < off + n) {
        int hit = 0;
        for (int i = 0; i < g_n; ++i)
            if (at >= g_lo[i] && at < g_hi[i]) {
                const uint64_t end = g_hi[i] < off + n ? g_hi[i] : off + n;
                g_read[i] += end - at;
                at = g_hi[i];
                hit = 1;
                break;
            }
        if (!hit) {
            fprintf(stderr, "read_guard: %s of %llu bytes at %llu reads byte %llu, outside the allowed ranges\n", how,
                    (unsigned long long) n, (unsigned long long) off, (unsigned long long) at);
            _exit(86);
        }
    }
}

__attribute__((destructor)) static void tally(void) {
    if (!getenv("READ_GUARD_TALLY")) return;
    for (int i = 0; i < g_n; ++i)
        fprintf(stderr, "read_guard tally: %llu-%llu %llu\n", (unsigned long long) g_lo[i], (unsigned long long) g_hi[i],
                (unsigned long long) g_read[i]);
}

ssize_t pread64(int fd, void* buf, size_t n, off_t off) {
    static ssize_t (*real)(int, void*, size_t, off_t) = NULL;
    if (!real) real = (ssize_t (*)(int, void*, size_t, off_t)) dlsym(RTLD_NEXT, "pread64");
    const ssize_t r = real(fd, buf, n, off);
    if (r > 0) check(fd, (uint64_t) off, (uint64_t) r, "pread");
    return r;
}

ssize_t pread(int fd, void* buf, size_t n, off_t off) { return pread64(fd, buf, n, off); }

ssize_t read(int fd, void* buf, size_t n) {
    static ssize_t (*real)(int, void*, size_t) = NULL;
    if (!real) real = (ssize_t (*)(int, void*, size_t)) dlsym(RTLD_NEXT, "read");
    const off_t at = guarded(fd) ? lseek(fd, 0, SEEK_CUR) : -1;
    const ssize_t r = real(fd, buf, n);
    if (r > 0 && at >= 0) check(fd, (uint64_t) at, (uint64_t) r, "read");
    return r;
}

// the guarded file's mappings: where each starts in memory and in the file
#define MAX_MAPS 64
static uintptr_t g_map_at[MAX_MAPS], g_map_len[MAX_MAPS];
static uint64_t g_map_off[MAX_MAPS];
static int g_maps = 0;

static void on_fault(int sig, siginfo_t* si, void* uc) {
    (void) uc;
    const uintptr_t a = (uintptr_t) si->si_addr;
    for (int i = 0; i < g_maps; ++i)
        if (a >= g_map_at[i] && a < g_map_at[i] + g_map_len[i]) {
            char b[160];
            const int n = snprintf(b, sizeof b, "read_guard: a mapping touches byte %llu, outside the allowed ranges\n",
                                   (unsigned long long) (g_map_off[i] + (a - g_map_at[i])));
            if (n > 0 && write(2, b, (size_t) n) < 0) _exit(86);
            _exit(86);
        }
    signal(sig, SIG_DFL);   // not the guard's: the default action
    raise(sig);
}

static int allowed_page(uint64_t lo, uint64_t hi) {
    for (int i = 0; i < g_n; ++i)
        if (lo < g_hi[i] && g_lo[i] < hi) return 1;
    return 0;
}

void* mmap64(void* addr, size_t n, int prot, int flags, int fd, off_t off) {
    static void* (*real)(void*, size_t, int, int, int, off_t) = NULL;
    if (!real) real = (void* (*)(void*, size_t, int, int, int, off_t)) dlsym(RTLD_NEXT, "mmap64");
    void* p = real(addr, n, prot, flags, fd, off);
    if (p == MAP_FAILED || fd < 0 || !guarded(fd) || g_maps >= MAX_MAPS) return p;
    if (g_maps == 0) {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_sigaction = on_fault;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, NULL);
        sigaction(SIGBUS, &sa, NULL);
    }
    g_map_at[g_maps] = (uintptr_t) p;
    g_map_len[g_maps] = n;
    g_map_off[g_maps] = (uint64_t) off;
    ++g_maps;
    const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    for (uint64_t at = 0; at < n; at += page)
        if (!allowed_page((uint64_t) off + at, (uint64_t) off + at + page)) {
            uint64_t end = at;   // the run of pages with no allowed byte
            while (end < n && !allowed_page((uint64_t) off + end, (uint64_t) off + end + page)) end += page;
            mprotect((char*) p + at, (size_t) (end > n ? n - at : end - at), PROT_NONE);
            at = end - page;
        }
    return p;
}

void* mmap(void* addr, size_t n, int prot, int flags, int fd, off_t off) { return mmap64(addr, n, prot, flags, fd, off); }
