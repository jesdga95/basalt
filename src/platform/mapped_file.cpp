// src/platform/mapped_file.cpp - see include/basalt/platform/mapped_file.hpp.
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include "basalt/platform/file.hpp"

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <io.h>  // _get_osfhandle
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace basalt::platform {

std::optional<MappedFile> MappedFile::open_ro(const std::string& path, std::string* err, const MapOptions& opt) {
    struct Close {
        int fd;
        ~Close() { close_fd(fd); }
    } file{open_fd_utf8(path)};
    if (file.fd < 0) {
        if (err) *err = "cannot open " + path;
        return std::nullopt;
    }
    return open_ro_fd(file.fd, path, err, opt);
}

#if defined(_WIN32)
// --------------------------------------------------------------------------------------------- Windows

std::optional<MappedFile> MappedFile::open_ro_fd(int fd, const std::string& path, std::string* err,
                                                  const MapOptions& opt) {
    auto fail = [&](const std::string& why) -> std::optional<MappedFile> {
        if (err) *err = why + " " + path;
        return std::nullopt;
    };
    if (fd < 0) return fail("cannot map");
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li) || li.QuadPart < 0) return fail("cannot stat");
    const uint64_t fsize = (uint64_t) li.QuadPart;
    if (opt.offset > fsize || (opt.bytes != 0 && opt.bytes > fsize - opt.offset))
        return fail("cannot map a range past the end of");
    const uint64_t len = opt.bytes != 0 ? opt.bytes : fsize - opt.offset;
    if (len == 0) return fail("cannot map an empty range of");
    // MapViewOfFile takes only allocation-granularity offsets, so the file is mapped whole and the pointer moved by
    // the offset. That is address space only: the pages arrive as they are touched. The view keeps the section and
    // the file alive after the caller closes its descriptor.
    HANDLE mapping = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) return fail("cannot map");
    uint8_t* raw = (uint8_t*) MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);
    if (raw == nullptr) return fail("cannot map");
    MappedFile m;
    m.region_ = raw;
    m.region_bytes_ = fsize;
    m.data_ = raw + opt.offset;
    m.size_ = len;
    m.file_size_ = fsize;
    return m;
}

void MappedFile::reset() {
    if (region_ != nullptr) UnmapViewOfFile(region_);   // from its real start, which precedes data_ by the offset
    data_ = nullptr;
    size_ = file_size_ = region_bytes_ = 0;
    region_ = nullptr;
}

void MappedFile::prefetch(uint64_t, uint64_t) const {}   // no per-range read-ahead here; see platform::advise_willneed

uint64_t MappedFile::release(uint64_t, uint64_t) const { return 0; }   // nothing is dropped, so nothing is reported

LockResult lock_view(void* p, uint64_t bytes, const LockProgress& progress) {
    // Locked pages count against the process working-set minimum, which lock_resident raises first. A view of a file
    // mapping can still refuse the lock; the caller then touches the pages to get them resident.
    return lock_resident(p, bytes, progress);
}

#else
// --------------------------------------------------------------------------------------------- Linux

std::optional<MappedFile> MappedFile::open_ro_fd(int fd, const std::string& path, std::string* err,
                                                  const MapOptions& opt) {
    auto fail = [&](const std::string& why) -> std::optional<MappedFile> {
        if (err) *err = why + " " + path;
        return std::nullopt;
    };
    if (fd < 0) return fail("cannot map");
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 0) return fail("cannot stat");
    const uint64_t fsize = (uint64_t) st.st_size;
    if (opt.offset > fsize || (opt.bytes != 0 && opt.bytes > fsize - opt.offset))
        return fail("cannot map a range past the end of");
    const uint64_t len = opt.bytes != 0 ? opt.bytes : fsize - opt.offset;
    if (len == 0) return fail("cannot map an empty range of");
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) return fail("cannot determine page size for");
    const uint64_t page = (uint64_t) ps;
    const uint64_t map_off = opt.offset - (opt.offset % page);
    const uint64_t delta = opt.offset - map_off;
    if (len > UINT64_MAX - delta || (uint64_t) (size_t) (len + delta) != len + delta)
        return fail("cannot map an oversized range of");
    const uint64_t map_len = len + delta;
    void* p = mmap(nullptr, (size_t) map_len, PROT_READ, opt.shared ? MAP_SHARED : MAP_PRIVATE, fd, (off_t) map_off);
    if (p == MAP_FAILED) return fail("cannot map");
    MappedFile m;
    m.region_ = p;
    m.region_bytes_ = map_len;
    m.data_ = (const uint8_t*) p + delta;
    m.size_ = len;
    m.file_size_ = fsize;
    return m;
}

void MappedFile::reset() {
    if (region_ != nullptr) munmap(region_, (size_t) region_bytes_);
    data_ = nullptr;
    size_ = file_size_ = region_bytes_ = 0;
    region_ = nullptr;
}

void MappedFile::prefetch(uint64_t off, uint64_t len) const {
    if (data_ == nullptr || region_ == nullptr || len == 0 || off >= size_) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) return;
    const uint64_t page = (uint64_t) ps;
    const uint64_t clamped = len > size_ - off ? size_ - off : len;
    const uint64_t delta = (uint64_t) (data_ - (const uint8_t*) region_);
    const uint64_t r_lo = delta + off;
    const uint64_t r_hi = r_lo + clamped;
    const uint64_t start = r_lo - (r_lo % page);
    (void) madvise((uint8_t*) region_ + start, (size_t) (r_hi - start), MADV_WILLNEED);
}

// Only the pages wholly inside the range: a page shared with a neighbour the CPU may still read stays. MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when they are needed again. Dropping them from the cache too
// (POSIX_FADV_DONTNEED) would make every release a re-read from the disk.
uint64_t MappedFile::release(uint64_t off, uint64_t len) const {
    if (data_ == nullptr || region_ == nullptr || len == 0 || off >= size_) return 0;
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) return 0;
    const uint64_t page = (uint64_t) ps;
    const uint64_t clamped = len > size_ - off ? size_ - off : len;
    const uint64_t delta = (uint64_t) (data_ - (const uint8_t*) region_);
    const uint64_t r_lo = delta + off;
    const uint64_t r_hi = r_lo + clamped;
    const uint64_t rem = r_lo % page;
    const uint64_t start = rem == 0 ? r_lo : (r_lo > UINT64_MAX - (page - rem) ? UINT64_MAX : r_lo + (page - rem));
    const uint64_t end = r_hi - (r_hi % page);
    if (end <= start) return 0;
    if (madvise((uint8_t*) region_ + start, (size_t) (end - start), MADV_DONTNEED) != 0) return 0;
    return end - start;
}

LockResult lock_view(void* p, uint64_t bytes, const LockProgress& progress) {
    if (p != nullptr && bytes != 0) {
        const long ps = sysconf(_SC_PAGE_SIZE);
        if (ps > 0) {
            const uintptr_t page = (uintptr_t) ps;
            const uintptr_t base = (uintptr_t) p & ~(page - 1);
            const uint64_t pad = (uint64_t) ((uintptr_t) p - base);
            if (bytes <= UINT64_MAX - pad) (void) madvise((void*) base, (size_t) (bytes + pad), MADV_WILLNEED);
        }
    }
    return lock_resident(p, bytes, progress);
}

#endif

}  // namespace basalt::platform
