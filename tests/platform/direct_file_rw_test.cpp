// tests/platform/direct_file_rw_test.cpp - tests DirectFile::create_rw, write_all, read_all, and mixed async reads.
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace {
int failures = 0;

#if defined(_WIN32)
std::wstring to_wide_path(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), w.data(), n);
    return w;
}
#endif

void check(bool ok, const char* what) {
    std::printf("direct_file_rw %-52s -> %s\n", what, ok ? "ok" : "FAILED");
    failures |= !ok;
}

void fill_page(uint8_t* p, uint32_t page, uint64_t seed) {
    for (uint32_t i = 0; i < page; i += 4) {
        const uint32_t v = (uint32_t) (seed * 2654435761ull + i);
        std::memcpy(p + i, &v, 4);
    }
}

bool verify_page(const uint8_t* p, uint32_t page, uint64_t seed) {
    for (uint32_t i = 0; i < page; i += 4) {
        const uint32_t want = (uint32_t) (seed * 2654435761ull + i);
        uint32_t got = 0;
        std::memcpy(&got, p + i, 4);
        if (got != want) return false;
    }
    return true;
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    explicit AlignedBuf(size_t bytes) : ptr(static_cast<uint8_t*>(basalt::platform::DirectFile::alloc_aligned(bytes))) {}
    ~AlignedBuf() { basalt::platform::DirectFile::free_aligned(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};
}  // namespace

int main() {
    using basalt::platform::Completion;
    using basalt::platform::DirectFile;
    using basalt::platform::process_id;
    using basalt::platform::remove_file;
    using basalt::platform::temp_dir;

    const uint32_t page = DirectFile::alignment();
    const std::string path = temp_dir() + "/basalt-direct-rw-test-" + std::to_string((long long) process_id()) + ".bin";
    remove_file(path);

    constexpr size_t kLowPages = 16;
    constexpr size_t kHighPages = 8;
    constexpr uint64_t kHighBasePage = 16384;   // 64 MiB sparse offset
    const size_t total_pages = kLowPages + kHighPages;
    AlignedBuf wbuf(total_pages * page);
    AlignedBuf rbuf(total_pages * page);
    check(wbuf.ptr != nullptr && rbuf.ptr != nullptr, "aligned buffers allocated");
    if (wbuf.ptr == nullptr || rbuf.ptr == nullptr) return 1;

    DirectFile f;
    std::string err;

    // Closed-file rejections.
    check(!f.write_all(0, wbuf.ptr, page, err) && !err.empty(), "write_all rejected when closed");
    err.clear();
    check(!f.read_all(0, rbuf.ptr, page, err) && !err.empty(), "read_all rejected when closed");

    err.clear();
    check(f.create_rw(path, err, 4), "create_rw opens read-write file");
    check(f.is_open() && f.size() == 0, "new file starts empty");

    // 1. Contiguous multi-page write_all + read_all round-trip.
    for (size_t i = 0; i < kLowPages; ++i) fill_page(wbuf.ptr + i * page, page, 100 + i);
    check(f.write_all(0, wbuf.ptr, kLowPages * page, err), "contiguous write_all");
    check(f.size() == (uint64_t) kLowPages * page, "size tracks contiguous write");

    std::memset(rbuf.ptr, 0, kLowPages * page);
    check(f.read_all(0, rbuf.ptr, kLowPages * page, err), "contiguous read_all");
    bool low_ok = true;
    for (size_t i = 0; i < kLowPages; ++i) low_ok &= verify_page(rbuf.ptr + i * page, page, 100 + i);
    check(low_ok, "contiguous read_all data matches");

    // 2. Sparse high-offset write_all + read_all + mixed parallel async submit/wait.
    const uint64_t high_off = kHighBasePage * page;
    for (size_t i = 0; i < kHighPages; ++i) fill_page(wbuf.ptr + (kLowPages + i) * page, page, 1000 + i);
    check(f.write_all(high_off, wbuf.ptr + kLowPages * page, kHighPages * page, err), "sparse high-offset write_all");
    check(f.size() == high_off + (uint64_t) kHighPages * page, "size tracks high-offset write");

    std::memset(rbuf.ptr, 0, total_pages * page);
    check(f.read_all(high_off, rbuf.ptr + kLowPages * page, kHighPages * page, err), "sparse high-offset read_all");
    bool high_ok = true;
    for (size_t i = 0; i < kHighPages; ++i) high_ok &= verify_page(rbuf.ptr + (kLowPages + i) * page, page, 1000 + i);
    check(high_ok, "sparse high-offset read_all data matches");

    // Confirm synchronous read_all/write_all left zero spurious packets on the async completion queue.
    Completion extra{};
    check(f.wait(&extra, 1, 0) == 0, "no spurious completion from synchronous R/W");

    std::memset(rbuf.ptr, 0, total_pages * page);
    for (size_t i = 0; i < total_pages; ++i) {
        const uint64_t off = i < kLowPages ? (uint64_t) i * page : high_off + (uint64_t) (i - kLowPages) * page;
        if (!f.submit(off, rbuf.ptr + i * page, page, (uint64_t) i, err)) {
            check(false, "async submit across low+high pages");
            break;
        }
    }
    std::vector<bool> seen(total_pages, false);
    size_t got = 0;
    bool async_ok = true;
    while (got < total_pages) {
        Completion batch[8];
        const int n = f.wait(batch, 8, 5000);
        if (n <= 0) { async_ok = false; break; }
        for (int j = 0; j < n; ++j) {
            const Completion& c = batch[j];
            if (c.tag >= total_pages || seen[c.tag] || !c.ok || c.bytes != page) {
                async_ok = false;
                continue;
            }
            seen[c.tag] = true;
            ++got;
        }
    }
    for (size_t i = 0; i < total_pages; ++i) {
        const uint64_t seed = i < kLowPages ? 100 + i : 1000 + (i - kLowPages);
        async_ok &= seen[i] && verify_page(rbuf.ptr + i * page, page, seed);
    }
    check(async_ok, "parallel async reads match across low+high offsets");

    // A thread that has waited and now runs without blocking must not keep another thread's completions from it.
    std::atomic<int> second{-1};
    std::thread waiter([&] {
        std::string werr;
        Completion c{};
        const bool ok = f.submit(0, rbuf.ptr, page, 1, werr) && f.wait(&c, 1, 2000) == 1 && c.ok && c.tag == 1;
        second.store(ok ? 1 : 0, std::memory_order_release);
    });
    while (second.load(std::memory_order_acquire) < 0) basalt::platform::cpu_relax();
    waiter.join();
    check(second.load() == 1, "a wait completes while an earlier waiter spins");

    // 3. Overwrite existing pages with write_all, verify via both async submit/wait and sync read_all.
    for (size_t i = 2; i < 6; ++i) fill_page(wbuf.ptr + i * page, page, 5000 + i);
    check(f.write_all(2ull * page, wbuf.ptr + 2 * page, 4ull * page, err), "overwrite pages 2..5");
    std::memset(rbuf.ptr, 0, 4 * page);
    for (size_t i = 0; i < 4; ++i)
        check(f.submit((2ull + i) * page, rbuf.ptr + i * page, page, i, err), "submit overwritten page");
    bool ov_async_ok = true;
    for (size_t rec = 0; rec < 4;) {
        Completion c[4];
        const int n = f.wait(c, 4, 5000);
        if (n <= 0) { ov_async_ok = false; break; }
        for (int j = 0; j < n; ++j) {
            ov_async_ok &= c[j].ok && c[j].bytes == page && c[j].tag < 4 &&
                           verify_page(rbuf.ptr + c[j].tag * page, page, 5000 + 2 + c[j].tag);
            ++rec;
        }
    }
    check(ov_async_ok, "async reads see overwritten pages");
    std::memset(rbuf.ptr, 0, 4 * page);
    check(f.read_all(2ull * page, rbuf.ptr, 4ull * page, err), "sync read_all overwritten pages");
    bool ov_sync_ok = true;
    for (size_t i = 0; i < 4; ++i) ov_sync_ok &= verify_page(rbuf.ptr + i * page, page, 5000 + 2 + i);
    check(ov_sync_ok, "sync read_all data matches overwritten pages");

    // 4. Alignment and EOF / short-read rejection cases.
    check(!f.write_all(1, wbuf.ptr, page, err), "unaligned offset write_all rejected");
    check(!f.write_all(0, wbuf.ptr, page - 1, err), "unaligned length write_all rejected");
    check(!f.write_all(0, wbuf.ptr + 1, page, err), "unaligned buffer write_all rejected");
    check(!f.write_all(0, wbuf.ptr, 0, err), "zero-length write_all rejected");
    check(!f.read_all(1, rbuf.ptr, page, err), "unaligned offset read_all rejected");
    check(!f.read_all(0, rbuf.ptr, page - 1, err), "unaligned length read_all rejected");
    check(!f.read_all(0, rbuf.ptr + 1, page, err), "unaligned buffer read_all rejected");
    check(!f.read_all(0, rbuf.ptr, 0, err), "zero-length read_all rejected");

    const uint64_t end_off = f.size();
    check(!f.read_all(end_off, rbuf.ptr, page, err), "read_all past EOF fails");
    check(!f.read_all(end_off - page, rbuf.ptr, 2ull * page, err), "read_all crossing EOF fails (short read)");
    check(f.submit(end_off + page, rbuf.ptr, page, 777, err), "submit past EOF queues");
    Completion eof_c{};
    check(f.wait(&eof_c, 1, 5000) == 1 && eof_c.tag == 777 && eof_c.bytes == 0,
          "submit past EOF reports zero bytes transferred");

    f.close();

    // 5. Reopen read-only via open(), verify write_all is rejected and written bytes persist.
    check(f.open(path, err, 2), "reopen read-only");
    check(!f.write_all(0, wbuf.ptr, page, err), "write_all rejected on read-only open");
    std::memset(rbuf.ptr, 0, total_pages * page);
    check(f.read_all(0, rbuf.ptr, kLowPages * page, err) &&
              f.read_all(high_off, rbuf.ptr + kLowPages * page, kHighPages * page, err),
          "read_all after read-only reopen");
    bool persist_ok = true;
    for (size_t i = 0; i < kLowPages; ++i)
        persist_ok &= verify_page(rbuf.ptr + i * page, page, (i >= 2 && i < 6 ? 5000 : 100) + i);
    for (size_t i = 0; i < kHighPages; ++i)
        persist_ok &= verify_page(rbuf.ptr + (kLowPages + i) * page, page, 1000 + i);
    check(persist_ok, "persisted contents match after reopen");
    f.close();

    // 6. Exclusive create: a collision fails and leaves the existing file alone; the created file is removed by
    // the OS when the last handle closes (Windows: FILE_FLAG_DELETE_ON_CLOSE, Linux: unlink at open).
    const std::string ex_path = temp_dir() + "/basalt-direct-rw-exclusive-" + std::to_string((long long) process_id()) + ".bin";
    remove_file(ex_path);
    DirectFile pre;
    check(pre.create_rw(ex_path, err, 2), "pre-create the collision target");
    fill_page(wbuf.ptr, page, 42);
    check(pre.write_all(0, wbuf.ptr, page, err), "write a sentinel page into the target");
    pre.close();
    DirectFile ex;
    err.clear();
    check(!ex.create_rw_exclusive(ex_path, err, 2) && !err.empty(), "exclusive create fails on a collision");
    DirectFile ro;
    check(ro.open(ex_path, err, 2), "the colliding file survives the failed exclusive create");
    std::memset(rbuf.ptr, 0, page);
    check(ro.read_all(0, rbuf.ptr, page, err) && verify_page(rbuf.ptr, page, 42), "its contents are untouched");
    ro.close();
    // The collision target was made by a plain create_rw, which carries no DELETE_ON_CLOSE: it stays until the
    // test removes it.  Clear the path, then a fresh exclusive create must succeed and the OS must remove it.
    check(remove_file(ex_path), "the collision target is removed");
    check(ex.create_rw_exclusive(ex_path, err, 2), "exclusive create succeeds on a free path");
    check(ex.write_all(0, wbuf.ptr, page, err), "write a page into the exclusive file");
    ex.close();
    bool gone = false;
    for (int i = 0; i < 50 && !gone; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        DirectFile probe;
        gone = !probe.open(ex_path, err, 1);
    }
    check(gone, "the exclusive file is gone after the last handle closes");
    remove_file(ex_path);

    // 7. Sparseness: after a high-offset write the allocated space must stay far below the logical size.
    const std::string sp_path = temp_dir() + "/basalt-direct-rw-sparse-" + std::to_string((long long) process_id()) + ".bin";
    remove_file(sp_path);
    DirectFile sp;
    check(sp.create_rw(sp_path, err, 2), "create the sparse test file");
    const uint64_t sp_off = 65536ull * page;   // 256 MiB logical offset
    check(sp.write_all(sp_off, wbuf.ptr, page, err), "single-page write at a 256 MiB offset");
    sp.close();
#if defined(_WIN32)
    {
        DWORD hi = 0;
        SetLastError(NO_ERROR);
        const DWORD lo = GetCompressedFileSizeW(to_wide_path(sp_path).c_str(), &hi);
        const DWORD e = GetLastError();
        const bool ok = !(lo == INVALID_FILE_SIZE && e != NO_ERROR);
        const uint64_t allocated = ok ? (((uint64_t) hi << 32) | (uint64_t) lo) : 0;
        check(ok && allocated < sp_off / 2, "allocated space after a high-offset write stays far below the logical size");
    }
#else
    {
        struct stat st;
        check(stat(sp_path.c_str(), &st) == 0 && (uint64_t) st.st_blocks * 512ull < sp_off / 2,
              "allocated space after a high-offset write stays far below the logical size");
    }
#endif
    remove_file(sp_path);

    // 8. Truncate on an open exclusive handle forces a short async read on the truncated page.
    const std::string tr_path = temp_dir() + "/basalt-direct-rw-trunc-" + std::to_string((long long) process_id()) + ".bin";
    remove_file(tr_path);
    DirectFile tr;
    check(tr.create_rw_exclusive(tr_path, err, 2), "create exclusive file for truncate test");
    fill_page(wbuf.ptr, page, 7);
    check(tr.write_all(0, wbuf.ptr, page, err) && tr.write_all(page, wbuf.ptr, page, err), "write two pages");
    check(tr.truncate(page, err) && tr.size() == page, "truncate open exclusive handle to one page");
    std::memset(rbuf.ptr, 0, page);
    check(tr.submit(page, rbuf.ptr, (uint32_t) page, 99, err), "submit read past truncated EOF");
    Completion tc{};
    check(tr.wait(&tc, 1, 5000) == 1 && tc.tag == 99 && tc.bytes == 0, "truncated page returns 0-byte EOF completion");
    tr.close();

    check(remove_file(path), "cleanup temp file");
    std::printf("direct_file_rw: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
