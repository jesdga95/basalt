// tests/platform/around_cache_test.cpp - open_fd_around_cache and pread_all: any offset and size, on a descriptor that reads whole
// pages only (Windows), and the reads of RegionReads where the platform has them.
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/region_reads.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace platform = basalt::platform;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("around_cache %-60s -> %s\n", what, ok ? "ok" : "FAILED");
    failures += !ok;
}
}  // namespace

int main() {
    const std::string path = "around_cache_test.bin";
    std::mt19937_64 rng(5);
    std::vector<uint8_t> want((5u << 20) + 1234);   // it does not end at a page
    for (uint8_t& b : want) b = (uint8_t) rng();
    std::FILE* f = platform::open_file_utf8(path, "wb");
    const bool written = f && std::fwrite(want.data(), 1, want.size(), f) == want.size();
    if (f) std::fclose(f);
    if (!written) { std::printf("cannot write %s\n", path.c_str()); return 1; }

    const int fd = platform::open_fd_around_cache(path);
    check(fd >= 0, "opens");
    std::vector<uint8_t> got(want.size() + 1);
    bool same = true;
    const uint64_t sizes[] = {1, 7, 512, 4095, 4096, 4097, 70001, 3u << 20};
    for (int i = 0; i < 400 && same; ++i) {
        const uint64_t n = sizes[rng() % 8], off = rng() % (want.size() - n + 1);
        same = platform::pread_all(fd, got.data() + i % 3 % 2, n, off) && std::memcmp(got.data() + i % 3 % 2, want.data() + off, n) == 0;
    }
    check(same, "reads of any offset and size");
    check(platform::pread_all(fd, got.data(), want.size(), 0) && std::memcmp(got.data(), want.data(), want.size()) == 0, "the whole file");
    check(platform::pread_all(fd, got.data(), 34, want.size() - 34) && std::memcmp(got.data(), want.data() + want.size() - 34, 34) == 0, "its last bytes");
    check(!platform::pread_all(fd, got.data(), 35, want.size() - 34), "a read past the end fails");
    check(!platform::pread_all(fd, got.data(), 1, want.size() + 9000), "a read beyond the end fails");
    platform::close_fd(fd);

    if constexpr (platform::kRegionReads) {
        constexpr uint32_t region = 4u << 20;
        auto* p = (uint8_t*) platform::DirectFile::alloc_aligned(region);
        std::string err;
        {
            platform::RegionReads reads;
            const bool open = p && reads.open(path, p, region, 16, err);
            check(open, open ? "an I/O ring opens on a region" : err.c_str());
            bool ok = open;
            for (int round = 0; round < 50 && ok; ++round) {
                uint64_t at[8];
                for (uint32_t i = 0; i < 8; ++i) {
                    at[i] = rng() % ((want.size() - (1u << 18)) / 512) * 512;
                    ok = ok && reads.add(at[i], i * (1u << 18), 1u << 18, i);
                }
                ok = ok && reads.start();
                platform::RegionReads::Done done[8];
                uint32_t seen = 0;
                while (ok && seen != 0xff) {
                    const int n = reads.take(done, 8, true);
                    ok = n > 0;
                    for (int i = 0; i < n; ++i) {
                        ok = ok && done[i].bytes == 1u << 18 && std::memcmp(p + done[i].tag * (1u << 18), want.data() + at[done[i].tag], 1u << 18) == 0;
                        seen |= 1u << done[i].tag;
                    }
                }
            }
            check(ok, "400 reads land whole, each under its own tag");
            platform::RegionReads::Done done;
            check(open && reads.add((want.size() + 9000) / 512 * 512, 0, 4096, 3) && reads.start() && reads.take(&done, 1, true) == 1 && done.tag == 3 && done.bytes == 0,
                  "a read beyond the end reports no bytes");
            check(open && reads.take(&done, 1, true) == 0, "nothing in flight: the wait returns");
            for (int i = 0; open && i < 4; ++i) (void) reads.add(0, 0, 1u << 20, 0);
            (void) (open && reads.start());   // the destructor waits for these
        }
        platform::DirectFile::free_aligned(p);
    }
    std::remove(path.c_str());
    std::printf("around_cache_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
