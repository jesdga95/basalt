// Exercise the arena contract without a GPU or a driver.
#include "basalt/core/buffer_arena.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("buffer_arena_test failed: %s\n", what);
        std::exit(1);
    }
}

struct Storage {
    struct Error : std::runtime_error {
        Error(const char* message, int) : std::runtime_error(message) {}
    };

    // The overflow fixture only reserves offsets, so its backing store can stay small.
    std::array<unsigned char, 264> data{};
    static inline int live = 0, transfers = 0, syncs = 0;

    explicit Storage(uint64_t, bool fail = false) {
        if (fail) throw Error("allocation failed", 1);
        ++live;
    }
    ~Storage() { --live; }
    void upload(uint64_t offset, const void* src, uint64_t bytes) {
        check(offset <= data.size() && bytes <= data.size() - offset, "storage write bounds");
        ++transfers;
        std::memcpy(data.data() + offset, src, bytes);
    }
    void download(uint64_t offset, void* dst, uint64_t bytes) {
        check(offset <= data.size() && bytes <= data.size() - offset, "storage read bounds");
        ++transfers;
        std::memcpy(dst, data.data() + offset, bytes);
    }
    void synchronize() { ++syncs; }
};

using Arena = basalt::core::BufferArena<Storage>;

template <class F> void rejects(F f, const char* what) {
    try {
        f();
    } catch (const Storage::Error&) {
        return;
    }
    check(false, what);
}
}  // namespace

int main() {
    rejects([] { Arena a(0); }, "zero capacity");
    rejects([] { Arena a(8, true); }, "backend allocation failure");
    {
        Arena a(264), other(264);
        check(a.capacity() == 264 && a.used() == 0 && Storage::live == 2, "initial state");
        auto first = a.allocate(3);
        check(first.offset() == 0 && first.size() == 3, "first slice");
        check(a.allocate(0).size() == 0 && a.used() == 3, "empty slice");
        rejects([&] { (void) a.allocate(1, 0); }, "zero alignment");
        rejects([&] { (void) a.allocate(1, 3); }, "invalid alignment");
        rejects([&] { (void) a.allocate(9); }, "alignment padding exceeds capacity");
        check(a.used() == 3 && a.peak() == 3, "failed allocations leave cursor unchanged");
        auto last = a.allocate(8);
        check(last.offset() == 256 && a.used() == 264 && a.peak() == 264, "exact fit");
        rejects([&] { (void) a.allocate(1, 1); }, "exhausted arena");

        unsigned char src[] = {1, 2, 3}, dst[8]{};
        a.upload(first, src, 3);
        a.upload(a.slice(last, 5, 3), src, 3);
        rejects([&] { (void) a.slice(last, 6, 3); }, "subslice past end");
        rejects([&] { (void) other.slice(last, 0, 1); }, "foreign subslice");
        a.synchronize();
        a.download(last, dst, sizeof(dst));
        check(dst[0] == 0 && std::memcmp(dst + 5, src, 3) == 0, "slice and transfer offsets");
        a.download(first, dst, 2, 1);
        check(dst[0] == 2 && dst[1] == 3 && Storage::syncs == 1, "readback and synchronization");
        rejects([&] { a.upload(first, src, 3, 1); }, "write past slice");
        rejects([&] { a.download(last, dst, 1, UINT64_MAX); }, "wrapped offset");
        rejects([&] { a.upload(last, src, UINT64_MAX, 1); }, "wrapped length");
        rejects([&] { other.download(first, dst, 1); }, "foreign slice");
        rejects([&] { a.upload(first, nullptr, 1); }, "null source");
        rejects([&] { a.download(first, nullptr, 1); }, "null destination");
        a.upload(first, nullptr, 0, first.size());
        a.download(last, nullptr, 0, last.size());
        check(Storage::transfers == 4, "invalid copies reached storage");
    }
    {
        Arena a(UINT64_MAX);
        (void) a.allocate(UINT64_MAX - 1, 1);
        rejects([&] { (void) a.allocate(1, 4); }, "alignment overflow");
        check(a.allocate(1, 1).offset() == UINT64_MAX - 1, "last byte after overflow");
    }
    check(Storage::live == 0, "storage cleanup");
    std::puts("buffer_arena_test: passed");
}
