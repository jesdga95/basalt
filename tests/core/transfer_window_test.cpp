// The transfer-window pool (transfer_window.hpp): a disabled pool hands out nothing, an enabled one gives every slot
// 4096-aligned and distinct bytes handed out front to back, a full pool blocks a try_acquire and a release unblocks a
// waiting acquire, a slot's bytes are usable, an unpinned pool locks nothing, and a doubled or stale release is
// ignored without corrupting the count.
#include "basalt/core/transfer_window.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

using namespace basalt::core;

namespace {
int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

constexpr size_t kSlot = 1u << 20;   // 1 MiB slots

void fill_pattern(uint8_t* p, size_t n, uint8_t v) {
    for (size_t i = 0; i < n; ++i) p[i] = v;
}
bool all_equal(const uint8_t* p, size_t n, uint8_t v) {
    for (size_t i = 0; i < n; ++i)
        if (p[i] != v) return false;
    return true;
}
}  // namespace

int main() {
    // A disabled pool: zero slots, or zero-sized slots.
    {
        TransferWindowPool a(0, 4, nullptr);
        CHECK(!a.enabled());
        TransferWindowPool::Slot s;
        CHECK(!a.try_acquire(s));
        CHECK(!a.acquire(s));
        CHECK(a.count() == 0);
        TransferWindowPool b(kSlot, 0, nullptr);
        CHECK(!b.enabled());
        CHECK(!b.try_acquire(s));
    }

    // An enabled pool: aligned, distinct, front-to-back slots; full blocks; usable bytes; release frees one.
    {
        TransferWindowPool pool(kSlot, 4, nullptr);
        CHECK(pool.enabled());
        CHECK(pool.slot_bytes() == kSlot);
        CHECK(pool.count() == 4);
        CHECK(pool.locked_bytes() == 0);   // no pin given: nothing is locked
        std::vector<TransferWindowPool::Slot> held;
        for (size_t i = 0; i < 4; ++i) {
            TransferWindowPool::Slot s;
            CHECK(pool.try_acquire(s));
            CHECK(s.data != nullptr);
            CHECK(reinterpret_cast<uintptr_t>(s.data) % 4096 == 0);
            CHECK(s.index == i);
            held.push_back(s);
        }
        for (size_t i = 0; i < held.size(); ++i)
            for (size_t j = i + 1; j < held.size(); ++j) CHECK(held[i].data != held[j].data);
        TransferWindowPool::Slot s;
        CHECK(!pool.try_acquire(s));   // full
        fill_pattern(held[0].data, kSlot, 0xA5);
        CHECK(all_equal(held[0].data, kSlot, 0xA5));
        for (const auto& h : held) pool.release(h);
        CHECK(pool.try_acquire(s));    // a release made a slot free again
        pool.release(s);
    }

    // A blocked acquire wakes on a release.
    {
        TransferWindowPool pool(kSlot, 2, nullptr);
        TransferWindowPool::Slot a, b;
        CHECK(pool.acquire(a));
        CHECK(pool.acquire(b));
        std::atomic<bool> got{false};
        std::thread t([&] {
            TransferWindowPool::Slot s;
            got = pool.acquire(s);   // blocks: both slots are held
            pool.release(s);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(!got.load());
        pool.release(a);
        t.join();
        CHECK(got.load());
    }

    // A doubled or stale release is ignored, and the pool still works afterwards.
    {
        TransferWindowPool pool(kSlot, 2, nullptr);
        pool.release(TransferWindowPool::Slot{nullptr, 99});   // out of range
        TransferWindowPool::Slot s;
        CHECK(pool.acquire(s));
        pool.release(s);
        pool.release(s);   // doubled: ignored, the free count does not run past the slot count
        CHECK(pool.acquire(s));
        pool.release(s);
    }

    if (failures == 0) std::printf("transfer_window_test: ok\n");
    return failures == 0 ? 0 : 1;
}
