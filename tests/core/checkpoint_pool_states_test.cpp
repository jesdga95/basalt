// tests/core/checkpoint_pool_states_test.cpp - whole-state accounting in CheckpointPool (CPU only).
#include "basalt/core/conversation_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <cstdlib>
#include <new>
#include <vector>

// Count ordinary allocations on this thread. Returning a reserved block is noexcept
// and must already have space in the pool's free list, including in release builds.
namespace {
thread_local std::size_t allocations = 0;
void free_new(void* p) { std::free(p); }
void (*volatile release)(void*) = free_new;
}  // namespace

void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }

namespace {

using basalt::core::CheckpointBytes;
using basalt::core::CheckpointPool;

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

void test_states_in_piece_boundaries() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t s = 2 * MiB + 1;
    constexpr size_t step = (s + CheckpointPool::kAlign - 1) / CheckpointPool::kAlign * CheckpointPool::kAlign;

    CHECK(CheckpointPool::states_in_piece(0, s) == 0);
    CHECK(CheckpointPool::states_in_piece(s, 0) == 0);
    CHECK(CheckpointPool::states_in_piece(MiB, s) == 0);
    CHECK(CheckpointPool::states_in_piece(s - 1, s) == 0);
    CHECK(CheckpointPool::states_in_piece(s, s) == 1);
    // Split in CheckpointPool::take rounds the first slice up to kAlign, so 2*s holds only 1 unaligned state.
    CHECK(CheckpointPool::states_in_piece(2 * s, s) == 1);
    CHECK(CheckpointPool::states_in_piece(step + s - 1, s) == 1);
    CHECK(CheckpointPool::states_in_piece(step + s, s) == 2);
    CHECK(CheckpointPool::states_in_piece(2 * step + s - 1, s) == 2);
    CHECK(CheckpointPool::states_in_piece(2 * step + s, s) == 3);
    // Sub-kMinBytes boundary: split leaves at least kMinBytes.
    CHECK(CheckpointPool::states_in_piece(MiB + 4095, 1000) == 1);
    CHECK(CheckpointPool::states_in_piece(MiB + 4096, 1000) == 2);
}

void test_live_pool_whole_state_accounting() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t s = 2 * MiB + 1;
    constexpr size_t step = (s + CheckpointPool::kAlign - 1) / CheckpointPool::kAlign * CheckpointPool::kAlign;

    CHECK(CheckpointPool::reserved_states(s) == 0);

    // 14 blocks of 1 MiB sum to 14 MiB (~6 * s), yet zero can hold an s-byte state.
    // Keep each pinned block checked out across the next reservation. A borrow
    // must count toward the capacity needed for all of their eventual returns.
    static const basalt::core::HostPin pin{[](void*, size_t) { return true; }, [](void*) {}};
    void* borrowed[14]{};
    for (void*& p : borrowed) {
        CHECK(CheckpointPool::reserve(MiB, 1, &pin));
        p = CheckpointPool::try_take_locked(MiB);
        CHECK(p != nullptr);
    }
    CHECK(CheckpointPool::reserved_states(MiB) == 0);
    const size_t before = allocations;
    for (void* p : borrowed)
        if (p) CheckpointPool::give(p, MiB);
    CHECK(allocations == before);
    CHECK(CheckpointPool::reserved_states(MiB) == 14);
    CHECK(CheckpointPool::reserved_bytes() == 14 * MiB);
    CHECK(CheckpointPool::reserved_states(s) == 0);

    // A single free piece of 2*s serves only 1 state; taking 2 simultaneously forces 1 fresh unreserved allocation.
    CHECK(CheckpointBytes::allocator_type::reserve(2 * s, 1));
    CHECK(CheckpointPool::reserved_states(s) == 1);
    {
        CheckpointBytes a, b;
        a.resize(s);
        b.resize(s);
        CHECK(CheckpointPool::reserved_states(s) == 0);
    }
    CHECK(CheckpointBytes::allocator_type::release_pooled() == s);
    CHECK(CheckpointPool::reserved_states(s) == 1);

    // A single free piece of round_up(s, 4096) + s serves 2 simultaneous states with zero fresh allocations.
    CHECK(CheckpointBytes::allocator_type::reserve(step + s, 1));
    CHECK(CheckpointPool::reserved_states(s) == 3);
    {
        CheckpointBytes a, b, c;
        a.resize(s);
        b.resize(s);
        c.resize(s);
        CHECK(CheckpointPool::reserved_states(s) == 0);
    }
    CHECK(CheckpointBytes::allocator_type::release_pooled() == 0);
    CHECK(CheckpointPool::reserved_states(s) == 3);

    // Top up to 25 simultaneous whole states of size s: zero fresh allocations across all 25 checkouts.
    constexpr size_t want = 25;
    const size_t have = CheckpointPool::reserved_states(s);
    CHECK(have == 3);
    CHECK(CheckpointBytes::allocator_type::reserve(s, want - have));
    CHECK(CheckpointPool::reserved_states(s) == want);
    {
        std::vector<CheckpointBytes> live(want);
        for (auto& b : live) b.resize(s);
        CHECK(CheckpointPool::reserved_states(s) == 0);
    }
    CHECK(CheckpointBytes::allocator_type::release_pooled() == 0);
    CHECK(CheckpointPool::reserved_states(s) == want);
}

void test_shared_states() {
    constexpr size_t s = 3 * CheckpointPool::kMinBytes;
    CHECK(CheckpointBytes::allocator_type::reserve(s, 3));
    const size_t free = CheckpointPool::reserved_states(s);
    {
        CheckpointBytes a(s, 1);
        CheckpointBytes b = a, c;
        c = b;
        CHECK(CheckpointPool::reserved_states(s) == free - 1);   // copies take no block
        CHECK(CheckpointPool::is_reserved(a.data()) && a.holders() == 3 && b.data() == a.data() && a == b);
        b.resize(s);   // sized as it was: nothing to write yet
        CHECK(b.data() == a.data());

        b.edit()[0] = 2;
        CHECK(b.data() != a.data() && a[0] == 1 && a.holders() == 2 && b.holders() == 1);
        CHECK(b[0] == 2 && b[1] == 1 && b[s - 1] == 1 && !(a == b));
        const uint8_t* own = b.data();
        b.edit()[1] = 2;
        CHECK(b.data() == own);   // a sole holder writes in place

        c.assign(s, 3);
        CHECK(a[0] == 1 && a.holders() == 1 && c.size() == s && c[0] == 3);
        c = a;
        c.resize(5);
        CHECK(c.size() == 5 && c[4] == 1 && a.size() == s && a.holders() == 1);
        c.resize(7, 9);
        CHECK(c.size() == 7 && c[4] == 1 && c[6] == 9);

        c = a;
        const uint8_t* block = a.data();
        const CheckpointBytes moved = std::move(a);
        CHECK(a.empty() && a.data() == nullptr && moved.data() == block);
        b = CheckpointBytes();
        CHECK(CheckpointPool::reserved_states(s) == free - 1);   // two holders, one block
    }
    CHECK(CheckpointPool::reserved_states(s) == free);   // the last holder gives it back
}

}  // namespace

int main() {
    test_states_in_piece_boundaries();
    test_live_pool_whole_state_accounting();
    test_shared_states();
    if (g_fail) return 1;
    std::printf("checkpoint_pool_states_test: ok\n");
    return 0;
}
