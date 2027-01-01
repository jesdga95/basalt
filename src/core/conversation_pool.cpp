// src/core/conversation_pool.cpp - the pool the checkpoints' blocks come from (conversation_pool.hpp).
#include "basalt/core/conversation_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <utility>

namespace basalt::core {

namespace {

constexpr size_t kMinBytes = CheckpointPool::kMinBytes, kMaxBlocks = CheckpointPool::kMaxBlocks, kAlign = CheckpointPool::kAlign;

struct Block {
    void* ptr;
    size_t bytes;
};
struct Pool {
    std::mutex mu;
    std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
    size_t reserved_in_use = 0;  // each checked-out reserved piece has a spare entry in blocks for its return
    std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
    size_t locked_total = 0;
    std::map<void*, size_t> reserved;   // the blocks reserved for checkpoints: always kept, never freed
    std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
};

void reserve_block_slots(Pool& p, size_t extra) {
    const size_t needed = p.blocks.size() + p.reserved_in_use + extra;
    const size_t capacity = p.blocks.capacity();
    if (needed <= capacity) return;
    const size_t growth = std::min(capacity, p.blocks.max_size() - capacity);
    p.blocks.reserve(std::max(needed, capacity + growth));
}

size_t bytes_of(size_t b) { return b; }
size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
/// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
template <class V>
const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
    auto it = m.upper_bound(const_cast<void*>(ptr));
    if (it == m.begin()) return nullptr;
    --it;
    const size_t bytes = bytes_of(it->second);
    return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
}
bool locked_at(const Pool& p, const void* ptr) { return in(p.locked, ptr) != nullptr; }
void drop(Pool& p, void* ptr) {
    if (auto it = p.locked.find(ptr); it != p.locked.end()) {
        it->second.first->unpin(ptr);
        p.locked_total -= it->second.second;
        p.locked.erase(it);
    }
    ::operator delete(ptr, std::align_val_t(kAlign));
}
Pool& pool() {
    static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
    return *p;
}

}  // namespace

void* CheckpointPool::try_take_locked(size_t bytes) {
    if (bytes < kMinBytes) return nullptr;
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    for (size_t i = 0; i < p.blocks.size(); ++i) {
        const Block b = p.blocks[i];
        if (b.bytes != bytes) continue;
        const auto it = p.locked.find(b.ptr);
        if (it == p.locked.end() || it->second.second != b.bytes) continue;
        if (in(p.reserved, b.ptr)) ++p.reserved_in_use;
        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        return b.ptr;
    }
    return nullptr;
}

void* CheckpointPool::take(size_t bytes) {
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    size_t at = p.blocks.size();   // a locked block of this size first, else any
    for (size_t i = 0; i < p.blocks.size(); ++i) {
        if (p.blocks[i].bytes != bytes) continue;
        if (locked_at(p, p.blocks[i].ptr)) { at = i; break; }
        if (at == p.blocks.size()) at = i;
    }
    if (at == p.blocks.size()) {   // else the smallest reserved piece that holds it, a locked one first
        for (size_t i = 0; i < p.blocks.size(); ++i) {
            const Block& c = p.blocks[i];
            if (c.bytes < bytes || !in(p.reserved, c.ptr)) continue;
            if (at == p.blocks.size()) { at = i; continue; }
            const Block& o = p.blocks[at];
            const bool cl = locked_at(p, c.ptr), ol = locked_at(p, o.ptr);
            if (cl != ol ? cl : c.bytes < o.bytes) at = i;
        }
        if (at < p.blocks.size()) {
            const Block c = p.blocks[at];
            void* const r = c.ptr;
            const size_t take = (bytes + kAlign - 1) / kAlign * kAlign;
            if (c.bytes >= take && c.bytes - take >= kMinBytes) {   // the rest stays a piece of the pool
                // Allow the taken and remaining pieces to be returned separately.
                reserve_block_slots(p, 1);
                p.out[r] = take;
                p.blocks[at] = {static_cast<uint8_t*>(r) + take, c.bytes - take};
            } else {
                if (c.bytes != bytes) p.out[r] = c.bytes;
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
            }
            ++p.reserved_in_use;
            return r;
        }
    }
    if (at < p.blocks.size()) {
        void* const r = p.blocks[at].ptr;
        if (in(p.reserved, r)) ++p.reserved_in_use;
        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
        return r;
    }
    return ::operator new(bytes, std::align_val_t(kAlign));
}

void CheckpointPool::give(void* ptr, size_t bytes) noexcept {
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    if (auto it = p.out.find(ptr); it != p.out.end()) {   // a piece: its own bytes
        bytes = it->second;
        p.out.erase(it);
    }
    if (const auto* r = in(p.reserved, ptr)) {   // joined with the free pieces beside it in its block
        uint8_t* lo = static_cast<uint8_t*>(ptr);
        uint8_t* hi = lo + bytes;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            uint8_t* b = static_cast<uint8_t*>(p.blocks[i].ptr);
            if (in(p.reserved, b) != r) continue;
            if (b + p.blocks[i].bytes == lo) lo = b;
            else if (b == hi) hi = b + p.blocks[i].bytes;
            else continue;
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        assert(p.reserved_in_use > 0 && p.blocks.size() < p.blocks.capacity());
        --p.reserved_in_use;
        p.blocks.push_back({lo, (size_t) (hi - lo)});
        return;
    }
    size_t kept = 0;   // the blocks kept beyond the reserved ones
    for (const Block& b : p.blocks) kept += in(p.reserved, b.ptr) == nullptr;
    if (kept < kMaxBlocks) {
        try {
            reserve_block_slots(p, 1);
            p.blocks.push_back({ptr, bytes});
            return;
        } catch (const std::bad_alloc&) {
            // The optional cache could not hold this block, so release it below.
        }
    }
    drop(p, ptr);
}

bool CheckpointPool::reserve(size_t bytes, size_t count, const HostPin* pin) {
    if (bytes < kMinBytes || count == 0) return true;
    std::vector<std::pair<void*, bool>> got;
    const auto discard = [&] {
        for (auto& x : got) {
            if (x.second) pin->unpin(x.first);
            ::operator delete(x.first, std::align_val_t(kAlign));
        }
    };
    if (count > got.max_size()) return false;
    try {
        Pool& p = pool();
        got.reserve(count);
        // Prepare the map nodes off the pool. No block becomes available until the entire reservation fits.
        decltype(p.reserved) reserved;
        decltype(p.locked) locked;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                discard();
                return false;
            }
            auto& block = got.emplace_back(b, false);
            block.second = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            reserved.emplace(b, bytes);
            if (block.second) locked.emplace(b, std::make_pair(pin, bytes));
        }
        std::lock_guard<std::mutex> lk(p.mu);
        reserve_block_slots(p, got.size());
        p.reserved.merge(reserved);
        p.locked_total += locked.size() * bytes;
        p.locked.merge(locked);
        for (const auto& x : got) p.blocks.push_back({x.first, bytes});
    } catch (const std::bad_alloc&) {
        discard();
        return false;
    }
    return true;
}

size_t CheckpointPool::release_pooled() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    size_t n = 0;
    for (size_t i = p.blocks.size(); i-- > 0;) {
        if (in(p.reserved, p.blocks[i].ptr)) continue;
        n += p.blocks[i].bytes;
        drop(p, p.blocks[i].ptr);
        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
    }
    return n;
}

size_t CheckpointPool::reserved_bytes() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    size_t n = 0;
    for (const auto& r : p.reserved) n += r.second;
    return n;
}

bool CheckpointPool::is_reserved(const void* ptr) {
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return in(p.reserved, ptr) != nullptr;
}

size_t CheckpointPool::reserved_states(size_t bytes) {
    if (bytes == 0) return 0;
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    size_t n = 0;
    for (const Block& b : p.blocks) {
        if (in(p.reserved, b.ptr) != nullptr) n += states_in_piece(b.bytes, bytes);
    }
    return n;
}

size_t CheckpointPool::locked_bytes() {
    Pool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return p.locked_total;
}

}  // namespace basalt::core
