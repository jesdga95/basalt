// src/core/pooled_kv.cpp - a session's per-position caches backed from a model's KV pool (pooled_kv.hpp).
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::core {

bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host) {
    const auto one = [&](uint8_t* h, uint8_t* d, size_t k) {
        return device_copy(to_host ? h : d, to_host ? d : h, k, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (to_host) map_copy_target(host, n);
    if (cs == 0 || (size_t) cs == row) return one(host, dev + at, n);
    const auto addr = [&](size_t x) { return dev + (x / row) * (size_t) cs + x % row; };
    if (at % row != 0) {   // the rest of a cell
        const size_t k = std::min(n, row - at % row);
        if (!one(host, addr(at), k)) return false;
        host += k, at += k, n -= k;
    }
    if (const size_t rows = n / row; rows > 0) {
        // An upload of rows that are no multiple of 128 bytes wide runs at a fraction of the link's speed: the rest of each row
        // goes in a second copy.
        const size_t rest = to_host || row < 128 ? 0 : row % 128, wide = row - rest;
        cudaError_t e = to_host ? cudaMemcpy2D(host, row, addr(at), (size_t) cs, row, rows, cudaMemcpyDeviceToHost)
                                : cudaMemcpy2D(addr(at), (size_t) cs, host, row, wide, rows, cudaMemcpyHostToDevice);
        if (e == cudaSuccess && rest != 0)
            e = cudaMemcpy2D(addr(at) + wide, (size_t) cs, host + wide, row, rest, rows, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return false;
        host += rows * row, at += rows * row, n -= rows * row;
    }
    return n == 0 || one(host, addr(at), n);
}

bool SharedKvPool::open_reservoir(std::string& err) {
    const uint64_t gran = vmm::supported() ? vmm::granularity() : 0;
    if (gran == 0) {
        err = "the KV floor needs the driver's virtual memory management, which this card lacks";
        return false;
    }
    return reservoir.active() || reservoir.open(gran, vmm_page_source());
}

bool SharedKvPool::hold_floor(uint64_t bytes, std::string& err) {
    return open_reservoir(err) && reservoir.hold(bytes, reservoir.granule(), vmm_page_source(), err);
}

bool hold_kv_floor(SharedKvPool& shared, int64_t floor, const KvFloorShape& shape, uint64_t budget, std::string& err, bool defer) {
    const KvFloorPlan& plan = shape.plan;
    const std::string& label = shape.label;
    const uint64_t floor_bytes = plan.bytes(floor);
    if (floor == 0 || floor_bytes == 0) return true;
    size_t free_b = 0, total_b = 0;
    gpu_mem_info(&free_b, &total_b);
    // pages the reservoir already has (a model that opened it and backed cells while loading) are part of the floor
    const uint64_t room = kv_floor_room(budget, (uint64_t) free_b + shared.reservoir.owned_bytes(), shape.after);
    shared.floor_asked = floor;
    shared.floor_card = {label, plan, room};
    if (floor_bytes > room) {
        if (defer) return true;   // check_kv_floors refuses it, with the slots' buffers counted
        err = kv_floor_refusal(floor, {shared.floor_card});
        shared.floor_card.plan.conv = shared.floor_card.plan.first = nullptr;
        return false;
    }
    shared.floor_one_conv = plan.conv ? plan.conv(plan.context) : 0;
    if (!defer) shared.floor_card.plan.conv = shared.floor_card.plan.first = nullptr;   // the plan reads the start's state: check_kv_floors alone uses it
    std::string why;
    if (!shared.hold_floor(floor_bytes, why)) {
        err = card_prefix(label) + "--kv-pool " + kv_floor_text(floor) + ": the card could not give the " +
              std::to_string(floor_bytes >> 20) + " MiB of KV held from start (" + why + ")";
        return false;
    }
    basalt::log::info("basalt kv", "%s--kv-pool %s: %.2f GiB of KV held from start%s", card_prefix(label).c_str(), kv_floor_text(floor).c_str(),
                      (double) floor_bytes / 1073741824.0, floor == kKvFloorFull ? ", never trimmed" : ", elastic above it");
    return true;
}

bool check_kv_floors(const std::vector<KvFloorCheck>& cards, std::string& err) {
    std::vector<KvFloorCard> rooms;
    int64_t floor = 0;
    for (const KvFloorCheck& c : cards) {
        if (!c.shared || c.shared->floor_asked == 0 || !c.shared->floor_card.plan.conv) continue;
        floor = c.shared->floor_asked;
        KvFloorCard k = c.shared->floor_card;
        const uint64_t budget = c.shared->pool.budget(), left = budget > c.unmapped ? budget - c.unmapped : 0;
        k.room = std::min(k.room, left);
        rooms.push_back(std::move(k));
    }
    err = kv_floor_refusal(floor, rooms);
    for (const KvFloorCheck& c : cards)
        if (c.shared) c.shared->floor_card.plan.conv = c.shared->floor_card.plan.first = nullptr;   // its captures live only through the start
    return err.empty();
}

void* PooledKv::add(uint64_t per_cell, int64_t cells, std::string& err, bool host_vmm, bool shareable,
                    bool all_devices, const std::vector<int>* devices) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(per_cell * (uint64_t) cells, err, 1, shareable, host_vmm, all_devices, devices)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(per_cell);
    fixed_.push_back(0);
    return p;
}

int64_t PooledKv::add_cells(const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err,
                            bool host_vmm, bool shareable) {
    std::vector<uint64_t> off;
    uint64_t pos = 0;
    for (const uint64_t c : per_cell) {
        off.push_back(pos);
        pos += (c + 15) & ~(uint64_t) 15;
    }
    at.clear();
    if (pos == 0) return 0;
    uint8_t* base = static_cast<uint8_t*>(add(pos, cells, err, host_vmm, shareable));
    if (!base) return 0;
    if (stride_ == 0) stride_ = (int64_t) pos;
    for (const uint64_t o : off) at.push_back(base + o);
    return (int64_t) pos;
}

void* PooledKv::add_fixed(uint64_t bytes, std::string& err) {
    auto a = std::make_unique<ElasticArray>();
    if (!a->open(bytes, err, 1)) return nullptr;
    void* p = a->data();
    arrays_.push_back(std::move(a));
    cell_.push_back(0);
    fixed_.push_back(bytes);
    return p;
}

namespace {
// the bytes array i of a session backing `positions` positions maps
uint64_t want_bytes(uint64_t per_cell, uint64_t fixed, int64_t positions, uint64_t capacity) {
    return positions <= 0 ? 0 : per_cell > 0 ? pooled_kv_span_bytes(per_cell, positions, capacity) : fixed;
}
}  // namespace

void PooledKv::release_all_locked(SharedKvPool& shared) {
    uint64_t freed = unmapped_held_;
    unmapped_held_ = 0;
    for (auto& a : arrays_) {
        uint64_t af = 0;
        a->release_mappings(&af);
        if (!a->host_vmm()) freed += af;
    }
    if (freed > 0) shared.pool.give(freed);
    backed_ = 0;
}

void PooledKv::recompute_backed_locked() {
    if (backed_ <= 0) {
        backed_ = 0;
        return;
    }
    int64_t limit = backed_;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (!arrays_[i]->usable()) {
            limit = 0;
            break;
        }
        if (cell_[i] > 0) {
            limit = std::min<int64_t>(limit, (int64_t) (arrays_[i]->backed() / cell_[i]));
        } else if (arrays_[i]->backed() < fixed_[i]) {
            limit = 0;
            break;
        }
    }
    backed_ = std::max<int64_t>(0, limit);
}

bool PooledKv::back(int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err, uint64_t keep_free) {
    refused = false;
    if (arrays_.empty() || positions <= backed_) return true;
    const std::lock_guard<std::mutex> lk(shared.mu);
    const uint64_t extra = unmapped_held_ == 0 && positions > 0 ? unmapped_ : 0;
    uint64_t grow = extra;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (!arrays_[i]->host_vmm())
            grow += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    if (!shared.pool.take(grow)) {
        refused = true;
        err = "the KV pool has no room for " + std::to_string((long long) positions) + " positions (" +
              std::to_string(shared.pool.free() >> 20) + " MiB free, " + std::to_string(grow >> 20) + " MiB needed)";
        return false;
    }
    std::vector<uint64_t> prev_backed(arrays_.size(), 0);
    for (size_t i = 0; i < arrays_.size(); ++i) prev_backed[i] = arrays_[i]->backed();
    uint64_t got = 0, fail_freed = 0;
    bool ok = true;
    size_t done = 0;   // the caches this call grew whole
    for (; done < arrays_.size(); ++done) {
        const uint64_t before = prev_backed[done];
        uint64_t rel = 0;
        ok = arrays_[done]->ensure(want_bytes(cell_[done], fixed_[done], positions, arrays_[done]->capacity()), keep_free,
                                   err, stream, &shared.reservoir, &rel);
        if (!arrays_[done]->host_vmm()) {
            const uint64_t after = arrays_[done]->backed();
            if (after >= before) got += after - before;
            fail_freed += rel;
        }
        if (!ok) break;
    }
    pooled_kv_cow_pool_reconcile(shared.pool, grow, got + extra, fail_freed);
    if (!ok) {
        // the caches this call grew give their new pages back, so every cache returns to its pre-call backing
        uint64_t undone = 0;
        for (size_t i = 0; i < done; ++i) {
            if (arrays_[i]->backed() <= prev_backed[i]) continue;
            uint64_t af = 0;
            arrays_[i]->trim(prev_backed[i], &shared.reservoir, &af);
            if (!arrays_[i]->host_vmm()) undone += af;
        }
        shared.pool.give(undone + extra);
        recompute_backed_locked();
        refused = true;
        err = "the KV cells could not be mapped (" + err + ")";
        return false;
    }
    unmapped_held_ += extra;
    backed_ = positions;
    return true;
}

void PooledKv::trim(int64_t positions, SharedKvPool& shared) {
    if (arrays_.empty()) return;
    if (positions < 0) positions = 0;
    const std::lock_guard<std::mutex> lk(shared.mu);
    if (positions >= backed_ && (positions > 0 || unmapped_held_ == 0)) {
        bool any_past = false;
        for (size_t i = 0; i < arrays_.size(); ++i)
            if (arrays_[i]->backed() > want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity())) {
                any_past = true;
                break;
            }
        if (!any_past) return;
    }
    uint64_t freed = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        uint64_t af = 0;
        arrays_[i]->trim(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()), &shared.reservoir, &af);
        if (!arrays_[i]->host_vmm()) freed += af;
    }
    if (positions == 0) {
        freed += unmapped_held_;
        unmapped_held_ = 0;
    }
    if (freed > 0) shared.pool.give(freed);
    backed_ = std::min(backed_, positions);
}

uint64_t PooledKv::share_prefix_from(PooledKv& src, int64_t positions, SharedKvPool& shared, std::string& err, bool append_only) {
    err.clear();
    if (this == &src || arrays_.empty() || arrays_.size() != src.arrays_.size() || positions < 0) return 0;
    bool any_work = false;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] != src.cell_[i] || fixed_[i] != src.fixed_[i]) return 0;
        if (cell_[i] == 0) continue;
        if (arrays_[i]->read_only_end() > 0 ||
            (positions > 0 && arrays_[i]->shareable() && src.arrays_[i]->shareable() && !arrays_[i]->plain() &&
             !src.arrays_[i]->plain()))
            any_work = true;
    }
    if (!any_work) return 0;
    if (!usable() || !src.usable()) {
        err = "the KV caches' backing is uncertain";
        return 0;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "cannot synchronize device before sharing KV prefix";
        return 0;
    }
    const std::lock_guard<std::mutex> lk(shared.mu);
    if (!usable() || !src.usable()) {
        err = "the KV caches' backing is uncertain";
        return 0;
    }
    uint64_t total_shared = 0;
    bool trimmed_any = false;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] == 0) continue;
        ElasticArray& dst_a = *arrays_[i];
        ElasticArray& src_a = *src.arrays_[i];
        const bool can_share = dst_a.shareable() && src_a.shareable() && !dst_a.plain() && !src_a.plain();
        const PooledPrefixSpan span =
            pooled_kv_prefix_span(cell_[i], positions, positions, dst_a.capacity(), dst_a.granule(), can_share);
        uint64_t dst_freed = 0, src_freed = 0;
        std::string why;
        const uint64_t shared_b =
            span.share_bytes > 0 ? dst_a.share_prefix_from(src_a, span.share_bytes, why, &dst_freed, &src_freed, append_only) : 0;
        if (!dst_a.host_vmm() && dst_freed + src_freed > 0) shared.pool.give(dst_freed + src_freed);
        if (!why.empty()) {
            if (!src.usable()) src.release_all_locked(shared);
            release_all_locked(shared);
            err = "sharing KV prefix pages failed: " + why;
            return 0;
        }
        // Any pre-existing read-only extents past `shared_b` belong to a replaced conversation: unmap them instead of
        // privatizing stale bytes so tail backing goes through normal pool accounting.
        if (!append_only && dst_a.read_only_end() > shared_b) {
            uint64_t tail_freed = 0;
            dst_a.trim(shared_b, &shared.reservoir, &tail_freed);
            if (!dst_a.host_vmm() && tail_freed > 0) shared.pool.give(tail_freed);
            if (!dst_a.usable() || dst_a.backed() > shared_b) {
                release_all_locked(shared);
                err = "trimming stale read-only KV tail past shared prefix failed";
                return 0;
            }
            trimmed_any = true;
        }
        total_shared += shared_b;
    }
    if (trimmed_any) recompute_backed_locked();
    return total_shared;
}

bool PooledKv::trim_read_only(int64_t keep_positions, SharedKvPool& shared) {
    if (arrays_.empty() || !has_read_only()) return usable();
    if (keep_positions <= 0) {
        trim(0, shared);
        return usable();
    }
    const std::lock_guard<std::mutex> lk(shared.mu);
    if (!usable()) return false;
    bool trimmed = false;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] == 0) continue;
        ElasticArray& a = *arrays_[i];
        const PooledWriteBounds b =
            pooled_kv_write_bounds(cell_[i], keep_positions, keep_positions, a.capacity(), a.granule(), a.read_only_end());
        if (!b.needs_trim_tail) continue;
        uint64_t freed = 0;
        a.trim(b.keep_byte, &shared.reservoir, &freed);
        if (!a.host_vmm() && freed > 0) shared.pool.give(freed);
        trimmed = true;
    }
    if (trimmed) recompute_backed_locked();
    return usable();
}

bool PooledKv::privatize_from(int64_t position, SharedKvPool& shared, void* stream, bool& refused, std::string& err,
                              uint64_t keep_free, int64_t end) {
    refused = false;
    if (arrays_.empty()) return true;
    const std::lock_guard<std::mutex> lk(shared.mu);
    if (!usable()) {
        err = "the KV caches' backing is uncertain";
        return false;
    }
    uint64_t need = 0;
    bool any_ro = false;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] == 0) continue;
        const uint64_t off = pooled_kv_span_bytes(cell_[i], position, arrays_[i]->capacity());
        if (arrays_[i]->read_only_end() <= off) continue;
        any_ro = true;
        const uint64_t stop = pooled_kv_span_bytes(cell_[i], end, arrays_[i]->capacity());
        if (!arrays_[i]->host_vmm()) need += arrays_[i]->privatize_bytes(off, stop);
    }
    if (!any_ro) return true;
    if (need > 0 && !shared.pool.take(need)) {
        refused = true;
        err = "the KV pool has no room to privatize shared prefix (" + std::to_string(shared.pool.free() >> 20) +
              " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
        return false;
    }
    uint64_t total_alloc = 0, total_freed = 0;
    bool ok = true;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] == 0) continue;
        const uint64_t off = pooled_kv_span_bytes(cell_[i], position, arrays_[i]->capacity());
        if (arrays_[i]->read_only_end() <= off) continue;
        uint64_t alloc_b = 0, freed_b = 0;
        const uint64_t stop = pooled_kv_span_bytes(cell_[i], end, arrays_[i]->capacity());
        ok = arrays_[i]->privatize_from(off, keep_free, err, stream, &shared.reservoir, &alloc_b, &freed_b, stop);
        if (!arrays_[i]->host_vmm()) {
            total_alloc += alloc_b;
            total_freed += freed_b;
        }
        if (!ok) break;
    }
    pooled_kv_cow_pool_reconcile(shared.pool, need, total_alloc, total_freed);
    if (!ok) {
        if (!usable()) recompute_backed_locked();
        refused = usable();
        err = "the shared KV prefix could not be privatized (" + err + ")";
        return false;
    }
    return true;
}

bool PooledKv::has_read_only() const {
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (cell_[i] > 0 && arrays_[i]->read_only_end() > 0) return true;
    return false;
}

bool PooledKv::needs_privatize(int64_t position) const {
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] == 0) continue;
        const uint64_t off = pooled_kv_span_bytes(cell_[i], position, arrays_[i]->capacity());
        if (arrays_[i]->read_only_end() > off) return true;
    }
    return false;
}

uint64_t PooledKv::privatize_bytes(int64_t position, int64_t end) const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] == 0 || arrays_[i]->host_vmm()) continue;
        const uint64_t off = pooled_kv_span_bytes(cell_[i], position, arrays_[i]->capacity());
        const uint64_t stop = pooled_kv_span_bytes(cell_[i], end, arrays_[i]->capacity());
        if (arrays_[i]->read_only_end() > off) n += arrays_[i]->privatize_bytes(off, stop);
    }
    return n;
}

uint64_t PooledKv::shared_bytes() const {
    uint64_t n = 0;
    for (const auto& a : arrays_)
        if (!a->host_vmm()) n += a->shared_bytes();
    return n;
}

uint64_t PooledKv::unique_backing(std::unordered_set<unsigned long long>& seen) const {
    uint64_t n = 0;
    for (const auto& a : arrays_) n += a->unique_bytes(seen);
    return n;
}

uint64_t PooledKv::unique_device_backing(std::unordered_set<unsigned long long>& seen) const {
    uint64_t n = 0;
    for (const auto& a : arrays_)
        if (!a->host_vmm()) n += a->unique_bytes(seen);
    return n;
}

uint64_t PooledKv::shared_prefix_for_ptr(const PooledKv& other, const void* ptr, const void* other_ptr,
                                         uint64_t& ptr_offset) const {
    ptr_offset = 0;
    if (!ptr || !other_ptr || arrays_.size() != other.arrays_.size()) return 0;
    const auto p = reinterpret_cast<uintptr_t>(ptr);
    const auto op = reinterpret_cast<uintptr_t>(other_ptr);
    for (size_t i = 0; i < arrays_.size(); ++i) {
        if (cell_[i] == 0) continue;
        const ElasticArray& a = *arrays_[i];
        const ElasticArray& oa = *other.arrays_[i];
        if (!a.data() || !oa.data()) continue;
        const auto base = reinterpret_cast<uintptr_t>(a.data());
        if (p < base || p >= base + a.capacity()) continue;
        const uint64_t off = (uint64_t) (p - base);
        const auto obase = reinterpret_cast<uintptr_t>(oa.data());
        if (op < obase || op >= obase + oa.capacity() || (uint64_t) (op - obase) != off) return 0;
        ptr_offset = off;
        return a.shared_prefix_with(oa, a.backed());
    }
    return 0;
}

uint64_t PooledKv::backing() const {
    uint64_t n = 0;
    for (const auto& a : arrays_) n += a->backed();
    return n;
}

uint64_t PooledKv::device_backing() const {
    uint64_t n = 0;
    for (const auto& a : arrays_)
        if (!a->host_vmm()) n += a->backed();
    return n;
}

uint64_t PooledKv::pool_held() const {
    uint64_t n = unmapped_held_;
    for (const auto& a : arrays_)
        if (!a->host_vmm()) n += a->reclaimable(0);
    return n;
}

int PooledKv::fits_after(int64_t positions, const SharedKvPool& shared, const PooledKv& freed) const {
    if (arrays_.empty()) return -1;
    const std::lock_guard<std::mutex> lk(shared.mu);
    const KvCardNeed card{positions > backed_ ? growth(positions) : 0, shared.pool.free(), freed.pool_held()};
    return kv_pool_fits_after(&card, 1);
}

uint64_t PooledKv::cell_backing() const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (cell_[i] > 0) n += arrays_[i]->backed();
    return n;
}

uint64_t PooledKv::fixed_bytes() const {
    uint64_t n = 0;
    for (uint64_t f : fixed_) n += f;
    return n;
}

uint64_t PooledKv::least_backing() const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (!arrays_[i]->host_vmm())
            n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], 1, arrays_[i]->capacity())) + arrays_[i]->backed();
    return n + unmapped_;
}

uint64_t PooledKv::growth(int64_t positions) const {
    uint64_t n = unmapped_held_ == 0 && positions > 0 ? unmapped_ : 0;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (!arrays_[i]->host_vmm())
            n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    return n;
}

uint64_t PooledKv::host_growth(int64_t positions) const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (arrays_[i]->host_vmm())
            n += arrays_[i]->growth(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    return n;
}

uint64_t PooledKv::pages_growth(int64_t positions) const {
    uint64_t n = 0;
    for (size_t i = 0; i < arrays_.size(); ++i)
        if (!arrays_[i]->host_vmm())
            n += arrays_[i]->span(want_bytes(cell_[i], fixed_[i], positions, arrays_[i]->capacity()));
    return n;
}

bool PooledKv::usable() const {
    for (const auto& a : arrays_)
        if (!a->usable()) return false;
    return true;
}

bool PooledKv::out_of_memory() const {
    for (const auto& a : arrays_)
        if (a->out_of_memory()) return true;
    return false;
}

bool PooledKv::host_out_of_memory() const {
    for (const auto& a : arrays_)
        if (a->host_vmm() && a->out_of_memory()) return true;
    return false;
}

bool PooledKv::host_vmm(size_t n) const {
    if (n == 0 || n > arrays_.size()) return false;
    for (size_t i = 0; i < n; ++i)
        if (!arrays_[i]->host_vmm() || !arrays_[i]->usable()) return false;
    return true;
}

uint64_t PooledKv::position_bytes() const {
    uint64_t n = 0;
    for (uint64_t c : cell_) n += c;
    return n;
}

}  // namespace basalt::core
