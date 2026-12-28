// Cold KV store lifecycle, directory and public API.
// Inspired by HorizonKV (HKV) v0.5.4 by Ash Hart (MIT License).
#include "core/cold_kv_store_internal.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace basalt::hkv {

namespace {

constexpr uint64_t kMaxPageBytes = (1ull << 30);

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

bool align_up_checked(uint64_t value, uint64_t alignment, uint64_t& out) noexcept {
    if (alignment == 0) return false;
    const uint64_t rem = value % alignment;
    if (rem == 0) {
        out = value;
        return true;
    }
    const uint64_t add = alignment - rem;
    if (value > std::numeric_limits<uint64_t>::max() - add) return false;
    out = value + add;
    return true;
}

}  // namespace

std::size_t PageKeyHash::operator()(const PageKey& k) const noexcept {
    uint64_t h = splitmix64(k.slot_id);
    h ^= splitmix64(k.gen_id + 0x9e3779b97f4a7c15ull);
    h ^= splitmix64((static_cast<uint64_t>(k.layer_id) << 32) ^ k.page_idx);
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 32;
    return static_cast<std::size_t>(h);
}

const char* tier_policy_name(TierPolicy policy) noexcept {
    switch (policy) {
        case TierPolicy::RamFirst: return "RamFirst";
        case TierPolicy::NvmeOnly: return "NvmeOnly";
        case TierPolicy::Auto: return "Auto";
    }
    return "Unknown";
}

void* cold_kv_alloc_aligned(std::size_t bytes) noexcept { return platform::DirectIoFile::alloc_aligned(bytes); }
void cold_kv_free_aligned(void* p) noexcept { platform::DirectIoFile::free_aligned(p); }

ColdKvStore::Impl::Impl(ColdKvConfig c) : cfg(std::move(c)) {}
ColdKvStore::Impl::~Impl() { cleanup_locked(); }

bool ColdKvStore::Impl::fail(std::string& err, const std::string& message) const {
    err = "cold_kv_store: " + message;
    return false;
}

bool ColdKvStore::Impl::check_usable(std::string& err) const {
    if (!initialized) return fail(err, "store is not initialized");
    if (fatal) return fail(err, "store is in a latched I/O error state: " + fatal_error);
    return true;
}

void ColdKvStore::Impl::latch_io_error(const std::string& message) {
    if (!fatal) {
        fatal = true;
        fatal_error = message;
    }
}

bool ColdKvStore::Impl::row_bytes_for_layer(uint32_t layer, uint32_t& rb) const noexcept {
    if (!layer_row_bytes.empty()) {
        if (layer >= layer_row_bytes.size()) return false;
        rb = layer_row_bytes[layer];
        return rb != 0;
    }
    rb = default_row_bytes;
    return rb != 0;
}

uint64_t ColdKvStore::Impl::logical_for(uint32_t layer) const noexcept {
    uint32_t rb = 0;
    if (!row_bytes_for_layer(layer, rb)) return 0;
    return static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(rb);
}

uint64_t ColdKvStore::Impl::padded_for(uint32_t layer) const noexcept {
    const uint64_t logical = logical_for(layer);
    uint64_t out = 0;
    if (logical == 0 || !align_up_checked(logical, sector_size, out)) return 0;
    return out;
}

void ColdKvStore::Impl::destroy_record(Record* r) {
    const uint64_t id = r->id;
    release_record_storage(*r);
    records.erase(id);
}

void ColdKvStore::Impl::drop_alias(std::unordered_map<PageKey, Entry, PageKeyHash>::iterator it) {
    const uint64_t id = it->second.record_id;
    dir.erase(it);
    Record* r = record_by_id(id);
    if (r == nullptr) return;
    if (r->refs > 0) --r->refs;
    if (r->refs == 0) destroy_record(r);
}

bool ColdKvStore::Impl::share_impl(const PageKey& src, uint64_t dst_slot_id, uint64_t dst_gen_id, std::string& err) {
    if (!check_usable(err)) return false;
    const auto sit = dir.find(src);
    if (sit == dir.end()) return fail(err, "share_page source does not exist");
    Record* r = record_by_id(sit->second.record_id);
    if (r == nullptr) return fail(err, "share_page source record is missing");
    const Entry src_entry = sit->second;
    const PageKey dst_key{dst_slot_id, dst_gen_id, src.layer_id, src.page_idx};
    const auto dit = dir.find(dst_key);
    if (dit != dir.end()) {
        if (dit->second.record_id == src_entry.record_id) return true;  // same alias target: no-op
        return fail(err, "share_page destination already holds a different record");
    }
    ++r->refs;
    try {
        dir.emplace(dst_key, Entry{src_entry.record_id, src_entry.valid_tokens});
    } catch (...) {
        --r->refs;
        throw;
    }
    touch(r);
    return true;
}

bool ColdKvStore::Impl::trim_impl(uint64_t slot_id, uint64_t gen_id, int64_t max_pos, std::string& err) {
    if (!initialized) return fail(err, "store is not initialized");
    const uint64_t tokens = static_cast<uint64_t>(page_tokens);
    for (auto it = dir.begin(); it != dir.end();) {
        auto cur = it++;
        const PageKey& key = cur->first;
        if (key.slot_id != slot_id || key.gen_id != gen_id) continue;
        if (max_pos < 0) {
            drop_alias(cur);
            continue;
        }
        const uint64_t last = static_cast<uint64_t>(max_pos);
        if (key.page_idx > last / tokens) {
            drop_alias(cur);
            continue;
        }
        const uint64_t page_start = key.page_idx * tokens;
        const uint64_t keep = last - page_start + 1;
        if (keep < tokens) {
            const uint32_t keep32 = static_cast<uint32_t>(keep);
            if (keep32 < cur->second.valid_tokens) cur->second.valid_tokens = keep32;
        }
    }
    return true;
}

bool ColdKvStore::Impl::evict_impl(uint64_t slot_id, uint64_t gen_id, std::string& err) {
    if (!initialized) return fail(err, "store is not initialized");
    for (auto it = dir.begin(); it != dir.end();) {
        auto cur = it++;
        if (cur->first.slot_id == slot_id && cur->first.gen_id == gen_id) drop_alias(cur);
    }
    return true;
}

void ColdKvStore::Impl::cleanup_locked() noexcept {
    // Drop records first (vectors/extents), then close the handle, then
    // remove the store-owned temporary file so cleanup works even on error.
    dir.clear();
    records.clear();
    free_extents.clear();
    ram_bytes = 0;
    nvme_bytes = 0;
    next_record_id = 1;
    lru_clock = 0;
    if (stage != nullptr) {
        cold_kv_free_aligned(stage);
        stage = nullptr;
    }
    stage_bytes = 0;
    max_nvme_page = 0;
    file.close_file();
    if (file_owned && delete_on_close && !nvme_path.empty()) {
        platform::remove_file(nvme_path);
    }
    file_owned = false;
    nvme_enabled = false;
    initialized = false;
    fatal = false;
    fatal_error.clear();
    ram_hits = 0;
    nvme_page_reads = 0;
    nvme_page_writes = 0;
    gather_rows_total = 0;
    spill_count = 0;
    nvme_bytes_read = 0;
    nvme_bytes_written = 0;
}

bool ColdKvStore::Impl::init_locked(std::string& err) {
    err.clear();
    if (initialized) return true;
    cleanup_locked();

    page_tokens = cfg.page_tokens;
    default_row_bytes = cfg.row_bytes;
    ram_budget = cfg.ram_budget_bytes;
    nvme_path = cfg.nvme_path;
    delete_on_close = cfg.delete_file_on_close;
    layer_row_bytes = cfg.layer_row_bytes;

    if (page_tokens == 0) return fail(err, "page_tokens must be > 0");
    if (layer_row_bytes.empty()) {
        if (default_row_bytes == 0) return fail(err, "row_bytes must be > 0");
        max_row_bytes = default_row_bytes;
    } else {
        if (layer_row_bytes.size() > (1ull << 24)) return fail(err, "too many layers");
        max_row_bytes = 0;
        for (std::size_t i = 0; i < layer_row_bytes.size(); ++i) {
            if (layer_row_bytes[i] == 0) return fail(err, "layer_row_bytes[" + std::to_string(i) + "] must be > 0");
            max_row_bytes = std::max(max_row_bytes, layer_row_bytes[i]);
        }
    }
    // Checked logical page size for the largest layer.
    if (max_row_bytes != 0 && static_cast<uint64_t>(page_tokens) > (std::numeric_limits<uint64_t>::max() - (max_row_bytes - 1ull)) / max_row_bytes) {
        return fail(err, "logical page size overflows uint64");
    }
    const uint64_t max_logical = static_cast<uint64_t>(page_tokens) * max_row_bytes;
    if (max_logical == 0 || max_logical > kMaxPageBytes) return fail(err, "logical page size out of supported range");

    if (cfg.policy == TierPolicy::NvmeOnly && nvme_path.empty()) {
        return fail(err, "TierPolicy::NvmeOnly requires a non-empty nvme_path");
    }
    if (nvme_path.empty() && ram_budget == 0) {
        return fail(err, "no storage tier: ram_budget_bytes is 0 and nvme_path is empty");
    }

    sector_size = 4096;
    if (!nvme_path.empty()) {
        const uint32_t queried = platform::DirectIoFile::alignment_for(nvme_path, err);
        if (queried == 0) return false;
        sector_size = queried;
    }
    buffer_alignment = std::max<uint32_t>(sector_size, 4096);
    uint64_t max_padded = 0;
    if (!align_up_checked(max_logical, sector_size, max_padded) || max_padded > kMaxPageBytes) {
        return fail(err, "NVMe sector-padded page size is out of supported range");
    }
    max_nvme_page = max_padded;
    // Also verify each configured layer's padded size is addressable.
    if (!layer_row_bytes.empty()) {
        for (uint32_t rb : layer_row_bytes) {
            const uint64_t logical = static_cast<uint64_t>(page_tokens) * rb;
            uint64_t padded = 0;
            if (!align_up_checked(logical, sector_size, padded) || padded > kMaxPageBytes) {
                return fail(err, "layer page size is out of supported range");
            }
        }
    }

    if (!nvme_path.empty()) {
        if (!file.open_file(nvme_path, sector_size, err)) return false;
        file_owned = true;
        stage_bytes = static_cast<std::size_t>(max_nvme_page);
        stage = cold_kv_alloc_aligned(stage_bytes);
        if (stage == nullptr) {
            cleanup_locked();
            return fail(err, "failed to allocate aligned staging buffer (" + std::to_string(stage_bytes) + " B)");
        }
        nvme_enabled = true;
    } else {
        nvme_enabled = false;
        file_owned = false;
    }
    initialized = true;
    return true;
}

ColdKvStore::ColdKvStore(ColdKvConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
ColdKvStore::~ColdKvStore() = default;

bool ColdKvStore::init(std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->init_locked(err);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->cleanup_locked();
        err = std::string("cold_kv_store: init failed: ") + e.what();
        return false;
    } catch (...) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->cleanup_locked();
        err = "cold_kv_store: init failed: unknown exception";
        return false;
    }
}

bool ColdKvStore::initialized() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->initialized;
}

bool ColdKvStore::bypasses_os_cache() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->initialized && impl_->nvme_enabled && impl_->file.bypasses_os_cache();
}

uint32_t ColdKvStore::sector_size() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->sector_size;
}

uint32_t ColdKvStore::buffer_alignment() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->buffer_alignment;
}

uint32_t ColdKvStore::page_tokens() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->page_tokens;
}

std::string ColdKvStore::nvme_path() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->nvme_path;
}

bool ColdKvStore::layer_row_bytes_for(uint32_t layer_id, uint32_t& out_row_bytes) const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->row_bytes_for_layer(layer_id, out_row_bytes);
}

uint64_t ColdKvStore::logical_page_bytes(uint32_t layer_id) const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->logical_for(layer_id);
}

uint64_t ColdKvStore::nvme_page_bytes(uint32_t layer_id) const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->padded_for(layer_id);
}

bool ColdKvStore::append_page(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx,
                              const void* rows, std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->append_impl(slot_id, gen_id, layer_id, page_idx, rows, err);
    } catch (const std::exception& e) {
        err = std::string("cold_kv_store: append_page exception: ") + e.what();
        return false;
    } catch (...) {
        err = "cold_kv_store: append_page unknown exception";
        return false;
    }
}

bool ColdKvStore::write_page(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx,
                             const void* rows, std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->write_impl(slot_id, gen_id, layer_id, page_idx, rows, err);
    } catch (const std::exception& e) {
        err = std::string("cold_kv_store: write_page exception: ") + e.what();
        return false;
    } catch (...) {
        err = "cold_kv_store: write_page unknown exception";
        return false;
    }
}

bool ColdKvStore::share_page(const PageKey& src, uint64_t dst_slot_id, uint64_t dst_gen_id, std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->share_impl(src, dst_slot_id, dst_gen_id, err);
    } catch (const std::exception& e) {
        err = std::string("cold_kv_store: share_page exception: ") + e.what();
        return false;
    } catch (...) {
        err = "cold_kv_store: share_page unknown exception";
        return false;
    }
}

bool ColdKvStore::gather_rows(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, const int32_t* positions,
                              int count, void* dst_aligned_buf, std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->gather_impl(slot_id, gen_id, layer_id, positions, count, dst_aligned_buf, err);
    } catch (const std::exception& e) {
        err = std::string("cold_kv_store: gather_rows exception: ") + e.what();
        return false;
    } catch (...) {
        err = "cold_kv_store: gather_rows unknown exception";
        return false;
    }
}

bool ColdKvStore::write_pages(std::span<const Write> pages, std::string& err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->write_pages_impl(pages, err);
}

bool ColdKvStore::read_pages(std::span<const Read> pages, std::string& err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->read_pages_impl(pages, err);
}

bool ColdKvStore::read_page(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx,
                            void* dst_aligned_buf, std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->read_page_impl(slot_id, gen_id, layer_id, page_idx, dst_aligned_buf, err);
    } catch (const std::exception& e) {
        err = std::string("cold_kv_store: read_page exception: ") + e.what();
        return false;
    } catch (...) {
        err = "cold_kv_store: read_page unknown exception";
        return false;
    }
}

bool ColdKvStore::trim_after(uint64_t slot_id, uint64_t gen_id, int64_t max_pos, std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->trim_impl(slot_id, gen_id, max_pos, err);
    } catch (const std::exception& e) {
        err = std::string("cold_kv_store: trim_after exception: ") + e.what();
        return false;
    } catch (...) {
        err = "cold_kv_store: trim_after unknown exception";
        return false;
    }
}

bool ColdKvStore::evict_slot(uint64_t slot_id, uint64_t gen_id, std::string& err) {
    err.clear();
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        return impl_->evict_impl(slot_id, gen_id, err);
    } catch (const std::exception& e) {
        err = std::string("cold_kv_store: evict_slot exception: ") + e.what();
        return false;
    } catch (...) {
        err = "cold_kv_store: evict_slot unknown exception";
        return false;
    }
}

ColdKvStats ColdKvStore::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    ColdKvStats s;
    s.ram_bytes = impl_->ram_bytes;
    s.nvme_bytes = impl_->nvme_bytes;
    s.ram_hits = impl_->ram_hits;
    s.nvme_page_reads = impl_->nvme_page_reads;
    s.nvme_page_writes = impl_->nvme_page_writes;
    s.gather_rows_total = impl_->gather_rows_total;
    s.spill_count = impl_->spill_count;
    s.nvme_bytes_read = impl_->nvme_bytes_read;
    s.nvme_bytes_written = impl_->nvme_bytes_written;
    s.page_entries = impl_->dir.size();
    for (const auto& kv : impl_->records) {
        if (kv.second->in_ram) ++s.ram_records;
        if (kv.second->on_nvme) ++s.nvme_records;
    }
    s.nvme_file_bytes = impl_->file.is_open() ? impl_->file.size() : 0;
    return s;
}

bool ColdKvStore::contains(const PageKey& key) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->dir.find(key) != impl_->dir.end();
}

uint32_t ColdKvStore::valid_tokens(const PageKey& key) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto it = impl_->dir.find(key);
    return it == impl_->dir.end() ? 0 : it->second.valid_tokens;
}

uint32_t ColdKvStore::ref_count(const PageKey& key) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto it = impl_->dir.find(key);
    if (it == impl_->dir.end()) return 0;
    const auto rit = impl_->records.find(it->second.record_id);
    return rit == impl_->records.end() ? 0 : rit->second->refs;
}

bool ColdKvStore::page_is_ram(const PageKey& key) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto it = impl_->dir.find(key);
    if (it == impl_->dir.end()) return false;
    const auto rit = impl_->records.find(it->second.record_id);
    return rit != impl_->records.end() && rit->second->in_ram;
}

bool ColdKvStore::page_is_nvme(const PageKey& key) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto it = impl_->dir.find(key);
    if (it == impl_->dir.end()) return false;
    const auto rit = impl_->records.find(it->second.record_id);
    return rit != impl_->records.end() && rit->second->on_nvme;
}

uint64_t ColdKvStore::nvme_file_bytes() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->file.is_open() ? impl_->file.size() : 0;
}

std::string ColdKvStore::last_fatal_error() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->fatal_error;
}

}  // namespace basalt::hkv
