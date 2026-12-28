// Cold KV page placement, extent reuse and row transfers.
// Inspired by HorizonKV (HKV) v0.5.4 by Ash Hart (MIT License).
#include "core/cold_kv_store_internal.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace basalt::hkv {

void ColdKvStore::Impl::return_extent(uint64_t bytes, uint64_t offset) { free_extents[bytes].push_back(offset); }

bool ColdKvStore::Impl::grow_file_to(uint64_t bytes, std::string& err) {
    std::string gerr;
    if (!file.grow_to(bytes, gerr)) {
        err = "cold_kv_store: " + gerr;
        return false;
    }
    return true;
}

bool ColdKvStore::Impl::allocate_extent(uint64_t bytes, uint64_t& offset, std::string& err) {
    auto it = free_extents.find(bytes);
    if (it != free_extents.end() && !it->second.empty()) {
        offset = it->second.back();
        it->second.pop_back();
        return true;
    }
    const uint64_t end = file.size();
    if (bytes == 0 || end > std::numeric_limits<uint64_t>::max() - bytes) {
        return fail(err, "NVMe extent size overflow");
    }
    if (!grow_file_to(end + bytes, err)) return false;
    offset = end;
    return true;
}

void ColdKvStore::Impl::release_record_storage(Record& r) {
    if (r.in_ram) {
        ram_bytes -= r.logical_bytes;
        std::vector<uint8_t>().swap(r.ram);
        r.in_ram = false;
    }
    if (r.on_nvme) {
        nvme_bytes -= r.extent_bytes;
        return_extent(r.extent_bytes, r.file_offset);
        r.on_nvme = false;
        r.file_offset = 0;
    }
}

bool ColdKvStore::Impl::spill_record(Record& r, std::string& err) {
    if (!r.in_ram || !nvme_enabled) return fail(err, "internal spill precondition failed");
    const uint64_t logical = r.logical_bytes;
    const uint64_t extent = r.extent_bytes;
    if (extent > stage_bytes || logical > extent) return fail(err, "staging buffer too small for spill");
    std::memset(stage, 0, static_cast<std::size_t>(extent));
    std::memcpy(stage, r.ram.data(), static_cast<std::size_t>(logical));
    uint64_t offset = 0;
    if (!allocate_extent(extent, offset, err)) return false;
    std::string ioerr;
    if (!file.write_exact_at(offset, stage, extent, ioerr)) {
        return_extent(extent, offset);
        return fail(err, "LRU spill write failed: " + ioerr);
    }
    r.file_offset = offset;
    r.on_nvme = true;
    std::vector<uint8_t>().swap(r.ram);
    r.in_ram = false;
    ram_bytes -= logical;
    nvme_bytes += extent;
    ++spill_count;
    ++nvme_page_writes;
    nvme_bytes_written += extent;
    return true;
}

bool ColdKvStore::Impl::place_new_record(uint32_t layer_id, uint64_t page_idx, const void* rows, std::unique_ptr<Record>& out,
                      std::string& err) {
    const uint64_t logical = logical_for(layer_id);
    const uint64_t extent = padded_for(layer_id);
    if (logical == 0 || extent == 0) return fail(err, "invalid layer layout");

    const bool force_direct = nvme_enabled && (cfg.policy == TierPolicy::NvmeOnly || ram_budget == 0);
    bool direct = force_direct;
    if (!direct) {
        if (logical > ram_budget) {
            // This page can never fit in RAM. Avoid flushing the whole RAM
            // tier just to fail; write it directly to NVMe if available.
            if (nvme_enabled) {
                direct = true;
            } else {
                return fail(err, "page (" + std::to_string(logical) +
                                     " B) exceeds the RAM budget and no NVMe path is configured");
            }
        } else {
            if (!nvme_enabled && ram_bytes + logical > ram_budget) {
                return fail(err, "RAM budget exhausted and no NVMe path is configured");
            }
            while (ram_bytes + logical > ram_budget) {
                Record* victim = nullptr;
                for (const auto& kv : records) {
                    Record* r = kv.second.get();
                    if (r->in_ram && (victim == nullptr || r->lru_stamp < victim->lru_stamp)) victim = r;
                }
                if (victim == nullptr) {
                    if (nvme_enabled) {
                        direct = true;
                        break;
                    }
                    return fail(err, "RAM budget exhausted and no NVMe path is configured");
                }
                if (!spill_record(*victim, err)) return false;
            }
        }
    }

    if (direct) {
        if (!nvme_enabled) return fail(err, "NVMe tier is not configured");
        if (extent > stage_bytes) return fail(err, "staging buffer too small for direct write");
        std::memset(stage, 0, static_cast<std::size_t>(extent));
        std::memcpy(stage, rows, static_cast<std::size_t>(logical));
        uint64_t offset = 0;
        if (!allocate_extent(extent, offset, err)) return false;
        std::string ioerr;
        if (!file.write_exact_at(offset, stage, extent, ioerr)) {
            return_extent(extent, offset);
            return fail(err, "NVMe page write failed: " + ioerr);
        }
        std::unique_ptr<Record> r;
        try {
            r = std::make_unique<Record>();
        } catch (...) {
            // The bytes are already on disk, but no metadata was published;
            // give the just-written extent back so it is never leaked.
            return_extent(extent, offset);
            throw;
        }
        r->id = next_record_id++;
        r->layer_id = layer_id;
        r->page_idx = page_idx;
        r->logical_bytes = logical;
        r->extent_bytes = extent;
        r->file_offset = offset;
        r->lru_stamp = ++lru_clock;
        r->on_nvme = true;
        nvme_bytes += extent;
        ++nvme_page_writes;
        nvme_bytes_written += extent;
        out = std::move(r);
        return true;
    }

    auto r = std::make_unique<Record>();
    r->ram.resize(static_cast<std::size_t>(logical));
    std::memcpy(r->ram.data(), rows, static_cast<std::size_t>(logical));
    r->id = next_record_id++;
    r->layer_id = layer_id;
    r->page_idx = page_idx;
    r->logical_bytes = logical;
    r->extent_bytes = extent;
    r->lru_stamp = ++lru_clock;
    r->in_ram = true;
    ram_bytes += logical;
    out = std::move(r);
    return true;
}

bool ColdKvStore::Impl::append_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx, const void* rows,
                 std::string& err) {
    if (!check_usable(err)) return false;
    uint32_t rb = 0;
    if (!row_bytes_for_layer(layer_id, rb)) return fail(err, "layer_id " + std::to_string(layer_id) + " is not configured");
    if (rows == nullptr) return fail(err, "rows source is null");
    const PageKey key{slot_id, gen_id, layer_id, page_idx};
    if (dir.find(key) != dir.end()) {
        return fail(err, "append_page destination already exists (slot=" + std::to_string(slot_id) +
                             ", gen=" + std::to_string(gen_id) + ", layer=" + std::to_string(layer_id) +
                             ", page=" + std::to_string(page_idx) + "); use write_page for CoW replacement");
    }
    std::unique_ptr<Record> nr;
    if (!place_new_record(layer_id, page_idx, rows, nr, err)) return false;
    const uint64_t new_id = nr->id;
    nr->refs = 1;
    try {
        records.emplace(new_id, std::move(nr));
    } catch (...) {
        // emplace allocates before moving the unique_ptr; nr still owns the
        // placed record and place_new_record already accounted for it.
        release_record_storage(*nr);
        throw;
    }
    try {
        dir.emplace(key, Entry{new_id, page_tokens});
    } catch (...) {
        auto nit = records.find(new_id);
        if (nit != records.end()) {
            release_record_storage(*nit->second);
            records.erase(nit);
        }
        throw;
    }
    return true;
}

bool ColdKvStore::Impl::write_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx, const void* rows,
                std::string& err) {
    if (!check_usable(err)) return false;
    uint32_t rb = 0;
    if (!row_bytes_for_layer(layer_id, rb)) return fail(err, "layer_id " + std::to_string(layer_id) + " is not configured");
    if (rows == nullptr) return fail(err, "rows source is null");
    const PageKey key{slot_id, gen_id, layer_id, page_idx};
    std::unique_ptr<Record> nr;
    if (!place_new_record(layer_id, page_idx, rows, nr, err)) return false;
    return replace_record(key, std::move(nr));
}

bool ColdKvStore::Impl::replace_record(const PageKey& key, std::unique_ptr<Record> nr) {
    const uint64_t new_id = nr->id;
    nr->refs = 1;
    auto old_it = dir.find(key);
    const bool had_old = old_it != dir.end();
    const uint64_t old_id = had_old ? old_it->second.record_id : 0;
    try {
        records.emplace(new_id, std::move(nr));
    } catch (...) {
        // emplace allocates before moving the unique_ptr; nr still owns the
        // placed record and place_new_record already accounted for it.
        release_record_storage(*nr);
        throw;
    }
    if (had_old) {
        // No allocation: the existing directory entry is updated in place.
        old_it->second.record_id = new_id;
        old_it->second.valid_tokens = page_tokens;
    } else {
        try {
            dir.emplace(key, Entry{new_id, page_tokens});
        } catch (...) {
            auto nit = records.find(new_id);
            if (nit != records.end()) {
                release_record_storage(*nit->second);
                records.erase(nit);
            }
            throw;
        }
    }
    if (had_old) {
        Record* old = record_by_id(old_id);
        if (old != nullptr) {
            if (old->refs > 0) --old->refs;
            if (old->refs == 0) destroy_record(old);
        }
    }
    return true;
}

bool ColdKvStore::Impl::write_pages_impl(std::span<const Write> pages, std::string& err) {
    if (!check_usable(err)) return false;
    if (!nvme_enabled || (cfg.policy != TierPolicy::NvmeOnly && ram_budget != 0))
        return fail(err, "batch writes require an NVMe-only store");
    if (pages.size() > 32) return fail(err, "batch writes accept up to 32 pages");
    if (pages.empty()) return true;
    std::vector<std::unique_ptr<Record>> incoming;
    std::vector<platform::DirectIoFile::Io> requests;
    incoming.reserve(pages.size());
    requests.reserve(pages.size());
    uint64_t bytes = 0;
    for (const auto& page : pages) {
        auto r = std::make_unique<Record>();
        r->logical_bytes = logical_for(page.key.layer_id);
        r->extent_bytes = padded_for(page.key.layer_id);
        if (!page.rows || r->extent_bytes == 0 || bytes > SIZE_MAX - r->extent_bytes)
            return fail(err, "invalid NVMe batch write layout");
        r->layer_id = page.key.layer_id;
        r->page_idx = page.key.page_idx;
        bytes += r->extent_bytes;
        incoming.push_back(std::move(r));
    }
    std::unique_ptr<void, decltype(&cold_kv_free_aligned)> buffer(
        cold_kv_alloc_aligned(static_cast<size_t>(bytes)), cold_kv_free_aligned);
    if (!buffer) return fail(err, "cannot allocate NVMe batch write buffer");
    uint64_t end = file.size();
    uint64_t pos = 0;
    for (size_t i = 0; i < pages.size(); ++i) {
        auto& r = *incoming[i];
        auto& free = free_extents[r.extent_bytes];
        if (!free.empty()) {
            r.file_offset = free.back();
            free.pop_back();
        } else {
            r.file_offset = end;
            end += r.extent_bytes;
        }
        auto* data = static_cast<uint8_t*>(buffer.get()) + pos;
        std::memcpy(data, pages[i].rows, static_cast<size_t>(r.logical_bytes));
        std::memset(data + r.logical_bytes, 0, static_cast<size_t>(r.extent_bytes - r.logical_bytes));
        if (!requests.empty() && requests.back().offset + requests.back().bytes == r.file_offset)
            requests.back().bytes += r.extent_bytes;
        else
            requests.push_back({r.file_offset, data, r.extent_bytes, {}});
        pos += r.extent_bytes;
    }
    const auto rollback = [&] {
        for (auto& r : incoming)
            if (r && r->file_offset < file.size()) return_extent(r->extent_bytes, r->file_offset);
    };
    try {
        if (!grow_file_to(end, err) || !file.batch(true, requests, err)) {
            rollback();
            return false;
        }
    } catch (...) {
        rollback();
        throw;
    }
    for (size_t i = 0; i < pages.size(); ++i) {
        auto& r = incoming[i];
        r->id = next_record_id++;
        r->on_nvme = true;
        touch(r.get());
        nvme_bytes += r->extent_bytes;
        ++nvme_page_writes;
        nvme_bytes_written += r->extent_bytes;
        try {
            replace_record(pages[i].key, std::move(r));
        } catch (...) {
            rollback();
            throw;
        }
    }
    return true;
}

bool ColdKvStore::Impl::read_pages_impl(std::span<const Read> pages, std::string& err) {
    if (!check_usable(err)) return false;
    std::vector<platform::DirectIoFile::Io> requests;
    requests.reserve(pages.size());
    for (const auto& page : pages) {
        const auto it = dir.find(page.key);
        if (it == dir.end() || !page.aligned_rows || !pointer_ok(page.aligned_rows))
            return fail(err, "invalid NVMe batch read");
        Record* r = record_by_id(it->second.record_id);
        if (!r || !r->on_nvme) return fail(err, "batch read requires an NVMe resident page");
        requests.push_back({r->file_offset, page.aligned_rows, r->extent_bytes, {}});
        touch(r);
    }
    if (!file.batch(false, requests, err)) {
        latch_io_error(err);
        return false;
    }
    nvme_page_reads += requests.size();
    for (const auto& io : requests) nvme_bytes_read += io.bytes;
    return true;
}

bool ColdKvStore::Impl::read_page_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx, void* dst,
                    std::string& err) {
    if (!check_usable(err)) return false;
    uint32_t rb = 0;
    if (!row_bytes_for_layer(layer_id, rb)) return fail(err, "layer_id " + std::to_string(layer_id) + " is not configured");
    if (dst == nullptr) return fail(err, "read_page destination is null");
    if (!pointer_ok(dst)) {
        return fail(err, "read_page destination is not aligned to " + std::to_string(buffer_alignment) + " bytes");
    }
    const PageKey key{slot_id, gen_id, layer_id, page_idx};
    const auto it = dir.find(key);
    if (it == dir.end()) return fail(err, "read_page page does not exist");
    Record* r = record_by_id(it->second.record_id);
    if (r == nullptr) return fail(err, "read_page backing record is missing");
    const uint64_t logical = r->logical_bytes;
    const uint64_t extent = r->extent_bytes;
    uint8_t* out = static_cast<uint8_t*>(dst);
    if (r->in_ram) {
        std::memcpy(out, r->ram.data(), static_cast<std::size_t>(logical));
        if (extent > logical) std::memset(out + logical, 0, static_cast<std::size_t>(extent - logical));
        ram_hits += page_tokens;
        touch(r);
        return true;
    }
    if (r->on_nvme) {
        std::string ioerr;
        if (!file.read_exact_at(r->file_offset, out, extent, ioerr)) {
            const std::string msg = "read_page NVMe read failed: " + ioerr;
            latch_io_error(msg);
            return fail(err, msg);
        }
        ++nvme_page_reads;
        nvme_bytes_read += extent;
        touch(r);
        return true;
    }
    return fail(err, "read_page backing record has no storage tier");
}

bool ColdKvStore::Impl::gather_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, const int32_t* positions, int count,
                 void* dst, std::string& err) {
    if (!check_usable(err)) return false;
    uint32_t rb = 0;
    if (!row_bytes_for_layer(layer_id, rb)) return fail(err, "layer_id " + std::to_string(layer_id) + " is not configured");
    if (count < 0) return fail(err, "gather_rows count is negative");
    if (count == 0) return true;
    if (positions == nullptr) return fail(err, "gather_rows positions is null");
    if (dst == nullptr) return fail(err, "gather_rows destination is null");
    if (!pointer_ok(dst)) {
        return fail(err, "gather_rows destination is not aligned to " + std::to_string(buffer_alignment) + " bytes");
    }
    struct Need {
        uint32_t out_index;
        uint32_t row;
        Record* rec;
    };
    std::vector<Need> ram;
    std::vector<Need> nvme;
    ram.reserve(static_cast<std::size_t>(count));
    nvme.reserve(static_cast<std::size_t>(count));
    const uint64_t tokens = static_cast<uint64_t>(page_tokens);
    for (int i = 0; i < count; ++i) {
        const int32_t p32 = positions[i];
        if (p32 < 0) return fail(err, "gather_rows negative position at index " + std::to_string(i));
        const uint64_t upos = static_cast<uint64_t>(static_cast<uint32_t>(p32));
        const uint64_t page_idx = upos / tokens;
        const uint32_t row = static_cast<uint32_t>(upos % tokens);
        const PageKey key{slot_id, gen_id, layer_id, page_idx};
        const auto it = dir.find(key);
        if (it == dir.end()) {
            return fail(err, "gather_rows missing page (slot=" + std::to_string(slot_id) + ", gen=" +
                                 std::to_string(gen_id) + ", layer=" + std::to_string(layer_id) +
                                 ", page=" + std::to_string(page_idx) + ") for position " + std::to_string(p32));
        }
        if (row >= it->second.valid_tokens) {
            return fail(err, "gather_rows position " + std::to_string(p32) + " is beyond valid_tokens " +
                                 std::to_string(it->second.valid_tokens) + " (row " + std::to_string(row) + ")");
        }
        Record* r = record_by_id(it->second.record_id);
        if (r == nullptr) return fail(err, "gather_rows backing record is missing");
        if (r->logical_bytes != static_cast<uint64_t>(tokens) * rb) {
            return fail(err, "gather_rows record layout mismatch");
        }
        Need n{static_cast<uint32_t>(i), row, r};
        if (r->in_ram) {
            ram.push_back(n);
        } else if (r->on_nvme) {
            nvme.push_back(n);
        } else {
            return fail(err, "gather_rows backing record has no storage tier");
        }
    }

    uint8_t* out = static_cast<uint8_t*>(dst);
    for (const Need& n : ram) {
        const uint8_t* src = n.rec->ram.data() + static_cast<std::size_t>(n.row) * rb;
        std::memcpy(out + static_cast<std::size_t>(n.out_index) * rb, src, rb);
        touch(n.rec);
    }

    // Coalesce all requests that hit the same NVMe page: one aligned
    // staging read per distinct page, regardless of row count or row order.
    std::sort(nvme.begin(), nvme.end(), [](const Need& a, const Need& b) {
        if (a.rec->page_idx != b.rec->page_idx) return a.rec->page_idx < b.rec->page_idx;
        return a.out_index < b.out_index;
    });
    for (std::size_t g = 0; g < nvme.size();) {
        Record* r = nvme[g].rec;
        std::size_t e = g + 1;
        while (e < nvme.size() && nvme[e].rec == r) ++e;
        std::string ioerr;
        if (!file.read_exact_at(r->file_offset, stage, r->extent_bytes, ioerr)) {
            const std::string msg = "gather_rows NVMe page read failed (slot=" + std::to_string(slot_id) +
                                    ", gen=" + std::to_string(gen_id) + ", layer=" + std::to_string(layer_id) +
                                    ", page=" + std::to_string(r->page_idx) + "): " + ioerr;
            latch_io_error(msg);
            return fail(err, msg);
        }
        ++nvme_page_reads;
        nvme_bytes_read += r->extent_bytes;
        const uint8_t* page = static_cast<const uint8_t*>(stage);
        for (std::size_t k = g; k < e; ++k) {
            const uint8_t* src = page + static_cast<std::size_t>(nvme[k].row) * rb;
            std::memcpy(out + static_cast<std::size_t>(nvme[k].out_index) * rb, src, rb);
        }
        touch(r);
        g = e;
    }
    ram_hits += ram.size();
    gather_rows_total += static_cast<uint64_t>(count);
    return true;
}

}  // namespace basalt::hkv
