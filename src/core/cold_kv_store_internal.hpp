#pragma once

#include "core/cold_kv_store.hpp"
#include "basalt/platform/direct_io.hpp"

#include <mutex>
#include <unordered_map>

namespace basalt::hkv {

inline bool pointer_aligned(const void* p, uint64_t alignment) noexcept {
    return p != nullptr && alignment != 0 && (reinterpret_cast<uintptr_t>(p) % alignment) == 0;
}

struct ColdKvStore::Record {
    uint64_t id = 0;
    uint32_t layer_id = 0;
    uint64_t page_idx = 0;
    uint64_t logical_bytes = 0;
    uint64_t extent_bytes = 0;
    uint64_t file_offset = 0;
    uint64_t lru_stamp = 0;
    uint32_t refs = 0;
    bool in_ram = false;
    bool on_nvme = false;
    std::vector<uint8_t> ram;
};

struct ColdKvStore::Entry {
    uint64_t record_id = 0;
    uint32_t valid_tokens = 0;
};

struct ColdKvStore::Impl {
    explicit Impl(ColdKvConfig c);
    ~Impl();

    ColdKvConfig cfg;
    bool initialized = false;
    uint32_t page_tokens = 32;
    uint32_t default_row_bytes = 0;
    uint32_t max_row_bytes = 0;
    uint32_t sector_size = 4096;
    uint32_t buffer_alignment = 4096;
    uint64_t ram_budget = 0;
    std::vector<uint32_t> layer_row_bytes;
    uint64_t max_nvme_page = 0;
    bool nvme_enabled = false;
    bool file_owned = false;
    bool delete_on_close = true;
    std::string nvme_path;
    platform::DirectIoFile file;
    void* stage = nullptr;
    std::size_t stage_bytes = 0;

    mutable std::mutex mu;
    std::unordered_map<PageKey, Entry, PageKeyHash> dir;
    std::unordered_map<uint64_t, std::unique_ptr<Record>> records;
    // Exact-size NVMe extent free lists: bytes -> offsets. Extents are recycled
    // inside the same high-water file; sizes are per-layer sector-aligned pages.
    std::unordered_map<uint64_t, std::vector<uint64_t>> free_extents;

    uint64_t next_record_id = 1;
    uint64_t lru_clock = 0;
    uint64_t ram_bytes = 0;
    uint64_t nvme_bytes = 0;
    uint64_t ram_hits = 0;
    uint64_t nvme_page_reads = 0;
    uint64_t nvme_page_writes = 0;
    uint64_t gather_rows_total = 0;
    uint64_t spill_count = 0;
    uint64_t nvme_bytes_read = 0;
    uint64_t nvme_bytes_written = 0;
    bool fatal = false;
    std::string fatal_error;

    bool fail(std::string& err, const std::string& message) const;

    bool check_usable(std::string& err) const;

    void latch_io_error(const std::string& message);

    bool row_bytes_for_layer(uint32_t layer, uint32_t& rb) const noexcept;

    uint64_t logical_for(uint32_t layer) const noexcept;

    uint64_t padded_for(uint32_t layer) const noexcept;

    bool pointer_ok(const void* p) const noexcept { return pointer_aligned(p, buffer_alignment); }

    void touch(Record* r) noexcept { r->lru_stamp = ++lru_clock; }

    Record* record_by_id(uint64_t id) {
        const auto it = records.find(id);
        return it == records.end() ? nullptr : it->second.get();
    }

    void return_extent(uint64_t bytes, uint64_t offset);

    bool grow_file_to(uint64_t bytes, std::string& err);

    bool allocate_extent(uint64_t bytes, uint64_t& offset, std::string& err);

    void release_record_storage(Record& r);

    void destroy_record(Record* r);

    void drop_alias(std::unordered_map<PageKey, Entry, PageKeyHash>::iterator it);

    // Move one RAM-resident record to NVMe. The source RAM copy is released
    // only after the full aligned write succeeded; on failure the RAM page is
    // still authoritative and untouched.
    bool spill_record(Record& r, std::string& err);

    // Place a brand-new independent record (refs == 0, not yet in `records`).
    // RAM-first placement spills LRU pages as needed, or falls back to a direct
    // NVMe page if the new page cannot fit in RAM at all. NvmeOnly (and
    // Auto/RamFirst with a zero RAM budget) write straight to NVMe.
    bool place_new_record(uint32_t layer_id, uint64_t page_idx, const void* rows, std::unique_ptr<Record>& out,
                          std::string& err);

    bool append_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx, const void* rows,
                     std::string& err);

    bool write_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx, const void* rows,
                    std::string& err);

    bool replace_record(const PageKey& key, std::unique_ptr<Record> nr);

    bool write_pages_impl(std::span<const Write> pages, std::string& err);

    bool read_pages_impl(std::span<const Read> pages, std::string& err);

    bool share_impl(const PageKey& src, uint64_t dst_slot_id, uint64_t dst_gen_id, std::string& err);

    bool read_page_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, uint64_t page_idx, void* dst,
                        std::string& err);

    bool gather_impl(uint64_t slot_id, uint64_t gen_id, uint32_t layer_id, const int32_t* positions, int count,
                     void* dst, std::string& err);

    bool trim_impl(uint64_t slot_id, uint64_t gen_id, int64_t max_pos, std::string& err);

    bool evict_impl(uint64_t slot_id, uint64_t gen_id, std::string& err);

    void cleanup_locked() noexcept;

    bool init_locked(std::string& err);
};

}  // namespace basalt::hkv
