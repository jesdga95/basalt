// Inspired by HorizonKV (HKV) v0.5.4 by Ash Hart (MIT License).
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "core/cold_kv_store.hpp"

#include <cuda_runtime_api.h>

#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::mistral5 {

class ColdKvLayer;

// One pool for all slots on the model's stream. Resident pages use mapped
// RAM or VRAM; the CPU store owns the aligned, direct-I/O spill extents.
class ColdKvPool {
public:
    ColdKvPool(std::vector<uint32_t> row_bytes, int top_k, int64_t context, uint64_t budget,
               uint64_t hot_budget, uint64_t prefill_limit, const char* directory);
    ~ColdKvPool();

    uint64_t new_slot() { return ++next_slot_; }
    uint64_t budget() const { return budget_; }
    bool can_spill() const { return disk_ != nullptr; }
    uint64_t prefill_stage_reserve(int64_t incoming_rows = 0) const;
    void begin_prefill(uint64_t available, uint8_t* loan = nullptr, uint64_t loan_bytes = 0,
                       uint64_t staging_bytes = 0);
    void end_prefill(cudaStream_t stream);
    uint64_t hot_budget() const { return hot_budget_; }
    uint64_t prefill_limit() const { return prefill_limit_; }
    void trim(uint64_t slot, int64_t positions);
    void log_stats() const;
    void publish_tables(cudaStream_t stream);

private:
    friend class ColdKvLayer;
    struct Mapped {
        explicit Mapped(size_t bytes);
        ~Mapped();
        Mapped(const Mapped&) = delete;
        Mapped& operator=(const Mapped&) = delete;
        uint8_t* host = nullptr;
        uint8_t* device = nullptr;
        size_t bytes = 0;
    };
    struct Slab {
        enum class Tier { Ram, Hot, Prefill };
        Slab(size_t page_bytes, size_t pages, Tier tier, uint8_t* borrowed);
        ~Slab();
        std::unique_ptr<Mapped> mapping;
        uint8_t* device = nullptr;
        size_t bytes;
        Tier tier;
        bool borrowed;
        size_t page_bytes;
        std::vector<size_t> available;
        size_t in_use = 0;
    };
    struct Page {
        ColdKvLayer* layer = nullptr;
        uint64_t index = 0;
        Slab* slab = nullptr;
        size_t offset = 0;
        uint8_t* host() const { return slab->mapping->host + offset; }
        std::list<Page*>::iterator position;
        bool spilled = false;
    };

    using Tier = Slab::Tier;
    bool allocate(Page& page, size_t bytes, Tier tier);
    void allocate_ram(Page& page, const ColdKvLayer* writer, uint64_t first, uint64_t last);
    void demote(Page& page, const ColdKvLayer* writer, uint64_t first, uint64_t last, cudaStream_t stream);
    void attach(Page& page);
    void release_slab(Page& page);
    void install_ram(Page& page, Page& ram);
    std::list<Page*>& lru_list(Tier tier);
    void push_lru(Page& page);
    void spill_batch(const ColdKvLayer* writer, uint64_t first, uint64_t last);
    void discard(Page& page);
    void touch(Page& page);
    void read(const Page& page, void* target);

    uint64_t budget_;
    uint64_t pinned_ = 0;
    uint64_t hot_budget_;
    uint64_t prefill_limit_;
    int64_t context_;
    uint64_t layer_pages_bytes_ = 0;
    uint64_t largest_page_bytes_ = 0;
    uint64_t prefill_budget_ = 0;
    uint64_t prefill_external_ = 0;
    uint64_t prefill_owned_ = 0;
    uint8_t* loan_ = nullptr;
    size_t loan_left_ = 0;
    uint8_t* prefill_stage_ = nullptr;
    size_t prefill_stage_bytes_ = 0;
    std::unique_ptr<uint8_t, decltype(&cudaFree)> prefill_stage_owned_{nullptr, cudaFree};
    bool prefill_stage_enabled_;
    uint64_t hot_allocated_ = 0;
    uint64_t prefill_allocated_ = 0;
    uint64_t scratch_ = 0;
    std::list<Slab> slabs_;
    uint64_t next_slot_ = 0;
    uint64_t disk_pages_ = 0;
    std::list<Page*> hot_lru_, ram_lru_, prefill_lru_;
    std::list<ColdKvLayer*> layers_;
    std::u8string temporary_;
    std::unique_ptr<hkv::ColdKvStore> disk_;
    std::unique_ptr<Mapped> read_buffer_;
    std::unique_ptr<uint8_t, decltype(&cudaFree)> read_device_{nullptr, cudaFree};
    uint64_t read_device_bytes_ = 0;
    size_t read_batch_pages_ = 0;
    const ColdKvLayer* read_layer_ = nullptr;
    std::vector<uint64_t> read_keys_;
    std::unordered_map<uint64_t, size_t> read_slots_;
    size_t max_read_pages_ = 0;
    size_t read_alignment_ = 0;
    void invalidate_reads(const ColdKvLayer* layer);
    bool reading_ = false;
    bool batch_write_ = false;
};

class ColdKvLayer {
public:
    ColdKvLayer(ColdKvPool& pool, uint64_t slot, uint32_t layer, KvFmt format, int64_t context);
    ~ColdKvLayer();
    uint8_t* const* device_table() const { return reinterpret_cast<uint8_t* const*>(device_table_.get()); }
    bool spilled() const { return spilled_ != 0; }
    int write_rows_limit(int64_t first) const;
    struct WriteRange { ColdKvLayer* layer; int64_t first; int count; };
    static void prepare_batch(std::span<const WriteRange> ranges, cudaStream_t stream);
    void prepare_write(int64_t first, int count, cudaStream_t stream);
    void stage_ram_for_prefill(cudaStream_t stream);
    void unstage_ram_for_prefill(cudaStream_t stream);
    bool all_in_vram() const;
    bool prepare_read_all(cudaStream_t stream);
    void prepare_read(int32_t position, const int32_t* selected, int top_k, cudaStream_t stream);
    void finish_read(cudaStream_t stream);
    void trim(int64_t positions);
    void restore_page_ram(uint64_t page, const uint8_t* data, int rows);
    // Hot and prefill copies complete on the stream; keep the pinned destination alive.
    void snapshot_page(uint64_t page, uint8_t* data, int rows, bool allow_missing, cudaStream_t stream);

private:
    friend class ColdKvPool;
    void set_entry(size_t index, uint8_t* address);
    void publish(cudaStream_t stream);
    void stage_reads(cudaStream_t stream);
    void clear_reads();
    void clear_spill(ColdKvPool::Page& page);

    ColdKvPool& pool_;
    uint64_t slot_;
    uint32_t layer_;
    int64_t context_;
    size_t row_bytes_;
    size_t page_bytes_;
    std::vector<uint8_t*> table_;
    std::unique_ptr<uint8_t, decltype(&cudaFree)> device_table_{nullptr, cudaFree};
    std::unique_ptr<ColdKvPool::Mapped> table_upload_;
    cudaEvent_t table_copied_ = nullptr;
    bool table_pending_ = false;
    size_t dirty_first_ = 0, dirty_end_ = 0;
    std::vector<ColdKvPool::Page> pages_;
    std::vector<uint64_t> reads_;
    std::vector<ColdKvPool::Page*> staged_ram_;
    size_t ram_pages_ = 0;
    uint64_t high_ = 0;
    size_t spilled_ = 0;
    uint64_t batch_first_ = 0;
    uint64_t batch_last_ = 0;
};

}  // namespace basalt::models::mistral5
