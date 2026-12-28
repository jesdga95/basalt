#include "models/mistral5/cold_kv.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <stdexcept>
#include <utility>

namespace basalt::models::mistral5 {
namespace {

void require(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("HKV Stage 2: ") + cudaGetErrorString(status));
}

size_t pages_for(int64_t positions) { return (size_t(positions) + kSdsaPageTokens - 1) / kSdsaPageTokens; }

size_t aligned_page_bytes(size_t row_bytes) {
    return (row_bytes * kSdsaPageTokens + 4095) & ~size_t(4095);
}

bool prefill_stage_enabled() {
    const char* value = std::getenv("BASALT_MISTRAL5_SDSA_COLD_KV_PREFILL_STAGE");
    return !value || std::strcmp(value, "0") != 0;
}

}  // namespace

ColdKvPool::Mapped::Mapped(size_t size) : bytes(size) {
    void* h = nullptr;
    require(cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    host = static_cast<uint8_t*>(h);
    void* d = nullptr;
    const auto result = cudaHostGetDevicePointer(&d, host, 0);
    if (result != cudaSuccess) {
        cudaFreeHost(host);
        require(result);
    }
    device = static_cast<uint8_t*>(d);
    std::memset(host, 0, bytes);
}

ColdKvPool::Mapped::~Mapped() { cudaFreeHost(host); }

ColdKvPool::ColdKvPool(std::vector<uint32_t> row_bytes, int top_k, int64_t context, uint64_t budget,
                       uint64_t hot_budget, uint64_t prefill_limit, const char* directory)
    : budget_(budget), hot_budget_(hot_budget), prefill_limit_(prefill_limit), context_(context),
      prefill_stage_enabled_(prefill_stage_enabled()) {
    if (!directory || !*directory) {
        for (const auto bytes : row_bytes) {
            const uint64_t page = aligned_page_bytes(bytes);
            layer_pages_bytes_ += page;
            largest_page_bytes_ = std::max(largest_page_bytes_, page);
        }
        return;
    }
    const auto parent = std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(directory)));
    std::filesystem::create_directories(parent);
    std::random_device random;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const auto path = parent / ("basalt-hkv-" + std::to_string(random()) + "-" + std::to_string(random()));
        auto utf8 = path.u8string();
        if (!std::filesystem::create_directory(path)) continue;
        temporary_ = std::move(utf8);
        break;
    }
    if (temporary_.empty()) throw std::runtime_error("HKV Stage 2: cannot reserve a private NVMe directory");
    try {
        hkv::ColdKvConfig config;
        config.policy = hkv::TierPolicy::NvmeOnly;
        const auto utf8 = (std::filesystem::path(temporary_) / "pages.bin").u8string();
        config.nvme_path.assign(utf8.begin(), utf8.end());
        config.page_tokens = kSdsaPageTokens;
        config.layer_row_bytes = row_bytes;
        disk_ = std::make_unique<hkv::ColdKvStore>(std::move(config));
        std::string err;
        if (!disk_->init(err)) throw std::runtime_error("HKV Stage 2: " + err);
        const uint64_t unique = std::min<uint64_t>(top_k, pages_for(context));
        for (uint32_t layer = 0; layer < row_bytes.size(); ++layer) {
            const uint64_t page = disk_->nvme_page_bytes(layer);
            layer_pages_bytes_ += page;
            largest_page_bytes_ = std::max(largest_page_bytes_, page);
        }
        const uint64_t largest = largest_page_bytes_;
        read_alignment_ = disk_->buffer_alignment();
        const uint64_t minimum = largest * (unique + 1) + read_alignment_ - 1;
        if (budget_ < minimum) {
            // On small RAM budgets, hold complete pages in a reserved part of
            // the decode VRAM budget. RAM only needs a bounded I/O bounce.
            const uint64_t staging = largest * unique;
            read_batch_pages_ = size_t(std::min<uint64_t>(32, budget_ / (4 * largest)));
            if (staging > hot_budget_ || !read_batch_pages_) {
                constexpr uint64_t mib = 1ull << 20;
                throw std::runtime_error("HKV Stage 2: NVMe staging needs at least " +
                                         std::to_string((minimum + mib - 1) / mib) + " MiB of RAM, or " +
                                         std::to_string((staging + mib - 1) / mib) + " MiB of the VRAM budget");
            }
            max_read_pages_ = size_t(unique);
            read_device_bytes_ = staging;
            scratch_ = largest * read_batch_pages_ + read_alignment_ - 1;
        } else {
            // Prefer staging every spilled page of a layer once per prefill
            // chunk when it fits without taking most of the resident RAM.
            max_read_pages_ = size_t(std::min<uint64_t>(pages_for(context), std::max(unique, budget_ / (3 * largest))));
            scratch_ = largest * max_read_pages_ + read_alignment_ - 1;
        }
    } catch (...) {
        disk_.reset();
        std::error_code ignored;
        std::filesystem::remove(std::filesystem::path(temporary_), ignored);
        throw;
    }
}

ColdKvPool::~ColdKvPool() {
    disk_.reset();
    if (!temporary_.empty()) {
        std::error_code ignored;
        std::filesystem::remove(std::filesystem::path(temporary_), ignored);
    }
}

ColdKvPool::Slab::Slab(size_t page_size, size_t pages, Tier location, uint8_t* borrow)
    : bytes(page_size * pages), tier(location), borrowed(borrow != nullptr), page_bytes(page_size) {
    available.reserve(pages);
    for (size_t i = pages; i > 0; --i) available.push_back(i - 1);
    if (tier == Tier::Ram) {
        mapping = std::make_unique<Mapped>(bytes);
        device = mapping->device;
    } else if (borrowed) {
        device = borrow;
    } else {
        const auto status = cudaMalloc(reinterpret_cast<void**>(&device), bytes);
        if (status == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        else require(status);
    }
}

ColdKvPool::Slab::~Slab() {
    if (device && tier != Tier::Ram && !borrowed) cudaFree(device);
}

void ColdKvPool::release_slab(Page& page) {
    Slab* slab = page.slab;
    slab->available.push_back(page.offset / slab->page_bytes);
    page.slab = nullptr;
    if (slab->tier == Tier::Ram) --page.layer->ram_pages_;
    if (--slab->in_use) return;
    switch (slab->tier) {
        case Tier::Ram: pinned_ -= slab->bytes; break;
        case Tier::Hot: hot_allocated_ -= slab->bytes; break;
        case Tier::Prefill:
            prefill_allocated_ -= slab->bytes;
            if (!slab->borrowed) prefill_owned_ -= slab->bytes;
            break;
    }
    slabs_.remove_if([&](const Slab& candidate) { return &candidate == slab; });
}

void ColdKvPool::discard(Page& page) {
    page.layer->set_entry(page.index, nullptr);
    lru_list(page.slab->tier).erase(page.position);
    release_slab(page);
}

std::list<ColdKvPool::Page*>& ColdKvPool::lru_list(Tier tier) {
    if (tier == Tier::Ram) return ram_lru_;
    if (tier == Tier::Hot) return hot_lru_;
    return prefill_lru_;
}

void ColdKvPool::push_lru(Page& page) {
    auto& list = lru_list(page.slab->tier);
    page.position = list.insert(list.end(), &page);
}

void ColdKvPool::touch(Page& page) {
    auto& list = lru_list(page.slab->tier);
    list.splice(list.end(), list, page.position);
}

void ColdKvPool::install_ram(Page& page, Page& ram) {
    ram_lru_.splice(ram_lru_.end(), lru_list(page.slab->tier), page.position);
    release_slab(page);
    page.slab = ram.slab;
    page.offset = ram.offset;
    attach(page);
}

void ColdKvPool::attach(Page& page) {
    page.layer->set_entry(page.index, page.slab->device + page.offset);
}

void ColdKvPool::spill_batch(const ColdKvLayer* writer, uint64_t first, uint64_t last) {
    if (!disk_) throw std::runtime_error("HKV Stage 2: RAM budget exhausted; configure a direct-I/O spill directory");
    std::vector<Page*> victims;
    std::vector<hkv::ColdKvStore::Write> writes;
    for (Page* page : ram_lru_) {
        if ((page->layer == writer && page->index >= first && page->index < last) ||
            (batch_write_ && page->index >= page->layer->batch_first_ && page->index < page->layer->batch_last_))
            continue;
        victims.push_back(page);
        writes.push_back({{page->layer->slot_, 0, page->layer->layer_, page->index}, page->host()});
        if (writes.size() == 32) break;
    }
    if (writes.empty()) throw std::runtime_error("HKV Stage 2: RAM budget cannot hold the active pages");
    std::string err;
    if (!disk_->write_pages(writes, err)) throw std::runtime_error("HKV Stage 2: " + err);
    for (Page* page : victims) {
        page->spilled = true;
        ++page->layer->spilled_;
        ++disk_pages_;
        discard(*page);
    }
}

bool ColdKvPool::allocate(Page& page, size_t bytes, Tier tier) {
    auto it = std::find_if(slabs_.begin(), slabs_.end(), [&](const Slab& candidate) {
        return candidate.tier == tier && candidate.page_bytes == bytes && !candidate.available.empty();
    });
    if (it == slabs_.end()) {
        uint64_t* allocated = &pinned_;
        uint64_t budget = budget_ - scratch_;
        uint8_t* borrowed = nullptr;
        if (tier == Tier::Hot) {
            allocated = &hot_allocated_;
            budget = hot_budget_ - read_device_bytes_;
        } else if (tier == Tier::Prefill) {
            if (loan_left_ >= bytes) {
                borrowed = loan_;
                allocated = nullptr;
                budget = loan_left_;
            } else {
                allocated = &prefill_owned_;
                budget = prefill_external_;
            }
        }
        const size_t max_pages = tier == Tier::Prefill ? 1024 : 256;
        const uint64_t used = allocated ? *allocated : 0;
        const uint64_t remaining = budget > used ? budget - used : 0;
        const size_t count = size_t(std::min<uint64_t>(max_pages, remaining / bytes));
        if (!count) return false;
        slabs_.emplace_front(bytes, count, tier, borrowed);
        it = slabs_.begin();
        if (!it->device) {
            slabs_.pop_front();
            return false;
        }
        if (allocated) *allocated += it->bytes;
        else {
            loan_ += it->bytes;
            loan_left_ -= it->bytes;
        }
        if (tier == Tier::Prefill) prefill_allocated_ += it->bytes;
    }
    page.offset = it->available.back() * bytes;
    it->available.pop_back();
    ++it->in_use;
    page.slab = &*it;
    if (tier == Tier::Ram) ++page.layer->ram_pages_;
    return true;
}

void ColdKvPool::allocate_ram(Page& page, const ColdKvLayer* writer, uint64_t first, uint64_t last) {
    while (!allocate(page, page.layer->page_bytes_, Tier::Ram)) spill_batch(writer, first, last);
}

void ColdKvPool::demote(Page& page, const ColdKvLayer* writer, uint64_t first, uint64_t last, cudaStream_t stream) {
    Page ram;
    ram.layer = page.layer;
    allocate_ram(ram, writer, first, last);
    try {
        require(cudaMemcpyAsync(ram.host(), page.slab->device + page.offset, page.layer->page_bytes_,
                                cudaMemcpyDeviceToHost, stream));
        require(cudaStreamSynchronize(stream));
    } catch (...) {
        release_slab(ram);
        throw;
    }
    install_ram(page, ram);
}

uint64_t ColdKvPool::prefill_stage_reserve(int64_t incoming_rows) const {
    if (!prefill_stage_enabled_) return 0;
    uint64_t largest = 0;
    for (const auto* layer : layers_)
        largest = std::max(largest, uint64_t(layer->ram_pages_) * layer->page_bytes_);

    const uint64_t stage_limit = std::min<uint64_t>(prefill_limit_ / 2, 512ull << 20);
    if (incoming_rows > 0 && largest < stage_limit) {
        const uint64_t pages = pages_for(std::min(incoming_rows, context_));
        const uint64_t hot_free = hot_budget_ - read_device_bytes_ - hot_allocated_;
        const uint64_t write_budget = hot_free + prefill_limit_ - largest;
        if (pages * layer_pages_bytes_ > write_budget) {
            // The shared pool can fill before later layers write. Reserve for
            // a full layer's incoming pages, with at least half left for writes.
            largest += pages * largest_page_bytes_;
        }
    }
    return std::min(largest, stage_limit);
}

void ColdKvPool::begin_prefill(uint64_t available, uint8_t* loan, uint64_t loan_bytes, uint64_t staging_bytes) {
    // Reserve a single contiguous block before handing the rest to prefill writes.
    // Use the existing loan when it fits and keep mapped RAM as the OOM fallback.
    const uint64_t requested = std::min(prefill_limit_, staging_bytes);
    const uint64_t borrowed = std::min(requested, loan_bytes) & ~uint64_t(255);
    const uint64_t external = std::min(requested, available) & ~uint64_t(255);
    if (external > borrowed) {
        uint8_t* buffer = nullptr;
        const auto status = cudaMalloc(reinterpret_cast<void**>(&buffer), external);
        if (status == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        else require(status);
        if (buffer) {
            prefill_stage_owned_.reset(buffer);
            prefill_stage_ = buffer;
            prefill_stage_bytes_ = size_t(external);
            available -= external;
        }
    }
    if (!prefill_stage_ && borrowed) {
        prefill_stage_ = loan;
        prefill_stage_bytes_ = size_t(borrowed);
        loan += borrowed;
        loan_bytes -= borrowed;
    }
    const uint64_t remaining = prefill_limit_ - prefill_stage_bytes_;
    loan_ = loan;
    loan_left_ = size_t(std::min(remaining, loan_bytes));
    prefill_external_ = std::min(remaining - loan_left_, available);
    prefill_budget_ = prefill_stage_bytes_ + loan_left_ + prefill_external_;
}

void ColdKvPool::end_prefill(cudaStream_t stream) {
    if (prefill_allocated_ || prefill_stage_) require(cudaStreamSynchronize(stream));
    prefill_stage_owned_.reset();
    prefill_stage_ = nullptr;
    prefill_stage_bytes_ = 0;
    // Only the temporary slabs must go back. Reserve RAM destinations in
    // one batch when RAM fits, or in chunks when RAM must spill completed copies.
    std::vector<std::pair<Page*, Page>> copies;
    copies.reserve(prefill_lru_.size());
    auto next = prefill_lru_.begin();
    while (next != prefill_lru_.end()) {
        copies.clear();
        try {
            while (next != prefill_lru_.end()) {
                Page* page = *next;
                Page ram;
                ram.layer = page->layer;
                if (!allocate(ram, page->layer->page_bytes_, Tier::Ram)) {
                    if (!copies.empty()) break;
                    allocate_ram(ram, nullptr, 0, 0);
                }
                copies.emplace_back(page, ram);
                ++next;
                require(cudaMemcpyAsync(ram.host(), page->slab->device + page->offset, page->layer->page_bytes_,
                                        cudaMemcpyDeviceToHost, stream));
            }
            require(cudaStreamSynchronize(stream));
        } catch (...) {
            (void) cudaStreamSynchronize(stream);
            for (auto& copy : copies) release_slab(copy.second);
            throw;
        }
        for (auto& [page, ram] : copies) install_ram(*page, ram);
    }
    prefill_budget_ = prefill_external_ = 0;
    loan_ = nullptr;
    loan_left_ = 0;
    publish_tables(stream);
}

void ColdKvPool::read(const Page& page, void* target) {
    std::string err;
    const auto layer = page.layer;
    const auto alignment = disk_->buffer_alignment();
    if (reinterpret_cast<uintptr_t>(target) % alignment == 0) {
        if (!disk_->read_page(layer->slot_, 0, layer->layer_, page.index, target, err))
            throw std::runtime_error("HKV Stage 2: " + err);
    } else {
        std::unique_ptr<void, decltype(&hkv::cold_kv_free_aligned)> aligned(
            hkv::cold_kv_alloc_aligned(layer->page_bytes_), hkv::cold_kv_free_aligned);
        if (!aligned) throw std::bad_alloc();
        if (!disk_->read_page(layer->slot_, 0, layer->layer_, page.index, aligned.get(), err))
            throw std::runtime_error("HKV Stage 2: " + err);
        std::memcpy(target, aligned.get(), layer->row_bytes_ * kSdsaPageTokens);
    }
}

void ColdKvPool::trim(uint64_t slot, int64_t positions) {
    if (!disk_) return;
    std::string err;
    // Keep the complete boundary page on disk. Rewrites preserve its prefix.
    const int64_t boundary = int64_t(pages_for(positions)) * kSdsaPageTokens;
    if (!disk_->trim_after(slot, 0, boundary - 1, err))
        basalt::log::warn("basalt mistral5", "HKV Stage 2: cannot reclaim spill extents: %s", err.c_str());
}

void ColdKvPool::log_stats() const {
    const size_t vram_pages = hot_lru_.size() + prefill_lru_.size();
    const auto stats = disk_ ? disk_->stats() : hkv::ColdKvStats{};
    const uint64_t scratch_bytes = read_buffer_ ? read_buffer_->bytes : 0;
    basalt::log::info("basalt mistral5",
                      "HKV Stage 2: vram_pages=%zu ram_pages=%zu nvme_pages=%llu nvme_reads=%llu "
                      "cold_kv_vram_mib=%.1f cold_kv_ram_mib=%.1f",
                      vram_pages, ram_lru_.size(), (unsigned long long) disk_pages_,
                      (unsigned long long) stats.nvme_page_reads, double(hot_allocated_ + prefill_allocated_ + prefill_stage_bytes_ + (read_device_ ? read_device_bytes_ : 0)) / 1048576.0,
                      double(pinned_ + scratch_bytes) / 1048576.0);
}

ColdKvLayer::ColdKvLayer(ColdKvPool& pool, uint64_t slot, uint32_t layer, KvFmt format, int64_t context)
    : pool_(pool), slot_(slot), layer_(layer), context_(context), row_bytes_(kv_row_bytes(format)),
      page_bytes_(pool.disk_ ? size_t(pool.disk_->nvme_page_bytes(layer)) : aligned_page_bytes(row_bytes_)),
      table_(pages_for(context)), pages_(pages_for(context)) {
    uint8_t* device = nullptr;
    require(cudaMalloc(reinterpret_cast<void**>(&device), table_.size() * sizeof(uint8_t*)));
    device_table_.reset(device);
    dirty_end_ = table_.size();
    pool_.layers_.push_back(this);
}

ColdKvLayer::~ColdKvLayer() {
    if (table_pending_) (void) cudaEventSynchronize(table_copied_);
    if (table_copied_) (void) cudaEventDestroy(table_copied_);
    pool_.layers_.remove(this);
    clear_reads();
    trim(0);
}

void ColdKvLayer::set_entry(size_t index, uint8_t* address) {
    if (table_[index] == address) return;
    table_[index] = address;
    dirty_first_ = std::min(dirty_first_, index);
    dirty_end_ = std::max(dirty_end_, index + 1);
}

void ColdKvLayer::publish(cudaStream_t stream) {
    if (dirty_first_ >= dirty_end_) return;
    if (!table_upload_) {
        auto staging = std::make_unique<ColdKvPool::Mapped>(table_.size() * sizeof(uint8_t*));
        require(cudaEventCreateWithFlags(&table_copied_, cudaEventDisableTiming));
        table_upload_ = std::move(staging);
    }
    // The host mirror can change while this pinned snapshot is in flight.
    // Reuse the snapshot only after the previous copy has consumed it.
    if (table_pending_) {
        require(cudaEventSynchronize(table_copied_));
        table_pending_ = false;
    }
    const size_t offset = dirty_first_ * sizeof(uint8_t*);
    const size_t bytes = (dirty_end_ - dirty_first_) * sizeof(uint8_t*);
    std::memcpy(table_upload_->host + offset, table_.data() + dirty_first_, bytes);
    require(cudaMemcpyAsync(device_table_.get() + offset, table_upload_->host + offset,
                            bytes, cudaMemcpyHostToDevice, stream));
    const auto recorded = cudaEventRecord(table_copied_, stream);
    if (recorded != cudaSuccess) {
        (void) cudaStreamSynchronize(stream);
        require(recorded);
    }
    table_pending_ = true;
    dirty_first_ = table_.size();
    dirty_end_ = 0;
}

void ColdKvPool::publish_tables(cudaStream_t stream) {
    // Allocating a page may evict or demote a page that belongs to another layer.
    for (auto* layer : layers_) layer->publish(stream);
}

void ColdKvLayer::prepare_batch(std::span<const WriteRange> ranges, cudaStream_t stream) {
    if (ranges.empty()) return;
    auto& pool = ranges.front().layer->pool_;
    struct Reset {
        ColdKvPool& pool;
        std::span<const WriteRange> ranges;
        ~Reset() {
            for (const auto& r : ranges) r.layer->batch_last_ = 0;
            pool.batch_write_ = false;
        }
    } reset{pool, ranges};
    pool.batch_write_ = true;
    for (const auto& r : ranges) {
        r.layer->batch_first_ = uint64_t(r.first) / kSdsaPageTokens;
        r.layer->batch_last_ = pages_for(r.first + r.count);
    }
    for (const auto& r : ranges) r.layer->prepare_write(r.first, r.count, stream);
}

int ColdKvLayer::write_rows_limit(int64_t first) const {
    const uint64_t capacity = (pool_.budget_ - pool_.scratch_) / page_bytes_ * kSdsaPageTokens;
    const uint64_t skip = uint64_t(first) % kSdsaPageTokens;
    return int(std::min<uint64_t>(capacity > skip ? capacity - skip : 1, INT32_MAX));
}

void ColdKvLayer::prepare_write(int64_t first, int count, cudaStream_t stream) {
    if (first < 0 || count <= 0 || first > context_ - count)
        throw std::runtime_error("HKV Stage 2: K/V write outside the context");
    const uint64_t start = uint64_t(first) / kSdsaPageTokens, end = pages_for(first + count);
    bool fenced = false;
    high_ = std::max(high_, end);
    for (uint64_t i = start; i < end; ++i) {
        auto& page = pages_[i];
        if (page.slab) {
            pool_.touch(page);
            continue;
        }
        if (!fenced) {
            require(cudaStreamSynchronize(stream));
            fenced = true;
        }
        page.layer = this;
        page.index = i;
        using Tier = ColdKvPool::Tier;
        // A rewritten disk page first restores its prefix in RAM. New pages
        // prefer VRAM; never evict a page in the current write range.
        if (!page.spilled && !pool_.allocate(page, page_bytes_, Tier::Hot) &&
            !pool_.allocate(page, page_bytes_, Tier::Prefill) && pool_.prefill_budget_ == 0) {
            for (auto* candidate : pool_.hot_lru_) {
                if (candidate->slab->page_bytes != page_bytes_ ||
                    (candidate->layer == this && candidate->index >= start && candidate->index < end))
                    continue;
                pool_.demote(*candidate, this, start, end, stream);
                (void) pool_.allocate(page, page_bytes_, Tier::Hot);
                break;
            }
        }
        if (!page.slab) pool_.allocate_ram(page, this, start, end);
        try {
            if (page.spilled) pool_.read(page, page.host());
            else if (page.slab->tier == Tier::Ram) std::memset(page.host(), 0, page_bytes_);
            else if (first > int64_t(i) * kSdsaPageTokens || first + count < int64_t(i + 1) * kSdsaPageTokens)
                require(cudaMemsetAsync(page.slab->device + page.offset, 0, page_bytes_, stream));
            pool_.push_lru(page);
        } catch (...) {
            pool_.release_slab(page);
            throw;
        }
        pool_.attach(page);
        // The old extent is retained until a later rewrite or trim. Any GPU write
        // makes the resident copy authoritative, and eviction writes it back.
        clear_spill(page);
    }
    pool_.publish_tables(stream);
}

void ColdKvLayer::stage_ram_for_prefill(cudaStream_t stream) {
    const size_t limit = std::min(ram_pages_, pool_.prefill_stage_bytes_ / page_bytes_);
    if (!limit) return;
    staged_ram_.reserve(limit);
    for (size_t i = 0; i < high_ && staged_ram_.size() < limit; ++i) {
        auto& page = pages_[i];
        if (page.slab && page.slab->tier == ColdKvPool::Tier::Ram) staged_ram_.push_back(&page);
    }
    std::sort(staged_ram_.begin(), staged_ram_.end(), [](const auto* a, const auto* b) {
        if (a->slab != b->slab) return std::less<ColdKvPool::Slab*>{}(a->slab, b->slab);
        return a->offset < b->offset;
    });
    auto* target = pool_.prefill_stage_;
    for (size_t first = 0; first < staged_ram_.size();) {
        const auto* page = staged_ram_[first];
        size_t end = first + 1;
        while (end < staged_ram_.size() && staged_ram_[end]->slab == page->slab &&
               staged_ram_[end]->offset == page->offset + (end - first) * page_bytes_)
            ++end;
        require(cudaMemcpyAsync(target + first * page_bytes_, page->host(), (end - first) * page_bytes_,
                                cudaMemcpyHostToDevice, stream));
        first = end;
    }
    for (size_t i = 0; i < staged_ram_.size(); ++i)
        set_entry(staged_ram_[i]->index, target + i * page_bytes_);
    publish(stream);
}

bool ColdKvLayer::all_in_vram() const {
    return staged_ram_.size() == ram_pages_ &&
           (!spilled_ || (reads_.size() == spilled_ && pool_.read_device_));
}

void ColdKvLayer::unstage_ram_for_prefill(cudaStream_t stream) {
    if (staged_ram_.empty()) return;
    for (auto* page : staged_ram_) pool_.attach(*page);
    staged_ram_.clear();
    // Kernels still reading the staged pages precede this upload on the same stream.
    // publish() waits before overwriting the pinned snapshot of their page table.
    publish(stream);
}

void ColdKvPool::invalidate_reads(const ColdKvLayer* layer) {
    if (read_layer_ != layer) return;
    read_layer_ = nullptr;
    read_keys_.clear();
    read_slots_.clear();
}

void ColdKvLayer::prepare_read(int32_t position, const int32_t* selected, int top_k, cudaStream_t stream) {
    if (position < 0 || position >= context_ || pool_.reading_)
        throw std::runtime_error("HKV Stage 2: invalid cold read");
    pool_.reading_ = true;
    try {
        const int keys = std::min(position + 1, top_k);
        for (int i = 0; i < keys; ++i) {
            const int32_t key = position < top_k ? i : selected[i];
            if (key < 0 || key > position) throw std::runtime_error("HKV Stage 2: invalid Top-K position");
            const uint64_t n = key / kSdsaPageTokens;
            if (pages_[n].slab) continue;
            if (!pages_[n].spilled) throw std::runtime_error("HKV Stage 2: selected K/V page was not written");
            reads_.push_back(n);
        }
        std::sort(reads_.begin(), reads_.end());
        reads_.erase(std::unique(reads_.begin(), reads_.end()), reads_.end());
        stage_reads(stream);
    } catch (...) {
        clear_reads();
        pool_.invalidate_reads(this);
        throw;
    }
}

bool ColdKvLayer::prepare_read_all(cudaStream_t stream) {
    if (!spilled_ || spilled_ > pool_.max_read_pages_) return false;
    if (pool_.reading_) throw std::runtime_error("HKV Stage 2: nested cold read");
    pool_.reading_ = true;
    try {
        for (uint64_t n = 0; n < high_; ++n)
            if (pages_[n].spilled) reads_.push_back(n);
        stage_reads(stream);
    } catch (...) {
        clear_reads();
        pool_.invalidate_reads(this);
        throw;
    }
    return true;
}

void ColdKvLayer::stage_reads(cudaStream_t stream) {
    if (reads_.empty()) {
        publish(stream);
        return;
    }
    if (reads_.size() > pool_.max_read_pages_) throw std::runtime_error("HKV Stage 2: read staging capacity exceeded");
    if (!pool_.read_buffer_) pool_.read_buffer_ = std::make_unique<ColdKvPool::Mapped>(pool_.scratch_);
    if (pool_.read_device_bytes_ && !pool_.read_device_) {
        uint8_t* device = nullptr;
        require(cudaMalloc(reinterpret_cast<void**>(&device), pool_.read_device_bytes_));
        pool_.read_device_.reset(device);
    }
    if (pool_.read_layer_ != this) {
        pool_.invalidate_reads(pool_.read_layer_);
        pool_.read_keys_.assign(pool_.max_read_pages_, UINT64_MAX);
        pool_.read_layer_ = this;
    }
    auto& buffer = *pool_.read_buffer_;
    const size_t align = pool_.read_alignment_;
    const size_t padding = (align - reinterpret_cast<uintptr_t>(buffer.host) % align) % align;
    std::vector<hkv::ColdKvStore::Read> requests;
    std::vector<size_t> targets;
    std::string err;
    uint8_t* device = pool_.read_device_.get();
    const auto fetch = [&] {
        if (requests.empty()) return;
        if (!pool_.disk_->read_pages(requests, err)) throw std::runtime_error("HKV Stage 2: " + err);
        if (device) {
            // Wait before reusing the bounce addresses, even if a later
            // queued copy in the batch fails.
            cudaError_t status = cudaSuccess;
            for (size_t i = 0; i < targets.size() && status == cudaSuccess; ++i)
                status = cudaMemcpyAsync(device + targets[i] * page_bytes_, requests[i].aligned_rows, page_bytes_,
                                         cudaMemcpyHostToDevice, stream);
            const auto fenced = cudaStreamSynchronize(stream);
            require(status);
            require(fenced);
        }
        requests.clear();
        targets.clear();
    };
    size_t free = 0;
    for (const auto n : reads_) {
        if (pool_.read_slots_.contains(n)) continue;
        while (std::binary_search(reads_.begin(), reads_.end(), pool_.read_keys_[free])) ++free;
        pool_.read_slots_.erase(pool_.read_keys_[free]);
        pool_.read_keys_[free] = n;
        pool_.read_slots_.emplace(n, free);
        const size_t transfer_slot = device ? requests.size() : free;
        requests.push_back({{slot_, 0, layer_, n}, buffer.host + padding + transfer_slot * page_bytes_});
        if (device) {
            targets.push_back(free);
            if (requests.size() == pool_.read_batch_pages_) fetch();
        }
        ++free;
    }
    fetch();
    uint8_t* base = device ? device : buffer.device + padding;
    for (const auto n : reads_) set_entry(n, base + pool_.read_slots_.at(n) * page_bytes_);
    publish(stream);
}

void ColdKvLayer::clear_reads() {
    if (!reads_.empty())
        for (const uint64_t n : reads_) set_entry(n, nullptr);
    reads_.clear();
    pool_.reading_ = false;
}

void ColdKvLayer::finish_read(cudaStream_t stream) {
    const auto status = reads_.empty() ? cudaSuccess : cudaStreamSynchronize(stream);
    clear_reads();
    require(status);
    publish(stream);
}

void ColdKvLayer::trim(int64_t positions) {
    pool_.invalidate_reads(this);
    const uint64_t keep = pages_for(positions);
    for (uint64_t i = keep; i < high_; ++i) {
        auto& page = pages_[i];
        if (page.slab) pool_.discard(page);
        clear_spill(page);
    }
    high_ = std::min(high_, keep);
}

void ColdKvLayer::clear_spill(ColdKvPool::Page& page) {
    if (!page.spilled) return;
    if (pool_.read_layer_ == this) {
        const auto cached = pool_.read_slots_.find(page.index);
        if (cached != pool_.read_slots_.end()) {
            pool_.read_keys_[cached->second] = UINT64_MAX;
            pool_.read_slots_.erase(cached);
        }
    }
    page.spilled = false;
    --spilled_;
    --pool_.disk_pages_;
}

void ColdKvLayer::restore_page_ram(uint64_t n, const uint8_t* data, int rows) {
    if (rows <= 0 || rows > kSdsaPageTokens || n >= pages_.size() ||
        n * kSdsaPageTokens + uint64_t(rows) > uint64_t(context_))
        throw std::runtime_error("HKV Stage 2: K/V restore outside the context");
    auto& page = pages_[n];
    if (page.slab && page.slab->tier != ColdKvPool::Tier::Ram) pool_.discard(page);
    if (page.slab) {
        pool_.touch(page);
    } else {
        page.layer = this;
        page.index = n;
        pool_.allocate_ram(page, this, n, n + 1);
        try {
            pool_.push_lru(page);
        } catch (...) {
            pool_.release_slab(page);
            throw;
        }
        pool_.attach(page);
    }
    const size_t bytes = size_t(rows) * row_bytes_;
    std::memcpy(page.host(), data, bytes);
    // A conversation image owns the whole page, including any unused tail.
    std::memset(page.host() + bytes, 0, page_bytes_ - bytes);
    clear_spill(page);
    high_ = std::max(high_, n + 1);
}

void ColdKvLayer::snapshot_page(uint64_t n, uint8_t* data, int rows, bool allow_missing, cudaStream_t stream) {
    const auto& page = pages_.at(n);
    const size_t bytes = size_t(rows) * row_bytes_;
    if (page.slab && page.slab->tier == ColdKvPool::Tier::Ram) {
        std::memcpy(data, page.host(), bytes);
    } else if (page.slab) {
        require(cudaMemcpyAsync(data, page.slab->device + page.offset, bytes, cudaMemcpyDeviceToHost, stream));
    } else if (page.spilled) {
        std::unique_ptr<void, decltype(&hkv::cold_kv_free_aligned)> aligned(
            hkv::cold_kv_alloc_aligned(page_bytes_), hkv::cold_kv_free_aligned);
        if (!aligned) throw std::bad_alloc();
        pool_.read(page, aligned.get());
        std::memcpy(data, aligned.get(), bytes);
    } else if (allow_missing) {
        std::memset(data, 0, bytes);
    } else {
        throw std::runtime_error("HKV Stage 2: missing K/V page while saving a conversation");
    }
}

}  // namespace basalt::models::mistral5
