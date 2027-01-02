// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

namespace detail {

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err,
    const std::vector<uint64_t>* expert_bytes) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    if (expert_bytes != nullptr && expert_bytes->size() != count) {
        err = "FileExpertSource: the per-expert sizes do not match the expert geometry";
        return false;
    }
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            const uint64_t b = expert_bytes != nullptr ? (*expert_bytes)[index] : blob_bytes;
            if (b == 0) {
                err = "FileExpertSource: cache complement expert has zero size";
                return false;
            }
            if (bytes > std::numeric_limits<uint64_t>::max() - b) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += b;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t choose_resident_room(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                             int64_t lend_from, uint64_t spare_bytes, bool& spares_fit) {
    spares_fit = spare_bytes > 0 && base_bytes <= budget && spare_bytes <= budget - base_bytes;
    return choose_resident_keep_from(slot_bytes, base_bytes, spares_fit ? budget - spare_bytes : budget, lend_from);
}

int64_t select_victim_reserve(const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
                              const std::vector<int32_t>& pair_slot, const std::vector<int64_t>& quota,
                              int64_t lo, int64_t hi, std::vector<char>& reserved) {
    reserved.assign(primary_gpu_pairs.size(), 0);
    if (lo >= hi) return 0;
    int64_t marked = 0;
    std::vector<std::pair<int32_t, size_t>> cand;
    for (size_t layer = 0; layer < quota.size(); ++layer) {
        if (quota[layer] <= 0) continue;
        cand.clear();
        for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
            if (primary_gpu_pairs[i].first == (int32_t) layer && pair_slot[i] >= lo && pair_slot[i] < hi)
                cand.emplace_back(pair_slot[i], i);
        std::sort(cand.begin(), cand.end(),
                  [](const std::pair<int32_t, size_t>& a, const std::pair<int32_t, size_t>& b) {
                      return a.first > b.first;
                  });
        for (int64_t q = 0; q < quota[layer] && q < (int64_t) cand.size(); ++q) {
            reserved[cand[(size_t) q].second] = 1;
            ++marked;
        }
    }
    return marked;
}

uint64_t budget_lend_room(uint64_t budget_bytes, uint64_t complement_bytes) {
    return budget_bytes > 0 && budget_bytes >= complement_bytes ? budget_bytes : 0;
}

uint64_t complement_lend_room(bool derived_roof, bool peer_start, uint64_t budget_bytes, uint64_t complement_bytes) {
    (void) derived_roof;
    (void) peer_start;
    return budget_lend_room(budget_bytes, complement_bytes);
}

uint64_t pinned_arena_roof(uint64_t room, uint64_t total_ram) {
    return total_ram > 0 ? std::min(room, total_ram * kPinnedArenaRoofPercent / 100) : room;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

int home_region_find(const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes) {
    for (size_t i = 0; i < regions.size(); ++i) {
        const HomeRegion& r = regions[i];
        if (off >= r.base && off - r.base <= r.bytes && bytes <= r.bytes - (off - r.base)) return (int) i;
    }
    return -1;
}

bool home_region_used(const HomeRegion& r, const std::vector<uint64_t>& offsets) {
    for (const uint64_t o : offsets)
        if (o != kNoCacheComplement && o >= r.base && o - r.base < r.bytes) return true;
    return false;
}

}  // namespace detail

// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::FileExpertSource() = default;
FileExpertSource::~FileExpertSource() { close(); }

bool FileExpertSource::open(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = basalt::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
        layout.fmt.size() != (size_t) n_layers) {
        err = "FileExpertSource: the native expert layout is incomplete";
        return false;
    }
    // v8: the exact per-expert sizes and offsets, [layer * n_expert + expert]; empty for a uniform model
    const bool per_expert = !layout.expert_bytes.empty();
    std::vector<uint64_t> expert_bytes, expert_off;
    if (per_expert) {
        if (layout.expert_bytes.size() != (size_t) n_layers || layout.expert_off.size() != (size_t) n_layers) {
            err = "FileExpertSource: the native expert layout is incomplete";
            return false;
        }
        expert_bytes.assign((size_t) n_layers * (size_t) n_expert, 0);
        expert_off.assign((size_t) n_layers * (size_t) n_expert, 0);
    }
    uint64_t at = 0;
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const size_t i = (size_t) layer;
        const uint64_t bytes = layout.bytes[i];
        if (layout.offset[i] != at || bytes == 0 || (!layout.has_per_expert(layer) && bytes != (uint64_t) layout.fmt[i].bytes)) {
            err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
            return false;
        }
        layer_offsets[i] = layout.offset[i];
        layer_blob_bytes[i] = bytes;
        if (per_expert && layout.has_per_expert(layer)) {
            uint64_t sum = 0;
            for (int64_t e = 0; e < n_expert; ++e) {
                const uint64_t b = layout.blob_size(layer, e);
                if (b == 0 || b > bytes || layout.blob_offset(layer, e) != at + sum) {
                    err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer) +
                          " expert " + std::to_string(e);
                    return false;
                }
                expert_bytes[i * (size_t) n_expert + (size_t) e] = b;
                expert_off[i * (size_t) n_expert + (size_t) e] = sum;
                sum += b;
            }
            if (sum > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            at += sum;
        } else {
            if (bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
                err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
                return false;
            }
            const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
            if (at > want || layer_bytes > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            if (per_expert) {
                for (int64_t e = 0; e < n_expert; ++e) {
                    expert_bytes[i * (size_t) n_expert + (size_t) e] = bytes;
                    expert_off[i * (size_t) n_expert + (size_t) e] = (uint64_t) e * bytes;
                }
            }
            at += layer_bytes;
        }
    }
    if (at != want) {
        err = "FileExpertSource: the native expert layout has an inconsistent size";
        return false;
    }
    const std::string& path = experts.path;
    auto file = experts.file ? experts.file : platform::OpenedFile::open(path);
    if (!file) { err = "FileExpertSource: cannot open " + path; return false; }
    const uint64_t fsize = file->size();
    // a whole file is exactly the experts; a section must be, and lie inside the file
    const uint64_t have = experts.bytes != 0 ? experts.bytes : fsize;
    if (have != want || experts.offset > fsize || have > fsize - experts.offset) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) have,
                      (unsigned long long) want);
        err = buf;
        return false;
    }
    platform::MapOptions mo;
    mo.offset = experts.offset;
    mo.bytes = want;
    mo.shared = true;
    std::string map_err;
    auto view_map = platform::MappedFile::open_ro_fd(file->fd(), path, &map_err, mo);
    if (!view_map) { err = "FileExpertSource: " + map_err; return false; }
    file_ = std::move(file);
    path_ = path;
    view_ = std::move(*view_map);
    file_off_ = experts.offset;
    base_ = view_.data();
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    expert_bytes_ = std::move(expert_bytes);
    expert_off_ = std::move(expert_off);
    return true;
}

void FileExpertSource::close() {
    // Keep a concurrent advice request from starting another worker until the source is closed.
    std::lock_guard<std::mutex> g(advise_mu_);
    advise_worker_.reset();   // stop and join before clearing the source buffers
    repin_join();
    if (complement_arena_ != nullptr) {
        if (complement_allocation_.allocation_pinned()) complement_allocation_.reset();
        else if (complement_pinned_ && !complement_partial_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_partial_) unregister_complement();
            if (complement_locked_ > 0)
                basalt::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
            if (complement_shared_.valid()) complement_shared_.close();
            else if (complement_allocation_.data()) complement_allocation_.reset();
            else basalt::platform::free_aligned(complement_arena_);
        }
    }
    if (top_arena_ != nullptr) {
        if (top_pinned_) (void) cudaFreeHost(top_arena_);
        else {
            if (top_locked_ > 0) basalt::platform::unlock_resident(top_arena_, top_locked_);
            std::free(top_arena_);
        }
    }
    for (const detail::HomeRegion& r : homes_) {
        if (r.pinned) (void) cudaFreeHost(r.arena);
        else {
            if (r.locked > 0) basalt::platform::unlock_resident(r.arena, r.locked);
            std::free(r.arena);
        }
    }
    homes_.clear();
    homes_pending_.clear();
    homes_next_ = 0;
    top_arena_ = nullptr;
    top_device_ = nullptr;
    top_bytes_ = top_locked_ = 0;
    top_pinned_ = false;
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchanges_ = 0;
    spare_free_.clear();
    spare_cap_.clear();
    std::free(logi_scratch_);
    logi_scratch_ = nullptr;
    logical_mode_ = false;
    logi_off_.clear();
    logi_free_.clear();
    logi_cap_.clear();
    logi_home_region_.clear();
    logi_home_off_.clear();
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_slice_at_.clear();
    complement_slice_dev_.clear();
    complement_bytes_ = 0;
    arena_kind_ = ArenaKind::PrivatePacked;   // no backing selected any more
    complement_offsets_.clear();
    complement_pinned_ = false;
    unpinned_ = false;
    pin_units_.clear();
    pin_state_.reset();
    complement_partial_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    complement_quota_reserved_ = 0;
    complement_quota_hi_ = 0;
    complement_backed_top_ = 0;
    complement_reserved_.clear();
    ram_reads_.store(0);
    file_read_bytes_.store(0);
    file_us_.store(0);
    basalt::platform::ram_guard_reclaim_view(nullptr, 0);   // before the view is unmapped
    view_.reset();
    file_.reset();
    path_.clear();
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    file_off_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    expert_bytes_.clear();
    expert_off_.clear();
    reads_.store(0, std::memory_order_relaxed);
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) basalt::kernels::cpu::expert_layout().blob_size(layer, expert));
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) blob_bytes_at(layer, expert));
    return true;
}

bool plan_cache_slots(LoadPlan& plan, ExpertSource& src, ExpertCache& cache, int device, const std::pair<int32_t, int32_t>* pairs,
                      const int32_t* slots, int64_t n, std::string& err) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    for (int64_t i = 0; i < n; ++i) {
        const auto [layer, expert] = pairs[i];
        uint8_t* dst = cache.device_slot(slots[i]);
        if (dst == nullptr) {
            err = "ExpertCache::fill_slot: slot " + std::to_string(slots[i]) + " is outside the arena";
            return false;
        }
        LoadItem it;
        it.bytes = lay.blob_size(layer, expert);
        it.dev = dst;
        it.device = device;
        int fd = -1;
        uint64_t off = 0;
        if (src.file_extent(layer, expert, fd, off)) {
            it.file = plan.file_fd(fd);
            it.off = off;
        } else {   // held in RAM already: copied to the card after the pass's reads, counted on the card it lands on
            it.from = src.blob(layer, expert);
            if (it.from == nullptr) {
                err = "expert blob " + std::to_string(layer) + "/" + std::to_string(expert) + " is not readable";
                return false;
            }
        }
        plan.add(it);
    }
    cache.note_filled(n);
    return true;
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if (base_ == nullptr || !basalt::platform::read_ahead_enabled()) return false;
    if (pairs == nullptr || n <= 0) return true;
    struct Range {
        const uint8_t* addr;
        uint64_t bytes;
    };
    std::vector<Range> ranges;
    ranges.reserve((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        // an expert held in RAM is not read from the file
        if (complement_ready_ && complement_offsets_[(size_t) l * (size_t) n_expert_ + (size_t) e] != kNoComplement)
            continue;
        if (const uint8_t* b = mapped_blob(l, e)) ranges.push_back({b, blob_bytes_at(l, e)});
    }
    if (ranges.empty()) return true;
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.addr < b.addr; });
    std::vector<const void*> addrs;
    std::vector<uint64_t> sizes;
    addrs.reserve(ranges.size());
    sizes.reserve(ranges.size());
    for (const Range& r : ranges) {
        if (!addrs.empty() && addrs.back() == r.addr) {
            if (r.bytes > sizes.back()) sizes.back() = r.bytes;
            continue;
        }
        addrs.push_back(r.addr);
        sizes.push_back(r.bytes);
    }
    basalt::platform::advise_willneed(addrs.data(), sizes.data(), addrs.size());
    return true;
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (int64_t l = 0; l < n_layers_; ++l) {
        if (expert_bytes_.empty()) total += layer_blob_bytes_[(size_t) l] * (uint64_t) n_expert_;
        else
            for (int64_t e = 0; e < n_expert_; ++e) total += expert_bytes_[(size_t) l * (size_t) n_expert_ + (size_t) e];
    }
    return total;
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = blob_bytes_at(layer, expert);
    if (complement_ready_) {
        const uint8_t* held = complement_offsets_[index] != kNoComplement
                                  ? host_at(complement_offsets_[index], bytes) : nullptr;
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

bool FileExpertSource::file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const {
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr || !file_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    // a blob held in RAM (the complement, or a staged exchange) is not read from the file
    if (complement_ready_ && (complement_offsets_[index] != kNoComplement || (!override_.empty() && override_[index] != nullptr)))
        return false;
    fd = file_->fd();
    offset = file_off_ + (uint64_t) (b - base_);
    return true;
}

bool FileExpertSource::file_extent_logical(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const {
    if (!logical_mode_) return file_extent(layer, expert, fd, offset);
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    // The mirror holds no place: counts as file-served, as a private replica's packed plan would.
    // (fd/offset are left untouched; policy callers consult this only as the served-from predicate.)
    return !has_resident_logical(layer, expert);
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = blob_bytes_at(layer, expert);
    const uint64_t offset = blob_off_at(layer, expert);
    if (blob_bytes == 0 || offset > mapped_bytes_ || blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    LoadPlan reads;
    if (!plan_cache_complement(reads, cache, err, pin, additional_gpu_pairs, lend_from_slot, headroom_bytes, budget_bytes, rank))
        return false;
    Loader loader;
    if (!loader.run(reads, err)) {
        release_complement();
        return false;
    }
    return finish_complement(loader.unbuffered(), err);
}

void FileExpertSource::pin_landed_complement() {
    PendingComplement& pc = pending_complement_;
    if (!pc.pin_after_reads) return;
    pc.pin_after_reads = false;
    void* arena = complement_arena_;
    const uint64_t bytes = complement_bytes_;
    const uint8_t* device = nullptr;
    uint64_t partial_pin = 0, locked = 0, lock_off = 0;
    std::vector<uint64_t> slice_at;
    std::vector<const uint8_t*> slice_dev;
    std::string& note = pc.note;
    const auto reg_t0 = std::chrono::steady_clock::now();
    if (pc.register_arena) {
        // The private complement pins slice-first: a single whole-range registration of a multi-GiB arena can
        // stall inside the driver under memory pressure, while the ~1 GiB slices in pc.bounds progress one by
        // one. The shared arena keeps the whole-range attempt.
        RamPin rp = complement_shared_.valid()
                        ? pin_ram(arena, complement_shared_.capacity(), bytes, pc.bounds, /*mapped=*/true, &device)
                        : pin_ram(complement_allocation_, pc.bounds, /*mapped=*/true, &device, /*slice_first=*/true);
        if (rp.allocation_backed) {
            partial_pin = bytes;
            note = "CUDA-pinned through host VMM";
        } else {
            partial_pin = std::min(bytes, rp.registered_bytes);
            lock_off = rp.lock_off;
            locked = rp.locked_bytes;
            slice_at = std::move(rp.slice_starts);
            slice_dev = std::move(rp.slice_devices);
            if (rp.sliced || rp.capped) {
                note = "registered " + std::to_string(partial_pin >> 20) + " MiB in " +
                       std::to_string(slice_at.size()) + " ranges";
                if (rp.capped) note += "; " + rp.cap_why;
                if (!rp.refused.empty()) note += "; CUDA registration refused (" + rp.refused + ")";
            } else if (device != nullptr) {
                note = "page-locked and mapped";
            } else {
                note = "page-locking refused (" + rp.refused + ")";
            }
            if (!rp.lock_note.empty()) note += "; " + rp.lock_note;
        }
    } else {
        // no memory the driver could register: the copy is locked in the working set instead
        const basalt::platform::LockResult lr = basalt::platform::lock_resident((uint8_t*) arena, bytes);
        locked = lr.locked_bytes;
        note += (note.empty() ? "" : "; ") + lr.note;
    }
    pc.register_arena = false;
    pc.reg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - reg_t0).count();
    complement_device_ = device;
    complement_slice_at_ = std::move(slice_at);
    complement_slice_dev_ = std::move(slice_dev);
    complement_pinned_ = partial_pin > 0 && bytes > 0;
    complement_pin_limit_ = partial_pin;
    complement_partial_ = partial_pin > 0;
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
}

uint64_t FileExpertSource::pin_pending() const {
    const PendingComplement& pc = pending_complement_;
    if (!pc.pin_after_reads || !pc.register_arena) return 0;
    if (complement_shared_.valid()) return complement_shared_.capacity();
    return complement_allocation_.needs_registration() ? complement_allocation_.capacity() : 0;
}

const uint8_t* FileExpertSource::host_at(uint64_t off, uint64_t bytes) const {
    if (off < complement_bytes_)
        return complement_host_ != nullptr && bytes <= complement_bytes_ - off ? complement_host_ + (size_t) off : nullptr;
    const uint64_t o2 = off - complement_bytes_;
    if (off >= homes_start() && !homes_.empty()) {
        const int r = detail::home_region_find(homes_, off, bytes);
        return r < 0 ? nullptr : (const uint8_t*) homes_[(size_t) r].arena + (size_t) (off - homes_[(size_t) r].base);
    }
    return top_arena_ != nullptr && o2 <= top_bytes_ && bytes <= top_bytes_ - o2 ? (const uint8_t*) top_arena_ + (size_t) o2
                                                                                 : nullptr;
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = blob_bytes_at(layer, expert);
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = complement_offsets_[index] != kNoComplement
                     ? host_at(complement_offsets_[index], bytes) : nullptr;
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        result = mapped_blob(layer, expert);
        if (result != nullptr)
            file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) reads_.fetch_add(1, std::memory_order_relaxed);
    return result;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_offsets_[index] != kNoComplement)
        return host_at(complement_offsets_[index], blob_bytes_at(layer, expert));
    return !override_.empty() ? override_[index] : nullptr;
}

// A helper thread issues the read-ahead so the caller never waits on the kernel.  The queue is bounded; a request
// that does not fit is dropped (the pages are then read on first touch, as without the advice).
struct FileExpertSource::AdviseWorker {
    explicit AdviseWorker(const FileExpertSource* s) : src(s), th([this] { run(); }) {}
    ~AdviseWorker() {
        { std::lock_guard<std::mutex> g(mu); stop = true; }
        cv.notify_one();
        th.join();
    }
    void run() {
        std::vector<std::pair<int32_t, int32_t>> batch;
        for (;;) {
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [this] { return stop || !q.empty(); });
                if (q.empty() && stop) return;
                batch.swap(q);
            }
            (void) src->advise_pairs(batch.data(), (int64_t) batch.size());
            batch.clear();
        }
    }
    static constexpr size_t kMaxQueued = 512;
    const FileExpertSource* src;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::pair<int32_t, int32_t>> q;
    bool stop = false;
    std::thread th;
};

void FileExpertSource::advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const {
    if (ids == nullptr || n <= 0 || !basalt::platform::read_ahead_enabled()) return;
    std::lock_guard<std::mutex> wg(advise_mu_);
    if (base_ == nullptr) return;
    if (!advise_worker_) advise_worker_.reset(new AdviseWorker(this));
    AdviseWorker& w = *advise_worker_;
    {
        std::lock_guard<std::mutex> g(w.mu);
        if (w.q.size() + (size_t) n > AdviseWorker::kMaxQueued) return;
        for (int64_t i = 0; i < n; ++i) w.q.emplace_back((int32_t) layer, ids[i]);
    }
    w.cv.notify_one();
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size() || complement_offsets_[index] == kNoComplement) return false;
    const uint64_t bytes = blob_bytes_at(layer, expert);
    if (complement_offsets_[index] >= homes_start()) {
        const int r = detail::home_region_find(homes_, complement_offsets_[index], bytes);
        return r >= 0 && homes_[(size_t) r].pinned;
    }
    if (complement_offsets_[index] >= complement_bytes_) return top_pinned_;
    if (unpinned_ || !complement_pinned_ || complement_host_ == nullptr) return false;
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           complement_offsets_[index] + bytes <= complement_pin_limit_;
}

bool FileExpertSource::pinned_logical(int64_t layer, int64_t expert) const {
    if (!logical_mode_) return pinned(layer, expert);
    // The private packed place is pinned only under a whole-arena pin (pin limit covering the
    // arena; complement_partial_ merely marks that some pinning is present). Partial pins prefix
    // the packed and canonical layouts differently, so they report unpinned: the conservative
    // answer wherever this gates a DMA (post-launch copies, async loan returns, PCIe eligibility).
    if (unpinned_ || !complement_pinned_ || complement_pin_limit_ < complement_bytes_ ||
        complement_host_ == nullptr)
        return false;
    // Membership alone must not authorize a DMA: the actual backing place (canonical, home or
    // top-up) has to be pinned too, exactly as pinned() checks the private place.
    return has_resident_logical(layer, expert) && pinned(layer, expert);
}

bool FileExpertSource::pcie_layer_logical(int64_t layer) const {
    // The first expert may be absent from the packed plan even when other experts have mapped slices.
    if (logical_mode_ && (unpinned_ || !complement_pinned_ || complement_pin_limit_ < complement_bytes_)) return false;
    return pcie_layer(layer);
}

uint64_t FileExpertSource::pinned_bytes_logical() const {
    if (!logical_mode_) return pinned_bytes();
    // Whole-pin: the private gate compares arena spans (pinned span vs resident span), padding
    // included, so answer with the canonical arena span; partial pins pin nothing logically.
    if (complement_pinned_ && !unpinned_ && complement_pin_limit_ >= complement_bytes_)
        return resident_bytes();
    uint64_t total = 0;
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e)
            if (pinned_logical(l, e)) total += blob_bytes_at(l, e);
    return total;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert)) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t off = complement_offsets_[index];
    if (off >= homes_start()) {
        const int r = detail::home_region_find(homes_, off, blob_bytes_at(layer, expert));
        return r >= 0 && homes_[(size_t) r].device != nullptr
                   ? homes_[(size_t) r].device + (size_t) (off - homes_[(size_t) r].base)
                   : nullptr;
    }
    if (off >= complement_bytes_)
        return top_device_ != nullptr ? top_device_ + (size_t) (off - complement_bytes_) : nullptr;
    if (!complement_slice_at_.empty())
        return ram_pin_alias(complement_slice_at_, complement_slice_dev_, off);
    return complement_device_ != nullptr ? complement_device_ + (size_t) off : nullptr;
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (layer < 0 || layer >= n_layers_) return false;
    if (complement_ready_) {
        if (complement_pinned_ && !unpinned_ && complement_host_ != nullptr) {
            if (!complement_slice_at_.empty()) {
                if (complement_slice_at_.size() == complement_slice_dev_.size()) {
                    for (const uint8_t* dev : complement_slice_dev_)
                        if (dev != nullptr) return true;
                }
            } else if (complement_device_ != nullptr) {
                return true;
            }
        }
        if (top_pinned_ && top_device_ != nullptr) return true;
        for (const detail::HomeRegion& r : homes_)
            if (r.pinned && r.device != nullptr) return true;
    }
    return false;
}

}  // namespace basalt::core
