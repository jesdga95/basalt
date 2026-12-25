// src/core/expert_tier_low_ram.cpp - ExpertTier with --low-ram: a decode window's file experts computed on the card, the
// next layer's forecast sent ahead over the bus or read ahead, and refills in page-padded RAM places.

#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

uint64_t ExpertTier::ram_bytes() const {
    if (ram_.empty() || cover_ <= 0) return 0;
    uint64_t n = 0;
    for (int l = 0; l < n_layers_; ++l)
        n += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                 ? ram_compact_span_[(size_t) l]
                 : (uint64_t) (cover_ + ((!spare_.empty() && spare_[(size_t) l] >= 0) ? 1 : 0) +
                               (late_e_.empty() ? 0 : s_.late_places)) *
                       s_.layers[(size_t) l].blob_bytes;
    return n;
}

// low_ram maps the pack only when a pick finds every RAM place of its layer taken by the same window.
void ExpertTier::map_late() const {
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    if (file_.data() != nullptr) return;
    std::string err;
    auto mf = platform::MappedFile::open_ro(s_.path, &err);
    if (mf) const_cast<ExpertTier*>(this)->file_ = std::move(*mf);
    else basalt::log::error(s_.area.c_str(), "cannot map the pack: %s", err.c_str());
}

// A copies-only tier never swaps a GPU home out. Spend its spare on padding the RAM
// places instead, so an unbuffered refill can land a whole number of pages in place. With late_places the spare swaps the
// card's only copies out, and those places share the tier's stride.
uint64_t ExpertTier::refill_stride(int layer) const {
    if (!s_.low_ram || s_.late_places > 0 || !homes_.file || homes_.main || homes_.peer || !cover_) return 0;
    constexpr uint64_t a = platform::DirectFile::alignment();
    const auto& el = s_.layers[(size_t) layer];
    if (has_per_expert(layer) || (s_.range.offset + el.offset) % a || el.blob_bytes % 256) return 0;
    const uint64_t stride = (el.blob_bytes + 2 * (a - 1)) / a * a;
    return stride - el.blob_bytes <= el.blob_bytes / cover_ ? stride : 0;
}

/// The read of an expert into its RAM place, rounded out to whole pages when the place has room for them.
core::FileReads::Blob ExpertTier::blob_read(int layer, int e) {
    const uint64_t stride = refill_stride(layer);
    const uint64_t off = blob_off_at(layer, e), bytes = blob_bytes_at(layer, e);
    uint8_t* dst = ram_ptr(layer, e);
    constexpr uint64_t a = platform::DirectFile::alignment();
    const uint64_t skip = off % a, len = (skip + bytes + a - 1) / a * a;
    if (stride && len <= stride && off - skip + len <= s_.range.offset + s_.range.size()) return {off - skip, len, dst - skip};
    return {off, bytes, dst};
}

bool ExpertTier::finish_ahead(Ahead& a, std::string& err) {
    if (a.reads.wait(err)) return true;
    tier_failed_ = true;   // a place named its expert before the bytes came
    return false;
}

bool ExpertTier::await_layer_reads(int layer, std::string& err) {
    bool ok = await_reads(err);
    for (Ahead& a : ahead_)
        if (a.layer == layer) ok = finish_ahead(a, err) && ok;
    return ok;
}

// With late_places RAM and the card's copies need not hold the same experts: the first to leave RAM for a file expert is one
// the card holds too (-1: none). A promotion that replaces the card's copy later brings it back, as it does a home.
int ExpertTier::spare_copy(int layer, const int32_t* ids, int k) const {
    if (late_e_.empty()) return -1;
    const size_t base = (size_t) layer * n_expert_;
    int best = -1;
    for (int e = 0; e < n_expert_; ++e) {
        const int32_t s = res_[base + e];
        if (s < 0 || ram_idx_[base + e] < 0 || busy_[(size_t) s] || std::find(ids, ids + k, e) != ids + k) continue;
        if (best < 0 || stamp_[base + e] > stamp_[base + best]) best = e;   // the card keeps its most recent longest
    }
    return best;
}

// Before the slots beside the base arena close: what only they hold goes to RAM, over the experts used longest ago.
void ExpertTier::save_copies() {
    if (late_e_.empty() || tier_failed_) return;
    const int64_t nb = base_slots();
    bool ok = true;
    for (int l = 0; l < n_layers_ && ok; ++l) {
        const size_t base = (size_t) l * n_expert_;
        std::vector<std::pair<uint64_t, int>> old;   // RAM's by age
        for (int e = 0; e < n_expert_; ++e)
            if (ram_idx_[base + e] >= 0) old.push_back({stamp_[base + e], e});
        std::sort(old.begin(), old.end());
        size_t at = 0;
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; s < nb + (int64_t) (l + 1) * ext_per_layer_ && ok; ++s) {
            const int32_t e = owner_[(size_t) s];
            if (e < 0 || ram_idx_[base + e] >= 0) continue;
            if (at >= old.size() || old[at].first >= stamp_[base + e]) continue;   // RAM's are all more recent
            const int out = old[at++].second;
            ram_idx_[base + e] = std::exchange(ram_idx_[base + out], -1);
            ok = cudaMemcpyAsync(ram_ptr(l, e), slot_ptr((int32_t) s), (size_t) blob_bytes_at(l, e), cudaMemcpyDeviceToHost, out_stream_) == cudaSuccess;
        }
    }
    if (cudaStreamSynchronize(out_stream_) != cudaSuccess || !ok) {
        basalt::log::error(s_.area.c_str(), "cannot bring the card's experts back to RAM");
        tier_failed_ = true;
    }
}

int ExpertTier::read_late(int layer, LateRead* x, int n) {
    const int places = s_.late_places;
    const size_t base = (size_t) layer * places;
    ++late_visit_;
    late_blobs_.clear();
    late_slots_.clear();
    n = std::min({n, places, (int) kMaxK});
    std::vector<int> missing;
    for (int i = 0; i < n; ++i) {
        x[i].at = nullptr;
        x[i].state = nullptr;
        for (int p = 0; p < places && !x[i].at; ++p)
            if (late_e_[base + p] == x[i].expert) {
                late_use_[base + p] = late_visit_;
                x[i].at = place_ptr(layer, late_at_[base + p]);
            }
        if (x[i].at) ++late_hit_;
        else missing.push_back(i);
    }
    for (int i : missing) {
        int p = 0;
        for (int q = 1; q < places; ++q)
            if (late_use_[base + q] < late_use_[base + p]) p = q;
        const int e = x[i].expert;
        uint8_t* at = place_ptr(layer, late_at_[base + p]);
        late_e_[base + p] = e;
        late_use_[base + p] = late_visit_;
        FileReads::ReadState* state = &late_states_[late_blobs_.size()];
        late_blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e), at, state});
        late_slots_.push_back((int) base + p);
        x[i].at = at;
        x[i].state = state;
    }
    late_read_ += (int64_t) late_blobs_.size();
    if (!late_blobs_.empty()) late_file_.start(late_blobs_);
    return n;
}

bool ExpertTier::wait_late(std::string& err) {
    if (late_file_.wait(err)) return true;
    for (int p : late_slots_) late_e_[(size_t) p] = -1;
    return false;
}

// An expert the CPU share read joins the RAM tier where it lies; `victim` leaves the tier for the same kind of place.
bool ExpertTier::take_late(int layer, int e, int victim) {
    if (late_e_.empty()) return false;
    const size_t lo = (size_t) layer * s_.late_places, base = (size_t) layer * n_expert_;
    for (size_t p = lo; p < lo + (size_t) s_.late_places; ++p) {
        if (late_e_[p] != e) continue;
        std::swap(ram_idx_[base + victim], late_at_[p]);
        ram_idx_[base + e] = std::exchange(ram_idx_[base + victim], -1);
        late_e_[p] = victim;
        late_use_[p] = 0;   // the first to go
        ++late_kept_;
        return true;
    }
    return false;
}

void ExpertTier::read_ahead(int layer, const int32_t* ids, int n) {
    if (!ahead_on_ || card_.is_open() || !reads_.is_open() || tier_failed_ || layer < 0 || layer >= n_layers_) return;
    wait_fill(layer);
    Ahead* free_one = nullptr;
    std::string err;
    for (Ahead& a : ahead_) {
        if (a.layer == layer - 1 && layer > 0) continue;   // the running layer still takes its pieces
        if (!a.reads.finished()) {
            if (a.layer == layer) return;
            continue;
        }
        if (!finish_ahead(a, err)) return;
        if (!free_one) free_one = &a;
    }
    if (!free_one) {
        ++ahead_busy_;
        return;
    }
    Ahead& a = *free_one;
    a.layer = -1;
    a.experts.clear();
    a.blobs.clear();
    const size_t base = (size_t) layer * n_expert_;
    for (int i = 0; i < n && a.blobs.empty(); ++i) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e)) continue;
        const int v = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, n);
        if (v < 0) break;
        ram_idx_[base + e] = ram_idx_[base + v];
        ram_idx_[base + v] = -1;
        a.experts.push_back({e, stamp_[base + e]});
        stamp_[base + e] = tick_;   // no victim while its bytes are on their way
        a.blobs.push_back(blob_read(layer, e));
    }
    if (a.blobs.empty()) return;
    a.layer = layer;
    ahead_read_ += (int64_t) a.blobs.size();
    a.reads.start(a.blobs);
}

// After the lookup's own misses took their places: marks the looked-up experts a forecast is still reading, and gives a
// wrong forecast back the age it had, so its place goes first.
void ExpertTier::match_ahead(int layer, const int32_t* ids, int k, bool* reading) {
    const size_t base = (size_t) layer * n_expert_;
    for (Ahead& a : ahead_) {
        if (a.layer != layer) continue;
        const bool flying = !a.reads.finished();
        for (auto& [e, was] : a.experts) {
            bool used = false;
            for (int i = 0; i < k; ++i)
                if (ids[i] == e) {
                    used = true;
                    reading[i] = reading[i] || flying;
                }
            ahead_hit_ += used;
            ahead_flying_ += used && flying;
            if (!used) stamp_[base + e] = was;
        }
        a.experts.clear();
        if (!flying) {
            std::string err;
            finish_ahead(a, err);
            a.layer = -1;
        }
    }
}

void ExpertTier::close_push() {
    if (push_stream_) {
        cudaStreamSynchronize(push_stream_);
        cudaStreamDestroy(push_stream_);
    }
    for (int b = 0; b < 2; ++b) {
        if (push_ev_[b]) cudaEventDestroy(push_ev_[b]);
        if (push_done_[b]) cudaEventDestroy(push_done_[b]);
        push_ev_[b] = push_done_[b] = nullptr;
        push_layer_[b] = -1;
    }
    if (push_buf_) cudaFree(push_buf_);
    push_buf_ = nullptr;
    push_stream_ = nullptr;
    push_state_ = 0;
}

void ExpertTier::push_ahead(int layer, const int32_t* ids, int n, cudaStream_t main) {
    if (push_state_ == 0 || tier_failed_ || layer < 0 || layer >= n_layers_) return;
    wait_fill(layer);
    if (push_state_ < 0) {
        push_state_ = s_.low_ram && reads_.is_open() && homes_.main == 0 && !s_.diag_tier_frozen;
        if (push_state_ == 0) return;
        bool ok = cudaMalloc((void**) &push_buf_, 2 * (size_t) kPushMost * (size_t) fetch_scratch_max_blob_) == cudaSuccess &&
                  cudaStreamCreateWithFlags(&push_stream_, cudaStreamNonBlocking) == cudaSuccess;
        for (int b = 0; ok && b < 2; ++b)
            ok = cudaEventCreateWithFlags(&push_ev_[b], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&push_done_[b], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            close_push();
            basalt::log::warn(s_.area.c_str(), "no room to send experts ahead over the bus");
            return;
        }
        basalt::log::info(s_.area.c_str(), "experts sent ahead over the bus: at most %d per layer, %.0f MiB", kPushMost,
                          2.0 * kPushMost * (double) fetch_scratch_max_blob_ / 1048576.0);
    }
    const int b = layer & 1, other = b ^ 1;
    if (push_used_[other]) {   // the running layer's launches are the last to read its bank
        push_used_[other] = false;
        cudaEventRecord(push_done_[other], main);
    }
    push_layer_[b] = -1;
    push_n_[b] = 0;
    if (!cuda_pinned(layer)) return;
    for (Ahead& a : ahead_)   // a wrong forecast of its last window may still be landing in a place that names its expert
        if (a.layer == layer && a.experts.empty() && !a.reads.finished()) return;
    const size_t base = (size_t) layer * n_expert_;
    int m = 0;
    for (int i = 0; i < n && m < kPushMost; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || !pinned(layer, e)) continue;
        bool skip = false;
        for (int j = 0; j < m; ++j) skip = skip || push_e_[b][j] == e;   // on its way into the RAM tier or into a slot
        for (const Ahead& a : ahead_)
            if (a.layer == layer)
                for (const auto& x : a.experts) skip = skip || x.first == e;
        for (const Pending& p : pending_) skip = skip || (p.layer == layer && p.expert == e);
        for (const Queued& q : queue_) skip = skip || (q.p.layer == layer && q.p.expert == e);
        if (skip) continue;
        if (m == 0) cudaStreamWaitEvent(push_stream_, push_done_[b], 0);
        uint8_t* dst = push_buf_ + ((size_t) b * kPushMost + (size_t) m) * (size_t) fetch_scratch_max_blob_;
        if (cudaMemcpyAsync(dst, ram_ptr(layer, e), (size_t) blob_bytes_at(layer, e), cudaMemcpyHostToDevice, push_stream_) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        push_e_[b][m++] = e;
    }
    if (m == 0) return;
    if (cudaEventRecord(push_ev_[b], push_stream_) != cudaSuccess) return;
    (void) cudaStreamQuery(push_stream_);   // submit the copies now
    push_layer_[b] = layer;
    push_n_[b] = m;
    push_sent_ += m;
}

// An expert that earned a VRAM slot moves there from the buffer it landed in, on the card.
void ExpertTier::admit_from_card(int layer, Lookup& lk, int i, const uint8_t* src, cudaStream_t st, bool& copied) {
    if (!lk.again[i] || claims_ >= claim_cap_ || free_events_.empty()) return;
    const int e = lk.experts[i];
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int32_t slot = oldest_slot(layer, /*homes_too=*/false, best, bytes);
    if (slot < 0 || best == tick_) return;
    const int32_t o = owner_[(size_t) slot];
    if (o >= 0) res_[(size_t) layer * n_expert_ + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++claims_;
    ++promoted_;
    ++push_admitted_;
    cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(slot)), src, (size_t) bytes, cudaMemcpyDeviceToDevice, st);
    cudaEventRecord(events_[(size_t) ev], st);
    pending_.push_back({layer, e, slot, ev, -1, -1});
    copied = true;
}

// The layer's misses a forecast sent ahead: computed on the card, with its own experts when they all landed, else with the
// ones this layer fetches. Those that earned a VRAM slot move there on the card.
int ExpertTier::take_pushed(int layer, Lookup& lk) {
    push_wait_ = -1;
    const int b = layer & 1;
    if (push_state_ <= 0 || push_layer_[b] != layer) return 0;
    push_layer_[b] = -1;
    int at[kPushMost], from[kPushMost], m = 0;
    for (int i = 0; i < lk.k && m < kPushMost; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i]) continue;
        for (int j = 0; j < push_n_[b]; ++j)
            if (push_e_[b][j] == lk.experts[i]) {
                at[m] = i;
                from[m++] = j;
                break;
            }
    }
    if (m == 0) return 0;
    const bool landed = cudaEventQuery(push_ev_[b]) == cudaSuccess;
    push_used_[b] = true;
    bool copied = false;
    for (int x = 0; x < m; ++x) {
        const int i = at[x];
        const uint8_t* src = push_buf_ + ((size_t) b * kPushMost + (size_t) from[x]) * (size_t) fetch_scratch_max_blob_;
        lk.dev[i] = src;
        lk.host[i] = nullptr;
        lk.fetched[i] = !landed;
        --cpu_;
        ++fetched_;
        admit_from_card(layer, lk, i, src, push_stream_, copied);
    }
    if (copied) (void) cudaStreamQuery(push_stream_);
    push_hit_ += m;
    if (landed) return 0;
    push_flying_ += m;
    push_wait_ = b;
    return m;
}

int ExpertTier::fetch(int layer, Lookup& lk, const Use* use) {
    const int pushed = take_pushed(layer, lk);
    return pushed + fetch_impl(layer, lk, use, nullptr);
}

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start) {
    const int pushed = take_pushed(layer, lk);
    return pushed + fetch_impl(layer, lk, nullptr, start);
}

bool ExpertTier::await_fetch(cudaStream_t main, std::string& err) {
    if (direct_vram_ssd_) return await_direct_ssd(main, err);
    cudaError_t ce = cudaStreamWaitEvent(main, fetch_ev_, 0);
    if (ce == cudaSuccess && push_wait_ >= 0) ce = cudaStreamWaitEvent(main, push_ev_[push_wait_], 0);
    if (ce == cudaSuccess) return true;
    err = std::string("waiting for expert fetch: ") + cudaGetErrorString(ce);
    return false;
}

void ExpertTier::wait_fill(int layer) {
    if (filling_.empty() || !filling_[(size_t) layer]) return;
    if (cudaEventQuery(fill_ev_[(size_t) layer]) != cudaSuccess) cudaEventSynchronize(fill_ev_[(size_t) layer]);
    filling_[(size_t) layer] = 0;
}

int ExpertTier::reserve_late(int layer, Lookup& lk) {
    const int n = reserve_late_places(layer, lk);
    for (int i = 0; i < lk.k; ++i) card_at_[i] = -1;
    if (reads_held_) start_held_reads(layer, lk);
    return n;
}

// The lookup's file reads: the experts that got a scratch place go to the card, the rest into their RAM places.
void ExpertTier::start_held_reads(int layer, Lookup& lk) {
    reads_held_ = false;
    int at[kMaxK], n = 0;   // blob of blobs_ -> blob of the card's batch
    std::fill(at, at + blobs_.size(), -1);
    CardReads::Blob to[CardReads::kMost];
    for (int i = 0; i < lk.k; ++i) {
        if (!lk.late[i] || !own_read_[i] || n >= CardReads::kMost) continue;
        int& b = at[read_index_[i]];
        if (b < 0) {
            const uint64_t off = blob_off_at(layer, lk.experts[i]), skip = off % 512;
            to[n] = {off - skip, (skip + blob_bytes_at(layer, lk.experts[i]) + 511) / 512 * 512, (uint64_t) (lk.dev[i] - card_.data()) - skip};
            read_states_[read_index_[i]].store(FileReads::State::Ready, std::memory_order_relaxed);
            b = n++;
        }
        card_at_[i] = b;
    }
    std::vector<FileReads::Blob> rest;
    for (size_t b = 0; b < blobs_.size(); ++b)
        if (at[b] < 0) rest.push_back(blobs_[b]);
    if (n > 0) {
        const int bank = fetch_scratch_bank_;   // idle: what last read it is behind the ids this lookup came from, or a fill
        if (bank_fill_[bank] >= 0) wait_fill(bank_fill_[bank]);
        bank_fill_[bank] = -1;
        if (fetch_done_ev_[bank] && cudaEventQuery(fetch_done_ev_[bank]) != cudaSuccess) cudaEventSynchronize(fetch_done_ev_[bank]);
        card_.start(to, n);
        card_n_ += n;
    }
    if (!rest.empty()) reads_.start(rest);
}

int ExpertTier::reserve_late_places(int layer, Lookup& lk) {
    if (!s_.low_ram || s_.diag_tier_frozen || !reads_.is_open() || !fetch_scratch_ || fetch_scratch_banks_ <= 0 || !cuda_pinned(layer)) return 0;
    if (!late_ev_ && cudaEventCreateWithFlags(&late_ev_, cudaEventDisableTiming) != cudaSuccess) return 0;
    int n = 0;
    for (int i = 0; i < lk.k && n < kLateMost; ++i) {
        if (!lk.reading[i] || lk.dev[i] || lk.peer[i] || lk.dropped[i] || !lk.host[i]) continue;
        const uint64_t unit = card_.is_open() ? 4096 : 256;   // the drives' writes start at a page, and at a sector of the file
        const uint64_t skip = card_.is_open() ? blob_off_at(layer, lk.experts[i]) % 512 : 0;
        const uint64_t aligned = (skip + blob_bytes_at(layer, lk.experts[i]) + unit - 1) / unit * unit;
        fetch_scratch_off_ = (fetch_scratch_off_ + unit - 1) / unit * unit;
        if (fetch_scratch_off_ + aligned > fetch_scratch_bank_bytes_) continue;
        const int bank = fetch_scratch_bank_;
        if (!fetch_scratch_waited_ && fetch_scratch_released_[bank]) {
            cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
            fetch_scratch_released_[bank] = false;
        }
        fetch_scratch_waited_ = true;
        lk.dev[i] = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) (fetch_scratch_off_ + skip);
        lk.late[i] = true;
        fetch_scratch_off_ += aligned;
        fetch_scratch_used_ = true;
        --cpu_;
        ++fetched_;
        ++n;
    }
    late_layer_ = layer;
    return n;
}

bool ExpertTier::send_late(Lookup& lk, cudaStream_t main, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    uint64_t left[kMaxK];
    int open = 0;
    int by_card = 0;
    for (int i = 0; i < lk.k; ++i)
        if (lk.late[i]) {
            const bool direct = card_at_[i] >= 0;
            left[i] = direct ? 0 : blob_bytes_at(late_layer_, lk.experts[i]);
            direct ? ++by_card : ++open;
        }
    const auto drain = [&](const core::FileReads& r, int& seen) {
        const int n = r.landed();
        for (; seen < n; ++seen) {
            const uint8_t* at = nullptr;
            uint64_t bytes = 0;
            r.landed_range(seen, at, bytes);
            for (int i = 0; i < lk.k; ++i) {
                if (!lk.late[i] || card_at_[i] >= 0) continue;
                const uint8_t* lo = lk.host[i];
                const uint8_t* hi = lo + blob_bytes_at(late_layer_, lk.experts[i]);
                const uint8_t* a = std::max(at, lo);
                const uint8_t* b = std::min(at + bytes, hi);
                if (a >= b) continue;
                ok = cudaMemcpyAsync((void*) (lk.dev[i] + (a - lo)), a, (size_t) (b - a), cudaMemcpyHostToDevice, fetch_stream_) == cudaSuccess && ok;
                left[i] -= (uint64_t) (b - a);
                if (left[i] == 0) --open;
                break;
            }
        }
    };
    int seen = 0, seen_ahead[kAheadReaders] = {};
    const bool own = reads_.busy();   // pieces_ of an older batch say nothing about this layer
    while (open > 0) {
        bool done = !own || reads_.finished();
        for (Ahead& a : ahead_) done = done && (a.layer != late_layer_ || a.reads.finished());
        if (own) drain(reads_, seen);
        for (int r = 0; r < kAheadReaders; ++r)
            if (ahead_[r].layer == late_layer_) drain(ahead_[r].reads, seen_ahead[r]);
        if (done) break;
        platform::cpu_relax();
    }
    if (open > 0) {
        if (await_layer_reads(late_layer_, err)) err = s_.name + ": an expert read from the file is incomplete";
        return false;
    }
    // a piece that could not be read counts as landed: its batch says so
    for (int i = 0; i < lk.k; ++i)
        if (lk.late[i] && card_at_[i] < 0 && own_read_[i] && read_states_[read_index_[i]].load(std::memory_order_acquire) == FileReads::State::Failed)
            return await_reads(err);
    for (Ahead& a : ahead_)
        if (a.layer == late_layer_ && !finish_ahead(a, err)) return false;
    if (by_card > 0) {
        for (int i = 0; i < lk.k; ++i)
            while (lk.late[i] && card_at_[i] >= 0 && !card_.landed(card_at_[i])) {
                if (card_.failed()) {
                    err = s_.name + ": an expert read from the file to the card failed";
                    tier_failed_ = true;   // its RAM place names it already
                    return false;
                }
                platform::cpu_relax();
            }
        if (!card_.wait()) {
            err = s_.name + ": an expert read from the file to the card failed";
            tier_failed_ = true;
            return false;
        }
        ok = card_.order(fetch_stream_) && card_.order(fill_stream_) && ok;
        // the RAM places take their experts from the card, beside its work, over the link's idle direction
        for (int i = 0; i < lk.k; ++i) {
            if (!lk.late[i] || card_at_[i] < 0) continue;
            ok = cudaMemcpyAsync((void*) lk.host[i], lk.dev[i], (size_t) blob_bytes_at(late_layer_, lk.experts[i]), cudaMemcpyDeviceToHost, fill_stream_) == cudaSuccess && ok;
            lk.fetched[i] = true;   // promote leaves it alone: its RAM place is not filled yet
        }
        ok = cudaEventRecord(fill_ev_[(size_t) late_layer_], fill_stream_) == cudaSuccess && ok;
        (void) cudaStreamQuery(fill_stream_);
        filling_[(size_t) late_layer_] = 1;
        bank_fill_[fetch_scratch_bank_] = late_layer_;
    }
    late_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++late_n_;
    ok = cudaEventRecord(late_ev_, fetch_stream_) == cudaSuccess && ok;
    ok = cudaStreamWaitEvent(main, late_ev_, 0) == cudaSuccess && ok;
    (void) cudaStreamQuery(fetch_stream_);   // submit the copies now
    if (!ok) {
        err = s_.name + ": cannot copy an expert the file held to the card";
        return false;
    }
    return true;
}

// --diag-check-experts: every expert the RAM tier and the card hold against the file's bytes.
void ExpertTier::check_experts() {
    std::string err;
    settle();
    const int fd = platform::open_fd_utf8(s_.path);   // the model closed its own by now
    if (fd < 0) { basalt::log::warn(s_.area.c_str(), "expert check: cannot open %s", s_.path.c_str()); return; }
    std::atomic<int> next{0};
    std::atomic<long> seen{0}, bad{0};
    std::vector<std::thread> t;
    for (int k = 0; k < 8; ++k)
        t.emplace_back([&] {
            std::vector<uint8_t> file;
            for (int l; (l = next.fetch_add(1)) < n_layers_;)
                for (int e = 0; e < n_expert_; ++e) {
                    if (!pinned(l, e)) continue;
                    file.resize((size_t) blob_bytes_at(l, e));
                    ++seen;
                    if (!platform::pread_all(fd, file.data(), file.size(), blob_off_at(l, e)) || std::memcmp(file.data(), ram_ptr(l, e), file.size()) != 0) ++bad;
                }
        });
    for (std::thread& x : t) x.join();
    long cards = 0, card_bad = 0;
    std::vector<uint8_t> file, card;
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) {
            const int32_t slot = res_[(size_t) l * n_expert_ + e];
            if (slot < 0 || busy_[(size_t) slot]) continue;
            file.resize((size_t) blob_bytes_at(l, e));
            card.resize(file.size());
            ++cards;
            if (!platform::pread_all(fd, file.data(), file.size(), blob_off_at(l, e)) ||
                cudaMemcpy(card.data(), slot_ptr(slot), card.size(), cudaMemcpyDeviceToHost) != cudaSuccess || card != file) ++card_bad;
        }
    basalt::log::info(s_.area.c_str(), "expert check: RAM holds %ld experts, %ld differ from the file; the card holds %ld, %ld differ", seen.load(), bad.load(), cards, card_bad);
}

}  // namespace basalt::core
