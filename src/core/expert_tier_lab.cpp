// src/core/expert_tier_lab.cpp - lab: what a tier short of RAM does beside the lookups: reads ahead of a layer, places in RAM that the layers share, guest places on the card, what a prompt leaves in memory.
#include "basalt/core/lab_clock.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

std::string ExpertTier::lab_where(int l, int e, const uint8_t* bytes, bool on_card) const {
    const size_t idx = (size_t) l * n_expert_ + (size_t) e;
    const uint64_t n = blob_bytes_at(l, e);
    std::vector<uint8_t> want(n), got(n);
    std::string s = "slot " + std::to_string(res_[idx]) + ", place " + std::to_string(ram_idx_[idx]);
    if (!bytes || !platform::pread_all(s_.fd, want.data(), n, blob_off_at(l, e))) return s + ", not compared";
    if (on_card) (void) cudaMemcpy(got.data(), bytes, n, cudaMemcpyDeviceToHost);
    else std::memcpy(got.data(), bytes, n);
    uint64_t differ = 0, first = n, last = 0;
    for (uint64_t i = 0; i < n; ++i)
        if (got[i] != want[i]) ++differ, first = std::min(first, i), last = i;
    return s + (differ == 0 ? ", bytes as in the file" : ", " + std::to_string(differ) + " of " + std::to_string(n) + " bytes differ, from " + std::to_string(first) + " to " + std::to_string(last));
}

void ExpertTier::touch(int layer, const int32_t* ids, int k) {
    for (int i = 0; i < k; ++i)
        if (ids[i] >= 0 && ids[i] < n_expert_) stamp_[(size_t) layer * n_expert_ + ids[i]] = tick_;
}

bool ExpertTier::warm(int layer, int expert, int list) {
    if (res_[(size_t) layer * n_expert_ + expert] >= 0 || !pinned(layer, expert)) return false;
    pool_->warm_expert(fmt_[(size_t) layer], blob_of(layer, expert), list);
    return true;
}

// What the reads ahead of a layer (or behind the decode) need: the places they land in, the counts they go by and a queue of their own.
bool ExpertTier::open_later(std::string& err) {
    static const char* const lab_later = [] { const char* v = std::getenv("LAB_LATER"); return v != nullptr ? v : "12"; }();   // experts read ahead at once
    const char* v = looks_ahead() ? lab_later : std::getenv("LAB_LEARN");
    if (v == nullptr || direct_vram_ssd_ || visit_reads_ || (!looks_ahead() && s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f)) return true;   // (visits: the layers' RAM places are the other thread's then)
    if (looks_ahead()) named_.assign((size_t) n_layers_ * n_expert_, 0);
    const char* d = std::getenv("LAB_LEARN_DEPTH");   // pieces of 1 MB in flight
    for (int i = 0; i < std::atoi(v) + (looks_ahead() ? learn_beside() : 0) && i < 64; ++i) later_.push_back(std::make_unique<Later>());
    if (lab_hot() > 0 && learn_beside() > 0) hot_.assign((size_t) n_layers_ * n_expert_, 0.0f), hot_at_.assign(hot_.size(), 0), wished_.assign(hot_.size(), 0);
    if (lab_rule() == 1 && !hot_.empty()) sq_.assign(hot_.size(), {}), sq_at_.assign(hot_.size(), 0);
    later_reads_ = std::make_unique<core::LabQueueReads>();
    return later_.empty() || later_reads_->open(s_.path, s_.fd, d ? std::atoi(d) : 4, err);
}

void ExpertTier::check_held(int n) {
    settle();
    static std::mt19937_64 rng(1);
    int card = 0, ram = 0, wrong = 0;
    std::vector<uint8_t> want, got;
    for (int i = 0, tries = 0; i < n && tries < 40000; ++tries) {
        const int l = (int) (rng() % (uint64_t) n_layers_), e = (int) (rng() % (uint64_t) n_expert_);
        const int32_t slot = res_[(size_t) l * n_expert_ + e];
        if (slot < 0 && !pinned(l, e)) continue;
        ++i;
        const uint64_t bytes = blob_bytes_at(l, e);
        want.resize(bytes), got.resize(bytes);
        if (!platform::pread_all(s_.fd, want.data(), bytes, blob_off_at(l, e))) { ++wrong; continue; }
        if (slot >= 0) {
            ++card;
            wrong += cudaMemcpy(got.data(), slot_ptr(slot), bytes, cudaMemcpyDeviceToHost) != cudaSuccess || std::memcmp(got.data(), want.data(), bytes) != 0;
        }
        if (pinned(l, e)) {
            ++ram;
            wrong += std::memcmp(blob_of(l, e), want.data(), bytes) != 0;
        }
    }
    basalt::log::info(s_.area.c_str(), "check: %d experts on the card and %d in RAM compared with the file, %d differ", card, ram, wrong);
    static const char* const path = std::getenv("LAB_LOG");
    if (std::FILE* const f = path != nullptr && *path != 0 ? std::fopen(path, "a") : nullptr; f != nullptr) {
        std::fprintf(f, "check: %d experts on the card and %d in RAM compared with the file, %d differ\n", card, ram, wrong);
        std::fclose(f);
    }
}

void ExpertTier::pool_open() {
    static const bool on = [] { const char* v = std::getenv("LAB_POOL"); return v != nullptr && v[0] == '1'; }();
    if (!on || visit_reads_ || span_ > 0 || homes_.file == 0 || homes_.main > 0 || cover_ <= 0 || !peers_.empty() || any_per_expert()) return;
    for (int l = 0; l < n_layers_; ++l)
        if (!cuda_pinned(l) || has_place_off(l)) return;
    span_ = cover_ + 1;
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e)
            if (int32_t& p = ram_idx_[(size_t) l * n_expert_ + e]; p >= 0) p += l * span_;
    // the start order gave the layers their stamps one after the other: the same rank counts the same in all of them now
    std::vector<int32_t> by((size_t) n_expert_);
    const uint64_t from = tick_ + 1;
    for (int l = 0; l < n_layers_; ++l) {
        const uint64_t* const st = &stamp_[(size_t) l * n_expert_];
        for (int e = 0; e < n_expert_; ++e) by[(size_t) e] = e;
        std::stable_sort(by.begin(), by.end(), [&](int32_t a, int32_t b) { return st[a] < st[b]; });
        for (int k = 0; k < n_expert_; ++k)
            if (st[by[(size_t) k]] > 0) stamp_[(size_t) l * n_expert_ + by[(size_t) k]] = from + (uint64_t) k;
    }
    tick_ = from + (uint64_t) n_expert_;
    basalt::log::info(s_.area.c_str(), "lab pool: %d layers share %d RAM places", n_layers_, n_layers_ * span_);
}

int32_t ExpertTier::take_place(int layer, const int32_t* busy, int n_busy, bool keep_twice, int busy_layer) {
    if (tiered_ram(layer)) return -1;   // places of several sizes: read_misses finds one that fits, nothing is read ahead
    if (!vacant_ram_.empty() && !vacant_ram_[(size_t) layer].empty()) {
        const int32_t p = vacant_ram_[(size_t) layer].back();
        vacant_ram_[(size_t) layer].pop_back();
        return p;
    }
    const size_t base = (size_t) layer * n_expert_;
    int64_t v = -1;
    if (span_ == 0 && !guests_.empty()) (void) cudaStreamSynchronize(guest_stream_);   // a copy to a guest place may still read the victim's
    if (span_ == 0) {
        int e = -1;
        if (visit_reads_) {   // by its last visit alone: an expert on the card gets none
            e = core::policy::pick_victim(&ram_idx_[base], &visited_[base], n_expert_, busy, n_busy);
        } else if (const uint16_t* looks = ram_looks(base)) {   // one that a card holds as well first, then the least used of late
            const auto pick = [&](bool twice) {
                return core::policy::pick_fitting_victim_by_use(
                    &ram_idx_[base], &stamp_[base], looks, n_expert_, tick_, core::policy::recent_look_span(n_layers_), 0,
                    [](int32_t) { return uint64_t{0}; },
                    [&](int x) { return (!twice || res_[base + x] >= 0) && std::find(busy, busy + n_busy, x) == busy + n_busy; });
            };
            if (!keep_twice) e = pick(true);
            if (e < 0) e = pick(false);
        } else {
            e = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, busy, n_busy, keep_twice ? nullptr : &res_[base]);
        }
        if (e >= 0) v = (int64_t) base + e;
    } else {
        size_t held[2 * kMaxPending + kMaxK * kMaxWindow + 64];   // sources of copies on their way to the card, and the experts in use now
        size_t n = 0;
        const auto hold = [&](int l, int e) { if (e >= 0 && n < std::size(held)) held[n++] = (size_t) l * n_expert_ + (size_t) e; };
        for (const Pending& p : pending_) hold(p.layer, p.expert);
        for (const Queued& q : queue_) hold(q.p.layer, q.p.expert);
        for (int i = 0; i < n_busy; ++i) hold(busy_layer < 0 ? layer : busy_layer, busy[i]);
        for (const Guest& g : guests_)
            if (g.layer >= 0 && cudaEventQuery(g.in) != cudaSuccess) hold(g.layer, g.expert);
        const uint64_t need = s_.layers[(size_t) layer].blob_bytes;
        const bool ruled = lab_rule() > 0 && !hot_.empty();
        float best_worth = 0.0f;
        bool best_twice = false;
        // What this window has asked for stays: a layer may still wait for its read, or the processor may be at it, while the layers after it are looked at and take places for
        // theirs. By age it was safe by itself; by worth an expert just read for the first time would be the first to go.
        for (const uint64_t from : {ruled ? window_from_ : ~0ull, ~0ull}) {
        if (v >= 0 || (only_cold_ && from == ~0ull)) break;
        for (int64_t i = 0; i < (int64_t) ram_idx_.size(); ++i) {
            const int32_t p = ram_idx_[(size_t) i];
            if (p < 0) continue;
            const bool twice = res_[(size_t) i] >= 0;
            if (!twice && stamp_[(size_t) i] >= from) continue;
            if (bulk_late_ && bulk_src_[(size_t) i] != 0) continue;   // lab: a copy to the card still reads it
            if (twice && published_ && held_pub_[(size_t) i] != 0) continue;   // lab: the card does not know yet that it has it: this window may still need the copy in RAM
            const float w = ruled && from != ~0ull && !twice ? worth((size_t) i) : 0.0f;
            if (v >= 0 && (twice != best_twice ? best_twice : w != best_worth ? w > best_worth : stamp_[(size_t) i] >= stamp_[(size_t) v])) continue;
            if (s_.layers[(size_t) (p / span_)].blob_bytes < need || std::find(held, held + n, (size_t) i) != held + n) continue;
            v = i;
            best_twice = twice;
            best_worth = from == ~0ull && ruled ? 0.0f : w;   // the second time by age alone
        }
        }
    }
    if (v < 0) return -1;
    if (least_gain_ > 0.0f && res_[(size_t) v] < 0 && worth((size_t) v) >= least_gain_) {   // lab: LAB_LEARN_OVER: the one that would go is worth too much for this read
        ++not_worth_;
        return -1;
    }
    const int32_t p = ram_idx_[(size_t) v];
    ram_idx_[(size_t) v] = -1;
    if (!named_.empty()) named_[(size_t) v] = 0;
    return p;
}

int ExpertTier::lab_early() {
    static const int d = [] { const char* v = std::getenv("LAB_EARLY"); return v != nullptr ? std::atoi(v) : 0; }();
    return d;
}

int ExpertTier::learn_beside() {
    static const int n = [] { const char* v = std::getenv("LAB_LEARN_BESIDE"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

bool ExpertTier::lab_ghost() {
    static const bool on = [] { const char* v = std::getenv("LAB_GHOST"); return v != nullptr && v[0] == '1'; }();
    return on;
}

void ExpertTier::peek(int layer, const int32_t* ids, int k, Lookup& lk) {
    lk.k = k;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = lk.fetched[i] = lk.reading[i] = lk.guest[i] = false;
        lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
        if (e >= 0 && e < n_expert_) {
            if (const int32_t s = res_[(size_t) layer * n_expert_ + e]; s >= 0) lk.dev[i] = slot_ptr(s);
            else if (const uint8_t* g = guest_at(layer, e, /*keep=*/true)) lk.dev[i] = g, lk.guest[i] = true;
            else if (pinned(layer, e)) lk.host[i] = blob_of(layer, e);
        }
        lk.dropped[i] = lk.dev[i] == nullptr && lk.host[i] == nullptr;
    }
}

int ExpertTier::lab_guests() {
    static const int n = [] { const char* v = std::getenv("LAB_GUESTS"); return v != nullptr ? std::clamp(std::atoi(v), 0, 64) : 0; }();
    return n;
}

void ExpertTier::guests_open() {
    if (std::getenv("LAB_SEE_GUESTS") != nullptr && std::getenv("LAB_SEE_GUESTS0") == nullptr && s_.profile_layer_lo <= 0) return;   // they are the second card's: it is idle while the first one runs
    if (lab_guests() == 0 || !guests_.empty() || !lab_ghost() || homes_.main > 0 || !peers_.empty() || any_per_expert()) return;
    for (const ExpertTierSpec::Layer& l : s_.layers) guest_stride_ = std::max<uint64_t>(guest_stride_, (l.blob_bytes + 255) / 256 * 256);
    guests_.resize((size_t) lab_guests());
    bool ok = cudaMalloc((void**) &guest_mem_, guests_.size() * guest_stride_) == cudaSuccess &&
              cudaStreamCreateWithFlags(&guest_stream_, cudaStreamNonBlocking) == cudaSuccess;
    for (Guest& g : guests_) ok = ok && cudaEventCreateWithFlags(&g.in, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        guests_close();
    }
    basalt::log::info(s_.area.c_str(), "lab guests: %zu places of %.1f MiB", guests_.size(), (double) guest_stride_ / 1048576.0);
}

void ExpertTier::guests_close() {
    if (guest_stream_) cudaStreamSynchronize(guest_stream_);
    for (Guest& g : guests_)
        if (g.in) cudaEventDestroy(g.in);
    guests_.clear();
    if (guest_mem_) cudaFree(guest_mem_);
    if (guest_stream_) cudaStreamDestroy(guest_stream_);
    guest_mem_ = nullptr, guest_stream_ = nullptr;
}

void ExpertTier::note_wait(double ms) {
    int map = 0;
    for (int j = 0; j < n_early_; ++j)
        if (const Later* b = early_[kMaxK - 1 - j]; b != nullptr) map += b->by_map;
    const int kind = !blobs_.empty() ? 0 : map > 0 ? 1 : 2;   // the slowest of them counts
    ++wait_[kind].n, wait_[kind].ms += ms;
    wait_by_.resize((size_t) n_layers_ * 2);
    wait_by_[(size_t) read_layer_ * 2 + (kind > 0)] += (float) ms;
    wait_[0].experts += (long) blobs_.size(), wait_[1].experts += map, wait_[2].experts += n_early_ - map;
}

int ExpertTier::guests_moving() const {
    int n = 0;
    for (const Guest& g : guests_) n += g.layer >= 0 && cudaEventQuery(g.in) != cudaSuccess;
    return n;
}

// After the tier's last report: ends this file's threads and frees what the card may still read or write, once it is done with it.
void ExpertTier::lab_close() {
    aside_stop();
    save_order();
    guests_close();
    if (bulk_ev_ != nullptr || addr_dev_ != nullptr || counts_pin_ != nullptr) (void) cudaDeviceSynchronize();
    if (bulk_ev_) cudaEventDestroy(bulk_ev_);
    cudaFree(addr_dev_);
    cudaFreeHost(addr_pin_);
    cudaFreeHost(counts_pin_);
    bulk_ev_ = nullptr, addr_dev_ = nullptr, addr_pin_ = counts_pin_ = nullptr;
}

const uint8_t* ExpertTier::guest_at(int layer, int e, bool keep) {
    for (size_t i = 0; i < guests_.size(); ++i) {
        Guest& g = guests_[i];
        if (g.layer != layer || g.expert != e) continue;
        if (cudaEventQuery(g.in) != cudaSuccess) return nullptr;
        if (keep) g.token = token_;
        return guest_mem_ + i * guest_stride_;
    }
    return nullptr;
}

// The place taken is one that nothing on the card reads any more: a layer before the last lookup's has been computed when that lookup's
// ids arrived, and a place of an earlier token that was not used again in this one is free as well.
void ExpertTier::invite(int layer, int e) {
    if (guests_.empty() || tier_failed_ || !pinned(layer, e) || !cuda_pinned(layer) || res_[(size_t) layer * n_expert_ + e] >= 0) return;
    for (Guest& g : guests_)
        if (g.layer == layer && g.expert == e) {
            g.token = token_;
            return;
        }
    // LAB_GUEST_QUEUE=N: no more than N copies on their way at once, or they go on beside the true pass and slow the card's small transfers
    static const int most = [] { const char* v = std::getenv("LAB_GUEST_QUEUE"); return v != nullptr ? std::atoi(v) : 64; }();
    int moving = 0;
    for (const Guest& g : guests_) moving += g.layer >= 0 && cudaEventQuery(g.in) != cudaSuccess;
    if (moving >= most) {
        ++guests_late_;
        return;
    }
    for (size_t n = 0; n < guests_.size(); ++n) {
        const size_t i = (guest_next_ + n) % guests_.size();
        Guest& g = guests_[i];
        if (g.layer >= read_layer_ && g.token == token_) continue;
        guest_next_ = i + 1;
        g.layer = layer, g.expert = e, g.token = token_;
        if (cudaMemcpyAsync(guest_mem_ + i * guest_stride_, blob_of(layer, e), blob_bytes_at(layer, e), cudaMemcpyHostToDevice, guest_stream_) != cudaSuccess ||
            cudaEventRecord(g.in, guest_stream_) != cudaSuccess) {
            (void) cudaGetLastError();
            g.layer = g.expert = -1;
            return;
        }
        (void) cudaStreamQuery(guest_stream_);   // submit it now
        ++guests_in_;
        return;
    }
    ++guests_late_;
}

void ExpertTier::invite_landed() {
    if (guests_.empty()) return;
    for (const auto& b : later_) {
        const int l = b->layer, e = b->expert;
        if (l <= read_layer_ || b->job.state.load(std::memory_order_acquire) != 1) continue;
        ram_idx_[(size_t) l * n_expert_ + e] = b->slot;   // as later_land does
        ++learned_;
        b->layer = -1;
        invite(l, e);
    }
}

bool ExpertTier::reads_landed() const {
    for (size_t i = 0; i < blobs_.size(); ++i)
        if (read_states_[i].load(std::memory_order_acquire) == FileReads::State::Pending) return false;
    for (int j = 0; j < n_early_; ++j)
        if (const Later* b = early_[kMaxK - 1 - j]; b != nullptr && b->job.state.load(std::memory_order_acquire) == 0) return false;
    core::LabQueueReads::blocking().store(0, std::memory_order_relaxed);
    return true;
}

bool ExpertTier::at_hand_or_coming(int layer, int e) const {
    if (at_hand(layer, e)) return true;
    for (const auto& b : later_)
        if (b->layer == layer && b->expert == e) return true;
    return false;
}

bool ExpertTier::early(int layer, int e, const int32_t* busy, int n_busy, int patient) {
    const size_t base = (size_t) layer * n_expert_;
    if (later_.empty() || tier_failed_ || at_hand(layer, e)) return false;
    Later* to = nullptr;
    for (const auto& b : later_) {
        if (b->layer == layer && b->expert == e) {
            later_reads_->raise(&b->job, /*now=*/false);
            return false;
        }
        if (to == nullptr && b->layer == -1) to = b.get();
    }
    if (to == nullptr) {
        ++unlearned_;
        return false;
    }
    land(layer);   // a copy to the card may still be read from the place that is given up
    if (at_hand(layer, e)) return false;
    const int32_t slot = take_place(layer, busy, n_busy);
    if (slot < 0) return false;
    to->layer = layer, to->expert = e, to->slot = slot;
    to->job.off = blob_off_at(layer, e), to->job.bytes = blob_bytes_at(layer, e);
    to->job.dst = place_ptr(layer, slot, e);
    to->job.slack = slack_ > 0;
    to->job.low = false;
    to->job.patient = patient > 0, to->job.near = patient > 1, to->by_map = patient > 0;
    named_[base + e] = 1;
    stamp_[base + e] = tick_ + (patient == 1 ? (uint64_t) n_layers_ : 0);   // (LAB_FORESEE: the second card's part of the window begins later, and must still find it there)
    ++early_reads_;
    later_reads_->push(&to->job);
    return true;
}

int64_t ExpertTier::lab_at_hand(int* hottest) const {
    int64_t n = 0, right = 0;
    std::vector<int32_t> by((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        int mine = 0;
        for (int e = 0; e < n_expert_; ++e) mine += res_[base + e] >= 0 || pinned(l, e), by[(size_t) e] = e;
        n += mine;
        if (heat_.empty()) continue;
        std::partial_sort(by.begin(), by.begin() + mine, by.end(), [&](int32_t a, int32_t b) { return heat_[base + a] != heat_[base + b] ? heat_[base + a] > heat_[base + b] : a < b; });
        for (int i = 0; i < mine; ++i) right += res_[base + by[(size_t) i]] >= 0 || pinned(l, by[(size_t) i]);
    }
    if (hottest) *hottest = n > 0 ? (int) (100 * right / n) : 0;
    return n;
}

double ExpertTier::prompt_heat() {
    static const double h = [] { const char* v = std::getenv("LAB_PROMPT_HEAT"); return v != nullptr ? std::atof(v) : 0.0; }();
    return h;
}

void ExpertTier::heat_add(int layer, const int32_t* ids, int n_tokens, int k, const uint8_t* marks) {
    if (heat_.empty()) heat_.assign((size_t) n_layers_ * n_expert_, 0.0f);
    float* const h = &heat_[(size_t) layer * n_expert_];
    heat_age(layer);
    const double g = std::exp2(-1.0 / prompt_heat());
    const float old = (float) std::pow(g, n_tokens);
    for (int e = 0; e < n_expert_; ++e) h[e] *= old;
    double w = std::pow(g, n_tokens - 1);
    for (int t = 0; t < n_tokens; ++t, w /= g)
        for (int j = 0; j < k; ++j)
            if (const int e = ids[(size_t) t * k + j]; e >= 0 && e < n_expert_) h[e] += (float) w;
    if (!hot_.empty())   // the reply's count goes on from the prompt's; that one halves every prompt_heat() tokens, so it adds up to more
        for (int e = 0; e < n_expert_; ++e) hot_[(size_t) layer * n_expert_ + e] = h[e] * (float) (128.0 / prompt_heat()), hot_at_[(size_t) layer * n_expert_ + e] = token_;
    // lab: LAB_MARK_HEAT=N: a use by a chat's mark (the user's, the assistant's, the end of a turn) counts N times. Marks may lose nothing, so what is missing for them has to be read, and every turn has the same ones:
    // counted once, their experts were gone again each time (half the reads of a prompt of 150 tokens)
    static const float mark_heat = [] { const char* v = std::getenv("LAB_MARK_HEAT"); return v != nullptr ? (float) std::atof(v) : 1.0f; }();
    if (marks != nullptr && mark_heat > 1.0f)
        for (int t = 0; t < n_tokens; ++t)
            for (int j = 0; j < k && marks[t]; ++j)
                if (const int e = ids[(size_t) t * k + j]; e >= 0 && e < n_expert_) h[e] += mark_heat - 1.0f;
    if (sq_.empty()) return;
    for (int e = 0; e < n_expert_; ++e) {   // the reply's tokens count on from here; the prompt's are older by the tokens behind them
        const size_t id = (size_t) layer * n_expert_ + e;
        for (int g3 = 0; g3 < 3; ++g3) sq_[id][(size_t) g3] *= ExpertTier::old(g3, token_ - sq_at_[id]) * ExpertTier::old(g3, (uint64_t) n_tokens);
        sq_at_[id] = token_;
    }
    static constexpr float kPlace[6] = {0.091f, 0.044f, 0.026f, 0.018f, 0.013f, 0.010f};
    for (int t = std::max(0, n_tokens - 4096); t < n_tokens; ++t)
        for (int j = 0; j < k; ++j)
            if (const int e = ids[(size_t) t * k + j]; e >= 0 && e < n_expert_)
                for (int g3 = 0; g3 < 3; ++g3) sq_[(size_t) layer * n_expert_ + e][(size_t) g3] += kPlace[std::min(j, 5)] * ExpertTier::old(g3, (uint64_t) (n_tokens - 1 - t));
}

// lab: LAB_HEAT_ALL=1: what the replies choose counts toward the heat as well. An agent's turns are short prompts between replies: by the prompts alone each of them moved the cards back to the prompt before.
bool ExpertTier::heat_all() {
    static const bool on = [] { const char* v = std::getenv("LAB_HEAT_ALL"); return v != nullptr && v[0] == '1' && prompt_heat() > 0.0; }();
    return on;
}

void ExpertTier::heat_age(int layer) {   // the layer's heat, older by the reply's tokens since it was last looked at
    if (!heat_all()) return;
    if (heat_at_.empty()) heat_at_.assign((size_t) n_layers_, token_);
    const uint64_t d = token_ - heat_at_[(size_t) layer];
    heat_at_[(size_t) layer] = token_;
    if (d == 0 || heat_.empty()) return;
    const float f = (float) std::exp2(-(double) d / prompt_heat());
    float* const h = &heat_[(size_t) layer * n_expert_];
    for (int e = 0; e < n_expert_; ++e) h[e] *= f;
}

void ExpertTier::heat_plan(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const {
    in.clear(), out.clear();
    if (heat_.empty() || !cuda_pinned(layer) || has_place_off(layer) || !peers_.empty()) return;
    const size_t base = (size_t) layer * n_expert_;
    const float* const h = &heat_[base];
    const auto worth = [&](int e) { return res_[base + e] >= 0 ? -1.0f : h[e]; };   // held twice: it costs nothing to leave
    for (int e = 0; e < n_expert_; ++e) {
        if (pinned(layer, e)) {
            out.push_back(e);
        } else if (res_[base + e] < 0 && h[e] > 0.0f) {
            in.push_back(e);
        }
    }
    std::sort(in.begin(), in.end(), [&](int32_t a, int32_t b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
    std::sort(out.begin(), out.end(), [&](int32_t a, int32_t b) { return worth(a) != worth(b) ? worth(a) < worth(b) : a < b; });
    size_t n = 0;
    while (n < in.size() && n < out.size() && h[in[n]] > worth(out[n]) + 0.5f) ++n;
    in.resize(n), out.resize(n);
}

uint8_t* ExpertTier::heat_take(int layer, int in, int out) {
    const size_t base = (size_t) layer * n_expert_;
    const int32_t slot = ram_idx_[base + out];
    ram_idx_[base + out] = -1;
    ram_idx_[base + in] = slot;
    ++heated_;
    return place_ptr(layer, slot, in);
}

void ExpertTier::heat_plan_card(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const {
    in.clear(), out.clear();
    if (heat_.empty() || !base_cap_.empty() || !ext_cap_.empty() || homes_.main > 0 || !peers_.empty()) return;
    const size_t base = (size_t) layer * n_expert_;
    const float* const h = &heat_[base];
    for (int e = 0; e < n_expert_; ++e) {
        if (const int32_t s = res_[base + e]; s >= 0) {
            if (!busy_[(size_t) s]) out.push_back(e);
        } else if (h[e] > 0.0f) {
            in.push_back(e);
        }
    }
    std::sort(in.begin(), in.end(), [&](int32_t a, int32_t b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
    std::sort(out.begin(), out.end(), [&](int32_t a, int32_t b) { return h[a] != h[b] ? h[a] < h[b] : a < b; });
    size_t n = 0;
    while (n < in.size() && n < out.size() && h[in[n]] > h[out[n]] + 0.5f) ++n;
    in.resize(n), out.resize(n);
}

uint8_t* ExpertTier::heat_take_card(int layer, int in, int out) {
    const size_t base = (size_t) layer * n_expert_;
    const int32_t slot = res_[base + out];
    res_[base + out] = -1;
    res_[base + in] = slot;
    owner_[(size_t) slot] = in;
    ++heated_card_;
    return const_cast<uint8_t*>(slot_ptr(slot));
}

ExpertTier::Coldest ExpertTier::heat_coldest(int layer, const std::vector<uint8_t>& free, bool card_only) const {
    Coldest c;
    if (heat_.empty() || !cuda_pinned(layer) || has_place_off(layer)) return c;
    const size_t base = (size_t) layer * n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        if (!free[(size_t) e]) continue;
        const int32_t s = res_[base + e];
        const bool ram = !card_only && pinned(layer, e), twice = ram && s >= 0;
        if (!ram && (s < 0 || busy_[(size_t) s])) continue;
        const float h = heat_[base + e];
        if (c.expert >= 0 && (twice != c.twice ? c.twice : h >= c.heat)) continue;
        c = {e, !ram, twice, h};
    }
    return c;
}

bool ExpertTier::heat_swap(int layer, int in, int out, uint8_t*& slot, uint8_t*& place) {
    const size_t base = (size_t) layer * n_expert_;
    const int32_t s = res_[base + out], p = ram_idx_[base + in];
    if (s < 0 || p < 0 || res_[base + in] >= 0 || ram_idx_[base + out] >= 0 || busy_[(size_t) s]) return false;
    res_[base + out] = -1, res_[base + in] = s, owner_[(size_t) s] = in;
    ram_idx_[base + in] = -1, ram_idx_[base + out] = p;
    slot = const_cast<uint8_t*>(slot_ptr(s)), place = place_ptr(layer, p, out);
    ++heated_card_;
    return true;
}

void ExpertTier::heat_stamp(int layer) {
    if (heat_.empty()) return;
    const size_t base = (size_t) layer * n_expert_;
    std::vector<int32_t> held;
    for (int e = 0; e < n_expert_; ++e)
        if (pinned(layer, e) || res_[base + e] >= 0) held.push_back(e);
    std::sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
        const float x = heat_[base + a], y = heat_[base + b];
        return x != y ? x < y : a < b;
    });
    for (int32_t e : held) stamp_[base + e] = ++tick_;
}

// Nobody else sets the state of a read that was sent ahead (LabQueueReads has its own): when none of `reading` is ready and the first
// one still out is such a read, it is waited for here, and next_landed finds it done.
void ExpertTier::early_land(const bool* reading, int k) {
    int first = -1;
    for (int i = 0; i < k; ++i) {
        if (!reading[i]) continue;
        if (read_states_[read_index_[i]].load(std::memory_order_acquire) != FileReads::State::Pending) return;
        if (first < 0) first = read_index_[i];
    }
    if (first < kMaxK - n_early_) return;   // none is left, or it is a read of this batch
    const bool ok = later_reads_->wait(&early_[first]->job);
    read_states_[first].store(ok ? FileReads::State::Ready : FileReads::State::Failed, std::memory_order_release);
}

void ExpertTier::later_land(bool wait) {
    for (const auto& b : later_) {
        if (b->layer < 0 || (!wait && b->job.state.load(std::memory_order_acquire) == 0)) continue;
        if (wait && b->job.low) (void) later_reads_->drop(&b->job);   // nobody waits for it: not begun, not read
        if (later_reads_->wait(&b->job)) {
            ram_idx_[(size_t) b->layer * n_expert_ + b->expert] = b->slot;
            ++learned_;
        } else {
            if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
            vacant_ram_[(size_t) b->layer].push_back(b->slot);
        }
        b->layer = -1;
    }
}

int ExpertTier::lab_hot() {
    static const int n = [] { const char* v = std::getenv("LAB_HOT"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

void ExpertTier::learn_hot(int layer, const int32_t* wants, int n, const int32_t* ids, int k) {
    const auto coming = [&](int l, int e) {
        for (const auto& b : later_)
            if (b->layer == l && b->expert == e) return true;
        return false;
    };
    const auto here = [&](const Wish& w) { return res_[(size_t) w.layer * n_expert_ + w.expert] >= 0 || pinned(w.layer, w.expert) || coming(w.layer, w.expert); };
    const auto id = [&](const Wish& w) { return (size_t) w.layer * n_expert_ + w.expert; };
    for (int i = 0; i < n; ++i) {
        const Wish w{layer, wants[i]};
        if (w.expert < 0 || w.expert >= n_expert_ || std::find(ids, ids + k, w.expert) != ids + k || here(w)) continue;
        stamp_[id(w)] = tick_;
        warm(id(w), 1.0f);
        if (wished_[id(w)]) continue;
        if ((int) wishes_.size() >= lab_hot()) {
            const auto cold = std::min_element(wishes_.begin(), wishes_.end(), [&](const Wish& a, const Wish& b) { return worth(id(a)) < worth(id(b)); });
            ++unlearned_;
            if (worth(id(*cold)) >= worth(id(w))) continue;
            wished_[id(*cold)] = 0;
            wishes_.erase(cold);
        }
        wishes_.push_back(w);
        wished_[id(w)] = 1;
    }
    for (;;) {
        Later* to = nullptr;
        int mine = 0;
        for (const auto& b : later_) {
            if (b->layer == -1) to = b.get();
            else mine += b->job.low;
        }
        if (to == nullptr || mine >= learn_beside()) return;
        std::erase_if(wishes_, [&](const Wish& w) { return here(w) && (wished_[id(w)] = 0, true); });
        if (wishes_.empty()) return;
        const auto best = std::max_element(wishes_.begin(), wishes_.end(), [&](const Wish& a, const Wish& b) { return worth(id(a)) < worth(id(b)); });
        const Wish w = *best;
        if (span_ == 0) land(w.layer);   // a copy to the card may still be read from the place that is given up
        // lab: LAB_LEARN_OVER=x: only for an expert worth x times the one that leaves memory for it. The drive has slow phases after much reading, and every step's small reads wait behind these.
        static const float over = [] { const char* v = std::getenv("LAB_LEARN_OVER"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
        least_gain_ = over > 0.0f ? worth(id(w)) / over : 0.0f;
        const int32_t slot = take_place(w.layer, ids, k, false, layer);
        least_gain_ = 0.0f;
        if (slot < 0) return;
        wished_[id(w)] = 0;
        wishes_.erase(best);
        to->layer = w.layer, to->expert = w.expert, to->slot = slot;
        to->job.off = blob_off_at(w.layer, w.expert), to->job.bytes = blob_bytes_at(w.layer, w.expert);
        to->job.dst = place_ptr(w.layer, slot, w.expert);
        to->job.slack = slack_ > 0;
        to->job.low = true, to->job.patient = to->job.near = false;
        later_reads_->push(&to->job);
    }
}

void ExpertTier::learn(int layer, const int32_t* wants, int n, const int32_t* ids, int k) {
    const size_t base = (size_t) layer * n_expert_;
    later_land(false);
    static const int uses = [] { const char* v = std::getenv("LAB_USES"); return v ? std::atoi(v) : core::policy::kPromoteUses; }();
    std::vector<int32_t> stay(ids, ids + k);   // their places in RAM are being read
    const bool low = looks_ahead();   // behind the reads the look ahead starts, and never more than its share of the readers
    int mine = 0;
    for (const auto& b : later_) mine += b->layer != -1 && b->job.low;
    for (int i = 0; i < n; ++i) {
        const int e = wants[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0) continue;
        if (pinned(layer, e)) {   // left out though RAM holds it: a use toward a card all the same (promote counts the computed ones)
            if (std::find(ids, ids + k, e) != ids + k || std::find(stay.begin() + k, stay.end(), e) != stay.end()) continue;
            stamp_[base + e] = tick_;
            if (cuda_pinned(layer) && core::policy::count_use(uses_[base + e], uses) && earns_card(layer, e) &&
                claim(layer, e, blob_of(layer, e), copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true) >= 0)
                stay.push_back(e);
            continue;
        }
        if (!hot_.empty() && low) continue;   // learn_hot's
        stamp_[base + e] = tick_;
        Later* to = nullptr;
        bool coming = false;
        for (const auto& b : later_) {
            coming = coming || (b->layer == layer && b->expert == e);
            if (to == nullptr && b->layer == -1) to = b.get();
        }
        if (coming) continue;
        if (to == nullptr || (low && mine >= learn_beside())) {
            ++unlearned_;
            continue;
        }
        const int32_t slot = take_place(layer, stay.data(), (int) stay.size());   // the layer's copies landed at its lookup, and the CPU reads only places of `ids`
        if (slot < 0) return;
        to->layer = layer, to->expert = e, to->slot = slot;
        to->job.off = blob_off_at(layer, e), to->job.bytes = blob_bytes_at(layer, e);
        to->job.dst = place_ptr(layer, slot, e);
        to->job.slack = slack_ > 0;
        to->job.low = low, to->job.patient = to->job.near = false;
        ++mine;
        later_reads_->push(&to->job);
    }
    if (!hot_.empty() && low) learn_hot(layer, wants, n, ids, k);
}

int ExpertTier::lab_rule() {
    static const int n = [] { const char* v = std::getenv("LAB_RULE"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

float ExpertTier::old(int half, uint64_t tokens) {
    constexpr size_t kFar = 4096;
    static const std::vector<float> t = [] {
        std::vector<float> v(3 * kFar);
        for (int h = 0; h < 3; ++h)
            for (size_t d = 0; d < kFar; ++d) v[(size_t) h * kFar + d] = (float) std::exp2(-(double) d / (double) (32 << 2 * h));
        return v;
    }();
    return t[(size_t) half * kFar + std::min<uint64_t>(tokens, kFar - 1)];
}

float ExpertTier::worth(size_t id) const {
    if (sq_.empty()) return hot_now(id);
    const uint64_t d = token_ - sq_at_[id];
    const auto& s = sq_[id];
    return 0.0214f * s[0] * old(0, d) + 0.0054f * s[1] * old(1, d) + 0.00135f * s[2] * old(2, d);
}

void ExpertTier::note_choices(int layer, const int32_t* ids, int n_tokens, int k, const float* reach) {
    if (heat_all() && !heat_.empty()) {
        heat_age(layer);
        for (int t = 0; t < n_tokens; ++t)
            for (int j = 0; j < k; ++j)
                if (const int e = ids[t * k + j]; e >= 0 && e < n_expert_) heat_[(size_t) layer * n_expert_ + e] += reach != nullptr ? reach[t] : 1.0f;
    }
    if (sq_.empty()) return;
    static constexpr float kPlace[6] = {0.091f, 0.044f, 0.026f, 0.018f, 0.013f, 0.010f};   // the mean square of the part of a token's weight its first, second, ... choice has
    for (int t = 0; t < n_tokens; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = ids[t * k + j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t id = (size_t) layer * n_expert_ + e;
            const uint64_t d = token_ - sq_at_[id];
            for (int h = 0; h < 3; ++h) sq_[id][(size_t) h] = sq_[id][(size_t) h] * old(h, d) + (reach != nullptr ? reach[t] : 1.0f) * kPlace[std::min(j, 5)];
            sq_at_[id] = token_;
        }
}

bool ExpertTier::earns_card(int layer, int e) const {
    if (lab_rule() == 0 || hot_.empty()) return true;
    static const float up = [] { const char* v = std::getenv("LAB_RULE_UP"); return v != nullptr ? (float) std::atof(v) : 4.0f; }();
    uint64_t best = 0;
    const int32_t s = oldest_slot(layer, /*homes_too=*/true, best, blob_bytes_at(layer, e));
    if (s < 0) return false;
    const int32_t o = owner_[(size_t) s];
    const size_t base = (size_t) layer * n_expert_;
    return o < 0 || hot_now(base + e) >= up * hot_now(base + o);
}

// lab: LAB_LAZY=1: a lookup does not wait for the copies to its layer's card places. Until one has landed the processor goes on computing
// the expert: its place in RAM stays the copy's (take_place). Only where no home has to change places and one card holds the layer.
bool ExpertTier::lands_late() const {
    static const bool on = [] { const char* v = std::getenv("LAB_LAZY"); return v != nullptr && v[0] == '1'; }();
    return on && span_ > 0 && homes_.main == 0 && peers_.empty();
}

// lab: the copies that have arrived take their places (layer < 0: every layer's), the others stay on the list. All are asked before any
// takes its place, as in land(): a failed query fails the tier, and then nothing lands any more. land_all() drops the whole list.
void ExpertTier::land_arrived(int layer) {
    if (tier_failed_ || pending_.empty()) return;
    arrived_.assign(pending_.size(), 0);
    for (size_t i = 0; i < pending_.size(); ++i) {
        if (layer >= 0 && pending_[i].layer != layer) continue;
        const cudaError_t ce = cudaEventQuery(events_[(size_t) pending_[i].event]);
        if (ce != cudaSuccess && ce != cudaErrorNotReady) {
            basalt::log::error(s_.area.c_str(), "tier late landing layer %d expert %d: %s", pending_[i].layer, pending_[i].expert, cudaGetErrorString(ce));
            tier_failed_ = true;
            return;
        }
        arrived_[i] = ce == cudaSuccess;
    }
    size_t still = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        if (arrived_[i]) apply(p);
        else pending_[still++] = p;
    }
    pending_.resize(still);
}

bool ExpertTier::on_its_way(int layer, int e) const {
    if (bulk_late_ && bulk_src_[(size_t) layer * n_expert_ + e] != 0) return true;   // lab: with the refill behind a prompt
    for (const Pending& p : pending_)
        if (p.layer == layer && p.expert == e) return true;
    for (const Queued& q : queue_)
        if (q.p.layer == layer && q.p.expert == e) return true;
    return false;
}

void ExpertTier::poll_bulk() {
    if (!bulk_late_ || cudaEventQuery(bulk_ev_) != cudaSuccess) return;
    for (const BulkPending& b : bulk_pending_) {
        const size_t i = (size_t) b.layer * n_expert_ + b.expert;
        res_[i] = b.slot;
        busy_[(size_t) b.slot] = 0;
        bulk_src_[i] = 0;
    }
    bulk_pending_.clear();
    bulk_late_ = false;
}

bool ExpertTier::lab_refill() {
    static const bool on = [] { const char* v = std::getenv("LAB_REFILL"); return v != nullptr && v[0] == '1'; }();
    return on;
}

// lab: LAB_REFILL=1: where the cards and RAM hold different experts, a prompt's scratch leaves slots that no recalled expert fills (its
// only copy was the one overwritten). They take the layer's most recently used RAM experts at once: a copy costs nothing here, and the
// next reads take the RAM places of experts held twice first.
void ExpertTier::refill_enqueue() {
    if (!base_ready() || !base_cap_.empty() || !ext_cap_.empty() || homes_.main > 0 || !peers_.empty()) return;
    std::vector<int32_t> from;
    std::vector<uint8_t> taken((size_t) n_expert_);
    int64_t filled = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (!cuda_pinned(l)) continue;
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], xlo = base_slots() + ext_lo(l);
        std::fill(taken.begin(), taken.end(), 0);
        int64_t empty = 0;
        const auto look = [&](int64_t s) {
            if (const int32_t o = owner_[(size_t) s]; o >= 0) taken[(size_t) o] = 1;
            else ++empty;
        };
        for (int64_t s = lo; s < lo + live_n(l); ++s) look(s);
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_live_n(l); ++s) look(s);
        if (empty == 0) continue;
        from.clear();
        for (int e = 0; e < n_expert_; ++e)
            if (pinned(l, e) && res_[base + e] < 0 && !taken[(size_t) e]) from.push_back(e);
        std::sort(from.begin(), from.end(), [&](int32_t a, int32_t b) {
            return stamp_[base + a] != stamp_[base + b] ? stamp_[base + a] > stamp_[base + b] : a < b;
        });
        for (size_t i = 0; i < from.size() && empty > 0; ++i, --empty, ++filled)
            if (!bulk_place(l, from[i], stamp_[base + from[i]])) break;
    }
    if (filled > 0) basalt::log::info(s_.area.c_str(), "lab refill: %lld empty slots take experts from RAM", (long long) filled);
}

bool ExpertTier::lab_plan() {
    static const bool on = [] { const char* v = std::getenv("LAB_PLAN"); return v != nullptr && v[0] == '1'; }();
    return on;
}

int ExpertTier::plan_care() {
    static const int v = [] { const char* e = std::getenv("LAB_PLAN_CARE"); return e != nullptr ? std::atoi(e) : 0; }();
    return v;
}

bool ExpertTier::waits_for_reads() const {
    // from 0.4 of a row's weight on hardly any expert is missing: one that is counts as a part of the processor's share. Below it the look ahead (LAB_GHOST), which
    // a planned window cannot do, is worth more than the launches ahead.
    constexpr float kRare = 0.4f;
    static const bool rare = [] { const char* v = std::getenv("LAB_WAIT"); return v != nullptr && std::atof(v) >= kRare && std::strchr(v, ',') == nullptr; }();
    // LAB_PLAN_CARE=1: a window with careful rows (numbers, marks: some three experts of it are waited for) is planned as well: half of a chat's windows have one, and without the plan they took
    // 48 ms instead of 27. 2: its careful rows' experts in RAM all count in time, none a layer late.
    return !rare || (plan_care() == 0 && careful()) || (care_fast_ >= 0.0f && care_fast_ < kRare) || route_tail_skip_ <= 0;
}

bool ExpertTier::see_learns() {
    static const bool on = [] { const char* v = std::getenv("LAB_SEE_LEARN"); return v != nullptr && std::atof(v) > 0; }();
    return on;
}

bool ExpertTier::by_row() {
    static const bool on = [] { const char* v = std::getenv("LAB_ROW_WAIT"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool ExpertTier::spread(std::string& err) {
    if (homes_.file == 0 || !reads_.is_open() || direct_vram_ssd_ || !peers_.empty() || homes_.main > 0 || !base_cap_.empty() || !ram_class_caps_.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    int64_t n_read = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        if (!cuda_pinned(l)) continue;
        const int on_card = (int) std::min<int64_t>(live_n(l), n_expert_);
        const auto rank_e = [&](int k) { return (size_t) ranked(l, k); };
        // reads `want` into the places of experts the card holds as well (or, failing that, of the last ones of the order), as many as there are
        const auto fetch = [&](std::vector<int32_t>& want) {
            std::vector<int32_t> free_e;
            for (int k = n_expert_ - 1; k >= 0; --k)
                if (const size_t e = rank_e(k); ram_idx_[base + e] >= 0 && res_[base + e] >= 0) free_e.push_back((int32_t) e);
            const size_t n = std::min({want.size(), free_e.size(), (size_t) 48});
            std::vector<FileReads::Blob> b;
            for (size_t i = 0; i < n; ++i) {
                const int32_t e = want[i], v = free_e[i], place = ram_idx_[base + v];
                ram_idx_[base + v] = -1;
                ram_idx_[base + e] = place;
                b.push_back({blob_off_at(l, e), blob_bytes_at(l, e), place_ptr(l, place, e), nullptr, slack_ > 0});
            }
            if (b.empty()) return false;
            reads_.start(b);
            if (!reads_.wait(err)) {
                for (size_t i = 0; i < n; ++i) ram_idx_[base + want[i]] = -1;
                return false;
            }
            n_read += (int64_t) n;
            want.erase(want.begin(), want.begin() + (ptrdiff_t) n);
            return true;
        };
        std::vector<int32_t> card, ram;
        for (int k = 0; k < on_card; ++k)
            if (res_[base + rank_e(k)] < 0) card.push_back((int32_t) rank_e(k));
        while (!card.empty()) {
            std::vector<int32_t> now;
            for (int32_t e : card)
                if (pinned(l, e)) now.push_back(e);
            if (now.empty()) {
                const std::vector<int32_t> before = card;
                if (!fetch(card)) break;
                now.assign(before.begin(), before.begin() + (ptrdiff_t) (before.size() - card.size()));
            } else {
                std::erase_if(card, [&](int32_t e) { return pinned(l, e); });
            }
            bool room = true;
            for (int32_t e : now) room = room && bulk_place(l, e, 0);
            if (!finish_bulk()) { err = s_.name + ": failed to spread the experts"; return false; }
            if (!room) break;
        }
        for (int k = on_card; k < n_expert_ && (int) ram.size() < cover_; ++k)
            if (const size_t e = rank_e(k); res_[base + e] < 0) ram.push_back((int32_t) e);
        std::erase_if(ram, [&](int32_t e) { return pinned(l, e); });
        while (!ram.empty() && fetch(ram)) {}
        if (!err.empty()) return false;
        for (int k = std::min(n_expert_, on_card + cover_) - 1; k >= 0; --k) stamp_[base + rank_e(k)] = ++tick_;
    }
    int64_t held = 0;
    for (size_t i = 0; i < res_.size(); ++i) held += res_[i] >= 0 || ram_idx_[i] >= 0;
    basalt::log::info(s_.area.c_str(), "lab spread: %lld experts read in %.1f s; %.1f of %d a layer at hand, %d%% of them twice", (long long) n_read,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (double) held / n_layers_, n_expert_,
                      (int) (100 * (slots() + (int64_t) cover_ * n_layers_ - held) / std::max<int64_t>(held, 1)));
    return true;
}

// lab: LAB_ORDER_SAVE=file: what this run's chats used is what the next start loads first (--expert-profile file): of each layer the experts on the card by what they were worth of late, then
// RAM's, then the rest in the order this start had. The two cards' tiers write one file between them. A run of a few tokens leaves the file as it is.
void ExpertTier::save_order() const {
    static const std::string path = [] { const char* v = std::getenv("LAB_ORDER_SAVE"); return std::string(v != nullptr ? v : ""); }();
    if (path.empty() || token_ < 400 || (sq_.empty() && hot_.empty()) || res_.empty() || ram_idx_.empty()) return;
    static std::mutex mu;
    static std::vector<std::pair<int32_t, int32_t>> all;
    const int total = s_.profile_layers > 0 ? s_.profile_layers : n_layers_, lo = s_.profile_layers > 0 ? s_.profile_layer_lo : 0;
    const std::lock_guard<std::mutex> lk(mu);
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<std::pair<float, int32_t>> order;   // the key falls: 2 to 3 on the card, 1 to 2 in RAM, 0 to 1 nowhere
        float most = 1e-9f;
        const size_t base = (size_t) l * n_expert_;
        for (int e = 0; e < n_expert_; ++e) most = std::max(most, worth(base + e));
        for (int r = 0; r < n_expert_; ++r) {
            const int e = ranked(l, r);
            order.push_back({(res_[base + e] >= 0 ? 2.0f : ram_idx_[base + e] >= 0 ? 1.0f : 0.0f) + 0.999f * worth(base + e) / most, e});
        }
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& o : order) all.push_back({(int32_t) (lo + l), o.second});
    }
    if (all.size() < (size_t) total * n_expert_) return;
    std::string err;
    if (all.size() > (size_t) total * n_expert_ || !core::write_expert_profile(path, s_.path, total, n_expert_, all, err))
        basalt::log::warn(s_.area.c_str(), "lab: the order of the experts was not saved: %s", err.empty() ? "layers came twice" : err.c_str());
    else basalt::log::info(s_.area.c_str(), "lab: the order of the experts is saved to %s", path.c_str());
    all.clear();
}

}  // namespace basalt::core
