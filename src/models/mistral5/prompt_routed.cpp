// src/models/mistral5/prompt_routed.cpp - the prompt path's routed read (PromptPath::routed_pays): a layer's choices back to the
// host, the experts with the most rows over the link, the others by the CPU pool.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/queued_copy.hpp"

#include <algorithm>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// What the driver still backs for the routed reads' pins, where it tells. Host K/V is page-locked as conversations grow, so its cells come first.
bool PromptPath::routed_pins_left(uint64_t& left) const {
    const bool told = core::host_pin_left(left);
    left -= std::min(left, m_.kv_host_bytes());
    return told;
}

// Whether the experts left the RAM for the routed reads' room (the dry run counts it by the same rule), and the link such a read splits
// its experts by. A card that shares the host's memory opens none: its KV and buffers grow in what the experts leave.
void PromptPath::routed_measure() {
    const Geometry& g = m_.geo();
    if (!m_.tier()) return;
    if (const char* why = m_.tier()->all_on_main() ? "the start holds every expert on the card" : routed_unfit()) {
        basalt::log::info("basalt mistral5", "prompt path: no routed reads (%s), every read copies all off-card experts in", why);
        return;
    }
    const RoutedRoom room = routed_room(g.n_expert, g.n_used, g.n_latent);
    const uint64_t ram = m_.tier_ram_room(), taken = m_.tier()->ram_bytes();
    if (!routed_room_opens(ram, taken, room)) {
        basalt::log::info("basalt mistral5",
                          "prompt path: routed reads need %llu MiB of RAM and the experts leave %llu, every read copies all off-card experts in",
                          (unsigned long long) ((room.pinned() + room.pageable + (1 << 20) - 1) >> 20),
                          (unsigned long long) ((ram > taken ? ram - taken : 0) >> 20));
        return;
    }
    layer_locked_.assign((size_t) g.n_moe, 1);
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert && layer_locked_[(size_t) l]; ++e) layer_locked_[(size_t) l] = m_.tier()->locate(l, e).dev || m_.tier()->pinned_blob(l, e);
    all_locked_ = std::find(layer_locked_.begin(), layer_locked_.end(), 0) == layer_locked_.end();
    const uint64_t need = routed_pin_need(room, core::kLinkProbeBytes);
    uint64_t left = 0;
    const bool told = routed_pins_left(left);
    if (!routed_room_backed(all_locked_, told, left, need)) {
        if (told)
            basalt::log::info("basalt mistral5",
                              "prompt path: no routed reads (they page-lock %llu MiB, %llu MiB are left for that), every read copies all off-card experts in",
                              (unsigned long long) (need >> 20), (unsigned long long) (left >> 20));
        else
            basalt::log::info("basalt mistral5", "prompt path: no routed reads (the driver did not page-lock every layer and does not tell what it "
                              "still backs), every read copies all off-card experts in");
        return;
    }
    const double gbps = core::probe_h2d_gbps();
    if (gbps > 0 && cudaEventCreate(&pass_ev_[0]) == cudaSuccess && cudaEventCreate(&pass_ev_[1]) == cudaSuccess &&
        cudaEventCreate(&link_ev_[0]) == cudaSuccess && cudaEventCreate(&link_ev_[1]) == cudaSuccess &&
        cudaEventCreate(&pass_link_ev_[0]) == cudaSuccess && cudaEventCreate(&pass_link_ev_[1]) == cudaSuccess &&
        cudaEventCreate(&ahead_ev_) == cudaSuccess && cudaEventCreate(&free_ev_[0]) == cudaSuccess && cudaEventCreate(&free_ev_[1]) == cudaSuccess &&
        cudaEventCreate(&products_ev_) == cudaSuccess && cudaEventCreate(&behind_ev_) == cudaSuccess) {
        copy_ms_.probed((double) m_.pack().experts[0].blob_bytes / (gbps * 1e6), all_locked_ ? 0 : held_copy_ms());
        pass_copy_ms_ = copy_ms_.locked;
        choices_.open(g.n_moe, g.n_expert, g.n_used);
        products_.assign((size_t) g.n_moe, {});
    } else {
        cudaGetLastError();
        copy_ms_.probed(-1, 0);
        basalt::log::warn("basalt mistral5", "prompt path: the link was not measured, every read copies all off-card experts in");
    }
}

// The link's time an expert from a layer the driver did not page-lock, by the host's clock, which such a copy holds; 0 when it cannot be taken.
double PromptPath::held_copy_ms() const {
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    const size_t bytes = m_.pack().experts[0].blob_bytes;
    constexpr size_t kRounds = 3, kCopies = 16;
    std::vector<const uint8_t*> from;
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert && from.size() < kRounds * kCopies; ++e)
            if (!tier->locate(l, e).dev && !tier->pinned_blob(l, e)) from.push_back(tier->ram_blob(l, e));
    void* to = nullptr;
    bool ok = !from.empty() && cudaMalloc(&to, bytes) == cudaSuccess;
    double best = 0;
    // other experts every round, as the CPU's cache keeps the last ones; a disturbed round only takes longer
    for (size_t at = 0; at < from.size() && ok; at += kCopies) {
        const size_t n = std::min(kCopies, from.size() - at);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = at; i < at + n; ++i) ok = ok && cudaMemcpy(to, from[i], bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        ok = ok && cudaDeviceSynchronize() == cudaSuccess;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (double) n;
        if (ok && (best == 0 || ms < best)) best = ms;
    }
    if (to) cudaFree(to);
    if (!ok) cudaGetLastError();
    return ok ? best : 0;
}

bool PromptPath::start_routed(std::string& err) {
    if (copy_ms_.locked == 0) return true;   // no room, nothing was pinned for them
    const bool probed = copy_ms_.locked > 0;   // else its pins may already have been the ones past what the driver backs: on to the check
    const RoutedRoom room = routed_room(m_.geo().n_expert, m_.geo().n_used, m_.geo().n_latent);
    uint64_t left = 0;   // what the driver still backs, where it tells: a room the start can do without does not go past it
    const bool told = routed_pins_left(left), backed = routed_room_backed(all_locked_, told, left, room.pinned());
    if (probed && backed && routed_open()) {
        basalt::log::info("basalt mistral5", "prompt path: routed reads hold %llu MiB of the %llu MiB of RAM the experts left",
                          (unsigned long long) ((room.pinned() + room.pageable) >> 20),
                          (unsigned long long) ((m_.tier_ram_room() - m_.tier()->ram_bytes()) >> 20));
    } else if (probed) {
        cudaGetLastError();
        routed_close();
        basalt::log::warn("basalt mistral5", "prompt path: no page-locked room for routed reads, every read copies all off-card experts in");
        if (!backed) return true;   // nothing was pinned for it
    }
    // as after the tier's pins: past what the driver backs the card stops answering for good, so the start ends here, not a request
    std::string dead;
    if (core::devices_allocate({-1}, dead)) return true;
    if (acts_) {   // the room goes back first, reads do without it
        routed_close();
        if (core::devices_allocate({-1}, dead)) {
            basalt::log::warn("basalt mistral5", "prompt path: the card could not allocate beside the routed reads' room, every read copies all off-card experts in");
            return true;
        }
    }
    err = "the device cannot allocate after pinning the routed reads' room (" + dead + "); pin less with a smaller --resident-budget-gib";
    return false;
}

int PromptPath::stage_of(int off) const { return routed_ ? (routed_stage_.need(off) + 1) / 2 : group_ > 0 ? std::min(off, group_) : off; }

// The experts each layer of a read of `rows` rows gets ahead, none for 0. Only from page-locked memory: a copy from other memory would hold
// the host.
void PromptPath::plan_ahead(int rows) {
    const int layers = m_.geo().n_moe;
    routed_stage_.ahead.assign((size_t) layers + 1, 0);
    for (int l = 0; l < layers && rows > 0; ++l)
        if (link_free(l)) routed_stage_.ahead[(size_t) l] = std::min(off_most_, choices_.ahead(l, rows, pass_copy_ms_));
}

// Layer `l`'s to the card, the likeliest first, once the link is free.
void PromptPath::copy_ahead(int l) {
    ahead_layer_ = -1;
    const int n = routed_stage_.ahead[(size_t) l];
    if (n <= 0) return;
    const uint8_t* const* host = off_host_.data() + (size_t) l * m_.geo().n_expert;
    choices_.likely(l, [&](int e) { return host[e] != nullptr; }, n, ahead_);
    if (ahead_.empty()) return;
    if (cudaStreamWaitEvent(copy_, free_ev_[0], 0) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the copies ahead cannot wait for a layer's own");
    for (size_t k = 0; k < ahead_.size(); ++k) {
        batch_dst_.push_back(routed_slot(routed_stage_.ahead_at(l, (int) k)));
        batch_src_.push_back(host[ahead_[k]]);
        batch_len_.push_back(m_.pack().experts[(size_t) l].blob_bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
    if (cudaEventRecord(ahead_ev_, copy_) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the copies ahead cannot be waited for");
    ahead_layer_ = l;
    r_ahead_ += ahead_.size();
}

// The experts off the card are read from RAM by the pool and by the link alike, so all of them must be there (none in the mapped file);
// a layer the driver did not page-lock is one too (experts_routed). The split follows measured times and with it which experts the CPU
// rounds, so a start whose text has to repeat reads in passes.
const char* PromptPath::routed_unfit() const {
    const core::ExpertTier* tier = m_.tier();
    if (core::current_device_unified_memory()) return "the card shares the host's memory";
    if (!tier || !tier->pool()) return "no CPU pool";
    if (!tier->peers().empty()) return "a second card holds experts";
    if (tier->visit_reads()) return "decode windows read experts from the file";   // they move the RAM copies
    if (m_.flags().reproducible || m_.flags().diag_tier_frozen) return "the text has to repeat";
    if (m_.vram_loan()) return "the prompt's buffers are lent out";   // the staging is one layer's then, a routed read copies into two
    const Geometry& g = m_.geo();
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert; ++e)
            if (!tier->locate(l, e).dev && !tier->ram_blob(l, e)) return "not every expert off the card is in RAM";
    return nullptr;
}

bool PromptPath::routed_pays(int rows) {
    if (rows == judged_rows_) return judged_;
    judged_rows_ = rows, judged_ = false;
    if (rows < 1 || rows > kMaxChunk || !acts_ || !routed_fits()) return false;   // acts_: the room is open
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    if (timed_rows_ > 0) {
        float ms = 0;
        if (cudaEventQuery(pass_ev_[1]) != cudaSuccess || cudaEventElapsedTime(&ms, pass_ev_[0], pass_ev_[1]) != cudaSuccess) {
            cudaGetLastError();
        } else if (ms > 0) {
            const double each = (double) ms / timed_rows_ / g.n_moe;
            pass_ms_ = pass_ms_ > 0 ? std::min(pass_ms_, each) : each;
        }
        timed_rows_ = 0;
    }
    if (pass_link_timed_ > 0) {
        float ms = 0;
        if (cudaEventQuery(pass_link_ev_[1]) != cudaSuccess || cudaEventElapsedTime(&ms, pass_link_ev_[0], pass_link_ev_[1]) != cudaSuccess)
            cudaGetLastError();
        else if (ms > 0)
            pass_copy_ms_ = routed_retimed(pass_copy_ms_, ms, pass_link_timed_), pass_staged_ = pass_link_timed_;
        pass_link_timed_ = 0;
    }
    if (card_rows_ <= 0) {   // no routed read yet: what the pool's batches took so far, a job an expert's weights read once
        const bk::cpu::ExpertPool* pool = tier->pool();
        const double ms = pool->ms_multi_gu + pool->ms_multi_down;
        if (pool->multi_bytes <= 0 || ms <= 0) return false;
        job_ms_ = (double) m_.pack().experts[0].blob_bytes * ms / (double) pool->multi_bytes;
    }
    std::vector<uint8_t> off((size_t) g.n_expert);
    routed_stage_.own.assign((size_t) g.n_moe, 0);
    double split = 0, copies = 0;
    for (int l = 0; l < g.n_moe; ++l) {
        int n = 0;
        bool locked = true;   // the driver page-locks whole layers
        for (int e = 0; e < g.n_expert; ++e)
            if ((off[(size_t) e] = tier->locate(l, e).dev == nullptr)) ++n, locked = tier->pinned_blob(l, e) != nullptr;
        const double copy_ms = copy_ms_.of(locked);
        const int early = link_free(l) ? std::min(n, choices_.ahead(l, rows, pass_copy_ms_)) : 0;
        const RoutedSplit s = choices_.expect(l, off.data(), rows, std::min(n, RoutedStage::kOwn), bk::cpu::MAXT, copy_ms, job_ms_, early);
        routed_stage_.own[(size_t) l] = RoutedStage::own_for(s.copies);
        split += routed_layer_ms(s, copy_ms, job_ms_);
        copies += pass_layer_ms(n, pass_staged_, locked ? pass_copy_ms_ : 0, copy_ms);
    }
    // a few rows cost more each than many: a pass's time bounds the reads longer than the routed ones before
    double card = card_rows_ > 0 ? card_ms_ / card_rows_ : pass_ms_ > 0 ? pass_ms_ : -1;
    if (pass_ms_ > 0 && rows > card_rows_) card = std::min(card, pass_ms_);
    if (card > 0) card *= (double) rows * g.n_moe;
    judged_ = mistral5::routed_pays(split, card, copies) || routed_first(rows, card_rows_ > 0);
    // Only routed reads measure the pool and the card's part. One that another load held up would keep every later read out, so what
    // they measured fades a little with each read they refuse, and one is tried again.
    if (!judged_ && card_rows_ > 0) job_ms_ *= 0.99, card_ms_ *= 0.99;
    return judged_;
}

// The experts' tables as begin() wrote them, to the card.
bool PromptPath::write_tables(cudaStream_t st) {
    return cudaMemcpyAsync((void*) up_ptrs_, up_h_.data(), up_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaMemcpyAsync((void*) dn_ptrs_, dn_h_.data(), dn_h_.size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    std::vector<void*> dst;   // off the lists first: a refused copy throws, and nothing of them may come with a later read
    decltype(batch_src_) src;
    decltype(batch_len_) len;
    dst.swap(batch_dst_), src.swap(batch_src_), len.swap(batch_len_);
    if (ok && core::memcpy_batch_async(dst, src, len, st)) return;
    ok = false;
    for (size_t i = 0; i < dst.size(); ++i) queue_copy(dst[i], src[i], len[i], kind, st, "an expert's weights");
}

// Open buffers wide enough for the read serve it both ways, but for a staging opened for a routed read alone; a pass when it was asked for as
// many chunks (it may hold fewer, for want of room), or inside an external loan, where every pass is one chunk. Groups serve any read but one
// that pays as a routed one, which needs a staging of its own. False: begin() opens anew.
bool PromptPath::take_open(cudaStream_t st, int rows) {
    if (group_ > 0 && rows <= rows_ && routed_pays(rows)) return false;
    const bool pass = !staging_ || (!small_ && (boundary_ >= 0 || group_ > 0 || pass_serves(rows, rows_, pass_cap(), asked_, ride_, rode_)));
    const bool routed = staging_ && group_ == 0 && chunk_by_chunk(rows, rows_, pass_slots(), pass) && routed_pays(std::min(rows, rows_));
    if (!routed && !pass) return false;
    // the layers of a routed read before wrote their own entries: a pass reads its tables again
    if (routed_ && !routed && !write_tables(st)) return false;
    routed_ = routed;
    if (routed) plan_ahead(std::min(rows, rows_)), routed_stage_.fit(off_most_);
    return true;
}

void PromptPath::routed_end() {
    if (cpu_pending_) cpu_fut_.wait(), cpu_pending_ = false;
    if (r_layers_) {
        char held[64] = "";
        if (!all_locked_) std::snprintf(held, sizeof held, ", %.3f from memory that is not page-locked", copy_ms_.held);
        basalt::log::info("basalt mistral5", "prompt path: a routed read, %.0f experts a layer copied in and %.0f ahead of its choices (%.0f of them "
                          "chosen), the pool computed %.0f of the %.0f pairs off the card (%.3f ms a copy%s, %.3f ms a job, %.1f us a row until the "
                          "choices are back)",
                          (double) r_copies_ / r_layers_, (double) r_ahead_ / r_layers_, (double) r_ahead_hit_ / r_layers_, (double) r_cpu_ / r_layers_,
                          (double) r_off_ / r_layers_, copy_ms_.locked, held, job_ms_,
                          card_rows_ > 0 ? 1e3 * card_ms_ / card_rows_ : 0.);
    }
    r_layers_ = r_copies_ = r_cpu_ = r_off_ = r_ahead_ = r_ahead_hit_ = 0;
    ahead_layer_ = behind_layer_ = products_layer_ = -1;
    routed_ = false;
}

void PromptPath::routed_close() {
    if (cpu_pending_) cpu_fut_.wait(), cpu_pending_ = false;
    for (void* p : {(void*) ids_h_, (void*) dst_h_, (void*) lat_h_, (void*) cpu_out_, (void*) tab_h_})
        if (p) cudaFreeHost(p);
    if (ids_d_) cudaFree(ids_d_);
    if (acts_) platform::free_aligned(acts_);
    ids_h_ = dst_h_ = ids_d_ = nullptr;
    lat_h_ = cpu_out_ = nullptr;
    tab_h_ = nullptr;
    acts_ = nullptr;
}

// The room of routed_room(), whole at once: nothing of it grows or moves under a stream.
bool PromptPath::routed_open() {
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    const RoutedRoom room = routed_room(g.n_expert, g.n_used, g.n_latent);
    act_stride_ = routed_act_stride(g.n_latent);
    for (int l = 0; l < g.n_moe; ++l) act_stride_ = std::max(act_stride_, (tier->fmt(l).act_bytes + 63) & ~(size_t) 63);
    const auto pin = [](void* p, size_t n) { return cudaHostAlloc((void**) p, n, cudaHostAllocMapped) == cudaSuccess; };
    if (!pin(&ids_h_, room.choices) || !pin(&dst_h_, room.choices) || !pin(&lat_h_, room.latent) || !pin(&tab_h_, room.table) ||
        !pin(&cpu_out_, room.pool) || cudaMalloc((void**) &ids_d_, room.choices) != cudaSuccess ||
        !(acts_ = (uint8_t*) platform::alloc_aligned((size_t) kRoutedRows * act_stride_, 64)))
        return false;
    cnt_.assign((size_t) g.n_expert, 0);
    chosen_.assign((size_t) g.n_expert, 0);
    job_of_.assign((size_t) g.n_expert, -1);
    quant_.assign((size_t) kRoutedRows, 0);
    return true;
}

void PromptPath::experts_routed(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, n = rows * g.n_used;
    const uint64_t bytes = m_.pack().experts[(size_t) l].blob_bytes;
    core::ExpertTier* tier = m_.tier();
    const uint8_t* const* host = off_host_.data() + (size_t) l * NE;
    const auto t0 = std::chrono::steady_clock::now();
    queue_copy(ids_h_, ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st, "a layer's choices");
    queue_copy(lat_h_, lat, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, st, "a layer's activations");
    float free_ms = 0;
    cudaEventRecord(free_ev_[1], st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: a layer's choices did not come back");
    if (cudaEventElapsedTime(&free_ms, free_ev_[0], free_ev_[1]) != cudaSuccess) cudaGetLastError(), free_ms = 0;
    if (link_timed_ > 0) {   // the copies of the routed layer before: a link that was held up when it was probed does not stay slow
        float ms = 0;
        if (cudaEventElapsedTime(&ms, link_ev_[0], link_ev_[1]) != cudaSuccess) cudaGetLastError();
        else if (double& now = copy_ms_.of(link_locked_); ms > 0) now = routed_retimed(now, ms, link_timed_);
        link_timed_ = 0;
    }
    if (l == 0) products_ms_ = 0;
    if (products_layer_ >= 0) {   // from the routed layer before's last copy to the end of its products
        float ms = 0;
        if (cudaEventElapsedTime(&ms, free_ev_[0], products_ev_) != cudaSuccess) cudaGetLastError();
        else if (ms > 0) products_[(size_t) products_layer_].saw(products_rows_, ms), products_ms_ = l > 0 ? ms : 0;
        products_layer_ = -1;
    }
    if (l == 0) card_ms_ *= 0.5, card_rows_ *= 0.5;   // older reads count half as much as the next
    card_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / g.n_moe;
    card_rows_ += (double) rows / g.n_moe;
    std::fill(chosen_.begin(), chosen_.end(), 0);
    for (int i = 0; i < n; ++i)
        if (const int e = ids_h_[i]; e >= 0 && e < NE) ++chosen_[(size_t) e];
    choices_.saw(l, chosen_, rows, free_ms);
    int off = 0;
    for (int e = 0; e < NE; ++e) off += cnt_[(size_t) e] = host[e] ? chosen_[(size_t) e] : 0;
    const bool came = ahead_layer_ == l;
    ahead_hit_.clear();   // these are on the card already
    if (came)
        for (size_t k = 0; k < ahead_.size(); ++k)
            if (std::exchange(cnt_[(size_t) ahead_[k]], 0) > 0) ahead_hit_.push_back((int32_t) k);
    r_ahead_hit_ += ahead_hit_.size();
    order_.clear();
    for (int e = 0; e < NE; ++e)
        if (cnt_[(size_t) e] > 0) order_.push_back(e);
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return cnt_[(size_t) a] > cnt_[(size_t) b]; });
    const bool locked = order_.empty() || tier->pinned_blob(l, order_[0]) != nullptr;   // the driver page-locks whole layers
    // what the link did not bring in time, which now comes beside the pool
    const double late = came ? std::max(0., (double) ahead_.size() - free_ms / pass_copy_ms_) : 0;
    const RoutedSplit split = routed_split(order_, cnt_, routed_stage_.own_room(l, came ? (int) ahead_.size() : 0), bk::cpu::MAXT, copy_ms_.of(locked),
                                           job_ms_, late * copy_ms_.of(locked) + (products_[(size_t) l].known() ? products_[(size_t) l].at(rows) : products_ms_));
    const int copies = split.copies, left = split.pool_rows;
    held_.clear();
    std::copy(up_h_.begin() + (size_t) l * NE, up_h_.begin() + (size_t) (l + 1) * NE, tab_h_);
    std::copy(dn_h_.begin() + (size_t) l * NE, dn_h_.begin() + (size_t) (l + 1) * NE, tab_h_ + NE);
    const size_t down_off = (size_t) ((const uint8_t*) dn_h_[(size_t) l * NE] - (const uint8_t*) up_h_[(size_t) l * NE]);
    for (const int32_t k : ahead_hit_) {
        uint8_t* at = routed_slot(routed_stage_.ahead_at(l, k));
        const size_t e = (size_t) ahead_[(size_t) k];
        tab_h_[e] = at, tab_h_[NE + e] = at + down_off;
    }
    // Without an `out` the mixer runs on `st` next. All copies in share one queue of the card, so the small ones for the products go right behind
    // the layer's own too: on `st` they would wait there for the experts ahead, and the mixer with them.
    const bool behind = out == nullptr;
    const cudaStream_t link = behind ? copy_ : st;
    if (came && !behind) cudaStreamWaitEvent(st, ahead_ev_, 0);   // also before this layer's own copies: they are timed alone
    for (int k = 0; k < copies; ++k) {
        const int e = order_[(size_t) k];
        uint8_t* to = routed_slot(routed_stage_.own_at(l, k));
        if (locked) {
            batch_dst_.push_back(to);
            batch_src_.push_back(host[e]);
            batch_len_.push_back(bytes);
        } else {
            held_.push_back({to, host[e]});
        }
        tab_h_[e] = to, tab_h_[NE + e] = to + down_off;
        cnt_[(size_t) e] = 0;   // the card's
    }
    const auto timed = [&](auto&& copy) {
        const bool begun = copies > 0 && (!locked || batch_dst_.size() == (size_t) copies) && cudaEventRecord(link_ev_[0], link) == cudaSuccess;
        copy();
        if (begun && cudaEventRecord(link_ev_[1], link) == cudaSuccess) link_timed_ = copies, link_locked_ = locked;
    };
    if (locked) {
        timed([&] { flush_copies(cudaMemcpyHostToDevice, link); });
        cudaEventRecord(free_ev_[0], link);
    }
    // the pool's share: jobs of up to MAXT rows an expert, the rows past its room in turns (cpu_merge)
    std::fill(quant_.begin(), quant_.begin() + rows, 0);
    pool_turn();
    late_.clear();
    if (left > 0)
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= NE || cnt_[(size_t) e] == 0) continue;
            if (cpu_n_ < kRoutedPoolRows) pool_pair({i, e, host[e]});
            else late_.push_back({i, e, host[e]});
            quant_[(size_t) (i / g.n_used)] = 1;
            ids_h_[i] = -1;   // the card leaves the pair out
        }
    units_ = routed_turn_units(jobs_.size(), cpu_n_, bk::cpu::MAXT);
    if (cpu_n_ > 0) {
        const bk::cpu::NativeFmt* f = late_f_ = &tier->fmt(l);
        bk::cpu::ExpertPool* pool = tier->pool();
        // (a system out of threads runs it when the merge asks for it)
        cpu_fut_ = std::async(std::launch::async | std::launch::deferred, [this, f, pool, rows, LT] {
            const auto t = std::chrono::steady_clock::now();
            for (int r = 0; r < rows; ++r)
                if (quant_[(size_t) r]) bk::cpu::native_quant_act(*f, lat_h_ + (size_t) r * LT, acts_ + (size_t) r * act_stride_);
            pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        });
        cpu_pending_ = true;
    }
    // a copy from memory that is not page-locked holds the host: the pool is at work beside it
    if (!locked) {
        timed([&] {
            for (const auto& [to, from] : held_) queue_copy(to, from, bytes, cudaMemcpyHostToDevice, st, "an expert's weights");
        });
        cudaEventRecord(free_ev_[0], st);
    }
    queue_copy(ids_d_, ids_h_, (size_t) n * 4, cudaMemcpyHostToDevice, link, "the card's share of the choices");
    queue_copy((void*) (up_ptrs_ + (size_t) l * NE), tab_h_, (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, link, "a layer's expert table");
    queue_copy((void*) (dn_ptrs_ + (size_t) l * NE), tab_h_ + NE, (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, link, "a layer's expert table");
    if (!behind) routed_products(l, rows, out, st);
    else if (cudaEventRecord(behind_ev_, link) == cudaSuccess) behind_layer_ = l, behind_rows_ = rows;
    else throw std::runtime_error("mistral5 prompt: a layer's experts cannot be waited for");
    ++r_layers_, r_copies_ += (uint64_t) copies, r_cpu_ += (uint64_t) cpu_n_ + late_.size(), r_off_ += (uint64_t) off;
    (void) cudaStreamQuery(link);   // submit what is queued: the copies ahead must not hold back the event before them
    copy_ahead(l + 1);
}

// The card's rows of layer `l`, whose experts and tables are on the card.
void PromptPath::routed_products(int l, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const bk::cpu::NativeFmt& f = m_.tier()->fmt(l);
    const size_t at = (size_t) l * g.n_expert;
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + at), reinterpret_cast<const unsigned long long*>(dn_ptrs_ + at),
                    route_act_, rows, ids_d_, rows, (int64_t) rows * g.n_used, out, st, f.sparse_down, f.down_sectors);
    if (cudaEventRecord(products_ev_, st) == cudaSuccess) products_layer_ = l, products_rows_ = rows;
    (void) cudaStreamQuery(st);   // submit the products: the host waits for the pool next
}

void PromptPath::pool_turn() {
    jobs_.clear();
    std::fill(job_of_.begin(), job_of_.end(), -1);
    cpu_n_ = 0;
}

// One (row, expert) pair into the jobs of the turn in hand, up to MAXT rows of an expert a job.
void PromptPath::pool_pair(const PoolPair& p) {
    int& j = job_of_[(size_t) p.expert];
    if (j < 0 || jobs_[(size_t) j].nt == bk::cpu::MAXT) {
        j = (int) jobs_.size();
        jobs_.emplace_back();
        jobs_.back().blob = p.blob;
    }
    bk::cpu::ExpertJobMulti& job = jobs_[(size_t) j];
    job.nact[job.nt] = acts_ + (size_t) (p.pair / m_.geo().n_used) * act_stride_;
    job.out[job.nt++] = cpu_out_ + (size_t) cpu_n_ * m_.geo().n_latent;
    dst_h_[cpu_n_++] = p.pair;
}

void PromptPath::cpu_merge(float* out, cudaStream_t st) {
    if (behind_layer_ >= 0) {
        cudaStreamWaitEvent(st, behind_ev_, 0);
        routed_products(std::exchange(behind_layer_, -1), behind_rows_, out, st);
    }
    if (!cpu_pending_) return;
    cpu_pending_ = false;
    const double ms = cpu_fut_.get();
    if (units_ > 0) job_ms_ = routed_retimed(job_ms_, ms, units_);
    bk::scatter_rows_f32(cpu_out_, out, dst_h_, cpu_n_, m_.geo().n_latent, st);   // both page-locked: the card reads them in place
    for (size_t at = 0; at < late_.size();) {
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 prompt: the pool's rows did not reach the card");
        pool_turn();
        while (at < late_.size() && cpu_n_ < kRoutedPoolRows) pool_pair(late_[at++]);
        m_.tier()->pool()->run_split_multi_native(*late_f_, jobs_.data(), (int) jobs_.size());
        bk::scatter_rows_f32(cpu_out_, out, dst_h_, cpu_n_, m_.geo().n_latent, st);
    }
    late_.clear();
    cpu_n_ = 0;
}

}  // namespace basalt::models::mistral5
