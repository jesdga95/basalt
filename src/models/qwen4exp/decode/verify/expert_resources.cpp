#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "peer_coverage.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/series.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

int Verifier::tile_type(int64_t l) const {
    // NVFP4: CUDA0's groups run on the tiles whichever tier the window's other experts sit in (the CPU share runs the q8_1
    // dot on its own rows). Beside a peer card or a layer split's stage, CUDA0 keeps the tiles for the all-resident graph.
    const int t = tile_format(l);
    const bool alone = peer_ == nullptr && xpeers_.empty() && lb_ == 0 && (le_ < 0 || le_ == g_->n_layers);
    return t == 40 && !(ar_on() || alone) ? 0 : t;
}

int Verifier::tile_format(int64_t l) const {
    if (g_ == nullptr || g_->dense() || l < 0) return 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native || (size_t) l >= lay.fmt.size() || lay.has_per_expert(l)) return 0;
    const auto& f = lay.fmt[(size_t) l];
    if (f.n_embd != 2048 || (f.n_ff != 512 && f.n_ff != 256) || f.up_type != f.gu_type || f.d_type != f.gu_type) return 0;
    const basalt::kernels::NativeExpertLayout L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
    if (f.gu_type == 40 && L.bytes == basalt::kernels::moe::tail_offset(2048, (int) f.n_ff) + 16) return 40;
    if (f.gu_type == 46 && L.bytes == lay.blob_bytes(l)) return 46;
    return 0;
}
using namespace verify_detail;

// The staged copies of the last batch window, in ns: [layer * 2] the copy's start and [layer * 2 + 1] its end (0: none this window)
bool Verifier::link_stamps(std::vector<unsigned long long>& out) {
    if (link_st_ == nullptr) return false;
    out.assign((size_t) (le_ - lb_) * 2, 0);
    const OnDevice on_device(device_);
    return cudaMemcpy(out.data(), link_st_, out.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool Verifier::dm_init(std::string& err) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const char* why = nullptr;
    peer_only_tail_ = false;
    bool needs_coverage = false;
    bool fine = false;   // the planner is off because nothing needs it
    const bool peers = peer_ != nullptr || !xpeers_.empty();
    // an EXL3/STQ pack: the float-row layers (CPU warm-up and the peer's EXL3 product)
    const bool float_rows = std::any_of(lay.fmt.begin(), lay.fmt.end(), [](const basalt::kernels::cpu::NativeFmt& f) {
        return f.gu_act == basalt::kernels::cpu::kNativeActF32;
    });
    const int64_t layer_end = le_ < 0 ? g.n_layers : le_;
    // a split stage's slot table covers its own cache, and the upload reads every layer's slot ids, so a width the
    // grouped kernels take on one card stays off here. 640-wide layers still join, as they do on a peer.
    const bool split = lb_ != 0 || layer_end != g.n_layers;
    // a window's rows: the same on one card and beside a peer (the peer's groups run in tiles), kDmCap entries at most
    const int rows = (std::min)((int) kVerifyDmMaxRows, (int) (kDmCap / (std::max)((int64_t) 1, ss_->k)));
    // A model that starts with every expert of its card in VRAM runs the zero-doorbell graph and takes the tail once
    // some leave (refresh_ar), so its tail is built here all the same; beside a peer card the experts that leave are the
    // ones the peer holds copies of, and the tail brings the head and mixer splits with it.  A stage of a layer split
    // keeps the host-planned doorbell graph for those windows, and a forced zero-doorbell graph never leaves.
    const bool leaves = !split && !ar_forced_;
    if (!lay.native) why = "the experts are not a native pack";
    else if (all_resident_ && !leaves) { why = "every expert is resident"; fine = true; }
    else if (hits_.h_res == nullptr) why = "no host residency table";
    else if ((int64_t) std::min(max_t_, rows) * ss_->k > kDmCap) why = "the window is too large";   // (a batch window of more rows than a segment runs the host-planned tail)
    for (int64_t l = 0; why == nullptr && l < g.n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        // A host-planned miss can run on the GPU over PCIe. The device plan always sends it to the CPU,
        // whose Q5_K dot rounds differently. Keep these pairs on the host plan unless both cards cover the model.
        if (f.d_type == 13 && (f.gu_type == 8 || f.gu_type == 13)) needs_coverage = true;
        if (!dec_moe_layer_ok(f, peers || split)) why = "an expert format the kernels do not cover";
        // a split stage with no peer keeps the 640-wide tail: its slot table covers its own cache. NVFP4 2048 x 512
        // joins when a peer card is present.
        else if (split && !peers && f.n_ff != 640) why = "an expert format the kernels do not cover";
        // mixed-rate EXL3/STQ layers (v8 descriptors) have no peer device product yet
        else if (peers && f.gu_act == basalt::kernels::cpu::kNativeActF32 &&
                 (lay.has_per_expert(l) || !basalt::kernels::exl3_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)))
            why = "mixed-rate EXL3/STQ layers stay on the host-planned tail";
    }
    if (why == nullptr && needs_coverage) {
        if (basalt::models::qwen4exp::shape_index() != basalt::models::qwen4exp::kA3bShape ||
            split || all_resident_ || peer_ == nullptr || !xpeers_.empty() || route_prior_ > 0.0f || route_tail_skip_ > 0 ||
            !peer_coverage(hits_.h_res, peer_->residency(), (size_t) g.n_layers * g.n_expert)) {
            why = "these Q5_K down pairs require full two-card residency with standard routing";
            fine = true;
        } else if (kv_loan_expected_) {
            // Even after a fallback the graph allocations change how many expert slots a KV grow takes.
            // Keep the host plan from the start when the configured context already needs a loan.
            why = "the configured KV needs room from the expert cache";
            fine = true;
        } else {
            peer_only_tail_ = true;
        }
    }
    if (why != nullptr) {
        if (fine) basalt::log::info("basalt verify", "the device-planned MoE tail is not needed: %s", why);
        else if (all_resident_ && lay.native) basalt::log::info("basalt verify", "the device-planned MoE tail is off: %s (every expert is resident)", why);
        else basalt::log::warn("basalt verify", "the device-planned MoE tail is off: %s", why);
        if (route_tail_skip_ > 0) basalt::log::info("basalt verify", "route-tail-skip is off: it needs the device-planned MoE tail");
        if (route_prior_ > 0.0f) basalt::log::info("basalt verify", "route-prior is off: it needs the device-planned MoE tail");
        route_tail_skip_ = 0;
        route_prior_ = 0.0f;
        return true;
    }
    DecMoe* d = new DecMoe;
    dm_ = d;
    // the tail holds every row of the windows this verifier takes (max_t_), up to its own cap; a window of more rows
    // than the tail holds stays host-planned (stage_batch), and the mixer split stays whole on CUDA0 instead of
    // cutting its rows below kDmMixMaxT (gs_init)
    dm_rows_ = std::min(elastic_series_ ? elastic_series_ : max_t_, rows);
    if (elastic_series_ && dm_rows_ == elastic_series_ && !all_resident_) series_rows_ = dm_rows_;
    if (allow_series_) series_rows_ = basalt::models::qwen4exp::series::rows(dm_rows_, solo_max_t());
    const int64_t LE = g.n_layers * g.n_expert, N = g.n_embd, T = dm_rows_, K = ss_->k;
    d->rings = le_ - lb_;
    d->x_stride = (size_t) (T * N);
    d->xq_stride = (size_t) (T * (N / 32) * 36);
    d->xh_stride = basalt::kernels::dec_moe_xh_bytes((int) N) / (size_t) kVerifyDmMaxRows * (size_t) T;
    bool ok = cudaMalloc((void**) &d->res0, (size_t) LE * 4) == cudaSuccess &&
              cudaMalloc((void**) &d->res1, (size_t) LE * 4) == cudaSuccess &&
              cudaMalloc((void**) &d->plan, sizeof(DmPlan)) == cudaSuccess &&
              cudaMalloc((void**) &d->ctr, 64) == cudaSuccess && cudaMemset(d->ctr, 0, 64) == cudaSuccess &&
              cudaMemset(d->res1, 0xff, (size_t) LE * 4) == cudaSuccess &&
              mapped((size_t) d->rings * sizeof(DmRing), (void**) &d->h_ring, (void**) &d->m_ring) &&
              mapped((size_t) d->rings * d->x_stride * 4, (void**) &d->h_x, (void**) &d->m_x) &&
              mapped((size_t) d->rings * d->xq_stride, (void**) &d->h_xq, (void**) &d->m_xq) &&
              mapped(256, (void**) &d->h_w, (void**) &d->m_w) &&
              mapped((size_t) (T * K * N) * 4, (void**) &d->h_rows, (void**) &d->m_rows) &&
              cudaMalloc(&d->xq_pub, d->xq_stride) == cudaSuccess &&
              cudaMalloc((void**) &d->pub, (size_t) d->rings * 16) == cudaSuccess &&
              cudaMemset(d->pub, 0, (size_t) d->rings * 16) == cudaSuccess &&
              cudaMalloc((void**) &d->cseen, 4) == cudaSuccess && cudaMemset(d->cseen, 0, 4) == cudaSuccess &&
              cudaMalloc((void**) &d->landed, (size_t) (d->rings + 1) * 4) == cudaSuccess &&
              cudaMemset(d->landed, 0, (size_t) (d->rings + 1) * 4) == cudaSuccess;
    if (ok && cudaHostAlloc((void**) &d->landed_pin, DecMoe::kPinSlots * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        d->landed_pin = nullptr;
    }
    if (ok && hits_.slot_off != nullptr && hits_.n_slots > 0)
        ok = cudaMalloc((void**) &d->slot_off, (size_t) hits_.n_slots * 8) == cudaSuccess &&
             basalt::core::device_copy(d->slot_off, hits_.slot_off, (size_t) hits_.n_slots * 8, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok)
        ok = cudaMalloc((void**) &d->ptab0, (size_t) LE * 8) == cudaSuccess &&
             cudaMemset(d->ptab0, 0, (size_t) LE * 8) == cudaSuccess &&
             basalt::kernels::dec_moe_table_load(cs_);   // dm_sync's table puts on the window's stream
    if (ok && diagnostics().wait_stats)
        ok = cudaMalloc((void**) &d->wstat, kDmStatWords * 8) == cudaSuccess &&
             cudaMemset(d->wstat, 0, kDmStatWords * 8) == cudaSuccess;
    if (ok && (route_tail_skip_ > 0 || route_prior_ > 0.0f))
        ok = cudaMalloc((void**) &d->route_counts, 8 * 8) == cudaSuccess && cudaMemset(d->route_counts, 0, 8 * 8) == cudaSuccess;
    route_file_frac_ = 0.0f;
    if (ok && route_tail_skip_ > 0 && warm_src_ != nullptr && hits_.h_res != nullptr) {
        auto peer_holds = [&](int64_t idx) {
            if (peer_ != nullptr && peer_->valid() && idx < (int64_t) peer_->residency().size() &&
                peer_->residency()[(size_t) idx] >= 0)
                return true;
            for (const PeerExperts* xpe : xpeers_)
                if (xpe != nullptr && xpe->valid() && idx < (int64_t) xpe->residency().size() &&
                    xpe->residency()[(size_t) idx] >= 0)
                    return true;
            return false;
        };
        int64_t n_file = 0, n_off = 0;
        for (int64_t i = 0; i < LE; ++i) {
            if (hits_.h_res[i] >= 0 || peer_holds(i)) continue;
            ++n_off;
            const int64_t l = i / g.n_expert, e = i % g.n_expert;
            int fd = -1;
            uint64_t off = 0;
            if (warm_src_->resident_blob(l, e) == nullptr && warm_src_->file_extent(l, e, fd, off)) ++n_file;
        }
        if (n_file > 0 && n_off > 0) route_file_frac_ = (float) n_file / (float) n_off;
    }
    if (!ok) { err = "verify: device-planned MoE buffers"; return false; }
    d->rows_words = (size_t) (T * K * N);
    d->tags = d->wstat == nullptr;
    d->pexl = float_rows && peers;
    d->shadow0.assign((size_t) LE, INT32_MIN);
    d->shadow1.assign((size_t) LE, -1);
    d->pin_stride = (size_t) LE * 24;   // [res0 | ptab0 | res1 | ptab1] per slot
    if (cudaHostAlloc((void**) &d->pin, d->pin_stride * DecMoe::kPinSlots, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        d->pin = nullptr;
    }
    // the warm-ups' predictors, quantized once: every layer's router in int8 for the peer's, in 4-bit for the CPU pool's
    // the CPU warm-up is for layers with q8 activation rows
    const bool cpu_warm = warm_pool_ != nullptr && warm_src_ != nullptr && K <= 16 && !float_rows &&
                          std::all_of(lay.fmt.begin(), lay.fmt.end(), [&](const basalt::kernels::cpu::NativeFmt& f) {
                              return f.bytes == lay.fmt[0].bytes && f.down_off == lay.fmt[0].down_off;
                          });
    std::vector<int8_t> rq_h;
    std::vector<float> rs_h;
    std::vector<uint8_t> rq4_h;
    std::vector<float> rs4_h;
    const bool peer_on = peer_ != nullptr && peer_->valid();
    const bool codes_ok = (cpu_warm || peer_on) &&
                          router_codes(*wt_, g, peer_on ? &rq_h : nullptr, peer_on ? &rs_h : nullptr,
                                       cpu_warm ? &rq4_h : nullptr, cpu_warm ? &rs4_h : nullptr);
    const bool router_ok = peer_on && codes_ok;
    if (peer_ != nullptr && peer_->valid()) {
        const OnDevice on(peer_->device());
        d->pdev = peer_->device();
        std::vector<NativeExpertLayout> ls((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const auto& f = lay.fmt[(size_t) l];
            ls[(size_t) l] = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
        }
        // the tensor-core experts: every layer NVFP4 2048 x 512 on the tiles (the main card's tile format), on every peer card
        // that holds their kernel; the rows are then f16 for all of them
        bool tile_all = dec_moe_peer_tile_ok();
        for (int64_t l = 0; tile_all && l < g.n_layers; ++l) tile_all = tile_format(l) == 40;
        for (PeerExperts* xpe : xpeers_) {
            if (!tile_all || xpe == nullptr || !xpe->valid()) continue;
            const OnDevice onx(xpe->device());
            tile_all = dec_moe_peer_tile_ok();
        }
        d->ptile = tile_all;
        d->pblocks = dec_moe_peer_blocks(d->ptile, false, d->pexl);
        if (d->ptile && !mapped((size_t) d->rings * d->xh_stride, (void**) &d->h_xh, (void**) &d->m_xh)) {
            err = "verify: device-planned MoE f16 rows";
            return false;
        }
        ok = d->pblocks > 0 && cudaStreamCreateWithFlags(&d->ps, cudaStreamNonBlocking) == cudaSuccess &&
             basalt::kernels::dec_moe_table_load(d->ps) &&
             cudaMalloc((void**) &d->ptab, (size_t) LE * 8) == cudaSuccess &&
             cudaMemset(d->ptab, 0, (size_t) LE * 8) == cudaSuccess &&
             cudaMalloc((void**) &d->lay, ls.size() * sizeof(NativeExpertLayout)) == cudaSuccess &&
             basalt::core::device_copy(d->lay, ls.data(), ls.size() * sizeof(NativeExpertLayout), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMalloc(&d->pscr, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
             cudaMemset(d->pscr, 0, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
             cudaMalloc((void**) &d->parr, 64) == cudaSuccess;
        d->tag = true;
        for (size_t i = 0; i < d->rows_words; ++i) ((volatile uint32_t*) d->h_rows)[i] = basalt::kernels::dec_moe_tag_word();
        if (!ok) { err = "verify: device-planned MoE peer buffers"; return false; }
        d->shadow1.assign((size_t) LE, INT32_MIN);
        // the EXL3 peer product runs on float rows: the ring's q8_1 rows are not published, so no L2 warm-up
        if (!d->pexl && (!router_ok || !warm_router(rq_h, rs_h, &d->rq, &d->rs)))
            basalt::log::warn("basalt verify", "the peer's L2 warm-up is off (a router the predictor does not cover)");
        // further peers: a window, ring and doorbell each; cards that hold several peers split their blocks
        std::vector<int> devs = {d->pdev};
        for (PeerExperts* xpe : xpeers_)
            if (xpe != nullptr && xpe->valid()) devs.push_back(xpe->device());
        auto sharing = [&](int dev) { return (int) std::count(devs.begin(), devs.end(), dev); };
        d->pblocks = std::max(1, d->pblocks / sharing(d->pdev));
        for (PeerExperts* xpe : xpeers_) {
            if (xpe == nullptr || !xpe->valid()) continue;
            if ((int) d->xp.size() == kDmMaxX) {
                basalt::log::warn("basalt verify", "the device plan serves %d further peers; the others' experts run on the CPU",
                                  kDmMaxX);
                break;
            }
            d->xp.emplace_back();
            DecMoe::XPeer& x = d->xp.back();
            x.peer = xpe;
            x.dev = xpe->device();
            {   // CUDA0 reads its residency
                const OnDevice on0(device_);
                ok = cudaMalloc((void**) &x.res, (size_t) LE * 4) == cudaSuccess &&
                     cudaMemset(x.res, 0xff, (size_t) LE * 4) == cudaSuccess &&
                     mapped((size_t) d->rings * sizeof(DmRing), (void**) &x.h_ring, (void**) &x.m_ring) &&
                     mapped(256, (void**) &x.h_w, (void**) &x.m_w);
            }
            {
                const OnDevice onx(x.dev);
                x.pblocks = std::max(1, dec_moe_peer_blocks(d->ptile, false, d->pexl) / sharing(x.dev));
                ok = ok && cudaStreamCreateWithFlags(&x.ps, cudaStreamNonBlocking) == cudaSuccess &&
                     basalt::kernels::dec_moe_table_load(x.ps) &&
                     cudaMalloc((void**) &x.ptab, (size_t) LE * 8) == cudaSuccess &&
                     cudaMemset(x.ptab, 0, (size_t) LE * 8) == cudaSuccess &&
                     cudaMalloc((void**) &x.lay, ls.size() * sizeof(NativeExpertLayout)) == cudaSuccess &&
                     basalt::core::device_copy(x.lay, ls.data(), ls.size() * sizeof(NativeExpertLayout), cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaMalloc(&x.pscr, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
                     cudaMemset(x.pscr, 0, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff, d->pexl)) == cudaSuccess &&
                     cudaMalloc((void**) &x.parr, 64) == cudaSuccess;
                if (ok && router_ok && d->rq != nullptr) (void) warm_router(rq_h, rs_h, &x.rq, &x.rs);
            }
            x.shadow.assign((size_t) LE, INT32_MIN);
            if (!ok) { err = "verify: device-planned MoE buffers of a further peer"; return false; }
        }
    }
    if (d->pdev >= 0) {
        hs_init();
        if (!peer_only_tail_) gs_init();   // keep the recurrent state on the main card across planner changes
    }
    if (cpu_warm && codes_ok) {
        CpuWarm* w = new CpuWarm;
        w->rq = std::move(rq4_h);
        w->rs = std::move(rs4_h);
        w->n_expert = (int) g.n_expert; w->n_embd = (int) N; w->k = (int) K; w->src = warm_src_;
        w->bytes = lay.fmt[0].bytes;
        w->down_off = lay.fmt[0].down_off;
        w->logits.assign((size_t) kVerifyDmMaxRows * g.n_expert, 0.0f);
        d->warm = w;
    }
    std::string served;
    if (d->pdev >= 0) {
        served = ", the peer card served by a persistent kernel (" + std::to_string(d->pblocks) + " blocks";
        for (const DecMoe::XPeer& x : d->xp) served += ", then " + std::to_string(x.pblocks) + " on CUDA" + std::to_string(x.dev);
        served += ")";
        if (d->ptile) served += " on the 16-bit tiles";
    }
    basalt::log::info("basalt verify", "the MoE tail planned on the device%s%s", served.c_str(),
                 all_resident_ ? ", for the windows with experts out of VRAM" : "");
    if (d->warm != nullptr)
        basalt::log::info("basalt verify", "the CPU pool warms its likeliest next-layer expert between doorbells");
    return true;
}

void Verifier::dm_free() {
    DecMoe* d = dm_;
    if (d == nullptr) return;
    hs_free();
    gs_free();
    if (d->warm != nullptr) {
        warm_pool_->idle_stop();
        delete d->warm;
    }
    if (d->pdev >= 0) {
        const OnDevice on(d->pdev);
        if (d->ps) { cudaStreamSynchronize(d->ps); cudaStreamDestroy(d->ps); }
        for (void* p : {(void*) d->ptab, (void*) d->lay, d->pscr, (void*) d->parr, (void*) d->rq, (void*) d->rs})
            if (p) cudaFree(p);
    }
    for (DecMoe::XPeer& x : d->xp) {
        {
            const OnDevice on(x.dev);
            if (x.ps) { cudaStreamSynchronize(x.ps); cudaStreamDestroy(x.ps); }
            for (void* p : {(void*) x.ptab, (void*) x.lay, x.pscr, (void*) x.parr, (void*) x.rq, (void*) x.rs})
                if (p) cudaFree(p);
        }
        if (x.res) cudaFree(x.res);
        for (void* h : {(void*) x.h_ring, (void*) x.h_w})
            if (h) cudaFreeHost(h);
    }
    for (void* p : {(void*) d->res0, (void*) d->res1, (void*) d->plan, (void*) d->ctr, (void*) d->slot_off,
                    d->xq_pub, (void*) d->wstat,
                    (void*) d->ptab0, (void*) d->pub, (void*) d->cseen, (void*) d->landed,
                    (void*) d->route_counts})
        if (p) cudaFree(p);
    if (d->pin) cudaFreeHost(d->pin);
    if (d->landed_pin) cudaFreeHost(d->landed_pin);
    for (void* h : {(void*) d->h_ring, (void*) d->h_x, (void*) d->h_xq, (void*) d->h_xh, (void*) d->h_w, (void*) d->h_rows})
        if (h) cudaFreeHost(h);
    delete d;
    dm_ = nullptr;
}

std::vector<std::string> Verifier::route_report() const {
    if (dm_ == nullptr || dm_->route_counts == nullptr) return {};
    const OnDevice on(device_);
    unsigned long long c[8] = {};
    if (basalt::core::device_copy(c, dm_->route_counts, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    return ::basalt::core::route_report(c, route_tail_skip_, route_prior_);
}

}  // namespace basalt::core
