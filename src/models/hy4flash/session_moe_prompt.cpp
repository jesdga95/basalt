// src/models/hy4flash/session_moe_prompt.cpp - Session prompt MoE: the fp4 and mmq paths, publishing and waiting for ids, read-ahead, expert groups and rows, and the joiner.
#include "models/hy4flash/session_internal.hpp"

#include <chrono>
#include <cstdlib>

namespace basalt::models::hy4flash {
namespace {
struct Nvfp4PlanTiming {
    uint64_t count = 0;
    double await_us = 0, plan_us = 0, enqueue_us = 0;
};

inline bool profile_nvfp4_plan() {
    static const bool enabled = [] {
        const char* value = std::getenv("BASALT_PROFILE_NVFP4_PLAN");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}
inline double us_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
}
thread_local Nvfp4PlanTiming nvfp4_plan_timing;
}  // namespace

// GPU-grouped 2-term W4A8 FP4 routed experts (all NE experts in one launch, zero host sync on router ids).
void Session::moe_prompt_fp4(int l, int tl, int R, const kernels::NativeExpertLayout& lay, const uint8_t* const* ptrs, bool ringed) {
    namespace fp4 = basalt::prefill::fp4;
    const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    cudaStream_t st = stream_;
    const int slot = tl & 1;
    const double t1 = now_ms();
    cudaEventSynchronize(h_done_[slot]);
    for (int e = 0; e < NE; ++e) h_fp4_blobs_[slot][e] = (unsigned long long) (uintptr_t) ptrs[e];
    if (ringed) cudaStreamWaitEvent(st, ring_copied_[slot], 0);
    cudaMemcpyAsync(fp4_blobs_[slot], h_fp4_blobs_[slot], (size_t) NE * sizeof(unsigned long long), cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[slot], st);

    const int64_t np = (int64_t) R * K;
    const size_t out_b = ((size_t) np * std::max(F, L) * 2 + 255) & ~(size_t) 255;
    const size_t a4h_b = (fp4::a4_bytes(np, 2 * F, NE) + 255) & ~(size_t) 255;
    uint16_t* h16 = reinterpret_cast<uint16_t*>(pair_rows_);
    void* a4h = (out_b + a4h_b <= pair_rows_bytes_)
                    ? (reinterpret_cast<uint8_t*>(pair_rows_) + out_b)
                    : reinterpret_cast<uint8_t*>(gu_);
    void* a4x = h_;

    fp4::quantize_tokens(xlat_, R, L, L, a4x, fp4_gsx_, st, /*two=*/true);
    bk::moe_sort(ids_, R, K, NE, fp4_sort_scr_, fp4_bounds_, fp4_tok_, fp4_dst_, fp4_exp_, st);
    fp4::plan_blocks(fp4_bounds_, NE, fp4_tile_off_, fp4_blk_off_, st);

    fp4::Product gu;
    gu.blobs = fp4_blobs_[slot];
    gu.blk_off = fp4_blk_off_;
    gu.blocks = fp4::max_blocks(np, NE);
    gu.n = NE;
    gu.w_rows = 2 * F;
    gu.w_cols = L;
    gu.a4 = a4x;
    gu.gs = fp4_gsx_;
    gu.bounds = fp4_bounds_;
    gu.ids = fp4_tok_;
    gu.tokens = R;
    gu.swiglu = true;
    gu.tail_off = (size_t) el.blob_bytes - 16;
    gu.swiglu_limit = g_.clamp_exp[(size_t) l];
    gu.dst_f16 = h16;
    gu.ld_dst = F;
    gu.two = true;
    fp4::run(gu, st);

    fp4::quantize_f16(h16, fp4_bounds_, fp4_tile_off_, NE, a4h, fp4_gsh_, F, F, np, st);

    fp4::Product dn = gu;
    dn.swiglu = false;
    dn.ids = nullptr;
    dn.w_off = lay.down_off;
    dn.w_rows = L;
    dn.w_cols = F;
    dn.a4 = a4h;
    dn.gs = fp4_gsh_;
    dn.tile_off = fp4_tile_off_;
    dn.dst_f16 = h16;
    dn.dst_ids = fp4_dst_;
    dn.ld_dst = L;
    fp4::run(dn, st);

    weighted_sum_tokens_f16(h16, rw_, R, K, L, lat_out_, st);
    if (ringed) cudaEventRecord(ring_done_[slot], st);
    const double t2 = now_ms();
    t_issue_ms_ += t2 - t1;
    t_moe_ms_ += t2 - t1;
}

// The routed experts of a prompt chunk, by expert: each used expert's blob is staged on the card (a copy from its slot, its
// pinned RAM or the second card), its rows (the pairs routed to it, with their activations quantised for MMQ) go through the
// gate/up product, the clamped SwiGLU and the down product, and a pair's output row is kept for the weighted sum.
bool Session::moe_prompt(int l, int tl, int R, const kernels::NativeExpertLayout& lay, std::string& err) {
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    if (layer_fp4_prompt(l, R)) {
        const bool ringed = ring_ && R >= kRingRows && tier_ && ring_ready(tl, R);
        const int slot = tl & 1;
        const uint8_t* ring_base = ringed ? ring_ + (size_t) slot * (size_t) ring_cap_ * stride_ : nullptr;
        const std::vector<int32_t>& rpos = ring_pos_[slot];
        const int NE = g_.n_expert;
        const uint8_t* ptrs[512];
        bool all_gpu = true;
        for (int e = 0; e < NE; ++e) {
            const uint8_t* p = tier_->locate(tl, e).dev;
            if (!p && ringed && (size_t) e < rpos.size() && rpos[(size_t) e] >= 0)
                p = ring_base + (size_t) rpos[(size_t) e] * stride_;
            if (!p) {
                all_gpu = false;
                break;
            }
            ptrs[e] = p;
        }
        if (all_gpu) {
            moe_prompt_fp4(l, tl, R, lay, ptrs, ringed);
            return true;
        }
    }
    if (!mmq::fits(el.gu_type, 2 * F) || !mmq::fits(el.d_type, L)) {
        err = "the prompt MMQ path does not cover this layer's expert formats";
        return false;
    }
    if (loaded_.insert({el.gu_type + 100 * card_, 2 * F}).second) mmq::load(el.gu_type, 2 * F);
    if (loaded_.insert({el.d_type + 100 * card_, L}).second) mmq::load(el.d_type, L);
    cudaStream_t st = stream_;
    const size_t n_pairs = (size_t) R * K;
    const double t0 = now_ms();
    if (hid_pin_) {
        cudaEventSynchronize(ids_done_);
    } else {
        hid_.resize(n_pairs);
        cudaStreamSynchronize(st);
        sc_->stage_at = 0;   // the stream has drained: what was staged is read
        basalt::core::device_copy(hid_.data(), ids_, n_pairs * 4, cudaMemcpyDeviceToHost);
    }
    const int32_t* const hids = hid_pin_ ? hid_pin_ : hid_.data();
    const double t1 = now_ms();
    t_pre_ms_ += t1 - t0;
    const int NE = g_.n_expert;
    by_off_.assign((size_t) NE + 1, 0);
    for (size_t p = 0; p < n_pairs; ++p) {
        const int32_t e = hids[p];
        if (e < 0 || e >= NE) {
            err = "the router returned expert " + std::to_string(e);
            return false;
        }
        ++by_off_[(size_t) e + 1];
    }
    for (int e = 0; e < NE; ++e) by_off_[(size_t) e + 1] += by_off_[(size_t) e];
    by_cur_ = by_off_;
    by_pairs_.resize(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) by_pairs_[(size_t) by_cur_[(size_t) hids[p]]++] = (int32_t) p;
    auto by_count = [&](int e) -> int64_t { return (int64_t) (by_off_[(size_t) e + 1] - by_off_[(size_t) e]); };
    bool ringed = ring_ && R >= kRingRows && tier_ && ring_ready(tl, R);
    // the second card's experts: in a ringed chunk the ones planned with the ring copy (their staging may have started), else
    // the ones its link prices lower for this routing
    prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
    std::vector<uint8_t> away;
    if (share && ringed && (size_t) tl < away_.size()) away = away_[(size_t) tl];
    else if (share) away = plan_away(tl, by_off_);
    std::vector<int> used, peer;
    used.reserve((size_t) NE);
    peer.reserve((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        const bool any = by_count(e) > 0;
        if (!away.empty() && away[(size_t) e]) {
            if (ringed || any) peer.push_back(e);
        } else if (any) {
            used.push_back(e);
        }
    }
    const double t2 = now_ms();
    t_build_ms_ += t2 - t1;
    const int buf = tl & 1;
    const bool pinned_host = h_tok_[buf] && h_bnd_[buf] && h_map_[buf] && h_w_gu_[buf] && h_w_dn_[buf];
    if (pinned_host) cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = pinned_host ? h_map_[buf] : (map_h_.resize(n_pairs), map_h_.data());
    size_t bnd_off = 0, ptr_off = 0;
    int64_t pos = 0;
    // a short chunk: the CPU takes RAM experts with few rows (DeepSeek's prefill_ffn rule), their rows after the second card's
    CpuShare cpu;
    if (!ringed && !plan_cpu(tl, R, by_off_, by_pairs_, used, cpu, err)) return false;
    if (!cpu.jobs.empty()) {
        int64_t at = 0;
        for (int e : used) at += by_count(e);
        for (int e : peer) at += by_count(e);
        cpu.at = at;
        for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (at + (int64_t) i);
        n_cpu_rows_ += (int64_t) cpu.pair.size();
    }
    bool peer_running = false;
    struct PeerGuard {
        prefill::PeerShare* share;
        bool& running;
        cudaStream_t st;
        ~PeerGuard() {
            if (running && share) {
                std::string ignore;
                share->join(st, ignore);
                running = false;
            }
        }
    } peer_guard{share, peer_running, st};
    if (!peer.empty()) {   // its rows after the main card's
        int64_t at = 0;
        for (int e : used) at += by_count(e);
        std::vector<std::vector<int32_t>> tok(peer.size());
        std::vector<prefill::PeerShare::Expert> ex;
        ex.reserve(peer.size());
        int64_t end = at;
        for (size_t i = 0; i < peer.size(); ++i) {
            const int e = peer[i];
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
            tok[i].reserve((size_t) (i1 - i0));
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = by_pairs_[(size_t) idx];
                tok[i].push_back(p / K);
                map_h[(size_t) p] = (int32_t) end++;
            }
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            x1.tok = tok[i].data();
            x1.n = (int) tok[i].size();
            ex.push_back(x1);
        }
        if (!share->run(share_layer(tl), xlat_, R, ex, pair_rows_ + (size_t) at * L, st, err)) return false;
        peer_running = true;
        n_peer_rows_ += end - at;
    }
    if (ringed && tl + 1 < tier_n_c_ && ring_layer_[(tl + 1) & 1] == tl + 1) stage_away(tl + 1);
    auto launch = [&](Stage& B, const uint8_t* blobs, const void* const* w_gu, const void* const* w_dn, int nb, int64_t rows,
                      int64_t max_rows, const int32_t* tok_h, const int32_t* bnd_h) {
        if (pinned_host) {
            cudaMemcpyAsync(B.tok, tok_h, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(B.bounds, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
        } else {
            put_i32(B.tok, tok_h, (size_t) rows);
            put_i32(B.bounds, bnd_h, (size_t) (nb + 1));
        }
        if (xq_lat_) mmq::gather_q8(xq_lat_, R, B.tok, xq1_, rows, L, st);
        else mmq::quantize(xlat_, B.tok, xq1_, el.gu_type, L, L, rows, st);
        mmq::Product p;
        p.w = w_gu ? nullptr : blobs;
        p.w_ptrs = w_gu;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) F;
        p.w_cols = L;
        p.expert_bytes = stride_;
        p.n = nb;
        p.xq = xq1_;
        p.bounds = B.bounds;
        p.ids = pair_ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
        mmq_->run(p, st);
        // an NVFP4 blob's per-expert scales (its last 16 bytes), which the MMQ products leave out
        mmq::ClampedTails tails;
        if (el.gu_type == kTypeNvfp4) {
            tails.ptrs = (const uint8_t* const*) w_gu;
            tails.blobs = w_gu ? nullptr : blobs;
            tails.stride = stride_;
            tails.tail_off = (size_t) el.blob_bytes - 16;
            tails.bounds = B.bounds;
            tails.n = nb;
        }
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, F, g_.clamp_exp[(size_t) l], st,
                                     el.gu_type == kTypeNvfp4 ? &tails : nullptr, /*exact_exp=*/true);
        mmq::Product d;
        d.w = w_dn ? nullptr : (blobs + lay.down_off);
        d.w_ptrs = w_dn;
        d.type = el.d_type;
        d.w_rows = L;
        d.w_cols = F;
        d.expert_bytes = stride_;
        d.n = nb;
        d.xq = xq2_;
        d.bounds = B.bounds;
        d.ids = pair_ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = pair_rows_;
        d.ld_dst = L;
        mmq_->run(d, st);
        cudaEventRecord(B.done, st);
        pos += rows;
    };
    if (ringed) {
        const int slot = tl & 1;
        cudaStreamWaitEvent(st, ring_copied_[slot], 0);
        const uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
        const std::vector<int32_t>& rpos = ring_pos_[slot];
        std::vector<int> in_ring, rest;
        in_ring.reserve(used.size());
        for (int e : used) {
            if ((size_t) e < rpos.size() && rpos[(size_t) e] >= 0) in_ring.push_back(e);
            else rest.push_back(e);
        }
        for (size_t b0 = 0; b0 < in_ring.size();) {
            const int p0 = rpos[(size_t) in_ring[b0]];
            size_t b1 = b0;
            int64_t rows = 0, max_rows = 0;
            while (b1 < in_ring.size() && rpos[(size_t) in_ring[b1]] < p0 + kStageExperts) {
                const int64_t c = by_count(in_ring[b1]);
                if (b1 > b0 && rows + c > kLaunchRows) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++b1;
            }
            const int nb = rpos[(size_t) in_ring[b1 - 1]] - p0 + 1;
            int32_t* tok_h = pinned_host ? (h_tok_[buf] + pos) : nullptr;
            int32_t* bnd_h = pinned_host ? (h_bnd_[buf] + bnd_off) : nullptr;
            int32_t tok_n = 0;
            if (pinned_host) {
                bnd_h[0] = 0;
            } else {
                tok_buf_.clear();
                bounds_buf_.clear();
                bounds_buf_.push_back(0);
            }
            size_t cur = b0;
            for (int q = 0; q < nb; ++q) {
                if (cur < b1 && rpos[(size_t) in_ring[cur]] == p0 + q) {
                    const int e = in_ring[cur];
                    const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                    for (int32_t idx = i0; idx < i1; ++idx) {
                        const int32_t p = by_pairs_[(size_t) idx];
                        if (pinned_host) {
                            map_h[(size_t) p] = (int32_t) (pos + tok_n);
                            tok_h[tok_n++] = p / K;
                        } else {
                            map_h[(size_t) p] = (int32_t) (pos + (int64_t) tok_buf_.size());
                            tok_buf_.push_back(p / K);
                        }
                    }
                    ++cur;
                }
                if (pinned_host) bnd_h[q + 1] = tok_n;
                else bounds_buf_.push_back((int32_t) tok_buf_.size());
            }
            launch(stage_[launch_++ & 1], base + (size_t) p0 * stride_, nullptr, nullptr, nb, rows, max_rows,
                   pinned_host ? tok_h : tok_buf_.data(), pinned_host ? bnd_h : bounds_buf_.data());
            if (pinned_host) bnd_off += (size_t) (nb + 1);
            b0 = b1;
        }
        cudaEventRecord(ring_done_[slot], st);
        used = std::move(rest);
    }
    // Zero-copy VRAM experts: launch directly via device pointer arrays (w_ptrs) with no D2D staging copies.
    if (!used.empty() && pinned_host && layer_zero_copy(el)) {
        std::vector<int> vram_used, stage_used;
        vram_used.reserve(used.size());
        for (int e : used) {
            if (tier_->locate(tl, e).dev) vram_used.push_back(e);
            else stage_used.push_back(e);
        }
        for (size_t b0 = 0; b0 < vram_used.size();) {
            int nb = 0;
            int64_t rows = 0, max_rows = 0;
            while (b0 + (size_t) nb < vram_used.size() && nb < kStageExperts) {
                const int64_t c = by_count(vram_used[b0 + (size_t) nb]);
                if (nb > 0 && rows + c > kZeroCopyRows) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++nb;
            }
            Stage& B = stage_[launch_++ & 1];
            const void** const wg_h = h_w_gu_[buf] + ptr_off;
            const void** const wd_h = h_w_dn_[buf] + ptr_off;
            int32_t* const tok_h = h_tok_[buf] + pos;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
            int32_t tok_n = 0;
            bnd_h[0] = 0;
            for (int q = 0; q < nb; ++q) {
                const int e = vram_used[b0 + (size_t) q];
                const uint8_t* dev = tier_->locate(tl, e).dev;
                wg_h[q] = dev;
                wd_h[q] = dev + lay.down_off;
                const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                for (int32_t idx = i0; idx < i1; ++idx) {
                    const int32_t p = by_pairs_[(size_t) idx];
                    map_h[(size_t) p] = (int32_t) (pos + tok_n);
                    tok_h[tok_n++] = p / K;
                }
                bnd_h[q + 1] = tok_n;
            }
            cudaMemcpyAsync(B.w_gu, wg_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(B.w_dn, wd_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, st);
            launch(B, nullptr, B.w_gu, B.w_dn, nb, rows, max_rows, tok_h, bnd_h);
            ptr_off += (size_t) nb;
            bnd_off += (size_t) (nb + 1);
            b0 += (size_t) nb;
        }
        used = std::move(stage_used);
    }
    if (!used.empty() && ring_) ring_wait_idle();   // ensure the ring worker is not touching copy_ concurrently
    for (size_t b0 = 0; b0 < used.size();) {
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
            const int64_t c = by_count(used[b0 + (size_t) nb]);
            if (nb > 0 && rows + c > kLaunchRows) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ & 1];
        cudaStreamWaitEvent(copy_, B.done, 0);   // the device buffers of the launch before last are free
        std::vector<std::pair<int, uint8_t*>> file;   // only the pack holds them
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            uint8_t* dst = B.blobs + stride_ * (size_t) q;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
                ++n_stage_dev_;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                ++n_stage_bus_;
            } else if (src.peer) {
                ++n_stage_peer_;
                core::PeerExperts* pe = tier_->peer_for(tl);
                cudaMemcpyPeerAsync(dst, m_.device(), src.peer, pe->device(), el.blob_bytes, copy_);
            } else {
                file.emplace_back(e, dst);
            }
        }
        if (!file.empty() && !copy_from_file(tl, file, copy_, err)) return false;
        cudaEventRecord(B.copied, copy_);
        int32_t* tok_h = pinned_host ? (h_tok_[buf] + pos) : nullptr;
        int32_t* bnd_h = pinned_host ? (h_bnd_[buf] + bnd_off) : nullptr;
        int32_t tok_n = 0;
        if (pinned_host) {
            bnd_h[0] = 0;
        } else {
            tok_buf_.clear();
            bounds_buf_.clear();
            bounds_buf_.push_back(0);
        }
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = by_pairs_[(size_t) idx];
                if (pinned_host) {
                    map_h[(size_t) p] = (int32_t) (pos + tok_n);
                    tok_h[tok_n++] = p / K;
                } else {
                    map_h[(size_t) p] = (int32_t) (pos + (int64_t) tok_buf_.size());
                    tok_buf_.push_back(p / K);
                }
            }
            if (pinned_host) bnd_h[q + 1] = tok_n;
            else bounds_buf_.push_back((int32_t) tok_buf_.size());
        }
        cudaStreamWaitEvent(st, B.copied, 0);
        // A short prompt keeps the card's slots. Retain copies already on the card before this stage is reused.
        if (warm_routes_ && !ring_ && !lent_ && R < kRingRows && !tier_->frozen()) {
            for (int q = 0; q < nb; ++q) {
                if (!tier_->retain_staged(tl, used[b0 + (size_t) q], B.blobs + stride_ * (size_t) q, by_off_, st)) {
                    err = "could not retain a staged prompt expert";
                    return false;
                }
            }
        }
        launch(B, B.blobs, nullptr, nullptr, nb, rows, max_rows, pinned_host ? tok_h : tok_buf_.data(),
               pinned_host ? bnd_h : bounds_buf_.data());
        if (pinned_host) bnd_off += (size_t) (nb + 1);
        b0 += (size_t) nb;
    }
    const double t3 = now_ms();
    t_issue_ms_ += t3 - t2;
    const double tw0 = now_ms();
    if (peer_running) {
        peer_running = false;
        if (!share->join(st, err)) return false;
    }
    const double tw1 = now_ms();
    t_peer_wait_ms_ += tw1 - tw0;
    if (!cpu.jobs.empty()) {
        cpu.join();
        t_cpu_wait_ms_ += now_ms() - tw1;
        put_f32(pair_rows_ + (size_t) cpu.at * L, cpu_rows_, d_cpu_rows_, (int64_t) cpu.pair.size() * L);
    }
    if (pinned_host) {
        cudaMemcpyAsync(pair_map_, map_h, n_pairs * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
    } else {
        // put_i32 copies map_h synchronously into mapped stage_h_ (and auto-drains only if stage_h_ wraps),
        // so no stream sync is needed here — moe_tail and layer l+1 can queue immediately onto st.
        put_i32(pair_map_, map_h, n_pairs);
    }
    weighted_sum_tokens(pair_rows_, pair_map_, rw_, R, K, L, lat_out_, st);
    t_moe_ms_ += now_ms() - t1;
    return true;
}

// Rows g0..g0+G of the latent, their ids, to the mapped staging, behind the sequence word the host waits on; and the rows
// quantised for the card's experts.
void Session::publish(int g0, int G) {
    const int K = g_.n_used, L = g_.n_latent;
    bk::doorbell_publish(xlat_ + (size_t) g0 * L, ids_ + (size_t) g0 * K, nullptr, (int64_t) G * L, (int64_t) G * K, d_x_, d_ids_,
                         nullptr, d_words_, stream_);
    ++sc_->seq_want;
    bk::native_quantize_q8_1(xlat_ + (size_t) g0 * L, ex_xq_, L, G, stream_);
}

// The published ids have landed (the stream goes on meanwhile); a launch that failed never writes them.
bool Session::await_ids(std::string& err) {
    const volatile uint32_t* seq = h_words_;
    if (*seq == sc_->seq_want) {
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    }
    (void) cudaStreamQuery(stream_);   // flush the driver queue before spinning
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < (1 << 22); ++s) {
            if (*seq == sc_->seq_want) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return true;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(stream_);
    if (*seq == sc_->seq_want) return true;
    err = "the router's ids did not arrive";
    sc_->seq_want = *seq;
    return false;
}

void Session::read_ahead(int l, uint32_t word, cudaStream_t st) {
    if (ra_.empty()) {   // every layer's ranges, once
        // Leave room for the active KV and expert traffic alongside the projections.
        int l2 = 0;
        uint64_t cap = kReadAheadBytes;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, m_.card_device(card_)) == cudaSuccess && l2 > 0)
            cap = std::min<uint64_t>(kReadAheadBytes, ((uint64_t) l2 * 5 / 6) & ~15ull);
        ra_.resize((size_t) g_.n_layers);
        for (int k = 0; k < g_.n_layers; ++k) {
            L2Ranges& r = ra_[(size_t) k];
            uint64_t left = cap;
            int n = 0;
            const auto add = [&](const DevTensor* t) {
                if (t == nullptr || n == kL2Ranges || ((uintptr_t) t->ptr & 15) != 0) return;
                r.p[n] = t->ptr;
                r.n[n] = std::min<uint64_t>(t->bytes, left) & ~15ull;
                left -= r.n[n];
                n += r.n[n] > 0;
            };
            if (k + 1 < g_.n_layers) {
                if (m_.card_of(k + 1) == m_.card_of(k)) {
                    add(T(k + 1, "attn_gate.weight"));
                    add(T(k + 1, "attn_q_b.weight"));
                    add(T(k + 1, "attn_output.weight"));
                }
            } else if (m_.card_of(k) == m_.head_card()) {
                add(m_.tensor("output.weight"));
            }
        }
    }
    if (ra_[(size_t) l].n[0] == 0) return;
    cudaEventRecord(ra_ev_, st);
    cudaStreamWaitEvent(ra_st_, ra_ev_, 0);
    l2_read_ahead(ra_[(size_t) l], ra_mark_, word, ra_st_);
}

// Only the read order is speculative. The tier and the weighted sum see the regular router's picks.
bool Session::warm_experts(int tl, int rows, std::string& err) {
    if (cudaEventSynchronize(hint_event(tl)) != cudaSuccess) {
        err = "the expert read-ahead failed";
        return false;
    }
    constexpr size_t count = 2;
    warm_ids_.clear();
    auto* pool = tier_->pool();
    pool->warm_clear();
    for (int j = 0; j < g_.n_used && warm_ids_.size() < count; ++j) {
        for (int r = 0; r < rows && warm_ids_.size() < count; ++r) {
            const int e = h_ids_[hint_offset(tl) + r * g_.n_used + j];
            if (e < 0 || e >= g_.n_expert || std::find(warm_ids_.begin(), warm_ids_.end(), e) != warm_ids_.end()) continue;
            if (const auto* p = tier_->locate(tl, e).pinned) {
                pool->warm_expert(tier_->fmt(tl), p);
                warm_ids_.push_back(e);
            }
        }
    }
    if (!warm_ids_.empty()) pool->warm_start();
    return true;
}

// The routed experts of rows g0..g0+G of a layer, as DeepSeek's decode places them: the tier is asked once per distinct
// expert of the group; the second card's share is raised first, then the CPU pool starts on the RAM experts, the card
// runs its slot hits and then the bus fetches, and the weighted sum is queued behind a word the host writes once the
// CPU's and the second card's rows landed. The host does not wait here: join_moe, called once the next layer's work is
// queued, finishes the CPU share and writes the word.
// A session's own window (up to 8 rows) plans its group as DeepSeek's decode does; a batch window's group of more rows
// asks the tier once for all of them, so each expert's weights are read once for every row that routed to it.
bool Session::moe_group(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err) {
    if (G > kMaxWindow) return moe_rows<WidePut>(l, tl, lay, g0, G, err);
    return moe_rows<WindowPut>(l, tl, lay, g0, G, err);
}

template <class Put>
bool Session::moe_rows(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err) {
    using Plan = decltype(Put::plan);
    const int K = g_.n_used, L = g_.n_latent;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const bool exl3 = layer_is_exl3(el);
    if (G * K > Plan::kEntries) {
        err = "a window of " + std::to_string(G) + " rows exceeds the expert plan";
        return false;
    }
    cudaStream_t st = stream_;
    if (g0 > 0) publish(g0, G);
    if (!join_moe(err)) return false;
    Pending& pd = pend_;
    pd.reset();
    pd.on = true;
    pend_card_ = card_;   // its joiner binds to the device this layer ran on
    pd.tl = tl;
    pd.tier = tier_.get();   // the joiner reads these as they are here, not as a later set_card leaves them
    pd.stream = stream_;
    pd.words = h_words_;
    // Drain and land this layer's own pending promotions before arming the peer's wait kernel and looking up the
    // router's ids; background promotion pieces for other layers are pumped behind mark_gap() after the sum so
    // copy_stream_ uses the inter-layer attention/head gap instead of contending with this layer's fetch_stream_.
    tier_->pump(tl, 0);
    // the second card's share goes out while the head runs: its kernels wait on the card for the plan
    core::PeerExperts* peer = tier_->peer_for(tl);
    if (peer) {
        kernels::NativeExpertLayout limited = lay;
        limited.swiglu_limit = g_.clamp_exp[(size_t) l];
        if (!peer->arm(limited, h_x_, G, K, core::policy::peer_groups(G), err)) return false;
        pd.peer = peer;
    }
    const bool warm = warm_routes_ && graphs_ && bsegs_.empty() && tl > 0;
    if (warm && !warm_experts(tl, G, err)) return false;
    const bool profile = !exl3 && el.gu_type == 40 && el.d_type == 40 && profile_nvfp4_plan();
    const auto await_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool ready = await_ids(err);
    const double await_us = profile ? us_since(await_at) : 0;
    if (warm) tier_->pool()->warm_stop();
    if (!ready) return false;
    const auto plan_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // the window's distinct experts in the order they first appear, each with its entries in row order (start: their
    // ranges, CSR); -1 is an entry --route-tail-skip dropped (no rows)
    int32_t uniq[core::ExpertTier::kMaxK];
    int uidx[kLookupK], nu = 0;
    if (slot_of_.size() != (size_t) g_.n_expert + 1) slot_of_.assign((size_t) g_.n_expert + 1, -1);
    int* start = pd.start;
    for (int r = 0; r < G * K; ++r) {
        const int32_t e = h_ids_[r];
        if ((e < 0 && !(e == -1 && lossy_)) || e >= g_.n_expert) {
            for (int u = 0; u < nu; ++u) slot_of_[(size_t) uniq[u] + 1] = -1;
            err = "the router picked expert " + std::to_string(e);
            return false;
        }
        int16_t& u = slot_of_[(size_t) e + 1];
        if (u < 0) {
            u = (int16_t) nu;
            uniq[nu] = e;
            start[++nu] = 0;
        }
        uidx[r] = u;
        if (e != -1) ++start[u + 1];
    }
    start[0] = 0;
    for (int u = 0; u < nu; ++u) {
        slot_of_[(size_t) uniq[u] + 1] = -1;
        start[u + 1] += start[u];
    }
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < G * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            pd.tok[j] = r / K;
            pd.row[j] = r;
        }
    }
    core::ExpertTier::Lookup& lk = pd.lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    const int n_fetched = G > kMaxWindow ? tier_->fetch_rows(tl, lk, start) : tier_->fetch(tl, lk, nullptr, warm ? &warm_ids_ : nullptr);
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < G * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        if (!peer->raise(tl, h_ids_, kind, err)) return false;
        pd.peer_raised = true;
    }
    bool on_peer = false;
    for (int i = 0; i < nu; ++i) {
        pd.cpu = pd.cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        pd.reading = pd.reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
    }
    if (pd.cpu || pd.reading || on_peer) pd.word = ++sc_->join_seq;   // the weighted sum waits for the host's rows
    // a promotion only queues its copies (they go out at a later pump), so it is decided now and the copies start behind
    // this layer's sum; experts still being read from the file are decided once they landed
    // On one card the bus fetches fill the cache during read-ahead. With a peer, repeat CPU misses
    // can also replace idle peer homes, so keep considering them for promotion.
    if (pd.cpu && !pd.reading && (!warm || peer)) tier_->promote(tl, lk);
    // then the CPU's share: it takes longest, and the pool's workers run it while the card's share launches
    if (pd.cpu) tier_->start_cpu_rows(tl, h_x_, lk, start, pd.tok, pd.row, h_rows_);
    // an EXL3/STQ layer takes the rows' FP32 values directly (the grouped kernels quantise inside); the
    // quantised arm is the plain experts' only activation
    const double plan_setup_us = profile ? us_since(plan_at) : 0;
    const auto enqueue_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const void* act_buf = exl3 ? (const void*) (xlat_ + (size_t) g0 * L) : (const void*) ex_xq_;
    // the card's share: the experts its slots hold, then the fetched ones once their copies landed; the plans travel in
    // kernel parameters, in stream order
    const auto make_plan = [&](Plan& p, bool fetched, int& ne) {
        int ng = 0;
        ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            p.ptr[ng] = (unsigned long long) lk.dev[i];
            p.start[ng] = ne;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                p.dst[ne] = pd.row[j];
                p.tok[ne] = pd.tok[j];
                ++ne;
            }
            ++ng;
        }
        p.start[ng] = ne;
        p.ng[0] = ng;
        return ng;
    };
    const auto launch = [&](void* dev, int ng, int ne) {
        Plan* dp = (Plan*) dev;
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) l], dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ng, ne,
                                               act_buf, ex_scr_, ex_rows_, st);
    };
    // a v8 EXL3/STQ layer: one compact plan of all its rates travels in one wide put_words launch, and the grouped
    // kernel makes one exl3_in/mid/out pass across every rate, with the entries' rows at a word offset behind it
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan) -> bool {
        uint32_t words[kMaxV8Words];
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(L, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, L, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) ++ne;
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        kernels::Exl3RateBucket gu_b[kStqMaxBuckets], d_b[kStqMaxBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0i = 0; g0i < ng; ++g0i) {
            if (!gdone[g0i]) {
                if (n_gu >= kStqMaxBuckets) {
                    err = "hy4flash: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0i], off = gpos;
                for (int g = g0i; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0i]};
            }
            if (!ddone[g0i]) {
                if (n_d >= kStqMaxBuckets) {
                    err = "hy4flash: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0i], off = dpos;
                for (int g = g0i; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)] words
        const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1, off_tok = off_dst + ne;
        const int off_vec = off_tok + ne, off_dn = off_vec + ng, off_gui = off_dn + ng, off_di = off_gui + ng;
        const int total_words = off_di + ng;
        if (total_words > kMaxV8Words) {
            err = "hy4flash: STQ v8 decode plan exceeds staging capacity";
            return false;
        }
        std::memcpy(words, ptr, (size_t) ng * 8);
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        {   // the entries in their groups' order, like the plan's starts
            int32_t* dst = (int32_t*) (words + off_dst), *tok_i = (int32_t*) (words + off_tok);
            int e = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    dst[e] = pd.row[j];
                    tok_i[e] = pd.tok[j];
                    ++e;
                }
            }
        }
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan, total_words, st);
        auto* dp = (uint32_t*) dev_plan;
        kernels::exl3_expert_grouped_v8(L, g_.n_ff_exp, (const unsigned long long*) dp, (const int32_t*) (dp + off_start),
                                        (const int32_t*) (dp + off_ng), (const int32_t*) (dp + off_dst),
                                        (const int32_t*) (dp + off_tok), dp + off_vec, dp + off_dn,
                                        (const int32_t*) (dp + off_gui), gu_b, n_gu, (const int32_t*) (dp + off_di), d_b, n_d,
                                        ne, (const float*) act_buf, ex_scr_, ex_rows_, st, g_.clamp_exp[(size_t) l]);
        return true;
    };
    Put& put = *(Put*) put_host(sizeof(Put));
    int ne = 0;
    for (int r = 0; r < G * K; ++r)
        put.rows[r] = (unsigned long long) (lk.dev[uidx[r]]       ? ex_rows_ + (size_t) r * L
                                              : lk.dropped[uidx[r]] ? tier_->zero_row()
                                                                    : d_rows_ + (size_t) r * L);
    if (exl3) {
        put_words(put.rows, rowptr_d_, G * K * 2, st);
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
    } else {
        const int nhits = make_plan(put.plan, false, ne);
        put_words(&put, ex_plan_, (int) ((offsetof(Put, rows) + (size_t) G * K * 8) / 4), st);
        if (nhits) launch(ex_plan_, nhits, ne);
    }
    if (pd.word) read_ahead(l, pd.word, st);
    if (n_fetched) {
        if (exl3) {
            if (!tier_->await_fetch(st, err)) return false;
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        } else {
            Plan& p2 = put.plan;   // put_words copied the first plan into its launch's parameters
            const int ng = make_plan(p2, true, ne);
            if (!tier_->await_fetch(st, err)) return false;
            put_words(&p2, ex_plan2_, (int) (sizeof(Plan) / 4), st);
            launch(ex_plan2_, ng, ne);
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    if (profile) {
        nvfp4_plan_timing.count++;
        nvfp4_plan_timing.await_us += await_us;
        nvfp4_plan_timing.plan_us += plan_setup_us;
        nvfp4_plan_timing.enqueue_us += us_since(enqueue_at);
        if ((nvfp4_plan_timing.count % 128) == 0) {
            const double n = static_cast<double>(nvfp4_plan_timing.count);
            basalt::log::info("basalt hy4flash profile",
                              "NVFP4 plan samples=%llu unique=%d entries=%d await_us=%.2f plan_us=%.2f enqueue_us=%.2f layer=%d rows=%d",
                              (unsigned long long) nvfp4_plan_timing.count, nu, G * K,
                              nvfp4_plan_timing.await_us / n, nvfp4_plan_timing.plan_us / n,
                              nvfp4_plan_timing.enqueue_us / n, l, G);
        }
    }
    if (pd.word) wait_word_mark(d_words_ + 1, pd.word, ra_mark_, st);
    const float* const* rows =
        exl3 ? (const float* const*) rowptr_d_ : (const float* const*) ((uint8_t*) ex_plan_ + offsetof(Put, rows));
    weighted_sum_window(rows, rw_ + (size_t) g0 * K, G, K, L, lat_out_ + (size_t) g0 * L, st);
    if (!pd.reading) {
        tier_->mark_gap(st);   // the promotions' copies start behind the sum, using the next layer's attention/head gap
        tier_->pump(-1, 2 + G);
    }
    // the rows land and the word is written on the joiner thread, while this thread queues the next layer's work: the
    // card goes on as soon as the CPU's and the second card's rows are in, not once the next launches are out
    if (use_joiner_ && pd.word && !pd.reading) {
        if (!joiner_.joinable()) joiner_ = std::thread([this] { joiner_loop(); });
        {
            std::lock_guard<std::mutex> g(jm_);
            jwork_ = true;
            jdone_.store(false, std::memory_order_relaxed);
        }
        pd.joiner = true;
        jcv_.notify_one();
    }
    return true;
}

void* Session::put_host(size_t bytes) {
    if (put_room_.size() * 8 < bytes) put_room_.resize((bytes + 7) / 8);
    return put_room_.data();
}

void Session::joiner_loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(jm_);
            jcv_.wait(lk, [this] { return jwork_ || jstop_; });
            if (jstop_ && !jwork_) return;
            jwork_ = false;
        }
        cudaSetDevice(m_.card_device(pend_card_));   // the pending layer's card (the split runs layers on both)
        std::string e;
        jok_ = join_body(e);
        jerr_ = e;
        jdone_.store(true, std::memory_order_release);
    }
}

// The CPU's and the second card's share of the last group placed: the pool's rows land, the experts read from the file
// run, the second card's rows land, and the word its weighted sum waits for is written. On every way out, so the stream
// never waits for good.
bool Session::join_moe(std::string& err) {
    if (!pend_.on) return true;
    if (pend_.joiner) {   // handed to the joiner: its result
        while (!jdone_.load(std::memory_order_acquire)) platform::cpu_relax();
        pend_.on = false;
        pend_.joiner = false;
        if (!jok_ && err.empty()) err = jerr_;
        return jok_;
    }
    const bool ok = join_body(err);
    pend_.on = false;
    return ok;
}

}  // namespace basalt::models::hy4flash
