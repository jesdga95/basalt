#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/tp_prompt_coord.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_tp2_sp.hpp"
#include "models/mistral5/tp_limits.hpp"
#include "prompt_tp2_state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
using namespace tp_pf;

bool TpPromptPath::begin(int rows, int64_t pos_end, bool& windows, std::string& err) {
    TpExpertStore* ex = m_.tp_experts();
    if (!began_) fit_ = kTpMaxChunk;
    const int want = std::min(fit_, std::max(kMinChunk, (rows + 127) / 128 * 128));
    auto init_want_p = [&](int r_chunk) -> int {
        return r_chunk < rows ? std::min(kMaxPass, std::min(4, (rows + r_chunk - 1) / r_chunk)) : 1;
    };
    const int want_passes = init_want_p(want);
    const uint64_t kv_stage_rows =
        (uint64_t) std::max<int64_t>(rows, std::min<int64_t>(std::max<int64_t>(pos_end, 0), 131072));
    const uint64_t kv_stage_reserve =
        m_.kv_host_vmm() ? ((kv_stage_rows * (uint64_t) kv_row_bytes(m_.kv_fmt()) + 255ull) & ~255ull) : 0ull;
    const bool kv_ok = !m_.kv_host_vmm() ||
                       (tp_->rk[0].kv_stage_cap >= kv_stage_reserve && tp_->rk[1].kv_stage_cap >= kv_stage_reserve);
    if (kv_ok && tp_prompt_reuse_ok(began_, rows_, want, tp_->ex_gen == ex->generation(), tp_->pass_rows, rows,
                                    want_passes, tp_->multi_pass_capped))
        return true;
    if (began_ && !end(err)) return false;
    rows_ = want;
    const bool need_xln = m_.tp_link() != bk::TpLink::P2P;

    const Geometry& g = m_.local_geo();
    TpWorker& worker = m_.tp_worker();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    const uint64_t floor = ex->free_floor();

    bool s0 = false, s1 = false;
    worker.run_pair([&] { s0 = cudaStreamSynchronize(m_.stream(0)) == cudaSuccess; },
                    [&] { s1 = cudaStreamSynchronize(m_.stream(1)) == cudaSuccess; });
    if (!s0 || !s1 || !ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) {
        if (err.empty()) err = "tensor-mode session stream failed";
        return false;
    }
    worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });

    auto free_both = [&] {
        worker.run_pair([&] { free_rank_pf(tp_->rk[0]); }, [&] { free_rank_pf(tp_->rk[1]); });
        bk::tp_sync_free(&m_.tp_pf(0));
        tp_->pass_rows.clear();
        tp_->multi_pass_capped = false;
    };
    auto fallback = [&] {
        free_both();
        if (!ex->reclaim(worker, err, true)) return false;
        ex->grow(worker);
        if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
        worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });
        basalt::log::warn("basalt mistral5", "gpu-mode tensor: no room for prompt buffers/staging, reading in decode windows");
        windows = true;
        return true;
    };

    const double ms0 = ex->h2d_ms_per_blob(0), ms1 = ex->h2d_ms_per_blob(1);
    std::vector<int> c0_l((size_t) NL, 0), c1_l((size_t) NL, 0);
    auto scan_res = [&] {
        for (int l = 0; l < NL; ++l) {
            int c0 = 0, c1 = 0;
            for (int e = 0; e < NE; ++e) {
                if (ex->resident_dev(0, l, e)) ++c0;
                else if (ex->resident_dev(1, l, e)) ++c1;
            }
            c0_l[(size_t) l] = c0;
            c1_l[(size_t) l] = c1;
        }
    };

    // Include extra pass_streams in the borrow target when rows > rows_ so multi-chunk prompts (16K..64K) amortize
    // cold-expert H2D staging across 2..4 chunks per pass; gracefully step want_p down (4->3->2->1) before shrinking chunk.
    // Sequence-parallel residual (own-row streams, every pass's chunks) on P2P: credit it in the working set it shrinks.
    const bool sp = m_.tp_link() == bk::TpLink::P2P && g.idx_heads <= 4;
    const uint64_t rbytes = (uint64_t) kStreams * g.n_embd * 4u;
    auto st_rows = [&](int nr) -> uint64_t { return (uint64_t) (sp ? sp_stream_rows(nr) : nr); };
    auto target_extra_bytes = [&](int r_chunk, int wp) -> uint64_t {
        if (r_chunk >= rows || wp <= 1) return 0;
        uint64_t eb = 0;
        for (int s = 1; s < wp && (int64_t) s * r_chunk < rows; ++s) {
            const int need_r = (int) std::min<int64_t>(r_chunk, rows - (int64_t) s * r_chunk);
            eb += st_rows(need_r) * rbytes + (uint64_t) 2 * r_chunk * 4;
        }
        return eb;
    };
    int want_p = init_want_p(rows_);
    uint64_t extra_need = target_extra_bytes(rows_, want_p);
    // Reserve host-VMM KV staging inside the prompt loan (mirroring #5047) sized to pos_end (not full max-context)
    // so short prompts under a large max-context do not over-reserve VRAM while still preventing PCIe fallbacks.
    uint64_t own = rank_work_bytes(m_, rows_, need_xln, sp) + extra_need + kv_stage_reserve + kMargin;
    int most0 = 0, most1 = 0;
    scan_res();
    most_cold_after(c0_l, c1_l, NE, 0, 0, ms0, ms1, most0, most1);
    bool did_lend = false;
    for (int round = 0;; ++round) {
        const uint64_t need0 = own + 2 * (uint64_t) most0 * slot;
        const uint64_t need1 = own + 2 * (uint64_t) most1 * slot;
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        bool q0 = false, q1 = false;
        worker.run_pair([&] { q0 = cudaMemGetInfo(&free0, &tot0) == cudaSuccess; },
                        [&] { q1 = cudaMemGetInfo(&free1, &tot1) == cudaSuccess; });
        if (!q0 || !q1) {
            err = "cannot query free VRAM for tensor-mode prompt path";
            return false;
        }
        const uint64_t avail0 = free0 > floor ? free0 - floor : 0;
        const uint64_t avail1 = free1 > floor ? free1 - floor : 0;
        if (avail0 >= need0 && avail1 >= need1) break;
        bool lent = false;
        if (tier_can_lend_for_prompt(ex->frozen()) && round < 8) {
            if (ex->homes_mode()) {
                uint64_t est0 = need0, est1 = need1;
                predict_lend_needs(c0_l, c1_l, NE, slot, own, need0, need1, avail0, avail1,
                                   ex->mtp_mapped_bytes(0), ex->mtp_mapped_bytes(1), ms0, ms1, est0, est1);
                lent = ex->lend(est0, est1, worker, /*allow_mtp=*/true) ||
                       ((est0 > need0 || est1 > need1) && ex->lend(need0, need1, worker, /*allow_mtp=*/true));
            } else {
                lent = ex->lend(need0, need1, worker, /*allow_mtp=*/true);
            }
        }
        if (lent) did_lend = true;
        if (!lent && want_p > tp_min_want_p(most0 > 0 || most1 > 0, rows_, kMinChunk)) {
            --want_p;
            extra_need = target_extra_bytes(rows_, want_p);
            own = rank_work_bytes(m_, rows_, need_xln, sp) + extra_need + kv_stage_reserve + kMargin;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "tensor-mode prompt path: chunks of %d rows", rows_);
            want_p = init_want_p(rows_);
            extra_need = target_extra_bytes(rows_, want_p);
            own = rank_work_bytes(m_, rows_, need_xln, sp) + extra_need + kv_stage_reserve + kMargin;
            round = -1;
            continue;
        }
        if (!lent) return fallback();
        scan_res();
        most_cold_after(c0_l, c1_l, NE, 0, 0, ms0, ms1, most0, most1);
    }

    // Unified pass_cap across BOTH GPUs from minimum spare VRAM above single-pass working set.
    std::vector<int> extra_rows;
    if ((most0 > 0 || most1 > 0) && rows_ < rows) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        worker.run_pair([&] { cudaMemGetInfo(&free0, &tot0); }, [&] { cudaMemGetInfo(&free1, &tot1); });
        const uint64_t base_own = rank_work_bytes(m_, rows_, need_xln, sp) + kv_stage_reserve + kMargin;
        const uint64_t need0 = floor + base_own + 2 * (uint64_t) most0 * slot;
        const uint64_t need1 = floor + base_own + 2 * (uint64_t) most1 * slot;
        const uint64_t sp0 = free0 > need0 ? free0 - need0 : 0;
        const uint64_t sp1 = free1 > need1 ? free1 - need1 : 0;
        uint64_t spare = std::min(sp0, sp1);
        const uint64_t io_bytes = (uint64_t) 2 * rows_ * 4;
        for (int s = 1; s < kMaxPass && (int64_t) s * rows_ < rows; ++s) {
            const int need_r = (int) std::min<int64_t>(rows_, rows - (int64_t) s * rows_);
            const uint64_t b = st_rows(need_r) * rbytes + io_bytes;
            if (b > spare) break;
            extra_rows.push_back(need_r);
            spare -= b;
        }
    }

    if (did_lend) {
        if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
        worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });
    }

    // Allocate TP=2 prompt sliced all-reduce sync pair (SP sizes for exact Q8_0 receive half, >= 5/8 rows_ * E).
    if (!bk::tp_sync_alloc(&m_.tp_pf(0), m_.device(0), m_.device(1), 0, tp_pf_sync_elems(rows_, g.n_embd, sp),
                           m_.tp_link(), err, /*sliced_f32=*/true)) {
        return fallback();
    }

    tp_->sp_layout = sp;
    cudaError_t st0 = cudaSuccess, st1 = cudaSuccess;
    worker.run_pair([&] { st0 = alloc_rank_pf(m_, tp_->rk[0], rows_, most0, need_xln, sp); },
                    [&] { st1 = alloc_rank_pf(m_, tp_->rk[1], rows_, most1, need_xln, sp); });
    if (st0 != cudaSuccess || st1 != cudaSuccess) {
        const cudaError_t ce = st0 != cudaSuccess ? st0 : st1;
        if (ce == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            worker.run([&] { (void) cudaGetLastError(); });
            return fallback();
        }
        free_both();
        err = std::string("cannot prepare tensor-mode prompt buffers: ") + cudaGetErrorString(ce);
        return false;
    }
    if (kv_stage_reserve > 0) {
        cudaError_t ks0 = cudaSuccess, ks1 = cudaSuccess;
        worker.run_pair([&] { ks0 = cudaMalloc(&tp_->rk[0].kv_stage, (size_t) kv_stage_reserve); },
                        [&] { ks1 = cudaMalloc(&tp_->rk[1].kv_stage, (size_t) kv_stage_reserve); });
        if (ks0 == cudaSuccess && ks1 == cudaSuccess) {
            tp_->rk[0].kv_stage_cap = tp_->rk[1].kv_stage_cap = (size_t) kv_stage_reserve;
        } else {
            (void) cudaGetLastError();
            worker.run([&] { (void) cudaGetLastError(); });
            if (tp_->rk[0].kv_stage) { cudaFree(tp_->rk[0].kv_stage); tp_->rk[0].kv_stage = nullptr; }
            if (tp_->rk[1].kv_stage) worker.run([&] { cudaFree(tp_->rk[1].kv_stage); tp_->rk[1].kv_stage = nullptr; });
            basalt::log::warn("basalt mistral5", "tp2 kv_stage pre-alloc(%llu MiB) failed",
                              (unsigned long long) (kv_stage_reserve >> 20));
        }
    }
    if (sp) sp_init_peer_ab(m_, tp_->rk[0], tp_->rk[1], rows_);
    if (!tp_->warmed) warm_tp_exchange(m_, tp_->rk[0], tp_->rk[1]);   // before any start_rank_pf H2D
    tp_->warmed = true;

    for (int r = 0; r < 2; ++r) {
        tp_->rk[r].pass_streams.assign(1, tp_->rk[r].w.streams);
        tp_->rk[r].pass_io.assign(1, tp_->rk[r].w.io);
    }
    tp_->pass_rows.assign(1, rows_);
    for (int nr : extra_rows) {
        bool ok0 = true, ok1 = true;
        void *sb0 = nullptr, *sb1 = nullptr;
        int32_t *io0 = nullptr, *io1 = nullptr;
        worker.run_pair(
            [&] {
                sb0 = core::device_take(tp_->rk[0].bufs, (size_t) (st_rows(nr) * rbytes), ok0);
                io0 = ok0 ? (int32_t*) core::device_take(tp_->rk[0].bufs, (size_t) 2 * rows_ * 4, ok0) : nullptr;
            },
            [&] {
                sb1 = core::device_take(tp_->rk[1].bufs, (size_t) (st_rows(nr) * rbytes), ok1);
                io1 = ok1 ? (int32_t*) core::device_take(tp_->rk[1].bufs, (size_t) 2 * rows_ * 4, ok1) : nullptr;
            });
        if (!ok0 || !ok1) {
            cudaGetLastError();
            worker.run([&] { cudaGetLastError(); });
            break;
        }
        tp_->rk[0].pass_streams.push_back(sb0);
        tp_->rk[0].pass_io.push_back(io0);
        tp_->rk[1].pass_streams.push_back(sb1);
        tp_->rk[1].pass_io.push_back(io1);
        tp_->pass_rows.push_back(nr);
    }

    // Build disjoint 50/50 expert assignment, pointer tables, masks, and per-rank staging lists.
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    std::vector<const void*> up[2], dn[2];
    std::vector<uint8_t> mask[2];
    for (int r = 0; r < 2; ++r) {
        tp_->rk[r].ram.assign((size_t) NL, {});
        up[r].assign((size_t) NL * NE, nullptr);
        dn[r].assign((size_t) NL * NE, nullptr);
        mask[r].assign((size_t) NL * NE, 0);
    }
    for (int l = 0; l < NL; ++l) {
        int c0 = 0, c1 = 0, k0 = 0, k1 = 0;
        const uint64_t bb = m_.pack().experts[(size_t) l].blob_bytes;
        // Pass 1: assign resident experts to their owning rank.
        for (int e = 0; e < NE; ++e) {
            const uint8_t* d0 = ex->resident_dev(0, l, e);
            const uint8_t* d1 = ex->resident_dev(1, l, e);
            if (d0) {
                ++c0;
                mask[0][(size_t) l * NE + e] = 1;
                up[0][(size_t) l * NE + e] = d0;
                dn[0][(size_t) l * NE + e] = d0 + L.down_off;
            } else if (d1) {
                ++c1;
                mask[1][(size_t) l * NE + e] = 1;
                up[1][(size_t) l * NE + e] = d1;
                dn[1][(size_t) l * NE + e] = d1 + L.down_off;
            }
        }
        // Pass 2: split remaining RAM experts by measured per-card H2D DMA rate (50/50 total when symmetric).
        int tgt0 = 0, tgt1 = 0;
        tp_cold_split(c0, c1, NE, ms0, ms1, tgt0, tgt1);
        for (int e = 0; e < NE; ++e) {
            if (ex->resident_dev(0, l, e) || ex->resident_dev(1, l, e)) continue;
            const int r = (k0 < tgt0 && (k1 >= tgt1 || (int64_t) k0 * tgt1 <= (int64_t) k1 * tgt0)) ? 0 : 1;
            int& kr = (r == 0) ? k0 : k1;
            const uint8_t* hb = ex->host_blob(l, e);
            if (!hb) {
                free_both();
                err = "tensor-mode prompt: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no RAM blob";
                return false;
            }
            const uint8_t* dev = tp_->rk[r].staging + ((size_t) (l & 1) * tp_->rk[r].stage_n + kr) * slot;
            tp_->rk[r].ram[(size_t) l].push_back({kr++, hb, bb, ex->host_pinned(l, e)});
            mask[r][(size_t) l * NE + e] = 1;
            up[r][(size_t) l * NE + e] = dev;
            dn[r][(size_t) l * NE + e] = dev + L.down_off;
        }
    }

    bool u0 = false, u1 = false;
    auto upload_tabs = [&](int r) -> bool {
        TpRankPf& p = tp_->rk[r];
        const cudaStream_t st = m_.stream(r);
        return cudaMemcpyAsync((void*) p.up_ptrs, up[r].data(), up[r].size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
               cudaMemcpyAsync((void*) p.dn_ptrs, dn[r].data(), dn[r].size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
               cudaMemcpyAsync(p.pf_mask, mask[r].data(), mask[r].size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
               clear_expert_counts(p.picks, (int64_t) g.n_moe * g.n_expert, st) &&
               cudaStreamSynchronize(st) == cudaSuccess;
    };
    worker.run_pair([&] { u0 = upload_tabs(0); }, [&] { u1 = upload_tabs(1); });
    if (!u0 || !u1) {
        free_both();
        err = "cannot write tensor-mode prompt expert tables";
        return false;
    }

    // P2P: the latent's all-reduce in BF16, the residual's in FP8; the host link: FP32 and BF16.
    const char* res_mode = tp_->fp8_ag ? "FP8" : "BF16";
    const char* lat_mode = tp_->fp8_ag ? "BF16" : "FP32";
    basalt::log::info("basalt mistral5",
                      "tensor-mode prompt path: %d-row chunks, pass=%zu, staging %d/%d cold experts/layer (lat=%s, res=%s AG, streams=FP32, route=2pass, sp=%s)",
                      rows_, tp_->pass_rows.size(), most0, most1, lat_mode, res_mode, sp ? "on" : "off");
    for (int r = 0; r < 2; ++r) {
        tp_->rk[r].kv_stage_en = m_.kv_host_vmm();
        tp_->rk[r].kv_free_floor = floor;
        tp_->rk[r].kv_pass_layer = -1;
        tp_->rk[r].kv_pass_staged = 0;
    }
    tp_->ex_gen = ex->generation();
    const int final_want_p = init_want_p(rows_);
    tp_->multi_pass_capped = (final_want_p > 1 && (int) tp_->pass_rows.size() < final_want_p);
    began_ = true;
    return true;
}

bool TpPromptPath::end(std::string& err) {
    if (!began_) return true;
    began_ = false;
    tp_->multi_pass_capped = false;
    TpWorker& worker = m_.tp_worker();
    const Geometry& g = m_.local_geo();
    std::vector<int32_t> picks[2];
    auto cleanup = [&](int r) {
        cudaStreamSynchronize(m_.stream(r));
        if (tp_->rk[r].moe_st) cudaStreamSynchronize(tp_->rk[r].moe_st);
        if (tp_->rk[r].copy) cudaStreamSynchronize(tp_->rk[r].copy);
        if (tp_->rk[r].picks) {
            picks[r].assign((size_t) g.n_moe * g.n_expert, 0);
            if (cudaMemcpy(picks[r].data(), tp_->rk[r].picks, picks_bytes(g), cudaMemcpyDeviceToHost) != cudaSuccess)
                picks[r].clear();
        }
        free_rank_pf(tp_->rk[r]);
    };
    if (worker.active()) worker.run_pair([&] { cleanup(0); }, [&] { cleanup(1); });
    else cleanup(0);
    bk::tp_sync_free(&m_.tp_pf(0));
    tp_->pass_rows.clear();
    TpExpertStore* ex = m_.tp_experts();
    if (!ex) return true;
    const bool counted = !picks[0].empty() && picks[0].size() == picks[1].size();
    for (size_t i = 0; counted && i < picks[0].size(); ++i) picks[0][i] += picks[1][i];
    if (!ex->reclaim(worker, err, true, counted ? picks[0].data() : nullptr)) return false;
    ex->grow(worker);
    if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
    bool s0 = false, s1 = false;
    worker.run_pair([&] { s0 = cudaStreamSynchronize(m_.stream(0)) == cudaSuccess; },
                    [&] { s1 = cudaStreamSynchronize(m_.stream(1)) == cudaSuccess; });
    if (!s0 || !s1) { err = "cannot restore tensor-mode expert tables after prompt"; return false; }
    return true;
}

}  // namespace basalt::models::mistral5
