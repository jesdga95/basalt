// src/models/mistral5/prompt_tp2.cpp - a prompt on a --gpu-mode tensor pair: chunks of rows through both cards' halves of
// each block, the routed experts split between the cards (their own copies, the rest staged from RAM), the residual
// exchanged between the cards' rows, the MTP block's cache of the rows, and the session's prompt read.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/tp_prompt_coord.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt_tp2_sp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
using namespace tp_pf;

struct TpPrompt {
    TpRankPf rk[2];
    int32_t* io_h = nullptr;    // portable pinned [2 * kMaxChunk + kMaxPass * 2 * verify_rows]
    int32_t* mtp_io_h = nullptr;
    std::vector<int> pass_rows;
    uint64_t ex_gen = 0;        // TpExpertStore placement generation matching up_ptrs/dn_ptrs/pf_mask
    bool fp8_ag = false;        // P2P: the residual's all-gathers in FP8 (the host link: BF16)
    bool sp_layout = false;     // this arena holds own-row streams + SP planes (FP8-wire P2P prompts)
    bool warmed = false;        // the sliced / SP exchange kernels are loaded (warm_tp_exchange)
    bool hold[2] = {false, false};
};

TpPromptPath::TpPromptPath(Mistral5Model& m) : m_(m) {}

TpPromptPath::~TpPromptPath() { destroy(); }

bool TpPromptPath::init(std::string& err) {
    tp_ = std::make_unique<TpPrompt>();
    tp_->fp8_ag = (m_.tp_link() == bk::TpLink::P2P);

    auto init_rank = [&](TpRankPf& p, std::string& er) -> bool {
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        if (cudaStreamCreateWithPriority(&p.copy, cudaStreamNonBlocking, prio_lo) != cudaSuccess ||
            cudaStreamCreateWithFlags(&p.moe_st, cudaStreamNonBlocking) != cudaSuccess) {
            er = "cannot create tensor-mode prompt streams";
            return false;
        }
        for (cudaEvent_t* e :
             {&p.copied[0], &p.copied[1], &p.done[0], &p.done[1], &p.staged, &p.mtp_staged, &p.fork_ev, &p.moe_done})
            if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
                er = "cannot create tensor-mode prompt events";
                return false;
            }
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            er = "cannot open cuBLAS for tensor-mode prompt path";
            return false;
        }
        p.blas = h;
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        return true;
    };

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    m_.tp_worker().run_pair([&] { ok0 = init_rank(tp_->rk[0], e0); }, [&] { ok1 = init_rank(tp_->rk[1], e1); });
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        return false;
    }
    m_.tp_worker().run_pair([&] { warm_rank_pf(m_, tp_->rk[0], 0); }, [&] { warm_rank_pf(m_, tp_->rk[1], 1); });
    if (cudaHostAlloc((void**) &tp_->io_h, (size_t) (2 * kMaxChunk + kMaxPass * 2 * m_.verify_rows()) * 4, cudaHostAllocPortable) !=
        cudaSuccess) {
        tp_->io_h = nullptr;
        err = "cannot pin tensor-mode prompt staging";
        return false;
    }
    tp_->mtp_io_h = tp_->io_h + 2 * kMaxChunk;
    return true;
}

void TpPromptPath::destroy() {
    if (!tp_) return;
    std::string ignored;
    (void) end(ignored);
    auto destroy_rank = [](TpRankPf& p) {
        if (p.copy) cudaStreamSynchronize(p.copy);
        if (p.moe_st) cudaStreamSynchronize(p.moe_st);
        free_rank_pf(p);
        for (cudaEvent_t e :
             {p.copied[0], p.copied[1], p.done[0], p.done[1], p.staged, p.mtp_staged, p.fork_ev, p.moe_done})
            if (e) cudaEventDestroy(e);
        if (p.blas) cublasDestroy((cublasHandle_t) p.blas);
        if (p.copy) cudaStreamDestroy(p.copy);
        if (p.moe_st) cudaStreamDestroy(p.moe_st);
        p.blas = nullptr;
        p.copy = nullptr;
        p.moe_st = nullptr;
    };
    if (m_.tp_worker().active()) {
        m_.tp_worker().run_pair([&] { destroy_rank(tp_->rk[0]); }, [&] { destroy_rank(tp_->rk[1]); });
    } else {
        destroy_rank(tp_->rk[0]);
    }
    if (tp_->io_h) cudaFreeHost(tp_->io_h);
    tp_.reset();
}

bool TpPromptPath::begin(int rows, bool& windows, std::string& err) {
    TpExpertStore* ex = m_.tp_experts();
    if (!began_) fit_ = kTpMaxChunk;
    const int want = std::min(fit_, std::max(kMinChunk, (rows + 127) / 128 * 128));
    // Only reuse prompt tables when TpExpertStore's placement generation is unchanged, and release extra
    // multi-pass stream buffers if a single-chunk prompt follows a multi-pass prompt (returns ~1.7 GiB to VRAM experts).
    const bool need_multi_pass = rows > want;
    if (began_ && rows_ >= want && tp_->ex_gen == ex->generation() &&
        (need_multi_pass || tp_->pass_rows.size() == 1))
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

    // Exact disjoint 50/50 staging count per rank: resident experts stay on their GPU, CPU experts balance to 256/256.
    auto most_off_pair = [&](int& m0, int& m1) {
        m0 = m1 = 0;
        for (int l = 0; l < NL; ++l) {
            int c0 = 0, c1 = 0, st0 = 0, st1 = 0;
            for (int e = 0; e < NE; ++e) {
                if (ex->resident_dev(0, l, e)) ++c0;
                else if (ex->resident_dev(1, l, e)) ++c1;
            }
            for (int e = 0; e < NE; ++e) {
                if (ex->resident_dev(0, l, e) || ex->resident_dev(1, l, e)) continue;
                if (c0 <= c1) { ++c0; ++st0; }
                else          { ++c1; ++st1; }
            }
            m0 = std::max(m0, st0);
            m1 = std::max(m1, st1);
        }
    };

    // Include extra pass_streams in the borrow target when rows > rows_ so multi-chunk prompts (16K..64K) amortize
    // cold-expert H2D staging across 2..4 chunks per pass; gracefully step want_p down (4->3->2->1) before shrinking chunk.
    // Sequence-parallel residual (own-row streams, every pass's chunks) on P2P: credit it in the working set it shrinks.
    const bool sp = m_.tp_link() == bk::TpLink::P2P && g.idx_heads <= 4;
    const uint64_t rbytes = (uint64_t) kStreams * g.n_embd * 4u;
    auto st_rows = [&](int nr) -> uint64_t { return (uint64_t) (sp ? sp_stream_rows(nr) : nr); };
    auto init_want_p = [&](int r_chunk) -> int {
        return r_chunk < rows ? std::min(kMaxPass, std::min(4, (rows + r_chunk - 1) / r_chunk)) : 1;
    };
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
    uint64_t own = rank_work_bytes(m_, rows_, need_xln, sp) + extra_need + kMargin;
    int most0 = 0, most1 = 0;
    most_off_pair(most0, most1);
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
        const bool lent = round < 8 && ex->lend(need0, need1, worker, /*allow_mtp=*/true);
        if (lent) did_lend = true;
        if (!lent && want_p > 1) {
            --want_p;
            extra_need = target_extra_bytes(rows_, want_p);
            own = rank_work_bytes(m_, rows_, need_xln, sp) + extra_need + kMargin;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "tensor-mode prompt path: chunks of %d rows", rows_);
            want_p = init_want_p(rows_);
            extra_need = target_extra_bytes(rows_, want_p);
            own = rank_work_bytes(m_, rows_, need_xln, sp) + extra_need + kMargin;
            round = -1;
            continue;
        }
        if (!lent) return fallback();
        most_off_pair(most0, most1);
    }

    // Unified pass_cap across BOTH GPUs from minimum spare VRAM above single-pass working set.
    std::vector<int> extra_rows;
    if ((most0 > 0 || most1 > 0) && rows_ < rows) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        worker.run_pair([&] { cudaMemGetInfo(&free0, &tot0); }, [&] { cudaMemGetInfo(&free1, &tot1); });
        const uint64_t base_own = rank_work_bytes(m_, rows_, need_xln, sp) + kMargin;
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
        if (ce == cudaErrorMemoryAllocation) return fallback();
        free_both();
        err = std::string("cannot prepare tensor-mode prompt buffers: ") + cudaGetErrorString(ce);
        return false;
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
        // Pass 2: balance remaining RAM experts across R0 and R1 (exact 256/256 total when both <= 256 resident).
        for (int e = 0; e < NE; ++e) {
            if (ex->resident_dev(0, l, e) || ex->resident_dev(1, l, e)) continue;
            const int r = (c0 <= c1) ? 0 : 1;
            int& kr = (r == 0) ? k0 : k1;
            if (r == 0) ++c0; else ++c1;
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
    tp_->ex_gen = ex->generation();
    began_ = true;
    return true;
}

bool TpPromptPath::end(std::string& err) {
    if (!began_) return true;
    began_ = false;
    TpWorker& worker = m_.tp_worker();
    auto cleanup = [&](int r) {
        cudaStreamSynchronize(m_.stream(r));
        if (tp_->rk[r].moe_st) cudaStreamSynchronize(tp_->rk[r].moe_st);
        if (tp_->rk[r].copy) cudaStreamSynchronize(tp_->rk[r].copy);
        free_rank_pf(tp_->rk[r]);
    };
    if (worker.active()) worker.run_pair([&] { cleanup(0); }, [&] { cleanup(1); });
    else cleanup(0);
    bk::tp_sync_free(&m_.tp_pf(0));
    tp_->pass_rows.clear();
    TpExpertStore* ex = m_.tp_experts();
    if (!ex) return true;
    if (!ex->reclaim(worker, err, true)) return false;
    ex->grow(worker);
    if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
    bool s0 = false, s1 = false;
    worker.run_pair([&] { s0 = cudaStreamSynchronize(m_.stream(0)) == cudaSuccess; },
                    [&] { s1 = cudaStreamSynchronize(m_.stream(1)) == cudaSuccess; });
    if (!s0 || !s1) { err = "cannot restore tensor-mode expert tables after prompt"; return false; }
    return true;
}

bool TpPromptPath::run_pass(Session& sess, const int32_t* tokens, int& rows, int64_t pos0,
                            const std::function<bool()>& stop_fn, bool& windows, std::string& err) {
    if (!begin(rows, windows, err)) return false;
    if (windows) return true;

    const int R = rows_;
    int S = 0, cap_rows = 0;
    while (S < (int) tp_->pass_rows.size() && cap_rows < rows) {
        const int take = std::min(R, rows - cap_rows);
        if (S > 0 && take > tp_->pass_rows[(size_t) S]) break;
        cap_rows += take;
        ++S;
    }
    if (S == 0) S = 1;
    const int vr = m_.verify_rows();   // a window's rows: the MTP bridge rows' stride, and a tail that runs as windows
    if (S > 1 && rows - (S - 1) * R <= vr) --S;
    rows = std::min(rows, std::min(cap_rows, S * R));

    const Geometry& g = m_.local_geo();
    const int E = g.n_embd, LT = g.n_latent, k = g.n_used, NE = g.n_expert;
    const float eps = g.rms_eps;
    // Sequence-parallel residual for every chunk of >= 256 rows (both ranks derive the same plans from rows).
    std::vector<bk::TpSpPlan> sp_plans;
    const bool sp = tp_->sp_layout && sp_plan_pass(m_.tp_pf(0), R, E, (int) tp_->rk[0].sl_cap, S, rows, sp_plans);
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    std::vector<int64_t> sp_kbs((size_t) S), sp_pos_ends((size_t) S);
    for (int s = 0; s < S; ++s) {
        sp_pos_ends[(size_t) s] = at(s) + n_of(s);
        sp_kbs[(size_t) s] = sess.keys_of(sp_pos_ends[(size_t) s] - 1);
    }
    if (tp_->sp_layout && !sp && (S != 1 || n_of(0) > sp_stream_rows(R))) {
        err = "tensor-mode prompt: chunk of " + std::to_string(n_of(0)) + " rows does not fit the own-row streams";
        return false;
    }

    // Wait for any prior pass's async MTP bridge copies before overwriting tp_->mtp_io_h.
    m_.tp_worker().run_pair([&] { cudaEventSynchronize(tp_->rk[0].mtp_staged); },
                            [&] { cudaEventSynchronize(tp_->rk[1].mtp_staged); });
    // Stage all chunks of this pass into both ranks' pass_io & streams before parallel block execution.
    for (int s = 0; s < S; ++s) {
        const int nr = n_of(s);
        const int64_t p0 = at(s);
        m_.tp_worker().run_pair([&] { cudaEventSynchronize(tp_->rk[0].staged); },
                                [&] { cudaEventSynchronize(tp_->rk[1].staged); });
        for (int i = 0; i < nr; ++i) {
            tp_->io_h[i] = tokens[(size_t) s * R + i];
            tp_->io_h[kMaxChunk + i] = (int32_t) (p0 + i);
        }
        int32_t* b_io = tp_->mtp_io_h + (size_t) s * 2 * vr;
        b_io[0] = tokens[(size_t) s * R];
        b_io[vr] = (int32_t) (p0 - 1);
        auto stage_rank = [&](int r) {
            TpRankPf& p = tp_->rk[r];
            const cudaStream_t st = m_.stream(r);
            p.w.streams = static_cast<float*>(p.pass_streams[(size_t) s]);
            p.w.io = p.pass_io[(size_t) s];
            cudaMemcpyAsync(p.w.io, tp_->io_h, (size_t) nr * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(p.w.io + p.w.R, tp_->io_h + kMaxChunk, (size_t) nr * 4, cudaMemcpyHostToDevice, st);
            cudaEventRecord(p.staged, st);
            if (sp)
                embed_streams(m_.embedding(), p.w.io + sp_plans[(size_t) s].row0(r), sp_plans[(size_t) s].own_rows(r), E,
                              p.w.streams, st);
            else
                embed_streams(m_.embedding(), p.w.io, nr, E, p.w.streams, st);
        };
        m_.tp_worker().run_pair([&] { stage_rank(0); }, [&] { stage_rank(1); });
    }

    auto run_rank = [&](int rank, const std::function<bool()>& sync_stop, std::string& er) -> bool {
        TpRankPf& p = tp_->rk[rank];
        const cudaStream_t st = m_.stream(rank);
        const bk::TpSync& sync = m_.tp_pf(rank);
        const auto& blocks = m_.blocks(rank);
        const auto& caches = rank == 0 ? sess.caches_ : sess.r1_.caches;
        float* rgs = rank == 0 ? sess.gs_ : sess.r1_.gs;
        float* rgconv = rank == 0 ? sess.gconv_ : sess.r1_.gconv;
        float* rh_last = rank == 0 ? sess.h_last_ : sess.r1_.h_last;
        const SdsaCache& mc = rank == 0 ? sess.mtp_cache_ : sess.r1_.mtp_cache;
        const bool fp8_ag = tp_->fp8_ag;

        try {
            p.w.kv_stage_layer = -1;
            int first_moe_bi = -1;
            for (int i = 0; i < (int) blocks.size(); ++i)
                if (blocks[(size_t) i].moe.layer >= 0) { first_moe_bi = i; break; }
            const int pf_start_bi = first_moe_bi >= 4 ? first_moe_bi - 4 : 0;
            if (pf_start_bi == 0) start_rank_pf(m_, p, st);
            bool pre_read = false, pre_routed = false, pre_ab = false;
            const auto run_block = [&](int bi, int s, int nr, int64_t kb, int64_t pos_end, bool hold_stage) {
                float* cur_streams = static_cast<float*>(p.pass_streams[(size_t) s]);
                p.w.streams = cur_streams;
                p.w.io = p.pass_io[(size_t) s];
                Work& w = p.w;
                const int32_t* pos = w.io + w.R;
                const BlockWeights& b = blocks[(size_t) bi];
                const int next_s = (s + 1 < S) ? (s + 1) : 0;
                const int next_bi = (s + 1 < S) ? bi : (bi + 1);
                const bool has_next = next_bi < (int) blocks.size();
                const bool same_chunk_next = (S == 1);
                const int next_nr = has_next ? n_of(next_s) : 0;
                const bool can_preload_next = has_next && next_nr == nr;
                const bool can_preroute_next = can_preload_next && blocks[(size_t) next_bi].moe.layer >= 0;
                const bool can_preab_next = can_preload_next && blocks[(size_t) next_bi].b.kind == Kind::Gdp;
                const bool fuse_readout = same_chunk_next && !has_next;
                auto next_reads_spec = [&](PfStreamRead (&nr_out)[2]) -> int {
                    if (fuse_readout) {
                        nr_out[0] = {{m_.readout(rank), m_.output_norm(rank), w.hn, nullptr, nullptr, nullptr}, nullptr};
                        return 1;
                    }
                    if (!can_preload_next) return 0;
                    const BlockWeights& nb = blocks[(size_t) next_bi];
                    if (nb.b.kind == Kind::Mlp) {
                        nr_out[0] = {{nb.ffn.read, nb.ffn_norm, w.xf, nullptr, nullptr, nullptr}, nullptr};
                        return 1;
                    }
                    if (nb.moe.layer >= 0) {
                        nr_out[0] = {{nb.moe.read, nb.moe.norm, w.xr, nullptr, nullptr, p.xb}, nullptr};
                        nr_out[1] = {{nb.attn.read, nb.attn_norm, w.xa, nullptr, nullptr, can_preab_next ? p.xb_slice : nullptr},
                                     nullptr};
                        return 2;
                    }
                    nr_out[0] = {{nb.attn.read, nb.attn_norm, w.xa, nullptr, nullptr, can_preab_next ? p.xb_slice : nullptr},
                                 nullptr};
                    return 1;
                };
                PfStreamRead next_rd[2];
                const int next_nn = next_reads_spec(next_rd);
                const PfStreamRead* fused_rd = same_chunk_next ? next_rd : nullptr;
                const int fused_nn = same_chunk_next ? next_nn : 0;
                auto on_final_slice = [&](int r0, int sn) {
                    if (!same_chunk_next && next_nn > 0) {
                        PfStreamRead sr[2];
                        for (int j = 0; j < next_nn; ++j) {
                            sr[j] = next_rd[j];
                            sr[j].out = next_rd[j].out ? next_rd[j].out + (size_t) r0 * E : nullptr;
                            if (next_rd[j].out_bf16) {
                                if (next_rd[j].out_bf16 == p.xb_slice)
                                    sr[j].out_bf16 = sn <= 4096 ? p.xb_slice : nullptr;
                                else
                                    sr[j].out_bf16 = next_rd[j].out_bf16 + (size_t) r0 * E;
                            }
                            sr[j].out_mxfp8 = nullptr;
                        }
                        stream_step_pf(stream_row_ptr(p.pass_streams[(size_t) next_s], r0, E), nullptr, nullptr, nullptr,
                                       nullptr, g.max_forget, sr, next_nn, eps, sn, E, st);
                    }
                    if (can_preroute_next) {
                        const BlockWeights& nb = blocks[(size_t) next_bi];
                        bk::RouterArgs ra;
                        ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = g.routed_scale,
                        ra.gate = bk::RouterGate::Sigmoid;
                        route_pf(g, p, w.xr + (size_t) r0 * E, sn, nb.moe.router.w, nb.moe.bias, ra, nb.moe.lat_down.w,
                                 w.rlog + (size_t) r0 * NE, w.ids + (size_t) r0 * k, w.rw + (size_t) r0 * k,
                                 w.lat + (size_t) r0 * LT, st, p.xb + (size_t) r0 * E);
                        split_peer_ids(w.ids + (size_t) r0 * k, p.pf_mask + (size_t) nb.moe.layer * NE,
                                       p.ids_skip + (size_t) r0 * k, p.ids_mine + (size_t) r0 * k, sn * k, st);
                    }
                    if (can_preab_next) {
                        const BlockWeights& nb = blocks[(size_t) next_bi];
                        const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n);
                        const int64_t lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
                        bf16_pf(p, nb.gdp.ab.w, abw, E, w.xa + (size_t) r0 * E, sn, w.ab + (size_t) r0 * lab, lab, st, 0,
                                sn <= 4096 ? p.xb_slice : nullptr);
                    }
                };
                const bool read_already = pre_read;
                const bool routed_already = pre_routed;
                const bool ab_already = pre_ab;
                pre_read = pre_routed = pre_ab = false;
                auto read_only = [&](PfStreamRead a, PfStreamRead b2, int nrd) -> bool {
                    if (read_already) return false;
                    const PfStreamRead rd[2] = {a, b2};
                    stream_step_pf(cur_streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, rd, nrd, eps, nr, E, st);
                    return true;
                };

                if (b.b.kind == Kind::Mlp) {
                    read_only({{b.ffn.read, b.ffn_norm, w.xf, nullptr, nullptr, nullptr}, nullptr}, {}, 1);
                    const bool did_sl = sliced_ar_step(
                        w.upd, nullptr, w.xln, w.routed, cur_streams, b.ffn.write, b.ffn.retain, g.max_forget, fused_rd,
                        fused_nn, eps, nr, E, fp8_ag, sync, st,
                        [&](int r0, int sn) { mlp_pf(m_, p, b.up, b.down, w.xf + (size_t) r0 * E, sn, w.upd + (size_t) r0 * E, st); },
                        [] {}, on_final_slice, p.xb_slice);
                    pre_read = same_chunk_next ? can_preload_next : (did_sl && can_preload_next);
                    pre_routed = did_sl && can_preroute_next;
                    pre_ab = did_sl && can_preab_next;
                    return;
                }

                bk::TpSlicedF32 lat_sl{};
                bk::TpSlicedBf16 lat_sl_bf16{};
                const bool has_moe = b.moe.layer >= 0;
                const bool defer_gdp_moe = has_moe && b.b.kind == Kind::Gdp;
                // Keep the tiny [rows, 768] latent AR in BF16 (100% hidden behind GDP/SDSA, zero speed cost, much higher
                // accuracy before lat_norm + lat_up); use FP8 only on the 4x wider [rows, 3072] residual ARs.
                const bool lat_bf16 = has_moe && bk::tp_sliced_bf16_fits(sync, nr, LT);
                bool xa_bf16_ready = false;
                auto start_lat_ar = [&](const float* ex_src) {
                    auto sum_lat = [&](int r0, int sn) {
                        latent_peer_sum(ex_src + (size_t) r0 * k * LT, w.rw + (size_t) r0 * k,
                                        p.ids_mine + (size_t) r0 * k, sn, k, LT, w.lat + (size_t) r0 * LT, st);
                    };
                    if (lat_bf16) lat_sl_bf16 = bk::tp_sliced_begin_bf16(w.lat, nr, LT, sync, st, sum_lat);
                    else lat_sl = bk::tp_sliced_begin_f32(w.lat, w.latn, nr, LT, sync, st, sum_lat);
                };
                if (has_moe) {
                    const int l = b.moe.layer;
                    if (!routed_already) {
                        const bool did_rd = read_only({{b.moe.read, b.moe.norm, w.xr, nullptr, nullptr, p.xb}, nullptr},
                                                      {{b.attn.read, b.attn_norm, w.xa, nullptr, nullptr, nullptr}, nullptr}, 2);
                        bk::RouterArgs ra;
                        ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = g.routed_scale,
                        ra.gate = bk::RouterGate::Sigmoid;
                        route_pf(g, p, w.xr, nr, b.moe.router.w, b.moe.bias, ra, b.moe.lat_down.w, w.rlog, w.ids, w.rw,
                                 w.lat, st, did_rd ? p.xb : nullptr);
                        split_peer_ids(w.ids, p.pf_mask + (size_t) l * NE, p.ids_skip, p.ids_mine, nr * k, st);
                    }
                    mx::quantize_tokens(w.lat, nr, LT, LT, p.xq_lat, st);
                    if (!defer_gdp_moe) {
                        if (p.staging) cudaStreamWaitEvent(st, p.copied[l & 1], 0);
                        const bool colmajor_dn = m_.tp_experts() && m_.tp_experts()->sparse_down();
                        expert_products(g, p.eb, reinterpret_cast<const unsigned long long*>(p.up_ptrs + (size_t) l * NE),
                                        reinterpret_cast<const unsigned long long*>(p.dn_ptrs + (size_t) l * NE),
                                        p.xq_lat, nr, p.ids_mine, nr, (int64_t) nr * k, w.ex_rows, st, colmajor_dn);
                        if (p.staging && !hold_stage) {
                            cudaEventRecord(p.done[l & 1], st);
                            if (l + 2 < g.n_moe) issue_rank_pf(m_, p, l + 2);
                        }
                        start_lat_ar(w.ex_rows);
                    }
                } else {
                    xa_bf16_ready = read_only({{b.attn.read, b.attn_norm, w.xa, nullptr, nullptr, p.xb}, nullptr}, {}, 1);
                }

                const int half_lt = LT / 2;
                auto finish_lat = [&] {
                    if (!has_moe) return;
                    if (lat_bf16) {
                        uint16_t* lat_out16 = reinterpret_cast<uint16_t*>(w.latn);
                        for (int sl = 0; sl < lat_sl_bf16.slices; ++sl) {
                            int r0 = 0, sn = 0;
                            bk::tp_sliced_bf16_rows(lat_sl_bf16, sl, r0, sn);
                            const uint16_t *lo = nullptr, *hi = nullptr;
                            bk::tp_sliced_slice_bf16(lat_sl_bf16, sl, sync, st, lo, hi);
                            rms_norm_bf16_halves_kshard(lo, hi, b.moe.lat_norm, sn, LT, rank, eps,
                                                        lat_out16 + (size_t) r0 * half_lt, st);
                        }
                        bk::tp_sliced_end_bf16(lat_sl_bf16, sync, st);
                    } else {
                        for (int sl = 0; sl < lat_sl.slices; ++sl) (void) bk::tp_sliced_slice_f32(lat_sl, sl, sync, st);
                        bk::tp_sliced_end_f32(lat_sl, sync, st);
                        bk::rms_norm_rows(w.latn, b.moe.lat_norm, nr, LT, eps, w.latn, st);
                    }
                };
                // Run one full-chunk lat_up GEMM between gdp.out/sdsa.out begin and consume to overlap the exchange.
                auto run_lat_up = [&] {
                    if (!has_moe) return;
                    if (lat_bf16)
                        gemm_xb_pf(p, b.moe.lat_up.w, E, half_lt, nr, w.routed, E, false, st,
                                   reinterpret_cast<const uint16_t*>(w.latn));
                    else
                        bf16_pf(p, b.moe.lat_up.w, E, half_lt, w.latn + rank * half_lt, nr, w.routed, E, st, LT);
                };
                // Run sh_up and sh_down during the gdp.out/sdsa.out slice exchange; w.routed adds in the FFN AR.
                const bool slice_shared = has_moe;
                const bool fuse_sh_mx = has_moe && ((fp8_ag && bk::tp_sliced_fp8_fits(sync, nr, E)) ||
                                                    bk::tp_sliced_bf16_fits(sync, nr, E));
                auto run_shared_slice = [&](int r0, int sn) {
                    if (slice_shared) {
                        if (fuse_sh_mx)
                            mlp_pf_act(m_, p, b.moe.sh_up, b.moe.sh_down, p.xq, sn, w.upd + (size_t) r0 * E, st);
                        else
                            mlp_pf(m_, p, b.moe.sh_up, b.moe.sh_down, w.xf + (size_t) r0 * E, sn,
                                   w.upd + (size_t) r0 * E, st);
                    } else {
                        on_final_slice(r0, sn);
                    }
                };
                PfStreamRead attn_rd_buf[1] = {{{b.ffn.read, b.ffn_norm, fuse_sh_mx ? nullptr : w.xf, nullptr, nullptr, nullptr},
                                                fuse_sh_mx ? p.xq : nullptr}};
                const PfStreamRead* attn_rd = has_moe ? attn_rd_buf : fused_rd;
                const int attn_nrd = has_moe ? 1 : fused_nn;
                bool shared_done = false;
                bool attn_did_sl = false;

                if (b.b.kind == Kind::Gdp) {
                    const GdpShape& gs = g.gdp;
                    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n), P = b.gdp.in.rows;
                    const int64_t lab = abw + (int64_t) gs.heads * gs.rec_n();
                    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
                    mx8_pf(p, b.gdp.in, w.xa, nr, w.proj, st);
                    if (!ab_already) bf16_pf(p, b.gdp.ab.w, abw, E, w.xa, nr, w.ab, lab, st, 0, xa_bf16_ready ? p.xb : nullptr);
                    float* st_ptr = rgs + (size_t) b.state * sf;
                    float* cst = rgconv + (size_t) b.state * (gs.conv - 1) * cc;
                    gdp_conv_prep_gram_prompt(w.proj, P, b.gdp.conv, cst, nr, gs, w.conv, nullptr, w.ab, lab,
                                              b.gdp.a_log, b.gdp.dt_bias, st);
                    gdp_conv_commit(w.proj, P, 0, cst, 1, nr, gs, st);
                    const size_t gn_bytes =
                        (size_t) w.R * (size_t) std::max<int64_t>(gs.out_cols(), (int64_t) g.idx_heads * g.idx_dim) * 4;
                    if (defer_gdp_moe) {
                        const int l = b.moe.layer;
                        // Fork routed experts onto p.moe_st beside gdp_scan_tc_tp2.
                        // dead_pool buffers (xr, xa, upd, routed, latn, xq, xb) are all dead here; w.gn is separate.
                        cudaEventRecord(p.fork_ev, st);
                        cudaStreamWaitEvent(p.moe_st, p.fork_ev, 0);
                        if (p.staging) cudaStreamWaitEvent(p.moe_st, p.copied[l & 1], 0);
                        ExpertBufs eb_gdp = p.eb;
                        eb_gdp.xq_h = p.gdp_xq_h;
                        const bool colmajor_dn = m_.tp_experts() && m_.tp_experts()->sparse_down();
                        expert_products(g, eb_gdp, reinterpret_cast<const unsigned long long*>(p.up_ptrs + (size_t) l * NE),
                                        reinterpret_cast<const unsigned long long*>(p.dn_ptrs + (size_t) l * NE),
                                        p.xq_lat, nr, p.ids_mine, nr, (int64_t) nr * k, p.gdp_ex_rows, p.moe_st,
                                        colmajor_dn);
                        if (p.staging && !hold_stage) {
                            cudaEventRecord(p.done[l & 1], p.moe_st);
                            if (l + 2 < g.n_moe) issue_rank_pf(m_, p, l + 2);
                        }
                        cudaEventRecord(p.moe_done, p.moe_st);
                        gdp_scan_tc_tp2(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st, w.gn, gn_bytes);
                        cudaStreamWaitEvent(st, p.moe_done, 0);
                        start_lat_ar(p.gdp_ex_rows);
                    } else {
                        gdp_scan_tc_tp2(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st, w.gn, gn_bytes);
                    }
                    finish_lat();
                    const int64_t out_k = b.gdp.out.K;
                    attn_did_sl = sliced_ar_step(
                        w.upd, nullptr, w.xln, w.routed, cur_streams, b.attn.write, b.attn.retain, g.max_forget, attn_rd,
                        attn_nrd, eps, nr, E, fp8_ag, sync, st,
                        [&](int r0, int sn) {
                            gdp_gate_norm_mxfp8(w.go + (size_t) r0 * out_k, w.proj + (size_t) r0 * P + cc, P, b.gdp.norm,
                                                eps, sn, gs, p.xq, st);
                            mx8_pf_act(p, b.gdp.out, p.xq, sn, w.upd + (size_t) r0 * E, st);
                        },
                        run_lat_up, run_shared_slice, p.xb_slice, fuse_sh_mx ? p.xq : nullptr);
                    shared_done = attn_did_sl && slice_shared;
                } else {
                    const SdsaWeights& sw = b.sdsa;
                    SdsaCache sc = caches[(size_t) b.state];
                    const int64_t qd = (int64_t) g.n_head * g.head_dim, ld = sw.qkv.rows, kwr = sw.idx_kw.rows;
                    const int H = g.idx_heads;
                    mx8_pf(p, sw.qkv, w.xa, nr, w.proj, st);
                    bf16_pf(p, sw.idx_kw.w, kwr, E, w.xa, nr, w.kw, kwr, st, 0, xa_bf16_ready ? p.xb : nullptr);
                    bk::layernorm_rows(w.xa, sw.q_norm, sw.q_norm_b, nr, E, g.idx_eps, w.xln, st);
                    mx8_pf(p, sw.idx_q, w.xln, nr, w.iq, st);
                    const float head_scale = 1.0f / (std::sqrt((float) g.idx_dim) * std::sqrt((float) H));
                    kv_store(w.proj + qd, w.proj + qd + g.head_dim, ld, pos, nr, sc, st);
                    idx_prepare(w.iq, w.kw, kwr, sw.k_norm, sw.k_norm_b, g.idx_eps, pos, nr, H, head_scale, sc, w.qf, w.qw, st);
                    uint32_t* k_panels = nullptr;
                    float* q_panels = nullptr;
                    prepare_tp_idx_panels(g, w, sc, pos_end, w.qf, nr, H, nullptr, 0, k_panels, q_panels, st);
                    const int64_t tail = pos_end - sc.resident;
                    if (sc.pages && tail > 0) {
                        tp_barrier(m_.tp_dec(rank), st);
                        if (w.kv_stage && tail <= (int64_t) nr * g.top_k) {
                            const int64_t first = w.kv_stage_layer == b.state ? w.kv_stage_end : 0;
                            stage_kv_rows(w.kv_stage, rank == 0 ? sess.mapped_dev_ : sess.r1_.mapped_dev,
                                          sess.layer_offset(b.state), kv_row_bytes(sc.fmt), first, tail, st);
                            w.kv_stage_layer = b.state;
                            w.kv_stage_end = tail;
                            sc.staged = w.kv_stage;
                        }
                    }
                    const float scale = 1.0f / std::sqrt((float) g.head_dim);
                    const int attn_pass = nr > w.pass ? sdsa_pass_rows(w.pass, st, g.n_head, sc.fmt, true) : w.pass;
                    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(attn_pass, w.score_cap / std::max<int64_t>(kb, 1)));
                    for (int g0 = 0; g0 < nr; g0 += attn_pass) {
                        const int gn = std::min(attn_pass, nr - g0);
                        for (int o = 0; o < gn; o += pass) {
                            const int nn = std::min(pass, gn - o);
                            score_idx_subrange(g, sc, w.qf, q_panels, k_panels, w.qw, pos, g0 + o, nn, H, g.top_k,
                                               pos_end, nr, kb, w.scores, st);
                            idx_topk(w.scores, kb, pos + g0 + o, nn, g.top_k, kb, w.sel + (size_t) o * g.top_k,
                                     w.top_scr, st);
                        }
                        sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g.n_head, g.top_k, scale,
                                         sc, w.att + (size_t) g0 * qd, st);
                    }
                    finish_lat();
                    attn_did_sl = sliced_ar_step(
                        w.upd, nullptr, w.xln, w.routed, cur_streams, b.attn.write, b.attn.retain, g.max_forget, attn_rd,
                        attn_nrd, eps, nr, E, fp8_ag, sync, st,
                        [&](int r0, int sn) { mx8_pf(p, sw.out, w.att + (size_t) r0 * qd, sn, w.upd + (size_t) r0 * E, st); },
                        run_lat_up, run_shared_slice, p.xb_slice, fuse_sh_mx ? p.xq : nullptr);
                    shared_done = attn_did_sl && slice_shared;
                }

                if (!has_moe) {
                    pre_read = same_chunk_next ? can_preload_next : (attn_did_sl && can_preload_next);
                    pre_routed = attn_did_sl && can_preroute_next;
                    pre_ab = attn_did_sl && can_preab_next;
                    return;
                }
                const bool did_sl = sliced_ar_step(
                    w.upd, w.routed, w.xln, w.routed, cur_streams, b.ffn.write, b.ffn.retain, g.max_forget, fused_rd,
                    fused_nn, eps, nr, E, fp8_ag, sync, st,
                    [&](int r0, int sn) {
                        if (shared_done) return;
                        mlp_pf(m_, p, b.moe.sh_up, b.moe.sh_down, w.xf + (size_t) r0 * E, sn, w.upd + (size_t) r0 * E, st);
                    },
                    [] {}, on_final_slice, p.xb_slice);
                pre_read = same_chunk_next ? can_preload_next : (did_sl && can_preload_next);
                pre_routed = did_sl && can_preroute_next;
                pre_ab = did_sl && can_preab_next;
            };

            SpCtx c{m_, p, tp_->rk[1 - rank], rank, st, sync, bk::TpSpPlan{}, 0, 0, rgs, rgconv, caches};
            c.mapped_dev = rank == 0 ? &sess.mapped_dev_ : &sess.r1_.mapped_dev;
            c.kv_layer_step = (size_t) kKvPage * kv_row_bytes(m_.kv_fmt());
            if (sp && !sp_run_blocks(c, blocks, pf_start_bi, sp_plans, sp_kbs, sp_pos_ends, sync_stop, er)) return false;
            for (int bi = 0; !sp && bi < (int) blocks.size(); ++bi) {
                if (sync_stop()) {
                    er = "cancelled";
                    return false;
                }
                if (pf_start_bi > 0 && bi == pf_start_bi) start_rank_pf(m_, p, st);
                for (int s = 0; s < S; ++s) {
                    const int nr = n_of(s);
                    const int64_t pos_end = at(s) + nr;
                    const int64_t kb = sess.keys_of(pos_end - 1);
                    run_block(bi, s, nr, kb, pos_end, s + 1 < S);
                }
            }

            // Final readout and local MTP cache history (replicated eh_proj + local sdsa_keys -> zero cross-GPU sync).
            int64_t local_mtp_next = sess.mtp_next_;
            for (int s = 0; s < S; ++s) {
                if (S != 1 && sp) sp_readout(c, s, sp_plans, sp_kbs, sp_pos_ends);   // sets this chunk's streams / io
                p.w.streams = static_cast<float*>(p.pass_streams[(size_t) s]);
                p.w.io = p.pass_io[(size_t) s];
                Work& w = p.w;
                const int nr = n_of(s);
                const int64_t p0 = at(s);
                const PfStreamRead rd{{m_.readout(rank), m_.output_norm(rank), w.hn, nullptr, nullptr, nullptr}, nullptr};
                if (S != 1 && !sp)
                    stream_step_pf(p.w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &rd, 1, eps, nr, E, st);
                if (!m_.mtp(rank)) continue;
                const MtpWeights& mt = *m_.mtp(rank);
                if (p0 > 0 && local_mtp_next == p0 - 1) {
                    Work& dw = rank == 0 ? sess.w_ : sess.r1_.w;
                    Drafts& ds = rank == 0 ? sess.ds_ : sess.r1_.ds;
                    cudaMemcpyAsync(ds.w.hn, rh_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                    if (!sess.mtp_history_tp2(rank, dw, 1, tp_->mtp_io_h + (size_t) s * 2 * vr, ds.w.hn, er))
                        return false;
                    cudaEventRecord(p.mtp_staged, st);
                }
                if (nr > 1) {
                    // Slice by p.sl_cap (<= 2048 in SP mode) so w.xr/w.xa/p.xb stay in bounds and hot in L2.
                    const int mt_step = (int) std::max<int64_t>(1, p.sl_cap);
                    const int64_t qd = (int64_t) g.n_head * g.head_dim, ld = mt.sdsa.qkv.rows, kwr = mt.sdsa.idx_kw.rows;
                    const float hs = 1.0f / (std::sqrt((float) g.idx_dim) * std::sqrt((float) g.idx_heads));
                    for (int o = 0; o < nr - 1; o += mt_step) {
                        const int mn = std::min(mt_step, nr - 1 - o);
                        embed_rows(m_.embedding(), w.io + 1 + o, mn, E, w.xr, st);
                        mtp_concat(w.xr, w.hn + (size_t) o * E, mt.enorm, mt.hnorm, eps, mn, E, w.proj, st);
                        mx8_pf(p, mt.eh, w.proj, mn, w.upd, st);
                        bk::rms_norm_rows(w.upd, mt.attn_norm, mn, E, eps, w.xa, st);
                        mx8_pf(p, mt.sdsa.qkv, w.xa, mn, w.proj, st);
                        bf16_pf(p, mt.sdsa.idx_kw.w, kwr, E, w.xa, mn, w.kw, kwr, st);
                        kv_store(w.proj + qd, w.proj + qd + g.head_dim, ld, w.io + w.R + o, mn, mc, st);
                        idx_prepare(w.iq, w.kw, kwr, mt.sdsa.k_norm, mt.sdsa.k_norm_b, g.idx_eps, w.io + w.R + o, mn, 0,
                                    hs, mc, w.qf, w.qw, st);
                    }
                }
                cudaMemcpyAsync(rh_last, w.hn + (size_t) (nr - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                local_mtp_next = p0 + nr - 1;
            }
            p.w.streams = static_cast<float*>(p.pass_streams[0]);
            p.w.io = p.pass_io[0];
        } catch (const std::exception& e) {
            er = e.what();
            return false;
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            er = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };

    const bool ok = core::run_tp_prompt_pair(
        stop_fn,
        [&](std::function<void()> fn) { m_.tp_worker().launch(std::move(fn)); },
        [&] { m_.tp_worker().join(); },
        [&](const std::function<bool()>& ss, std::string& e0) { return run_rank(0, ss, e0); },
        [&](const std::function<bool()>& ss, std::string& e1) { return run_rank(1, ss, e1); },
        [] {},
        [&](int) { m_.tp_abort_all(); },
        [&](std::string& de) -> bool {
            bool d0 = false, d1 = false;
            m_.tp_worker().run_pair([&] { d0 = cudaDeviceSynchronize() == cudaSuccess; },
                                    [&] { d1 = cudaDeviceSynchronize() == cudaSuccess; });
            if (!d0 || !d1) de = "tensor-mode prompt cancel drain failed";
            return d0 && d1;
        },
        err);

    if (!ok) {
        if (err != "cancelled" || m_.tp_timed_out_any()) m_.tp_recover_or_exit(2000);
        return false;
    }

    if (m_.mtp(0)) sess.mtp_next_ = pos0 + rows - 1;
    sess.win_pos_ = pos0 + rows;
    sess.win_rows_ = 0;
    return true;
}

bool Session::prefill_tp2(const model::PrefillRequest& r, std::string& err) {
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);
    int done = 0;
    bool windows = false;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        int n = r.n_tokens - t0;
        if (t0 > 0 && !settle(at, err)) return false;
        const bool tail = n <= chunk_from();
        if (windows || tail) {
            // End the prompt path (reclaiming VRAM slots) before decode tail windows run promotions.
            if (!prompt_end(err)) return false;
            n = std::min(rec_rows_, n);
            if (!forward_tp2(r.tokens + t0, n, at, 0, 0, err)) return false;
        } else {
            if (!tp_prompt_->run_pass(*this, r.tokens + t0, n, at, r.stop, windows, err)) {
                if (err == "cancelled") {
                    err.clear();
                    break;
                }
                return false;
            }
            if (windows) continue;   // retry this slice in decode windows
        }
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > w_.R || t0 % (64 * w_.R) == 0 || t0 == r.n_tokens)) {
            m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    head_full_ = true;
    bool s0 = false, s1 = false;
    m_.tp_worker().run_pair([&] { s0 = cudaStreamSynchronize(stream_) == cudaSuccess; },
                            [&] { s1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
    if (!s0 || !s1 || m_.tp_timed_out_any()) {
        m_.tp_recover_or_exit(2000);
        err = "tensor-mode prompt sync failed";
        return false;
    }
    if (done == r.n_tokens) { stale_ = false; cells_valid_ = r.pos + done; }
    return true;
}

}  // namespace basalt::models::mistral5
