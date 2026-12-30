// src/models/xing41/prompt_moe_stq.cpp - streaming STQ/EXL3 (v6/v7/v8) prefill: fused <=16 rows + pipelined FP16 GEMM + peer.
#include "models/xing41/prompt_moe.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace basalt::models::xing41 {
namespace {

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

struct alignas(32) StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

struct StqScratchPlan {
    uint64_t total = 0;
    uint64_t blob[2] = {0, 0};
    uint64_t dq_gu[2] = {0, 0};
    uint64_t dq_dn[2] = {0, 0};
    uint64_t x_f16 = 0, xq1 = 0, xq2 = 0, gu = 0, out = 0, tok = 0, pair = 0, ident = 0;
    uint64_t fused_scr = 0, fused_plan = 0, v8_plan = 0, peer_acc = 0;
    size_t v8_plan_words = 0;
    int chunk_rows = 0;
    int v8_max_rows = 0;
    bool has_peer_acc = false;
};

uint64_t max_stq_blob_bytes(const XingModel& m, int card) {
    uint64_t mx = 0;
    const Pack& p = m.pack();
    const int lo = m.layer_begin(card);
    const int hi = m.layer_end(card);
    for (int l = lo; l < hi && l < (int) p.experts.size(); ++l) {
        const ExpertLayer& el = p.experts[(size_t) l];
        if (is_stq_layer(el)) mx = std::max(mx, el.blob_bytes);
    }
    return mx;
}

StqScratchPlan plan_stq_scratch(const Geometry& g, int tokens, uint64_t max_blob, bool need_peer_acc) {
    StqScratchPlan p;
    auto take = [&](uint64_t bytes) {
        const uint64_t off = p.total;
        p.total = align256(p.total + std::max<uint64_t>(bytes, 16));
        return off;
    };
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t F = (uint64_t) g.n_ff_exp;
    const uint64_t T = (uint64_t) std::max(tokens, 1);
    const uint64_t P = T * (uint64_t) g.n_used;
    const uint64_t cr = std::min<uint64_t>(P, (uint64_t) kStqChunkRows);
    p.chunk_rows = (int) cr;

    p.blob[0] = take(max_blob);
    p.blob[1] = take(max_blob);
    p.dq_gu[0] = take(2 * F * E * sizeof(uint16_t));
    p.dq_gu[1] = take(2 * F * E * sizeof(uint16_t));
    p.dq_dn[0] = take(E * F * sizeof(uint16_t));
    p.dq_dn[1] = take(E * F * sizeof(uint16_t));
    p.x_f16 = take(T * E * sizeof(uint16_t));
    p.xq1 = take(cr * E * sizeof(uint16_t));
    p.xq2 = take(cr * F * sizeof(uint16_t));
    p.gu = take(cr * 2 * F * sizeof(float));
    p.out = take(cr * E * sizeof(float));
    p.tok = take(P * sizeof(int32_t));
    p.pair = take(P * sizeof(int32_t));
    p.ident = take(cr * sizeof(int32_t));
    p.fused_scr = take(kernels::exl3_expert_scratch_bytes(kStqFusedRows, g.n_embd, g.n_ff_exp));
    p.fused_plan = take(2 * sizeof(StqFusedPlan));
    p.v8_plan_words = (size_t) std::max(g.n_expert, 1) * 10u + 16u;
    p.v8_plan = take(p.v8_plan_words * sizeof(uint32_t));
    // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `stq_gu_` (zero extra VRAM).
    const size_t gu_bytes = (size_t) cr * 2u * (size_t) F * sizeof(float);
    int lo = 0, hi = (int) cr;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (kernels::exl3_expert_scratch_bytes(mid, g.n_embd, g.n_ff_exp) <= gu_bytes) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    p.v8_max_rows = lo;
    if (need_peer_acc) {
        p.has_peer_acc = true;
        p.peer_acc = take(T * E * sizeof(float));
    }
    return p;
}

}  // namespace

void PromptMoe::release_stq_buffers() {
    stq_peers_.clear();
    if (!stq_base_) return;
    const core::OnDevice here(m_.card_device(card_));
    if (copy_) cudaStreamSynchronize(copy_);
    if (stq_dq_stream_) cudaStreamSynchronize(stq_dq_stream_);
    if (stream_) cudaStreamSynchronize(stream_);
    cudaFree(stq_base_);
    stq_base_ = nullptr;
    stq_bytes_ = 0;
    stq_cap_ = 0;
    stq_blob_[0] = stq_blob_[1] = nullptr;
    stq_dq_gu_[0] = stq_dq_gu_[1] = nullptr;
    stq_dq_dn_[0] = stq_dq_dn_[1] = nullptr;
    stq_x_f16_ = stq_xq1_ = stq_xq2_ = nullptr;
    stq_gu_ = stq_out_ = stq_peer_acc_ = nullptr;
    stq_tok_ = stq_pair_ = stq_ident_ = nullptr;
    stq_fused_scr_ = stq_fused_plan_ = nullptr;
    stq_v8_plan_ = nullptr;
    stq_v8_max_rows_ = 0;
}

void PromptMoe::destroy_stq_state() {
    release_stq_buffers();
    if (stq_v8_plan_h_) {
        cudaFreeHost(stq_v8_plan_h_);
        stq_v8_plan_h_ = nullptr;
    }
    stq_v8_plan_words_ = 0;
    const core::OnDevice here(m_.card_device(card_));
    if (stq_dq_stream_) cudaStreamSynchronize(stq_dq_stream_);
    for (int i = 0; i < 2; ++i) {
        if (stq_dq_done_[i]) { cudaEventDestroy(stq_dq_done_[i]); stq_dq_done_[i] = nullptr; }
        if (stq_dq_free_[i]) { cudaEventDestroy(stq_dq_free_[i]); stq_dq_free_[i] = nullptr; }
        if (stq_blob_ready_[i]) { cudaEventDestroy(stq_blob_ready_[i]); stq_blob_ready_[i] = nullptr; }
        if (stq_blob_free_[i]) { cudaEventDestroy(stq_blob_free_[i]); stq_blob_free_[i] = nullptr; }
    }
    if (stq_dq_stream_) { cudaStreamDestroy(stq_dq_stream_); stq_dq_stream_ = nullptr; }
}

bool PromptMoe::ensure_stq_buffers(int tokens, bool need_peer_acc, std::string& err) {
    if (!stq_dq_stream_) {
        bool ok = cudaStreamCreateWithFlags(&stq_dq_stream_, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; i < 2 && ok; ++i) {
            ok = cudaEventCreateWithFlags(&stq_dq_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&stq_dq_free_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&stq_blob_ready_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&stq_blob_free_[i], cudaEventDisableTiming) == cudaSuccess;
            if (ok) {
                cudaEventRecord(stq_dq_free_[i], stream_);
                cudaEventRecord(stq_blob_free_[i], stream_);
            }
        }
        if (!ok) {
            cudaGetLastError();
            err = "xing41 stq prompt: failed creating dequant stream/events";
            return false;
        }
    }

    if (tokens <= stq_cap_ && stq_base_ && (!need_peer_acc || stq_peer_acc_)) return true;
    if (stq_base_) {
        if (copy_) cudaStreamSynchronize(copy_);
        if (stq_dq_stream_) cudaStreamSynchronize(stq_dq_stream_);
        cudaStreamSynchronize(stream_);
        cudaFree(stq_base_);
        stq_base_ = nullptr;
        stq_bytes_ = 0;
        stq_cap_ = 0;
        stq_peer_acc_ = nullptr;
    }

    const uint64_t max_blob = max_stq_blob_bytes(m_, card_);
    const StqScratchPlan sp = plan_stq_scratch(m_.geo(), tokens, max_blob, need_peer_acc);
    if (cudaMalloc(&stq_base_, (size_t) sp.total) != cudaSuccess) {
        cudaGetLastError();
        err = "xing41 stq prompt: out of device memory for STQ prefill scratch";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(stq_base_);
    for (int i = 0; i < 2; ++i) {
        stq_blob_[i] = base + sp.blob[i];
        stq_dq_gu_[i] = reinterpret_cast<uint16_t*>(base + sp.dq_gu[i]);
        stq_dq_dn_[i] = reinterpret_cast<uint16_t*>(base + sp.dq_dn[i]);
    }
    stq_x_f16_ = reinterpret_cast<uint16_t*>(base + sp.x_f16);
    stq_xq1_ = reinterpret_cast<uint16_t*>(base + sp.xq1);
    stq_xq2_ = reinterpret_cast<uint16_t*>(base + sp.xq2);
    stq_gu_ = reinterpret_cast<float*>(base + sp.gu);
    stq_out_ = reinterpret_cast<float*>(base + sp.out);
    stq_tok_ = reinterpret_cast<int32_t*>(base + sp.tok);
    stq_pair_ = reinterpret_cast<int32_t*>(base + sp.pair);
    stq_ident_ = reinterpret_cast<int32_t*>(base + sp.ident);
    stq_fused_scr_ = base + sp.fused_scr;
    stq_fused_plan_ = base + sp.fused_plan;
    stq_v8_plan_ = reinterpret_cast<uint32_t*>(base + sp.v8_plan);
    stq_v8_max_rows_ = sp.v8_max_rows;
    if (sp.v8_plan_words > stq_v8_plan_words_) {
        if (stq_v8_plan_h_) {
            cudaFreeHost(stq_v8_plan_h_);
            stq_v8_plan_h_ = nullptr;
            stq_v8_plan_words_ = 0;
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&stq_v8_plan_h_), sp.v8_plan_words * sizeof(uint32_t),
                          cudaHostAllocDefault) != cudaSuccess) {
            release_stq_buffers();
            err = "xing41 stq prompt: failed allocating pinned v8 batch plan";
            return false;
        }
        stq_v8_plan_words_ = sp.v8_plan_words;
    }
    stq_peer_acc_ = sp.has_peer_acc ? reinterpret_cast<float*>(base + sp.peer_acc) : nullptr;

    std::vector<int32_t> ident((size_t) sp.chunk_rows);
    for (int i = 0; i < sp.chunk_rows; ++i) ident[(size_t) i] = i;
    if (cudaMemcpyAsync(stq_ident_, ident.data(), ident.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        release_stq_buffers();
        err = "xing41 stq prompt: failed initializing identity map";
        return false;
    }
    stq_bytes_ = sp.total;
    stq_cap_ = tokens;
    return true;
}

StqPeerPrefill* PromptMoe::stq_peer_for(int tl, std::string& err) {
    core::ExpertTier* tier = m_.tier(card_);
    if (!tier) return nullptr;
    core::PeerExperts* pe = tier->peer_for(tl);
    if (!pe) return nullptr;
    const int pdev = pe->device();
    auto it = stq_peers_.find(pdev);
    if (it != stq_peers_.end()) return it->second.get();

    auto sp = std::make_unique<StqPeerPrefill>();
    StqPeerPrefill::Dims d;
    d.main_device = m_.card_device(card_);
    d.peer_device = pdev;
    d.n_embd = m_.geo().n_embd;
    d.n_ff = m_.geo().n_ff_exp;
    d.max_tokens = max_chunk_;
    d.max_rows = (int64_t) max_chunk_ * m_.geo().n_used;
    d.max_blob_bytes = max_stq_blob_bytes(m_, card_);
    d.peer_reserve_bytes = 256ull << 20;
    std::string perr;
    if (!sp->open(d, perr)) {
        basalt::log::info("basalt xing41", "STQ peer prefill unavailable on CUDA%d (%s); running on main GPU", pdev,
                          perr.c_str());
        stq_peers_.emplace(pdev, nullptr);
        return nullptr;
    }
    (void) err;
    StqPeerPrefill* raw = sp.get();
    stq_peers_.emplace(pdev, std::move(sp));
    return raw;
}

bool PromptMoe::routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out,
                           std::string& err) {
    const Geometry& g = m_.geo();
    const int E = g.n_embd;
    const int F = g.n_ff_exp;
    const int K = g.n_used;
    const int NE = g.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier(card_);
    const int tl = m_.tier_layer(il);

    for (int p = 0; p < T * K; ++p) {
        if (ids[p] >= NE) {
            err = "xing41 stq prompt: router returned out-of-range expert " + std::to_string(ids[p]);
            return false;
        }
    }

    cudaEventSynchronize(host_done_);
    group_pairs(T, ids);

    struct ActiveExp {
        int e = 0;
        int32_t cnt = 0;
        int64_t row_off = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout Lb{};
        core::ExpertTier::Source src{};
    };

    StqPeerPrefill* sp = (T >= 64) ? stq_peer_for(tl, err) : nullptr;
    std::vector<ActiveExp> main_list, peer_list, ram_list;
    main_list.reserve((size_t) NE);
    int64_t main_rows = 0, peer_rows = 0;
    for (int e = 0; e < NE; ++e) {
        const int32_t cnt = start_[(size_t) e + 1] - start_[(size_t) e];
        if (cnt <= 0) continue;
        ActiveExp ae;
        ae.e = e;
        ae.cnt = cnt;
        ae.Lb = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), E, F);
        ae.ebytes = el.blob_size(e);
        ae.src = tier->locate(tl, e);
        if (sp && ae.src.peer) {
            peer_list.push_back(ae);
            peer_rows += cnt;
        } else if (sp && !ae.src.dev && ae.src.pinned) {
            ram_list.push_back(ae);
        } else {
            main_list.push_back(ae);
            main_rows += cnt;
        }
    }
    if (sp && !ram_list.empty()) {
        std::sort(ram_list.begin(), ram_list.end(), [](const ActiveExp& a, const ActiveExp& b) { return a.cnt > b.cnt; });
        for (const ActiveExp& ae : ram_list) {
            if (peer_rows < main_rows) {
                peer_list.push_back(ae);
                peer_rows += ae.cnt;
            } else {
                main_list.push_back(ae);
                main_rows += ae.cnt;
            }
        }
    }

    if (!ensure_stq_buffers(T, !peer_list.empty(), err)) return false;
    if (cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
        err = "xing41 stq prompt: cublasSetStream failed";
        return false;
    }

    if (!main_list.empty() || !peer_list.empty()) {
        f32_to_f16(x, stq_x_f16_, (int64_t) T * (int64_t) E, stream_);
    }

    // Partition main-GPU experts into Phase 1 (VRAM-resident small experts batched via exl3_expert_grouped_v8)
    // and Phase 2 (staged small experts + large experts via pipelined FP16 dequant & cuBLAS GEMM).
    std::vector<ActiveExp> res_small, other;
    res_small.reserve(main_list.size());
    other.reserve(main_list.size());
    for (const ActiveExp& ae : main_list) {
        if (ae.src.dev && ae.cnt <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows) {
            res_small.push_back(ae);
        } else {
            other.push_back(ae);
        }
    }

    // Pack Phase-1 (res_small) rows contiguously first, followed by Phase-2 (other) rows.
    int64_t at = 0;
    for (ActiveExp& ae : res_small) {
        ae.row_off = at;
        for (int32_t i = start_[(size_t) ae.e]; i < start_[(size_t) ae.e + 1]; ++i) {
            const int32_t p = pairs_[(size_t) i];
            tok_pin_[at] = p / K;
            pair_pin_[at] = p;
            ++at;
        }
    }
    for (ActiveExp& ae : other) {
        ae.row_off = at;
        for (int32_t i = start_[(size_t) ae.e]; i < start_[(size_t) ae.e + 1]; ++i) {
            const int32_t p = pairs_[(size_t) i];
            tok_pin_[at] = p / K;
            pair_pin_[at] = p;
            ++at;
        }
    }
    if (at > 0) {
        if (cudaMemcpyAsync(stq_tok_, tok_pin_, (size_t) at * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess ||
            cudaMemcpyAsync(stq_pair_, pair_pin_, (size_t) at * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess) {
            err = "xing41 stq prompt: routing row upload failed";
            return false;
        }
    }

    // Launch StqPeerPrefill asynchronously if peer has experts.
    bool peer_launched = false;
    struct PeerJoinGuard {
        StqPeerPrefill* sp = nullptr;
        bool* launched = nullptr;
        cudaStream_t st = nullptr;
        ~PeerJoinGuard() {
            if (sp && launched && *launched) {
                std::string ign;
                sp->join(st, ign);
                *launched = false;
            }
        }
    } pguard{sp, &peer_launched, stream_};

    if (sp && !peer_list.empty()) {
        peer_tok_flat_.clear();
        peer_pair_flat_.clear();
        peer_tok_flat_.reserve((size_t) peer_rows);
        peer_pair_flat_.reserve((size_t) peer_rows);
        std::vector<StqPeerPrefill::Expert> pex;
        pex.reserve(peer_list.size());
        for (const ActiveExp& ae : peer_list) {
            const size_t off = peer_tok_flat_.size();
            for (int32_t i = start_[(size_t) ae.e]; i < start_[(size_t) ae.e + 1]; ++i) {
                const int32_t p = pairs_[(size_t) i];
                peer_tok_flat_.push_back(p / K);
                peer_pair_flat_.push_back(p);
            }
            StqPeerPrefill::Expert x1;
            x1.on_peer = ae.src.peer != nullptr;
            x1.blob = x1.on_peer ? ae.src.peer : ae.src.pinned;
            x1.L = ae.Lb;
            x1.ebytes = ae.ebytes;
            x1.tok = peer_tok_flat_.data() + off;
            x1.pair = peer_pair_flat_.data() + off;
            x1.n = ae.cnt;
            pex.push_back(x1);
        }
        if (!sp->run(x, stq_x_f16_, w, (int64_t) T * (int64_t) K, T, pex, stq_peer_acc_, stream_, err)) return false;
        peer_launched = true;
    }

    // Phase 1: batch all VRAM-resident small experts (cnt <= kStqFusedRows) into chunked exl3_expert_grouped_v8
    // launches reusing `stq_gu_` as zero-extra-VRAM scratch (strictly ordered on `stream_` before Phase 2).
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(E, F);
        size_t plan_off = 0;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && batch_rows + res_small[b1].cnt <= stq_v8_max_rows_) {
                batch_rows += res_small[b1].cnt;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            const int64_t batch_pos = res_small[b0].row_off;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            for (int gg = 0; gg < ng; ++gg) {
                const ActiveExp& ae = res_small[b0 + (size_t) gg];
                ptr[(size_t) gg] = reinterpret_cast<unsigned long long>(ae.src.dev);
                gstart[(size_t) gg] = row_cur;
                row_cur += ae.cnt;
                vec_off[(size_t) gg] = (uint32_t) (ae.Lb.bytes - vec_bytes);
                dn_off[(size_t) gg] = (uint32_t) ae.Lb.down_off;
            }
            gstart[(size_t) ng] = row_cur;

            constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
            kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= kMaxRateBuckets) {
                        err = "xing41 stq prompt: too many distinct STQ gate/up rates in Phase-1 batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].Lb.gu_type;
                    const int off = gpos;
                    for (int gg = g0; gg < ng; ++gg) {
                        if (!gdone[(size_t) gg] && res_small[b0 + (size_t) gg].Lb.gu_type == t) {
                            gdone[(size_t) gg] = 1;
                            gu_idx[(size_t) gpos++] = gg;
                        }
                    }
                    gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].Lb.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= kMaxRateBuckets) {
                        err = "xing41 stq prompt: too many distinct STQ down rates in Phase-1 batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].Lb.d_type;
                    const int off = dpos;
                    for (int gg = g0; gg < ng; ++gg) {
                        if (!ddone[(size_t) gg] && res_small[b0 + (size_t) gg].Lb.d_type == t) {
                            ddone[(size_t) gg] = 1;
                            d_idx[(size_t) dpos++] = gg;
                        }
                    }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            const size_t off_start = 2 * (size_t) ng;
            const size_t off_ng = off_start + (size_t) ng + 1;
            const size_t off_vec = off_ng + 1;
            const size_t off_dn = off_vec + (size_t) ng;
            const size_t off_gui = off_dn + (size_t) ng;
            const size_t off_di = off_gui + (size_t) ng;
            const size_t total_words = off_di + (size_t) ng;
            if (plan_off + total_words > stq_v8_plan_words_) {
                err = "xing41 stq prompt: Phase-1 v8 plan buffer overflow";
                return false;
            }
            uint32_t* const hp = stq_v8_plan_h_ + plan_off;
            uint32_t* const dp = stq_v8_plan_ + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
            hp[off_ng] = (uint32_t) ng;
            std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
            std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
            if (cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                err = "xing41 stq prompt: Phase-1 v8 plan upload failed";
                return false;
            }
            kernels::exl3_expert_grouped_v8(E, F, reinterpret_cast<const unsigned long long*>(dp),
                                            reinterpret_cast<const int32_t*>(dp + off_start),
                                            reinterpret_cast<const int32_t*>(dp + off_ng), stq_ident_,
                                            stq_tok_ + batch_pos, dp + off_vec, dp + off_dn,
                                            reinterpret_cast<const int32_t*>(dp + off_gui), gu_b, n_gu,
                                            reinterpret_cast<const int32_t*>(dp + off_di), d_b, n_d, batch_rows, x,
                                            stq_gu_, stq_out_, stream_);
            kernels::accum_weighted_rows(out, stq_out_, stq_tok_ + batch_pos, w, stq_pair_ + batch_pos,
                                         (int) batch_rows, E, stream_);
            plan_off = (plan_off + total_words + 1) & ~size_t(1);
            b0 = b1;
        }
    }

    // Phase 2: non-resident small experts (staged fused) and all large experts (double-buffered FP16 dequant + GEMM).
    const float one = 1.0f, zero = 0.0f;
    for (const ActiveExp& ae : other) {
        const void* blob_dev = ae.src.dev;
        int bslot = -1;
        if (!blob_dev) {
            bslot = (int) (stq_blob_seq_++ & 1);
            cudaStreamWaitEvent(copy_, stq_blob_free_[bslot], 0);
            cudaError_t ce = cudaSuccess;
            if (ae.src.pinned) {
                ce = cudaMemcpyAsync(stq_blob_[bslot], ae.src.pinned, (size_t) ae.ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (const uint8_t* hb = tier->host_blob(tl, ae.e)) {
                ce = cudaMemcpyAsync(stq_blob_[bslot], hb, (size_t) ae.ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (ae.src.peer) {
                ce = cudaMemcpyPeerAsync(stq_blob_[bslot], m_.card_device(card_), ae.src.peer,
                                         tier->peer_for(tl)->device(), (size_t) ae.ebytes, copy_);
            } else {
                if (!ensure_file_bounce((size_t) ae.ebytes, err)) return false;
                if (cudaStreamSynchronize(copy_) != cudaSuccess ||
                    !platform::pread_all(m_.read_fd(), file_bounce_, (size_t) ae.ebytes,
                                         m_.pack().experts_range.offset + el.blob_offset(ae.e))) {
                    err = "xing41 stq prompt: failed reading cold expert " + std::to_string(ae.e) + " of layer " +
                          std::to_string(il);
                    return false;
                }
                ce = cudaMemcpyAsync(stq_blob_[bslot], file_bounce_, (size_t) ae.ebytes, cudaMemcpyHostToDevice, copy_);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(copy_);
            }
            if (ce != cudaSuccess) {
                err = std::string("xing41 stq prompt: staging expert failed: ") + cudaGetErrorString(ce);
                return false;
            }
            cudaEventRecord(stq_blob_ready_[bslot], copy_);
            blob_dev = stq_blob_[bslot];
        }

        if (ae.cnt <= kStqFusedRows) {
            if (bslot >= 0) cudaStreamWaitEvent(stream_, stq_blob_ready_[bslot], 0);
            const int fslot = (int) (stq_fused_seq_++ & 1);
            StqFusedPlan hp{};
            hp.ptr = reinterpret_cast<unsigned long long>(blob_dev);
            hp.start[0] = 0;
            hp.start[1] = ae.cnt;
            hp.ng = 1;
            StqFusedPlan* dp = static_cast<StqFusedPlan*>(stq_fused_plan_) + fslot;
            put_words(&hp, dp, (int) (sizeof(StqFusedPlan) / 4), stream_);
            kernels::exl3_expert_grouped(ae.Lb, &dp->ptr, dp->start, &dp->ng, stq_ident_, stq_tok_ + ae.row_off, 1,
                                         ae.cnt, x, stq_fused_scr_, stq_out_, stream_, 1);
            kernels::accum_weighted_rows(out, stq_out_, stq_tok_ + ae.row_off, w, stq_pair_ + ae.row_off, ae.cnt, E,
                                         stream_);
            if (bslot >= 0) cudaEventRecord(stq_blob_free_[bslot], stream_);
        } else {
            const int dslot = (int) (stq_dq_seq_++ & 1);
            if (bslot >= 0) cudaStreamWaitEvent(stq_dq_stream_, stq_blob_ready_[bslot], 0);
            cudaStreamWaitEvent(stq_dq_stream_, stq_dq_free_[dslot], 0);
            kernels::exl3_dequant_gu_f16(ae.Lb, blob_dev, stq_dq_gu_[dslot], stq_dq_stream_);
            kernels::exl3_dequant_down_f16(ae.Lb, blob_dev, stq_dq_dn_[dslot], stq_dq_stream_);
            cudaEventRecord(stq_dq_done_[dslot], stq_dq_stream_);
            if (bslot >= 0) cudaEventRecord(stq_blob_free_[bslot], stq_dq_stream_);
            cudaStreamWaitEvent(stream_, stq_dq_done_[dslot], 0);
            for (int32_t r0 = 0; r0 < ae.cnt; r0 += kStqChunkRows) {
                const int nc = std::min<int>(kStqChunkRows, ae.cnt - r0);
                gather_f16(stq_x_f16_, stq_tok_ + ae.row_off + r0, stq_xq1_, nc, E, stream_);
                if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * F, nc, E, &one, stq_dq_gu_[dslot], CUDA_R_16F,
                                 E, stq_xq1_, CUDA_R_16F, E, &zero, stq_gu_, CUDA_R_32F, 2 * F, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    err = "xing41 stq prompt: cuBLAS gate/up GEMM failed";
                    return false;
                }
                swiglu_interleaved_f16(stq_gu_, stq_xq2_, nc, F, stream_);
                if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, E, nc, F, &one, stq_dq_dn_[dslot], CUDA_R_16F, F,
                                 stq_xq2_, CUDA_R_16F, F, &zero, stq_out_, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    err = "xing41 stq prompt: cuBLAS down GEMM failed";
                    return false;
                }
                kernels::accum_weighted_rows(out, stq_out_, stq_tok_ + ae.row_off + r0, w, stq_pair_ + ae.row_off + r0,
                                             nc, E, stream_);
            }
            cudaEventRecord(stq_dq_free_[dslot], stream_);
        }
    }

    if (peer_launched) {
        peer_launched = false;
        if (!sp->join(stream_, err)) return false;
        kernels::add_inplace(out, stq_peer_acc_, (int64_t) T * (int64_t) E, stream_);
    }

    cudaEventRecord(host_done_, stream_);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("xing41 stq prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace basalt::models::xing41
