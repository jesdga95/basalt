// src/core/peer_experts_run.cpp - peer experts: planning, launching and the fetched-expert path.
#include "peer_experts_internal.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include "basalt/log.hpp"

namespace basalt::core {

namespace {

bool is_exl3_family(int t) {
    return basalt::kernels::cpu::exl3_supported(t) || basalt::kernels::cpu::stq_pair_supported(t) ||
           basalt::kernels::cpu::fitq_supported(t);
}

/// Whether the current device runs the tile products for L: the tiles are built for Blackwell (an Ada peer keeps q8_1).
bool tile_layer(const basalt::kernels::NativeExpertLayout& L) {
    if (L.gu_type == 40) return false;   // NVFP4 tile products stall in the peer context at batch shapes; the grouped path serves them
    if (!basalt::kernels::moe::tile_layout_ok(L)) return false;
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           major >= 12;
}

/// A layer's experts for the plan block `dm` (device): the tile products on rows in `xh`, h in `scratch`, rows into `out`.
void tile_experts(const basalt::kernels::NativeExpertLayout& L, int n_expert, const Meta& dm, int pairs, const void* xh,
                  void* scratch, float* out, cudaStream_t s) {
    namespace moe = basalt::kernels::moe;
    const moe::TilePlan p{dm.ptr, dm.start, dm.count, dm.dst, dm.tok, pairs};
    moe::gate_up_layout(L, n_expert, p, static_cast<const uint16_t*>(xh), static_cast<uint16_t*>(scratch), s);
    moe::down_layout(L, n_expert, p, static_cast<const uint16_t*>(scratch), out, s);
}

}  // namespace

bool PeerExperts::plan(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, int& groups,
                       int& rows, std::string& err) {
    row_of_.clear();
    plan_experts_.clear();
    groups = rows = 0;
    const int64_t n = n_tok * k;
    if (n < 0 || n > g_cap) { err = "peer experts: window too large"; return false; }
    const Meta m(h_meta_, n);
    bool ok = true;
    // Group the peer entries in linear time: stamp each distinct expert in routing order,
    // count its entries, prefix-sum the counts into group starts, then scatter. Output is
    // the same as rescanning for each expert: groups in first-occurrence order, entries
    // within a group in pair order.
    if (kind && n > 0) {
        if ((int64_t) grp_of_.size() != n_expert_ || (int64_t) slot_of_.size() != n_expert_) {
            grp_of_.assign((size_t) n_expert_, -1);
            grp_stamp_.assign((size_t) n_expert_, 0);
            slot_of_.assign((size_t) n_expert_, -1);
            slot_stamp_.assign((size_t) n_expert_, 0);
            grp_cur_ = 0;
        }
        if (grp_cur_ == std::numeric_limits<int32_t>::max()) {
            std::fill(grp_stamp_.begin(), grp_stamp_.end(), 0);
            std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0);
            grp_cur_ = 0;
        }
        const int32_t cur = ++grp_cur_;
        grp_counts_.clear();
        for (int64_t i = 0; i < n; ++i) {
            if (kind[i] != 2) continue;
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert_) {
                err = "peer experts: an entry was planned for the peer with an out-of-range expert id";
                ok = false;
                groups = rows = 0;
                row_of_.clear();
                plan_experts_.clear();
                break;
            }
            int32_t g = grp_stamp_[(size_t) e] == cur ? grp_of_[(size_t) e] : -1;
            if (g < 0) {
                const int32_t slot = res_[(size_t) (layer * n_expert_ + e)];
                if (slot < 0) {
                    err = "peer experts: an entry was planned for the peer but is not resident";
                    ok = false;
                    groups = rows = 0;
                    row_of_.clear();
                    plan_experts_.clear();
                    break;
                }
                grp_stamp_[(size_t) e] = cur;
                g = (int32_t) grp_counts_.size();
                grp_of_[(size_t) e] = g;
                grp_counts_.push_back(0);
                m.ptr[g] = (unsigned long long) cache_.device_slot(slot);
                plan_experts_.push_back(e);
            }
            ++grp_counts_[(size_t) g];
        }
        if (ok) {
            groups = (int) grp_counts_.size();
            int run = 0;
            for (int g = 0; g < groups; ++g) {
                m.start[g] = run;
                run += grp_counts_[(size_t) g];
            }
            rows = run;
            row_of_.assign((size_t) rows, -1);
            for (int g = 0; g < groups; ++g) grp_counts_[(size_t) g] = m.start[g];  // counts spent; reuse as cursors
            for (int64_t i = 0; i < n; ++i) {
                if (kind[i] != 2) continue;
                const int32_t g = grp_of_[(size_t) ids[i]];
                const int r = grp_counts_[(size_t) g]++;
                m.dst[r] = r;
                m.tok[r] = (int32_t) (i / k);
                m.out_row[r] = (int32_t) i;
                row_of_[(size_t) r] = (int32_t) i;
            }
        }
    }
    m.start[groups] = rows;
    m.count[0] = groups;
    m.count[1] = rows;
    m.count[2] = 0;
    experts_ += groups;
    entries_ += rows;
    return ok;
}

bool PeerExperts::launch_stq_v8(int64_t layer, int64_t cap, void* h_meta, const void* meta_map, void* d_meta,
                                const std::vector<int32_t>& experts, int groups, int rows, cudaStream_t s,
                                std::string& err, float* out_override, bool scatter) {
    if (groups <= 0 || rows <= 0) return true;
    if (armed_L_.gelu) {
        err = "peer experts: STQ/EXL3 peer dispatch does not support GELU";
        return false;
    }
    if (groups > cap || (int) experts.size() != groups) {
        err = "peer experts: STQ group count mismatch";
        return false;
    }
    const Meta hm(h_meta, cap), dm(d_meta, cap);
    const bool has_layer_types = layer >= 0 && (size_t) layer < stq_gu_types_.size() && !stq_gu_types_[(size_t) layer].empty();
    const bool is_fitq = basalt::kernels::cpu::fitq_supported(armed_L_.gu_type) ||
                         (has_layer_types && !experts.empty() && experts[0] >= 0 &&
                          (size_t) experts[0] < stq_gu_types_[(size_t) layer].size() &&
                          basalt::kernels::cpu::fitq_supported(stq_gu_types_[(size_t) layer][(size_t) experts[0]]));
    if (is_fitq) {
        const size_t tail_bytes = basalt::kernels::cpu::fitq_expert_tail_bytes(n_embd_, n_ff_);
        int gu_t_of[kMetaMax], d_t_of[kMetaMax];
        size_t up_off_of[kMetaMax];
        for (int g = 0; g < groups; ++g) {
            int gt = armed_L_.gu_type, dt = armed_L_.d_type;
            if (has_layer_types) {
                const int32_t e = experts[(size_t) g];
                if (e < 0 || (size_t) e >= stq_gu_types_[(size_t) layer].size() ||
                    (size_t) e >= stq_d_types_[(size_t) layer].size()) {
                    err = "peer experts: FITQ expert id out of range";
                    return false;
                }
                gt = stq_gu_types_[(size_t) layer][(size_t) e];
                dt = stq_d_types_[(size_t) layer][(size_t) e];
            }
            if (!basalt::kernels::fitq_expert_supported(gt, dt, n_embd_, n_ff_)) {
                err = "peer experts: unsupported FITQ expert type";
                return false;
            }
            const basalt::kernels::NativeExpertLayout lb = basalt::kernels::fitq_expert_layout(gt, dt, n_embd_, n_ff_);
            hm.vec_off[g] = (uint32_t) (lb.bytes - tail_bytes);
            hm.dn_off[g] = (uint32_t) lb.down_off;
            gu_t_of[g] = gt;
            d_t_of[g] = dt;
            up_off_of[g] = lb.up_off;
        }
        constexpr int kMaxFitqBuckets = basalt::kernels::cpu::kFitqCodeCount;
        basalt::kernels::FitqRateBucket gu_b[kMaxFitqBuckets], d_b[kMaxFitqBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        uint8_t gdone[kMetaMax], ddone[kMetaMax];
        std::fill_n(gdone, groups, (uint8_t) 0);
        std::fill_n(ddone, groups, (uint8_t) 0);
        for (int g0 = 0; g0 < groups; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxFitqBuckets) {
                    err = "peer experts: too many distinct FITQ gate/up rates";
                    return false;
                }
                const int t = gu_t_of[g0], off = gpos;
                for (int g = g0; g < groups; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) {
                        gdone[g] = 1;
                        hm.gu_idx[gpos++] = g;
                    }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxFitqBuckets) {
                    err = "peer experts: too many distinct FITQ down rates";
                    return false;
                }
                const int t = d_t_of[g0], off = dpos;
                for (int g = g0; g < groups; ++g)
                    if (!ddone[g] && d_t_of[g] == t) {
                        ddone[g] = 1;
                        hm.d_idx[dpos++] = g;
                    }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        if (meta_map != nullptr) {
            std::atomic_thread_fence(std::memory_order_release);
            basalt::kernels::quantize_q8_1_rows_copy(nullptr, 0, n_embd_, nullptr, meta_map, d_meta, dm.full_words, s, lead_fm_);
        } else if (!ck(cudaMemcpyAsync(d_meta, h_meta, dm.full_words * sizeof(uint32_t), cudaMemcpyHostToDevice, s), "fitq plan", err)) {
            return false;
        }
        basalt::kernels::fitq_expert_grouped_v8(n_embd_, n_ff_, dm.ptr, dm.start, dm.count, dm.dst, dm.tok,
                                                dm.vec_off, dm.dn_off, dm.gu_idx, gu_b, n_gu, dm.d_idx, d_b, n_d,
                                                rows, d_x_, d_scratch_, d_out_, s, armed_L_.swiglu_limit,
                                                armed_L_.gate_softcap, armed_L_.up_softcap);
        if (!scatter) return true;
        if (out_override != nullptr) {
            try {
                basalt::kernels::scatter_rows_f32(d_out_, out_override, dm.out_row, rows, n_embd_, s);
            } catch (const std::exception& e) {
                err = std::string("peer experts: scatter: ") + e.what();
                return false;
            }
        } else if (float* dst = p2p_rows_ ? p2p_rows_ : rows_map_; dst != nullptr) {
            basalt::kernels::scatter_rows_f32(d_out_, dst, dm.out_row, rows, n_embd_, s, dm.count + 1);
            if (p2p_rows_ != nullptr && p2p_join_ != nullptr) {
                basalt::kernels::signal_word_if_nonzero(p2p_join_, (const uint32_t*) (dm.count + 2), s);
            }
        }
        return true;
    }
    const size_t vec_bytes = basalt::kernels::cpu::exl3_vec_bytes(n_embd_, n_ff_);
    int gu_t_of[kMetaMax], d_t_of[kMetaMax];
    size_t up_off_of[kMetaMax];
    for (int g = 0; g < groups; ++g) {
        int gt = armed_L_.gu_type;
        int dt = armed_L_.d_type;
        if (has_layer_types) {
            const int32_t e = experts[(size_t) g];
            if (e < 0 || (size_t) e >= stq_gu_types_[(size_t) layer].size() ||
                (size_t) e >= stq_d_types_[(size_t) layer].size()) {
                err = "peer experts: STQ expert id out of range";
                return false;
            }
            gt = stq_gu_types_[(size_t) layer][(size_t) e];
            dt = stq_d_types_[(size_t) layer][(size_t) e];
        }
        if (!basalt::kernels::exl3_expert_supported(gt, dt, n_embd_, n_ff_)) {
            err = "peer experts: unsupported STQ/EXL3 expert type";
            return false;
        }
        const basalt::kernels::NativeExpertLayout lb = basalt::kernels::exl3_expert_layout(gt, dt, n_embd_, n_ff_);
        hm.vec_off[g] = (uint32_t) (lb.bytes - vec_bytes);
        hm.dn_off[g] = (uint32_t) lb.down_off;
        gu_t_of[g] = gt;
        d_t_of[g] = dt;
        up_off_of[g] = lb.up_off;
    }
    constexpr int kMaxRateBuckets = basalt::kernels::cpu::kExl3MaxRateBuckets;
    basalt::kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
    uint8_t gdone[kMetaMax], ddone[kMetaMax];
    std::fill_n(gdone, groups, (uint8_t) 0);
    std::fill_n(ddone, groups, (uint8_t) 0);
    for (int g0 = 0; g0 < groups; ++g0) {
        if (!gdone[g0]) {
            if (n_gu >= kMaxRateBuckets) {
                err = "peer experts: too many distinct STQ gate/up rates";
                return false;
            }
            const int t = gu_t_of[g0];
            const int off = gpos;
            for (int g = g0; g < groups; ++g)
                if (!gdone[g] && gu_t_of[g] == t) {
                    gdone[g] = 1;
                    hm.gu_idx[gpos++] = g;
                }
            gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
        }
        if (!ddone[g0]) {
            if (n_d >= kMaxRateBuckets) {
                err = "peer experts: too many distinct STQ down rates";
                return false;
            }
            const int t = d_t_of[g0];
            const int off = dpos;
            for (int g = g0; g < groups; ++g)
                if (!ddone[g] && d_t_of[g] == t) {
                    ddone[g] = 1;
                    hm.d_idx[dpos++] = g;
                }
            d_b[n_d++] = {t, off, dpos - off, 0};
        }
    }
    if (meta_map != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        basalt::kernels::quantize_q8_1_rows_copy(nullptr, 0, n_embd_, nullptr, meta_map, d_meta, dm.full_words, s, lead_fm_);
    } else if (!ck(cudaMemcpyAsync(d_meta, h_meta, dm.full_words * sizeof(uint32_t), cudaMemcpyHostToDevice, s), "stq plan", err)) {
        return false;
    }
    basalt::kernels::exl3_expert_grouped_v8(n_embd_, n_ff_, dm.ptr, dm.start, dm.count, dm.dst, dm.tok,
                                            dm.vec_off, dm.dn_off, dm.gu_idx, gu_b, n_gu, dm.d_idx, d_b, n_d,
                                            rows, d_x_, d_scratch_, d_out_, s, armed_L_.swiglu_limit,
                                            armed_L_.gate_softcap, armed_L_.up_softcap);
    if (!scatter) return true;
    if (out_override != nullptr) {
        try {
            basalt::kernels::scatter_rows_f32(d_out_, out_override, dm.out_row, rows, n_embd_, s);
        } catch (const std::exception& e) {
            err = std::string("peer experts: scatter: ") + e.what();
            return false;
        }
    } else if (float* dst = p2p_rows_ ? p2p_rows_ : rows_map_; dst != nullptr) {
        basalt::kernels::scatter_rows_f32(d_out_, dst, dm.out_row, rows, n_embd_, s, dm.count + 1);
        if (p2p_rows_ != nullptr && p2p_join_ != nullptr) {
            basalt::kernels::signal_word_if_nonzero(p2p_join_, (const uint32_t*) (dm.count + 2), s);
        }
    }
    return true;
}

namespace {

/// Whether two layouts run the same grouped kernels.
bool same_kernels(const basalt::kernels::NativeExpertLayout& a, const basalt::kernels::NativeExpertLayout& b) {
    return a.gu_type == b.gu_type && a.up_type == b.up_type && a.d_type == b.d_type && a.n_embd == b.n_embd &&
           a.n_ff == b.n_ff && (a.swiglu_limit > 0.0f) == (b.swiglu_limit > 0.0f) &&
           (a.gate_softcap > 0.0f) == (b.gate_softcap > 0.0f) && a.gelu == b.gelu && (a.relu2_cap > 0.0f) == (b.relu2_cap > 0.0f);
}

}  // namespace

bool PeerExperts::preload_kernels(std::string& err) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    if ((int64_t) lay.fmt.size() < n_layers_) {
        err = "peer experts: the expert layout has fewer layer formats than the peer was opened with";
        return false;
    }
    On on(device_);
    const cudaStream_t s = stream_;
    std::vector<kernels::NativeExpertLayout> preloaded;
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        const auto& f = lay.fmt[(size_t) layer];
        auto L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.swiglu_limit, f.up_type);
        L.gate_softcap = f.gate_softcap;
        L.up_softcap = f.up_softcap;
        L.gelu = f.gelu;
        if (f.relu2_cap > 0.f) basalt::kernels::native_expert_gateless(L, f.relu2_cap);
        if (is_exl3_family(f.gu_type)) continue;   // the v8 launcher loads its own images on its first launch; native_expert_grouped would warm the non-v8 ones
        bool seen = false;
        for (const auto& o : preloaded) seen = seen || same_kernels(o, L);
        if (seen) continue;
        // the empty plan the warmups run over: the count word is 0, so no entries run, but the first launch of
        // these kernels on this device must not wait for a graph to be running beside it
        int32_t* none = nullptr;
        if (!ck(cudaMalloc(&none, 256), "preload plan", err)) return false;
        if (!ck(cudaMemsetAsync(none, 0, 256, s), "preload plan", err)) { cudaFree(none); return false; }
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);   // the plain images: the peer launches run plain
        if (tile_layer(L)) {
            basalt::kernels::PdlScope peer_plain(false);   // peer tile launches stay plain, whatever scope the caller runs in
            basalt::kernels::moe::rows_xh(L, d_x_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
            const basalt::kernels::moe::TilePlan w{(const unsigned long long*) none, none, none, none, none, 1};
            basalt::kernels::moe::warm_layout(L, (int) n_expert_, w, (uint16_t*) d_q8_, (uint16_t*) d_scratch_, d_out_, s);
        } else {
            basalt::kernels::quantize_q8_1_rows_copy(d_x_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, s, lead_fm_);
            basalt::kernels::quantize_q8_1_rows(d_x_, 1, n_embd_, d_q8_, s, lead_fm_);
            basalt::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 1, d_q8_,
                                                   d_scratch_, d_out_, s, 1);
            basalt::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 160, d_q8_,
                                                   d_scratch_, d_out_, s, 1);   // and the stream-wide images (160 = kStreamWide in iq_kernels.cu)
        }
        basalt::kernels::native_grouped_set_dependents(dep_prev);
        cudaFree(none);
        preloaded.push_back(L);
    }
    float* dst = rows_map_;
    if (!dst && h_out_ != nullptr) {
        float* dev_out = nullptr;
        if (!ck(cudaHostGetDevicePointer((void**) &dev_out, h_out_, 0), "preload scatter destination", err)) return false;
        dst = dev_out;
    }
    if (n_embd_ % 4 == 0) {
        if (dst == nullptr) dst = d_out_;   // the direct path has no host destination at open: warm the scatter on a self-copy
        int32_t* idx = nullptr;
        if (!ck(cudaMalloc(&idx, sizeof(int32_t)), "preload scatter", err)) return false;
        if (!ck(cudaMemsetAsync(idx, 0, sizeof(int32_t), s), "preload scatter", err)) { cudaFree(idx); return false; }
        basalt::kernels::scatter_rows_f32(d_out_, dst, idx, 1, n_embd_, s);
        cudaFree(idx);
    }
    return ck(cudaStreamSynchronize(s), "peer kernel preload", err);
}

bool PeerExperts::map_activations(const float* x, std::string& err) {
    if (x == x_host_) return true;
    void* device = nullptr;
    if (!ck(cudaHostGetDevicePointer(&device, const_cast<float*>(x), 0), "mapped activations", err)) return false;
    x_map_ = static_cast<const float*>(device);
    x_host_ = x;
    return true;
}

bool PeerExperts::arm(const kernels::NativeExpertLayout& L, const float* x, int64_t n_tok, int64_t k, int64_t grid_groups,
                      std::string& err) {
    if (armed_ && !raise(0, nullptr, nullptr, err)) return false;
    if (queued_ && !idle(err)) return false;   // the last share has read its plan and its scratch slots
    scratch_used_ = 0;
    scratch_off_ = 0;
    fetched_groups_ = fetched_rows_ = 0;
    const int64_t cap = n_tok * k;
    if (cap <= 0 || cap > g_cap) { err = "peer experts: window too large"; return false; }
    On on(device_);
    const cudaStream_t s = stream_;
    if (!map_activations(x, err)) return false;
    const bool stq = is_exl3_family(L.gu_type) || (L.gu_type <= 0 && has_stq_layers_);
    if (stq) {
        if (L.gelu) {
            err = "peer experts: STQ/EXL3 peer dispatch does not support GELU";
            return false;
        }
        if (!ensure_stq_scratch(err)) return false;
        armed_ = true;
        armed_stq_ = true;
        armed_tok_ = n_tok;
        armed_k_ = k;
        armed_L_ = L;
        queued_ = false;
        return true;
    }
    armed_stq_ = false;
    const Meta dm(d_meta_, cap);
    // a lazy module load of a kernel queued behind the word would wait for the card, and the card for the word: a
    // layout's kernels first run once over an empty plan (mapped words left 0)
    if (std::none_of(loaded_.begin(), loaded_.end(), [&](const kernels::NativeExpertLayout& o) { return same_kernels(o, L); })) {
        const int32_t* none = (const int32_t*) (go_map_ + 8);
        if (tile_layer(L)) {
            basalt::kernels::PdlScope peer_plain(false);   // peer tile launches stay plain, like the grouped ones below
            basalt::kernels::moe::rows_xh(L, x_map_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
            const basalt::kernels::moe::TilePlan w{dm.ptr, none, none, dm.dst, dm.tok, 1};
            basalt::kernels::moe::warm_layout(L, (int) n_expert_, w, (uint16_t*) d_q8_, (uint16_t*) d_scratch_, d_out_, s);
        } else {
            basalt::kernels::quantize_q8_1_rows_copy(x_map_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, s, lead_fm_);
            const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
            basalt::kernels::native_expert_grouped(L, dm.ptr, none, none, dm.dst, dm.tok, 1, 1, d_q8_, d_scratch_, d_out_, s, 1);
            basalt::kernels::native_grouped_set_dependents(dep_prev);
        }
        basalt::kernels::scatter_rows_f32(d_out_, p2p_rows_ ? p2p_rows_ : rows_map_, dm.out_row, 1, n_embd_, s, none);
        if (p2p_rows_ != nullptr && p2p_join_ != nullptr) {
            basalt::kernels::signal_word_if_nonzero(p2p_join_, (const uint32_t*) none, s);
        }
        loaded_.push_back(L);
    }
    // x (pinned, portable, mapped) and the plan are read where they are by the quantize launch, so the share never
    // waits behind a slot copy on the card's copy engines; the grouped kernels and the scatter read the counts
    basalt::kernels::wait_word(go_map_, ++go_seq_, s);
    if (tile_layer(L)) {
        basalt::kernels::PdlScope peer_plain(false);
        basalt::kernels::moe::rows_xh(L, x_map_, (int) n_tok, (uint16_t*) d_q8_, meta_map_, d_meta_, dm.base_words, s);
        tile_experts(L, (int) n_expert_, dm, (int) cap, d_q8_, d_scratch_, d_out_, s);
    } else {
        basalt::kernels::quantize_q8_1_rows_copy(x_map_, n_tok, n_embd_, d_q8_, meta_map_, d_meta_, dm.base_words, s, lead_fm_);
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);   // plain launches: dependents never complete on this stream while the graph runs
        const int64_t eff_groups = std::max(grid_groups, core::policy::peer_groups((int) n_tok, group_share_));
        basalt::kernels::native_expert_grouped(L, dm.ptr, dm.start, dm.count, dm.dst, dm.tok, cap, cap, d_q8_, d_scratch_,
                                               d_out_, s, std::min(cap, std::max<int64_t>(1, eff_groups)));
        basalt::kernels::native_grouped_set_dependents(dep_prev);
    }
    basalt::kernels::scatter_rows_f32(d_out_, p2p_rows_ ? p2p_rows_ : rows_map_, dm.out_row, cap, n_embd_, s,
                                      dm.count + 1);
    if (p2p_rows_ != nullptr && p2p_join_ != nullptr) {
        basalt::kernels::signal_word_if_nonzero(p2p_join_, (const uint32_t*) (dm.count + 2), s);
    }
    armed_ = queued_ = true;
    armed_tok_ = n_tok;
    armed_k_ = k;
    armed_L_ = L;
    return true;
}

bool PeerExperts::raise(int64_t layer, const int32_t* ids, const int32_t* kind, std::string& err, uint32_t signal_val) {
    if (!armed_) return true;
    int groups = 0, rows = 0;
    const int64_t cap = armed_tok_ * armed_k_;
    bool ok = plan(layer, ids, armed_tok_, armed_k_, kind, groups, rows, err);
    if (ok && scratch_used_ > 0) ok = plan_fetched(ids, cap, kind, err);
    if (ok && p2p_join_ != nullptr && signal_val != 0u) {
        const Meta hm(h_meta_, cap);
        if (fetched_rows_ > 0) {
            const Meta fm(h_fplan_, cap);
            hm.count[2] = 0;
            fm.count[2] = (int32_t) signal_val;
        } else {
            hm.count[2] = (int32_t) signal_val;
        }
    }
    armed_ = false;
    armed_layer_ = layer;
    launched_rows_ = rows;
    launched_direct_ = true;
    if (armed_stq_) {
        if (!ok) return false;
        if (groups == 0 && fetched_rows_ == 0) {
            if (p2p_join_ != nullptr && signal_val != 0u) {
                On on(device_);
                basalt::kernels::signal_flag(p2p_join_, signal_val, stream_);
                queued_ = true;
            }
            return true;
        }
        On on(device_);
        basalt::kernels::exl3_copy_rows(x_map_, d_x_, armed_tok_ * n_embd_, stream_);
        queued_ = true;
        if (groups > 0 && !launch_stq_v8(layer, armed_tok_ * armed_k_, h_meta_, meta_map_, d_meta_, plan_experts_, groups, rows, stream_, err))
            return false;
        return true;
    }
    std::atomic_ref<uint32_t>(*go_).store(go_seq_, std::memory_order_release);
    return ok;
}

bool PeerExperts::open_scratch(int n, uint64_t bytes, std::string& err) {
    On on(device_);
    const uint64_t stride = (bytes + 255) / 256 * 256;
    const bool ok = ck(cudaMalloc((void**) &scratch_base_, stride * (uint64_t) n), "scratch slots", err) &&
                    ck(cudaStreamCreateWithFlags(&fetch_, cudaStreamNonBlocking), "fetch stream", err) &&
                    ck(cudaEventCreateWithFlags(&fetch_ev_, cudaEventDisableTiming), "fetch event", err) &&
                    ck(cudaHostAlloc(&h_fplan_, kMetaBytes, cudaHostAllocPortable | cudaHostAllocMapped), "fetched plan staging", err) &&
                    ck(cudaHostGetDevicePointer(&fplan_map_, h_fplan_, 0), "mapped fetched plan", err) &&
                    ck(cudaMalloc(&d_fplan_, kMetaBytes), "fetched plan", err);
    if (!ok) return false;   // no slot to fetch into; close() frees what was taken
    scratch_bytes_ = stride;
    scratch_total_bytes_ = stride * (uint64_t) n;
    scratch_off_ = 0;
    // Flat packing fits more experts into the same buffer than the old stride-per-slot scheme; the metadata vectors
    // keep room for every fetch that can fit, capped so Meta::ptr[kMetaMax] never overflows.
    const int cap = std::min<int>((int) kMetaMax, std::max<int>(n, 2 * n));
    scratch_.assign((size_t) cap, -1);
    scratch_ptr_.assign((size_t) cap, nullptr);
    return true;
}

bool PeerExperts::scratch_fits(uint64_t bytes) const {
    const uint64_t aligned = (bytes + 255ull) & ~uint64_t(255u);
    return scratch_base_ != nullptr && scratch_used_ < (int) scratch_.size() &&
           aligned > 0 && scratch_off_ + aligned <= scratch_total_bytes_;
}

const uint8_t* PeerExperts::fetch(int64_t expert, const uint8_t* src, uint64_t bytes) {
    if (!scratch_fits(bytes)) return nullptr;
    const uint64_t aligned = (bytes + 255ull) & ~uint64_t(255u);
    uint8_t* dst = scratch_base_ + scratch_off_;
    On on(device_);
    cudaError_t status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, fetch_);
    if (status == cudaSuccess) {
        status = cudaEventRecord(fetch_ev_, fetch_);
        // Without a completion event the host source could be reused while the copy still reads it.
        if (status != cudaSuccess) (void) cudaStreamSynchronize(fetch_);
    }
    if (status != cudaSuccess) {
        (void) cudaGetLastError();
        static std::atomic_flag warned;
        if (!warned.test_and_set(std::memory_order_relaxed))
            basalt::log::warn("basalt", "peer expert fetch failed, keeping the expert on CPU: %s", cudaGetErrorString(status));
        return nullptr;
    }
    const int s = scratch_used_++;
    scratch_[(size_t) s] = expert;
    scratch_off_ += aligned;
    scratch_ptr_[(size_t) s] = dst;
    return dst;
}

bool PeerExperts::fetched(int64_t expert) const {
    for (int s = 0; s < scratch_used_; ++s)
        if (scratch_[(size_t) s] == expert) return true;
    return false;
}

bool PeerExperts::fetch_busy() const {
    return scratch_used_ > 0 && fetch_ev_ != nullptr && cudaEventQuery(fetch_ev_) == cudaErrorNotReady;
}

bool PeerExperts::plan_fetched(const int32_t* ids, int64_t n, const int32_t* kind, std::string& err) {
    const Meta m(h_fplan_, n);
    fplan_experts_.clear();
    int groups = 0, rows = 0;
    // Same linear grouping as plan(): stamp distinct fetched experts in routing order,
    // resolve each one's scratch slot through a per-call expert->slot map, count, prefix-sum,
    // scatter. Output matches the rescanning version (first matching scratch slot wins).
    if (kind && n > 0) {
        if ((int64_t) grp_of_.size() != n_expert_ || (int64_t) slot_of_.size() != n_expert_) {
            grp_of_.assign((size_t) n_expert_, -1);
            grp_stamp_.assign((size_t) n_expert_, 0);
            slot_of_.assign((size_t) n_expert_, -1);
            slot_stamp_.assign((size_t) n_expert_, 0);
            grp_cur_ = 0;
        }
        if (grp_cur_ == std::numeric_limits<int32_t>::max()) {
            std::fill(grp_stamp_.begin(), grp_stamp_.end(), 0);
            std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0);
            grp_cur_ = 0;
        }
        const int32_t cur = ++grp_cur_;
        for (int s = 0; s < scratch_used_; ++s) {
            const int64_t e64 = scratch_[(size_t) s];
            if (e64 < 0 || e64 >= n_expert_) continue;
            const int32_t e = (int32_t) e64;
            if (slot_stamp_[(size_t) e] == cur) continue;
            slot_stamp_[(size_t) e] = cur;
            slot_of_[(size_t) e] = s;
        }
        grp_counts_.clear();
        for (int64_t i = 0; i < n; ++i) {
            if (kind[i] != 3) continue;
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert_ || slot_stamp_[(size_t) e] != cur) {
                err = "peer experts: an entry was planned in a scratch slot that holds no such expert";
                fplan_experts_.clear();
                return false;
            }
            int32_t g = grp_stamp_[(size_t) e] == cur ? grp_of_[(size_t) e] : -1;
            if (g < 0) {
                grp_stamp_[(size_t) e] = cur;
                g = (int32_t) grp_counts_.size();
                grp_of_[(size_t) e] = g;
                grp_counts_.push_back(0);
                m.ptr[g] = (unsigned long long) scratch_ptr_[(size_t) slot_of_[(size_t) e]];
                fplan_experts_.push_back(e);
            }
            ++grp_counts_[(size_t) g];
        }
        groups = (int) grp_counts_.size();
        int run = 0;
        for (int g = 0; g < groups; ++g) {
            m.start[g] = run;
            run += grp_counts_[(size_t) g];
        }
        rows = run;
        for (int g = 0; g < groups; ++g) grp_counts_[(size_t) g] = m.start[g];  // counts spent; reuse as cursors
        for (int64_t i = 0; i < n; ++i) {
            if (kind[i] != 3) continue;
            const int32_t g = grp_of_[(size_t) ids[i]];
            const int r = grp_counts_[(size_t) g]++;
            m.dst[r] = r;
            m.tok[r] = (int32_t) (i / armed_k_);
            m.out_row[r] = (int32_t) i;
        }
    }
    m.start[groups] = rows;
    m.count[0] = groups;
    m.count[1] = rows;
    m.count[2] = 0;
    experts_ += groups;
    entries_ += rows;
    fetched_groups_ = groups;
    fetched_rows_ = rows;
    return true;
}

bool PeerExperts::run_fetched(std::string& err) {
    if (fetched_rows_ == 0) return true;
    On on(device_);
    const cudaStream_t s = stream_;
    if (!ck(cudaStreamWaitEvent(s, fetch_ev_, 0), "fetched experts", err)) return false;
    if (armed_stq_) {
        if (!launch_stq_v8(armed_layer_, armed_tok_ * armed_k_, h_fplan_, fplan_map_, d_fplan_,
                           fplan_experts_, fetched_groups_, fetched_rows_, s, err))
            return false;
    } else {
        const Meta dm(d_fplan_, armed_tok_ * armed_k_);
        // the plan alone (no rows to quantize: the share left its activations on the card), read where it is
        if (tile_layer(armed_L_)) {
            basalt::kernels::PdlScope peer_plain(false);
            basalt::kernels::moe::rows_xh(armed_L_, nullptr, 0, nullptr, fplan_map_, d_fplan_, dm.base_words, s);
            tile_experts(armed_L_, (int) n_expert_, dm, fetched_rows_, d_q8_, d_scratch_, d_out_, s);
        } else {
            basalt::kernels::quantize_q8_1_rows_copy(nullptr, 0, n_embd_, nullptr, fplan_map_, d_fplan_, dm.base_words, s, lead_fm_);
            const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
            basalt::kernels::native_expert_grouped(armed_L_, dm.ptr, dm.start, dm.count, dm.dst, dm.tok, fetched_groups_, fetched_rows_,
                                                   d_q8_, d_scratch_, d_out_, s, fetched_groups_);
            basalt::kernels::native_grouped_set_dependents(dep_prev);
        }
        basalt::kernels::scatter_rows_f32(d_out_, p2p_rows_ ? p2p_rows_ : rows_map_, dm.out_row, fetched_rows_, n_embd_,
                                          s, dm.count + 1);
        if (p2p_rows_ != nullptr && p2p_join_ != nullptr) {
            basalt::kernels::signal_word_if_nonzero(p2p_join_, (const uint32_t*) (dm.count + 2), s);
        }
    }
    launched_rows_ += fetched_rows_;
    queued_ = true;
    fetched_groups_ = fetched_rows_ = 0;
    return true;
}

bool PeerExperts::open_adapters(std::string& err) {
    if (h_ad_ != nullptr) return true;
    On on(device_);
    return ck(cudaHostAlloc((void**) &h_ad_, (size_t) (2 * kMetaMax) * sizeof(int32_t), cudaHostAllocPortable | cudaHostAllocMapped), "adapter rows", err) &&
           ck(cudaHostGetDevicePointer((void**) &m_ad_, h_ad_, 0), "mapped adapter rows", err);
}

// `finish` ends every share before the next is launched, so the mapped rows below are free to write
bool PeerExperts::add_adapters(const kernels::NativeExpertLayout& L, bool tile, void* plan, int64_t cap, const int32_t* ids, int64_t k, int rows,
                               std::string& err, bool stq_v8) {
    if (adapters_.tokens == nullptr) return true;
    if (m_ad_ == nullptr || rows > kMetaMax) { err = "peer experts: no room for the rows' adapters"; return false; }
    for (int r = 0; r < rows; ++r) {
        const int32_t i = row_of_[(size_t) r];
        h_ad_[r] = ids[i];
        h_ad_[kMetaMax + r] = adapters_.tokens[i / k];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::kernels::PdlScope plain(false);
    using kernels::adapter::Num;
    const Meta dm(plan, cap);
    const void* h = tile ? d_scratch_
                         : stq_v8 ? kernels::exl3_expert_hidden_v8(n_embd_, n_ff_, dm.ptr, dm.start, dm.count,
                                                                   dm.vec_off, rows, d_scratch_, stream_,
                                                                   L.swiglu_limit, L.gate_softcap, L.up_softcap)
                                  : kernels::native_expert_hidden(L, d_scratch_, rows, stream_);
    if (h == nullptr) { err = "peer experts: an adapter on experts of this format"; return false; }
    kernels::adapter::WindowExperts p;
    p.start = dm.start; p.groups = dm.count; p.dst = dm.dst; p.ids = m_ad_;
    p.pairs = rows; p.used = 1; p.experts = (int) n_expert_;
    const int ff = stq_v8 ? (int) n_ff_ : (int) L.n_ff;
    const int embd = stq_v8 ? (int) n_embd_ : (int) L.n_embd;
    kernels::adapter::window_experts(adapters_.slots, {m_ad_ + kMetaMax, 1, adapters_.stride}, p, h,
                                     !tile ? Num::F32 : L.gu_type == 46 ? Num::BF16 : Num::F16, tile, ff, d_out_, embd, stream_);
    return true;
}

bool PeerExperts::launch_layout(int64_t layer, const kernels::NativeExpertLayout& L, const float* x, const int32_t* ids,
                                int64_t n_tok, int64_t k, const int32_t* kind, std::string& err, float* out, bool mapped_input) {
    const bool direct = out != nullptr;
    launched_direct_ = false;
    launched_rows_ = 0;
    int groups = 0, rows = 0;
    if (!plan(layer, ids, n_tok, k, kind, groups, rows, err)) return false;
    if (groups == 0) return true;
    launched_rows_ = rows;
    On on(device_);
    const cudaStream_t s = stream_;
    // With direct output the caller also holds the pinned input until finish.
    if (!direct) std::memcpy(h_x_, x, (size_t) (n_tok * n_embd_) * sizeof(float));
    if (is_exl3_family(L.gu_type) || (L.gu_type <= 0 && is_stq_layer(layer))) {
        armed_L_ = L;
        if (!ensure_stq_scratch(err)) return false;
        if (!ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, (size_t) (n_tok * n_embd_) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err))
            return false;
        const bool ad = adapters_.tokens != nullptr;
        if (!launch_stq_v8(layer, n_tok * k, h_meta_, nullptr, d_meta_, plan_experts_, groups, rows, s, err,
                           (!ad && direct) ? out : nullptr, !ad))
            return false;
        if (ad) {
            if (!add_adapters(L, false, d_meta_, n_tok * k, ids, k, rows, err, true)) return false;
            if (direct) {
                const Meta dm(d_meta_, n_tok * k);
                try {
                    basalt::kernels::scatter_rows_f32(d_out_, out, dm.out_row, rows, n_embd_, s);
                } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
            }
        }
        if (direct) {
            launched_direct_ = true;
            return true;
        }
        return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, s),
                  "results", err);
    }
    const Meta dm(d_meta_, n_tok * k);
    const bool tile = tile_layer(L);
    if (mapped_input && direct && meta_map_ && !tile) {
        // As in arm, read the mapped rows and stage the plan in the quantizer's launch.
        if (!map_activations(x, err)) return false;
        std::atomic_thread_fence(std::memory_order_release);
        basalt::kernels::quantize_q8_1_rows_copy(x_map_, n_tok, n_embd_, d_q8_, meta_map_, d_meta_, dm.base_words, s, lead_fm_);
    } else {
        const size_t bytes = (size_t) (n_tok * n_embd_) * sizeof(float);
        if (!ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, bytes, cudaMemcpyHostToDevice, s), "input", err) ||
            !ck(cudaMemcpyAsync(d_meta_, h_meta_, dm.base_words * sizeof(uint32_t), cudaMemcpyHostToDevice, s), "plan", err))
            return false;
        if (!tile) basalt::kernels::quantize_q8_1_rows(d_x_, n_tok, n_embd_, d_q8_, s, lead_fm_);
    }
    if (tile) {
        basalt::kernels::PdlScope peer_plain(false);
        basalt::kernels::moe::rows_xh(L, d_x_, (int) n_tok, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
        tile_experts(L, (int) n_expert_, dm, rows, d_q8_, d_scratch_, d_out_, s);
        if (!add_adapters(L, true, d_meta_, n_tok * k, ids, k, rows, err)) return false;
    } else {
        const bool dep_prev = basalt::kernels::native_grouped_set_dependents(false);
        basalt::kernels::native_expert_grouped(L, dm.ptr, dm.start, dm.count, dm.dst, dm.tok, groups, rows, d_q8_,
                                               d_scratch_, d_out_, s);
        basalt::kernels::native_grouped_set_dependents(dep_prev);
        if (!add_adapters(L, false, d_meta_, n_tok * k, ids, k, rows, err)) return false;
    }
    if (direct) {   // the rows straight into the host `out` (zero-copy, coalesced float4 writes)
        try {
            basalt::kernels::scatter_rows_f32(d_out_, out, dm.out_row, rows, n_embd_, s);
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
        launched_direct_ = true;
        return true;
    }
    return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, s),
              "results", err);
}

}  // namespace basalt::core
