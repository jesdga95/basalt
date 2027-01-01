#include "basalt/models/qwen4exp/loop_hooks.hpp"
#include "state.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "layout.hpp"
#include "basalt/kernels/adapter.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"   // kSharedMultiRows: the width the q8_1 plane is reserved for
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/moe_stq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <memory>
#include <utility>

namespace basalt::prefill {
using namespace detail;

namespace detail {
int64_t g_stream_all_min = Prefill::kStreamAllMinDefault;
int g_ring_depth = kPrefillRingDeep;
double g_pinned_share = 1.0;
bool g_adapted_experts = false;

// see layout.hpp: the dense STQ-Trellis tensors of this card's weight table, in this stage's layer range (a tensor
// outside every layer at lb == 0, the card CUDA0 holds).  The gate/up rows (the fused prompt MLP's down input
// width) come from the FFN gate projections (ffn_gate*.weight).
StqBounds stq_scan(const core::WeightTable& wt, int64_t lb, int64_t le) {
    StqBounds b;
    for (const auto& [name, r] : wt.all()) {
        if (!r.has_stq()) continue;
        int64_t layer = -1;
        if (name.rfind("blk.", 0) == 0) {
            const size_t dot = name.find('.', 4);
            layer = dot == std::string::npos ? -1 : std::strtoll(name.c_str() + 4, nullptr, 10);
        }
        if (layer < 0) {
            if (lb != 0) continue;
        } else if (layer < lb || layer >= le) continue;
        b.any = true;
        b.max_in = std::max(b.max_in, r.ne0);
        b.max_out = std::max(b.max_out, r.ne1);
        if (name.find("ffn_gate") != std::string::npos && name.size() >= 6 && name.ends_with("weight"))
            b.max_ff = std::max(b.max_ff, r.ne1);
    }
    b.max_ff = std::max<int64_t>(b.max_ff, kStqPromptChunk);
    return b;
}
StqBounds stq_bounds_from_geo(const core::ModelGeometry& g) {
    StqBounds b;
    if (!g.dense_stq) return b;
    b.any = true;
    b.max_in = g.dense_stq_max_in;
    b.max_out = g.dense_stq_max_out;
    b.max_ff = std::max<int64_t>(g.dense_stq_max_ff, kStqPromptChunk);
    return b;
}
StqBounds resolve_stq_bounds(const core::ModelGeometry& g, const core::WeightTable* wt, int64_t lb, int64_t le) {
    if (wt != nullptr) return stq_scan(*wt, lb, le < 0 ? g.n_layers : le);
    return stq_bounds_from_geo(g);
}
// Whether the fused experts' buffers apply: a streamed chunk of a pack the fused kernels cover.
bool fused_ring() {
    if (!fused::enabled() || g_adapted_experts) return false;   // (an adapted chunk's layers run MMQ: Experts::fused_nat)
    const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover would run MMQ in them at the full chunk and overflow them.  A pack with such a layer keeps MMQ's
    // buffers; its covered layers still take the fused kernels.
    static const bool all = [&lay] {
        for (const auto& f : lay.fmt)
            if (!fused::native_supported(f.gu_type, f.d_type, f.up_type, (int) f.n_embd, (int) f.n_ff)) return false;
        return !lay.fmt.empty();
    }();
    return all;
}

// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
void take_stage(Alloc& o, const core::SessionState& ss, const basalt::kernels::QsaShapes& s,
                basalt::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_k8v5) {
        st.k_q80 = o.take<uint8_t>(rows * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim), ok);
        st.v_q51 = o.take<uint8_t>(rows * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
basalt::kernels::QsaAttnPools pools_of(const basalt::kernels::KvHostPools& h, const int32_t* table) {
    basalt::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4; p.k_q80 = h.k_q80; p.v_q51 = h.v_q51;
    p.page_table = table;
    return p;
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is a large part of what a prompt token costs, which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
// the tokens one native product runs at once, and the widest row count it has: its FP32 products' buffer
constexpr int64_t kNativeTokens = 1024;
// the int8 products' activation plane; a pack with native Q8_0 dense rounds them per 32 values instead
// (prefill/q8_gemm.hpp), whose fp32 block scales take more room than the per-token ones
size_t act_plane_bytes(size_t T, bool native_dense) {
    const size_t i8b = i8::plane_bytes((int64_t) T, D);
    return native_dense ? std::max(i8b, q8::act_bytes((int64_t) T, D)) : i8b;
}
size_t native_floats() { return (size_t) (kNativeTokens * std::max({C, 2 * ZV, N, SFF})); }
// the norm's FP16 rows: a native out projection's input, or an adapter's
bool norm_rows(const core::ModelGeometry& g) { return g.native_dense || g.adapter_rank > 0; }
size_t adapter_floats(const core::ModelGeometry& g, size_t T) {
    using basalt::kernels::adapter::scratch_floats;   // three projections of one input, or every residual stream
    return std::max(scratch_floats(3, (int64_t) T, g.adapter_rank), scratch_floats(1, (int64_t) T * g.hc, g.adapter_rank));
}
// The GDN LoRA route (gdn.cpp): whether a stage's visits carry one of the three GDN LoRAs, so the layout
// must hold the route's FP32 rows (the products, the norm's output the out LoRA reads) and the FP16 rows
// its out projection quantizes (the same predicate in `carve` and in `bytes_needed`, which counts it).
bool gdn_lora_staging(const core::ModelGeometry& g, const core::SessionState& ss) {
    if (g.dense() || ss.loop == nullptr) return false;
    if (!core::loop_runs(ss.loop, ss.layer_lo, ss.layer_hi)) return false;
    for (const core::LoopStep& st : core::loop_steps(g, ss.loop, ss.layer_lo, ss.layer_hi))
        for (const int t : {core::kLoopQkv, core::kLoopZ, core::kLoopOut})
            if (core::loop_lora(ss.loop, st, t) != nullptr) return true;
    return false;
}
bool qsa_o_lora(const core::ModelGeometry& g, const core::SessionState& ss) {
    if (g.dense() || ss.loop == nullptr) return false;
    if (!core::loop_runs(ss.loop, ss.layer_lo, ss.layer_hi)) return false;
    for (const core::LoopStep& st : core::loop_steps(g, ss.loop, ss.layer_lo, ss.layer_hi))
        if (core::loop_lora(ss.loop, st, core::kLoopO) != nullptr) return true;
    return false;
}
bool qsa_qkv_lora(const core::ModelGeometry& g, const core::SessionState& ss) {
    if (g.dense() || ss.loop == nullptr) return false;
    if (!core::loop_runs(ss.loop, ss.layer_lo, ss.layer_hi)) return false;
    for (const core::LoopStep& st : core::loop_steps(g, ss.loop, ss.layer_lo, ss.layer_hi))
        for (const int t : {core::kLoopQ, core::kLoopK, core::kLoopV})
            if (core::loop_lora(ss.loop, st, t) != nullptr) return true;
    return false;
}
uint64_t gdn_set_bytes(size_t T, bool native_dense, bool gdn_lora) {
    Alloc a; a.count_only = true; bool ok = true;
    if (gdn_lora) a.take<float>(T * C, ok); else a.take<uint16_t>(T * C, ok);      // the LoRA route keeps its products FP32
    if (gdn_lora) a.take<float>(T * ZV, ok); else a.take<uint16_t>(T * ZV, ok);
    a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<uint8_t>(gdn_work_bytes((int64_t) T, (int) HV), ok); a.take<uint16_t>(T * ZV, ok);
    if (native_dense || gdn_lora) a.take<uint16_t>(T * ZV, ok);   // the norm's rows for an out projection
    if (gdn_lora) a.take<float>(T * ZV, ok);   // the norm's FP32 rows: the out LoRA's input
    return a.used;
}
// the hyper-connection's rows kept between halves: the bottleneck, and with BF16 matrices the gated rows, the
// bottleneck's BF16 image and the normed rows' BF16 image.  The hc read that ends a MoE half also sums the MoE
// combine's inputs (Dm, the slots, the router weights, the shared expert's rows, all in the MoE set), so the rows
// that read writes (the normed rows' image) sit past the MoE set; the rest is written only after it.
uint64_t hc_set_bytes(size_t T, bool hc_bf16, uint64_t moe_bytes) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * LR, ok);
    if (hc_bf16) { a.take<float>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    Alloc x; x.count_only = true;
    if (hc_bf16) x.take<uint16_t>(T * D, ok);
    Alloc e; e.count_only = true;
    e.take<float>(T * N, ok);   // the embedding rows (before the first layer), over the same bytes
    return std::max({a.used, e.used, hc_bf16 ? moe_bytes + x.used : 0});
}
// The QSA layer's rows in BF16 and the attention without an FP32 output: the default int8 / FP16 KV (no rotation, no
// hybrid, no Q4 or K8V5 pools) or NVFP4 on the union kernels' geometry.  The other KV forms keep the FP32 rows and the decode
// kernels' fallbacks.
bool qsa_bf16_layout(const core::SessionState& ss, const basalt::kernels::QsaShapes& s, int64_t cap) {
    const core::QsaState& q = ss.qsa_states[ss.qsa_primary()];
    const bool fp4_ok = q.kv_fp4 && !q.kv_hybrid && !q.kv_k8v5 &&
                        basalt::kernels::qsa_prompt_union_nvfp4_ready() &&
                        (q.kv_mode == 1 ||
                         (q.k_q4 && q.v_q4 && (((uintptr_t) q.k_q4 | (uintptr_t) q.v_q4) & 15) == 0));
    const bool kv_ok = (!q.kv_rot && !q.kv_hybrid && !q.kv_q4 && !q.kv_k8v5) || fp4_ok;
    return kv_ok && s.head_dim == 256 && s.n_head == 8 * s.n_head_kv &&
           s.n_head_kv >= 1 && s.n_head_kv <= 2 && s.idx_block == 4 && cap > 0 && cap <= 4 * 513;
}
// The bytes of `attn`: the attention's FP32 rows, or on the BF16 path (`bf`) the union tiles; in both the partitioned
// select's candidates, of at least kSelectSlice queries at the capacity's depth.  A short chunk at a long context
// then selects in full launches (that many queries of more than 16 partitions fill a card) instead of a few queries
// at a time.
constexpr int64_t kSelectSlice = 64;
uint64_t qsa_attn_bytes(size_t T, int64_t max_blocks, bool bf) {
    const uint64_t rows = bf ? std::max<uint64_t>((uint64_t) T * ZV * sizeof(uint16_t),
                                                   basalt::kernels::qsa_prompt_union_scratch_bytes((int64_t) T) + 512)
                             : (uint64_t) T * ZV * sizeof(float);
    return std::max(rows, basalt::kernels::qsa_block_topk_part_scratch_bytes(std::min<int64_t>((int64_t) T, kSelectSlice),
                                                                              max_blocks));
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const basalt::kernels::QsaShapes& s, bool bf, bool lora, bool o) {
    Alloc a; a.count_only = true; bool ok = true;
    if (bf) {
        if (lora) { a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 2 * ZV, ok); }
        else { a.take<uint16_t>(T * 512, ok); a.take<uint16_t>(T * 512, ok); a.take<uint16_t>(T * 2 * ZV, ok); }
        a.take<uint16_t>(T * ZV, ok);
        if (o) { a.take<float>(T * ZV, ok); a.take<float>(T * ZV, ok); }   // the out projection's FP32 rows and its widened input
        a.take<float>(T * IDXD, ok); a.take<float>(T * IDXQ, ok); a.take<uint8_t>(qsa_attn_bytes(T, max_blocks, true), ok);
        if (o) { a.take<float>(T * ZV, ok); a.take<float>(T * ZV, ok); }
        a.take<uint16_t>(T * ZV, ok);
        a.take<int32_t>(T * (size_t) cap, ok);
        a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
        return a.used;   // no attention scratch here: carve takes m.attn_scratch only in the other branch
    }
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 2 * ZV, ok); a.take<float>(T * ZV, ok);
    if (o) { a.take<float>(T * ZV, ok); a.take<float>(T * ZV, ok); }   // carve takes these in this branch too
    a.take<float>(T * IDXD, ok); a.take<float>(T * IDXQ, ok); a.take<uint8_t>(qsa_attn_bytes(T, max_blocks, false), ok);
    a.take<uint16_t>(T * ZV, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * basalt::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        // Prefill::peer_memory calls mmq_plan() during cache sizing before sync_dims(g) updates N/FF.
        const auto& sh = basalt::models::qwen4exp::active_shape();
        const int64_t plan_n = sh.embd;
        const int64_t plan_ff = lay.native && !lay.fmt.empty() ? lay.fmt[0].n_ff : sh.ff;
        const bool on = mmq::built();
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = layers <= 0;
        for (int64_t l = 0; l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            const int ut = lay.native ? lay.fmt[(size_t) l].up_type : 42;
            // STQ-PAIR1 experts at N x FF (both tied and untied gate/up rates, all 36 PAIR1 formats): fused on-the-fly
            // FP16->FP16 block-MMA kernels (expert_stq.cpp).
            if (lay.native && lay.fmt[(size_t) l].n_embd == plan_n && lay.fmt[(size_t) l].n_ff == plan_ff &&
                plan_n % 128 == 0 && plan_ff % 128 == 0) {
                bool stq_ok = true;
                if (lay.has_per_expert(l)) {
                    for (int64_t e = 0; e < lay.n_expert; ++e) {
                        if (!basalt::kernels::cpu::stq_pair_supported(lay.gu_type(l, e)) ||
                            !basalt::kernels::cpu::stq_pair_supported(lay.up_type(l, e)) ||
                            !basalt::kernels::cpu::stq_pair_supported(lay.d_type(l, e))) {
                            stq_ok = false;
                            break;
                        }
                    }
                } else {
                    stq_ok = basalt::kernels::cpu::stq_pair_supported(gt) &&
                             basalt::kernels::cpu::stq_pair_supported(ut) &&
                             basalt::kernels::cpu::stq_pair_supported(dt);
                }
                if (stq_ok) {
                    if (p.stq.empty()) p.stq.assign(p.layer.size(), 0);
                    p.stq[(size_t) l] = 1;
                    p.stq_any = true;
                    continue;
                }
            }
            // a tile on every GPU for these shapes (gate+up: 1280 rows, or 640 each when their types differ; down: N
            // rows), else the FP16 path
            if (lay.native && gt == 46 && ut == 46 && dt == 46 && lay.fmt[(size_t) l].n_embd == plan_n &&
                lay.fmt[(size_t) l].n_ff == plan_ff) {
                if (p.mx8.empty()) p.mx8.assign(p.layer.size(), 0);
                p.mx8[(size_t) l] = 1;
                p.mx8_any = true;
                continue;
            }
            if (!on) {   // no MMQ build: the FP16 path
                p.fallback = true;
                continue;
            }
            if (!mmq::fits(gt, ut == gt ? 2 * plan_ff : plan_ff) || !mmq::fits(ut, plan_ff) || !mmq::fits(dt, plan_n)) {
                // Q6_K experts never take the FP16 path: a build without their MMQ instance refuses the pack
                if (gt == 14 || dt == 14) {
                    basalt::log::error("basalt", "prefill: layer %lld has Q6_K experts and no MMQ kernel takes them", (long long) l);
                    std::exit(1);
                }
                p.fallback = true;
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::gu_slot_bytes(gt, ut, plan_ff, plan_n));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, plan_n, plan_ff));
        }
        return p;
    }();
    return plan;
}
// The scale slots of a group buffer (see MMQ_SCALES)
float* grp_scales(uint8_t* grp_d) { return (float*) (grp_d + MMQ_GROUP * mmq_plan().d_max + MMQ_TAIL); }
// A layout whose chunks run the fused experts (a streamed chunk of stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: far less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs { size_t gu, h, xq, hq; };
// An NVFP4 pack's prompt experts run on the FP4 tensor cores: the activation planes, token scales and tile tables sit
// in Xq (the layer's token planes) and Hq (H planes).
bool fp4_pack() {
    static const bool any = [] {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        if (!lay.native) return false;
        for (const auto& f : lay.fmt)
            if (f.gu_type == GGML_TYPE_NVFP4 && f.d_type == GGML_TYPE_NVFP4 && f.tail != 0) return true;
        return false;
    }();
    return any;
}
size_t fp4_x_bytes(size_t tokens, int64_t /*ne*/) {
    return al256(fp4::token_bytes((int64_t) tokens, N)) + al256(tokens * sizeof(float));
}
size_t fp4_h_bytes(size_t rows) {
    return al256(fp4::a4_bytes((int64_t) rows, FF, MMQ_GROUP)) + al256(fp4::scale_count((int64_t) rows, MMQ_GROUP) * 4) +
           al256((size_t) 2 * (MMQ_GROUP + 1) * 4);
}
// Every layer's experts are NVFP4 on the FP4 path, so a chunk of FP4_MIN_TOKENS or more never runs MMQ.
bool fp4_every_layer() {
    static const bool all = [] {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const MmqPlan& mp = mmq_plan();
        if (!lay.native || lay.fmt.empty() || !mp.any || mp.layer.size() < lay.fmt.size()) return false;
        for (size_t l = 0; l < lay.fmt.size(); ++l)
            if (!mp.layer[l] || lay.fmt[l].gu_type != GGML_TYPE_NVFP4 || lay.fmt[l].d_type != GGML_TYPE_NVFP4 ||
                lay.fmt[l].tail == 0)
                return false;
        return true;
    }();
    return all;
}
// GPU-grouped host-sync-free flat NVFP4 layout: holds BF16 H and FP4 H planes for all T * K rows (eliminating per-layer
// cudaStreamSynchronize and CPU scatter while still shrinking total MoE scratch by removing unused GU & tiled Xq).
bool fp4_fused_layout(size_t T, bool src) {
    return src && fused::built() && !fused_ring() && fp4_every_layer() && ring_slots(T) > STAGE &&
           (int64_t) T >= std::max<int64_t>(stream_all_min(), FP4_MIN_TOKENS);
}
// Rows of GU and H a group's products hold at once.  The FP4 path indexes them by the group's own rows and splits a
// group above this cap (an expert has at most T rows); a chunk below FP4_MIN_TOKENS runs MMQ, which indexes them by
// the layer's absolute row, so the cap also covers that chunk's rows.
size_t group_rows_cap(size_t T) {
    if (!(fp4_every_layer() && (int64_t) T >= FP4_MIN_TOKENS)) return T * K;
    return std::min(T * K, std::max(T, (size_t) (FP4_MIN_TOKENS - 1) * K));
}
// The floats of Dm, the down products' rows.  The flat FP4 path's TMA down writes BF16 slot rows (T * K of N) and the
// slots' assignment table after them (expert_fp4.cpp); a chunk below the streamed walk's size runs MMQ's FP32 rows.
size_t dm_floats(size_t T, bool fp4_fused) {
    if (!fp4_fused || !fp4::tma_fits((int) N, (int) FF)) return T * K * N;
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, std::max<int64_t>(stream_all_min(), FP4_MIN_TOKENS) - 1);
    const size_t bf16_rows = al256(T * K * N * sizeof(uint16_t)) + al256(T * K * sizeof(int32_t));
    return std::max<size_t>(ts * K * N, (bf16_rows + 3) / 4);
}
MoeBufs moe_bufs_mmq(size_t T, int64_t n_expert, bool fused, bool fp4_fused) {
    if (fp4_fused) {
        // MMQ runs only on chunks below FP4_MIN_TOKENS (fp4_fused_layout guarantees fp4_every_layer());
        // chunks in [FP4_MIN_TOKENS, stream_all_min()) run Group::compute_fp4 using fp4_x_bytes/fp4_h_bytes/gr.
        const size_t qt = (size_t) std::min<int64_t>((int64_t) T, FP4_MIN_TOKENS - 1);
        const size_t gr = group_rows_cap(T);
        const size_t grp_b = al256(fused::group_bytes((int64_t) (T * K), (int) n_expert)) +
                             al256(3 * (size_t) (n_expert + 1) * sizeof(int32_t));
        const size_t gu_f = std::max<size_t>(qt * K * 2 * FF, (grp_b + 3) / 4);
        const size_t h_f = std::max({qt * K * FF, gr * FF, (T * K * FF * sizeof(uint16_t) + 3) / 4});
        const size_t xq = std::max<size_t>(mmq::q8_bytes((int64_t) (qt * K), N), fp4_x_bytes(T, n_expert));
        const size_t hq_fused = al256(fp4::a4_bytes((int64_t) (T * K), FF, (int) n_expert)) +
                                al256(fp4::scale_count((int64_t) (T * K), (int) n_expert) * sizeof(float));
        const size_t hq = std::max({mmq::q8_bytes((int64_t) (qt * K), FF), fp4_h_bytes(gr), hq_fused});
        return {gu_f, h_f, xq, hq};
    }
    if (!fused) {
        // MMQ's int8 planes are only needed for rows a chunk below FP4_MIN_TOKENS runs; the FP4 planes cover the rest
        const size_t qt = fp4_every_layer() && (int64_t) T >= FP4_MIN_TOKENS ? (size_t) (FP4_MIN_TOKENS - 1) : T;
        const size_t gr = group_rows_cap(T);
        size_t xq = mmq::q8_bytes((int64_t) (qt * K), N), hq = mmq::q8_bytes((int64_t) (qt * K), FF);
        if (fp4_pack()) { xq = std::max(xq, fp4_x_bytes(T, n_expert)); hq = std::max(hq, fp4_h_bytes(gr)); }
        return {gr * 2 * FF, gr * FF, xq, hq};
    }
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, stream_all_min() - 1);   // MMQ's last small chunk
    return {std::max(ts * K * 2 * FF, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max(ts * K * FF, (fused::act_bytes((int64_t) (T * K), FF) + 3) / 4),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), FF)};
}
// The MXFP8 path's share of the buffers (Mx8Ptrs): bytes of Xq and Hq, floats of GU and H.
MoeBufs mx8_bufs(size_t T, int64_t n_expert) {
    const size_t hq = al256(mxfp8::act_bytes((int64_t) (T * K), FF)) + al256(mxfp8::kTableMax * sizeof(unsigned long long)) +
                      al256((mxfp8::kTableMax + 1) * sizeof(int32_t));
    return {(fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4, T * K * FF,
            al256(mxfp8::act_bytes((int64_t) T, N)), hq};
}
Mx8Ptrs mx8_ptrs(void* xq, float* h, void* hq, void* gu, int64_t T) {
    Mx8Ptrs p;
    p.xa = xq;
    p.hf = h;
    p.ha = hq;
    uint8_t* t = (uint8_t*) hq + al256(mxfp8::act_bytes(T * K, FF));
    p.blobs = (unsigned long long*) t;
    p.blk_off = (int32_t*) (t + al256(mxfp8::kTableMax * sizeof(unsigned long long)));
    p.grp = gu;
    return p;
}
// The fused STQ-PAIR1 path's share of the buffers (StqPtrs): bounded tile-major scratch in Xq, optional FP32 H for
// routed adapters in H, and the GPU grouping tables in GU.
MoeBufs stq_bufs(size_t T, int64_t n_expert) {
    const size_t cap = std::min<size_t>(T * K, (size_t) stq::kCapRows);
    return {(fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4, g_adapted_experts ? T * K * FF : 0,
            al256(stq::scratch_bytes((int64_t) cap, stq::kMaxGroup, N, FF)), 0};
}
StqPtrs stq_ptrs(void* xq, float* h, void* gu, int64_t T) {
    StqPtrs p;
    p.scratch = xq;
    p.hf = h;
    p.grp = gu;
    p.cap_rows = std::min<int64_t>(T * K, stq::kCapRows);
    return p;
}
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, bool fp4_fused) {
    const MmqPlan& mp = mmq_plan();
    if (mp.stq_any && !mp.any && !mp.fallback && !mp.mx8_any) return stq_bufs(T, n_expert);
    MoeBufs b = moe_bufs_mmq(T, n_expert, fused, fp4_fused);
    if (mp.mx8_any) {
        const MoeBufs x = mx8_bufs(T, n_expert);
        b = {std::max(b.gu, x.gu), std::max(b.h, x.h), std::max(b.xq, x.xq), std::max(b.hq, x.hq)};
    }
    if (mp.stq_any) {
        const MoeBufs s = stq_bufs(T, n_expert);
        b = {std::max(b.gu, s.gu), std::max(b.h, s.h), std::max(b.xq, s.xq), std::max(b.hq, s.hq)};
    }
    return b;
}
Fp4Ptrs fp4_ptrs(void* xq, void* hq, int64_t T, int64_t /*n_expert*/) {
    Fp4Ptrs p;
    uint8_t* x = (uint8_t*) xq;
    p.a4x = x;
    p.gsx = (float*) (x + al256(fp4::token_bytes(T, N)));
    uint8_t* h = (uint8_t*) hq;
    p.a4h = h;
    const size_t hrows = group_rows_cap((size_t) T);
    p.gsh = (float*) (h + al256(fp4::a4_bytes((int64_t) hrows, FF, MMQ_GROUP)));
    p.toh = (int32_t*) ((uint8_t*) p.gsh + al256(fp4::scale_count((int64_t) hrows, MMQ_GROUP) * 4));
    p.rel = p.toh + (MMQ_GROUP + 1);
    return p;
}
Fp4FusedPtrs fp4_fused_ptrs(void* xq, void* hq, void* gu, int64_t T, int64_t n_expert) {
    Fp4FusedPtrs p;
    uint8_t* x = (uint8_t*) xq;
    p.a4x = x;
    p.gsx = (float*) (x + al256(fp4::token_bytes(T, N)));
    uint8_t* h = (uint8_t*) hq;
    p.a4h = h;
    p.gsh = (float*) (h + al256(fp4::a4_bytes(T * K, FF, (int) n_expert)));
    p.grp = gu;
    uint8_t* g = (uint8_t*) gu + al256(fused::group_bytes(T * K, (int) n_expert));
    p.tile_off = (int32_t*) g;
    p.blk_off = p.tile_off + (n_expert + 1);
    p.blk_gate = p.blk_off + (n_expert + 1);
    return p;
}
// The shared-expert LoRA route (shared_expert.cpp): whether a stage's visits carry one of the three
// shared-expert LoRAs, so the layout must reserve the route's q8_1 plane and the FP32 rows of its
// down product (the same predicate in `carve` and in `moe_set_bytes`, which `bytes_needed` counts).
bool sh_lora_staging(const core::ModelGeometry& g, const core::SessionState& ss) {
    if (g.dense() || ss.loop == nullptr) return false;
    if (!core::loop_runs(ss.loop, ss.layer_lo, ss.layer_hi)) return false;
    for (const core::LoopStep& st : core::loop_steps(g, ss.loop, ss.layer_lo, ss.layer_hi))
        for (const int t : {core::kLoopShGate, core::kLoopShUp, core::kLoopShDown})
            if (core::loop_lora(ss.loop, st, t) != nullptr) return true;
    return false;
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, bool fp4_fused, bool sh_lora) {
    const MmqPlan& mp = mmq_plan();
    const MoeBufs mb = moe_bufs(T, n_expert, fused, fp4_fused);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * FF, ok);
    a.take<float>(dm_floats(T, fp4_fused), ok); a.take<uint16_t>(T * SFF, ok);
    a.take<uint16_t>(T * SFF, ok);
    // The shared expert's rows. With the LoRA route this span is NOT in the region: the hc read that ends
    // the MoE half sums these rows while writing the row scales and the normed rows' image, which carve
    // puts in the region, so carve takes the FP32 span outside it (m.shared) and bytes_needed counts it
    // outside at the same place; the activation plane (m.sh_q8) is outside for the same reason.
    if (!sh_lora) a.take<uint16_t>(T * N, ok);
    a.take<float>(T, ok);
    if (mp.any || mp.mx8_any || mp.stq_any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
    }
    return a.used;
}

}

// An MMQ group is consumed on the compute stream before the combine writes bo.
// TP has finished both the reads and the peer sends of the previous bo by then.
static size_t group_down_offset(const MmqPlan& mp) {
    return al256(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
}

static size_t output_bytes(size_t T, bool tp) {
    const size_t rows = T * N * sizeof(uint16_t);
    const MmqPlan& mp = mmq_plan();
    if (!tp || !(mp.any || mp.mx8_any || mp.stq_any)) return rows;
    return std::max(rows, group_down_offset(mp) + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES);
}

bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    const bool sh_staging = sh_lora_staging(g, ss) && m.tp_sync == nullptr;   // the shared-expert LoRA route's staging (see moe_set_bytes)
    const bool gdn_staging = gdn_lora_staging(g, ss) && m.tp_sync == nullptr;   // the GDN LoRA route's staging (see gdn_set_bytes)
    m.R = o.take<float>(T * D, ok);
    m.Rb = (uint16_t*) m.R;
    m.inj = o.take<float>(T * HC, ok);
    m.grs = o.take<float>(T * HC, ok);   // the row scales: written by the hc read, read by the next mix
    // The TP layer loop keeps R in BF16. The mixed rows die before PLE, a control vector
    // or the chunk hand-off widens R, and are regenerated after it narrows again.
    // The three images occupy exactly the upper half of the FP32 allocation (D = 4N).
    if (m.tp_sync != nullptr) {
        if (!ok) return false;
        m.mixed = m.R + T * D / 2;
        m.mixed_bf = reinterpret_cast<uint16_t*>(m.mixed + T * N);
        m.mixed_h = m.mixed_bf + T * N;
    } else {
        m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
        m.mixed_h = o.take<uint16_t>(T * N, ok);
    }
    // the LoRA route holds its out rows FP32 and narrows them once, so the hyper-connection still reads BF16
    if (gdn_staging) m.bo = (uint16_t*) o.take<float>(T * N, ok);
    else m.bo = reinterpret_cast<uint16_t*>(o.take<uint8_t>(output_bytes(T, m.tp_sync != nullptr), ok));
    if (m.tp_sync != nullptr) {   // TP: the FP32 partials (shared expert folds in place) and the amax exchange (state.hpp)
        m.tp_bo32 = o.take<float>(T * N, ok);
        m.tp_amax = o.take<float>(3 * T * K + 4, ok);
    }
    m.steps_dev = o.take<int32_t>(T * basalt::kernels::kStepCount, ok);
    // the int8 image of a product's activations (prefill/i8_gemm.hpp), as wide as the widest product input
    m.act_i8 = o.take<uint8_t>(act_plane_bytes(T, m.g->native_dense), ok);
    m.gemm.bind_i8(m.act_i8, act_plane_bytes(T, m.g->native_dense));
    if (m.g->native_dense) {   // native GGUF blocks' FP32 products, rounded to BF16 rows
        m.nat = o.take<float>(native_floats(), ok);
        m.gemm.bind_native(m.nat, (int64_t) native_floats());
    }
    if (m.g->adapter_rank > 0) m.ad_z = o.take<float>(adapter_floats(*m.g, T), ok);
    if (core::loop_runs(ss.loop, ss.layer_lo, ss.layer_hi)) {   // bytes_needed takes the same
        const int rank = ss.loop->max_rank();
        m.loop_rows = (int64_t) std::min<size_t>(T, kLoopRows);
        m.R_anchor = o.take<float>(T * D, ok); m.R_mprev = o.take<float>(T * D, ok);
        float* sc = o.take<float>(basalt::kernels::loop_scratch_floats(m.loop_rows, HC, N, rank).total(), ok);
        if (sc != nullptr) m.loop_sc = basalt::kernels::loop_scratch_at(sc, m.loop_rows, HC, N, rank);
        m.lora_tmp = o.take<float>(T * (size_t) rank, ok);
        // the shared-expert LoRA route's q8_1 activation plane (shared_expert.cpp): x's rows, then the
        // SwiGLU's rows of the same call, sized for the widest input (N) and the widest call the kernel
        // makes, which is kSharedMultiRows rows: shared_expert_multi splits a wider window into calls of
        // that many rows and every one of them reuses the plane from its start. It must NOT be
        // m.loop_rows (kLoopRows = 256): a single prefill chunk runs wider than that routinely, and 256
        // rows measured short at exactly 321 rows, where the split branch turns on and the model starts
        // emitting token id 0 ("!"). native_q8_1_bytes throws above 320 columns, so min(T, 320) is the
        // exact width - the plane can never be wider than one kernel call.
        if (sh_staging) m.sh_q8 = o.take<uint8_t>(basalt::kernels::native_q8_1_bytes(
                (int) N, (int) std::min<size_t>(T, (size_t) basalt::kernels::kSharedMultiRows)), ok);
    }
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    m.cap = basalt::kernels::qsa_selection_capacity(s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    m.qsa_bf16 = qsa_bf16_layout(ss, s, m.cap);
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        const bool fp4_fz = fp4_fused_layout(T, m.src != nullptr);
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, fp4_fz);
        // the indexer's scores take as many queries a call as the region holds anyway (at least 256, at most 4096):
        // fuller grids for the scorer and the top-k, no extra memory; the ids do not depend on the batch
        const bool need_yn = norm_rows(*m.g) || m.has_dense_stq;
        // tensor mode has no staged LoRA route: its products leave quantized rows and its out projection
        // goes through the all-reduce, so the same 'no staging under TP' rule as gdn and the shared expert
        const bool qsa_staging = m.qsa_bf16 && qsa_qkv_lora(g, ss) && m.tp_sync == nullptr;
        const bool qsa_o_staging = qsa_o_lora(g, ss) && m.tp_sync == nullptr;
        // sh_staging has to be in the count: the MoE half carves the shared expert's FP32 span
        // out of this region (below), and hc_set_bytes grows with it
        const uint64_t moe_bytes = moe_set_bytes(T, m.g->n_expert, fz, fp4_fz, sh_staging);
        const uint64_t others = std::max({gdn_set_bytes(T, need_yn, gdn_staging), moe_bytes, hc_set_bytes(T, m.g->hc_bf16, moe_bytes)});
        m.sel_batch = 256;
        while (m.sel_batch * 2 <= std::min<int64_t>(4096, ((int64_t) T + 255) / 256 * 256) &&
               qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch * 2, m.attn_batch, s, m.qsa_bf16, qsa_staging, qsa_o_staging) <= others)
            m.sel_batch *= 2;
        // The LoRA route's FP32 span for the shared expert goes outside the region, before it, for the
        // reason in moe_set_bytes: the hc read that ends the MoE half sums this span while writing m.grs
        // and m.xn16, which are in the region, so sharing it would let the write land on rows to read.
        if (sh_staging) m.shared = (uint16_t*) o.take<float>(T * N, ok);
        const uint64_t region = std::max(others, qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s, m.qsa_bf16, qsa_staging, qsa_o_staging));
        m.qsa_staging = qsa_staging;
        // state.hpp:80: qsa.cpp reads `m.qsa_o_staging` to pick the staged out-projection branch; the
        // local flag above only sized the region and took the buffers, so without this line the branch
        // is dead and the out LoRA is silently skipped (the parity test proved it: attn_h_f32 stayed
        // zero and bo_moved=0 while q and v deltas landed bit for bit).
        m.qsa_o_staging = qsa_o_staging;
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        {
            // the hyper-connection's rows are only live between one half's end and the next half's mix, when the
            // region holds no scratch, and the embedding rows before the first layer's: they sit at its start, except
            // the normed rows' image, written by the hc read that still sums the MoE set's rows (hc_set_bytes)
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.lo = h.take<float>(T * LR, ok);
            if (m.g->hc_bf16) {
                m.gated = h.take<float>(T * D, ok); m.lo16 = h.take<uint16_t>(T * LR, ok);
                Alloc x;
                x.base = base + moe_bytes; x.cap = region - moe_bytes; x.owned = &m.owned;
                m.xn16 = x.take<uint16_t>(T * D, ok);
            }
            Alloc e;
            e.base = base; e.cap = region; e.owned = &m.owned;
            m.emb = e.take<float>(T * N, ok);
        }
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        if (gdn_staging) m.qkv = (uint16_t*) a.take<float>(T * C, ok); else m.qkv = a.take<uint16_t>(T * C, ok);
        if (gdn_staging) m.z = (uint16_t*) a.take<float>(T * ZV, ok); else m.z = a.take<uint16_t>(T * ZV, ok);
        m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.gdn_work = a.take<uint8_t>(gdn_work_bytes((int64_t) T, (int) HV), ok);
        m.y = a.take<uint16_t>(T * ZV, ok);
        if (need_yn || gdn_staging) m.yn = a.take<uint16_t>(T * ZV, ok);   // FP16 rows for the LoRA route's projection
        m.yf = gdn_staging ? a.take<float>(T * ZV, ok) : nullptr;
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        if (m.qsa_bf16) {
            if (m.qsa_staging) {
                // the products in FP32, narrowed once; the attention's pointers alias those rows
                m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok);
                m.Qf = b.take<float>(T * 2 * ZV, ok);
                m.Kb = (uint16_t*) m.Kc; m.Vb = (uint16_t*) m.Vc; m.Qfb = (uint16_t*) m.Qf;
            } else {
                m.Kb = b.take<uint16_t>(T * 512, ok); m.Vb = b.take<uint16_t>(T * 512, ok);
                m.Qfb = b.take<uint16_t>(T * 2 * ZV, ok);
            }
            m.qb = b.take<uint16_t>(T * ZV, ok);
            if (qsa_o_staging) { m.bo_f32 = b.take<float>(T * ZV, ok); m.attn_h_f32 = b.take<float>(T * ZV, ok); }
            m.idx_raw = b.take<float>(T * IDXD, ok); m.q_idx = b.take<float>(T * IDXQ, ok);
            m.attn_bytes = qsa_attn_bytes(T, m.max_blocks, true);
            m.attn = (float*) b.take<uint8_t>(m.attn_bytes, ok); m.attn_h = b.take<uint16_t>(T * ZV, ok);
            m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
            m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        } else {
            m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * 2 * ZV, ok);
            m.q = b.take<float>(T * ZV, ok);
            if (qsa_o_staging) { m.bo_f32 = b.take<float>(T * ZV, ok); m.attn_h_f32 = b.take<float>(T * ZV, ok); }
            m.idx_raw = b.take<float>(T * IDXD, ok); m.q_idx = b.take<float>(T * IDXQ, ok);
            m.attn_bytes = qsa_attn_bytes(T, m.max_blocks, false);
            m.attn = (float*) b.take<uint8_t>(m.attn_bytes, ok); m.attn_h = b.take<uint16_t>(T * ZV, ok);
            m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
            m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
            m.attn_scratch = b.take<float>((size_t) m.attn_batch * basalt::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        }
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.Xs = mp.fallback ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(T * K * FF, ok) : nullptr;
        m.Dm = c.take<float>(dm_floats(T, fp4_fz), ok);
        m.sgate = c.take<uint16_t>(T * SFF, ok); m.sup = c.take<uint16_t>(T * SFF, ok);
        // the shared expert's rows: BF16, or the FP32 span the LoRA route writes and r_narrow turns back
        // into the BF16 rows the combine reads (shared_expert.cpp)
        if (!sh_staging) m.shared = c.take<uint16_t>(T * N, ok);   // the LoRA route took m.shared outside the region above
        m.sg = c.take<float>(T, ok);
        if (mp.any || mp.mx8_any || mp.stq_any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
        }
        if (base == nullptr) ok = false;
    }
    // Only the FP16 fallback dequantizes whole expert matrices; pure STQ packs skip the dequant ring too.
    const MmqPlan& mp_dq = mmq_plan();
    const bool pure_stq = mp_dq.stq_any && !mp_dq.fallback && !mp_dq.any && !mp_dq.mx8_any;
    if ((m.tp_sync == nullptr && !pure_stq) || mp_dq.fallback) {
        for (int i = 0; i < DQ; ++i) {
            m.dq_gu[i] = o.take<uint16_t>(2 * FF * N, ok);
            m.dq_d[i] = o.take<uint16_t>(N * FF, ok);
        }
    }
    if (mp_dq.any || mp_dq.mx8_any || mp_dq.stq_any) {
        const MmqPlan& mp = mp_dq;
        m.ids_identity = o.take<int32_t>(T * K, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        if (m.tp_sync != nullptr) {
            if (!ok) return false;
            m.grp_gu = reinterpret_cast<uint8_t*>(m.bo);
            m.grp_d = m.grp_gu + group_down_offset(mp);
        } else {
            m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
            m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES, ok);
        }
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = m.tp_sync != nullptr ? 0 : ring_slots(T);
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
        m.used_of[i] = i;
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) basalt::kernels::ple_hc_dim(), ok);
    take_stage(o, ss, s, m.stage, ok);
    if (m.has_dense_stq) {
        m.stq_out = o.take<float>((size_t) kStqPromptChunk * (size_t) m.stq_bounds.max_out, ok);
        m.stq_x = o.take<float>((size_t) kStqPromptChunk * (size_t) m.stq_bounds.max_in, ok);
        const size_t sc_bytes = basalt::kernels::stq_prompt_scratch_bytes((int) kStqPromptChunk, m.stq_bounds.max_in,
                                                                          m.stq_bounds.max_ff);
        void* sc_base = o.take<uint8_t>(sc_bytes, ok);
        if (ok && sc_base != nullptr)
            basalt::kernels::stq_prompt_scratch_init(m.stq_scr, sc_base, (int) kStqPromptChunk, m.stq_bounds.max_in,
                                                     m.stq_bounds.max_ff);
    } else {
        m.stq_out = nullptr;
        m.stq_x = nullptr;
        m.stq_scr = basalt::kernels::StqPromptScratch{};
    }
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
        (m.history_copy != nullptr && cudaStreamSynchronize(m.history_copy) != cudaSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    m.history_busy = false;
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
float* Prefill::Impl::mixed32(int64_t T, void* stream) {
    if (!mixed32_ok) {
        h_to_f(mixed_h, mixed, T * N, stream);
        mixed32_ok = true;
    }
    return mixed;
}

void Prefill::set_stream_all_min(int64_t tokens) { g_stream_all_min = tokens; }
int64_t Prefill::expert_chunk_floor() { return std::max(g_stream_all_min, FP4_MIN_TOKENS); }
void Prefill::set_adapted_experts(bool on) { g_adapted_experts = on; }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::set_cpu_share(double share) { impl_->cpu_share_now = std::max(0.0, std::min(share, 1.0)); }
void Prefill::set_link_gbps(double gbps) { impl_->link_gbps = gbps > 0.0 ? gbps : 0.0; }
void Prefill::set_ring_depth(int slots) { g_ring_depth = std::max(STAGE + 1, std::min(slots, kPrefillRingDeep)); }
int Prefill::ring_depth() const { return impl_->ring; }
double Prefill::pinned_share() { return g_pinned_share; }

namespace { constexpr uint64_t kSizingSlack = 8u << 20; }   // alignment slack of a borrowed region

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                               bool tp, const core::WeightTable* wt, int64_t lb, int64_t le) {
    // the same allocation sequence as `init`, counted
    sync_dims(g);
    const size_t T = (size_t) chunk;
    const StqBounds stq = resolve_stq_bounds(g, wt, lb, le);
    const bool need_yn = norm_rows(g) || stq.any;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    const bool gdn_staging = !tp && gdn_lora_staging(g, ss);   // carve takes the same
    const bool sh_staging = !tp && sh_lora_staging(g, ss);   // carve takes the same (see moe_set_bytes)
    // `carve`'s order, buffer for buffer: R, inj, the row scales, mixed, mixed_bf, mixed_h, bo, TP's FP32 rows, steps, the int8
    // activations (the other hyper-connection rows live in the region).
    f(T * D);
    f(T * HC); f(T * HC);
    if (!tp) { f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok); }
    if (gdn_staging) o.take<float>(T * N, ok); else o.take<uint8_t>(output_bytes(T, tp), ok);   // bo
    if (tp) { f(T * N); f(3 * T * K + 4); }
    o.take<int32_t>(T * basalt::kernels::kStepCount, ok);
    o.take<uint8_t>(act_plane_bytes(T, g.native_dense), ok);
    if (g.native_dense) f(native_floats());
    if (g.adapter_rank > 0) f(adapter_floats(g, T));
    if (core::loop_runs(ss.loop, ss.layer_lo, ss.layer_hi)) {
        const int rank = ss.loop->max_rank();
        f(T * D); f(T * D);
        f(basalt::kernels::loop_scratch_floats((int64_t) std::min<size_t>(T, kLoopRows), HC, N, rank).total());
        f(T * (size_t) rank);
        // carve's m.sh_q8, at the same place in the same order: for one kernel call's rows exactly, which
        // is kSharedMultiRows (320) - the width shared_expert_multi splits a wider window into, and the
        // ceiling native_q8_1_bytes throws above. Not kLoopRows (256): carve's T is a prefill CHUNK and a
        // chunk routinely runs wider than 256, which is what under-ran the plane at 321 rows.
        if (sh_staging) o.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) N,
                                        (int) std::min<size_t>(T, (size_t) basalt::kernels::kSharedMultiRows)), ok);
    }
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    const int64_t cap = basalt::kernels::qsa_selection_capacity(s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const bool qsa_staging = !tp && qsa_bf16_layout(ss, s, cap) && qsa_qkv_lora(g, ss);
    const bool qsa_o_staging = !tp && qsa_o_lora(g, ss);
    // carve takes the LoRA route's FP32 span for the shared expert before the region (see its m.shared)
    if (sh_staging) f(T * (size_t) N * 4);
    // carve sizes this region as the max of the halves and then raises its selection batch while the
    // QSA half stays the smaller term; bytes_needed has to run the same loop, otherwise a MoE half
    // grown by the shared-expert LoRA route lets carve pick a bigger batch than this count models
    const uint64_t moe_bytes = moe_set_bytes(T, g.n_expert, fused_layout(T, true), fp4_fused_layout(T, true), sh_staging);
    const uint64_t others = std::max({gdn_set_bytes(T, need_yn, gdn_staging), moe_bytes,
                                      hc_set_bytes(T, g.hc_bf16, moe_bytes)});
    const bool qsa_bf = qsa_bf16_layout(ss, s, cap);
    int64_t sel = 256;
    while (sel * 2 <= std::min<int64_t>(4096, ((int64_t) T + 255) / 256 * 256) &&
           qsa_set_bytes(T, cap, max_blocks, sel * 2, 32, s, qsa_bf, qsa_staging, qsa_o_staging) <= others) sel *= 2;
    o.take<uint8_t>((size_t) std::max({others, qsa_set_bytes(T, cap, max_blocks, sel, 32, s, qsa_bf,
                                       qsa_staging, qsa_o_staging)}), ok);
    const MmqPlan& mp_bn = mmq_plan();
    const bool pure_stq_bn = mp_bn.stq_any && !mp_bn.fallback && !mp_bn.any && !mp_bn.mx8_any;
    if ((!tp && !pure_stq_bn) || mp_bn.fallback)
        for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(2 * FF * N, ok); o.take<uint16_t>(N * FF, ok); }
    if (mp_bn.any || mp_bn.mx8_any || mp_bn.stq_any) {
        const MmqPlan& mp = mp_bn;
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        if (!tp) {
            o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
            o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES, ok);
        }
    }
    if (!tp)
        for (int i = 0; i < ring_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    f(T * N);
    f((size_t) basalt::kernels::ple_hc_dim());
    basalt::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    if (stq.any) {
        o.take<float>((size_t) kStqPromptChunk * (size_t) stq.max_out, ok);
        o.take<float>((size_t) kStqPromptChunk * (size_t) stq.max_in, ok);
        o.take<uint8_t>(basalt::kernels::stq_prompt_scratch_bytes((int) kStqPromptChunk, stq.max_in, stq.max_ff), ok);
    }
    return o.used + kSizingSlack;
}

bool Prefill::layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source,
                          uint64_t* used, uint64_t* capacity, bool tp,
                          const core::WeightTable* wt, int64_t lb, int64_t le) {
    sync_dims(g);
    kernels::TpSync sync;
    Prefill p;
    if (tp) p.set_tp(&sync);
    Impl& m = *p.impl_;
    m.g = &g;
    m.ss = &ss;
    m.src = with_source ? reinterpret_cast<core::ExpertSource*>(alignof(std::max_align_t)) : nullptr;   // only tested for null
    m.stq_bounds = resolve_stq_bounds(g, wt, lb, le);
    m.has_dense_stq = m.stq_bounds.any;
    m.stq_chunk = m.has_dense_stq ? kStqPromptChunk : 0;
    const uint64_t cap = bytes_needed(g, ss, chunk, tp, wt, lb, le) - kSizingSlack;   // the layout must fit the count itself
    bool ok = true;
    Alloc o;
    o.base = reinterpret_cast<uint8_t*>(uint64_t{1} << 20);   // never dereferenced
    o.cap = cap;
    o.owned = &m.owned;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    ok = p.carve((size_t) chunk, &o) && ok;
    if (ok && m.has_dense_stq && (m.yn == nullptr || m.stq_out == nullptr || m.stq_x == nullptr)) ok = false;
    // the hc read that ends a MoE half sums the combine's inputs while it writes the row scales and the normed rows'
    // image: those must not alias them
    const size_t T = (size_t) chunk;
    const bool fp4_fz = fp4_fused_layout(T, m.src != nullptr);
    const auto span = [](const void* p, size_t bytes) {
        return std::pair<uintptr_t, uintptr_t>{(uintptr_t) p, (uintptr_t) p + (p != nullptr ? bytes : 0)};
    };
    const std::pair<uintptr_t, uintptr_t> written[] = {span(m.grs, T * HC * 4), span(m.xn16, T * D * 2)};
    const std::pair<uintptr_t, uintptr_t> read[] = {span(m.w, T * K * 4), span(m.slot_dev, T * K * 4),
                                                    span(m.Dm, dm_floats(T, fp4_fz) * 4),
                                                    span(m.shared, !tp && sh_lora_staging(g, ss) ? T * N * 4 : T * N * 2),
                                                    span(m.sg, T * 4)};
    for (const auto& a : written)
        for (const auto& b : read)
            if (a.first < b.second && b.first < a.second) ok = false;
    if (ok && tp) {
        // The BF16 residual and the three live mixed images must partition R.
        const auto r = span(m.R, T * D * 4);
        const auto mx = span(m.mixed, T * N * 4);
        const auto bf = span(m.mixed_bf, T * N * 2);
        const auto h = span(m.mixed_h, T * N * 2);
        if (mx.first != r.first + T * D * 2 || mx.second != bf.first || bf.second != h.first ||
            h.second != r.second || m.ring != 0) ok = false;
        const MmqPlan& mp = mmq_plan();
        if (mp.any || mp.mx8_any || mp.stq_any) {
            const auto gu = span(m.grp_gu, MMQ_GROUP * mp.gu_max + MMQ_TAIL);
            const auto dn = span(m.grp_d, MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES);
            const auto bo = span(m.bo, output_bytes(T, true));
            if (gu.first != bo.first || gu.second > dn.first || dn.second > bo.second) ok = false;
        }
    }
    if (used) *used = o.used;
    if (capacity) *capacity = cap;
    return ok && o.used <= cap;
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }
bool Prefill::uses_fused_fp4(int64_t rows) const { return fp4_fused_layout((size_t) rows, impl_->src != nullptr); }

}  // namespace basalt::prefill
