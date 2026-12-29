// src/models/inkling2/model.cpp - loads an Inkling 2 pack: every weight to the main card (with the layer split the later
// layers' to the second), the embedding to mapped host memory, then the context sized from what the weights leave.
#include "models/inkling2/model_internal.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/model.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "models/inkling2/loan_layout.hpp"
#include "models/inkling2/plan_charge.hpp"
#include "models/inkling2/prompt.hpp"
#include "models/inkling2/sizing.hpp"
#include "models/inkling2/walk.hpp"
#include "models/inkling2/wide_chunk.hpp"
#include "models/inkling2/peer_prefill_arena.hpp"

#include <array>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace basalt::models::inkling2 {
// the plan's batch width and a lone slot's window follow the kernels' widths (plan_charge.hpp is CUDA-free for its test)
static_assert(kPlanBatchRows == kBatchRows && kPlanSlotRows == kDecodeRows, "plan_charge.hpp follows kernels.hpp");
namespace {
constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
// what each session needs beside its caches (its logits, its windows' graphs) and what the card keeps free for the
// kernels' modules and the driver; what the sessions share once is charged by shared_bytes, whose fixed part and
// batch-width slab come from plan_charge.hpp
constexpr uint64_t kSessionMargin = 12 * kMiB;   // a session's small buffers and the allocator's rounding

// The fused projection rows of a layer: tensor suffix, first row, rows, needed on a full layer only.
struct ProjPart {
    const char* suffix;
    int row0, rows;
    bool full_only;
};
constexpr ProjPart kProjParts[] = {
    {"attn_q.weight", kOffQ, 3072, false},       {"attn_rel.weight", kOffR, 384, false},
    {"attn_gate.weight", kOffGate, 3072, false}, {"attn_sink.weight", kOffSink, 24, false},
    {"attn_k.weight", kRowK, 1024, false},       {"attn_k_conv_proj.weight", kRowK + kOffTaps, 32, true},
    {"attn_v.weight", kRowV, 1024, false},       {"attn_v_conv_proj.weight", kRowV + kOffTaps, 32, true},
};
const char* const kStreamNames[kStreams] = {"q", "k", "v", "ffn"};
}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, bool fp8, bool int8, bool nvfp4, int cut, int card) {
    // a visit's window caches, its four convolution rings, and the window's routed ids the copies' ranking keeps
    uint64_t own = kSessionMargin + 3ull * (uint64_t) g.n_layers * (uint64_t) g.n_expert * 4;
    for (const Visit& v : g.visits) {
        if ((cut > 0 && v.layer >= cut ? 1 : 0) != card) continue;
        if (g.swa[(size_t) v.layer]) own += visit_cache_bytes(g, v.layer, context, fp8, int8, nvfp4);
        own += (uint64_t) kConvRing * (2ull * kKvHeads * kHeadDim + 2ull * (uint64_t) g.n_embd) * 4;
        own += (uint64_t) kBatchRows * (uint64_t) g.n_used * 4;
    }
    return own;
}

uint64_t session_ring_bytes(const Geometry& g, int64_t context, bool fp8, bool int8, bool nvfp4, int cut, int card) {
    // the window caches and the four convolution rings of the visits on `card`: with the KV pool a fixed region of it
    uint64_t n = 0;
    for (const Visit& v : g.visits) {
        if ((cut > 0 && v.layer >= cut ? 1 : 0) != card) continue;
        if (g.swa[(size_t) v.layer]) n += visit_cache_bytes(g, v.layer, context, fp8, int8, nvfp4);
        n += (uint64_t) kConvRing * (2ull * kKvHeads * kHeadDim + 2ull * (uint64_t) g.n_embd) * 4;
    }
    return n;
}

uint64_t pool_bytes(const Geometry& g, int64_t positions, bool fp8, bool int8, bool nvfp4, uint64_t gran, int cut, int card) {
    const uint64_t cells = (uint64_t) kKvHeads * kv_cache_row_bytes(fp8, int8, nvfp4) * (uint64_t) positions;
    uint64_t n = 0;
    for (const Visit& v : g.visits)
        if (!g.swa[(size_t) v.layer] && (cut > 0 && v.layer >= cut ? 1 : 0) == card) n += 2 * ((cells + gran - 1) / gran * gran);
    return n;
}

core::KvFloorShape kv_floor_shape(const Geometry& g, int64_t context, bool fp8, bool int8, bool nvfp4, uint64_t gran, int cut, int card,
                                  int slots, const std::string& label) {
    const uint64_t ring = session_ring_bytes(g, context, fp8, int8, nvfp4, cut, card);
    core::KvFloorShape s;
    s.label = label;
    s.plan.slots = std::max(slots, 1);
    s.plan.context = context;
    s.plan.conv = [=](int64_t positions) { return pool_bytes(g, positions, fp8, int8, nvfp4, gran, cut, card) + ring; };
    return s;
}

std::string floor_fit_refusal(int64_t floor, const core::KvFloorShape& shape, int64_t fit) {
    if (fit < 0)
        return core::refuse_settings("--max-running " + std::to_string(shape.plan.slots) + " with --max-context " + std::to_string(shape.plan.context) +
                                     " does not fit even without a KV floor; lower --max-running or --max-context");
    return core::kv_floor_refusal(floor, {{shape.label, shape.plan, shape.plan.bytes(fit)}});
}

uint64_t shared_bytes(const Geometry& g, bool drafter, bool head, int sessions) {
    // a lone slot never fills the batch width, so it is not charged the slab that width needs
    const int rows = plan_batch_rows(sessions);
    return kSharedFixedMiB * kPlanMiB + shared_batch_slab(sessions) + prompt_bytes(g, drafter) +
           (drafter ? dspark_tap_bytes(rows) + (32ull << 20) : 0) +   // PROMPT, DSPARK HOOKS
           (head ? kernels::sampler_wide_bytes((int) g.n_vocab) : 0);
}

InklingModel::InklingModel() = default;

InklingModel::~InklingModel() {
    // an upload that may still run keeps everything it reads or writes (and the stream it runs on)
    if (!drain_loan_upload() || loan_stuck_) return;
    if (loan_event_) cudaEventDestroy((cudaEvent_t) loan_event_);
    if (loan_stream_) cudaStreamDestroy((cudaStream_t) loan_stream_);
    peer_.reset();
    for (const auto& [d, p] : peer_bufs_) {
        cudaSetDevice(d);
        cudaFree(p);
    }
    if (!peer_bufs_.empty()) cudaSetDevice(device_);
    for (void* p : dev_) cudaFree(p);
    for (size_t g = 0; g < copy_maps_.size(); ++g) core::vmm::unmap(copies_va_ + g * copy_lay_.gran, copy_lay_.gran, copy_maps_[g]);
    if (copies_va_) core::vmm::release_range(copies_va_, copy_reserved_);
    if (loan_stage_) {
        core::vmm::unmap_only(loan_stage_, loan_stage_bytes_);
        core::vmm::release_range(loan_stage_, loan_stage_bytes_);
    }
    if (loan_addr_) cudaFreeHost(loan_addr_);
    release_expert_ranges();
    for (unsigned long long h : staging_) core::vmm::release(h);
    if (spill_host_) (void) free_spill_host(spill_host_, spill_host_pinned_);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

float* InklingModel::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err,
                           float* dst) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of the expected size" : " is missing");
        return nullptr;
    }
    void* p = dst;
    if (!p) {
        if (cudaMalloc(&p, t->bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return nullptr;
        }
        dev_.push_back(p);
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = ldev_;
    reads.add(it);
    return static_cast<float*>(p);
}

uint16_t* InklingModel::small_bf16(const std::string& name, uint64_t values, core::LoadPlan& reads, int file, std::string& err,
                                   uint16_t* dst) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != values * 2) {
        err = name + (t ? " is not BF16 of the expected size" : " is missing");
        return nullptr;
    }
    void* p = dst;
    if (!p) {
        if (cudaMalloc(&p, t->bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return nullptr;
        }
        dev_.push_back(p);
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = ldev_;
    reads.add(it);
    return static_cast<uint16_t*>(p);
}

model::Result InklingModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                 std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "inkling2: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "inkling2: " + err};
    flags_ = req;
    // one slot's window graphs: a slot beside it counts its own as it takes a conversation (Session::ensure_positions)
    elastic_keep_ = inkling2::elastic_keep(1, batch_graphs_bytes(std::max(req.sessions, 1)), driver_floor());
    {
        const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib,
                                                                           models::kInkling2Reserve.mib, (int) (driver_floor() / kMiB));
        program::log_vram_reserve("basalt inkling2", reserve);
        spare_ = reserve.how == program::VramReserve::How::Default ? 0 : (uint64_t) reserve.mib * kMiB;   // (0: each step's own default)
    }
    cudaGetDevice(&device_);
    ldev_ = device_;
    fp8_ = req.kv == "fp8";
    nvfp4_ = req.kv == "nvfp4";
    const Geometry& g = pack_.geo;
    desc_.arch = "inkling2";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "inkling2: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    auto device_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    const uint64_t n_embd = (uint64_t) g.n_embd, n_vocab = (uint64_t) g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (or in VRAM when host pinning fails,
    // e.g. under WSL2's ~1 GiB pinned budget)
    {
        const TensorRef* t = pack_.find("token_embd.weight");
        if (!t || t->type != kTypeBF16 || t->bytes != n_vocab * n_embd * 2) return fail("token_embd.weight is not BF16 [n_embd][n_vocab]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt inkling2", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    // the head: the pack's BF16 rows rounded to Q8_0 as they load
    {
        const TensorRef* t = pack_.find("output.weight");
        if (!t || t->type != kTypeBF16 || t->bytes != n_vocab * n_embd * 2) return fail("output.weight is not BF16 [n_embd][n_vocab]");
        if (!(head_ = device_buf(n_vocab * kQ8Row))) return fail("out of device memory loading the head");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = head_;
        it.device = device_;
        it.conv = core::Conv::Bf16ToQ8_0;
        reads.add(it);
    }
    if (!(embed_norm_ = small("token_embd_norm.weight", n_embd, reads, file, err)) ||
        !(output_norm_ = small("output_norm.weight", n_embd, reads, file, err)) ||
        !(output_query_ = small("output_res_query.weight", n_embd, reads, file, err)))
        return fail(err);

    uint64_t dense = n_vocab * kQ8Row, experts = 0;
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    // two cards (gpu-mode split): the layer split's cut from the shares (model/multi_gpu.hpp)
    if (req.gpus.mode == program::GpuMode::Split)
        if (model::Result r = plan_cards(req); !r.ok()) return r;
    // the loop's message queries of every core layer in one array on each card that runs a core layer: a pass's messages
    // are one launch
    const uint64_t msg_floats = (uint64_t) kStreams * n_embd;
    for (int c = 0; c < cards(); ++c) {
        bool runs = false;
        for (int l = g.loop_start; l < g.loop_end; ++l) runs = runs || card_of(l) == c;
        if (!runs) continue;
        cudaSetDevice(card_device(c));
        if (!(msg_queries_[c] = reinterpret_cast<float*>(device_buf((uint64_t) (g.loop_end - g.loop_start) * msg_floats * 4))))
            return fail("out of device memory loading the loop's message queries");
    }
    // A pack converted with --trunk bf16 carries the fused projections in BF16. The pack says so itself — the probe is
    // the first layer's q rows — and decode may then read them as they are (session_forward.cpp), while every other path keeps
    // the Q8_0 copy the loader rounds from the same tensor.
    trunk_bf16_ = trunk_bf16(pack_);
    if (trunk_bf16_) log::info("basalt inkling2", "trunk: BF16 in the pack, decode reads it as BF16");
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        ldev_ = card_device(card_of(l));   // the layer's weights on its card
        cudaSetDevice(ldev_);
        const bool full = !g.swa[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        // the fused projection
        if (!(w.proj = device_buf((uint64_t) kProj * kQ8Row))) return fail("out of device memory loading layer " + std::to_string(l));
        cudaMemset(w.proj, 0, (size_t) kProj * kQ8Row);
        if (trunk_bf16_ && !(w.proj_bf16 = reinterpret_cast<uint16_t*>(device_buf((uint64_t) kProj * kWidth * 2))))
            return fail("out of device memory loading the BF16 trunk of layer " + std::to_string(l));
        if (w.proj_bf16 != nullptr) cudaMemset(w.proj_bf16, 0, (size_t) kProj * kWidth * 2);
        for (const ProjPart& part : kProjParts) {
            if (part.full_only && !full) continue;
            const TensorRef* t = pack_.find(b + part.suffix);
            // A pack converted with --trunk bf16 carries the fused projections in BF16: keep the rows as they are for
            // decode and round the Q8_0 copy every other path reads.
            const bool bf16_rows = t != nullptr && t->type == kTypeBF16 &&
                                   t->bytes == (uint64_t) part.rows * kWidth * 2;
            if (!bf16_rows && (!t || t->type != kTypeQ8_0 || t->bytes != (uint64_t) part.rows * kQ8Row))
                return fail(b + part.suffix + (t ? " is not Q8_0 or BF16 of the expected rows" : " is missing"));
            core::LoadItem it;
            it.file = file;
            it.off = t->offset;
            it.bytes = t->bytes;
            it.dev = w.proj + (uint64_t) part.row0 * kQ8Row;
            it.device = ldev_;
            if (bf16_rows) it.conv = core::Conv::Bf16ToQ8_0;
            reads.add(it);
            if (bf16_rows && w.proj_bf16 != nullptr) {
                core::LoadItem ib = it;
                ib.dev = reinterpret_cast<uint8_t*>(w.proj_bf16) + (uint64_t) part.row0 * kWidth * 2;
                ib.conv = core::Conv::Copy;
                reads.add(ib);
            }
        }
        {
            const TensorRef* t = pack_.find(b + "attn_output.weight");
            const uint64_t want = n_embd * (3072 / 32 * 34);
            const bool out_bf16 = t != nullptr && t->type == kTypeBF16 && t->bytes == (uint64_t) 3072 * n_embd * 2;
            if (!out_bf16 && (!t || t->type != kTypeQ8_0 || t->bytes != want))
                return fail(b + "attn_output.weight is not Q8_0 or BF16 [3072][n_embd]");
            if (!(w.out = device_buf(want))) return fail("out of device memory loading layer " + std::to_string(l));
            core::LoadItem it;
            it.file = file;
            it.off = t->offset;
            it.bytes = t->bytes;
            it.dev = w.out;
            it.device = ldev_;
            if (out_bf16) it.conv = core::Conv::Bf16ToQ8_0;
            reads.add(it);
        }
        const uint64_t q_sc_b = prefill::q8::scale_plane_bytes(kProjQ, (int64_t) n_embd);
        const uint64_t kv_sc_b = prefill::q8::scale_plane_bytes(kProjKV, (int64_t) n_embd);
        const uint64_t o_sc_b = prefill::q8::scale_plane_bytes((int64_t) n_embd, 3072);
        if (!(w.proj_q_sc_t = reinterpret_cast<uint16_t*>(device_buf(q_sc_b))) ||
            !(w.proj_k_sc_t = reinterpret_cast<uint16_t*>(device_buf(kv_sc_b))) ||
            !(w.proj_v_sc_t = reinterpret_cast<uint16_t*>(device_buf(kv_sc_b))) ||
            !(w.out_sc_t = reinterpret_cast<uint16_t*>(device_buf(o_sc_b))))
            return fail("out of device memory loading layer " + std::to_string(l) + " scale planes");
        dense += (uint64_t) kProj * kQ8Row + n_embd * (3072 / 32 * 34) + q_sc_b + 2 * kv_sc_b + o_sc_b;
        if (w.proj_bf16 != nullptr) dense += (uint64_t) kProj * kWidth * 2;   // the trunk's BF16 copy, beside the Q8_0 one
        auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, file, err); };
        if (full) {
            if (!(w.q_norm = S("attn_q_inp_norm.weight", n_embd)) || !(w.k_norm = S("attn_k_inp_norm.weight", n_embd)) ||
                !(w.v_norm = S("attn_v_inp_norm.weight", n_embd)))
                return fail(err);
        } else if (!(w.attn_norm = S("attn_norm.weight", n_embd))) {
            return fail(err);
        }
        if (!(w.q_clip = S("attn_q_clip.weight", kHeads * kHeadDim)) || !(w.r_clip = S("attn_rel_clip.weight", kHeads * kRel)) ||
            !(w.rel_table = S("attn_rel_bias.weight", kRel * kExtent)) || !(w.k_conv = S("attn_k_conv.weight", 1024 * kConv)) ||
            !(w.v_conv = S("attn_v_conv.weight", 1024 * kConv)) || !(w.attn_post_conv = S("attn_post_conv.weight", n_embd * kConv)) ||
            !(w.ffn_post_conv = S("ffn_post_conv.weight", n_embd * kConv)) || !(w.ffn_query = S("ffn_res_query.weight", n_embd)) ||
            !(w.ffn_norm = S("ffn_norm.weight", n_embd)) ||
            !(w.router = S("ffn_gate_inp.weight", (uint64_t) g.n_expert * n_embd)) ||
            !(w.router_bias = S("exp_probs_b.bias", (uint64_t) g.n_expert)))
            return fail(err);
        if (l > 0 && !(w.attn_query = S("attn_res_query.weight", (full ? 3 : 1) * n_embd))) return fail(err);
        if (g.looped(l)) {
            for (int c = 0; c < cards(); ++c) {   // into the other card's array too, when it runs a core layer
                if (c == card_of(l) || !msg_queries_[c]) continue;
                ldev_ = card_device(c);
                if (!small(b + "loop_msg_query.weight", msg_floats, reads, file, err, msg_queries_[c] + (uint64_t) (l - g.loop_start) * msg_floats))
                    return fail(err);
            }
            ldev_ = card_device(card_of(l));
            if (!(w.msg_query = small(b + "loop_msg_query.weight", msg_floats, reads, file, err,
                                      msg_queries_[card_of(l)] + (uint64_t) (l - g.loop_start) * msg_floats)))
                return fail(err);
            const uint64_t rank = (uint64_t) g.gate_rank;
            for (int s = 0; s < kStreams; ++s) {
                const std::string c = b + "loop_" + kStreamNames[s] + "_ctrl_";
                if (!(w.ctrl_down[s] = small_bf16(c + "down.weight", rank * 2 * n_embd, reads, file, err))) return fail(err);
                uint16_t* gf = reinterpret_cast<uint16_t*>(device_buf(2 * n_embd * rank * 2));
                if (!gf) return fail("out of device memory loading layer " + std::to_string(l));
                if (!small_bf16(c + "gain.weight", n_embd * rank, reads, file, err, gf) ||
                    !small_bf16(c + "forget.weight", n_embd * rank, reads, file, err, gf + n_embd * rank))
                    return fail(err);
                w.ctrl_gf[s] = gf;
            }
        }
        // the experts' layout; they load once the context has said how many stay on the card
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const bool iq_gu = el.gu_type == GGML_TYPE_IQ1_S || el.gu_type == GGML_TYPE_IQ2_XXS ||
                           el.gu_type == GGML_TYPE_IQ2_XS || el.gu_type == GGML_TYPE_IQ2_S;
        if ((el.gu_type == GGML_TYPE_NVFP4) != (el.d_type == GGML_TYPE_NVFP4) &&
            !(iq_gu && el.d_type == GGML_TYPE_NVFP4))
            return fail("layer " + std::to_string(l) + ": prefill requires NVFP4 on all three projections, "
                        "or an IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S gate/up with NVFP4 down");
        if (!basalt::kernels::native_expert_supported(el.gu_type, el.d_type, g.n_embd, g.n_ff_exp))
            return fail("layer " + std::to_string(l) + ": no grouped expert kernels for gate/up type " +
                        std::to_string(el.gu_type) + ", down type " + std::to_string(el.d_type));
        w.gu_type = el.gu_type;
        w.d_type = el.d_type;
        w.blob_bytes = el.blob_bytes;
        w.expert_stride = expert_stride(el.gu_type, el.d_type, el.blob_bytes);
    }
    ldev_ = device_;
    cudaSetDevice(device_);
    fp8_ = req.kv == "fp8";
    int8_ = req.kv == "int8";
    nvfp4_ = req.kv == "nvfp4";
    // DSPARK HOOK: the drafter's weights (none with --spec 1), before the context is sized from what the weights leave
    if (req.spec >= 2)
        if (model::Result r = dspark_plan(pack_, reads, file, device_, dspark_); !r.ok()) return r;

    // [vision] the image encoder staged before the context is sized; it keeps none of the card: a request's pictures borrow
    // their region from the experts (lend_room) and give it back (refill). What staging leaves on the card (the encoder's
    // kernels, stream and product handle) comes out of the card's spare, which is there for the kernels' modules.
    uint64_t vision_modules = 0;
    if (req.vision) {
        size_t before = 0, after = 0, total_b = 0;
        basalt::core::gpu_mem_info(&before, &total_b);
        if (!vis_.stage(pack_.vision, g.n_embd, err)) return fail("vision: " + err);
        basalt::core::gpu_mem_info(&after, &total_b);
        vision_modules = std::min<uint64_t>(before > after ? before - after : 0, kCardSpare / 4);
        vis_.set_lender({[this](uint64_t bytes, std::string& e) { return lend_room(bytes, e); }, [this] { refill(); }});
        basalt::log::info("basalt inkling2", "image encoder: %.2f GiB staged in page-locked RAM, 0 GiB of the card kept for it (its "
                          "kernels' %.0f MiB inside the card's spare; a request's pictures borrow up to %.2f GiB of expert memory "
                          "and give it back)",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB);
    }

    // the context: every session reaches the whole --max-context, its full visits' cells backed from the card's KV pool as
    // its conversation grows; the pool is what the weights, the sessions' own buffers and the card's spare leave, at least
    // one session at the whole context or every session at its first granule, whichever is more
    {
        const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
        if (want < 1024 || (g.context_length > 0 && want > g.context_length))
            return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
        // the spare the sessions are sized against: the asked reserve (--vram-reserve-mib, the card's own otherwise),
        // less what the image encoder staged on the card (its kernels' modules, capped at a quarter of the card's spare)
        const uint64_t spare_base = spare_ ? spare_ : kCardSpare;
        const uint64_t spare = spare_base > vision_modules ? spare_base - vision_modules : 0;   // [vision]
        // the slots: --max-running's count, fewer when the card cannot hold them beside one conversation of the whole context
        int n_sess = std::max(req.sessions, 1);
        if (!core::vmm::supported()) return fail("the KV pool needs virtual memory management, which this card does not offer");
        const uint64_t gran = core::vmm::granularity();
        // DSPARK HOOK: a session's drafter beside its own buffers, its full layers' cells in the main card's pool
        // with the pool a session's rings are a fixed region of it (ring_on), mapped while it holds a conversation
        const auto ring_on = [&](int c) { return session_ring_bytes(g, want, fp8_, int8_, nvfp4_, cut_, c); };
        const auto own_on = [&](int c) {
            return session_bytes(g, want, fp8_, int8_, nvfp4_, cut_, c) - ring_on(c) + (c == 0 && dspark_ ? dspark_session_bytes(pack_) : 0);
        };
        // a pool of `positions` positions of one session (its granules rounded as `round` says)
        const auto one_on = [&](int c, int64_t positions, uint64_t round) {
            return pool_bytes(g, positions, fp8_, int8_, nvfp4_, round, cut_, c) + (c == 0 && dspark_ ? dspark_pool_bytes(pack_, positions, round, drafter_int8()) : 0);
        };
        // the least pool: one session at the whole context with its rings (the pool takes what is left after the experts, and
        // the card's idle room holds expert copies that give way as caches grow; a conversation beyond the pool waits for room
        // or is refused)
        const auto pool_at = [&](int c, int64_t positions) { return one_on(c, positions, gran) + ring_on(c); };
        // --kv-pool full|N: the floor held from start (card c's pages, kv_floor_shape), which the pool is at least; it is
        // sized for the slots asked
        const auto held_shape = [&](int c) {
            return kv_floor_shape(g, want, fp8_, int8_, nvfp4_, gran, cut_, c, std::max(req.sessions, 1),
                                  cards() > 1 ? "CUDA" + std::to_string(card_device(c)) : std::string());
        };
        // The drafter backs its own pages, but charges the same pool as the target.
        // Budget both for every promised slot. Only target pages belong in the reservoir.
        const auto floor_shape = [&](int c) {
            auto shape = held_shape(c);
            shape.plan.conv = [&, c](int64_t positions) { return pool_at(c, positions); };
            return shape;
        };
        int64_t floor_tok = req.kv_floor;   // the floor the placement is sized for (floor_fit below tries smaller ones)
        const auto floor_on = [&](int c) { return core::kv_floor_size(floor_tok, n_sess, want, floor_shape(c).plan.conv); };
        const auto pool_on = [&](int c) { return std::max(pool_at(c, want), floor_on(c)); };
        // Q8 block buffers the drafter holds until attach() -> finish() folds them to NVFP4 planes. Counted only without a KV
        // floor (floor_tok == 0): plan() then maps no pool pages before finish().
        const auto reclaim_on = [&](int c) -> uint64_t {
            return c == 0 && dspark_ && floor_tok == 0 ? dspark_->fold_reclaim_bytes() : 0;
        };
        // a position's bytes in card c's pool, granules aside
        const auto per_on = [&](int c) { return one_on(c, 2, 1) - one_on(c, 1, 1); };
        // what card c keeps beside its pool: the sessions' own buffers, what they share and the spare
        const auto kept_on = [&](int c) {
            return own_on(c) * (uint64_t) n_sess +
                   (c == 0 ? shared_bytes(g, dspark_ != nullptr, true, n_sess) + batch_graphs_bytes(n_sess) + spare
                           : shared_bytes(g, false, false, n_sess) + kCardSpare);
        };
        // the pool's least is one conversation of the whole context; a floor past what is left is hold_kv_floor's refusal
        const auto size_pool = [&](int c, uint64_t free_b) -> model::Result {
            const uint64_t kept = kept_on(c);
            const uint64_t least = pool_at(c, want);
            if (free_b < kept + least) {
                const uint64_t per = per_on(c);
                const uint64_t room = free_b > kept ? free_b - kept : 0;
                return {model::Status::Error, "inkling2: --max-context " + std::to_string(want) + " with " + std::to_string(n_sess) +
                                                  " slot" + (n_sess == 1 ? "" : "s") + " needs a KV pool of " + std::to_string(least >> 20) +
                                                  " MiB on CUDA" + std::to_string(card_device(c)) + "; " + std::to_string(room >> 20) +
                                                  " MiB are left beside the weights and the slots' own buffers (about " +
                                                  std::to_string(per ? room / per : 0) + " positions" +
                                                  (fp8_ || int8_ || nvfp4_ ? ")" : "; --kv fp8 halves a position's bytes)")};
            }
            kv_pool_[c].pool.set_budget(free_b - kept);
            if (floor_tok != 0) {
                core::OnDevice here(card_device(c));
                std::string e;
                if (floor_on(c) > free_b - kept) {
                    auto shape = floor_shape(c);
                    shape.plan.slots = n_sess;
                    return {model::Status::Error, core::kv_floor_refusal(floor_tok, {{shape.label, shape.plan, free_b - kept}})};
                }
                if (!core::hold_kv_floor(kv_pool_[c], floor_tok, held_shape(c), kv_pool_[c].pool.budget(), e)) return {model::Status::Error, e};
            }
            return {};
        };
        if (cut_ > 0) {   // the layer split: each card holds its layers' experts (no spill), checked once they are placed
            if (req.expert_cache > 0) return fail("--expert-cache takes one card; the layer split keeps every expert on its card");
            if (model::Result r = load_experts(reads, file, experts); !r.ok()) return r;
            std::array<uint64_t, 2> fb{};
            for (int c = 0; c < 2; ++c) {
                cudaSetDevice(card_device(c));
                size_t f = 0, tb = 0;
                basalt::core::gpu_mem_info(&f, &tb);
                fb[(size_t) c] = f;
            }
            cudaSetDevice(device_);
            // a floor past either card's room is refused with the count both cards hold, once the context itself fits
            if (req.kv_floor != 0 && fb[0] >= kept_on(0) + pool_at(0, want) && fb[1] >= kept_on(1) + pool_at(1, want)) {
                std::vector<model::KvFloorAt> rooms;
                for (int c = 0; c < 2; ++c) rooms.push_back({floor_shape(c), fb[(size_t) c] - kept_on(c)});
                std::vector<model::KvFloorLaid> laid;
                if (const std::string e = model::plan_kv_floor(req.kv_floor, rooms, laid); !e.empty()) return {model::Status::Error, e};
            }
            for (int c = 0; c < 2; ++c) {
                cudaSetDevice(card_device(c));
                if (model::Result r = size_pool(c, fb[(size_t) c] + reclaim_on(c)); !r.ok()) {
                    cudaSetDevice(device_);
                    return r;
                }
            }
            cudaSetDevice(device_);
            ctx_ = want;
        } else {
        // the experts: all on the card when they fit beside the slots' own buffers and the least pool; else the least routed
        // go to RAM, just enough (spill.hpp). --expert-cache N keeps at most N on the card (a diagnostic).
        {
            size_t free_b = 0, total_b = 0;
            if (const cudaError_t e = basalt::core::gpu_mem_info(&free_b, &total_b); e != cudaSuccess)
                return fail(std::string("cannot read the card's memory: ") + cudaGetErrorString(e));
            std::vector<uint64_t> stride;
            for (const LayerWeights& w : layers_) stride.push_back(w.expert_stride);
            const bool vmm = core::vmm::supported();
            const uint64_t vg = vmm ? core::vmm::granularity() : 0;
            uint64_t full = 0;
            std::vector<uint64_t> resident;   // [layer] what load_experts maps for a layer that keeps every expert
            resident.reserve((size_t) g.n_layers);
            for (int l = 0; l < g.n_layers; ++l) {
                const ExpertLayer& el = pack_.experts[(size_t) l];
                const uint64_t eb = (uint64_t) g.n_expert * stride[(size_t) l];
                const uint64_t past = std::max<uint64_t>(
                    16, std::max(prefill::mmq::read_past_bytes(el.gu_type, g.n_embd),
                                 prefill::mmq::read_past_bytes(el.d_type, g.n_ff_exp)));
                resident.push_back(vg ? (eb + past + vg - 1) / vg * vg : eb + past);
                full += resident.back();
            }
            // include the margin for tables, maps and driver rounding before deciding whether anything must spill: it
            // follows the bytes the pool backs, so a small run is not charged a big card's figure
            const auto short_now = [&] {
                const uint64_t want_b = full + kept_on(0) + pool_on(0) + (vmm ? vmm_margin(pool_on(0)) : 0);
                const uint64_t avail_b = free_b + reclaim_on(0);
                return want_b > avail_b ? want_b - avail_b : 0;
            };
            const int64_t keep = req.expert_cache > 0 ? req.expert_cache : -1;
            std::vector<std::pair<int32_t, int32_t>> rank;
            std::vector<int> visits((size_t) g.n_layers, 0);
            for (const Visit& v : g.visits) ++visits[(size_t) v.layer];
            if (vmm && (short_now() > 0 || keep >= 0) && !req.expert_profile.empty()) {
                uint64_t pb = 0;
                int64_t slots = 0;
                if (!platform::file_size(req.expert_profile, pb) ||
                    !core::read_expert_profile(core::FileRange{req.expert_profile, 0, pb}, g.n_layers, g.n_expert, rank, slots, err))
                    return fail("expert profile " + req.expert_profile + ": " + err);
            }
            // one conversation of the whole context comes first and the slots past it take what is left, as vLLM admits by
            // free blocks under max_num_seqs: the most slots, up to the asked count, whose own buffers and shared batch
            // buffers fit beside it with the experts that must leave in RAM. A start that fits one slot never fails for more.
            const auto fits = [&](int n) {
                n_sess = n;
                const uint64_t need = short_now();
                if (need == 0) return true;
                SpillPlan probe;
                std::string probe_err;
                return vmm && plan_spill(g.n_layers, g.n_expert, stride, vg, rank, need, keep, probe, probe_err, visits, resident);
            };
            const int asked = n_sess;
            // the floor's refusal beside `slots` slots: the largest count of tokens whose floor fits them, the experts spilled
            // as far as they go (floor_fit); the floor asked is put back
            const auto floor_refusal = [&](int slots) -> model::Result {
                const int64_t kept_floor = floor_tok;
                core::KvFloorShape shape = floor_shape(0);
                shape.plan.slots = slots;
                const int64_t fit = floor_fit(shape, [&](int64_t count) { return floor_tok = count, fits(slots); });
                floor_tok = kept_floor;
                n_sess = slots;
                return {model::Status::Error, floor_fit_refusal(req.kv_floor, shape, fit)};
            };
            if (asked > 1 && !fits(asked)) {
                int lo = 1, hi = asked - 1;   // the most that fit; 1 when none past the first does (that start's own error)
                while (lo < hi) {
                    const int mid = lo + (hi - lo + 1) / 2;
                    if (fits(mid)) lo = mid;
                    else hi = mid - 1;
                }
                // a floor is never cut with the slots: one that would hold less on fewer slots (full, or more tokens than
                // they hold) is refused with the numbers for the slots asked
                if (req.kv_floor != 0 && core::kv_floor_size(req.kv_floor, lo, want, floor_shape(0).plan.conv) <
                                             core::kv_floor_size(req.kv_floor, asked, want, floor_shape(0).plan.conv))
                    return floor_refusal(asked);
                if (fits(lo))
                    basalt::log::warn("basalt inkling2", "slots: %d of the %d --max-running allows fit beside one conversation of "
                                      "--max-context %lld on CUDA%d; the rest are not made",
                                      lo, asked, (long long) want, device_);
                n_sess = lo;
            }
            n_sess = std::max(n_sess, 1);
            flags_.sessions = n_sess;   // sessions(): the slots made
            elastic_keep_ = inkling2::elastic_keep(1, batch_graphs_bytes(n_sess), driver_floor());
            const bool adaptive = keep < 0 && req.gpus.mode == program::GpuMode::One && req.gpus.cards.size() <= 1 && vmm;
            uint64_t short_b = short_now();
            const size_t first_buffer = dev_.size();
            for (int attempt = 0;; ++attempt) {
                basalt::log::info("basalt inkling2", "card plan: %.2f GiB free; experts %.2f GiB, the slots' own %.2f GiB (%.1f MiB each), "
                                  "shared and spare %.2f GiB, the least pool %.2f GiB",
                                  (double) free_b / (double) kGiB, (double) full / (double) kGiB,
                                  (double) (own_on(0) * (uint64_t) n_sess) / (double) kGiB, (double) own_on(0) / (double) kMiB,
                                  (double) (kept_on(0) - own_on(0) * (uint64_t) n_sess) / (double) kGiB, (double) pool_on(0) / (double) kGiB);
                if (short_b > 0 || keep >= 0) {
                    if (!vmm) return fail("the experts do not fit beside the context and this card has no virtual memory management");
                    if (!plan_spill(g.n_layers, g.n_expert, stride, vg, rank, short_b, keep, spill_, err, visits, resident)) {
                        // a floor that the context alone does not need: its own refusal
                        if (req.kv_floor != 0 && floor_on(0) > pool_at(0, want)) return floor_refusal(n_sess);
                        // say what would fit: with every expert in RAM the card keeps the staging and the slots, and the pool
                        // and its margin must fit what is left
                        const uint64_t kept = kept_on(0);
                        const uint64_t avail_b = free_b + reclaim_on(0);
                        const uint64_t room = avail_b > kept + spill_.device ? avail_b - kept - spill_.device : 0;
                        const int64_t step = 1024;
                        const int64_t fits = fit_context(want, room, step, [&](int64_t positions) { return pool_at(0, positions); });
                        std::string hint = " (--max-context " + std::to_string(want) + ")";
                        if (fits >= step && fits < want) hint += "; --max-context " + std::to_string(fits) + " fits";
                        return fail(err + hint);
                    }
                    has_spill_ = spill_.any();
                    if (has_spill_) {
                        heat_.start((size_t) g.n_layers * g.n_expert, g.n_expert, spill_.ram, visits);
                        uint64_t ram = 0;
                        for (int l = 0; l < g.n_layers; ++l) ram += (uint64_t) spill_.n_spill[(size_t) l] * stride[(size_t) l];
                        basalt::log::info("basalt inkling2",
                                          "experts: %lld of %lld in RAM (%.2f GiB, the least routed%s), %.2f GiB on the card with %.0f MiB of "
                                          "prompt staging, so --max-context %lld fits",
                                          (long long) spill_.spilled, (long long) g.n_layers * g.n_expert, (double) ram / (double) kGiB,
                                          rank.empty() ? ", no profile" : " by the profile", (double) spill_.device / (double) kGiB,
                                          (double) spill_.staging / (double) kMiB, (long long) want);
                    }
                }
                if (req.gpus.mode == program::GpuMode::Peer && req.gpus.cards.size() > 1) {   // the second card takes the hottest of what spilled
                    if (!peer_open(req.gpus, err)) return {model::Status::Error, err};
                    int64_t held = 0;
                    for (int n : peer_n_) held += n;
                    basalt::log::info("basalt inkling2", "gpu-mode peer: %lld of the %lld experts in RAM are on CUDA%d (%.2f GiB), %lld stay on the CPU",
                                      (long long) held, (long long) spill_.spilled, peer_->device(), (double) peer_bytes_ / (double) kGiB,
                                      (long long) (spill_.spilled - held));
                }
                compute_prefill_arena_();
                if (!adaptive) {
                    if (model::Result r = load_experts(reads, file, experts); !r.ok()) return r;
                    if (const cudaError_t e = basalt::core::gpu_mem_info(&free_b, &total_b); e != cudaSuccess)
                        return fail(std::string("cannot read the card's memory: ") + cudaGetErrorString(e));
                    if (model::Result r = size_pool(0, free_b + reclaim_on(0)); !r.ok()) return r;
                    break;
                }
                core::LoadPlan expert_reads;
                const int expert_file = expert_reads.file_fd(fd_);
                if (model::Result r = load_experts(expert_reads, expert_file, experts); !r.ok()) return r;
                if (const cudaError_t e = basalt::core::gpu_mem_info(&free_b, &total_b); e != cudaSuccess)
                    return fail(std::string("cannot read the card's memory: ") + cudaGetErrorString(e));
                const model::Result budget = size_pool(0, free_b + reclaim_on(0));
                if (budget.ok()) {
                    reads.append(expert_reads);
                    break;
                }
                if (attempt == 3) return budget;
                const uint64_t need_b = kept_on(0) + pool_on(0), avail_b = free_b + reclaim_on(0);
                const uint64_t shortfall = need_b > avail_b ? need_b - avail_b : 0;
                short_b = retry_spill_need(full, has_spill_ ? spill_.device : full, shortfall, pool_on(0));
                basalt::log::warn("basalt inkling2",
                                  "startup placement: %llu MiB short beside the requested context; replanning fixed experts (%d/3)",
                                  (unsigned long long) ((shortfall + kMiB - 1) / kMiB), attempt + 1);
                expert_reads = {};
                if (model::Result r = discard_start_experts(first_buffer); !r.ok()) return r;
                experts = 0;
                if (const cudaError_t e = basalt::core::gpu_mem_info(&free_b, &total_b); e != cudaSuccess)
                    return fail(std::string("cannot read the card's memory after cleanup: ") + cudaGetErrorString(e));
                short_b = std::max(short_b, short_now());
                if (rank.empty() && !req.expert_profile.empty()) {
                    uint64_t pb = 0;
                    int64_t slots = 0;
                    if (!platform::file_size(req.expert_profile, pb) ||
                        !core::read_expert_profile(core::FileRange{req.expert_profile, 0, pb}, g.n_layers, g.n_expert, rank, slots, err))
                        return fail("expert profile " + req.expert_profile + ": " + err);
                }
            }
        }
        ctx_ = want;
        }
        // the sampler's list for a request without a top-k limit (top_k 0 or above 64), counted in the first card's shared
        // bytes: made now, so no request allocates it beside a full pool
        if (!kernels::sampler_wide_reserve((int) g.n_vocab, nullptr))
            return fail("out of device memory for the sampler's list (" + std::to_string(kernels::sampler_wide_bytes((int) g.n_vocab) >> 20) +
                        " MiB)");
        for (int c = 0; c < cards(); ++c)
            {
                // the positions a slot backs when `slots` slots back as many and the rest one granule each, the caches'
                // granules counted whole (each grow maps a granule of every cache, the drafter's rings too)
                const auto reach = [&](int64_t slots) {
                    int64_t lo = 0, hi = want;
                    while (lo < hi) {
                        const int64_t mid = lo + (hi - lo + 1) / 2;
                        if ((uint64_t) slots * (one_on(c, mid, gran) + ring_on(c)) <= kv_pool_[c].pool.budget()) lo = mid;
                        else hi = mid - 1;
                    }
                    return (long long) lo;
                };
                const long long each = reach(n_sess);
                basalt::log::info("basalt inkling2",
                                  "KV pool%s: %.0f MiB, %lld positions across the %d slot%s (%lld a slot when all are full; one slot "
                                  "can reach %lld)",
                                  cards() > 1 ? (" on CUDA" + std::to_string(card_device(c))).c_str() : "",
                                  (double) kv_pool_[c].pool.budget() / (double) kMiB, each * n_sess, n_sess, n_sess == 1 ? "" : "s", each,
                                  reach(1));
            }
    }
    basalt::log::info("basalt inkling2", "weights on the GPU: dense %.2f GiB, experts %.2f GiB; the embedding in %s (%.2f GiB)",
                      (double) dense / (double) kGiB, (double) experts / (double) kGiB,
                      embd_host_ ? "host memory" : "VRAM",
                      (double) (n_vocab * n_embd * 2) / (double) kGiB);
    model::Result r;
    for (int i = 0; r.ok() && i < this->sessions(); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "inkling2: " + err};
        else sessions.push_back(std::move(s));
    }
    return r;
}

}  // namespace basalt::models::inkling2
