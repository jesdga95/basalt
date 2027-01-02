// src/models/deepseek41/dspine2_load.cpp - the DSpine2 drafter's file contract, weight loading, scratch and teardown.
#include "models/deepseek41/dspine2_internal.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/dspine2_rows.hpp"
#include "models/deepseek41/model.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <thread>

namespace basalt::models::deepseek41 {
using namespace dspine2_detail;

namespace {

bool is_int(MetaType t) {
    return t == MetaType::U8 || t == MetaType::I8 || t == MetaType::U16 || t == MetaType::I16 || t == MetaType::U32 ||
           t == MetaType::I32 || t == MetaType::U64 || t == MetaType::I64;
}
bool is_float(MetaType t) { return t == MetaType::F32 || t == MetaType::F64; }

std::vector<uint64_t> trimmed(std::vector<uint64_t> s) {
    while (s.size() > 1 && s.back() == 1) s.pop_back();
    return s;
}

std::string shape_text(const std::vector<uint64_t>& s) {
    std::string t = "[";
    for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
    return t + "]";
}

}  // namespace

namespace dspine2_detail {

std::vector<Want> wanted_tensors(int experts) {
    const uint64_t n = kN, ff = kFF, e = (uint64_t) experts;
    std::vector<Want> w;
    const auto f32 = [&](const std::string& name, std::vector<uint64_t> s) { w.push_back({name, std::move(s), Kind::F32}); };
    const auto dense = [&](const std::string& name, uint64_t in, uint64_t out) { w.push_back({name, {in, out}, Kind::Dense}); };
    for (int i = 0; i < kAuxLayers; ++i) f32("aux.norm." + std::to_string(i) + ".weight", {n});
    f32("aux.l40_norm.weight", {n});
    dense("aux.down.weight", 4 * n, kAuxRank);
    dense("aux.gate.weight", n, kAuxRank);
    f32("aux.gate.bias", {kAuxRank});
    dense("aux.up.weight", kAuxRank, n);
    f32("entry.enorm.weight", {n});
    f32("entry.hnorm.weight", {n});
    dense("entry.eh_proj.weight", 2 * n, n);
    f32("entry.gate", {n});
    f32("entry.slot_embed", {n, kMaskSlots});
    f32("slot_init.enorm.weight", {n});
    f32("slot_init.hnorm.weight", {n});
    dense("slot_init.down.weight", 2 * n, kMaskSlots * kLatent);
    for (int i = 0; i < kMaskSlots; ++i) dense("slot_init.up." + std::to_string(i) + ".weight", kLatent, n);
    for (int s = 0; s < kStages; ++s) {
        const std::string b = "blk." + std::to_string(s) + ".";
        f32(b + "attn_norm.weight", {n});
        dense(b + "attn_q_a.weight", n, kAttnQRank);
        f32(b + "attn_q_norm.weight", {kAttnQRank});
        dense(b + "attn_q_b.weight", kAttnQRank, kAttnHeads * kAttnHeadDim);
        dense(b + "attn_kv.weight", n, kLatent);
        f32(b + "attn_kv_norm.weight", {kLatent});
        f32(b + "attn_sink", {kAttnHeads});
        dense(b + "attn_output_a.weight", kAttnGroupIn, kAttnGroups * kAttnOutRank);
        dense(b + "attn_output_b.weight", kAttnGroups * kAttnOutRank, n);
        f32(b + "swa_in_norm.weight", {n});
        dense(b + "swa_wkv.weight", n, kLatent);
        f32(b + "swa_kv_norm.weight", {kLatent});
        f32(b + "swa_gate", {kLatent});
        for (const char* h : {"hc_attn", "hc_ffn"}) {
            f32(b + h + "_fn.weight", {4 * n, 24});
            f32(b + h + "_scale", {3});
            f32(b + h + "_base", {24});
        }
        f32(b + "ffn_norm.weight", {n});
        dense(b + "ffn_gate_shexp.weight", n, ff);
        dense(b + "ffn_up_shexp.weight", n, ff);
        dense(b + "ffn_down_shexp.weight", ff, n);
        f32(b + "ffn_gate_inp.weight", {n, e});
        f32(b + "exp_probs_b.bias", {e});
        w.push_back({b + "ffn_gate_exps.weight", {n, ff, e}, Kind::Expert});
        w.push_back({b + "ffn_up_exps.weight", {n, ff, e}, Kind::Expert});
        w.push_back({b + "ffn_down_exps.weight", {ff, n, e}, Kind::Expert});
    }
    f32("output_norm.weight", {n});
    f32("tail.h_norm.weight", {n});
    f32("tail.embed_norm.weight", {n});
    for (const char* t : {"tail.gate_h.weight", "tail.gate_e.weight", "tail.up_h.weight", "tail.up_e.weight", "tail.down.weight"})
        dense(t, n, n);
    return w;
}

std::string file_problem(const std::map<std::string, MetaValue>& meta, const std::vector<TensorInfo>& tensors,
                         uint64_t data_bytes, int n_vocab, Meta& out) {
    const auto get = [&](const std::string& key) -> const MetaValue* {
        const auto it = meta.find(key);
        return it == meta.end() ? nullptr : &it->second;
    };
    const MetaValue* arch = get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "dspine2")
        return "not a DSpine2 GGUF (general.architecture is not dspine2)";
    const std::pair<const char*, uint64_t> fixed[] = {
        {"block_count", kStages},       {"embedding_length", kN},
        {"feed_forward_length", kFF},   {"expert_used_count", kUsed},
        {"attention.head_count", kAttnHeads}, {"attention.head_dim", kAttnHeadDim},
        {"attention.sliding_window", kDspine2Win}, {"attention.sparse_topk", kDspine2Union},
        {"global_kv_layer", 20},        {"aux_fusion_rank", kAuxRank},
        {"ctx_slot_rank", kLatent},     {"pass1_topk_cand", kDspine2TopK}};
    for (const auto& [key, want] : fixed) {
        const MetaValue* v = get(std::string("dspine2.") + key);
        if (!v || !is_int(v->type) || v->u != want)
            return std::string("dspine2.") + key + " must be the integer " + std::to_string(want);
    }
    const std::pair<const char*, float> fixed_f[] = {{"expert_weights_scale", kExpertWeightScale}, {"swiglu_clamp", kExpertClamp},
                                                     {"rms_norm_eps", kEps}, {"bridge_rms_norm_eps", kBridgeEps}};
    for (const auto& [key, want] : fixed_f) {
        const MetaValue* v = get(std::string("dspine2.") + key);
        if (!v || !is_float(v->type) || (float) v->f != want) return std::string("dspine2.") + key + " is not this build's";
    }
    const std::pair<const char*, std::vector<uint64_t>> lists[] = {
        {"target_layers", {21, 37, 38, 39}}, {"window_kv_layers", {37, 38, 39}}, {"index_layers", {32, 36}}};
    for (const auto& [key, want] : lists) {
        const MetaValue* v = get(std::string("dspine2.") + key);
        bool same = v && v->type == MetaType::ARRAY && is_int(v->elem) && v->items.size() == want.size();
        for (size_t i = 0; same && i < want.size(); ++i) same = v->items[i].u == want[i];
        if (!same) return std::string("dspine2.") + key + " must be " + shape_text(want);
    }
    const MetaValue *block = get("dspine2.block_size"), *experts = get("dspine2.expert_count"),
                    *scale = get("dspine2.tail_scale"), *mask = get("tokenizer.ggml.mask_token_id");
    if (!block || !is_int(block->type) || block->u < (uint64_t) kMinBlock || block->u > (uint64_t) kDspine2Block)
        return "dspine2.block_size must be 5 to 8";
    if (!experts || !is_int(experts->type) || experts->u < (uint64_t) kUsed || experts->u > (uint64_t) kMaxExperts)
        return "dspine2.expert_count must be 3 to 128";
    if (!scale || !is_float(scale->type)) return "no dspine2.tail_scale";
    if (!mask || !is_int(mask->type) || mask->u >= (uint64_t) n_vocab)
        return "tokenizer.ggml.mask_token_id is not a token of the model";
    out.block = (int) block->u;
    out.experts = (int) experts->u;
    out.tail_scale = (float) scale->f;
    out.mask_id = (int32_t) mask->u;

    std::map<std::string, const TensorInfo*> by_name;
    for (const TensorInfo& t : tensors) by_name[t.name] = &t;
    std::vector<Want> wanted = wanted_tensors(out.experts);
    if (by_name.count(kShortlist)) wanted.push_back({kShortlist, {kN, (uint64_t) n_vocab}, Kind::Dense});
    for (const Want& w : wanted) {
        const auto it = by_name.find(w.name);
        if (it == by_name.end()) return "no tensor " + w.name;
        const TensorInfo& t = *it->second;
        if (trimmed(t.shape) != trimmed(w.shape)) return w.name + " is " + shape_text(t.shape) + ", not " + shape_text(w.shape);
        const uint64_t bytes = tensor_payload_bytes(t);
        if (!bytes || t.offset > data_bytes || bytes > data_bytes - t.offset) return w.name + " runs past the end of the file";
        const int type = (int) t.type;
        if (w.kind == Kind::F32 && type != 0) return w.name + " must be FP32";
        if (w.kind == Kind::Dense && !kernels::native_mmvq_supported(type)) return w.name + " has a type no decode kernel reads";
        if (w.kind == Kind::Expert && !kernels::native_expert_supported(type, type, kN, kFF))
            return w.name + " has a type no expert kernel reads";
    }
    const auto same_type = [&](const std::string& a, const std::string& b) { return by_name[a]->type == by_name[b]->type; };
    for (int s = 0; s < kStages; ++s) {
        const std::string b = "blk." + std::to_string(s) + ".ffn_";
        if (!same_type(b + "gate_exps.weight", b + "up_exps.weight") || !same_type(b + "gate_exps.weight", b + "down_exps.weight"))
            return b + "gate_exps, up_exps and down_exps must have one type";
    }
    for (int i = 1; i < kMaskSlots; ++i)
        if (!same_type("slot_init.up.0.weight", "slot_init.up." + std::to_string(i) + ".weight"))
            return "slot_init.up.0 to up.6 must have one type";
    return {};
}

void WindowState::forget_from(int64_t pos) {
    for (int64_t& p : own_pos)
        if (p >= pos) p = -1;
    if (prev_pos >= pos) prev_pos = -1;
    if (union_pos >= pos) union_pos = -1;
}

void WindowState::commit(int64_t pos0, int n, bool with_union) {
    forget_from(pos0);
    for (int64_t p = std::max(pos0, pos0 + n - kDspine2Win); p < pos0 + n; ++p) own_pos[(size_t) (p % kDspine2Ring)] = p;
    prev_pos = pos0 + n - 1;
    if (with_union) union_pos = prev_pos;
}

void WindowState::own_mask(int64_t start, int n, uint32_t out[4]) const {
    for (int i = 0; i < 4; ++i) out[i] = 0;
    for (int r = 0; r < n; ++r)
        if (own_pos[(size_t) ((start + r) % kDspine2Ring)] == start + r) out[r >> 5] |= 1u << (r & 31);
}

}  // namespace dspine2_detail

Dspine2Drafter::Impl::~Impl() {
    core::OnDevice g(device);
    if (br_st) cudaStreamSynchronize(br_st);
    if (st) cudaStreamSynchronize(st);
    if (blocks > 0)
        basalt::log::info("basalt deepseek41", "dspine2: %lld blocks, stages %.3f ms, shortlist %.3f ms, tail %.3f ms",
                          (long long) blocks, ms_stages / (double) blocks, ms_shortlist / (double) blocks,
                          ms_tail / (double) blocks);
    for (auto& by_rows : graphs)
        for (Graphs& g : by_rows)
            for (cudaGraphExec_t e : {g.stages, g.shortlist, g.tail})
                if (e) cudaGraphExecDestroy(e);
    for (void* p : allocs) cudaFree(p);
    for (void* p : host_allocs) cudaFreeHost(p);
    for (cudaEvent_t e : {ev_t[0], ev_t[1], ev_t[2], ev_t[3], ev_br[0], ev_br[1], ev_in})
        if (e) cudaEventDestroy(e);
    if (br_st) cudaStreamDestroy(br_st);
    if (st) cudaStreamDestroy(st);
}

bool Dspine2Drafter::Impl::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs.push_back(v);
    *p = v;
    return true;
}

template <class T>
bool Dspine2Drafter::Impl::pinned(T*& p, size_t count, T** mapped) {
    void* v = nullptr;
    if (cudaHostAlloc(&v, count * sizeof(T), cudaHostAllocMapped) != cudaSuccess) return false;
    host_allocs.push_back(v);
    p = static_cast<T*>(v);
    for (size_t i = 0; i < count; ++i) p[i] = T{};
    void* d = nullptr;
    if (mapped && cudaHostGetDevicePointer(&d, v, 0) != cudaSuccess) return false;
    if (mapped) *mapped = static_cast<T*>(d);
    return true;
}

bool Dspine2Drafter::Impl::load(const core::FileRange& section, int windows, std::string& err) {
    size_t free0 = 0, free1 = 0, total = 0;
    basalt::core::gpu_mem_info(&free0, &total);
    if (!load_weights(section, err) || !make_scratch(windows)) {
        err = "dspine2: " + (err.empty() ? std::string("out of memory") : err);
        (void) cudaGetLastError();
        return false;
    }
    basalt::core::gpu_mem_info(&free1, &total);
    bytes_taken = free0 > free1 ? (uint64_t) (free0 - free1) : 0;
    return true;
}

bool Dspine2Drafter::Impl::load_weights(const core::FileRange& section, std::string& err) {
    std::unique_ptr<GgufFile> g;
    try {
        g = section.whole() ? std::make_unique<GgufFile>(section.path)
                            : std::make_unique<GgufFile>(section.path, section.offset, section.bytes);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (err = file_problem(g->metadata(), g->tensors(), g->file_size() - g->data_start(), src.n_vocab, meta); !err.empty())
        return false;
    if (src.head_type != kBf16 && !g->find(kShortlist)) {
        err = "dspine2: the output matrix is not BF16, so the drafter needs shortlist.weight: add the section with "
              "tools/convert/dspine2_attach.py --into";
        return false;
    }

    // a read to the card or to host memory: queued with the model's start, or done at once
    std::vector<uint8_t> staged;
    const auto read = [&](const core::FileRange& from, uint64_t at, size_t bytes, void* dst, bool to_host) {
        if (src.plan) {
            core::LoadItem it;
            it.file = src.plan->file(from);
            it.off = from.offset + at;
            it.bytes = bytes;
            it.device = device;
            (to_host ? (void*&) it.host : it.dev) = dst;
            src.plan->add(it);
            return;
        }
        if (!err.empty()) return;
        if (!to_host) staged.resize(bytes);
        if (core::read_range_at(from, at, to_host ? dst : staged.data(), bytes, err) && !to_host &&
            cudaMemcpy(dst, staged.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            err = "cannot copy the weights to the card";
    };
    const auto queue = [&](uint64_t at, size_t bytes, void* dst) { read(section, g->data_start() + at, bytes, dst, false); };
    const auto whole = [&](const std::string& name, void** p) {
        const TensorInfo& t = *g->find(name);
        const size_t bytes = (size_t) tensor_payload_bytes(t);
        if (!alloc(p, bytes)) return false;
        queue(t.offset, bytes, *p);
        return true;
    };
    const auto f32 = [&](const std::string& name, float*& p) { return whole(name, (void**) &p); };
    const auto dense = [&](const std::string& name, W& w) {
        w.type = (int) g->find(name)->type;
        return whole(name, &w.p);
    };
    // equally shaped tensors one behind another
    const auto stacked = [&](const std::vector<std::string>& names, void** p, size_t& each) {
        each = (size_t) tensor_payload_bytes(*g->find(names[0]));
        if (!alloc(p, each * names.size())) return false;
        for (size_t i = 0; i < names.size(); ++i) queue(g->find(names[i])->offset, each, (uint8_t*) *p + i * each);
        return true;
    };

    std::vector<std::string> norms, up_names;
    for (int i = 0; i < kAuxLayers; ++i) norms.push_back("aux.norm." + std::to_string(i) + ".weight");
    for (int i = 0; i < kMaskSlots; ++i) up_names.push_back("slot_init.up." + std::to_string(i) + ".weight");
    size_t norm_bytes = 0;
    slot_up.type = (int) g->find(up_names[0])->type;
    if (!stacked(norms, (void**) &aux_norm, norm_bytes) || !f32("aux.l40_norm.weight", l40_norm) ||
        !dense("aux.down.weight", aux_down) || !dense("aux.gate.weight", aux_gate) || !f32("aux.gate.bias", aux_bias) ||
        !dense("aux.up.weight", aux_up) || !f32("entry.enorm.weight", e_norm) || !f32("entry.hnorm.weight", h_norm) ||
        !dense("entry.eh_proj.weight", eh_proj) || !f32("entry.gate", entry_gate) || !f32("entry.slot_embed", slot_embed) ||
        !f32("slot_init.enorm.weight", slot_e_norm) || !f32("slot_init.hnorm.weight", slot_h_norm) ||
        !dense("slot_init.down.weight", slot_down) || !stacked(up_names, &slot_up.p, slot_up_bytes) ||
        !f32("output_norm.weight", out_norm) || !f32("tail.h_norm.weight", tail_h_norm) ||
        !f32("tail.embed_norm.weight", tail_e_norm) || !dense("tail.gate_h.weight", gate_h) ||
        !dense("tail.gate_e.weight", gate_e) || !dense("tail.up_h.weight", up_h) || !dense("tail.up_e.weight", up_e) ||
        !dense("tail.down.weight", tail_down) || (g->find(kShortlist) && !dense(kShortlist, shortlist)))
        return false;

    for (int s = 0; s < kStages; ++s) {
        Stage& S = stage[s];
        const std::string b = "blk." + std::to_string(s) + ".";
        if (!f32(b + "attn_norm.weight", S.attn_norm) || !dense(b + "attn_q_a.weight", S.wq_a) ||
            !f32(b + "attn_q_norm.weight", S.q_norm) || !dense(b + "attn_q_b.weight", S.wq_b) ||
            !dense(b + "attn_kv.weight", S.wkv) || !f32(b + "attn_kv_norm.weight", S.kv_norm) ||
            !f32(b + "attn_sink", S.sinks) || !dense(b + "attn_output_a.weight", S.wo_a) ||
            !dense(b + "attn_output_b.weight", S.wo_b) || !f32(b + "swa_in_norm.weight", S.swa_in_norm) ||
            !dense(b + "swa_wkv.weight", S.swa_wkv) || !f32(b + "swa_kv_norm.weight", S.swa_kv_norm) ||
            !f32(b + "swa_gate", S.swa_gate) || !f32(b + "hc_attn_fn.weight", S.hc_attn_fn) ||
            !f32(b + "hc_attn_scale", S.hc_attn_scale) || !f32(b + "hc_attn_base", S.hc_attn_base) ||
            !f32(b + "hc_ffn_fn.weight", S.hc_ffn_fn) || !f32(b + "hc_ffn_scale", S.hc_ffn_scale) ||
            !f32(b + "hc_ffn_base", S.hc_ffn_base) || !f32(b + "ffn_norm.weight", S.ffn_norm) ||
            !dense(b + "ffn_gate_shexp.weight", S.sh_gate) || !dense(b + "ffn_up_shexp.weight", S.sh_up) ||
            !dense(b + "ffn_down_shexp.weight", S.sh_down) ||
            !f32(b + "ffn_gate_inp.weight", S.router) || !f32(b + "exp_probs_b.bias", S.router_bias))
            return false;

        const TensorInfo* parts[] = {g->find(b + "ffn_gate_exps.weight"), g->find(b + "ffn_up_exps.weight"),
                                     g->find(b + "ffn_down_exps.weight")};
        const int type = (int) parts[0]->type;
        S.layout = kernels::native_expert_layout(type, type, kN, kFF, kExpertClamp);
        S.expert_stride = (size_t) kernels::native_expert_stride(type, S.layout.bytes);
        const size_t at[] = {0, S.layout.up_off, S.layout.down_off};
        if (!alloc(&S.experts, S.expert_stride * (size_t) meta.experts)) return false;
        for (int i = 0; i < 3; ++i) {
            const size_t one = (size_t) (tensor_payload_bytes(*parts[i]) / (uint64_t) meta.experts);
            if (at[i] + one > (i < 2 ? at[i + 1] : S.layout.bytes)) {
                err = parts[i]->name + ": an expert's rows do not fit its kernels' layout";
                return false;
            }
            for (int e = 0; e < meta.experts; ++e)
                queue(parts[i]->offset + (uint64_t) e * one, one, (uint8_t*) S.experts + (size_t) e * S.expert_stride + at[i]);
        }
    }

    std::vector<float> row(kN);
    if (!src.embedding_row(meta.mask_id, row.data(), err) || !buf(mask_emb, kN)) return false;
    if (cudaMemcpy(mask_emb, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    rope = rope_table_compressed();

    // the token table stays in host memory: the tail reads one row of it a token
    void *table = nullptr, *mapped = nullptr;
    const size_t table_bytes = (size_t) src.n_vocab * kN * sizeof(uint16_t);
    if (cudaHostAlloc(&table, table_bytes, cudaHostAllocMapped) != cudaSuccess) {
        err = "cannot pin the token table in host memory";
        return false;
    }
    host_allocs.push_back(table);
    if (cudaHostGetDevicePointer(&mapped, table, 0) != cudaSuccess) return false;
    tokens = static_cast<const uint16_t*>(mapped);
    if (!src.tokens.empty()) {
        read(src.tokens, 0, table_bytes, table, true);
        return err.empty();
    }
    // the pack's table is quantized and the tail reads BF16: decode it, a run of rows a thread
    const int64_t threads = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::string> errors((size_t) threads);
    std::vector<std::thread> workers;
    for (int64_t w = 0; w < threads; ++w)
        workers.emplace_back([&, w] {
            std::vector<float> values(kN);
            for (int64_t id = src.n_vocab * w / threads; id < src.n_vocab * (w + 1) / threads; ++id) {
                if (!src.embedding_row((int32_t) id, values.data(), errors[(size_t) w])) return;
                uint16_t* out = static_cast<uint16_t*>(table) + (size_t) id * kN;
                for (int k = 0; k < kN; ++k) out[k] = kernels::bf16_from_f32(values[(size_t) k]);
            }
        });
    for (std::thread& t : workers) t.join();
    for (const std::string& e : errors)
        if (!e.empty()) err = e;
    return err.empty();
}

bool Dspine2Drafter::Impl::make_scratch(int windows) {
    if (cudaStreamCreate(&st) != cudaSuccess || cudaStreamCreateWithFlags(&br_st, cudaStreamNonBlocking) != cudaSuccess)
        return false;
    for (cudaEvent_t& e : ev_t)
        if (cudaEventCreate(&e) != cudaSuccess) return false;
    for (cudaEvent_t* e : {&ev_br[0], &ev_br[1], &ev_in})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) return false;

    windows = std::max(windows, 1);
    slots_cap = std::min(windows, kDspine2Slots);
    rows_cap = slots_cap * kDspine2Block;
    win.assign((size_t) windows, WindowState{});
    const size_t R = (size_t) rows_cap, S = (size_t) slots_cap, n = kN, pairs = R * kUsed, V = (size_t) src.n_vocab;
    const auto q8 = [](int in, int cols) { return kernels::native_q8_1_bytes(in, cols); };
    size_t experts_bytes = 0;
    for (const Stage& s : stage)
        experts_bytes = std::max(experts_bytes, kernels::native_expert_scratch_bytes(s.layout, (int64_t) pairs));
    const size_t xq_bytes = std::max({q8(kAuxLayers * kN, kCommitRows), q8(kN, rows_cap), q8(2 * kN, slots_cap),
                                      attn_out_scratch_bytes(rows_cap), (size_t) 1 << 16});
    const bool ok =
        buf(own, (size_t) windows * kStages * kDspine2Ring * kLatent) && buf(prev, (size_t) windows * n) &&
        buf(unions, (size_t) windows * kDspine2Union) &&
        buf(c_norm, (size_t) kCommitRows * kAuxLayers * n) && buf(c_a, (size_t) kCommitRows * kAuxRank) &&
        buf(c_g, (size_t) kCommitRows * kAuxRank) && buf(c_up, (size_t) kCommitRows * n) &&
        buf(c_fused, (size_t) kCommitRows * n) &&
        buf(in.pos, R) && buf(in.win_start, R) && buf(in.win_n, R) && buf(in.limit, R) && buf(in.sel, R * kDspine2Sel) &&
        buf(in.tok, Draws::words(S, R)) && buf(in.raw0, S * n) && buf(in.prev, S * n) && buf(in.valid, S) &&
        buf(eh1, S * 2 * n) && buf(eh2, S * 2 * n) && buf(rms_raw, S) && buf(rms_fused, S) && buf(eh, S * n) &&
        buf(down7, S * kMaskSlots * kLatent) && buf(lat, S * kMaskSlots * kLatent) && buf(ups, S * kMaskSlots * n) &&
        buf(cur, R * n) && buf(x, R * 4 * n) && buf(x2, R * 4 * n) && buf(normed, R * n) && buf(coef_a, R * kHcCoef) &&
        buf(coef_f[0], R * kHcCoef) && buf(coef_f[1], R * kHcCoef) && buf(hc_ws, hc_mixes_workspace_floats(rows_cap)) &&
        buf(kvraw, std::max(R, (size_t) kCommitRows) * kLatent) && buf(qr, R * kAttnQRank) &&
        buf(q, R * kAttnHeads * kAttnHeadDim) && buf(attn, R * kAttnHeads * kAttnHeadDim) &&
        buf(mws, sparse_mqa_workspace_floats(std::min(rows_cap, kAttnMaxTokens), kDspine2Sel)) &&
        buf(oa, attn_out_scratch_floats(rows_cap)) && buf(attn_o, R * n) && buf(rlogits, R * (size_t) meta.experts) &&
        buf(rw, pairs) && buf(moe_d, pairs * n) && buf(sh_g, R * kFF) && buf(sh_u, R * kFF) && buf(sh_h, R * kFF) &&
        buf(sh_out, R * n) && buf(ffn_sum, R * n) && buf(hcout, R * n) && buf(h_base, R * n) &&
        buf(logits, (size_t) kDspine2ScoreCols * V) && buf(hn, R * n) && buf(gh, R * n) && buf(uh, R * n) &&
        buf(ge, S * n) && buf(ue, S * n) && buf(td, S * n) && buf(h_tail, S * n) &&
        buf(score, S * kDspine2CandCap) &&
        buf(win_keys, (size_t) kStages * S * kDspine2Win * kLatent) && buf(comp_keys, S * kDspine2Sel * kLatent) &&
        buf(ids, pairs) && buf(cand, R * kDspine2CandCap) && buf(draw, S) &&
        alloc(&xq, xq_bytes) && alloc(&xq2, std::max(q_path_scratch_bytes(rows_cap), (size_t) 1 << 16)) &&
        alloc(&sh_q1, q8(kN, rows_cap)) && alloc(&sh_q2, q8(kFF, rows_cap)) && alloc(&moe_scratch, experts_bytes) &&
        buf(groups.ptr, pairs) && buf(groups.start, pairs + 1) && buf(groups.count, 1) && buf(groups.dst, pairs) &&
        buf(groups.tok, pairs) && alloc(&topk_ws, dspine2_topk_workspace_bytes()) &&
        pinned(h_meta, S, &h_meta_dev) && pinned(h_emb, S * n, &h_emb_dev) && pinned(h_draw, S) &&
        pinned(h_tok, Draws::words(S, R));
    if (!ok) return false;
    dspine2_preload_kernels();
    kernels::native_expert_load();
    return true;
}

std::unique_ptr<Dspine2Drafter> Dspine2Drafter::create(const DsModel& main, int device, int windows, std::string& err) {
    const DevTensor* head = main.tensor("output.weight");
    const TensorRef* table = main.pack().find("token_embd.weight");
    if (!main.planning()) err = "dspine2: the drafter loads only while the model starts";
    else if (!head || !dspine2_reads_head(head->type) || head->device != device)
        err = "dspine2: no BF16 or Q6_K output matrix on the drafter's card";
    else if (!table || !dspine2_reads_table(table->type)) err = "dspine2: no token table this build decodes";
    if (!err.empty()) return nullptr;
    auto d = std::make_unique<Impl>();
    d->device = device;
    d->src.n_vocab = (int) main.geo().n_vocab;
    d->src.head = head->ptr;
    d->src.head_type = head->type;
    if (table->type == kBf16) d->src.tokens = core::FileRange(main.pack().gguf_path, table->offset, table->bytes);
    d->src.embedding_row = [&main](int32_t id, float* out, std::string& e) { return main.embedding_row(id, out, e); };
    d->src.plan = main.planning();
    core::OnDevice g(device);
    if (!d->load(main.pack().dspine2, windows, err)) return nullptr;
    return std::make_unique<Dspine2Drafter>(std::move(d));
}

}  // namespace basalt::models::deepseek41
