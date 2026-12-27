// src/models/hy4flash/dfly_load.cpp - DFly weight placement, device storage and load plan.
#include "models/hy4flash/dfly_internal.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/log.hpp"
#include "models/hy4flash/pack.hpp"

#include <cuda_runtime.h>

#include <utility>

namespace basalt::models::hy4flash {
namespace {
namespace bk = basalt::kernels;
}  // namespace

DflyWeights::~DflyWeights() {
    const core::OnDevice on(device_);
    for (auto& [name, p] : slots_)
        if (p) cudaFree(p);
    if (head_screen) cudaFree(head_screen);
}

bool DflyWeights::allocate(const DflyDims& d, std::string& err) {
    cudaGetDevice(&device_);
    dims = d;
    if (!d.lc_rank && !bk::q80_screen_supported(d.E)) {
        err = "no draft head screen for a width of " + std::to_string(d.E);
        return false;
    }
    const size_t screen = d.lc_rank ? 0 : bk::q80_screen_bytes(d.E, d.vocab);
    if (screen && cudaMalloc(&head_screen, screen) != cudaSuccess) {
        err = "out of device memory for the drafter's head screen";
        return false;
    }
    bytes_ += screen;
    for (const DflySpec& s : dfly_specs(d)) {
        if (!s.whole_rows()) {
            err = "the drafter's " + s.name + " rows are not whole blocks of 32";
            return false;
        }
        const uint64_t b = s.bytes();
        void* p = nullptr;
        if (cudaMalloc(&p, b) != cudaSuccess) {
            err = "out of device memory for the drafter's " + s.name;
            return false;
        }
        slots_[s.name] = p;
        bytes_ += b;
    }
    auto bf = [&](const std::string& n) { return (const uint16_t*) slot(n); };
    auto q = [&](const std::string& n) { return (const void*) slot(n); };
    auto f = [&](const std::string& n) { return (const float*) slot(n); };
    layer.clear();
    for (int i = 0; i < d.layers; ++i) {
        const std::string p = std::to_string(i) + ".";
        DflyLayer l;
        l.q_a = q(p + "self_attn.q_a_proj.weight");
        l.q_b = q(p + "self_attn.q_b_proj.weight");
        l.kv_a = q(p + "self_attn.kv_a_proj_with_mqa.weight");
        l.kv_b = bf(p + "self_attn.kv_b_proj.weight");
        l.k_b = q(p + "self_attn.k_b_proj.weight");
        l.v_b = q(p + "self_attn.v_b_proj.weight");
        l.gate = q(p + "self_attn.linear_gate.weight");
        l.o = q(p + "self_attn.o_proj.weight");
        l.mlp_gate = q(p + "mlp.gate_proj.weight");
        l.mlp_up = q(p + "mlp.up_proj.weight");
        l.mlp_down = q(p + "mlp.down_proj.weight");
        l.in_ln = f(p + "input_layernorm.weight");
        l.q_a_ln = f(p + "self_attn.q_a_layernorm.weight");
        l.kv_a_ln = f(p + "self_attn.kv_a_layernorm.weight");
        l.post_proj_ln = f(p + "self_attn.post_proj_norm.weight");
        l.post_attn_ln = f(p + "post_attention_layernorm.weight");
        l.sink = f(p + "self_attn.learnable_sink_param");
        layer.push_back(l);
    }
    eh_proj = q("mtp_fusion.eh_proj.weight");
    const std::string c = d.correction_prefix();
    hc_gate = q(c + "gate_proj.weight");
    hc_up = q(c + "up_proj.weight");
    hc_down = q(c + "down_proj.weight");
    lc_out = q(c + "out_proj.weight");
    slot_scale = f(c + "slot_scale");
    gate1 = f("mtp_fusion.gate1");
    gate2 = f("mtp_fusion.gate2");
    enorm = f("mtp_fusion.enorm.weight");
    hnorm = f("mtp_fusion.hnorm.weight");
    fuse_gate = f("mtp_fusion.gate");
    hc_hidden_norm = f(c + "hidden_norm.weight");
    hc_embed_norm = f(c + "embed_norm.weight");
    final_norm = f("final_norm.weight");
    conf_w = f("confidence_head.proj.weight");
    conf_b = f("confidence_head.proj.bias");
    return true;
}

void* DflyWeights::slot(const std::string& name) const {
    auto it = slots_.find(name);
    return it == slots_.end() ? nullptr : it->second;
}

bool DflyWeights::pack_screen(void* stream, std::string& err) {
    if (dims.lc_rank && head) return true;   // logit correction needs the whole vocabulary
    const core::OnDevice on(device_);
    if (!head || !head_screen || head_type != GGML_TYPE_Q8_0) {
        err = "the drafter has no head to screen";
        return false;
    }
    bk::q80_screen_pack(head, dims.E, dims.vocab, head_screen, stream);
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        err = std::string("packing the drafter's head screen: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

model::Result dfly_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DflyWeights>& out) {
    out.reset();
    const core::Json* meta = pack.file.meta().get("dfly2");
    if (!meta || !meta->is_object()) return {};
    const core::ModelFile::Section* sec = pack.file.find("dfly");
    if (!sec) return {model::Status::Error, "hy4flash: meta.dfly2 names no dfly section"};
    const Geometry& g = pack.geo;
    DflyPack dp;
    std::string err;
    if (!parse_dfly_meta(*meta, sec->offset, sec->bytes, dp, err) || !dfly_check_shapes(dp.tensors, dp.dims, err))
        return {model::Status::Error, "hy4flash: " + err};
    DflyDims& d = dp.dims;
    if (d.lc_rank && d.vocab != g.n_vocab)
        return {model::Status::Error, "hy4flash: logit correction vocabulary differs from the target"};
    d.vocab = g.n_vocab;
    d.rms_eps = g.rms_eps;
    d.rope_base = g.rope_base;
    if (d.E != g.n_embd || d.mask_id >= g.n_vocab || d.topk != g.idx_top_k)
        return {model::Status::Error, "hy4flash: the drafter's width, mask token or selection width are not the target's"};
    for (int i = 0; i < d.layers; ++i) {
        const int kv = d.kv_layers[(size_t) i], ix = d.idx_layers[(size_t) i];
        if (kv < 0 || kv >= g.n_layers || ix < 0 || ix >= g.n_layers || g.swa[(size_t) kv] || !g.indexed[(size_t) ix])
            return {model::Status::Error, "hy4flash: draft layer " + std::to_string(i) + " names a target layer that is not a sparse one"};
        if (g.heads[(size_t) kv] != d.heads)
            return {model::Status::Error, "hy4flash: draft layer " + std::to_string(i) + "'s head count does not match target layer " + std::to_string(kv)};
    }
    auto w = std::make_unique<DflyWeights>();
    {
        const core::OnDevice on(device);
        if (!w->allocate(d, err)) return {model::Status::Error, "hy4flash: " + err};
    }
    for (const DflySpec& s : dfly_specs(d)) {
        const DflyTensor& t = dp.tensors.at(s.name);
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = w->slot(s.name);
        it.device = device;
        it.conv = s.conversion(d.gguf_q8);
        reads.add(it);
    }
    basalt::log::info("basalt hy4flash", "drafter: %d layers reading target layers %d..%d, %.2f GiB on the GPU (%s)", d.layers,
                      d.kv_layers.front(), d.kv_layers.back(), (double) w->bytes() / (double) (1ull << 30),
                      d.gguf_q8 ? "native GGUF Q8_0 projections" : "Q8_0 and Q4_0 projections");
    out = std::move(w);
    return {};
}

bool dfly_target_layers(const Pack& pack, std::vector<int>& kv, std::vector<int>& idx, std::string& err) {
    kv.clear();
    idx.clear();
    const core::Json* meta = pack.file.meta().get("dfly2");
    if (!meta || !meta->is_object()) return true;   // no drafter: no layers to place
    const core::Json* jkv = meta->get("target_kv_layers");
    const core::Json* jix = meta->get("target_index_layers");
    if (!jkv || !jkv->is_array() || !jix || !jix->is_array() || jkv->items.empty() || jix->items.empty()) {
        err = "meta.dfly2 names no target_kv_layers and target_index_layers arrays";
        return false;
    }
    for (const core::Json& v : jkv->items)
        if (v.is_number()) kv.push_back((int) v.num());
    for (const core::Json& v : jix->items)
        if (v.is_number()) idx.push_back((int) v.num());
    if (kv.empty() || idx.empty()) {
        err = "meta.dfly2's target_kv_layers and target_index_layers are empty";
        return false;
    }
    return true;
}

bool dfly_weight_bytes(const Pack& pack, uint64_t& bytes, std::string& err) {
    bytes = 0;
    const core::Json* meta = pack.file.meta().get("dfly2");
    if (!meta || !meta->is_object()) return true;   // no drafter
    const core::ModelFile::Section* sec = pack.file.find("dfly");
    if (!sec) {
        err = "meta.dfly2 names no dfly section";
        return false;
    }
    DflyPack dp;
    if (!parse_dfly_meta(*meta, sec->offset, sec->bytes, dp, err)) return false;
    DflyDims d = dp.dims;
    if (!dfly_check_shapes(dp.tensors, d, err)) return false;   // the widths come from the tensors: without them every spec would count 0
    d.vocab = pack.geo.n_vocab;
    bytes = d.lc_rank ? 0 : bk::q80_screen_bytes(d.E, d.vocab);
    for (const DflySpec& s : dfly_specs(d)) bytes += s.bytes();
    return true;
}

}  // namespace basalt::models::hy4flash
