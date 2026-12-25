// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them, the convolutions' kernel projections and the selector BF16 as stored, the norms' and base
// kernels' BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeBF16 = 30;
}  // namespace

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    const bool offloaded = drafter_device_ >= 0 && drafter_device_ != device_;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    const int main_dev = device_, drafter_dev = offloaded ? drafter_device_ : device_;
    // The tap projection (fc), hidden_norm and the selector (input projection and codebooks) stay with the model; with
    // --drafter-gpu the rest (norm and every block layer) is loaded on the drafter's card.
    {
        const core::OnDevice on(main_dev);
        load_dev_ = main_dev;
        for (int j = 0; j < kTaps; ++j)
            if (!mat("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
        if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) ||
            !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
            !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
            !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
            return false;
    }
    {
        const core::OnDevice on(drafter_dev);
        load_dev_ = drafter_dev;
        if (!(w->norm = f32_of_bf16("dflash.norm.weight", E, err))) return false;
        w->layers.assign((size_t) d.layers, DraftLayer{});
        for (int l = 0; l < d.layers; ++l) {
            DraftLayer& L = w->layers[(size_t) l];
            const std::string b = "dflash.blk." + std::to_string(l) + ".";
            if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
                !mat(b + "attn_v", kd, E, reads, file, L.v, err) || !mat(b + "attn_output", E, qd, reads, file, L.o, err) ||
                !mat(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, err) || !mat(b + "ffn_up", d.n_ff, E, reads, file, L.up, err) ||
                !mat(b + "ffn_down", E, d.n_ff, reads, file, L.down, err))
                return false;
            if (!(L.conv_a = bf16_as_stored(b + "attn_conv.weight", dyn, E, reads, file, err)) ||
                !(L.conv_f = bf16_as_stored(b + "ffn_conv.weight", dyn, E, reads, file, err)) ||
                !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
                !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
                !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
                return false;
        }
    }
    load_dev_ = main_dev;
    w->bytes = weight_bytes_ - before;
    if (offloaded) {
        const uint64_t main_bytes = drafter_main_card_bytes(pack_);
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on GPU %d (%.2f GiB of it the tap "
                          "projection and selector on GPU %d)", d.layers, d.block, (double) w->bytes / (double) (1ull << 30), drafter_dev,
                          (double) main_bytes / (double) (1ull << 30), main_dev);
    } else {
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card as the release stores it",
                          d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    }
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
