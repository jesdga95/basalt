#pragma once

#include "nano.hpp"

#include <string>

namespace basalt::models::nemochonk {

// Nano has one recurrently applied MTP block. Its single residual stream
// needs the three norm vectors in Block but no wide read or write gates.
struct Mtp {
    Matrix linear;
    Vector norm_e, norm_h, norm;
    Block block;
};

template<class Source>
Mtp bind_mtp(Source& src) {
    Mtp m{};
    m.linear = src.mat("mtp_linear.weight",width,2*width);
    m.norm_e = src.vec("mtp_norm_e.weight",width);
    m.norm_h = src.vec("mtp_norm_h.weight",width);
    m.norm = src.vec("mtp_norm.weight",width);
    auto& b = m.block;
    const std::string p = "mtp_layers.0.";
    const auto a = p+"attention.";
    const auto j = a+"indexer.";
    b.mixer.norm = src.vec(p+"attention_norm.weight",width);
    b.q = src.mat(a+"wq.weight",4096,width);
    b.k = src.mat(a+"wk.weight",256,width);
    b.v = src.mat(a+"wv.weight",256,width);
    b.o = src.mat(a+"wo.weight",width,4096);
    b.index = {
        src.mat(j+"wq_b.weight",512,width), src.mat(j+"wk.weight",128,width),
        src.mat(j+"weights_proj.weight",4,width), src.vec(j+"q_input_norm.weight",width),
        src.vec(j+"q_input_norm.bias",width), src.vec(j+"k_norm.weight",128), src.vec(j+"k_norm.bias",128)};
    b.ffn.norm = src.vec(p+"ffn_norm.weight",width);
    b.shortcut.norm = src.vec(p+"shortcut_moe_pre_norm.weight",width);
    b.w1 = src.mat(p+"shared_experts.w1.weight",4096,width);
    b.w2 = src.mat(p+"shared_experts.w2.weight",width,4096);
    b.router = src.mat(p+"gate.weight",expert_count,width);
    b.down = src.mat(p+"routed_expert_down_proj.weight",768,width);
    b.up = src.mat(p+"routed_expert_up_proj.weight",width,768);
    b.bias = src.bias(p+"router_biases");
    b.latent_norm = src.vec(p+"routed_expert_norm.weight",768);
    return m;
}

// Pair t contains normalized target hidden[t] and token[t+1]. All rows
// and their positions are on device. A visual span may supply the next
// embeddings directly as contiguous FP32 rows. Only the single MTP layer's
// [capacity,640] BF16 cache persists. Replacing rows needs no prior reset.
void mtp_cache(const Mtp& m, Matrix embedding, const int* token, const float* h, const int* pos,
               uint16_t* cache, Work* w, int n, cudaStream_t stream, const float* embeds = nullptr);

// Write one pair and return its normalized hidden state for the target LM
// head and the next draft step. h and out may alias. Neither path touches
// Work::streams. The scratch size is attention_scratch_bytes(capacity).
void mtp_step(const Mtp& m, Matrix embedding, const int* token, const float* h, const int* pos,
              uint16_t* cache, Work* w, float* out, void* scratch, int capacity, int bucket, cudaStream_t stream);

}  // namespace basalt::models::nemochonk
