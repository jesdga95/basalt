#pragma once
#include "nano.hpp"
#include <string>

namespace basalt::models::nemochonk {

// Checkpoint names use the sublayer number. A shortcut MoE shares its
// mixer's namespace, while a dense FFN has its own sublayer number.
template<class Source>
Block bind_block(int i, Source& src) {
    Block b{};
    const auto p = "layers." + std::to_string(i) + ".";
    const auto a = p + "attention.";
    auto read = [&](const std::string& k) -> Read {
        return {src.vec(k+"_connection.reader.read_logit",3), src.vec(k+"_norm.weight",width)};
    };
    auto write = [&](const std::string& k) -> Write {
        const auto writer = k+"_connection.writer.";
        return {src.vec(writer+"write_logit",3), src.vec(writer+"discount.retention_logit",3)};
    };
    b.mixer = read(p+"attention");
    b.mixer_write = write(p+"attention");
    const bool linear = pattern[i] == 'M';
    b.q = src.mat(a+"wq.weight",linear ? 3072 : 4096,width);
    b.k = src.mat(a+"wk.weight",linear ? 9216 : 256,width);
    b.v = src.mat(a+"wv.weight",linear ? 4608 : 256,width);
    b.o = src.mat(a+"wo.weight",width,linear ? 1536 : 4096);
    if (linear) {
        b.delta = {
            src.mat(a+"wo_gate.weight",1536,width), src.mat(a+"w_beta.weight",72,width),
            src.mat(a+"w_decay.weight",24,width),
            src.vec(a+"q_conv1d.weight",3072,4), src.vec(a+"k_conv1d.weight",9216,4),
            src.vec(a+"v_conv1d.weight",4608,4),
            src.vec(a+"decay.A_log",24), src.vec(a+"decay.dt_bias",24), src.vec(a+"o_norm.weight",1536)};
    } else {
        const auto j = a+"indexer.";
        b.index = {
            src.mat(j+"wq_b.weight",512,width), src.mat(j+"wk.weight",128,width),
            src.mat(j+"weights_proj.weight",4,width), src.vec(j+"q_input_norm.weight",width),
            src.vec(j+"q_input_norm.bias",width), src.vec(j+"k_norm.weight",128), src.vec(j+"k_norm.bias",128)};
    }
    const char next = pattern[i+1];
    if (next != '-' && next != 'E') return b;
    const bool moe = next == 'E';
    const auto f = moe ? p : "layers." + std::to_string(i+1) + ".";
    b.ffn = read(f+"ffn");
    b.ffn_write = write(f+"ffn");
    const auto mlp = f + (moe ? "shared_experts." : "ffn.ffn.");
    b.w1 = src.mat(mlp+"w1.weight",moe ? 4096 : 12288,width);
    b.w2 = src.mat(mlp+"w2.weight",width,moe ? 4096 : 12288);
    if (moe) {
        b.shortcut = {src.vec(p+"shortcut_moe_reader.read_logit",3), src.vec(p+"shortcut_moe_pre_norm.weight",width)};
        b.router = src.mat(p+"gate.weight",expert_count,width);
        b.down = src.mat(p+"routed_expert_down_proj.weight",768,width);
        b.up = src.mat(p+"routed_expert_up_proj.weight",width,768);
        b.bias = src.bias(p+"router_biases");
        b.latent_norm = src.vec(p+"routed_expert_norm.weight",768);
    }
    return b;
}

template<class Source>
Network bind_network(Source& src) {
    Network net{};
    net.embedding = src.mat("tok_embeddings.weight",vocab,width);
    net.head = src.mat("output.weight",vocab,width);
    net.readout = {src.vec("wide_residual_readout.read_logit",3), src.vec("norm.weight",width)};
    int j = 0;
    for (int i = 0; pattern[i]; ++i)
        if (pattern[i]=='M' || pattern[i]=='*') net.blocks[j++] = bind_block(i, src);
    return net;
}
}  // namespace basalt::models::nemochonk
