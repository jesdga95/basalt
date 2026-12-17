#include "model.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/router.hpp"

namespace basalt::models::minicpm5 {

void Model::tiles(int bank) {
    const auto& plan = host->groups[bank];
    if (!plan.count) return;
    auto* d = groups + bank;
    check(cudaMemcpyAsync(d, &plan, sizeof(plan), cudaMemcpyHostToDevice, stream));
    const kernels::moe::TilePlan tile{d->ptr, d->start, &d->count, d->dst, d->tok, plan.count};
    const kernels::moe::Experts experts{nullptr, Blob, Experts, H, FF};
    kernels::moe::gate_up_tile(experts, tile, x, 1, xh, hidden, stream);
    kernels::moe::down_tile(experts, tile, hidden, pairs, stream);
}

void Model::routed(int layer) {
    const Layer& l = layers[layer];
    kernels::RouterArgs args;
    args.n_expert = Experts;
    args.n_embd = H;
    args.k = Used;
    args.weight_scale = Scale;
    args.gate = kernels::RouterGate::Sigmoid;
    kernels::router_bf16(x, l.router, l.bias, 1, args, scores, ids, weights, stream);
    check(cudaMemcpyAsync(host->ids, ids, sizeof(host->ids), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(host->x, x, sizeof(host->x), cudaMemcpyDeviceToHost, stream));
    tier->pump(layer, 3);
    check(cudaStreamSynchronize(stream));

    core::ExpertTier::Lookup lookup;
    std::string err;
    if (!tier->lookup(layer, host->ids, Used, lookup, err)) throw std::runtime_error(err);
    const int fetched = tier->fetch(layer, lookup);
    host->groups[0] = {};
    host->groups[1] = {};
    bool cpu = false, reading = false;
    for (int i = 0; i < Used; ++i) {
        if (!lookup.dev[i]) {
            if (lookup.reading[i]) reading = true;
            else cpu = true;
            continue;
        }
        auto& plan = host->groups[lookup.fetched[i] ? 1 : 0];
        const int j = plan.count++;
        plan.ptr[j] = reinterpret_cast<unsigned long long>(lookup.dev[i]);
        plan.dst[j] = i;
        plan.start[j + 1] = j + 1;
    }
    if (cpu) tier->start_cpu(layer, host->x, lookup, host->rows);
    try {
        tiles(0);
        wg::gemm(l.gate_up, act, 1, workspace, stream);
        if (l.gate_up.fmt == wg::Format::Bf16) kernels::swiglu_bf16(gate, up, intermediate, 1, FF, FF, stream);
        wg::gemm(l.down, intermediate, 1, workspace, stream);
        if (fetched) {
            tier->await_fetch(stream);
            tiles(1);
            tier->release_fetch(stream);
        }
    } catch (...) {
        if (cpu) tier->finish_cpu();
        throw;
    }
    if (cpu) tier->finish_cpu();
    if (reading) {
        if (!tier->await_reads(err)) throw std::runtime_error(err);
        tier->start_cpu(layer, host->x, lookup, host->rows, true);
        tier->finish_cpu();
    }
    // A CPU run fills just its original slots, leaving both GPU groups intact.
    for (int i = 0; i < Used;) {
        if (lookup.dev[i]) { ++i; continue; }
        const int first = i;
        while (i < Used && !lookup.dev[i]) ++i;
        check(cudaMemcpyAsync(pairs + first * H, host->rows + first * H, (size_t) (i - first) * H * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
    }
    kernels::moe::combine(residual, pairs, weights, nullptr, 0, shared, 1, Used, H, stream);
    if (cpu || reading) tier->promote(layer, lookup);
    tier->mark_gap(stream);
}

void Model::forward(int32_t token, int pos, bool with_head) {
    if (!pos) tier->forget_use();
    tier->begin_token();
    const int32_t positions[3] = {pos, pos, pos};
    check(cudaMemcpyAsync(input, &token, sizeof(token), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(pos3, positions, sizeof(positions), cudaMemcpyHostToDevice, stream));
    kernels::iq_embed_rows(30, embedding, H * 2, input, 1, H, x, stream);
    kernels::to_bf16(x, residual, H, stream);
    kernels::RopeSpec rope;
    rope.rot = D;
    rope.theta = rope.scaling.freq_base = Theta;
    for (int i = 0; i < Layers; ++i) {
        const Layer& l = layers[i];
        wg::norm_pack(residual, l.attn_norm, Eps, H, 1, act, nullptr, stream);
        wg::gemm(l.qkv, act, 1, workspace, stream);
        kernels::attn_qk_prepare(qgate, k, v, nullptr, nullptr, Eps, rope, pos3, 1, Heads, KvHeads, query,
                                 l.keys, l.values, pos, stream, D, true, capacity);
        kernels::GqaWindowSeg segment{l.keys, l.values, pos, 1, pos + 1, capacity, capacity};
        segment.causal = true;
        kernels::gqa_window_attn_segs(query, Heads, KvHeads, D, &segment, 1, scratch, capacity, nullptr,
                                      stream, false, (uint16_t*) intermediate, qgate);
        wg::gemm(l.output, intermediate, 1, workspace, stream);
        wg::norm_pack(residual, l.ffn_norm, Eps, H, 1, act, x, stream);
        if (i == 0) {
            wg::gemm(l.gate_up, act, 1, workspace, stream);
            wg::gemm(l.down, intermediate, 1, workspace, stream);
        } else {
            routed(i);
        }
    }
    if (with_head) {
        wg::norm_pack(residual, final_norm, Eps, H, 1, act, nullptr, stream);
        wg::gemm(head, act, 1, workspace, stream);
    }
    tier->pump(-1, 3);
    check(cudaStreamSynchronize(stream));
}

}  // namespace basalt::models::minicpm5
