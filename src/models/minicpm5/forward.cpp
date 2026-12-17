#include "model.hpp"

#include <algorithm>

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/router.hpp"

namespace basalt::models::minicpm5 {

template<int N> void Model::tiles(int bank, int n, const Groups<N>& plan) {
    if (!plan.count) return;
    auto* d = reinterpret_cast<Groups<N>*>(groups + bank);
    check(cudaMemcpyAsync(d, &plan, sizeof(plan), cudaMemcpyHostToDevice, stream));
    const kernels::moe::TilePlan tile{d->ptr, d->start, &d->count, d->dst, d->tok, plan.start[plan.count]};
    const kernels::moe::Experts experts{nullptr, Blob, Experts, H, FF};
    kernels::moe::gate_up_tile(experts, tile, x, n, xh, hidden, stream);
    kernels::moe::down_tile(experts, tile, hidden, workspace.partial, stream);
}

template<int N> void Model::routed(int layer, int n, Groups<N>* plans) {
    const Layer& l = layers[layer];
    kernels::RouterArgs args;
    args.n_expert = Experts;
    args.n_embd = H;
    args.k = Used;
    args.weight_scale = Scale;
    args.gate = kernels::RouterGate::Sigmoid;
    kernels::router_bf16(x, l.router, l.bias, n, args, scores, ids, weights, stream);
    check(cudaMemcpyAsync(host->ids, ids, n * Used * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(host->x, x, n * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
    // The shared expert needs no routing decisions. Queue it while the host
    // waits for the selected IDs, then let it overlap the tier lookup.
    check(cudaEventRecord(routes_ready, stream));
    wg::gemm(l.gate_up, act, n, workspace, stream);
    if (l.gate_up.fmt == wg::Format::Bf16) kernels::swiglu_bf16(gate, up, intermediate, n, FF, FF, stream);
    wg::gemm(l.down, intermediate, n, workspace, stream);
    tier->pump(layer, 3);
    check(cudaEventSynchronize(routes_ready));

    // Bucket the token/slot pairs in first-use order, sharing a lookup and
    // one weight read across all tokens that selected the same expert.
    constexpr int Limit = Groups<N>::Limit;
    int32_t unique[Limit], start[Limit + 1] = {}, tok[N], dst[N], cpu_row[N];
    int count = 0;
    if constexpr (N == Used) {
        count = Used;
        for (int i = 0; i < Used; ++i) {
            unique[i] = host->ids[i];
            start[i + 1] = i + 1;
            tok[i] = 0;
            dst[i] = i;
        }
    } else {
        int slot[Experts] = {}, next[Limit];
        for (int i = 0; i < n * Used; ++i) {
            const int e = host->ids[i];
            if (!slot[e]) {
                unique[count] = e;
                slot[e] = ++count;
            }
            ++start[slot[e]];
        }
        for (int i = 0; i < count; ++i) {
            next[i] = start[i];
            start[i + 1] += start[i];
        }
        for (int i = 0; i < n * Used; ++i) {
            const int j = next[slot[host->ids[i]] - 1]++;
            tok[j] = i / Used;
            dst[j] = i;
        }
    }
    core::ExpertTier::Lookup lookup;
    std::string err;
    if (!tier->lookup(layer, unique, count, lookup, err)) throw std::runtime_error(err);
    const int fetched = n == 1 ? tier->fetch(layer, lookup) : tier->fetch_rows(layer, lookup, start);
    for (int b = 0; b < 2; ++b) plans[b].count = plans[b].start[0] = 0;
    bool cpu = false, reading = false;
    int misses = 0;
    for (int i = 0; i < count; ++i) {
        if (!lookup.dev[i]) {
            if (lookup.reading[i]) reading = true;
            else cpu = true;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                cpu_row[j] = misses;
                host->cpu_dst[misses++] = dst[j];
            }
            continue;
        }
        auto& plan = plans[lookup.fetched[i] ? 1 : 0];
        const int g = plan.count++;
        plan.ptr[g] = reinterpret_cast<unsigned long long>(lookup.dev[i]);
        int at = plan.start[g];
        for (int j = start[i]; j < start[i + 1]; ++j) {
            plan.dst[at] = dst[j];
            plan.tok[at++] = tok[j];
        }
        plan.start[g + 1] = at;
    }
    auto start_cpu = [&](bool from_file) {
        tier->start_cpu_rows(layer, host->x, lookup, start, tok, cpu_row, host->rows, from_file);
    };
    if (cpu) start_cpu(false);
    try {
        tiles(0, n, plans[0]);
        if (fetched) {
            tier->await_fetch(stream);
            tiles(1, n, plans[1]);
            tier->release_fetch(stream);
        }
    } catch (...) {
        if (cpu) tier->finish_cpu();
        throw;
    }
    if (cpu) tier->finish_cpu();
    if (reading) {
        if (!tier->await_reads(err)) throw std::runtime_error(err);
        start_cpu(true);
        tier->finish_cpu();
    }
    // Read the pool's compact, mapped output once, leaving GPU slots intact.
    float* pairs = workspace.partial;
    if (misses) kernels::scatter_rows_f32(mapped->rows, pairs, mapped->cpu_dst, misses, H, stream);
    kernels::moe::combine(residual, pairs, weights, nullptr, 0, shared, n, Used, H, stream);
    if (cpu || reading) tier->promote(layer, lookup);
    tier->mark_gap(stream);
}

void Model::forward(const int32_t* tokens, int n, int pos, bool with_head) {
    if (!pos) tier->forget_use();
    tier->begin_token(n);
    int32_t positions[Window * 3];
    for (int i = 0; i < n; ++i) {
        positions[3 * i] = positions[3 * i + 1] = positions[3 * i + 2] = pos + i;
    }
    check(cudaMemcpyAsync(input, tokens, n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(pos3, positions, n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    kernels::iq_embed_rows(30, embedding, H * 2, input, n, H, x, stream);
    kernels::to_bf16(x, residual, n * H, stream);
    // Only live KV chunks need splits. Below the split limit each chunk
    // still gets its own block, so the merge order stays the same.
    const int cells = pos + n;
    const auto per_row = kernels::gqa_decode_scratch_floats(cells, 1, Heads, D);
    const int attention_rows = std::min<size_t>(n, workspace.partial_floats / per_row);
    kernels::RopeSpec rope;
    rope.rot = D;
    rope.theta = rope.scaling.freq_base = Theta;
    for (int i = 0; i < Layers; ++i) {
        const Layer& l = layers[i];
        wg::norm_pack(residual, l.attn_norm, Eps, H, n, act, nullptr, stream);
        wg::gemm(l.qkv, act, n, workspace, stream);
        kernels::attn_qk_prepare(qgate, k, v, nullptr, nullptr, Eps, rope, pos3, n, Heads, KvHeads, query,
                                 l.keys, l.values, pos, stream, D, true, capacity);
        // Bound attention scratch independently of the MoE window.
        for (int t = 0; t < n; t += attention_rows) {
            const int rows = std::min(attention_rows, n - t);
            kernels::GqaWindowSeg segment{l.keys, l.values, pos + t, rows, pos + t + rows, capacity, capacity};
            segment.causal = true;
            kernels::gqa_window_attn_segs(query + t * Q, Heads, KvHeads, D, &segment, 1, workspace.partial, cells,
                                          nullptr, stream, false, (uint16_t*) intermediate + t * Q, qgate + 2 * t * Q);
        }
        wg::gemm(l.output, intermediate, n, workspace, stream);
        wg::norm_pack(residual, l.ffn_norm, Eps, H, n, act, x, stream);
        if (i == 0) {
            wg::gemm(l.gate_up, act, n, workspace, stream);
            wg::gemm(l.down, intermediate, n, workspace, stream);
        } else {
            if (n == 1) routed(i, n, host->single);
            else routed(i, n, host->batch);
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
