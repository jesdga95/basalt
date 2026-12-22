#include "model.hpp"

#include <algorithm>
#include <cmath>

#include "basalt/artifact/dequant.hpp"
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

template<int N> void Model::routed(int block, int n, Groups<N>* plans) {
    const Layer& l = layers[block];
    const int layer = block - 1;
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
            if (!tier->await_fetch(stream, err)) throw std::runtime_error(err);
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
    kernels::iq_embed_rows(30, embedding.dev, H * 2, input, n, H, x, stream);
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
                                 l.keys, l.values, pos, stream, D, true, capacity, nullptr, l.q8);
        // Bound attention scratch independently of the MoE window.
        for (int t = 0; t < n; t += attention_rows) {
            const int rows = std::min(attention_rows, n - t);
            kernels::GqaWindowSeg segment{l.keys, l.values, pos + t, rows, pos + t + rows, capacity, capacity, false, l.q8};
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
            else if (n <= VerifyRows) routed(i, n, host->verify);
            else routed(i, n, host->batch);
        }
        // The projector reads the outputs of layers 1, 7, 13, 19 and 25.
        if (draft && i % 6 == 1) {
            constexpr size_t stride = H * sizeof(uint16_t);
            check(cudaMemcpy2DAsync(draft->taps + (i / 6) * H, Stages * stride, residual, stride, stride, n,
                                    cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (draft) {
        wg::gemm(draft->fc, draft->taps, n, workspace, stream);
        wg::norm_pack(x, draft->hidden_norm, Eps, H, n, act, nullptr, stream);
        for (const auto& l : draft->layers) {
            wg::gemm(l.context, act, n, workspace, stream);
            kernels::attn_qk_prepare(nullptr, k, v, nullptr, l.k_norm, Eps, rope, pos3, n, 0, KvHeads, nullptr,
                                     l.keys, l.values, pos, stream, D, false, capacity, nullptr, l.q8);
        }
    }
    if (with_head) {
        wg::norm_pack(residual, final_norm, Eps, H, n, act, nullptr, stream);
        wg::gemm(head, act, n, workspace, stream);
    }
    tier->pump(-1, 3);
    check(cudaStreamSynchronize(stream));
}

void Model::propose(int anchor, int pos, int n) {
    auto& ds = *draft;
    int32_t tokens[Block], positions[3 * Block];
    // The whole trained block participates in bidirectional attention.
    const int count = std::min(Block, capacity - pos);
    for (int i = 0; i < count; ++i) {
        tokens[i] = i ? 5 : anchor;
        std::fill_n(positions + 3 * i, 3, pos + i);
    }
    check(cudaMemcpyAsync(input, tokens, count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(pos3, positions, 3 * count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    kernels::iq_embed_rows(30, embedding.dev, H * 2, input, count, H, x, stream);
    kernels::to_bf16(x, residual, count * H, stream);
    kernels::RopeSpec rope;
    rope.rot = D;
    rope.theta = rope.scaling.freq_base = Theta;
    for (const auto& l : ds.layers) {
        wg::norm_pack(residual, l.attn_norm, Eps, H, count, act, nullptr, stream);
        wg::gemm(l.qkv, act, count, workspace, stream);
        kernels::attn_qk_prepare(qgate, k, v, l.q_norm, l.k_norm, Eps, rope, pos3, count, Heads, KvHeads, query,
                                 l.keys, l.values, pos, stream, D, false, capacity, nullptr, l.q8);
        kernels::GqaWindowSeg segment{l.keys, l.values, pos, count, pos + count, capacity, capacity, true, l.q8};
        kernels::gqa_window_attn_segs(query, Heads, KvHeads, D, &segment, 1, workspace.partial, pos + count,
                                      nullptr, stream, false, (uint16_t*) intermediate);
        wg::gemm(l.output, intermediate, count, workspace, stream);
        wg::norm_pack(residual, l.ffn_norm, Eps, H, count, act, nullptr, stream);
        wg::gemm(l.gate_up, act, count, workspace, stream);
        kernels::swiglu_bf16(gate, up, intermediate, count, Dense, Dense, stream);
        wg::gemm(l.down, intermediate, count, workspace, stream);
    }
    wg::norm_pack(residual, ds.norm, Eps, H, n, act, ds.features, stream);
    wg::gemm(ds.head, act, n, workspace, stream);
    check(cudaMemcpyAsync(host->x, ds.features, n * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
    ds.anchor = anchor;
    ds.pending = n;
}

Result Session::draft_begin(int32_t anchor, int64_t pos, int n) try {
    if (!m.draft) return {Status::NotImplemented, "no DSpark weights"};
    if (n < 1 || n >= max_window() || pos < 0 || pos > valid || pos >= m.capacity ||
        anchor < 0 || anchor >= Vocab) return error("invalid DSpark block");
    valid = (int) pos;
    n = std::min(n, m.capacity - valid - 1);
    if (!n) return {Status::NotImplemented, "no room for drafts"};
    m.propose(anchor, valid, n);
    return {};
} catch (const std::exception& e) { return error(e.what()); }

Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) try {
    n = 0;
    if (!m.draft || !m.draft->pending || !ids || !conf || max_n < 0) return error("invalid DSpark result");
    auto& ds = *m.draft;
    const int count = ds.pending;
    ds.pending = 0;
    check(cudaStreamSynchronize(m.stream));
    kernels::SamplerParams greedy{};
    greedy.greedy = true;
    for (; n < std::min(max_n, count); ++n) {
        // Confidence depends on the previous token, before the vocabulary projection.
        constexpr size_t row_bytes = Rank * sizeof(uint16_t);
        const size_t offset = size_t(n ? ids[n - 1] : ds.anchor) * row_bytes;
        const bool in_vram = ds.w1.in_vram();
        const auto* row = static_cast<const uint8_t*>(in_vram ? ds.w1.dev : ds.w1.host) + offset;
        uint8_t host_row[row_bytes];
        if (in_vram) check(cudaMemcpy(host_row, row, row_bytes, cudaMemcpyDeviceToHost));
        float prev[Rank];
        dequantize_bf16(in_vram ? host_row : row, prev, Rank);
        float score = ds.intercept;
        for (int j = 0; j < H; ++j) score += m.host->x[n * H + j] * ds.projection[j];
        for (int j = 0; j < Rank; ++j) score += prev[j] * ds.projection[H + j];
        conf[n] = 1.f / (1.f + std::exp(-score));
        if (need && !need(conf, n, count)) break;
        check(cudaMemcpyAsync(m.act, row, row_bytes, in_vram ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, m.stream));
        ds.markov.m[0].y = ds.base + n * Vocab;
        wg::gemm(ds.markov, m.act, 1, m.workspace, m.stream);
        kernels::sample_tokens(ds.markov.m[0].y, 1, Vocab, nullptr, 0, greedy, m.input, m.stream);
        check(cudaMemcpyAsync(ids + n, m.input, sizeof(int32_t), cudaMemcpyDeviceToHost, m.stream));
        check(cudaStreamSynchronize(m.stream));
    }
    return {};
} catch (const std::exception& e) { return error(e.what()); }

}  // namespace basalt::models::minicpm5
