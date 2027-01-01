#pragma once
#include <cstring>
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/peer_balance.hpp"
#include "models/mistral5/kernels/peer_tiles.hpp"
// One shared model stream, one target window at a time.
// The existing tier still handles expert routing. The second card also computes independent output rows.
#include "basalt/core/on_device.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::models::mistral5 {
namespace asym {
// Shared by the sessions of one model. Only unbatched windows use these buffers.
class Stripe {
    static constexpr int K = input, N = 18432, cap = 4, rowbytes = stride, qbytes = K / 32 * 36;
    int take = 0, prefetch_blocks = 0;
    Division plan[cap]{};
    Balance feedback[cap]{};
    cudaEvent_t started = nullptr, finished = nullptr;
    int measured = -1, variant = 0;
    int primary = -1, helper = -1;
    cudaStream_t edge = nullptr, compute = nullptr;
    cudaEvent_t sent = nullptr, computed = nullptr, joined = nullptr;
    void *hx = nullptr, *hy = nullptr, *dx = nullptr, *dy = nullptr;
    uint8_t* buf = nullptr;
    std::unordered_map<const void*, const uint8_t*> far, next;
    std::unordered_set<const void*> routed;
    const void* pending = nullptr;
    void *x0 = nullptr, *x1 = nullptr, *y0 = nullptr, *y1 = nullptr;
    // Shard the vocabulary proxy on complete output rows. The primary
    // keeps the entire table for prompt, fallback, batches and constrained draws.
    uint8_t* vocab = nullptr;
    float *scores = nullptr, *transit = nullptr;
    cudaStream_t collect = nullptr;
    cudaEvent_t collected = nullptr;
    int kept = 0, send[cap]{};
    void* aux = nullptr;
    void prepare_vocab(const Mistral5Model& m);
    uint8_t* slab = nullptr;
    void* hidden = nullptr;
    float* odd = nullptr;
    std::unordered_map<const void*, uint8_t*> shards;

public:
    ~Stripe() {
        if (primary < 0) return;
        core::OnDevice main(primary);
        if (edge) cudaStreamSynchronize(edge);
        if (helper >= 0) {
            core::OnDevice on(helper);
            if (compute) cudaStreamSynchronize(compute);
            if (aux) cudaFree(aux);
            if (vocab) cudaFree(vocab);

            if (slab) cudaFree(slab);
            if (hidden) cudaFree(hidden);
            if (buf) cudaFree(buf);
            if (dx) cudaFree(dx);
            if (dy) cudaFree(dy);
            if (compute) cudaStreamDestroy(compute);
            if (computed) cudaEventDestroy(computed);
        }
        if (transit) cudaFreeHost(transit);
        if (odd) cudaFree(odd);
        if (hx) cudaFreeHost(hx);
        if (hy) cudaFreeHost(hy);
        if (collect) cudaStreamDestroy(collect);
        if (collected) cudaEventDestroy(collected);
        if (edge) cudaStreamDestroy(edge);
        if (started) cudaEventDestroy(started);
        if (finished) cudaEventDestroy(finished);
        if (sent) cudaEventDestroy(sent);
        if (joined) cudaEventDestroy(joined);
    }

    bool eligible(Mistral5Model& m, int reserve_mib) {
        const auto& g = m.geo();
        if (m.tp2() || (m.slots() != 1 && m.slots() != 2) || m.adapters() || !m.tier() || m.tier()->peers().size() != 1 || g.n_embd != K ||
            g.gdp.heads != 24 || g.gdp.n != 3 || g.gdp.conv != 4 || g.gdp.conv_cols() != 16896 || g.n_moe != 28 || g.n_used != 10 ||
            g.n_latent != 768 || g.n_expert != 512)
            return false;
        if (reserve_mib <= 0 || (size_t(reserve_mib) << 20) < helper_bytes(cut(0))) return false;
        primary = m.device();
        helper = m.tier()->peer()->device();
        // A direct peer may already be polling on the helper. A cooperative
        // projection needs the whole grid resident, so leave that link alone.
        int accessible = 0;
        check(cudaDeviceCanAccessPeer(&accessible, helper, primary), "peer link");
        if (accessible) return false;
        check(cudaDeviceCanAccessPeer(&accessible, primary, helper), "reverse peer link");
        if (accessible) return false;
        int mapped = 0;
        check(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, primary), "primary mapping");
        if (!mapped) return false;
        {
            core::OnDevice on(helper);
            cudaDeviceProp prop{};
            size_t free = 0, total = 0;
            check(cudaGetDeviceProperties(&prop, helper), "helper capabilities");
            check(cudaMemGetInfo(&free, &total), "free space");
            if (!core::cuda_cc_peer_compiled(prop.major, prop.minor) || !prop.cooperativeLaunch || !prop.canMapHostMemory) return false;
            take = capacity(reserve_mib, free);
            if (!take) return false;
            prefetch_blocks = prop.multiProcessorCount * 2;
        }
        return true;
    }

    bool prepare(Mistral5Model& m) {
        try {
            return initialize(m);
        } catch (const NoSpace&) {
            // The caller owns a temporary Stripe. Its destructor releases any allocations made before the miss.
            return false;
        }
    }

private:
    struct NoSpace {};
    static void allocate(cudaError_t status, const char* how) {
        if (status == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            throw NoSpace{};
        }
        check(status, how);
    }

    bool initialize(Mistral5Model& m) {
        std::vector<const uint8_t*> sources;
        int mlps = 0;
        for (const auto& b : m.blocks()) {
            if (b.b.kind == Kind::Mlp) {
                if (!b.up.w || !b.down.w || b.up.rows != 12288 || b.up.K != K || b.up.paired || b.down.rows != K ||
                    b.down.K != 12288 || !b.down.paired)
                    return false;
                ++mlps;
            }
            if (b.b.kind != Kind::Gdp) continue;
            const auto& d = b.gdp.in;
            if (!d.w || d.rows != N || d.K != K || d.paired || b.gdp.out.K != 1536 || b.gdp.out.rows != 3072 || b.gdp.out.paired)
                return false;
            if (b.b.moe >= 0) routed.insert(d.w);
            sources.push_back(d.w);
        }
        if (sources.size() != 32 || routed.size() != 20 || mlps != 4) return false;
        const size_t weight_bytes = (size_t)take * rowbytes;
        core::OnDevice main(primary);
        allocate(cudaStreamCreateWithFlags(&edge, cudaStreamNonBlocking), "edge");
        for (auto* ev : {&sent, &joined})
            allocate(cudaEventCreateWithFlags(ev, cudaEventDisableTiming), "main event");
        allocate(cudaHostAlloc(&hx, qbytes * cap, cudaHostAllocMapped | cudaHostAllocPortable), "host input");
        allocate(cudaHostAlloc(&hy, output_width(take) * cap * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable), "host output");
        check(cudaHostGetDevicePointer(&x0, hx, 0), "map primary input");
        check(cudaHostGetDevicePointer(&y0, hy, 0), "map primary output");
        {
            core::OnDevice on(helper);
            allocate(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking), "compute");
            allocate(cudaEventCreateWithFlags(&computed, cudaEventDisableTiming), "helper event");
            check(cudaHostGetDevicePointer(&x1, hx, 0), "map helper input");
            check(cudaHostGetDevicePointer(&y1, hy, 0), "map helper output");
            allocate(cudaMalloc(&buf, sources.size() * weight_bytes), "weights");
            allocate(cudaMalloc(&dx, cap * qbytes), "helper input");
            allocate(cudaMalloc(&dy, cap * output_width(take) * sizeof(float)), "helper output");
        }
        std::vector<uint8_t> blob(weight_bytes);
        std::vector<uint8_t> vec(weight_bytes);
        const void* prev_plain = nullptr;
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto* src = sources[i];
            check(cudaMemcpy(blob.data(), src + (size_t)(N - take) * rowbytes, weight_bytes, cudaMemcpyDeviceToHost), "load source");
            core::OnDevice on(helper);
            auto* dst = buf + i * weight_bytes;
            // Preserve each 16-row boundary for all width-dependent suffixes.
            // One lane reads its two four-byte fragments from each of the paired rows.
            for (int r = 0; r < take; r += 16) {
                auto* tile = vec.data() + (size_t)r * rowbytes;
                for (int u = 0; u < K / 32; u++)
                    for (int j = 0; j < 16; j++) {
                        const auto* base = blob.data() + (size_t)(r + j) * rowbytes + 132 * (u / 4);
                        const auto* data = base + 4 + 32 * (u % 4);
                        tile[K * 16 + u * 16 + 2 * (j % 8) + j / 8] = base[u % 4];
                        for (int v = 0; v < 4; v++) {
                            auto* dst4 = tile + 512 * u + 16 * (4 * (j % 8) + v) + 8 * (j / 8);
                            std::memcpy(dst4, data + 4 * v, 4);
                            std::memcpy(dst4 + 4, data + 16 + 4 * v, 4);
                        }
                    }
            }
            check(cudaMemcpy(dst, vec.data(), weight_bytes, cudaMemcpyHostToDevice), "load destination");
            far.emplace(src, dst);
            if (!routed.count(src)) {
                if (prev_plain) next.emplace(prev_plain, dst);
                prev_plain = src;
            }
        }
        // Load modules before capture, with the same dimensions, and no outstanding helper work.
        {
            core::OnDevice on(helper);
            check(cudaStreamSynchronize(nullptr), "complete helper uploads");
            bring(buf, 1024, 1, compute);
            move_rows(buf, dx, 1024, 1024, 1, compute);
            check(cudaMemsetAsync(dx, 0, qbytes * cap, compute), "warmup");
            std::memset(hx, 0, qbytes * cap);
            helper_grid(x1, dx, buf, dy, take, 1, compute);
            check(cudaStreamSynchronize(compute), "warmup sync");
        }
        if (!prepare_branch(m)) return false;
        if (!calibrate(m, sources)) return false;
        return true;
    }
    bool calibrate(const Mistral5Model& model, const std::vector<const uint8_t*>& sources);

    bool prepare_branch(Mistral5Model& m) {
        allocate(cudaMalloc(&odd, cap * K * sizeof(float)), "odd partial");
        {
            core::OnDevice on(helper);
            size_t left, total;
            check(cudaMemGetInfo(&left, &total), "ffn free");
            if (left < 8 * up_bytes + (640ull << 20)) return false;
            allocate(cudaMalloc(&slab, 8 * up_bytes), "ffn tiles");
            allocate(cudaMalloc(&hidden, cap * qbytes), "ffn codes");
        }
        // Every fourth group of 32 ReLU outputs feeds one subtree of the exact paired-down reduction.
        std::vector<uint8_t> in(4 * up_bytes), out(2 * up_bytes);
        for (const auto& block : m.blocks()) {
            if (block.b.kind != Kind::Mlp) continue;
            const auto& u = block.up;
            const auto& v = block.down;
            if (!u.w || u.K != K || u.rows != 12288 || u.paired || !v.w || v.rows != K || v.K != 12288 || !v.paired ||
                shards.size() >= 4)
                throw std::runtime_error("peer projection invalid FFN");
            check(cudaMemcpy(in.data(), u.w, in.size(), cudaMemcpyDeviceToHost), "ffn up source");
            compact_up(in.data(), out.data());
            check(cudaMemcpy(in.data(), v.w, in.size(), cudaMemcpyDeviceToHost), "ffn down source");
            compact_down(in.data(), out.data() + up_bytes);
            core::OnDevice on(helper);
            auto* dst = slab + shards.size() * 2 * up_bytes;
            check(cudaMemcpy(dst, out.data(), out.size(), cudaMemcpyHostToDevice), "ffn upload");
            shards.emplace(u.w, dst);
        }
        return shards.size() == 4;
    }

public:
    Mx8 next_gdp_prefix(const Mistral5Model& m, int rows, size_t bi) const;
    void tune_proxy(const Mistral5Model& m) {
        try { prepare_vocab(m); }
        catch (const NoSpace&) { for (int& n : send) n = 0; }
    }
    bool share_vocab(int cols) const { return cols > 0 && cols <= cap && send[cols - 1] > 0; }
    void readout(const Mistral5Model& m, const void* q, float* out, int cols, float depth, cudaStream_t stream, bool probe = false) {
        const auto& head = m.head();
        kernels::PdlScope plain(false);
        const int n = send[cols - 1], pitch = (int)head.rows;
        const size_t bytes = size_t(n) * sizeof(float);
        // Only a few KiB of readout codes. Keep both halves on the same
        // paths as the peer projection, with the original publish event.
        static_assert(qbytes % 16 == 0);
        const bool tiled = (reinterpret_cast<uintptr_t>(q) & 15u) == 0;
        if (tiled) move_rows(q, x0, qbytes, qbytes, cols, stream);
        else check(cudaMemcpyAsync(hx, q, qbytes * cols, cudaMemcpyDeviceToHost, stream), "vocab input");
        check(cudaEventRecord(sent, stream), "vocab publish");
        {
            core::OnDevice on(helper);
            check(cudaStreamWaitEvent(compute, sent), "vocab wait");
            if (tiled) move_rows(x1, dx, qbytes, qbytes, cols, compute);
            else check(cudaMemcpyAsync(dx, hx, qbytes * cols, cudaMemcpyHostToDevice, compute), "vocab receive");
            kernels::mx_vhead_slab(vocab, kept, kept - n, dx, scores, n, n, cols, aux, compute);

            check(cudaEventRecord(computed, compute), "vocab result");
        }
        // The helper's result occupies a disjoint suffix in each column.
        // Transfer it as soon as the peer finishes, beside the main scan.
        check(cudaStreamWaitEvent(collect, computed), "readout team");
        check(cudaMemcpy2DAsync(out + pitch - n, pitch * sizeof(float), transit, bytes, bytes, cols,
                                cudaMemcpyHostToDevice, collect), "vocab collect");
        check(cudaEventRecord(collected, collect), "readout suffix");
        kernels::mx_vhead_slab(m.vproxy(), pitch, 0, q, out, pitch - n, pitch, cols, m.vhead_scratch(), stream);
        check(cudaStreamWaitEvent(stream, collected), "vocab join");
        kernels::mx_vhead_recut(out, pitch, cols, m.vhead_scratch(), depth, stream);
        if (!probe) kernels::mx_vhead_rescore(head.w, q, out, K, pitch, cols, m.vhead_scratch(), stream);

    }
    void* mirror() const { return x0; }
    void dense(const Mx8& up, const Mx8& down, const void* q, void* temp, float* y, int rows, float clamp, cudaStream_t st) {
        auto* tile = shards.at(up.w);
        kernels::PdlScope plain(false);
        check(cudaEventRecord(sent, st), "ffn publish");
        branch_near(up.w, down.w, q, temp, y, odd, rows, clamp, st);
        {
            core::OnDevice on(helper);
            check(cudaStreamWaitEvent(compute, sent), "ffn activation");
            move_rows(x1, dx, qbytes, qbytes, rows, compute);
            branch_far(tile, tile + up_bytes, dx, hidden, (float*)dy, rows, clamp, compute);
            move_rows(dy, y1, K * 4, K * 4, rows, compute);
            check(cudaEventRecord(computed, compute), "ffn helper done");
        }
        check(cudaStreamWaitEvent(st, computed), "ffn partial");
        branch_finish(y, odd, (const float*)y0, rows, st);
    }

    void restore(int rows) { plan[rows - 1] = feedback[rows - 1].choices[0]; }
    int choose(int rows, uint64_t key);
    bool replay(core::CapturedGraph& graph, int rows, cudaStream_t stream, std::string& err);
    void disable(int rows) { feedback[rows - 1].disabled = true; }
    bool share_dense(int rows) const { return plan[rows - 1].dense; }
    int helper_rows(const void* key, int rows) const {
        const auto& d = plan[rows - 1];
        return routed.count(key) ? d.routed : d.plain;
    }
    void start(const Mx8& m, int rows, cudaStream_t st) {
        if (pending) throw std::runtime_error("duplicate projection");
        pending = m.w;
        kernels::PdlScope plain(false);
        check(cudaEventRecord(sent, st), "publish activation");
        core::OnDevice on(helper);
        check(cudaStreamWaitEvent(compute, sent), "wait activation");
        const int n = helper_rows(m.w, rows);
        const auto* suffix = far.at(m.w) + (size_t)(take - n) * rowbytes;
        helper_grid(x1, dx, suffix, y1, n, rows, compute);
        check(cudaEventRecord(computed, compute), "helper result");
        auto pre = next.find(m.w);
        if (pre != next.end()) bring(pre->second + (size_t)(take - n) * rowbytes, n * rowbytes, prefetch_blocks, compute);
    }
    const float* product(const Mx8& m, const void* q, float* y, int rows, cudaStream_t st, const float* xa, const uint16_t* ab_w,
                         float* ab, int& n) {
        if (m.w != pending) throw std::runtime_error("unmatched projection");
        kernels::PdlScope plain(false);
        n = helper_rows(m.w, rows);
        check(cudaStreamWaitEvent(edge, sent), "wait activation");
        kernels::bf16_gemv_fp32_mmvf_multi(xa, K, ab_w, ab, 96, K, 96, rows, edge);
        four_grid(m.w, q, y, N - n, N, rows, st);
        check(cudaStreamWaitEvent(st, computed), "wait helper");
        check(cudaEventRecord(joined, edge), "join coefficients");
        check(cudaStreamWaitEvent(st, joined), "wait coefficients");
        pending = nullptr;
        return static_cast<const float*>(y0);
    }
};
} // namespace asym
} // namespace basalt::models::mistral5
