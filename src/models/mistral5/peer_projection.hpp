#pragma once
#include <cstring>
#include "models/mistral5/kernels/peer_tiles.hpp"
// Experimental same-layer GDP split. One shared model stream, one target window at a time.
// The existing tier still handles expert routing. The second card also computes independent output rows.
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::mistral5 {
namespace asym {
// Shared by the sessions of one model. Only unbatched windows use these buffers.
class Stripe {
    static constexpr int K = 3072, N = 18432, cap = 4, rowbytes = K / 128 * 132, qbytes = K / 32 * 36, take = 4608;
    int primary = -1, helper = -1;
    cudaStream_t edge = nullptr, compute = nullptr;
    cudaEvent_t sent = nullptr, computed = nullptr, joined = nullptr;
    void *hx = nullptr, *hy = nullptr, *dx = nullptr, *dy = nullptr;
    uint8_t* buf = nullptr;
    std::unordered_map<const void*, const uint8_t*> far, next;
    std::unordered_map<const void*, int> routed;
    const void* pending = nullptr;
    void *x0 = nullptr, *x1 = nullptr, *y0 = nullptr, *y1 = nullptr;
    static constexpr int upbytes = 3072 * 3168;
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
            if (slab) cudaFree(slab);
            if (hidden) cudaFree(hidden);
            if (buf) cudaFree(buf);
            if (dx) cudaFree(dx);
            if (dy) cudaFree(dy);
            if (compute) cudaStreamDestroy(compute);
            if (computed) cudaEventDestroy(computed);
        }
        if (odd) cudaFree(odd);
        if (hx) cudaFreeHost(hx);
        if (hy) cudaFreeHost(hy);
        if (edge) cudaStreamDestroy(edge);
        if (sent) cudaEventDestroy(sent);
        if (joined) cudaEventDestroy(joined);
    }

    bool prepare(Mistral5Model& m) {
        const auto& g = m.geo();
        if (m.tp2() || m.slots() != 2 || m.adapters() || !m.tier() || m.tier()->peers().size() != 1 || g.n_embd != K ||
            g.gdp.heads != 24 || g.gdp.n != 3 || g.gdp.conv != 4 || g.gdp.conv_cols() != 16896 || g.n_moe != 28 || g.n_used != 10 ||
            g.n_latent != 768 || g.n_expert != 512)
            return false;
        primary = m.device();
        helper = m.tier()->peer()->device();
        // A direct peer may already be polling on the helper. A cooperative
        // projection needs the whole grid resident, so leave that link alone.
        int accessible = 0;
        check(cudaDeviceCanAccessPeer(&accessible, helper, primary), "peer link");
        if (accessible) return false;
        check(cudaDeviceCanAccessPeer(&accessible, primary, helper), "reverse peer link");
        if (accessible) return false;
        std::vector<const uint8_t*> sources;
        int expert = 0, mlps = 0;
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
            if (b.b.moe >= 0) routed.emplace(d.w, ++expert);
            sources.push_back(d.w);
        }
        if (sources.size() != 32 || expert != 20 || mlps != 4) return false;
        const size_t weight_bytes = (size_t)take * rowbytes;
        {
            core::OnDevice on(helper);
            cudaDeviceProp prop{};
            size_t free = 0, total = 0;
            check(cudaGetDeviceProperties(&prop, helper), "helper capabilities");
            check(cudaMemGetInfo(&free, &total), "free space");
            if (prop.major != 12 || prop.minor != 0 || !prop.cooperativeLaunch ||
                free < sources.size() * weight_bytes + 8 * upbytes + (672ull << 20))
                return false;
        }
        core::OnDevice main(primary);
        check(cudaStreamCreateWithFlags(&edge, cudaStreamNonBlocking), "edge");
        for (auto* ev : {&sent, &joined})
            check(cudaEventCreateWithFlags(ev, cudaEventDisableTiming), "main event");
        check(cudaHostAlloc(&hx, qbytes * cap, cudaHostAllocMapped | cudaHostAllocPortable), "host input");
        check(cudaHostAlloc(&hy, take * cap * 4, cudaHostAllocMapped | cudaHostAllocPortable), "host output");
        check(cudaHostGetDevicePointer(&x0, hx, 0), "map primary input");
        check(cudaHostGetDevicePointer(&y0, hy, 0), "map primary output");
        {
            core::OnDevice on(helper);
            check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking), "compute");
            check(cudaEventCreateWithFlags(&computed, cudaEventDisableTiming), "helper event");
            check(cudaHostGetDevicePointer(&x1, hx, 0), "map helper input");
            check(cudaHostGetDevicePointer(&y1, hy, 0), "map helper output");
            check(cudaMalloc(&buf, sources.size() * weight_bytes), "weights");
            check(cudaMalloc(&dx, cap * qbytes), "helper input");
            check(cudaMalloc(&dy, cap * take * 4), "helper output");
        }
        std::vector<uint8_t> blob(weight_bytes);
        constexpr int vector_mode = 2;
        std::vector<uint8_t> vec(vector_mode ? weight_bytes : 0);
        const void* prev_plain = nullptr;
        for (size_t i = 0; i < sources.size(); ++i) {
            const auto* src = sources[i];
            check(cudaMemcpy(blob.data(), src + (size_t)(N - take) * rowbytes, weight_bytes, cudaMemcpyDeviceToHost), "load source");
            core::OnDevice on(helper);
            auto* dst = buf + i * weight_bytes;
            // Preserve each 16-row boundary for all width-dependent suffixes.
            // One lane reads its two four-byte fragments from each of the paired rows.
            if (vector_mode) {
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
            }
            check(cudaMemcpy(dst, vector_mode ? vec.data() : blob.data(), weight_bytes, cudaMemcpyHostToDevice), "load destination");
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
        prepare_branch(m);
        return true;
    }
    void prepare_branch(Mistral5Model& m) {
        check(cudaMalloc(&odd, cap * K * sizeof(float)), "odd partial");
        {
            core::OnDevice on(helper);
            size_t left, total;
            check(cudaMemGetInfo(&left, &total), "ffn free");
            if (left < 8 * upbytes + (640ull << 20)) throw std::runtime_error("peer projection allocation limit");
            check(cudaMalloc(&slab, 8 * upbytes), "ffn tiles");
            check(cudaMalloc(&hidden, cap * qbytes), "ffn codes");
        }
        // Every fourth group of 32 ReLU outputs feeds one subtree of the exact paired-down reduction.
        std::vector<uint8_t> in(4 * upbytes), out(2 * upbytes);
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
            compact_down(in.data(), out.data() + upbytes);
            core::OnDevice on(helper);
            auto* dst = slab + shards.size() * 2 * upbytes;
            check(cudaMemcpy(dst, out.data(), out.size(), cudaMemcpyHostToDevice), "ffn upload");
            shards.emplace(u.w, dst);
        }
        if (shards.size() != 4) throw std::runtime_error("peer projection expected four MLPs");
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
            branch_far(tile, tile + upbytes, dx, hidden, (float*)dy, rows, clamp, compute);
            move_rows(dy, y1, K * 4, K * 4, rows, compute);
            check(cudaEventRecord(computed, compute), "ffn helper done");
        }
        check(cudaStreamWaitEvent(st, computed), "ffn partial");
        branch_finish(y, odd, (const float*)y0, rows, st);
    }

    int helper_rows(const void* key, int rows) const {
        auto slot = routed.find(key);
        if (slot == routed.end()) return take;
        static constexpr int cut[4][20] = {
            {3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072},
            {4096, 4096, 4096, 4096, 4096, 4096, 3072, 4096, 4096, 3072, 4096, 4096, 3072, 4096, 4096, 3584, 3072, 3584, 4096, 4096},
            {4096, 4096, 4096, 4096, 4096, 4096, 3072, 3072, 4096, 2560, 4096, 4096, 2560, 4096, 4096, 3072, 3072, 3072, 3072, 4096},
            {4096, 4096, 4096, 4096, 3072, 4096, 2048, 3072, 3072, 2048, 3072, 3072, 2048, 3072, 3072, 2048, 2048, 2048, 2048, 4096}};
        return cut[rows - 1][slot->second - 1];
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
        if (pre != next.end()) bring(pre->second, take * rowbytes, 72, compute);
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
