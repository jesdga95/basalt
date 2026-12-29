#pragma once

#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <algorithm>
#include <cmath>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace dec_commit_parity_test {

using namespace basalt::kernels;

constexpr int S = 128, HK = 16, HV = 48, C = 2 * HK * S + HV * S, MT = 8, ID = 128, R = 4, CELLS = 4096;
constexpr size_t GDN_FLOATS = (size_t) S * HV * S + (size_t) C * 3, TS = (size_t) (R - 1) * ID;
constexpr float EPS = 1e-6f;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

template<typename T> T* dev_rand(std::mt19937& rng, size_t n, float sd) {
    std::vector<float> h(n);
    std::normal_distribution<float> nd(0.0f, sd);
    for (auto& v : h) v = nd(rng);
    T* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(float)));
    CK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}
inline std::vector<uint8_t> host(const void* d, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    CK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
    return h;
}

struct Gdn {
    float *state0, *state, *h, *qkv, *gate, *beta, *z, *y, *gamma;
    int nl;
};
inline Gdn make_gdn(std::mt19937& rng, int nl) {
    Gdn g;
    g.nl = nl;
    g.state0 = dev_rand<float>(rng, nl * GDN_FLOATS, 0.1f);
    CK(cudaMalloc(&g.state, nl * GDN_FLOATS * 4));
    g.h = dev_rand<float>(rng, (size_t) nl * MT * C, 0.1f);
    g.qkv = dev_rand<float>(rng, (size_t) nl * MT * C, 1.0f);
    g.gate = dev_rand<float>(rng, (size_t) nl * MT * HV, 0.3f);
    g.beta = dev_rand<float>(rng, (size_t) nl * MT * HV, 0.3f);
    g.z = dev_rand<float>(rng, (size_t) MT * HV * S, 1.0f);
    g.y = dev_rand<float>(rng, (size_t) MT * HV * S, 1.0f);
    g.gamma = dev_rand<float>(rng, S, 1.0f);
    return g;
}
inline void gdn_ref(const Gdn& g, const int32_t* n_keep, cudaStream_t s) {
    for (int l = 0; l < g.nl; ++l) {
        float* st = g.state + l * GDN_FLOATS;
        gdn_conv_commit(st + (size_t) S * HV * S, g.qkv + (size_t) l * MT * C, C, n_keep, s);
        gdn_step_norm_multi(st, g.h + (size_t) l * MT * C, C, g.gate + (size_t) l * MT * HV,
                            g.beta + (size_t) l * MT * HV, g.z, g.gamma, EPS, g.y, HK, HV, MT, n_keep, s, MT);
    }
}
inline void gdn_new(const Gdn& g, const int32_t* n_keep, cudaStream_t s, int blocks = 32) {
    GdnCommitLayers a;
    a.state = g.state; a.h = g.h; a.qkv = g.qkv; a.gate = g.gate; a.beta = g.beta;
    a.state_stride = GDN_FLOATS; a.h_stride = (size_t) MT * C; a.gb_stride = (size_t) MT * HV;
    a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = g.nl; a.n_keep = n_keep;
    gdn_commit_layers(a, s, blocks);
}

struct Qsa {
    QsaCommitLayers a;
    std::vector<float*> bufs;   // per layer: tail, dead, pooled (the restore target and outputs)
    float *pooled0 = nullptr;
    size_t pooled_n = 0;
};
inline Qsa make_qsa(std::mt19937& rng, int nl, const int32_t* pos) {
    Qsa q;
    q.pooled_n = (size_t) (CELLS / R + 1) * ID;
    q.a.pos = pos; q.a.epsilon = EPS; q.a.n_layers = nl; q.a.n_tok = MT;
    for (int l = 0; l < nl; ++l) {
        QsaCommitLayer& L = q.a.layer[l];
        L.raw = dev_rand<float>(rng, (size_t) MT * ID, 1.0f);
        L.tail_snap = dev_rand<float>(rng, TS, 1.0f);
        L.gamma = dev_rand<float>(rng, ID, 1.0f);
        L.tail = dev_rand<float>(rng, TS, 1.0f);
        L.dead = dev_rand<float>(rng, ID, 1.0f);
        L.pooled = dev_rand<float>(rng, q.pooled_n, 1.0f);
        L.pooled_stride = (int) ID;
        CK(cudaMalloc(&L.block_pos, 4)); CK(cudaMemset(L.block_pos, 0, 4));
        L.max_cells = CELLS;
    }
    return q;
}
inline void qsa_ref(const Qsa& q, cudaStream_t s, const int32_t* rope_pos = nullptr) {
    const QsaShapes sh = qsa_real_shapes();
    for (int l = 0; l < q.a.n_layers; ++l) {
        const QsaCommitLayer& L = q.a.layer[l];
        CK(cudaMemcpyAsync(L.tail, L.tail_snap, TS * 4, cudaMemcpyDeviceToDevice, s));
        const QsaIndexerBuffers b{L.tail, L.dead, L.pooled, L.pooled_stride, L.block_pos};
        for (int t = 0; t < MT; ++t)
            native_qsa_indexer_append(L.raw + (size_t) t * ID, q.a.pos + t, 0, L.gamma, EPS, b, sh, L.max_cells,
                                      RopeScaling{}, s, rope_pos != nullptr ? rope_pos + t : nullptr);
    }
}
// per layer: tail | dead | pooled | block_pos bytes
inline std::vector<uint8_t> qsa_snapshot(const Qsa& q) {
    std::vector<uint8_t> all;
    for (int l = 0; l < q.a.n_layers; ++l) {
        const QsaCommitLayer& L = q.a.layer[l];
        for (const auto& v : {host(L.tail, TS * 4), host(L.dead, ID * 4), host(L.pooled, q.pooled_n * 4),
                              host(L.block_pos, 4)})
            all.insert(all.end(), v.begin(), v.end());
    }
    return all;
}
inline void qsa_restore(const Qsa& q, const std::vector<uint8_t>& snap) {
    size_t o = 0;
    for (int l = 0; l < q.a.n_layers; ++l) {
        const QsaCommitLayer& L = q.a.layer[l];
        CK(cudaMemcpy(L.tail, snap.data() + o, TS * 4, cudaMemcpyHostToDevice)); o += TS * 4;
        CK(cudaMemcpy(L.dead, snap.data() + o, ID * 4, cudaMemcpyHostToDevice)); o += ID * 4;
        CK(cudaMemcpy(L.pooled, snap.data() + o, q.pooled_n * 4, cudaMemcpyHostToDevice)); o += q.pooled_n * 4;
        CK(cudaMemcpy(L.block_pos, snap.data() + o, 4, cudaMemcpyHostToDevice)); o += 4;
    }
}

// commit_[0] = n_keep, [1] = n_keep - 1, [2 + t] = p0 + t for t < n_keep else -1
inline void set_commit(int32_t* d, int n_keep, int p0) {
    int32_t h[2 + MT];
    h[0] = n_keep; h[1] = n_keep - 1;
    for (int t = 0; t < MT; ++t) h[2 + t] = t < n_keep ? p0 + t : -1;
    CK(cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice));
}

bool finisher_tests(cudaStream_t);
void finisher_bench(cudaStream_t);
bool lazy_tests(cudaStream_t s);
void lazy_bench(cudaStream_t s);

}  // namespace dec_commit_parity_test
