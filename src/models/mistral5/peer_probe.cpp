// src/models/mistral5/peer_probe.cpp - see peer_probe.hpp.
#include "models/mistral5/peer_probe.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

constexpr int kBlobs = 136;   // experts the probe's card holds: about 170 pairs on about 97 experts of a 64 row window's 640
constexpr int kWarm = 3, kRuns = 5, kIters = 4;

struct Gpu {   // what the probe took from the card, given back in any case
    std::vector<void*> mem;
    cudaStream_t stream = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    ~Gpu() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : mem) cudaFree(p);
        (void) cudaGetLastError();
    }
    template <class T>
    bool take(T*& out, size_t n) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return false;
        mem.push_back(p);
        out = static_cast<T*>(p);
        return true;
    }
};

struct Dependents {   // the card's expert kernels run without programmatic dependents in the card to card chains
    bool was = bk::native_grouped_set_dependents(false);
    ~Dependents() { bk::native_grouped_set_dependents(was); }
};

uint64_t next(uint64_t& s) {   // xorshift64: the same made-up weights, rows and choices every time
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return s;
}

double probe_one(int dev, int LT, int FF, int E, int k, float clamp, std::string& why) {
    core::OnDevice on(dev);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, FF);
    bk::native_expert_gateless(L, clamp);
    const int n = kPeerRows, pairs = n * k, nb = std::min(kBlobs, E);
    const size_t blob = (size_t) FF * (LT / 32) * 17 + (size_t) LT * (FF / 32) * 17;
    const size_t q8 = (size_t) n * (LT / 32) * 36 + 256;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    std::vector<uint8_t> w(blob);   // MXFP4 blocks: one scale byte, then 32 values in 16 bytes
    for (size_t i = 0; i < blob; ++i) w[i] = i % 17 == 0 ? (uint8_t) (118 + next(rng) % 5) : (uint8_t) next(rng);
    std::vector<float> x((size_t) n * LT);
    for (float& v : x) v = (float) (next(rng) >> 40) / (float) (1 << 23) - 1.0f;
    std::vector<int32_t> ids((size_t) pairs);
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < k; ++j) {
            int e = 0;
            for (bool again = true; again;) {
                e = (int) (next(rng) % (uint64_t) E);
                again = false;
                for (int i = 0; i < j; ++i) again = again || ids[(size_t) r * k + i] == e;
            }
            ids[(size_t) r * k + j] = e;
        }
    Gpu g;
    uint8_t *blobs = nullptr, *exq = nullptr, *scr = nullptr;
    unsigned long long *tab = nullptr, *ptr = nullptr;
    int32_t *d_ids = nullptr, *start = nullptr, *ng = nullptr, *dst = nullptr, *tok = nullptr;
    float *lat = nullptr, *out = nullptr;
    if (!g.take(blobs, blob * (size_t) nb) || !g.take(tab, (size_t) E) || !g.take(ptr, (size_t) pairs) || !g.take(d_ids, (size_t) pairs) ||
        !g.take(start, (size_t) pairs + 2) || !g.take(ng, 4) || !g.take(dst, (size_t) pairs) || !g.take(tok, (size_t) pairs) ||
        !g.take(lat, (size_t) n * LT) || !g.take(out, (size_t) pairs * LT) || !g.take(exq, q8) ||
        !g.take(scr, bk::native_expert_scratch_bytes(L, (int64_t) pairs) + 256)) {
        why = "no room for the probe on GPU " + std::to_string(dev);
        return 0.0;
    }
    std::vector<unsigned long long> t((size_t) E, 0ull);
    bool ok = true;
    for (int e = 0; e < nb && ok; ++e) {
        t[(size_t) e] = (unsigned long long) (uintptr_t) (blobs + (size_t) e * blob);
        ok = cudaMemcpy(blobs + (size_t) e * blob, w.data(), blob, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    ok = ok && cudaMemcpy(tab, t.data(), t.size() * 8, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(lat, x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking) == cudaSuccess && cudaEventCreate(&g.a) == cudaSuccess &&
         cudaEventCreate(&g.b) == cudaSuccess;
    if (!ok) {
        why = "the probe's setup failed on GPU " + std::to_string(dev);
        return 0.0;
    }
    Dependents dependents;
    auto once = [&] {   // what a card runs for a layer of a window: quantize, plan, the experts
        bk::quantize_q8_1_rows(lat, n, LT, exq, g.stream, /*lead_fm=*/true);
        bk::moe_plan(d_ids, n, k, E, tab, ptr, start, ng, dst, tok, g.stream);
        bk::native_expert_grouped(L, ptr, start, ng, dst, tok, std::min(pairs, E), pairs, exq, scr, out, g.stream,
                                  std::min<int64_t>(pairs, core::policy::peer_groups(n)));
    };
    std::vector<double> sec;
    for (int i = 0; i < kWarm; ++i) once();
    if (cudaStreamSynchronize(g.stream) != cudaSuccess) {
        why = "the probe's kernels failed on GPU " + std::to_string(dev);
        return 0.0;
    }
    for (int r = 0; r < kRuns; ++r) {
        float ms = 0.0f;
        cudaEventRecord(g.a, g.stream);
        for (int i = 0; i < kIters; ++i) once();
        cudaEventRecord(g.b, g.stream);
        if (cudaEventSynchronize(g.b) != cudaSuccess || cudaEventElapsedTime(&ms, g.a, g.b) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            why = "the probe's timing failed on GPU " + std::to_string(dev);
            return 0.0;
        }
        sec.push_back((double) ms * 1e-3 / kIters);
    }
    std::sort(sec.begin(), sec.end());
    return sec[sec.size() / 2];
}

}  // namespace

std::vector<double> peer_probe_seconds(int n_latent, int n_ff_exp, int n_expert, int n_used, float clamp, const std::vector<int>& devices,
                                       std::string& why) {
    std::vector<double> out;
    if (devices.empty() || n_latent <= 0 || n_latent % 32 != 0 || n_ff_exp <= 0 || n_ff_exp % 32 != 0 || n_expert <= 0 || n_expert > 512 ||
        n_used <= 0 || n_used > n_expert || n_used * kPeerRows > kPeerPairs) {
        why = "the geometry does not fit the probe";
        return out;
    }
    try {
        for (int dev : devices) {
            const double s = probe_one(dev, n_latent, n_ff_exp, n_expert, n_used, clamp, why);
            if (!(s > 0.0)) return {};
            out.push_back(s);
        }
    } catch (const std::exception& e) {
        why = e.what();
        return {};
    }
    return out;
}

}  // namespace basalt::models::mistral5
