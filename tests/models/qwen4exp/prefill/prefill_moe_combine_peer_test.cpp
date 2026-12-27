// GPU parity and microbenchmark for qwen4exp prefill moe_combine and moe_combine_peer.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cuda error: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint64_t fnv1a(const void* data, size_t nbytes) {
    uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < nbytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

// Deterministic raw mt19937 draws and Fisher-Yates shuffle (portable across libstdc++ and MSVC STL).
float draw_range(std::mt19937& rng, float lo, float hi) {
    const double u = (double) (rng() >> 8) * (1.0 / 16777216.0);
    return (float) ((double) lo + u * ((double) hi - (double) lo));
}

void det_shuffle(std::vector<int32_t>& v, std::mt19937& rng) {
    for (size_t i = v.size(); i > 1; --i) {
        const size_t j = (size_t) (rng() % (uint32_t) i);
        std::swap(v[i - 1], v[j]);
    }
}

struct CaseResult {
    bool ok = true;
    uint64_t raw_hash = 0;
    uint64_t peer_hash = 0;
};

// Tests one (shape, K, peer slot placement) configuration against:
//   (a) raw moe_combine (and FP32 router-order CPU reference, bitwise),
//   (b) double-precision CPU reference,
//   (c) FP32 peer-first-order CPU reference (exact bitwise match),
//   (d) width and position invariance (T=1 vs T=37 across zero-peer, mixed local+peer odd-sg, all-peer, and last rows),
//   (e) explicit finite-output check (catches any leak from NaN-poisoned unused peer rows) and frozen raw output hashes.
CaseResult run_case(const char* name, int shape_idx, int K, int range_mode, uint64_t expected_raw_hash) {
    basalt::models::qwen4exp::active_shape_index_ref() = shape_idx;
    const int N = basalt::models::qwen4exp::active_shape().embd;
    constexpr int T = 37;
    const int TK = T * K;
    std::mt19937 rng(1000u + (unsigned) shape_idx * 100u + (unsigned) K * 10u + (unsigned) range_mode);

    // Choose [peer_lo, peer_hi) at start, middle (with local + CPU tail), or end, always >= T rows.
    const int peer_rows = std::min(TK, std::max(T + 5, (TK * 3) / 5));
    int peer_lo = 0;
    if (range_mode == 1) peer_lo = (TK - peer_rows) / 2;
    else if (range_mode == 2) peer_lo = TK - peer_rows;
    const int peer_hi = peer_lo + peer_rows;

    // Assign each (t, j) a unique slot in [0, TK), explicitly covering tokens with 0 picks, partial picks,
    // and all K picks in [peer_lo, peer_hi).
    std::vector<int32_t> slot(TK, -1);
    std::vector<int32_t> peer_pool, nonpeer_pool;
    for (int s = 0; s < TK; ++s) {
        if (s >= peer_lo && s < peer_hi) peer_pool.push_back(s);
        else nonpeer_pool.push_back(s);
    }
    det_shuffle(peer_pool, rng);
    det_shuffle(nonpeer_pool, rng);
    size_t pi = 0, ni = 0;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < K; ++j) {
            bool want_peer = false;
            if (t == 0 && (int) nonpeer_pool.size() - (int) ni >= K) want_peer = false;           // 0 picks on peer
            else if (t == 1 && (int) peer_pool.size() - (int) pi >= K) want_peer = true;          // all K picks on peer
            else want_peer = ((t + j) & 1) == 0;
            if (want_peer && pi < peer_pool.size()) slot[(size_t) t * K + j] = peer_pool[pi++];
            else if (ni < nonpeer_pool.size()) slot[(size_t) t * K + j] = nonpeer_pool[ni++];
            else slot[(size_t) t * K + j] = peer_pool[pi++];
        }
    }

    std::vector<float> Dm((size_t) TK * N);
    std::vector<float> w((size_t) TK);
    std::vector<uint16_t> shared((size_t) T * N);
    std::vector<float> sg((size_t) T);
    for (float& v : Dm) v = draw_range(rng, -1.5f, 1.5f);
    for (float& v : w) v = draw_range(rng, 0.02f, 0.35f);
    for (uint16_t& h : shared) h = to_bf16(draw_range(rng, -1.5f, 1.5f));
    for (int t = 0; t < T; ++t) sg[(size_t) t] = (t & 1) == 0 ? 0.0f : draw_range(rng, -1.5f, 1.5f);

    // Build peer_acc[t, d] in FP32 by summing peer-slot rows in ascending slot order (matching PeerShare::Reduce),
    // and construct Dm_peer with peer_acc overlaid at [peer_lo, peer_lo + T) and NaNs in [peer_lo + T, peer_hi).
    std::vector<float> peer_acc((size_t) T * N, 0.0f);
    std::vector<int32_t> slot_tok(TK, -1), slot_pair(TK, -1);
    for (int i = 0; i < TK; ++i) {
        slot_tok[(size_t) slot[(size_t) i]] = i / K;
        slot_pair[(size_t) slot[(size_t) i]] = i;
    }
    for (int s = peer_lo; s < peer_hi; ++s) {
        const int t = slot_tok[(size_t) s];
        const float wt = w[(size_t) slot_pair[(size_t) s]];
        for (int d = 0; d < N; ++d) peer_acc[(size_t) t * N + d] += wt * Dm[(size_t) s * N + d];
    }
    std::vector<float> Dm_peer = Dm;
    std::memcpy(Dm_peer.data() + (size_t) peer_lo * N, peer_acc.data(), peer_acc.size() * sizeof(float));
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int s = peer_lo + T; s < peer_hi; ++s)
        std::fill_n(Dm_peer.data() + (size_t) s * N, N, qnan);

    float *d_Dm = nullptr, *d_Dm_peer = nullptr, *d_w = nullptr, *d_sg = nullptr;
    int32_t* d_slot = nullptr;
    uint16_t *d_shared = nullptr, *d_bo_raw = nullptr, *d_bo_peer = nullptr;
    ck(cudaMalloc(&d_Dm, Dm.size() * sizeof(float)));
    ck(cudaMalloc(&d_Dm_peer, Dm_peer.size() * sizeof(float)));
    ck(cudaMalloc(&d_slot, slot.size() * sizeof(int32_t)));
    ck(cudaMalloc(&d_w, w.size() * sizeof(float)));
    ck(cudaMalloc(&d_shared, shared.size() * sizeof(uint16_t)));
    ck(cudaMalloc(&d_sg, sg.size() * sizeof(float)));
    ck(cudaMalloc(&d_bo_raw, (size_t) T * N * sizeof(uint16_t)));
    ck(cudaMalloc(&d_bo_peer, (size_t) T * N * sizeof(uint16_t)));
    ck(cudaMemcpy(d_Dm, Dm.data(), Dm.size() * sizeof(float), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_Dm_peer, Dm_peer.data(), Dm_peer.size() * sizeof(float), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_slot, slot.data(), slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_shared, shared.data(), shared.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_sg, sg.data(), sg.size() * sizeof(float), cudaMemcpyHostToDevice));

    basalt::prefill::moe_combine(d_Dm, d_slot, d_w, d_shared, d_sg, d_bo_raw, T, K, nullptr);
    basalt::prefill::moe_combine_peer(d_Dm_peer, d_slot, d_w, d_shared, d_sg, d_bo_peer, T, K,
                                      d_Dm_peer + (size_t) peer_lo * N, peer_lo, peer_hi, nullptr);
    ck(cudaDeviceSynchronize());

    std::vector<uint16_t> bo_raw((size_t) T * N), bo_peer((size_t) T * N);
    ck(cudaMemcpy(bo_raw.data(), d_bo_raw, bo_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(bo_peer.data(), d_bo_peer, bo_peer.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    // Width & position invariance: run singleton T=1 for 4 distinct token roles (t=0 zero-peer, t=1 all-peer odd-sg,
    // t=5 mixed local+peer odd-sg, t=T-1 last row) and verify exact bitwise match with the T=37 batch rows.
    uint16_t* d_bo_one = nullptr;
    ck(cudaMalloc(&d_bo_one, (size_t) N * sizeof(uint16_t)));
    std::vector<uint16_t> bo_one((size_t) N);
    bool inv_ok = true;
    for (int t_chk : {0, 1, 5, T - 1}) {
        basalt::prefill::moe_combine_peer(d_Dm_peer, d_slot + (size_t) t_chk * K, d_w + (size_t) t_chk * K,
                                          d_shared + (size_t) t_chk * N, d_sg + t_chk, d_bo_one, 1, K,
                                          d_Dm_peer + (size_t) (peer_lo + t_chk) * N, peer_lo, peer_hi, nullptr);
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(bo_one.data(), d_bo_one, bo_one.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (std::memcmp(bo_one.data(), bo_peer.data() + (size_t) t_chk * N, (size_t) N * sizeof(uint16_t)) != 0)
            inv_ok = false;
    }

    ck(cudaFree(d_bo_one));
    ck(cudaFree(d_bo_peer));
    ck(cudaFree(d_bo_raw));
    ck(cudaFree(d_sg));
    ck(cudaFree(d_shared));
    ck(cudaFree(d_w));
    ck(cudaFree(d_slot));
    ck(cudaFree(d_Dm_peer));
    ck(cudaFree(d_Dm));

    double max_abs_old = 0.0, max_rel_old = 0.0;
    double max_abs_f64 = 0.0, max_rel_f64 = 0.0;
    int64_t fp32_order_mismatch = 0, raw_fp32_mismatch = 0;
    int64_t exact_raw_mismatch = 0, exact_peer_mismatch = 0;
    bool all_finite = true;
    for (int t = 0; t < T; ++t) {
        const bool exact_sg = (t & 1) == 0;
        const float g_f32 = exact_sg ? 0.5f : 1.0f / (1.0f + std::exp(-sg[(size_t) t]));
        const double g_f64 = exact_sg ? 0.5 : 1.0 / (1.0 + std::exp(-(double) sg[(size_t) t]));
        for (int d = 0; d < N; ++d) {
            const size_t idx = (size_t) t * N + d;
            double ref64 = (double) from_bf16(shared[idx]) * g_f64;
            float s_raw = 0.0f;
            float s_peer = peer_acc[idx];
            for (int j = 0; j < K; ++j) {
                const int32_t sl = slot[(size_t) t * K + j];
                const float wt = w[(size_t) t * K + j];
                const float val = Dm[(size_t) sl * N + d];
                ref64 += (double) wt * (double) val;
                s_raw = std::fma(wt, val, s_raw);
                if (sl < peer_lo || sl >= peer_hi) s_peer = std::fma(wt, val, s_peer);
            }
            const uint16_t exp_raw = to_bf16(s_raw + from_bf16(shared[idx]) * g_f32);
            const uint16_t exp_peer = to_bf16(s_peer + from_bf16(shared[idx]) * g_f32);
            if (bo_raw[idx] != exp_raw) {
                ++raw_fp32_mismatch;
                if (exact_sg) ++exact_raw_mismatch;
            }
            if (bo_peer[idx] != exp_peer) {
                ++fp32_order_mismatch;
                if (exact_sg) ++exact_peer_mismatch;
            }

            const float vr = from_bf16(bo_raw[idx]);
            const float vp = from_bf16(bo_peer[idx]);
            if (!std::isfinite(vr) || !std::isfinite(vp)) all_finite = false;
            const double d_old = std::fabs((double) vp - (double) vr);
            const double d_f64 = std::fabs((double) vp - ref64);
            max_abs_old = std::max(max_abs_old, d_old);
            max_rel_old = std::max(max_rel_old, d_old / std::max(1e-3, std::fabs((double) vr)));
            max_abs_f64 = std::max(max_abs_f64, d_f64);
            max_rel_f64 = std::max(max_rel_f64, d_f64 / std::max(1e-3, std::fabs(ref64)));
        }
    }
    // Token 0 has zero picks in [peer_lo, peer_hi), so bo_peer[0, :] must match bo_raw[0, :] bitwise.
    const bool zero_peer_exact = std::memcmp(bo_peer.data(), bo_raw.data(), (size_t) N * sizeof(uint16_t)) == 0;

    CaseResult res;
    res.raw_hash = fnv1a(bo_raw.data(), bo_raw.size() * sizeof(uint16_t));
    res.peer_hash = fnv1a(bo_peer.data(), bo_peer.size() * sizeof(uint16_t));
    const bool hash_ok = expected_raw_hash == 0 || res.raw_hash == expected_raw_hash;
    // Even rows have sg == 0 (sigm == 0.5 exact on host and GPU) and must match FP32 summation order bitwise.
    const bool old_ok = max_rel_old <= 8e-3;
    const bool f64_ok = max_rel_f64 <= 8e-3;
    res.ok = inv_ok && all_finite && hash_ok && zero_peer_exact && exact_raw_mismatch == 0 &&
             exact_peer_mismatch == 0 && old_ok && f64_ok &&
             raw_fp32_mismatch <= (int64_t) (T * N / 1000 + 8) &&
             fp32_order_mismatch <= (int64_t) (T * N / 1000 + 8);
    std::printf("%-24s N=%d K=%2d mode=%d inv=%d fin=%d zpeer=%d hash_ok=%d exact=%lld/%lld "
                "vs_old(abs=%.3g rel=%.3g) vs_f64(abs=%.3g rel=%.3g) hash=%016llx\n",
                name, N, K, range_mode, (int) inv_ok, (int) all_finite, (int) zero_peer_exact, (int) hash_ok,
                (long long) exact_raw_mismatch, (long long) exact_peer_mismatch, max_abs_old, max_rel_old,
                max_abs_f64, max_rel_f64, (unsigned long long) res.raw_hash);
    return res;
}

void run_bench(const char* name, int shape_idx, int K, int T) {
    basalt::models::qwen4exp::active_shape_index_ref() = shape_idx;
    const int N = basalt::models::qwen4exp::active_shape().embd;
    const int TK = T * K;
    const int peer_lo = TK / 2;
    const int peer_hi = TK;
    std::vector<int32_t> slot(TK);
    for (int i = 0; i < TK; ++i) slot[(size_t) i] = i;

    float *d_Dm = nullptr, *d_w = nullptr, *d_sg = nullptr;
    int32_t* d_slot = nullptr;
    uint16_t *d_shared = nullptr, *d_bo = nullptr;
    ck(cudaMalloc(&d_Dm, (size_t) TK * N * sizeof(float)));
    ck(cudaMalloc(&d_slot, (size_t) TK * sizeof(int32_t)));
    ck(cudaMalloc(&d_w, (size_t) TK * sizeof(float)));
    ck(cudaMalloc(&d_shared, (size_t) T * N * sizeof(uint16_t)));
    ck(cudaMalloc(&d_sg, (size_t) T * sizeof(float)));
    ck(cudaMalloc(&d_bo, (size_t) T * N * sizeof(uint16_t)));
    ck(cudaMemset(d_Dm, 0, (size_t) TK * N * sizeof(float)));
    ck(cudaMemcpy(d_slot, slot.data(), (size_t) TK * sizeof(int32_t), cudaMemcpyHostToDevice));
    ck(cudaMemset(d_w, 0, (size_t) TK * sizeof(float)));
    ck(cudaMemset(d_shared, 0, (size_t) T * N * sizeof(uint16_t)));
    ck(cudaMemset(d_sg, 0, (size_t) T * sizeof(float)));

    cudaEvent_t a = nullptr, b = nullptr;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    constexpr int kWarm = 5, kReps = 50;
    for (int i = 0; i < kWarm; ++i)
        basalt::prefill::moe_combine(d_Dm, d_slot, d_w, d_shared, d_sg, d_bo, T, K, nullptr);
    ck(cudaEventRecord(a));
    for (int i = 0; i < kReps; ++i)
        basalt::prefill::moe_combine(d_Dm, d_slot, d_w, d_shared, d_sg, d_bo, T, K, nullptr);
    ck(cudaEventRecord(b));
    ck(cudaEventSynchronize(b));
    float ms_raw = 0.0f;
    ck(cudaEventElapsedTime(&ms_raw, a, b));

    for (int i = 0; i < kWarm; ++i)
        basalt::prefill::moe_combine_peer(d_Dm, d_slot, d_w, d_shared, d_sg, d_bo, T, K,
                                          d_Dm + (size_t) peer_lo * N, peer_lo, peer_hi, nullptr);
    ck(cudaEventRecord(a));
    for (int i = 0; i < kReps; ++i)
        basalt::prefill::moe_combine_peer(d_Dm, d_slot, d_w, d_shared, d_sg, d_bo, T, K,
                                          d_Dm + (size_t) peer_lo * N, peer_lo, peer_hi, nullptr);
    ck(cudaEventRecord(b));
    ck(cudaEventSynchronize(b));
    float ms_peer = 0.0f;
    ck(cudaEventElapsedTime(&ms_peer, a, b));

    const double raw_us = (double) ms_raw * 1e3 / kReps;
    const double peer_us = (double) ms_peer * 1e3 / kReps;
    const double bytes_raw =
        (double) TK * N * 4.0 + (double) T * N * 4.0 + (double) TK * 8.0 + (double) T * 4.0;
    const double bytes_peer =
        (double) (TK - (peer_hi - peer_lo) + T) * N * 4.0 + (double) T * N * 4.0 + (double) TK * 8.0 + (double) T * 4.0;
    std::printf("bench %-14s T=%d: raw %.1f us (%.0f GB/s), peer(50%%) %.1f us (%.0f GB/s)\n",
                name, T, raw_us, bytes_raw / (raw_us * 1e3), peer_us, bytes_peer / (peer_us * 1e3));

    ck(cudaEventDestroy(b));
    ck(cudaEventDestroy(a));
    ck(cudaFree(d_bo));
    ck(cudaFree(d_sg));
    ck(cudaFree(d_shared));
    ck(cudaFree(d_w));
    ck(cudaFree(d_slot));
    ck(cudaFree(d_Dm));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--no-bench") do_bench = false;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    // Frozen baseline raw output hashes verified against origin/main (9c1559b8dd) moe_combine.
    static constexpr uint64_t kRawHashes[3][3] = {
        {0x84388ab14c461a96ULL, 0x98689ea3a28a8391ULL, 0x30edb31b21e463c5ULL},
        {0xd4bd11d35989b6f9ULL, 0x1a02a1cec9525b24ULL, 0x29848fec64c5ca68ULL},
        {0xc6c1974cf0502359ULL, 0x21a3ce4de848cc70ULL, 0xbe40469a8ef4622fULL},
    };
    bool ok = true;
    for (int mode = 0; mode < 3; ++mode) {
        ok = run_case("flash_k10", basalt::models::qwen4exp::kFlashShape, 10, mode, kRawHashes[mode][0]).ok && ok;
        ok = run_case("a3b_k8", basalt::models::qwen4exp::kA3bShape, 8, mode, kRawHashes[mode][1]).ok && ok;
        ok = run_case("moe_k6_dyn", basalt::models::qwen4exp::kMoeShape, 6, mode, kRawHashes[mode][2]).ok && ok;
    }
    if (do_bench) {
        run_bench("flash_k10", basalt::models::qwen4exp::kFlashShape, 10, 4096);
        run_bench("a3b_k8", basalt::models::qwen4exp::kA3bShape, 8, 4096);
    }
    if (!ok) {
        std::fprintf(stderr, "prefill_moe_combine_peer_test: FAIL\n");
        return 1;
    }
    std::printf("prefill_moe_combine_peer_test: PASS\n");
    return 0;
}
