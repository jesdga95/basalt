// tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp - the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//      int8 and fp16 KV take FP16 q and p (FP32 accumulation) and are bounded at 1.5e-3 of the output scale instead;
//   2. the new and old outputs agree to a relative 1e-4 of the output scale (int8 and fp16 KV: 2e-3);
//   3. a query's output is bitwise the same when it is computed in a different batch at a different position (nine
//      sub-batches: off the tile grid, a batch of one, the chunk's tail);
//   4. int8, fp16 and both fp4 forms: the gated entry (`qsa_prompt_attn_gated`) is bitwise the unfused sequence -
//      rotated NVFP4 rotate q, the warp kernel on the rotated copy, rotate the output back, `gate_attn` (both sides
//      timed); `nvfp4-direct` (`--kv nvfp4-direct`, the unrotated fp4 form) gates in `prompt_attn_kernel<5, true>`'s
//      epilogue against plain `gate_attn`, no Hadamard anywhere;
// then times both over a prompt chunk (the old one in batches of 32, as src/models/qwen4exp/prefill/qsa.cpp calls it).
// Rotated NVFP4 KV runs once per case on the v3 warp kernel with int8/fp16's thresholds (vs FP64 <= 1.5e-3 x scale,
// new vs old <= 2e-3 x scale); nvfp4-direct's mode-5 kernel takes the 4-bit bounds. Both take batch independence
// bitwise and print their output hash; the other formats' hashes must not move.
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "nvfp4_oracle.hpp"   // the plain CPU NVFP4 codec, the append kernels' encoder mirrored in float

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
// AUDIT: NaN-blind-spot fix. std::max(err, fabs(diff)) silently skips NaN samples
// (a < NaN is false, so max returns a); count non-finite samples explicitly instead.
long g_nonfinite = 0;
// AUDIT: optional raw-output dump for cross-build bitwise comparison (QSA_DUMP=path).
struct Dump {
    FILE* f = nullptr;
    ~Dump() { if (f) std::fclose(f); }
    void put(const char* tag, int fmt, long long ctx, long long nq, const std::vector<float>& a, const std::vector<float>& b) {
        if (!f) { const char* path = std::getenv("QSA_DUMP"); if (!path) return; f = std::fopen(path, "ab"); if (!f) return; }
        std::fwrite(tag, 1, 8, f);
        int hdr[4] = {fmt, (int) ctx, (int) nq, (int) a.size()};
        std::fwrite(hdr, sizeof(int), 4, f);
        std::fwrite(a.data(), sizeof(float), a.size(), f);
        std::fwrite(b.data(), sizeof(float), b.size(), f);
    }
} g_dump;

// 64-bit FNV-1a over the buffer's bytes: the output must survive kernel changes bit-identically
uint64_t fnv1a(const void* p, size_t bytes) {
    const unsigned char* b = (const unsigned char*) p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

int run(int fmt, int64_t ctx, int64_t nq, int reps) {
    // fmt 1 int8, 0 fp16, 2 q4_0, 3 nvfp4 (rotated), 4 nvfp4-direct (unrotated)
    if (fmt >= 2) {   // modes 4/5 and the v3 warp kernel need int8 tensor cores: without them the dispatcher keeps the old kernel
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        if (major < 8) {
            std::printf("SKIP %s ctx %lld: the tensor-core kernel needs int8 tensor cores (this device: compute capability major %d)\n",
                        fmt == 4 ? "nvfp4-direct" : fmt == 3 ? "nvfp4" : "q4_0",
                        (long long) ctx, major);
            return 0;
        }
    }
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0 / nvfp4(-direct): 8 blocks of 18 bytes per row (kv_q4.hpp)
    std::vector<k::block_q4_0> kf4, vf4;   // rotated NVFP4: the same slots holding valid blocks (nvfp4_oracle.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2 || fmt == 3) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        if (fmt == 3) {   // NVFP4: random normals packed with the encoder the append kernels use, so the pools hold
                          // what a real run would (nvfp4_oracle.hpp mirrors kv4_group_scale / kv4_group_code)
            kf4.resize(rows * 8); vf4.resize(rows * 8);
            std::vector<float> vals(32);
            for (auto* pool : {&kf4, &vf4})
                for (auto& b : *pool) {
                    for (auto& x : vals) x = nd(rng) * 1.5f;
                    nvfp4::block_from_values(vals.data(), b);
                }
        }
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 4) {
        // nvfp4-direct (`--kv nvfp4-direct`, the UNROTATED form): the same 144-byte rows, each 32-value block two
        // 16-value groups - an E4M3 scale byte each and one E2M1 nibble per value - packed from random values by
        // the append's own encoder (nvfp4_oracle.hpp; its E4M3 saturates at +-448 and floors the group scale, so no
        // NaN scale byte can reach the pools).  No Hadamard anywhere: the queries go in as they are, exactly like
        // the caller's under st.kv_rot == false.
        std::vector<float> x(k::QK4_0);
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t b = 0; b < ROW4 / B4; ++b) {
                    for (auto& v : x) v = nd(rng) * 2.0f;
                    nvfp4::block_from_values(x.data(), *reinterpret_cast<k::block_q4_0*>(pool->data() + r * ROW4 + b * B4));
                }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    k::QsaAttnPools pl;
    if (fmt == 2) { pl.k_q4 = up(k4); pl.v_q4 = up(v4); }
    else if (fmt == 3) {   // rotated NVFP4: the pools carry the domain, the gated entry routes on it
        pl.k_q4 = reinterpret_cast<uint8_t*>(up(kf4));
        pl.v_q4 = reinterpret_cast<uint8_t*>(up(vf4));
        pl.kv_fp4 = true;
        pl.kv_rot = true;
    } else if (fmt == 4) {   // nvfp4-direct: kv_fp4 with kv_rot false (the struct's default)
        pl.k_q4 = up(k4); pl.v_q4 = up(v4); pl.kv_fp4 = true;
    }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    // an NVFP4 value: decoded the way a reader does (nvfp4_oracle.hpp value_of, mirroring the gather/attention decode)
    auto f4v = [&](const std::vector<k::block_q4_0>& pool, int64_t row, int64_t d) {
        return nvfp4::value_of(pool[row * 8 + d / 32], (int) (d % 32));
    };
    // an nvfp4-direct value: the same codec over the raw bytes - block d / 32 of the row, element d % 32, its
    // 16-value group's E4M3 scale byte times its E2M1 code's value (the code's 2^-14 fp16 trick folded back out),
    // what the append wrote and the kernels read
    auto fp4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        k::block_q4_0 blk;
        std::memcpy(&blk, pool.data() + row * ROW4 + (d / k::QK4_0) * B4, sizeof blk);
        return nvfp4::value_of(blk, (int) (d % k::QK4_0));
    };
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    auto new_run = [&]() {
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
            std::exit(2);
        }
    };
    old_run();
    new_run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    // 1. FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, ref_scale = 0;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 3 ? f4v(kf4, row, d)
                                      : fmt == 4 ? fp4v(k4, row, d)
                                      : fmt == 2 ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 3 ? f4v(vf4, row, d)
                                      : fmt == 4 ? fp4v(v4, row, d)
                                      : fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                if (!std::isfinite(r) || !std::isfinite(o[at]) || !std::isfinite(nw[at])) {
                    ++g_nonfinite;   // AUDIT: a NaN kernel output (or reference) must FAIL, not vanish into std::max
                    continue;
                }
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
            }
        }
    }
    // 2. new vs old everywhere (AUDIT: non-finite samples counted, not skipped by std::max)
    double diff = 0, scale = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        if (!std::isfinite(o[i]) || !std::isfinite(nw[i])) { ++g_nonfinite; continue; }
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    g_dump.put(fmt == 4 ? "nfp4direct" : fmt == 3 ? "nvfp4   " : fmt == 2 ? "q40     " : fmt == 1 ? "int8    " : "fp16    ", fmt, ctx, nq, o, nw);
    // 3. speed
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    // 3. batch independence: queries [at, at + m) computed as their own batch, at offsets off the kernel's tile
    // grid, a batch of one, and the chunk's tail
    bool same = true;
    const int64_t subs[][2] = {{5, 37}, {1, 1}, {3, 1}, {7, 13}, {17, 16}, {nq / 2 + 1, 65}, {nq - 7, 7}, {nq - 1, 1}, {0, 129}};
    for (const auto& sb : subs) {
        const int64_t at = sb[0], m = std::min<int64_t>(sb[1], nq - at);
        if (at < 0 || m <= 0) continue;
        float* d_sub = nullptr;
        ck(cudaMalloc(&d_sub, m * NH * HD * 4), "malloc");
        if (!k::qsa_prompt_attn_batch(d_q + at * NH * HD, pl, d_ids + at * cap, d_steps + at * k::kStepCount, cap, s, d_sub,
                                      m, nullptr))
            std::exit(2);
        std::vector<float> sub((size_t) (m * NH * HD));
        ck(cudaMemcpy(sub.data(), d_sub, sub.size() * 4, cudaMemcpyDeviceToHost), "down");
        for (float x : sub) if (!std::isfinite(x)) { ++g_nonfinite; break; }   // AUDIT
        const bool eq = std::memcmp(sub.data(), nw.data() + at * NH * HD, sub.size() * 4) == 0;
        if (!eq) std::printf("  batch of %lld queries from %lld differs from the full chunk\n", (long long) m, (long long) at);
        same &= eq;
        cudaFree(d_sub);
    }
    // 4. the gate fused into the epilogue. int8 and fp16: the gated entry against the kernel's fp32 output plus
    // gate_attn. Rotated NVFP4: the gated entry takes the UNROTATED q and rotates q and the output itself, so it
    // runs against the whole unfused sequence, and both sides are timed. nvfp4-direct: `qsa_prompt_attn_gated`'s
    // single-kernel `prompt_attn_kernel<5, true>` against plain `gate_attn` (the fp4 gated case whose output needs
    // no Hadamard).
    bool gate_same = true;
    if (fmt <= 1 || fmt == 3 || fmt == 4) {
        std::vector<float> qf((size_t) (nq * NH * 2 * HD));
        for (auto& x : qf) x = 3.0f * nd(rng);
        const float* d_qf = up(qf);
        uint16_t *d_a = nullptr, *d_b = nullptr;
        ck(cudaMalloc(&d_a, nq * NH * HD * 2), "malloc");
        ck(cudaMalloc(&d_b, nq * NH * HD * 2), "malloc");
        float *d_qr = nullptr, *d_at = nullptr;   // rotated NVFP4: the rotated q and the attention's fp32 output
        if (fmt == 3) {
            ck(cudaMalloc(&d_qr, nq * NH * HD * 4), "malloc");
            ck(cudaMalloc(&d_at, nq * NH * HD * 4), "malloc");
        }
        auto fused_run = [&]() {
            if (!k::qsa_prompt_attn_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_a, nq, nullptr)) {
                std::fprintf(stderr, "qsa_prompt_attn_gated refused the pools\n");
                std::exit(2);
            }
        };
        auto ref_run = [&]() {
            if (fmt == 3) {   // rotate q, run the kernel on the rotated copy, rotate the output back, gate
                k::fwht256_cuda(d_q, d_qr, nq * NH, nullptr);
                if (!k::qsa_prompt_attn_batch(d_qr, pl, d_ids, d_steps, cap, s, d_at, nq, nullptr)) {
                    std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
                    std::exit(2);
                }
                k::fwht256_inplace_cuda(d_at, nq * NH, nullptr);
                basalt::prefill::gate_attn(d_at, d_qf, d_b, nq, nullptr);
            } else {   // int8, fp16 and nvfp4-direct: the attention's own output only needs the gate
                basalt::prefill::gate_attn(d_new, d_qf, d_b, nq, nullptr);
            }
        };
        fused_run();
        ref_run();
        std::vector<uint16_t> ga((size_t) (nq * NH * HD)), gb(ga.size());
        ck(cudaMemcpy(ga.data(), d_a, ga.size() * 2, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(gb.data(), d_b, gb.size() * 2, cudaMemcpyDeviceToHost), "down");
        for (uint16_t bits : ga) if ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu)) ++g_nonfinite;   // AUDIT: fp16 NaN
        for (uint16_t bits : gb) if ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu)) ++g_nonfinite;   // AUDIT
        const bool eq = ga == gb;
        if (!eq) std::printf("  the gated entry differs from attention + gate_attn\n");
        gate_same = eq;
        if (fmt == 3) {   // reps of each, interleaved, so any other load on the GPU hits both sides alike
            cudaEvent_t g0, g1;
            cudaEventCreate(&g0);
            cudaEventCreate(&g1);
            float t_ref = 0.0f, t_fused = 0.0f;
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(g0);
                ref_run();
                cudaEventRecord(g1);
                ck(cudaEventSynchronize(g1), "time");
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, g0, g1);
                t_ref += ms;
                cudaEventRecord(g0);
                fused_run();
                cudaEventRecord(g1);
                ck(cudaEventSynchronize(g1), "time");
                cudaEventElapsedTime(&ms, g0, g1);
                t_fused += ms;
            }
            std::printf("nvfp4 gate: unfused %.3f ms, fused %.3f ms per chunk\n", t_ref / (float) reps, t_fused / (float) reps);
            cudaEventDestroy(g0);
            cudaEventDestroy(g1);
        }
        cudaFree((void*) d_qf); cudaFree(d_a); cudaFree(d_b); cudaFree(d_qr); cudaFree(d_at);
    }
    const bool tc_bounds = fmt != 2 && fmt != 4;   // int8, fp16 and rotated NVFP4 take the tensor-core bounds;
                                                   // q4_0 and nvfp4-direct's mode 5 the looser 4-bit ones
    const bool ok1 = tc_bounds ? err_new <= 1.5e-3 * ref_scale : err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale);
    const bool ok2 = (tc_bounds ? diff <= 2e-3 * scale : diff <= 1e-4 * scale) && same && gate_same;
    const bool ok3 = g_nonfinite == 0;   // AUDIT: any non-finite sample fails the subtest
    const uint64_t hash = fnv1a(nw.data(), nw.size() * sizeof(float));
    const char* name = fmt == 4 ? "nvfp4-direct" : fmt == 3 ? "nvfp4" : fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16";
    std::printf("%s %s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); batch-independent %s; nonfinite %ld; %.3f -> %.3f ms per chunk (%.2fx) hash 0x%016llx\n",
                ok1 && ok2 && ok3 ? "PASS" : "FAIL", name,
                (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, same ? "yes" : "NO", g_nonfinite, ms_old / reps, ms_new / reps,
                ms_old / ms_new, (unsigned long long) hash);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    const long nf = g_nonfinite;
    g_nonfinite = 0;
    return ok1 && ok2 && ok3 ? 0 : (std::printf("  subtest failed: nonfinite %ld\n", nf), 1);
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    int fails = 0;
    fails += run(1, ctx, nq, reps);
    fails += run(0, ctx, nq, reps);   // FP16 KV
    fails += run(2, ctx, nq, reps);   // Q4_0 KV (mode 4)
    fails += run(2, 1500, std::min<int64_t>(nq, 1500), reps);
    // Rotated NVFP4 KV: the v3 warp kernel, bounded by int8/fp16's thresholds.
    fails += run(3, ctx, nq, reps);
    fails += run(3, 1500, std::min<int64_t>(nq, 1500), reps);
    // nvfp4-direct: mode 5, the gated entry's unrotated fp4 case, bounded by the 4-bit thresholds.
    fails += run(4, ctx, nq, reps);
    fails += run(4, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
    fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
