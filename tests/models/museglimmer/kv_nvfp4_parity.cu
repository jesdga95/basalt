// tests/models/museglimmer/kv_nvfp4_parity.cu - the NVFP4 KV cache (KvType::N4, kernels.hpp) against a CPU reference:
//  - the format: a cache cell's bytes written by attn_prep (the values' exactly, the keys' within a code step after their
//    norm), against a quantizer written from the format's definition (an E4M3 scale per 16 channels = amax / 6 to nearest,
//    E2M1 codes to nearest with ties to the even code, no tensor scale);
//  - the decode attention over an NVFP4 cache gives the bits of the same cache held as fp16 (the decoded values are exact in
//    fp16), a window's rows together or alone;
//  - the prompt attention over an NVFP4 cache against a double reference over the decoded values.
// Exits 77 without a GPU.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
int fails = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T>
T* up(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(v.size() * sizeof(T), 16)));
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ---- the format, from its definition
const double kMag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
double e4m3(uint8_t code) { return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3))); }
// the E4M3 byte nearest v (ties to even mantissa), searched over every positive code
uint8_t e4m3_nearest(double v) {
    int best = 1;
    for (int c = 1; c < 0x7f; ++c) {   // 0x7f is NaN
        const double d = std::fabs(e4m3((uint8_t) c) - v), b = std::fabs(e4m3((uint8_t) best) - v);
        if (d < b || (d == b && (c & 1) == 0)) best = c;
    }
    return (uint8_t) best;
}
int e2m1_nearest(double v) {   // the code of the nearest magnitude, ties to the even code, sign in bit 3
    const double a = std::fabs(v);
    int best = 0;
    for (int c = 1; c < 8; ++c) {
        const double d = std::fabs(kMag[c] - a), b = std::fabs(kMag[best] - a);
        if (d < b || (d == b && (c & 1) == 0)) best = c;
    }
    return best | (std::signbit(v) ? 8 : 0);
}
// one cell's n_kv heads of HD floats -> the cell's bytes
void quantize_cell(const float* x, uint8_t* cell) {
    std::memset(cell, 0, (size_t) mg::kv_cell_bytes(mg::KvType::N4, KV, HD));
    for (int h = 0; h < KV; ++h)
        for (int g = 0; g < HD / 16; ++g) {
            double amax = 0;
            for (int i = 0; i < 16; ++i) amax = std::max(amax, (double) std::fabs(x[h * HD + g * 16 + i]));
            const uint8_t sb = e4m3_nearest(std::max(amax, 6.0 / 512) / 6);
            const float s = (float) e4m3(sb);
            cell[KV * HD / 2 + h * (HD / 16) + g] = sb;
            for (int i = 0; i < 16; i += 2) {
                int q[2];
                for (int j = 0; j < 2; ++j) q[j] = e2m1_nearest(std::max(-6.0f, std::min(6.0f, x[h * HD + g * 16 + i + j] / s)));
                cell[h * HD / 2 + g * 8 + i / 2] = (uint8_t) (q[0] | (q[1] << 4));
            }
        }
}
void dequantize_cell(const uint8_t* cell, float* x) {
    for (int h = 0; h < KV; ++h)
        for (int i = 0; i < HD; ++i) {
            const uint8_t b = cell[h * HD / 2 + i / 2];
            const int c = (i & 1) ? b >> 4 : b & 15;
            x[h * HD + i] = (float) ((c & 8 ? -1 : 1) * kMag[c & 7] * e4m3(cell[KV * HD / 2 + h * (HD / 16) + i / 16]));
        }
}

// ---- the written cells
void write_format(int rows) {
    std::mt19937 g(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t cb = mg::kv_cell_bytes(mg::KvType::N4, KV, HD), cap = 64;
    std::vector<float> q((size_t) rows * H * HD), k((size_t) rows * KV * HD), v(k.size());
    for (float& x : q) x = nd(g);
    for (float& x : k) x = nd(g) * (g() % 5 == 0 ? 8.f : 1.f);   // some groups with outliers
    for (size_t i = 0; i < v.size(); ++i) v[i] = (i % 97 < 16 ? 0.f : nd(g)) * (i % 31 == 0 ? 40.f : 0.3f);   // zero groups, a wide range
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = r;
    float *dq = up(q), *dk = up(k), *dv = up(v), *dout = nullptr;
    int32_t* dp = up(pos);
    ck(cudaMalloc(&dout, q.size() * 4));
    std::vector<uint8_t> zero((size_t) cap * cb, 0xEE);
    uint8_t *ck_ = up(zero), *cv_ = up(zero);
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, cap));
    mg::rope_tables(HD, 0, 5e5, cap, lo.data(), hi.data());
    float *dlo = up(lo), *dhi = up(hi);
    mg::Prep p;
    p.q = dq, p.k = dk, p.v = dv, p.ldq = H * HD, p.ldk = p.ldv = KV * HD, p.pos = dp;
    p.rope = {dlo, dhi};
    p.sh.n_head = H, p.sh.n_kv = KV, p.sh.rot = 0, p.sh.window = 0;
    p.kv_type = mg::KvType::N4;
    p.q_out = dout;
    p.kv.c[0].k = ck_, p.kv.c[0].v = cv_, p.kv.c[0].cap = cap, p.kv.c[0].cs = p.kv.c[0].vcs = cb;
    mg::attn_prep(p, rows, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<uint8_t> kc = down(ck_, zero.size()), vc = down(cv_, zero.size());
    // Repeat after wrapping the ring. Warming the preceding cells must not change the writes.
    const auto query = down(dout, q.size());
    for (int r = 0; r < rows; ++r) pos[r] += (int) cap;
    ck(cudaMemcpy(dp, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    ck(cudaMemset(ck_, 0xEE, zero.size()));
    ck(cudaMemset(cv_, 0xEE, zero.size()));
    p.warm_keys = 2 * cap;
    mg::attn_prep(p, rows, nullptr);
    ck(cudaDeviceSynchronize());
    check(query == down(dout, q.size()) && kc == down(ck_, zero.size()) && vc == down(cv_, zero.size()),
          "warming a wrapped cache preserves the queries and key/value cells with rotary disabled");
    bool v_exact = true, k_close = true, pad_kept = true;
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<uint8_t> want((size_t) cb);
        quantize_cell(&v[(size_t) r * KV * HD], want.data());
        v_exact &= std::memcmp(want.data(), &vc[(size_t) r * cb], (size_t) cb) == 0;
        // the keys: normed per head (eps 1e-5, as the model's) then rounded to the format
        std::vector<float> kn((size_t) KV * HD), back((size_t) KV * HD);
        for (int h = 0; h < KV; ++h) {
            double ss = 0;
            for (int i = 0; i < HD; ++i) ss += (double) k[(size_t) r * KV * HD + h * HD + i] * k[(size_t) r * KV * HD + h * HD + i];
            const double inv = 1.0 / std::sqrt(ss / HD + 1e-5);
            for (int i = 0; i < HD; ++i) kn[(size_t) h * HD + i] = (float) (k[(size_t) r * KV * HD + h * HD + i] * inv);
        }
        dequantize_cell(&kc[(size_t) r * cb], back.data());
        for (int h = 0; h < KV; ++h)
            for (int gi = 0; gi < HD / 16; ++gi) {
                double amax = 0;
                for (int i = 0; i < 16; ++i) amax = std::max(amax, (double) std::fabs(kn[(size_t) h * HD + gi * 16 + i]));
                for (int i = 0; i < 16; ++i) {
                    const size_t at = (size_t) h * HD + gi * 16 + i;
                    const double e = std::fabs(back[at] - kn[at]) / std::max(amax / 6, 6.0 / 512 / 6);
                    worst = std::max(worst, e);
                    k_close &= e <= 1.6;   // half the widest code step (1 scale) and the scale's rounding
                }
            }
    }
    check(v_exact, "NVFP4 values written as the format defines them (every byte)");
    std::printf("  keys: largest error %.3f scales\n", worst);
    check(k_close, "NVFP4 keys written within a code step of their normed values");
    for (int r = rows; r < rows + 1 && r < cap; ++r) pad_kept &= kc[(size_t) r * cb] == 0xEE;
    check(pad_kept, "a cell not written is left as it was");
    for (void* x : {(void*) dq, (void*) dk, (void*) dv, (void*) dout, (void*) dp, (void*) ck_, (void*) cv_, (void*) dlo, (void*) dhi}) cudaFree(x);
}

// ---- the decode attention over a random NVFP4 cache against the same values held as fp16
void decode(int rows, int window, int pos0) {
    constexpr int cap = 8192;
    std::mt19937 g(5 + rows + window + pos0);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t cb = mg::kv_cell_bytes(mg::KvType::N4, KV, HD);
    std::vector<uint8_t> k4((size_t) cap * cb), v4(k4.size());
    std::vector<__half> k16((size_t) cap * KV * HD), v16(k16.size());
    std::vector<float> x((size_t) KV * HD), y((size_t) KV * HD);
    for (int c = 0; c < cap; ++c) {
        for (float& t : x) t = nd(g);
        for (float& t : y) t = nd(g) * 0.7f;
        quantize_cell(x.data(), &k4[(size_t) c * cb]);
        quantize_cell(y.data(), &v4[(size_t) c * cb]);
        dequantize_cell(&k4[(size_t) c * cb], x.data());
        dequantize_cell(&v4[(size_t) c * cb], y.data());
        for (int i = 0; i < KV * HD; ++i) k16[(size_t) c * KV * HD + i] = __float2half(x[(size_t) i]), v16[(size_t) c * KV * HD + i] = __float2half(y[(size_t) i]);
    }
    std::vector<float> q((size_t) rows * H * HD), gate(q.size());
    for (float& t : q) t = nd(g);
    for (float& t : gate) t = nd(g) * 2.f;
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = pos0 + r;
    float *dq = up(q), *dg = up(gate), *scr = nullptr;
    int32_t* dp = up(pos);
    uint8_t *d4k = up(k4), *d4v = up(v4);
    __half *d16k = up(k16), *d16v = up(v16);
    ck(cudaMalloc(&scr, mg::attn_scratch_floats(rows, H, HD) * 4));
    uint16_t *a4 = nullptr, *a16 = nullptr, *one = nullptr;
    const size_t on = (size_t) rows * H * HD;
    ck(cudaMalloc(&a4, on * 2)), ck(cudaMalloc(&a16, on * 2)), ck(cudaMalloc(&one, on * 2));
    mg::Attn a;
    a.q = dq, a.pos = dp, a.gate = dg, a.ld_gate = H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = window > 0 ? 64 : 0, a.sh.window = window;
    a.max_keys = window > 0 ? window : cap;
    a.scratch = scr;
    a.kv_type = mg::KvType::N4;
    a.kv.c[0].k = d4k, a.kv.c[0].v = d4v, a.kv.c[0].cap = cap, a.kv.c[0].cs = a.kv.c[0].vcs = cb;
    a.act = a4;
    mg::attn_decode(a, rows, nullptr);
    a.kv_type = mg::KvType::F16;
    a.kv.c[0].k = d16k, a.kv.c[0].v = d16v, a.kv.c[0].cs = a.kv.c[0].vcs = 0;
    a.act = a16;
    mg::attn_decode(a, rows, nullptr);
    // each row alone over the NVFP4 cache
    a.kv_type = mg::KvType::N4;
    a.kv.c[0].k = d4k, a.kv.c[0].v = d4v, a.kv.c[0].cs = a.kv.c[0].vcs = cb;
    for (int r = 0; r < rows; ++r) {
        mg::Attn o = a;
        o.q = dq + (size_t) r * H * HD, o.pos = dp + r, o.gate = dg + (size_t) r * H * HD, o.act = one + (size_t) r * H * HD;
        mg::attn_decode(o, 1, nullptr);
    }
    ck(cudaDeviceSynchronize());
    const auto h4 = down(a4, on), h16 = down(a16, on), h1 = down(one, on);
    char what[96];
    std::snprintf(what, sizeof what, "decode NVFP4 == fp16 of the decoded values: rows %d window %d pos %d", rows, window, pos0);
    check(h4 == h16, what);
    std::snprintf(what, sizeof what, "decode NVFP4 rows alone == together: rows %d window %d pos %d", rows, window, pos0);
    check(h4 == h1, what);
    for (void* t : {(void*) dq, (void*) dg, (void*) scr, (void*) dp, (void*) d4k, (void*) d4v, (void*) d16k, (void*) d16v, (void*) a4,
                    (void*) a16, (void*) one})
        cudaFree(t);
}

// The prompt attention against a double reference over the decoded values.
void prompt_reference(int64_t pos0, int rows, const std::vector<float>& q, const std::vector<float>& gate,
                      const std::vector<float>& kd, const std::vector<float>& vd, const std::vector<float>& out, const char* label) {
    double max_err = 0, max_rel = 0, ref_at_max_rel = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            s.assign((size_t) (p + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = 0; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i)
                    d += (double) __half2float(__float2half_rn(q[((size_t) r * H + h) * HD + i])) * kd[(size_t) ((j * KV + kh) * HD + i)];
                s[(size_t) j] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& t : s) l += (t = std::exp(t - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = 0; j <= p; ++j) o += s[(size_t) j] * vd[(size_t) ((j * KV + kh) * HD + i)];
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                if (o != 0 && e / std::fabs(o) > max_rel) max_rel = e / std::fabs(o), ref_at_max_rel = o;
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("  prompt pos0 %lld rows %d: max abs error %.3g, max rel %.3g (ref %.3g), relative rms %.3g\n",
                (long long) pos0, rows, max_err, max_rel, ref_at_max_rel, rel);
    check(rel < 2e-3 && max_err < 2e-2, label);
}

void prompt(int64_t pos0, int rows) {
    const int64_t keys = pos0 + rows, cb = mg::kv_cell_bytes(mg::KvType::N4, KV, HD);
    std::mt19937 g(77 + (unsigned) pos0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> k4((size_t) keys * cb), v4(k4.size());
    std::vector<float> kd((size_t) keys * KV * HD), vd(kd.size()), x((size_t) KV * HD);
    for (int64_t c = 0; c < keys; ++c) {
        for (float& t : x) t = nd(g);
        quantize_cell(x.data(), &k4[(size_t) c * cb]);
        dequantize_cell(&k4[(size_t) c * cb], &kd[(size_t) c * KV * HD]);
        for (float& t : x) t = nd(g);
        quantize_cell(x.data(), &v4[(size_t) c * cb]);
        dequantize_cell(&v4[(size_t) c * cb], &vd[(size_t) c * KV * HD]);
    }
    std::vector<float> q((size_t) rows * H * HD), gate(q.size());
    for (float& t : q) t = nd(g) * 0.25f;
    for (float& t : gate) t = nd(g);
    float *dq = up(q), *dg = up(gate), *dout = nullptr;
    uint8_t *d4k = up(k4), *d4v = up(v4);
    ck(cudaMalloc(&dout, q.size() * 4));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = H * HD, a.out = dout;
    a.sh.n_kv = KV, a.sh.n_head = H, a.sh.rot = 0, a.sh.window = 0;
    a.kv_type = mg::KvType::N4;
    a.kv.k = d4k, a.kv.v = d4v, a.kv.cap = keys, a.kv.cs = a.kv.vcs = cb;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    const std::vector<float> out = down(dout, q.size());
    prompt_reference(pos0, rows, q, gate, kd, vd, out, "prompt NVFP4 against the double reference");
    for (void* t : {(void*) dq, (void*) dg, (void*) dout, (void*) d4k, (void*) d4v}) cudaFree(t);
}


// ---- prompt attention matches inline conversion bit for bit, including short prompts and strided caches
enum class Stage { Expanded, Pipelined, Inline, HostRaw, HostStrided, DevicePacked };

// Both staged paths write the same planes. Inspect the actual launch to distinguish them.
void check_prefetch_wave(const mg::AttnPrompt& a, int rows, bool pipeline) {
    cudaStream_t st;
    cudaGraph_t graph;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    mg::attn_prompt(a, rows, st);
    ck(cudaStreamEndCapture(st, &graph));
    size_t count = 0;
    ck(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    ck(cudaGraphGetNodes(graph, nodes.data(), &count));
    int dev = 0, sms = 0, pipes = 0;
    ck(cudaGetDevice(&dev));
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    for (auto node : nodes) {
        cudaGraphNodeType type;
        ck(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params{};
        ck(cudaGraphKernelNodeGetParams(node, &params));
        if (params.blockDim.x != (1 + 2 * 3) * 32) continue;  // producer and two three-warp groups
        ++pipes;
        check(params.gridDim.x <= (unsigned) sms, "prefetched pipeline fits one wave");
    }
    ck(cudaGraphDestroy(graph));
    ck(cudaStreamDestroy(st));
    check(count > 0 && pipes == (pipeline ? 1 : 0), "prefetched prompt selects the expected launch");
}

void prompt_staged_bitwise(mg::KvType kt, const char* label, int window, int64_t cap, int64_t pos0, int64_t rows,
                           const char* kind, Stage stage, int64_t stage_cells = 0, bool prefetched = false) {
    const int64_t cb = mg::kv_cell_bytes(kt, KV, HD);
    const bool raw = stage == Stage::HostRaw;
    const bool packed = raw || prefetched || stage == Stage::DevicePacked;
    const int64_t stride = packed ? cb : cb * 26;   // contiguous or interleaved K+V across 13 global layers
    std::mt19937 g(313 + (unsigned) kt + (unsigned) window + (unsigned) pos0);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::uniform_int_distribution<int> bd(1, 254);
    std::vector<float> q((size_t) rows * H * HD), gate(q.size());
    for (float& t : q) t = nd(g);
    for (float& t : gate) t = nd(g);
    std::vector<uint8_t> kc((size_t) cap * stride, 0xA5), vc((size_t) cap * stride, 0x5A);
    for (int64_t c = 0; c < cap; ++c) {
        uint8_t* kp = kc.data() + (size_t) c * stride;
        uint8_t* vp = vc.data() + (size_t) c * stride;
        for (int64_t i = 0; i < cb; ++i) {
            kp[i] = (uint8_t) bd(g), vp[i] = (uint8_t) bd(g);
            if (kt == mg::KvType::F8 && stage_cells && cap <= 4096) {
                // Keep the double reference away from saturated softmax scores.
                kp[i] &= 0xbf, vp[i] &= 0xbf;
            } else if (kt == mg::KvType::F8) {   // keep the E4M3 inputs finite
                if (kp[i] == 0x7f) kp[i] = 0;
                if (vp[i] == 0x7f) vp[i] = 0;
            }
        }
        if (kt == mg::KvType::I8) {
            const uint16_t sc = __half_as_ushort(__float2half(0.02f));
            auto* sk = reinterpret_cast<uint16_t*>(kp + KV * HD);
            auto* sv = reinterpret_cast<uint16_t*>(vp + KV * HD);
            for (int i = 0; i < KV * (HD / mg::kKvGroup); ++i) sk[i] = sv[i] = sc;
        } else if (kt == mg::KvType::N4) {
            uint8_t* sk = kp + KV * (HD / 2);
            uint8_t* sv = vp + KV * (HD / 2);
            for (int i = 0; i < KV * (HD / mg::kKvGroup4); ++i) sk[i] = sv[i] = 0x20;
        }
    }
    float *dq = up(q), *dg = up(gate), *dout_s = nullptr, *dout_i = nullptr;
    uint8_t *dk = up(kc), *dv = up(vc);
    ck(cudaMalloc(&dout_s, q.size() * 4));
    ck(cudaMalloc(&dout_i, q.size() * 4));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = H * HD, a.out = dout_s;
    a.sh.n_kv = KV, a.sh.n_head = H, a.sh.rot = 0, a.sh.window = window;
    a.kv_type = kt;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap, a.kv.cs = a.kv.vcs = stride;
    const int64_t cells = std::min<int64_t>(cap, pos0 + rows);
    // Exercise the host dispatch on device allocations. A strided cache cannot take the packed copy.
    a.host_vmm = raw || stage == Stage::HostStrided;
    a.prefetched = prefetched;
    const size_t stage_bytes = raw ? (size_t) cells * cb : (size_t) (stage_cells ? stage_cells : cells) * KV * HD * sizeof(__half);
    const size_t state_bytes = (size_t) rows * H * 4 * 2 * sizeof(float);
    void *sk = nullptr, *sv = nullptr, *state = nullptr;
    ck(cudaMalloc(&sk, stage_bytes));
    ck(cudaMalloc(&sv, stage_bytes));
    if (stage_cells) ck(cudaMalloc(&state, state_bytes));
    // One byte short forces inline conversion, even for the packed host path.
    const auto untouched = [&](const void* plane) {
        const auto bytes = down(static_cast<const uint8_t*>(plane), stage_bytes);
        return std::all_of(bytes.begin(), bytes.end(), [](uint8_t x) { return x == 0x7f; });
    };
    ck(cudaMemset(sk, 0x7f, stage_bytes));
    ck(cudaMemset(sv, 0x7f, stage_bytes));
    a.out = dout_i, a.stage_k = sk, a.stage_v = sv, a.stage_bytes = stage_bytes - 1;
    mg::attn_prompt(a, (int) rows, nullptr);
    const bool fallback_ok = untouched(sk) && untouched(sv);
    bool state_fallback_ok = true;
    std::vector<float> state_fallback;
    if (stage_cells) {
        ck(cudaMemset(sk, 0x7f, stage_bytes));
        ck(cudaMemset(sv, 0x7f, stage_bytes));
        a.out = dout_s, a.stage_bytes = stage_bytes, a.stage_state = state, a.stage_state_bytes = state_bytes - 1;
        mg::attn_prompt(a, (int) rows, nullptr);
        state_fallback_ok = untouched(sk) && untouched(sv);
        state_fallback = down(dout_s, q.size());
    }
    // At exact capacity, check the chosen path as well as its output.
    ck(cudaMemset(sk, 0x7f, stage_bytes));
    ck(cudaMemset(sv, 0x7f, stage_bytes));
    a.out = dout_s, a.stage_bytes = stage_bytes, a.stage_state = state, a.stage_state_bytes = state_bytes;
    mg::attn_prompt(a, (int) rows, nullptr);
    uint32_t k_used = 0, v_used = 0;
    ck(cudaMemcpy(&k_used, sk, 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&v_used, sv, 4, cudaMemcpyDeviceToHost));
    ck(cudaDeviceSynchronize());
    const std::vector<float> os = down(dout_s, q.size()), oi = down(dout_i, q.size());
    const bool eq = std::memcmp(os.data(), oi.data(), q.size() * sizeof(float)) == 0;
    state_fallback_ok = state_fallback_ok &&
                        (state_fallback.empty() || std::memcmp(state_fallback.data(), oi.data(), q.size() * sizeof(float)) == 0);
    bool planes_ok = k_used != 0x7f7f7f7fu && v_used != 0x7f7f7f7fu;
    if (stage == Stage::Inline || stage == Stage::DevicePacked) planes_ok = untouched(sk) && untouched(sv);
    if (raw) {
        const auto copied = [&](const void* plane, const std::vector<uint8_t>& cache) {
            const auto bytes = down(static_cast<const uint8_t*>(plane), stage_bytes);
            return std::equal(bytes.begin(), bytes.end(), cache.begin());
        };
        planes_ok = copied(sk, kc) && copied(sv, vc);
    }
    char what[128];
    std::snprintf(what, sizeof what, "prompt bits, staging and fallback (%s, %s)", label, kind);
    const bool finite = std::all_of(os.begin(), os.end(), [](float x) { return std::isfinite(x); });
    check(eq && fallback_ok && state_fallback_ok && planes_ok && finite, what);
    if (prefetched) check_prefetch_wave(a, (int) rows, stage == Stage::Pipelined);
    if ((stage_cells || prefetched) && cells <= 4096) {
        const auto decoded = [&](const std::vector<uint8_t>& cache) {
            std::vector<float> values((size_t) cells * KV * HD);
            for (int64_t c = 0; c < cells; ++c) {
                const auto* cell = cache.data() + (size_t) c * stride;
                float* dst = values.data() + (size_t) c * KV * HD;
                if (kt == mg::KvType::N4) {
                    dequantize_cell(cell, dst);
                    continue;
                }
                if (kt == mg::KvType::F8) {
                    for (int i = 0; i < KV * HD; ++i) dst[i] = (float) e4m3(cell[i]);
                    continue;
                }
                const auto* scales = reinterpret_cast<const uint16_t*>(cell + KV * HD);
                for (int i = 0; i < KV * HD; ++i) {
                    const float scale = __half2float(__ushort_as_half(scales[i / mg::kKvGroup]));
                    const int code = cell[i] < 128 ? cell[i] : cell[i] - 256;
                    dst[i] = code * scale;
                }
            }
            return values;
        };
        std::snprintf(what, sizeof what, "%s, %s against the double reference", label, kind);
        prompt_reference(pos0, (int) rows, q, gate, decoded(kc), decoded(vc), os, what);
    }
    if (window == 0) {   // the chunk in two parts
        const int64_t cut = rows * 3 / 8, row_f = H * HD;
        a.stage_bytes = stage_bytes;
        mg::attn_prompt(a, (int) cut, nullptr);
        mg::AttnPrompt b = a;
        b.q = dq + cut * row_f, b.gate = dg + cut * row_f, b.out = dout_s + cut * row_f, b.pos0 = pos0 + cut;
        mg::attn_prompt(b, (int) (rows - cut), nullptr);
        ck(cudaDeviceSynchronize());
        const std::vector<float> op = down(dout_s, q.size());
        std::snprintf(what, sizeof what, "prompt in two parts == whole bitwise (%s, %s)", label, kind);
        check(std::memcmp(op.data(), oi.data(), q.size() * sizeof(float)) == 0, what);
    }
    if (stage_cells && !a.host_vmm) {
        const size_t full = (size_t) cells * KV * HD * sizeof(__half);
        ck(cudaFree(sk));
        ck(cudaFree(sv));
        ck(cudaMalloc(&sk, full));
        ck(cudaMalloc(&sv, full));
        a.stage_k = sk, a.stage_v = sv, a.stage_bytes = full;
        mg::attn_prompt(a, (int) rows, nullptr);
        const auto whole = down(dout_s, q.size());
        std::snprintf(what, sizeof what, "slabs == full planes bitwise (%s, %s)", label, kind);
        check(std::memcmp(os.data(), whole.data(), q.size() * sizeof(float)) == 0, what);
    }
    for (void* t : {(void*) dq, (void*) dg, (void*) dout_s, (void*) dout_i, (void*) dk, (void*) dv, sk, sv, state})
        if (t) cudaFree(t);
}

// ---- --bench: one global layer's staged prompt attention, a chunk of 2,048 rows
void bench(mg::KvType kt, const char* label, int64_t keys, int64_t stage_cells = 0) {
    constexpr int rows = 2048;
    const int kIter = keys > 131072 ? 5 : 20;
    const int64_t stride = mg::kv_cell_bytes(kt, KV, HD) * 26;
    const bool staged = stage_cells >= 0;
    const int64_t staged_cells = stage_cells > 0 ? stage_cells : keys;
    const size_t stage_bytes = staged ? (size_t) staged_cells * KV * HD * sizeof(__half) : 0;
    const size_t state_bytes = (size_t) rows * H * 4 * 2 * sizeof(float);
    const std::vector<float> x((size_t) rows * H * HD, 0.1f);
    float *dq = up(x), *dg = up(x), *out = nullptr;
    void *k = nullptr, *v = nullptr, *sk = nullptr, *sv = nullptr, *state = nullptr;
    ck(cudaMalloc(&out, x.size() * 4));
    for (void** t : {&k, &v}) ck(cudaMalloc(t, (size_t) (keys * stride))), ck(cudaMemset(*t, 0, (size_t) (keys * stride)));
    if (staged)
        for (void** t : {&sk, &sv}) ck(cudaMalloc(t, stage_bytes));
    if (stage_cells > 0) ck(cudaMalloc(&state, state_bytes));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = keys - rows, a.gate = dg, a.ld_gate = H * HD, a.out = out;
    a.sh.n_kv = KV, a.sh.n_head = H, a.sh.rot = 0, a.sh.window = 0;
    a.kv_type = kt;
    a.kv.k = k, a.kv.v = v, a.kv.cap = keys, a.kv.cs = a.kv.vcs = stride;
    a.stage_k = sk, a.stage_v = sv, a.stage_bytes = stage_bytes;
    a.stage_state = state, a.stage_state_bytes = state_bytes;
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0));
    ck(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i) mg::attn_prompt(a, rows, nullptr);
    ck(cudaEventRecord(e0));
    for (int i = 0; i < kIter; ++i) mg::attn_prompt(a, rows, nullptr);
    ck(cudaEventRecord(e1));
    ck(cudaEventSynchronize(e1));
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, e0, e1));
    const double us = ms * 1000.0 / kIter, flop = 4.0 * rows * H * HD * ((double) keys - rows / 2);   // scores and values
    if (staged)
        std::printf("  bench %s, %lld keys, %s (%lld cells): %.1f us a call, %.1f TFLOP/s\n", label, (long long) keys,
                    stage_cells ? "bounded" : "full", (long long) staged_cells, us, flop / us * 1e-6);
    else
        std::printf("  bench %s, %lld keys, inline: %.1f us a call, %.1f TFLOP/s\n", label, (long long) keys, us,
                    flop / us * 1e-6);
    ck(cudaEventDestroy(e0));
    ck(cudaEventDestroy(e1));
    for (void* t : {(void*) dq, (void*) dg, (void*) out, k, v, sk, sv, state})
        if (t) cudaFree(t);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    for (int rows : {1, 7, 40}) write_format(rows);
    for (int rows : {1, 3, 4, 16})
        for (int window : {2048, 0})
            for (int pos0 : {0, 40, 700, 2047, 5000}) decode(rows, window, pos0);
    prompt(0, 200);
    prompt(2048, 300);
    prompt(3000, 777);
    struct Case { mg::KvType kt; const char* label; };
    for (const Case c : {Case{mg::KvType::I8, "int8"}, Case{mg::KvType::N4, "nvfp4"}, Case{mg::KvType::F8, "fp8"}}) {
        prompt_staged_bitwise(c.kt, c.label, 0, 4096 + 256, 4096, 256, "global strided", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 0, 6144, 4096, 2048, "global, a whole chunk", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 4093, 99, "short ring wrap", Stage::Inline);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 0, 129, "short ring partial tile", Stage::Inline);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 4093, 128, "expanded ring wrap", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 2048, 4128, 3971, 128, "expanded ring partial tile", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 0, 161, 97, 64, "short global", Stage::Inline);
        if (c.kt != mg::KvType::I8)
            prompt_staged_bitwise(c.kt, c.label, 0, 4155, 4096, 59, "other prefetched format", Stage::Inline, 0, true);
        prompt_staged_bitwise(c.kt, c.label, 0, 161, 97, 64, "short packed host", Stage::HostRaw);
        prompt_staged_bitwise(c.kt, c.label, 0, 4096, 3968, 128, "global, small planes", Stage::Expanded, 256);
        prompt_staged_bitwise(c.kt, c.label, 0, 106496, 106367, 129, "global, exact fit", Stage::Expanded);
        prompt_staged_bitwise(c.kt, c.label, 0, 106625, 106496, 129, "global, second slab", Stage::Expanded, 106496);
        prompt_staged_bitwise(c.kt, c.label, 0, 213121, 212992, 129, "global, third slab", Stage::Expanded, 106496);
        if (argc > 1 && std::string(argv[1]) == "--bench-slabs") {
            for (const int64_t keys : {106496, 131072, 524288}) {
                bench(c.kt, c.label, keys, -1);
                bench(c.kt, c.label, keys);
                bench(c.kt, c.label, keys, 106496);
            }
        }
    }
    // Prefix and tail together on device. Exercise one and two positions per block and both sides of a wave.
    int dev = 0, sms = 0;
    ck(cudaGetDevice(&dev));
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const auto short_stage = [sms](int rows) {
        if (KV * ((rows + 1) / 2) <= sms) return Stage::Pipelined;
        return rows >= 128 ? Stage::Expanded : Stage::Inline;
    };
    const auto i8 = mg::KvType::I8;
    prompt_staged_bitwise(i8, "int8", 0, 4095, 4036, 59, "prefetched, below threshold", Stage::Inline, 0, true);
    prompt_staged_bitwise(i8, "int8", 0, 4096, 4037, 59, "prefetched, exact threshold", short_stage(59), 0, true);
    const int wave = 2 * (sms / KV);
    std::vector<int> widths{1, 47, 65, 127, 128, 129, wave / 2, wave / 2 + 1, wave - 1, wave, wave + 1};
    std::sort(widths.begin(), widths.end());
    widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
    for (int rows : widths)
        if (rows > 0)
            prompt_staged_bitwise(i8, "int8", 0, 8193 + rows, 8193, rows, "prefetched, partial tile",
                                   short_stage(rows), 0, true);
    prompt_staged_bitwise(i8, "int8", 0, 8192, 4096, 65, "partial cache", Stage::Inline, 0, true);
    prompt_staged_bitwise(i8, "int8", 2048, 4128, 4063, 65, "ring", Stage::Inline, 0, true);
    prompt_staged_bitwise(i8, "int8", 0, 4155, 4096, 59, "packed device cache", Stage::DevicePacked);
    prompt_staged_bitwise(mg::KvType::I8, "int8", 0, 161, 97, 64, "strided host, 32-cell slabs", Stage::HostStrided, 32);
    prompt_staged_bitwise(mg::KvType::I8, "int8", 0, 1071, 944, 127, "strided host, partial block", Stage::HostStrided, 256);
    prompt_staged_bitwise(mg::KvType::I8, "int8", 0, 106513, 104465, 2048, "global, partial last stage", Stage::Expanded, 106496);
    if (argc > 1 && std::string(argv[1]) == "--bench")
        for (const int64_t keys : {16384, 65536, 131072}) bench(mg::KvType::I8, "int8", keys), bench(mg::KvType::N4, "nvfp4", keys);
    std::printf(fails ? "museglimmer nvfp4 kv parity: %d FAILED\n" : "museglimmer nvfp4 kv parity: ok\n", fails);
    return fails ? 1 : 0;
}
