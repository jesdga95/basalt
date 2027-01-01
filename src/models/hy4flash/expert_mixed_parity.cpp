// Hy4-flash expert-dtype mixed runtime parity at the model's 1536 x 1536 expert shape:
// mixed gate/up/down triples and the supported side-codec matrix, grouped decode on the GPU, CPU native rows,
// and the prompt MMQ chain, all against an independent double-precision clamped reference.
#include "basalt/ggml/ggml.h"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr int H = 1536, F = 1536;
constexpr float LIMIT = 10.f;
constexpr int NE = 3;
constexpr int G = 8;
constexpr int MAXT = G;
constexpr double TOL_ABS = 0.15;
constexpr double TOL_REL = 0.03;

struct Triple { int gate, up, down; const char* label; };
const Triple kTriples[] = {
    {21, 23, 23, "IQ3_S/IQ4_XS/IQ4_XS"},
    {23, 13, 13, "IQ4_XS/Q5_K/Q5_K"},
    {13, 14, 23, "Q5_K/Q6_K/IQ4_XS"},
    {14, 13, 14, "Q6_K/Q5_K/Q6_K"},
    {14, 23, 23, "Q6_K/IQ4_XS/IQ4_XS"},
    {23, 21, 23, "IQ4_XS/IQ3_S/IQ4_XS"},
    {23, 21, 21, "IQ4_XS/IQ3_S/IQ3_S"},
};

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-104s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template<class T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 16), "malloc");
    return p;
}
template<class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

struct Metrics {
    double max_abs = 0, max_rel = 0, max_ref = 0;
    size_t bad = 0, n = 0;
    bool finite = true;
};

template<typename A, typename B>
Metrics measure(const A* got, const B* ref, size_t n, double tol_abs, double tol_rel) {
    Metrics m;
    m.n = n;
    for (size_t i = 0; i < n; ++i) {
        const double g = (double) got[i], r = (double) ref[i];
        if (!std::isfinite(g)) m.finite = false;
        const double err = std::fabs(g - r);
        m.max_abs = std::max(m.max_abs, err);
        m.max_ref = std::max(m.max_ref, std::fabs(r));
        if (err > tol_abs + tol_rel * std::fabs(r)) ++m.bad;
    }
    m.max_rel = m.max_abs / std::max(m.max_ref, 1e-30);
    return m;
}

bool metric_ok(const Metrics& m) {
    return m.finite && m.bad == 0 && (m.max_ref > 1e-30 ? m.max_rel <= TOL_REL : m.max_abs <= TOL_ABS);
}

// Fill one matrix's rows: K-quants the formats ggml writes by quantize_chunk; the IQ formats by random
// codes with a finite fp16 scale stamped at every block start.
void fill_matrix(uint8_t* dst, int type, int64_t rows, int64_t cols, size_t row_bytes, uint16_t scale_bits,
                 std::mt19937& rng, float kbase = 0.02f) {
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    if (tr->from_float_ref != nullptr) {
        std::vector<float> w((size_t) cols);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int64_t r = 0; r < rows; ++r) {
            const float s = kbase * (0.5f + (float) (r % 7) / 7.0f);
            for (auto& v : w) v = s * nd(rng);
            ggml_quantize_chunk((ggml_type) type, w.data(), dst + (size_t) r * row_bytes, 0, 1, cols);
        }
        return;
    }
    std::uniform_int_distribution<int> byte(0, 255);
    for (size_t o = 0; o < (size_t) rows * row_bytes; ++o) dst[o] = (uint8_t) byte(rng);
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t o = 0; o + bs <= (size_t) rows * row_bytes; o += bs) std::memcpy(dst + o, &scale_bits, 2);
}

std::vector<uint8_t> synthetic_blob(const bk::NativeExpertLayout& L, int gu_t, int up_t, int d_t, int seed) {
    std::mt19937 rng((unsigned) seed);
    std::vector<uint8_t> b(L.bytes, 0);
    fill_matrix(b.data(), gu_t, F, H, L.gu_row, (uint16_t) 0x0C00, rng, 0.02f);
    fill_matrix(b.data() + L.up_off, up_t, F, H, L.up_row, (uint16_t) 0x2A00, rng, up_t == 13 ? 0.002f : 0.02f);
    fill_matrix(b.data() + L.down_off, d_t, H, F, L.d_row, (uint16_t) 0x0004, rng, 0.0001f);
    return b;
}

std::vector<float> dequant(int type, const uint8_t* w, int64_t rows, int64_t cols) {
    std::vector<float> f((size_t) (rows * cols));
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    const size_t rb = ggml_row_size((ggml_type) type, cols);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(w + (size_t) r * rb, f.data() + (size_t) (r * cols), cols);
    return f;
}

// Expert stride as Hy4Model::expert_stride: whole blocks of all three types and 16 bytes.
size_t slot_stride(size_t blob, int gu_t, int up_t, int d_t) {
    size_t unit = 16;
    for (int t : {gu_t, up_t, d_t}) unit = std::lcm(unit, ggml_type_size((ggml_type) t));
    return (blob + unit - 1) / unit * unit;
}

// Independent double reference: dequantized weights, float activations, clamped SwiGLU, down.
void reference_expert(const std::vector<float>& wg, const std::vector<float>& wu, const std::vector<float>& wd,
                      const float* x, double* out, bool& clamped) {
    std::vector<double> h((size_t) F);
    for (int64_t r = 0; r < F; ++r) {
        double g = 0, u = 0;
        for (int64_t c = 0; c < H; ++c) {
            g += (double) wg[(size_t) (r * H + c)] * x[c];
            u += (double) wu[(size_t) (r * H + c)] * x[c];
        }
        const double gr = g, ur = u;
        if (gr > (double) LIMIT) { g = (double) LIMIT; clamped = true; }
        if (ur > (double) LIMIT || ur < -(double) LIMIT) {
            u = std::clamp(ur, -(double) LIMIT, (double) LIMIT);
            clamped = true;
        }
        h[(size_t) r] = (g / (1.0 + std::exp(-g))) * u;
    }
    for (int64_t o = 0; o < H; ++o) {
        double a = 0;
        for (int64_t f = 0; f < F; ++f) a += (double) wd[(size_t) (o * F + f)] * h[(size_t) f];
        out[o] = a;
    }
}

// Decode the activation bytes consumed by MMQ, independently of its CUDA implementation.
// These tests use D4 except Q5_K's DS4; blocks are transposed [column-block][row].
struct MmqActivation { std::vector<uint8_t> packed; std::vector<double> values; int rows; };
MmqActivation mmq_activation(const void* device, int type, int rows, int cols) {
    MmqActivation result{down(static_cast<const uint8_t*>(device), mmq::q8_bytes(rows, cols)),
                         std::vector<double>((size_t) rows * cols), rows};
    const auto& packed = result.packed;
    auto& out = result.values;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
        const uint8_t* b = packed.data() + ((size_t) (c / 128) * rows + r) * 144;
        float scale = 0;
        if (type == 13) {
            uint16_t bits;
            std::memcpy(&bits, b + (c % 128 / 32) * 4, 2);
            scale = bk::f32_from_f16(bits);
        } else std::memcpy(&scale, b + (c % 128 / 32) * 4, 4);
        out[(size_t) r * cols + c] = double((int8_t) b[16 + c % 128]) * scale;
    }
    return result;
}

float half_at(const uint8_t* p) {
    const uint16_t bits = (uint16_t) p[0] | (uint16_t) p[1] << 8;
    return bk::f32_from_f16(bits);
}

// Q5_K's MMQ tile multiplies scales/minima in fp16 and uses the stored fp16 activation sum.
// Decode the integer codes independently, then accumulate the same quantized operands in double.
double q5_mmq_dot(const uint8_t* weight, const MmqActivation& a, int row, int cols) {
    double out = 0;
    for (int c = 0; c < cols; c += 32) {
        const uint8_t* b = weight + (size_t) (c / 256) * 176;
        const int group = c % 256 / 32;
        const uint8_t* sc = b + 4;
        const int scale = group < 4 ? sc[group] & 63 : (sc[group + 4] & 15) | ((sc[group - 4] >> 6) << 4);
        const int minimum = group < 4 ? sc[group + 4] & 63 : (sc[group + 4] >> 4) | ((sc[group] >> 6) << 4);
        const double d = bk::f32_from_f16(bk::f16_from_f32(half_at(b) * scale));
        const double m = bk::f32_from_f16(bk::f16_from_f32(-half_at(b + 2) * minimum));
        const uint8_t* ab = a.packed.data() + ((size_t) (c / 128) * a.rows + row) * 144;
        const int ag = c % 128 / 32;
        int dot = 0;
        for (int j = 0; j < 32; ++j) {
            const int low = (b[48 + group / 2 * 32 + j] >> (group % 2 * 4)) & 15;
            const int high = (b[16 + j] >> group) & 1;
            dot += (low + 16 * high) * (int8_t) ab[16 + c % 128 + j];
        }
        out += d * half_at(ab + ag * 4) * dot + m * half_at(ab + ag * 4 + 2);
    }
    return out;
}

void projection_reference(const char* name, const std::vector<float>& got,
                          const std::vector<std::vector<float>>& weights,
                          const MmqActivation& activation, const int32_t* bounds, int cols, int outputs,
                          int type, const std::vector<std::vector<uint8_t>>& blobs, size_t offset) {
    double max_abs = 0, max_ref = 0;
    for (int e = 0; e < NE; ++e) for (int r = bounds[e]; r < bounds[e + 1]; ++r) for (int o = 0; o < outputs; ++o) {
        double ref = 0;
        if (type == 13)
            ref = q5_mmq_dot(blobs[e].data() + offset + (size_t) o * (cols / 256 * 176), activation, r, cols);
        else for (int c = 0; c < cols; ++c)
            ref += double(weights[e][(size_t) o * cols + c]) * activation.values[(size_t) r * cols + c];
        const double value = got[(size_t) r * outputs + o];
        if (!std::isfinite(value)) { check(false, "non-finite MMQ projection"); return; }
        max_abs = std::max(max_abs, std::fabs(value - ref));
        max_ref = std::max(max_ref, std::fabs(ref));
    }
    std::printf("  %s projection vs quantized CPU: max_abs %.3e relative_to_peak %.3e\n",
                name, max_abs, max_abs / std::max(max_ref, 1e-30));
    check(max_abs <= 1e-5 + 2e-5 * max_ref, std::string(name) + " MMQ projection vs double quantized reference");
}

// Build a uniform all-gu_type gate blob and all-up_type up blob from one mixed expert's bytes.
std::vector<uint8_t> uniform_gate_blob(const bk::NativeExpertLayout& LM, const bk::NativeExpertLayout& LA,
                                       const std::vector<uint8_t>& mixed) {
    std::vector<uint8_t> b(LA.bytes, 0);
    const size_t gate_b = (size_t) F * LM.gu_row, down_b = (size_t) H * LM.d_row;
    std::memcpy(b.data(), mixed.data(), gate_b);
    std::memcpy(b.data() + LA.up_off, mixed.data(), gate_b);
    std::memcpy(b.data() + LA.down_off, mixed.data() + LM.down_off, down_b);
    return b;
}
std::vector<uint8_t> uniform_up_blob(const bk::NativeExpertLayout& LM, const bk::NativeExpertLayout& LB,
                                     const std::vector<uint8_t>& mixed) {
    std::vector<uint8_t> b(LB.bytes, 0);
    const size_t up_b = (size_t) F * LM.up_row, down_b = (size_t) H * LM.d_row;
    std::memcpy(b.data(), mixed.data() + LM.up_off, up_b);
    std::memcpy(b.data() + LB.up_off, mixed.data() + LM.up_off, up_b);
    std::memcpy(b.data() + LB.down_off, mixed.data() + LM.down_off, down_b);
    return b;
}

void run_gpu_grouped(const bk::NativeExpertLayout& L, float limit, const unsigned long long* dptr,
                     const int32_t* dstart, const int32_t* dn, const int32_t* ddst, const int32_t* dtok,
                     int ng, int ne, const block_q8_1* xq, void* scr, float* out, cudaStream_t st,
                     int grid_groups = 0) {
    bk::native_expert_grouped_clamped(L, limit, dptr, dstart, dn, ddst, dtok, ng, ne, xq, scr, out, st,
                                      grid_groups);
    ck(cudaStreamSynchronize(st), "grouped");
}

void test_triple(const Triple& tr, int tidx) {
    const bk::NativeExpertLayout LM = bk::native_expert_layout(tr.gate, tr.down, H, F, 0.f, tr.up);
    if (!bk::native_expert_supported(tr.gate, tr.down, H, F, tr.up)) {
        ++g_fail;
        return;
    }
    const size_t gate_b = (size_t) F * LM.gu_row, up_b = (size_t) F * LM.up_row, down_b = (size_t) H * LM.d_row;
    check(LM.up_off == gate_b && LM.down_off == gate_b + up_b && LM.bytes == gate_b + up_b + down_b,
          "layout offsets: up=" + std::to_string(LM.up_off) + " down=" + std::to_string(LM.down_off) +
          " bytes=" + std::to_string(LM.bytes));
    const size_t stride = slot_stride(LM.bytes, tr.gate, tr.up, tr.down);
    bool stride_ok = stride >= LM.bytes && stride % 16 == 0 &&
                     stride % ggml_type_size((ggml_type) tr.gate) == 0 &&
                     stride % ggml_type_size((ggml_type) tr.up) == 0 &&
                     stride % ggml_type_size((ggml_type) tr.down) == 0;
    check(stride_ok, "expert slot stride " + std::to_string(stride) + " aligns gate/up/down blocks and 16 bytes");

    // Experts with different weights and finite padding.
    std::vector<std::vector<uint8_t>> blobs((size_t) NE);
    for (int e = 0; e < NE; ++e) blobs[(size_t) e] = synthetic_blob(LM, tr.gate, tr.up, tr.down, tidx * 1000 + e);

    // Reference weights, activations and cached per-expert/token reference rows.
    struct ExpertW { std::vector<float> wg, wu, wd; };
    std::vector<ExpertW> ew((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        ew[(size_t) e].wg = dequant(tr.gate, blobs[(size_t) e].data(), F, H);
        ew[(size_t) e].wu = dequant(tr.up, blobs[(size_t) e].data() + LM.up_off, F, H);
        ew[(size_t) e].wd = dequant(tr.down, blobs[(size_t) e].data() + LM.down_off, H, F);
    }
    std::vector<float> x((size_t) G * H);
    for (int t = 0; t < G; ++t)
        for (int c = 0; c < H; ++c) x[(size_t) t * H + c] = 1.0f + 0.1f * (float) t;
    // scale x so the clamp bites: median |gate row 0.. for expert 0 token 0| lands at LIMIT
    std::vector<double> gmags((size_t) F);
    for (int r = 0; r < F; ++r) {
        double g = 0;
        for (int c = 0; c < H; ++c) g += (double) ew[0].wg[(size_t) (r * H + c)] * x[c];
        gmags[(size_t) r] = std::fabs(g);
    }
    std::nth_element(gmags.begin(), gmags.begin() + F / 2, gmags.end());
    const double med = gmags[(size_t) (F / 2)];
    if (med > 1e-12) {
        const double k = (double) LIMIT / med;
        for (auto& v : x) v = (float) ((double) v * k);
    }
    std::vector<std::vector<std::vector<double>>> ref((size_t) NE, std::vector<std::vector<double>>((size_t) G,
                                                                                              std::vector<double>((size_t) H)));
    bool clamped_any = false;
    for (int e = 0; e < NE; ++e)
        for (int t = 0; t < G; ++t)
            reference_expert(ew[(size_t) e].wg, ew[(size_t) e].wu, ew[(size_t) e].wd,
                             x.data() + (size_t) t * H, ref[(size_t) e][(size_t) t].data(), clamped_any);
    check(clamped_any, "the clamp bites in the reference outputs");

    // CPU tier kernel: native_fmt with actual up metadata, native_gu_rows and native_down_rows.
    cpu::NativeFmt cf;
    std::string cerr;
    bool cpu_fmt_ok = cpu::native_fmt(tr.gate, tr.down, H, F, cf, cerr, LIMIT, tr.up);
    check(cpu_fmt_ok && cf.up_type == tr.up && cf.up_row == LM.up_row && cf.up_off == LM.up_off &&
          cf.down_off == LM.down_off && cf.bytes == LM.bytes,
          "CPU native_fmt up metadata/offsets" + (cpu_fmt_ok ? "" : (": " + cerr)));
    Metrics cpu_ref, cpu_gpu;
    size_t cpu_width_diff = 0;
    std::vector<std::vector<float>> cpu_cache((size_t) NE, std::vector<float>((size_t) G * H));
    if (cpu_fmt_ok) {
        std::vector<std::vector<uint8_t>> act((size_t) G, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq((size_t) G, std::vector<uint8_t>(cpu::kNativeHBytes));
        const void* ap[MAXT];
        float* fpp[MAXT];
        const void* hp[MAXT];
        float* op[MAXT];
        std::vector<std::vector<float>> ff((size_t) G, std::vector<float>((size_t) F));
        std::vector<float> out((size_t) G * H);
        for (int t = 0; t < G; ++t) {
            cpu::native_quant_act(cf, x.data() + (size_t) t * H, act[(size_t) t].data());
            ap[t] = act[(size_t) t].data();
            fpp[t] = ff[(size_t) t].data();
        }
        for (int e = 0; e < NE; ++e) {
            cpu::native_gu_rows(cf, blobs[(size_t) e].data(), ap, G, fpp, 0, F);
            for (int t = 0; t < G; ++t) {
                cpu::native_quant_h(cf, ff[(size_t) t].data(), hq[(size_t) t].data());
                hp[t] = hq[(size_t) t].data();
                op[t] = out.data() + (size_t) t * H;
            }
            cpu::native_down_rows(cf, blobs[(size_t) e].data(), hp, G, op, 0, H);
            for (int t = 0; t < G; ++t) {
                Metrics mt = measure(out.data() + (size_t) t * H, ref[(size_t) e][(size_t) t].data(), H,
                                    TOL_ABS, TOL_REL);
                cpu_ref.max_abs = std::max(cpu_ref.max_abs, mt.max_abs);
                cpu_ref.max_ref = std::max(cpu_ref.max_ref, mt.max_ref);
                cpu_ref.bad += mt.bad;
                cpu_ref.finite &= mt.finite;
                cpu_ref.n += mt.n;
                std::copy(out.data() + (size_t) t * H, out.data() + (size_t) t * H + H,
                          cpu_cache[(size_t) e].data() + (size_t) t * H);
            }
            cpu_ref.max_rel = cpu_ref.max_abs / std::max(cpu_ref.max_ref, 1e-30);
            // CPU width invariance: each token alone (nt = 1) must give the same bits as in the G-token batch
            std::vector<float> one_ff((size_t) F), one_out((size_t) H);
            for (int t = 0; t < G; ++t) {
                const void* a1[1] = {ap[t]};
                float* f1[1] = {one_ff.data()};
                cpu::native_gu_rows(cf, blobs[(size_t) e].data(), a1, 1, f1, 0, F);
                for (int r = 0; r < F; ++r) cpu_width_diff += std::memcmp(&one_ff[(size_t) r], &ff[(size_t) t][(size_t) r], 4) != 0;
                cpu::native_quant_h(cf, one_ff.data(), hq[(size_t) t].data());
                const void* h1[1] = {hq[(size_t) t].data()};
                float* o1[1] = {one_out.data()};
                cpu::native_down_rows(cf, blobs[(size_t) e].data(), h1, 1, o1, 0, H);
                for (int r = 0; r < H; ++r) cpu_width_diff += std::memcmp(&one_out[(size_t) r], &out[(size_t) t * H + r], 4) != 0;
            }
        }
        check(cpu_width_diff == 0, "CPU token rows alone vs in the 8-token batch (" + std::to_string(cpu_width_diff) + " differ)");
    }

    // GPU setup: slots with padding; decode quantizer as the model's publish path uses it.
    uint8_t* dblobs = dalloc<uint8_t>((size_t) stride * NE);
    ck(cudaMemset(dblobs, 0, (size_t) stride * NE), "memset blobs");
    for (int e = 0; e < NE; ++e)
        ck(cudaMemcpy(dblobs + stride * (size_t) e, blobs[(size_t) e].data(), LM.bytes, cudaMemcpyHostToDevice), "blob");
    float* dx = dalloc<float>((size_t) G * H);
    ck(cudaMemcpy(dx, x.data(), (size_t) G * H * sizeof(float), cudaMemcpyHostToDevice), "x");
    void* xq = nullptr;
    const size_t xq_bytes = (size_t) G * (H / 32) * sizeof(block_q8_1);
    cudaMalloc(&xq, xq_bytes + 128);
    cudaStream_t qst = nullptr;
    ck(cudaStreamCreate(&qst), "create decode stream");
    bk::native_quantize_q8_1(dx, xq, H, G, qst);
    ck(cudaStreamSynchronize(qst), "decode quantize");
    ck(cudaStreamDestroy(qst), "destroy decode stream");
    uint8_t* scr = dalloc<uint8_t>(bk::native_expert_scratch_bytes(LM, (int64_t) NE * G));
    float* gout = dalloc<float>((size_t) NE * G * H);
    unsigned long long* dptr = dalloc<unsigned long long>((size_t) NE);
    int32_t* dstart = dalloc<int32_t>((size_t) NE + 1);
    int32_t* dn = dalloc<int32_t>(1);
    int32_t* ddst = dalloc<int32_t>((size_t) NE * G);
    int32_t* dtok = dalloc<int32_t>((size_t) NE * G);

    std::vector<std::vector<float>> decode_cache((size_t) NE, std::vector<float>((size_t) MAXT * H));
    Metrics gpu_ref;
    bool bitwise_width_diff = false, grid_groups_diff = false, uniform_half_diff = false;
    int grid_groups_checks = 0, uniform_checks = 0;

    std::mt19937 prng(9173 + tidx * 101);
    for (int T : {1, 2, 4, 8}) {
        std::vector<int> order(NE);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), prng);
        std::vector<int32_t> st(1, 0), tk, ds, entry_exp;
        for (int gi = 0; gi < NE; ++gi) {
            st.push_back(st.back() + T);
            for (int c = 0; c < T; ++c) {
                tk.push_back(c);
                entry_exp.push_back(order[(size_t) gi]);
            }
        }
        const int ng = NE, ne = st.back();
        ds.resize((size_t) ne);
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), prng);
        std::vector<unsigned long long> ptrs((size_t) ng);
        for (int gi = 0; gi < ng; ++gi) {
            ptrs[(size_t) gi] = (unsigned long long) (dblobs + stride * (size_t) order[(size_t) gi]);
        }
        ck(cudaMemcpy(dptr, ptrs.data(), (size_t) ng * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(dstart, st.data(), (size_t) st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(dn, &ng, 4, cudaMemcpyHostToDevice), "ng");
        ck(cudaMemcpy(ddst, ds.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(dtok, tk.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "tok");
        ck(cudaMemset(gout, 0, (size_t) ne * H * sizeof(float)), "out memset");
        bk::native_expert_load();
        run_gpu_grouped(LM, LIMIT, dptr, dstart, dn, ddst, dtok, ng, ne, (const block_q8_1*) xq, scr, gout, nullptr, 0);
        std::vector<float> got = down(gout, (size_t) ne * H);
        const size_t fa_t = ((size_t) ne * F * 4 + 255) & ~(size_t) 255;
        std::vector<float> gate_m = down((const float*) scr, (size_t) ne * F);
        std::vector<float> up_m = down((const float*) ((uint8_t*) scr + fa_t), (size_t) ne * F);
        for (int j = 0; j < ne; ++j) {
            const int e = entry_exp[(size_t) j], t = tk[(size_t) j];
            const size_t row = (size_t) ds[(size_t) j] * H;
            Metrics mt = measure(got.data() + row, ref[(size_t) e][(size_t) t].data(), H, TOL_ABS, TOL_REL);
            gpu_ref.max_abs = std::max(gpu_ref.max_abs, mt.max_abs);
            gpu_ref.max_ref = std::max(gpu_ref.max_ref, mt.max_ref);
            gpu_ref.bad += mt.bad;
            gpu_ref.finite &= mt.finite;
            gpu_ref.n += mt.n;
            if (T == 8)
                std::copy(got.data() + row, got.data() + row + H, decode_cache[(size_t) e].data() + (size_t) t * H);
        }
        gpu_ref.max_rel = gpu_ref.max_abs / std::max(gpu_ref.max_ref, 1e-30);

        // Every entry alone (one-entry group, dst 0) bitwise same as its row in the batch window.
        if (T >= 2) {
            size_t wdiff = 0;
            for (int j = 0; j < ne; ++j) {
                const int32_t one_st[2] = {0, 1}, one_ng = 1, one_dst = 0, one_tok = tk[(size_t) j];
                const int gi_found = (int) (std::find(order.begin(), order.end(), entry_exp[(size_t) j]) - order.begin());
                const unsigned long long p = ptrs[(size_t) gi_found];
                ck(cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice), "one ptr");
                ck(cudaMemcpy(dstart, one_st, 8, cudaMemcpyHostToDevice), "one start");
                ck(cudaMemcpy(dn, &one_ng, 4, cudaMemcpyHostToDevice), "one ng");
                ck(cudaMemcpy(ddst, &one_dst, 4, cudaMemcpyHostToDevice), "one dst");
                ck(cudaMemcpy(dtok, &one_tok, 4, cudaMemcpyHostToDevice), "one tok");
                ck(cudaMemset(gout, 0, (size_t) H * sizeof(float)), "one out memset");
                run_gpu_grouped(LM, LIMIT, dptr, dstart, dn, ddst, dtok, one_ng, 1, (const block_q8_1*) xq, scr, gout, nullptr, 0);
                std::vector<float> one = down(gout, (size_t) H);
                const size_t row = (size_t) ds[(size_t) j] * H;
                for (int r = 0; r < H; ++r)
                    wdiff += std::memcmp(&one[(size_t) r], &got[(size_t) (row + r)], 4) != 0;
            }
            if (wdiff) bitwise_width_diff = true;
        }

        // Group stride independence: grid_groups = 2 versus the one-row-per-group launch.
        if (T == 4 || T == 8) {
            ck(cudaMemcpy(dptr, ptrs.data(), (size_t) ng * 8, cudaMemcpyHostToDevice), "stride ptr");
            ck(cudaMemcpy(dstart, st.data(), (size_t) st.size() * 4, cudaMemcpyHostToDevice), "stride start");
            ck(cudaMemcpy(dn, &ng, 4, cudaMemcpyHostToDevice), "stride ng");
            ck(cudaMemcpy(ddst, ds.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "stride dst");
            ck(cudaMemcpy(dtok, tk.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "stride tok");
            ck(cudaMemset(gout, 0, (size_t) ne * H * sizeof(float)), "out memset stride");
            run_gpu_grouped(LM, LIMIT, dptr, dstart, dn, ddst, dtok, ng, ne, (const block_q8_1*) xq, scr, gout, nullptr, 2);
            std::vector<float> stg = down(gout, (size_t) ne * H);
            size_t diff = 0;
            for (int j = 0; j < ne; ++j) {
                const size_t row = (size_t) ds[(size_t) j] * H;
                for (int r = 0; r < H; ++r)
                    diff += std::memcmp(&stg[(size_t) (row + r)], &got[(size_t) (row + r)], 4) != 0;
            }
            ++grid_groups_checks;
            if (diff) grid_groups_diff = true;
        }

        // Compare gate/up raw rows bitwise with the uniform same-type kernels (existing fast paths).
        const bk::NativeExpertLayout LA = bk::native_expert_layout(tr.gate, tr.down, H, F, 0.f);
        const bk::NativeExpertLayout LB = bk::native_expert_layout(tr.up, tr.down, H, F, 0.f);
        std::vector<std::vector<uint8_t>> ugb((size_t) NE), ub((size_t) NE);
        for (int e = 0; e < NE; ++e) {
            ugb[(size_t) e] = uniform_gate_blob(LM, LA, blobs[(size_t) e]);
            ub[(size_t) e] = uniform_up_blob(LM, LB, blobs[(size_t) e]);
        }
        uint8_t* dua = dalloc<uint8_t>((size_t) LA.bytes * NE);
        uint8_t* dub = dalloc<uint8_t>((size_t) LB.bytes * NE);
        for (int e = 0; e < NE; ++e) {
            ck(cudaMemcpy(dua + LA.bytes * (size_t) e, ugb[(size_t) e].data(), LA.bytes, cudaMemcpyHostToDevice), "uni gate");
            ck(cudaMemcpy(dub + LB.bytes * (size_t) e, ub[(size_t) e].data(), LB.bytes, cudaMemcpyHostToDevice), "uni up");
        }
        {
            std::vector<unsigned long long> ptrsA((size_t) ng);
            for (int gi = 0; gi < ng; ++gi) ptrsA[(size_t) gi] = (unsigned long long) (dua + LA.bytes * (size_t) order[(size_t) gi]);
            ck(cudaMemcpy(dptr, ptrsA.data(), (size_t) ng * 8, cudaMemcpyHostToDevice), "uni gate ptr");
            ck(cudaMemcpy(dstart, st.data(), (size_t) st.size() * 4, cudaMemcpyHostToDevice), "uni gate start");
            ck(cudaMemcpy(dn, &ng, 4, cudaMemcpyHostToDevice), "uni gate ng");
            ck(cudaMemcpy(ddst, ds.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "uni gate dst");
            ck(cudaMemcpy(dtok, tk.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "uni gate tok");
            ck(cudaMemset(gout, 0, (size_t) ne * H * sizeof(float)), "uni gate out");
            run_gpu_grouped(LA, LIMIT, dptr, dstart, dn, ddst, dtok, ng, ne, (const block_q8_1*) xq, scr, gout, nullptr, 0);
            std::vector<float> gate_a = down((const float*) scr, (size_t) ne * F);
            ++uniform_checks;
            if (std::memcmp(gate_m.data(), gate_a.data(), gate_m.size() * 4) != 0) uniform_half_diff = true;
        }
        {
            std::vector<unsigned long long> ptrsB((size_t) ng);
            for (int gi = 0; gi < ng; ++gi) ptrsB[(size_t) gi] = (unsigned long long) (dub + LB.bytes * (size_t) order[(size_t) gi]);
            ck(cudaMemcpy(dptr, ptrsB.data(), (size_t) ng * 8, cudaMemcpyHostToDevice), "uni up ptr");
            ck(cudaMemcpy(dstart, st.data(), (size_t) st.size() * 4, cudaMemcpyHostToDevice), "uni up start");
            ck(cudaMemcpy(dn, &ng, 4, cudaMemcpyHostToDevice), "uni up ng");
            ck(cudaMemcpy(ddst, ds.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "uni up dst");
            ck(cudaMemcpy(dtok, tk.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "uni up tok");
            ck(cudaMemset(gout, 0, (size_t) ne * H * sizeof(float)), "uni up out");
            run_gpu_grouped(LB, LIMIT, dptr, dstart, dn, ddst, dtok, ng, ne, (const block_q8_1*) xq, scr, gout, nullptr, 0);
            std::vector<float> uniform_up = down((const float*) ((uint8_t*) scr + fa_t), (size_t) ne * F);
            ++uniform_checks;
            if (std::memcmp(up_m.data(), uniform_up.data(), up_m.size() * 4) != 0) uniform_half_diff = true;
        }
        if (T == 1) std::printf("  GPU T=%d gate/up rows bitwise against uniform same-type kernels: %s\n",
                               T, uniform_half_diff ? "FAIL" : "ok");
        cudaFree(dua); cudaFree(dub);
    }
    check(!bitwise_width_diff, "GPU: every entry alone (T=2,4,8) bitwise equals its window row");
    check(grid_groups_checks == 2 && !grid_groups_diff, "GPU: grid_groups stride launch bitwise equals per-group launch");
    check(uniform_checks == 8 && !uniform_half_diff,
          "GPU: mixed gate rows bitwise equal uniform gate-type rows, up rows equal uniform up-type rows (8 windows)");

    // CPU vs GPU decode (T=8 batch, same expert/token).
    if (cpu_fmt_ok) {
        for (int e = 0; e < NE; ++e)
            for (int t = 0; t < G; ++t) {
                Metrics mt = measure(cpu_cache[(size_t) e].data() + (size_t) t * H,
                                    decode_cache[(size_t) e].data() + (size_t) t * H, H, TOL_ABS, TOL_REL);
                cpu_gpu.max_abs = std::max(cpu_gpu.max_abs, mt.max_abs);
                cpu_gpu.max_ref = std::max(cpu_gpu.max_ref, mt.max_ref);
                cpu_gpu.bad += mt.bad;
                cpu_gpu.finite &= mt.finite;
                cpu_gpu.n += mt.n;
            }
        cpu_gpu.max_rel = cpu_gpu.max_abs / std::max(cpu_gpu.max_ref, 1e-30);
    }

    // Prompt MMQ pipeline mirroring session_moe_prompt.cpp's mixed path: gate product with gate activation
    // layout, requantize activations for up's layout, separate up product, clamped SwiGLU+zq8 for down, down product.
    Metrics mmq_ref, mmq_decode, mmq_split_ref, mmq_split_full;
    const int counts[NE] = {5, 3, 2};
    const int Rtot = counts[0] + counts[1] + counts[2];
    if (!mmq::built() || !mmq::fits(tr.gate, F) || !mmq::fits(tr.up, F) || !mmq::fits(tr.down, H)) {
        check(false, "MMQ fits gate/up F rows and down H rows for this triple");
    } else {
        int32_t bounds[NE + 1] = {0, counts[0], counts[0] + counts[1], Rtot};
        std::vector<int32_t> tok((size_t) Rtot);
        int pos = 0;
        const int tokchoices[NE][5] = {{0, 1, 2, 3, 4}, {5, 6, 7, 0, 0}, {0, 2, 4, 6, 7}};
        for (int e = 0; e < NE; ++e)
            for (int c = 0; c < counts[e]; ++c) tok[(size_t) pos++] = tokchoices[e][c];
        // entries grouped by expert: expert e owns rows bounds[e]..bounds[e+1]-1 with token tok[row]
        int32_t* d_bounds = dalloc<int32_t>((size_t) NE + 1);
        int32_t* d_tok = dalloc<int32_t>((size_t) Rtot);
        int32_t* d_ids = dalloc<int32_t>((size_t) Rtot);
        ck(cudaMemcpy(d_bounds, bounds, (size_t) (NE + 1) * 4, cudaMemcpyHostToDevice), "mmq bounds");
        ck(cudaMemcpy(d_tok, tok.data(), (size_t) Rtot * 4, cudaMemcpyHostToDevice), "mmq tok");
        mmq::iota(d_ids, Rtot, nullptr);
        ck(cudaStreamSynchronize(nullptr), "mmq iota");
        void* xq1 = nullptr, *xq2 = nullptr;
        cudaMalloc(&xq1, mmq::q8_bytes(Rtot, H) + 128);
        cudaMalloc(&xq2, mmq::q8_bytes(Rtot, F) + 128);
        float* gu = dalloc<float>((size_t) Rtot * 2 * F);
        float* mmqout = dalloc<float>((size_t) Rtot * H);
        mmq::load(tr.gate, F);
        mmq::load(tr.up, F);
        mmq::load(tr.down, H);
        mmq::Context ctx;
        mmq::Product p;
        p.w = dblobs;
        p.type = tr.gate;
        p.w_rows = F;
        p.w_cols = H;
        p.expert_bytes = stride;
        p.n = NE;
        p.xq = xq1;
        p.bounds = d_bounds;
        p.ids = d_ids;
        p.total_rows = Rtot;
        p.max_rows = 5;
        p.dst = gu;
        p.ld_dst = F;
        mmq::quantize(dx, d_tok, xq1, tr.gate, H, H, Rtot, nullptr);
        ctx.run(p, nullptr);
        const auto gate_activation = mmq_activation(xq1, tr.gate, Rtot, H);
        // up activation layout differs: requantize for tr.up, as session_moe_prompt does
        mmq::quantize(dx, d_tok, xq1, tr.up, H, H, Rtot, nullptr);
        mmq::Product u = p;
        u.w = dblobs + LM.up_off;
        u.type = tr.up;
        u.dst = gu + (size_t) Rtot * F;
        u.ld_dst = F;
        ctx.run(u, nullptr);
        const auto up_activation = mmq_activation(xq1, tr.up, Rtot, H);
        mmq::swiglu_clamped_quantize(gu, gu + (size_t) Rtot * F, xq2, tr.down, Rtot, F, LIMIT, nullptr, nullptr, true);
        mmq::Product d = p;
        d.w = dblobs + LM.down_off;
        d.type = tr.down;
        d.w_rows = H;
        d.w_cols = F;
        d.xq = xq2;
        d.dst = mmqout;
        d.ld_dst = H;
        ctx.run(d, nullptr);
        ck(cudaStreamSynchronize(nullptr), "mmq full");
        std::vector<float> mo = down(mmqout, (size_t) Rtot * H);
        std::vector<float> full_gate = down(gu, (size_t) Rtot * F);
        std::vector<float> full_up = down(gu + (size_t) Rtot * F, (size_t) Rtot * F);
        const auto hidden_activation = mmq_activation(xq2, tr.down, Rtot, F);
        std::vector<std::vector<float>> gates, ups, downs;
        for (const auto& w : ew) { gates.push_back(w.wg); ups.push_back(w.wu); downs.push_back(w.wd); }
        projection_reference("gate", full_gate, gates, gate_activation, bounds, H, F, tr.gate, blobs, 0);
        projection_reference("up", full_up, ups, up_activation, bounds, H, F, tr.up, blobs, LM.up_off);
        projection_reference("down", mo, downs, hidden_activation, bounds, F, H, tr.down, blobs, LM.down_off);
        bool swiglu_ok = true;
        for (int r = 0; r < Rtot; ++r) for (int c = 0; c < F; c += 32) {
            double vals[32], peak = 0;
            for (int j = 0; j < 32; ++j) {
                const size_t at = (size_t) r * F + c + j;
                const double g = std::min(double(full_gate[at]), double(LIMIT));
                const double up_value = std::clamp(double(full_up[at]), -double(LIMIT), double(LIMIT));
                vals[j] = g / (1 + std::exp(-g)) * up_value;
                peak = std::max(peak, std::fabs(vals[j]));
            }
            // Half a q8 step, plus fp16 scale rounding for DS4 and floating arithmetic.
            const double bound = peak / 254 + peak * (tr.down == 13 ? 0.0005 : 1e-6) + 2e-6;
            for (int j = 0; j < 32; ++j)
                swiglu_ok &= std::fabs(hidden_activation.values[(size_t) r * F + c + j] - vals[j]) <= bound;
        }
        check(swiglu_ok, "clamped SwiGLU vs independent double reference within q8 rounding bound");
        int e_of_row[MAXT * 3] = {};
        for (int e = 0; e < NE; ++e)
            for (int r = bounds[e]; r < bounds[e + 1]; ++r) e_of_row[r] = e;
        for (int r = 0; r < Rtot; ++r) {
            const int e = e_of_row[r], t = tok[(size_t) r];
            Metrics mt = measure(mo.data() + (size_t) r * H, ref[(size_t) e][(size_t) t].data(), H, TOL_ABS, TOL_REL);
            mmq_ref.max_abs = std::max(mmq_ref.max_abs, mt.max_abs);
            mmq_ref.max_ref = std::max(mmq_ref.max_ref, mt.max_ref);
            mmq_ref.bad += mt.bad;
            mmq_ref.finite &= mt.finite;
            mmq_ref.n += mt.n;
            Metrics md = measure(mo.data() + (size_t) r * H, decode_cache[(size_t) e].data() + (size_t) t * H,
                                H, TOL_ABS, TOL_REL);
            mmq_decode.max_abs = std::max(mmq_decode.max_abs, md.max_abs);
            mmq_decode.max_ref = std::max(mmq_decode.max_ref, md.max_ref);
            mmq_decode.bad += md.bad;
            mmq_decode.finite &= md.finite;
            mmq_decode.n += md.n;
        }
        mmq_ref.max_rel = mmq_ref.max_abs / std::max(mmq_ref.max_ref, 1e-30);
        mmq_decode.max_rel = mmq_decode.max_abs / std::max(mmq_decode.max_ref, 1e-30);

        // Split/batch consistency: each expert's rows through its own MMQ product vs its rows in the full batch.
        float* gu_s = dalloc<float>((size_t) 5 * 2 * F);
        float* out_s = dalloc<float>((size_t) 5 * H);
        void* xq1_s = nullptr, *xq2_s = nullptr;
        cudaMalloc(&xq1_s, mmq::q8_bytes(5, H) + 128);
        cudaMalloc(&xq2_s, mmq::q8_bytes(5, F) + 128);
        int32_t* d_b_s = dalloc<int32_t>(2);
        int32_t* d_tok_s = dalloc<int32_t>(5);
        int32_t* d_ids_s = dalloc<int32_t>(5);
        for (int e = 0; e < NE; ++e) {
            const int c = counts[e];
            const int32_t sb[2] = {0, c};
            std::vector<int32_t> ts((size_t) c);
            for (int j = 0; j < c; ++j) ts[(size_t) j] = tok[(size_t) (bounds[e] + j)];
            ck(cudaMemcpy(d_b_s, sb, 8, cudaMemcpyHostToDevice), "split bounds");
            ck(cudaMemcpy(d_tok_s, ts.data(), (size_t) c * 4, cudaMemcpyHostToDevice), "split tok");
            mmq::iota(d_ids_s, c, nullptr);
            const uint8_t* slot = dblobs + stride * (size_t) e;
            mmq::Product ps;
            ps.w = slot;
            ps.type = tr.gate;
            ps.w_rows = F;
            ps.w_cols = H;
            ps.expert_bytes = stride;
            ps.n = 1;
            ps.xq = xq1_s;
            ps.bounds = d_b_s;
            ps.ids = d_ids_s;
            ps.total_rows = c;
            ps.max_rows = c;
            ps.dst = gu_s;
            ps.ld_dst = F;
            mmq::quantize(dx, d_tok_s, xq1_s, tr.gate, H, H, c, nullptr);
            ctx.run(ps, nullptr);
            mmq::quantize(dx, d_tok_s, xq1_s, tr.up, H, H, c, nullptr);
            mmq::Product us = ps;
            us.w = slot + LM.up_off;
            us.type = tr.up;
            us.dst = gu_s + (size_t) c * F;
            ctx.run(us, nullptr);
            mmq::swiglu_clamped_quantize(gu_s, gu_s + (size_t) c * F, xq2_s, tr.down, c, F, LIMIT, nullptr, nullptr, true);
            mmq::Product ds = ps;
            ds.w = slot + LM.down_off;
            ds.type = tr.down;
            ds.w_rows = H;
            ds.w_cols = F;
            ds.xq = xq2_s;
            ds.dst = out_s;
            ds.ld_dst = H;
            ctx.run(ds, nullptr);
            ck(cudaStreamSynchronize(nullptr), "mmq split");
            std::vector<float> so = down(out_s, (size_t) c * H);
            std::vector<float> gs = down(gu_s, (size_t) c * F);
            std::vector<float> usv = down(gu_s + (size_t) c * F, (size_t) c * F);
            double gdiff = 0.0, udiff = 0.0; size_t gbad = 0, ubad = 0;
            for (int j = 0; j < c; ++j) {
                const size_t fr = (size_t) (bounds[e] + j) * F;
                for (int k = 0; k < F; ++k) {
                    gdiff = std::max(gdiff, std::fabs((double)gs[(size_t)j * F + k] - (double)full_gate[fr + k]));
                    udiff = std::max(udiff, std::fabs((double)usv[(size_t)j * F + k] - (double)full_up[fr + k]));
                    if (std::memcmp(&gs[(size_t)j * F + k], &full_gate[fr + k], 4) != 0) ++gbad;
                    if (std::memcmp(&usv[(size_t)j * F + k], &full_up[fr + k], 4) != 0) ++ubad;
                }
            }
            for (int j = 0; j < c; ++j) {
                const int r = bounds[e] + j;
                Metrics msr = measure(so.data() + (size_t) j * H, ref[(size_t) e][(size_t) ts[(size_t) j]].data(),
                                      H, TOL_ABS, TOL_REL);
                mmq_split_ref.max_abs = std::max(mmq_split_ref.max_abs, msr.max_abs);
                mmq_split_ref.max_ref = std::max(mmq_split_ref.max_ref, msr.max_ref);
                mmq_split_ref.bad += msr.bad;
                mmq_split_ref.finite &= msr.finite;
                mmq_split_ref.n += msr.n;
                Metrics msf = measure(so.data() + (size_t) j * H, mo.data() + (size_t) r * H, H, TOL_ABS, TOL_REL);
                mmq_split_full.max_abs = std::max(mmq_split_full.max_abs, msf.max_abs);
                mmq_split_full.max_ref = std::max(mmq_split_full.max_ref, msf.max_ref);
                mmq_split_full.bad += msf.bad;
                mmq_split_full.finite &= msf.finite;
                mmq_split_full.n += msf.n;
            }
        }
        mmq_split_ref.max_rel = mmq_split_ref.max_abs / std::max(mmq_split_ref.max_ref, 1e-30);
        mmq_split_full.max_rel = mmq_split_full.max_abs / std::max(mmq_split_full.max_ref, 1e-30);
        cudaFree(gu_s); cudaFree(out_s); cudaFree(xq1_s); cudaFree(xq2_s); cudaFree(d_b_s);
        cudaFree(d_tok_s); cudaFree(d_ids_s);
        cudaFree(xq1); cudaFree(xq2); cudaFree(gu); cudaFree(mmqout);
        cudaFree(d_bounds); cudaFree(d_tok); cudaFree(d_ids);
    }

        std::printf("  GPU decode vs clamped ref (T=1,2,4,8): max_abs %.3e max_rel %.3e bad %zu of %zu  %s\n",
                gpu_ref.max_abs, gpu_ref.max_rel, gpu_ref.bad, gpu_ref.n, metric_ok(gpu_ref) ? "ok" : "FAIL");
    check(metric_ok(gpu_ref), "GPU grouped mixed decode parity vs independent clamped ref");
    if (cpu_fmt_ok) {
        std::printf("  CPU tier vs clamped ref (8 tokens): max_abs %.3e max_rel %.3e bad %zu of %zu  %s\n",
                    cpu_ref.max_abs, cpu_ref.max_rel, cpu_ref.bad, cpu_ref.n, metric_ok(cpu_ref) ? "ok" : "FAIL");
        check(metric_ok(cpu_ref), "CPU mixed native rows/down parity vs independent clamped ref");
        std::printf("  CPU vs GPU decode (8 tokens): max_abs %.3e max_rel %.3e bad %zu of %zu  %s\n",
                    cpu_gpu.max_abs, cpu_gpu.max_rel, cpu_gpu.bad, cpu_gpu.n, metric_ok(cpu_gpu) ? "ok" : "FAIL");
        check(metric_ok(cpu_gpu), "CPU tier output vs GPU decode parity");
    }
    if (mmq_ref.n) {
        const bool regression = tidx < (int) (sizeof(kTriples) / sizeof(kTriples[0]));
        std::printf("  MMQ prompt chain vs clamped ref: max_abs %.3e max_rel %.3e bad %zu of %zu  %s\n",
                    mmq_ref.max_abs, mmq_ref.max_rel, mmq_ref.bad, mmq_ref.n, metric_ok(mmq_ref) ? "ok" : regression ? "FAIL" : "diagnostic");
        if (regression) check(metric_ok(mmq_ref), "split prompt MMQ mixed gate/up chain parity vs independent clamped ref");
        std::printf("  MMQ prompt vs GPU decode: max_abs %.3e max_rel %.3e bad %zu of %zu  %s\n",
                    mmq_decode.max_abs, mmq_decode.max_rel, mmq_decode.bad, mmq_decode.n, metric_ok(mmq_decode) ? "ok" : regression ? "FAIL" : "diagnostic");
        if (regression) check(metric_ok(mmq_decode), "MMQ prompt chain parity vs GPU decode output");
        std::printf("  MMQ split-by-expert vs ref: max_abs %.3e max_rel %.3e bad %zu of %zu  %s; vs full batch: "
                    "max_abs %.3e max_rel %.3e bad %zu of %zu  %s\n",
                    mmq_split_ref.max_abs, mmq_split_ref.max_rel, mmq_split_ref.bad, mmq_split_ref.n,
                    metric_ok(mmq_split_ref) ? "ok" : regression ? "FAIL" : "diagnostic",
                    mmq_split_full.max_abs, mmq_split_full.max_rel, mmq_split_full.bad, mmq_split_full.n,
                    metric_ok(mmq_split_full) ? "ok" : "FAIL");
        check((!regression || metric_ok(mmq_split_ref)) && metric_ok(mmq_split_full),
              "MMQ split batches parity vs ref and full batch");
    }
    cudaFree(dblobs); cudaFree(dx); cudaFree(xq); cudaFree(scr); cudaFree(gout);
    cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // RED/GREEN tracer: admission first, then the actual kernels.
    bool admit = true;
    for (const Triple& tr : kTriples) {
        const bool ok = bk::native_expert_supported(tr.gate, tr.down, H, F, tr.up);
        std::printf("admission %s (gate %d up %d down %d): %s\n", tr.label, tr.gate, tr.up, tr.down,
                    ok ? "supported" : "MISSING");
        admit &= ok;
    }
    const bool uniform23 = bk::native_expert_supported(23, 23, H, F);
    check(uniform23, "uniform 23/23/23 admission unchanged");
    check(bk::native_expert_supported(22, 42, 2560, 640, 16), "legacy fused GU_MIX 22/16 admission unchanged");
    if (!admit) {
        return 1;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        return 77;
    }
    std::vector<Triple> cases(std::begin(kTriples), std::end(kTriples));
    // Independent expected side formats, including pairs absent from the checkpoint regressions.
    for (int gate : {16, 21, 22, 23, 13, 14}) for (int up : {16, 21, 22, 23, 13, 14}) {
        if (gate == up) continue;
        const bool covered = std::any_of(cases.begin(), cases.end(), [&](const Triple& t) {
            return t.gate == gate && t.up == up && t.down == 23;
        });
        if (!covered) cases.push_back({gate, up, 23, "synthetic side-codec pair"});
    }
    for (int i = 0; i < (int) cases.size(); ++i) {
        std::printf("\ncase %d: gate=%d up=%d down=%d\n", i, cases[i].gate, cases[i].up, cases[i].down);
        test_triple(cases[i], i);
    }
    return g_fail ? 1 : 0;
}
