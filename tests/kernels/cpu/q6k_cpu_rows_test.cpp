// tests/kernels/cpu/q6k_cpu_rows_test.cpp - bitwise parity for multi-token AVX2 Q6_K expert rows
// against ggml_vec_dot_q6_K_q8_K (on both AVX2 and AVX-512 builds) across all SwiGLU modes and token counts.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

// Pack valid random + edge Q6_K blocks (ql[128], qh[64], scales[16], fp16 d = 210 bytes per 256 values).
void fill_q6k_rows(std::vector<uint8_t>& buf, int n, int rows, uint32_t seed, bool edge_cases) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q6_K, n);
    buf.resize(row_bytes * (size_t) rows);
    std::mt19937 rng(seed);
    const int nb = n / (int) ggml_blck_size(GGML_TYPE_Q6_K);
    const size_t blk_bytes = ggml_type_size(GGML_TYPE_Q6_K);
    // Reasonable non-NaN/non-Inf FP16 scales including negative, tiny, and zero.
    static const uint16_t kEdgeD[] = {0x0000, 0x2c00, 0x3400, 0x3800, 0xb400, 0xb800, 0x2000, 0xa000};
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = buf.data() + (size_t) r * row_bytes;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + (size_t) b * blk_bytes;
            for (int i = 0; i < 128; ++i) {
                blk[i] = edge_cases && ((r + b) % 3 == 0) ? (uint8_t) ((i & 1) ? 0xFF : 0x00) : (uint8_t) rng();
            }
            for (int i = 0; i < 64; ++i) {
                blk[128 + i] = edge_cases && ((r + b) % 3 == 0) ? (uint8_t) ((i & 1) ? 0xFF : 0x00) : (uint8_t) rng();
            }
            for (int i = 0; i < 16; ++i) {
                if (edge_cases && (b & 1)) {
                    blk[192 + i] = (uint8_t) ((i & 1) ? 0x80 : 0x7F);   // -128 / +127 signed scales
                } else {
                    blk[192 + i] = (uint8_t) (int8_t) ((int) (rng() % 65) - 32);
                }
            }
            uint16_t d = edge_cases ? kEdgeD[(r * nb + b) % (sizeof(kEdgeD) / sizeof(kEdgeD[0]))]
                                    : kEdgeD[1 + (rng() % 6)];
            std::memcpy(blk + 208, &d, 2);
        }
    }
}

int check_shape(int n, int rows, int r0, int r1, bool gate, const cpu::SwiGlu& glu, const char* glu_name,
                bool edge_cases, bool use_avx512_ref) {
    constexpr int kMaxT = 11;   // covers 1..8 template specializations + > MAXT(8) chunking
    const size_t stride = ggml_row_size(GGML_TYPE_Q6_K, n);
    const size_t up_off = stride * (size_t) rows;

    std::vector<uint8_t> weights;
    fill_q6k_rows(weights, n, rows * (gate ? 2 : 1), (uint32_t) (1337 + n + rows * 17 + (gate ? 1 : 0)), edge_cases);

    const auto traits = use_avx512_ref ? ggml_get_type_traits_cpu_avx512 : ggml_get_type_traits_cpu_avx2;
    const auto* q8_traits = traits(GGML_TYPE_Q8_K);
    const auto* q6_traits = traits(GGML_TYPE_Q6_K);

    std::mt19937 rng((uint32_t) (9001 + n + rows));
    std::normal_distribution<float> nd(0.f, 0.35f);
    std::vector<std::vector<uint8_t>> packed(kMaxT, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, n)));
    std::vector<float> x(n);
    for (int t = 0; t < kMaxT; ++t) {
        for (float& v : x) v = (edge_cases && t == 0) ? 0.f : nd(rng);
        q8_traits->from_float(x.data(), packed[t].data(), n);
    }

    // Reference: single-token ggml_vec_dot_q6_K_q8_K + cpu::swiglu.
    std::vector<std::vector<float>> ref(kMaxT, std::vector<float>(rows, -123.456f));
    for (int t = 0; t < kMaxT; ++t) {
        for (int r = r0; r < r1; ++r) {
            float g = 0.f;
            q6_traits->vec_dot(n, &g, 0, weights.data() + (size_t) r * stride, 0, packed[t].data(), 0, 1);
            if (gate) {
                float u = 0.f;
                q6_traits->vec_dot(n, &u, 0, weights.data() + up_off + (size_t) r * stride, 0, packed[t].data(), 0, 1);
                ref[t][r] = cpu::swiglu(glu, g, u);
            } else {
                ref[t][r] = g;
            }
        }
    }

    int bad = 0;
    const int nts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 11};
    for (int nt : nts) {
        const void* act[kMaxT];
        float* out[kMaxT];
        std::vector<std::vector<float>> got(nt, std::vector<float>(rows, -123.456f));
        for (int t = 0; t < nt; ++t) {
            act[t] = packed[t].data();
            out[t] = got[t].data();
        }
        if (gate) {
            cpu::q6k_256_gu_rows(weights.data(), stride, up_off, n, glu, act, nt, out, r0, r1);
        } else {
            cpu::q6k_256_down_rows(weights.data(), stride, n, act, nt, out, r0, r1);
        }
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < rows; ++r) {
                if (std::memcmp(&got[t][r], &ref[t][r], sizeof(float)) != 0) {
                    if (bad < 5) {
                        std::fprintf(stderr,
                                     "FAIL %s %s ref=%s n=%d rows=%d [%d,%d) nt=%d t=%d r=%d got=%.9g ref=%.9g\n",
                                     gate ? "gu" : "down", glu_name, use_avx512_ref ? "avx512" : "avx2",
                                     n, rows, r0, r1, nt, t, r, got[t][r], ref[t][r]);
                    }
                    ++bad;
                }
            }
        }
    }
    return bad;
}

int check_native_dispatch() {
    cpu::NativeFmt f{};
    std::string err;
    const int n_embd = 1536, n_ff = 1536;
    if (!cpu::native_fmt(GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, n_embd, n_ff, f, err)) {
        std::fprintf(stderr, "FAIL native_fmt(Q6_K): %s\n", err.c_str());
        return 1;
    }
    f.swiglu_limit = 10.f;

    std::vector<uint8_t> blob(f.bytes);
    {
        std::vector<uint8_t> gu_w, d_w;
        fill_q6k_rows(gu_w, n_embd, n_ff * 2, 777, false);
        fill_q6k_rows(d_w, n_ff, n_embd, 888, false);
        std::memcpy(blob.data(), gu_w.data(), gu_w.size());
        std::memcpy(blob.data() + f.down_off, d_w.data(), d_w.size());
    }

    constexpr int T = 6;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<std::vector<uint8_t>> act_buf(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, n_embd)));
    std::vector<float> x(n_embd);
    for (int t = 0; t < T; ++t) {
        for (float& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), act_buf[t].data());
    }

    // Compare nt=6 dispatch against 6 individual nt=1 calls (token-count independence).
    std::vector<std::vector<float>> ff_multi(T, std::vector<float>(n_ff, 0.f));
    std::vector<std::vector<float>> ff_single(T, std::vector<float>(n_ff, 0.f));
    const void* act_ptrs[T];
    float* ff_ptrs[T];
    for (int t = 0; t < T; ++t) {
        act_ptrs[t] = act_buf[t].data();
        ff_ptrs[t] = ff_multi[t].data();
    }
    cpu::native_gu_rows(f, blob.data(), act_ptrs, T, ff_ptrs, 0, n_ff);
    for (int t = 0; t < T; ++t) {
        const void* a1 = act_buf[t].data();
        float* f1 = ff_single[t].data();
        cpu::native_gu_rows(f, blob.data(), &a1, 1, &f1, 0, n_ff);
    }

    std::vector<std::vector<uint8_t>> hq_buf(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, n_ff)));
    std::vector<std::vector<float>> out_multi(T, std::vector<float>(n_embd, 0.f));
    std::vector<std::vector<float>> out_single(T, std::vector<float>(n_embd, 0.f));
    const void* hq_ptrs[T];
    float* out_ptrs[T];
    for (int t = 0; t < T; ++t) {
        cpu::native_quant_h(f, ff_multi[t].data(), hq_buf[t].data());
        hq_ptrs[t] = hq_buf[t].data();
        out_ptrs[t] = out_multi[t].data();
    }
    cpu::native_down_rows(f, blob.data(), hq_ptrs, T, out_ptrs, 0, n_embd);
    for (int t = 0; t < T; ++t) {
        const void* h1 = hq_buf[t].data();
        float* o1 = out_single[t].data();
        cpu::native_down_rows(f, blob.data(), &h1, 1, &o1, 0, n_embd);
    }

    int bad = 0;
    for (int t = 0; t < T; ++t) {
        if (std::memcmp(ff_multi[t].data(), ff_single[t].data(), (size_t) n_ff * sizeof(float)) != 0) ++bad;
        if (std::memcmp(out_multi[t].data(), out_single[t].data(), (size_t) n_embd * sizeof(float)) != 0) ++bad;
    }
    if (bad) std::fprintf(stderr, "FAIL native_dispatch token-count independence: %d mismatched vectors\n", bad);
    return bad;
}

}  // namespace

int main() {
    if (!cpu::cpu_avx2_ok()) {
        std::fprintf(stderr, "q6k_cpu_rows_test: no AVX2 on this host, skipping\n");
        return 77;
    }

    int bad = 0;
    if (cpu::q6k_256_fits(0) || cpu::q6k_256_fits(-256) || cpu::q6k_256_fits(128) || cpu::q6k_256_fits(8448)) {
        std::fprintf(stderr, "FAIL q6k_256_fits rejected-size check\n");
        ++bad;
    }
    if (!cpu::q6k_256_fits(256) || !cpu::q6k_256_fits(1536) || !cpu::q6k_256_fits(8192)) {
        std::fprintf(stderr, "FAIL q6k_256_fits accepted-size check\n");
        ++bad;
    }

    const cpu::SwiGlu plain{};
    const cpu::SwiGlu limited{.limit = 0.5f};
    const cpu::SwiGlu hy4_limited{.limit = 10.f};
    const cpu::SwiGlu softcap{.gate_softcap = 1.5f, .up_softcap = 1.0f};
    const cpu::SwiGlu gelu{.gelu = true};

    const bool has_avx512 = cpu::cpu_avx512_ok();
    for (int ref_pass = 0; ref_pass < (has_avx512 ? 2 : 1); ++ref_pass) {
        const bool use_512 = (ref_pass == 1);
        bad += check_shape(256, 24, 0, 24, true, plain, "plain", false, use_512);
        bad += check_shape(256, 24, 3, 19, true, limited, "limit=0.5", true, use_512);
        bad += check_shape(1536, 32, 0, 32, true, hy4_limited, "limit=10", false, use_512);
        bad += check_shape(1536, 16, 2, 13, true, softcap, "softcap", false, use_512);
        bad += check_shape(1536, 16, 0, 16, true, gelu, "gelu", false, use_512);
        bad += check_shape(256, 24, 0, 24, false, plain, "down", true, use_512);
        bad += check_shape(1536, 32, 4, 28, false, plain, "down", false, use_512);
        bad += check_shape(8192, 8, 0, 8, false, plain, "down-8192", false, use_512);
        // Empty slice must leave untouched sentinel values intact.
        bad += check_shape(256, 8, 5, 5, true, plain, "empty-gu", false, use_512);
        bad += check_shape(256, 8, 5, 5, false, plain, "empty-down", false, use_512);
    }

    bad += check_native_dispatch();

    if (bad == 0) {
        std::printf("q6k_cpu_rows_test: PASS (avx2%s, bitwise exact)\n", has_avx512 ? "+avx512" : "");
        return 0;
    }
    std::fprintf(stderr, "q6k_cpu_rows_test: %d failures\n", bad);
    return 1;
}
