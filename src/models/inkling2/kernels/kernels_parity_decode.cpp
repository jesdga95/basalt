// src/models/inkling2/kernels/kernels_parity_decode.cpp - the kernels parity test's checks of the experts with
// their softcapped SwiGLU and weighted sum, the heat fold and the softcap, and the decode window's fused glue:
// the mix and norm, the controllers, the attention preparation and attention, the post-attention convolutions
// and the expert prefetch.
#include "kernels_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "../cpu_expert_drain.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;

namespace {

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// The block-residual mix of row r of `st` (each [rows][E]) scored by the query q[0..E).
std::vector<double> mix_ref(const std::vector<const std::vector<float>*>& st, const float* q, int r) {
    const size_t n = st.size();
    std::vector<double> inv(n), sc(n);
    double m = -1e300;
    for (size_t i = 0; i < n; ++i) {
        double ss = 0, d = 0;
        for (int c = 0; c < E; ++c) {
            const double x = (*st[i])[(size_t) r * E + c];
            ss += x * x;
            d += (double) q[c] * x;
        }
        inv[i] = 1.0 / std::sqrt(ss / E + 1e-6);
        sc[i] = d * inv[i] / std::sqrt((double) E);
        m = std::max(m, sc[i]);
    }
    double den = 0;
    for (double& v : sc) den += (v = std::exp(v - m));
    std::vector<double> out(E, 0.0);
    for (int c = 0; c < E; ++c)
        for (size_t i = 0; i < n; ++i) out[c] += sc[i] / den * (*st[i])[(size_t) r * E + c] * inv[i];
    return out;
}
std::vector<double> norm_ref(const std::vector<double>& x, const std::vector<float>& w, double eps = 1e-6) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / (double) x.size() + eps);
    std::vector<double> y(x.size());
    for (size_t c = 0; c < x.size(); ++c) y[c] = x[c] * inv * w[c];
    return y;
}

// The q8_1 blocks of `rows` rows of `width` against a CPU rounding of the kernel's own fp32 rows `x`: the int8 values and
// the scale exactly, the sum to its fp16 rounding.
// The experts' f16 activation rows (xh_pos layout) of `rows` rows of `width` against the f16 rounding of the kernel's
// own fp32 rows `x`, exactly.
void check_xh(const char* what, const void* dxh, const std::vector<float>& x, int rows, int width) {
    const std::vector<uint16_t> h = host(static_cast<const uint16_t*>(dxh), (size_t) rows * width);
    bool ok = true;
    for (int r = 0; r < rows && ok; ++r)
        for (int i = 0; i < width && ok; ++i) ok = h[(size_t) r * width + basalt::kernels::xt::xh_pos(i)] == f2h(x[(size_t) r * width + i]);
    std::printf("%-34s %s\n", what, ok ? "exact" : "FAIL");
    failures += !ok;
}

}  // namespace

namespace inkling2_kernels_parity_detail {

// ---- experts -----------------------------------------------------------------------------------------------------------

void test_experts() {
    const int H = E, FF = 1152, NE = 6, R = 3, K = 4;
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    bk::NativeExpertLayout L = bk::native_expert_layout(40, 40, H, FF);
    L.gate_softcap = 4.f;
    L.up_softcap = 25.f;
    std::vector<uint8_t> blobs((size_t) NE * L.bytes);
    std::vector<std::vector<float>> wg(NE), wu(NE), wd(NE);   // the dequantised weights
    for (int e = 0; e < NE; ++e) {
        uint8_t* b = blobs.data() + (size_t) e * L.bytes;
        auto put = [&](std::vector<float>& deq, int rows, int k, size_t row_bytes, uint8_t* dst, float s) {
            const std::vector<float> w = randn((size_t) rows * k, s);
            deq.resize((size_t) rows * k);
            for (int r = 0; r < rows; ++r) {
                tr->from_float_ref(&w[(size_t) r * k], dst + (size_t) r * row_bytes, k);
                tr->to_float(dst + (size_t) r * row_bytes, &deq[(size_t) r * k], k);
            }
        };
        put(wg[e], FF, H, L.gu_row, b, 0.05f);
        put(wu[e], FF, H, L.up_row, b + L.up_off, 0.05f);
        put(wd[e], H, FF, L.d_row, b + L.down_off, 0.05f);
        const float tail[4] = {1.f, 1.f, 1.f, 0.f};
        std::memcpy(b + L.bytes - 16, tail, 16);
    }
    std::vector<int32_t> ids = {0, 2, 5, 1, 2, 3, 4, 0, 5, 1, 0, 3};   // [R][K]
    const std::vector<float> w = randn((size_t) R * K, 0.5f, 1.f), x = randn((size_t) R * H, 1.0f);
    uint8_t* dblobs = dev(blobs);
    std::vector<unsigned long long> table(NE);
    for (int e = 0; e < NE; ++e) table[(size_t) e] = (unsigned long long) (dblobs + (size_t) e * L.bytes);
    unsigned long long* dtable = dev(table);
    int32_t *dids = dev(ids), *start = zeros<int32_t>(R * K + 2), *ng = zeros<int32_t>(4), *dst = zeros<int32_t>(R * K), *tok = zeros<int32_t>(R * K);
    unsigned long long* ptr = zeros<unsigned long long>(R * K);
    float *dw = dev(w), *dx = dev(x), *rows = zeros<float>((size_t) R * K * H), *y = zeros<float>((size_t) R * H);
    void* xq = zeros<uint8_t>(bk::native_q8_1_bytes(H, R));
    void* scr = zeros<uint8_t>(bk::native_expert_scratch_bytes(R * K, FF));
    cudaStream_t st;
    cudaStreamCreate(&st);
    basalt::kernels::moe_plan(dids, R, K, NE, dtable, ptr, start, ng, dst, tok, st);
    bk::native_quantize_q8_1(dx, xq, H, R, st);
    bk::native_expert_grouped(L, ptr, start, ng, dst, tok, NE, R * K, xq, scr, rows, st);
    moe_combine(rows, dw, R, K, y, st);
    cudaStreamSynchronize(st);
    const std::vector<float> got = host(y, (size_t) R * H);
    std::vector<double> ref(got.size(), 0.0);
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < K; ++s) {
            const int e = ids[(size_t) r * K + s];
            std::vector<double> h(FF);
            for (int f = 0; f < FF; ++f) {
                double g = 0, u = 0;
                for (int c = 0; c < H; ++c) {
                    g += (double) wg[e][(size_t) f * H + c] * x[(size_t) r * H + c];
                    u += (double) wu[e][(size_t) f * H + c] * x[(size_t) r * H + c];
                }
                h[f] = 4.0 * tanhd(g / 4.0) * sig(g) * 25.0 * tanhd(u / 25.0);
            }
            for (int c = 0; c < H; ++c) {
                double o = 0;
                for (int f = 0; f < FF; ++f) o += (double) wd[e][(size_t) c * FF + f] * h[f];
                ref[(size_t) r * H + c] += (double) w[(size_t) r * K + s] * o;
            }
        }
    report("experts (NVFP4, softcapped SwiGLU)", got, ref, 2e-2);   // q8_1 activations
    // the plan of row 1 alone gives that row's bits
    basalt::kernels::moe_plan(dids + K, 1, K, NE, dtable, ptr, start, ng, dst, tok, st);
    bk::native_quantize_q8_1(dx + H, xq, H, 1, st);
    bk::native_expert_grouped(L, ptr, start, ng, dst, tok, K, K, xq, scr, rows, st);
    float* y1 = zeros<float>(H);
    moe_combine(rows, dw + K, 1, K, y1, st);
    cudaStreamSynchronize(st);
    const std::vector<float> g1 = host(y1, H);
    same_bits("  a row alone", g1.data(), &got[H], (size_t) H * 4);
    // an expert off the card: its pairs are left out of the plan, the others planned as before
    std::vector<unsigned long long> off = table;
    off[2] = 0;
    unsigned long long* doff = dev(off);
    basalt::kernels::moe_plan(dids, R, K, NE, doff, ptr, start, ng, dst, tok, st);
    cudaStreamSynchronize(st);
    const int n_g = host(ng, 1)[0];
    const std::vector<int32_t> hs = host(start, (size_t) R * K + 2), hd = host(dst, (size_t) R * K);
    const std::vector<unsigned long long> hp = host(ptr, (size_t) R * K);
    int want = 0;
    for (int32_t e : ids) want += e != 2;
    bool plan_ok = n_g == NE - 1 && hs[(size_t) n_g] == want;
    for (int i = 0; plan_ok && i < want; ++i) plan_ok = ids[(size_t) hd[(size_t) i]] != 2;
    for (int gi = 0; plan_ok && gi < n_g; ++gi) plan_ok = hp[(size_t) gi] != 0 && hp[(size_t) gi] != table[2];
    std::printf("%-34s %s\n", "  an expert off the card", plan_ok ? "left out" : "FAIL");
    failures += !plan_ok;
    // the console's tally: two plans add each expert's pairs on the card to its entry, the expert off it stays at zero
    uint32_t* tally = zeros<uint32_t>(NE);
    basalt::kernels::moe_plan(dids, R, K, NE, doff, ptr, start, ng, dst, tok, st, tally);
    basalt::kernels::moe_plan(dids, R, K, NE, doff, ptr, start, ng, dst, tok, st, tally);
    cudaStreamSynchronize(st);
    const std::vector<uint32_t> ht = host(tally, NE);
    bool tally_ok = true;
    for (int e = 0; e < NE; ++e) {
        uint32_t n = 0;
        for (int32_t i : ids) n += i == e && e != 2 ? 2u : 0u;
        tally_ok = tally_ok && ht[(size_t) e] == n;
    }
    std::printf("%-34s %s\n", "  the experts' tally", tally_ok ? "counted" : "FAIL");
    failures += !tally_ok;
}

// heat_fold: the kept rows' lookups of every visit, against a host count; only the first `rows` rows of each visit count,
// whatever the row stride, and two folds add up
void test_heat_fold() {
    std::printf("heat_fold\n");
    constexpr int V = 48, R = kDecodeRows, K = 8, NE = 128, L = 24;
    std::uniform_int_distribution<int> pick_e(0, NE - 1), pick_l(0, L - 1);
    std::vector<int32_t> ids((size_t) V * R * K), layer(V);
    for (auto& e : ids) e = pick_e(rng);
    for (auto& l : layer) l = pick_l(rng);
    int32_t* di = dev(ids);
    int32_t* dl = dev(layer);
    bool ok = true;
    for (int rows = 1; rows <= R && ok; ++rows) {
        uint32_t* tally = zeros<uint32_t>((size_t) L * NE);
        heat_fold(di, dl, V, R, rows, K, NE, tally, nullptr);
        heat_fold(di, dl, V, R, rows, K, NE, tally, nullptr);
        const std::vector<uint32_t> got = host(tally, (size_t) L * NE);
        std::vector<uint32_t> want((size_t) L * NE, 0);
        for (int v = 0; v < V; ++v)
            for (int i = 0; i < rows * K; ++i) want[(size_t) layer[v] * NE + ids[(size_t) v * R * K + i]] += 2;
        ok = got == want;
        cudaFree(tally);
    }
    std::printf("%-34s %s\n", "  kept rows' lookups (1..8 rows)", ok ? "counted" : "FAIL");
    failures += !ok;
    uint32_t* tally = zeros<uint32_t>((size_t) L * NE);
    const double us = time_us([&] { heat_fold(di, dl, V, R, 4, K, NE, tally, nullptr); });
    std::printf("  %.1f us a call (48 visits, 4 rows: %.1f GB/s of ids)\n", us, (double) V * 4 * K * 4 / us / 1e3);
    cudaFree(tally);
    cudaFree(di);
    cudaFree(dl);
}

void test_softcap() {
    std::vector<float> x = randn(3 * 1000, 40.f);
    float* dx = dev(x);
    softcap(dx, 3, 1000, 1000, 30.f, nullptr);
    const std::vector<float> got = host(dx, x.size());
    std::vector<double> ref(x.size());
    for (size_t i = 0; i < x.size(); ++i) ref[i] = 30.0 * tanhd(x[i] / 30.0);
    report("softcap", got, ref, 2e-6);
}

// ---- a decode window's fused glue ---------------------------------------------------------------------------------------

void test_mix_norm() {
    const int R = 5;
    for (int n_out : {1, 3}) {
        const int n = 4;
        std::vector<std::vector<float>> st(n);
        std::vector<const std::vector<float>*> sp;
        MixStates ms;
        for (int i = 0; i < n; ++i) {
            st[i] = randn((size_t) R * E, 0.5f + 0.4f * i);
            ms.s[ms.n++] = dev(st[i]);
            sp.push_back(&st[i]);
        }
        const std::vector<float> q = randn((size_t) n_out * E, 0.05f);
        std::vector<std::vector<float>> w(3);
        MixNorm a;
        a.st = ms;
        a.queries = dev(q);
        for (int j = 0; j < n_out; ++j) {
            w[j] = randn(E, 0.1f, 1.f);
            a.norm[j] = dev(w[j]);
            a.q8[j] = zeros<uint8_t>((size_t) R * E / 32 * 36);
        }
        a.norm_out = zeros<float>((size_t) R * E);
        mix_norm(a, n_out, R, nullptr);
        const std::vector<float> got = host(a.norm_out, (size_t) R * E);
        std::vector<double> ref(got.size());
        for (int r = 0; r < R; ++r) {
            const std::vector<double> y = norm_ref(mix_ref(sp, q.data(), r), w[0]);
            std::copy(y.begin(), y.end(), ref.begin() + (size_t) r * E);
        }
        char name[64];
        std::snprintf(name, sizeof name, "mix_norm (%d outputs): output 0", n_out);
        report(name, got, ref, 4e-6);
        check_q8("  its q8_1 blocks", a.q8[0], got, R, E);
        if (n_out == 3) {   // output 2 against the reference, through its q8_1 blocks
            const std::vector<uint8_t> q2 = host(static_cast<uint8_t*>(a.q8[2]), (size_t) R * E / 32 * 36);
            std::vector<float> deq((size_t) R * E);
            std::vector<double> r2(deq.size());
            for (int r = 0; r < R; ++r) {
                const std::vector<double> y = norm_ref(mix_ref(sp, q.data() + 2 * E, r), w[2]);
                std::copy(y.begin(), y.end(), r2.begin() + (size_t) r * E);
            }
            for (size_t b = 0; b < deq.size() / 32; ++b) {
                uint16_t dh;
                std::memcpy(&dh, &q2[b * 36], 2);
                for (int i = 0; i < 32; ++i) deq[b * 32 + i] = (float) (h2d(dh) * (int8_t) q2[b * 36 + 4 + i]);
            }
            report("  output 2 through q8_1", deq, r2, 1.5e-2);
        }
        // the mixes as they are: the same bits as attnres_mix
        MixNorm m2 = a;
        m2.mix_out = zeros<float>((size_t) n_out * R * E);
        m2.out_stride = (int64_t) R * E;
        mix_norm(m2, n_out, R, nullptr);
        float* old = zeros<float>((size_t) n_out * R * E);
        attnres_mix(ms, a.queries, n_out, R, 1e-6f, old, (int64_t) R * E, nullptr);
        {
            const std::vector<float> mg = host(m2.mix_out, (size_t) n_out * R * E), mo = host(old, (size_t) n_out * R * E);
            report("  the mixes against attnres_mix", mg, std::vector<double>(mo.begin(), mo.end()), 1e-6);
        }
        // row 3 alone
        MixNorm one = a;
        for (int i = 0; i < n; ++i) one.st.s[i] = ms.s[i] + 3 * E;
        float* nrm1 = zeros<float>(E);
        void* q81 = zeros<uint8_t>(E / 32 * 36);
        one.norm_out = nrm1;
        one.q8[0] = q81;
        mix_norm(one, n_out, 1, nullptr);
        same_bits("  a row alone", host(nrm1, E).data(), &got[(size_t) 3 * E], (size_t) E * 4);
        same_bits("  a row alone (q8_1)", host(static_cast<uint8_t*>(q81), E / 32 * 36).data(),
                  host(static_cast<uint8_t*>(a.q8[0]) + (size_t) 3 * E / 32 * 36, E / 32 * 36).data(), E / 32 * 36);
        std::printf("  %.1f us a call (1 row, %d states, %d outputs)\n", time_us([&] { mix_norm(one, n_out, 1, nullptr); }), n, n_out);
    }
    {   // no query: the last state normed
        const int R2 = 2;
        const std::vector<float> x = randn((size_t) R2 * E, 1.3f), w = randn(E, 0.1f, 1.f);
        MixNorm a;
        a.st.s[a.st.n++] = dev(x);
        a.norm[0] = dev(w);
        a.q8[0] = zeros<uint8_t>((size_t) R2 * E / 32 * 36);
        a.norm_out = zeros<float>((size_t) R2 * E);
        mix_norm(a, 1, R2, nullptr);
        const std::vector<float> got = host(a.norm_out, (size_t) R2 * E);
        std::vector<double> ref(got.size());
        for (int r = 0; r < R2; ++r) {
            const std::vector<double> y = norm_ref(std::vector<double>(x.begin() + (size_t) r * E, x.begin() + (size_t) (r + 1) * E), w);
            std::copy(y.begin(), y.end(), ref.begin() + (size_t) r * E);
        }
        report("mix_norm (no query)", got, ref, 2e-6);
    }
}

void test_controllers() {
    const int R = 8, S = 3, rank = 64;
    std::vector<std::vector<float>> dest(S), msg(S), nw(S);
    std::vector<std::vector<uint16_t>> down(S), up(S);
    CtrlArgs a;
    a.rank = rank;
    a.scratch = zeros<float>(ctrl_scratch_floats(rank));
    auto bf16 = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    };
    auto bf2d = [](uint16_t h) {
        const uint32_t u = (uint32_t) h << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return (double) f;
    };
    for (int s = 0; s < S; ++s) {
        dest[s] = randn((size_t) R * E, 0.8f + 0.2f * s);
        msg[s] = randn((size_t) R * E, 1.2f);
        nw[s] = randn(E, 0.1f, 1.f);
        const std::vector<float> d = randn((size_t) rank * 2 * E, 0.02f), u = randn((size_t) 2 * E * rank, 0.3f);
        for (float f : d) down[s].push_back(bf16(f));
        for (float f : u) up[s].push_back(bf16(f));
        a.dest[s] = dev(dest[s]);
        a.msg[s] = dev(msg[s]);
        a.down[s] = dev(down[s]);
        a.up[s] = dev(up[s]);
        a.norm[s] = dev(nw[s]);
        a.q8[s] = zeros<uint8_t>((size_t) R * E / 32 * 36);
    }
    a.norm_out = zeros<float>((size_t) R * E);
    controllers(a, S, R, nullptr);
    const std::vector<float> got = host(a.norm_out, (size_t) R * E);
    auto ref_of = [&](int s, int r) {
        double sa = 0, sb = 0;
        for (int c = 0; c < E; ++c) {
            sa += (double) dest[s][(size_t) r * E + c] * dest[s][(size_t) r * E + c];
            sb += (double) msg[s][(size_t) r * E + c] * msg[s][(size_t) r * E + c];
        }
        const double ia = 1 / std::sqrt(sa / E + 1e-6), ib = 1 / std::sqrt(sb / E + 1e-6);
        std::vector<double> hid(rank, 0.0), y(E);
        for (int o = 0; o < rank; ++o)
            for (int c = 0; c < E; ++c)
                hid[o] += bf2d(down[s][(size_t) o * 2 * E + c]) * dest[s][(size_t) r * E + c] * ia +
                          bf2d(down[s][(size_t) o * 2 * E + E + c]) * msg[s][(size_t) r * E + c] * ib;
        for (int c = 0; c < E; ++c) {
            double g = 0, f = 0;
            for (int k = 0; k < rank; ++k) {
                g += bf2d(up[s][(size_t) c * rank + k]) * hid[k];
                f += bf2d(up[s][(size_t) (E + c) * rank + k]) * hid[k];
            }
            y[c] = (1 - std::tanh(f)) * dest[s][(size_t) r * E + c] + std::tanh(g) * msg[s][(size_t) r * E + c];
        }
        return norm_ref(y, nw[s]);
    };
    std::vector<double> ref(got.size());
    for (int r = 0; r < R; ++r) {
        const std::vector<double> y = ref_of(0, r);
        std::copy(y.begin(), y.end(), ref.begin() + (size_t) r * E);
    }
    report("controllers: stream 0", got, ref, 2e-5);
    check_q8("  its q8_1 blocks", a.q8[0], got, R, E);
    {   // stream 2 through its q8_1 blocks
        const std::vector<uint8_t> q2 = host(static_cast<uint8_t*>(a.q8[2]), (size_t) R * E / 32 * 36);
        std::vector<float> deq((size_t) R * E);
        std::vector<double> r2(deq.size());
        for (int r = 0; r < R; ++r) {
            const std::vector<double> y = ref_of(2, r);
            std::copy(y.begin(), y.end(), r2.begin() + (size_t) r * E);
        }
        for (size_t b = 0; b < deq.size() / 32; ++b) {
            uint16_t dh;
            std::memcpy(&dh, &q2[b * 36], 2);
            for (int i = 0; i < 32; ++i) deq[b * 32 + i] = (float) (h2d(dh) * (int8_t) q2[b * 36 + 4 + i]);
        }
        report("  stream 2 through q8_1", deq, r2, 1.5e-2);
    }
    CtrlArgs one = a;   // row 1 alone
    for (int s = 0; s < S; ++s) {
        one.dest[s] = a.dest[s] + E;
        one.msg[s] = a.msg[s] + E;
        one.q8[s] = zeros<uint8_t>(E / 32 * 36);
    }
    one.norm_out = zeros<float>(E);
    controllers(one, S, 1, nullptr);
    same_bits("  a row alone", host(one.norm_out, E).data(), &got[E], (size_t) E * 4);
    CtrlArgs three = a;   // the first three rows (the 3-4-row launch) against the 8-row one
    for (int s = 0; s < S; ++s) three.q8[s] = zeros<uint8_t>((size_t) 3 * E / 32 * 36);
    three.norm_out = zeros<float>((size_t) 3 * E);
    controllers(three, S, 3, nullptr);
    same_bits("  three rows", host(three.norm_out, (size_t) 3 * E).data(), got.data(), (size_t) 3 * E * 4);
    {   // a batch window of 320 rows: its first rows against the 8-row launch
        const int W = 320;
        CtrlArgs wide = a;
        for (int s = 0; s < S; ++s) {
            std::vector<float> d = randn((size_t) W * E, 1.f), m = randn((size_t) W * E, 1.f);
            std::copy(dest[s].begin(), dest[s].end(), d.begin());
            std::copy(msg[s].begin(), msg[s].end(), m.begin());
            wide.dest[s] = dev(d);
            wide.msg[s] = dev(m);
            wide.q8[s] = zeros<uint8_t>((size_t) W * E / 32 * 36);
        }
        wide.norm_out = zeros<float>((size_t) W * E);
        controllers(wide, S, W, nullptr);
        same_bits("  320 rows", host(wide.norm_out, (size_t) R * E).data(), got.data(), (size_t) R * E * 4);
        std::printf("  %.1f us a call (320 rows, 3 streams)\n", time_us([&] { controllers(wide, S, W, nullptr); }));
    }
    std::printf("  %.1f us a call (1 row, 3 streams)\n", time_us([&] { controllers(one, S, 1, nullptr); }));
    std::printf("  %.1f us a call (%d rows, 3 streams)\n", time_us([&] { controllers(a, S, R, nullptr); }), R);
}

void test_decode_prepare() {
    for (const Kv kv : kAllKv)
    for (bool full : {false, true}) {
        const int R = 4, p0 = full ? 9000 : 1;
        const int64_t cap = full ? 9100 : kExtent + 8;
        std::vector<int> pos(R);
        for (int r = 0; r < R; ++r) pos[r] = p0 + r;
        // the projections as one [rows][kProj] array (the stride of a single product over all rows)
        const std::vector<float> y = randn((size_t) R * kProj, 1.5f);
        const std::vector<float> kc = randn(1024 * kConv, 0.3f), vc = randn(1024 * kConv, 0.3f);
        const std::vector<float> qs = randn(kHeads * kHeadDim, 0.2f, 1.f), rs = randn(kHeads * kRel, 0.2f, 1.f);
        const std::vector<float> kr = randn((size_t) kConvRing * 1024, 2.0f), vr = randn((size_t) kConvRing * 1024, 0.6f);
        float* dy = dev(y);
        int* dpos = dev(pos);
        AttnPrep a;
        a.yq = dy; a.yk = dy + kProjQ; a.yv = dy + kProjQ + kProjKV; a.ldq = a.ldk = a.ldv = kProj;
        a.pos = dpos; a.full = full; a.k_conv = dev(kc); a.v_conv = dev(vc); a.q_scale = dev(qs); a.r_scale = dev(rs);
        a.cap = cap;
        kv_set(kv, a);
        const size_t kvb = (size_t) kKvHeads * cap * kv_bytes(kv);
        AttnPrep b = a;
        for (AttnPrep* x : {&a, &b}) {
            x->k_ring = dev(kr); x->v_ring = dev(vr);
            x->k_cache = poisoned(kvb); x->v_cache = poisoned(kvb);
            x->q = zeros<float>((size_t) R * kHeads * kHeadDim); x->r = zeros<float>((size_t) R * kHeads * kRel); x->sink = zeros<float>((size_t) R * kHeads);
        }
        decode_prepare(a, R, nullptr);
        attn_prepare(b, R, nullptr);
        cudaDeviceSynchronize();
        char tag[64];
        std::snprintf(tag, sizeof tag, "decode_prepare (%s%s)", full ? "full" : "window", kv_tag(kv));
        bool same = !std::memcmp(host((uint8_t*) a.k_cache, kvb).data(), host((uint8_t*) b.k_cache, kvb).data(), kvb) &&
                    !std::memcmp(host((uint8_t*) a.v_cache, kvb).data(), host((uint8_t*) b.v_cache, kvb).data(), kvb) &&
                    host(a.q, (size_t) R * kHeads * kHeadDim) == host(b.q, (size_t) R * kHeads * kHeadDim) &&
                    host(a.r, (size_t) R * kHeads * kRel) == host(b.r, (size_t) R * kHeads * kRel) &&
                    host(a.sink, (size_t) R * kHeads) == host(b.sink, (size_t) R * kHeads) &&
                    host(a.k_ring, (size_t) kConvRing * 1024) == host(b.k_ring, (size_t) kConvRing * 1024) &&
                    host(a.v_ring, (size_t) kConvRing * 1024) == host(b.v_ring, (size_t) kConvRing * 1024);
        std::printf("%-34s %s\n", tag, same ? "bitwise = attn_prepare" : "FAIL");
        failures += !same;
        if (!full) std::printf("  %.1f us a call (1 row%s)\n", time_us([&] { decode_prepare(a, 1, nullptr); }), kv_tag(kv));
    }
}

// attention_window (the fused kernel where a row's keys split in at most 8 slices) against decode_prepare then
// attention_decode: the q8_1 output, the caches and the rings bitwise, for windows of 1, 3 and 8 rows over a window ring
// (also past its wrap) and a full cache, in fp16 and E4M3.
void test_attention_window() {
    struct Case { bool window; int p0, R; int64_t cap; };
    const Case cases[] = {{true, 0, 1, kExtent + 8}, {true, 300, 3, kExtent + 8}, {true, 2900, 8, kExtent + 8},
                          {false, 700, 8, 4096}, {false, 120, 2, 4096}, {false, 2000, 2, 4096},
                          {true, 0, 2, kExtent + 8}, {true, 127, 2, kExtent + 8}, {false, 1, 2, 4096},   // 2 rows: one slice, a slice each, the ring before position 0
                          {false, 1012, 8, 4096}, {false, 1020, 8, 4096}};   // full keys up to 1019 (one kernel), past 1024 (prepare, splits, merge)
    for (const Kv kv : kAllKv)
        for (const Case& k : cases) {
            const int R = k.R;
            std::vector<int> pos(R);
            for (int r = 0; r < R; ++r) pos[r] = k.p0 + r;
            std::vector<uint8_t> kc = kv_rows(kv, (size_t) kKvHeads * k.cap, 0.6f), vc = kv_rows(kv, (size_t) kKvHeads * k.cap, 1.0f);
            if (kv == kI8 || kv == kNvfp4)   // the padding poisoned: the rows the window writes must come out zero-padded
                for (size_t i = 0; i < kc.size(); ++i)
                    if (i % kv_bytes(kv) >= kv_pad_start(kv)) kc[i] = vc[i] = 0xa5;
            const std::vector<float> y = randn((size_t) R * kProj, 1.5f);
            const std::vector<float> tk = randn(1024 * kConv, 0.3f), tv = randn(1024 * kConv, 0.3f);
            const std::vector<float> qs = randn(kHeads * kHeadDim, 0.2f, 1.f), rsc = randn(kHeads * kRel, 0.2f, 1.f);
            const std::vector<float> kr = randn((size_t) kConvRing * 1024, 2.0f), vr = randn((size_t) kConvRing * 1024, 0.6f);
            const std::vector<float> table = randn((size_t) kRel * kExtent, 0.3f);
            float* dy = dev(y);
            int* dpos = dev(pos);
            AttnPrep pa[2];
            AttnArgs aa[2];
            for (int i = 0; i < 2; ++i) {
                AttnPrep& p = pa[i];
                p.yq = dy; p.yk = dy + kProjQ; p.yv = dy + kProjQ + kProjKV; p.ldq = p.ldk = p.ldv = kProj;
                p.pos = dpos; p.full = !k.window; p.k_conv = dev(tk); p.v_conv = dev(tv); p.q_scale = dev(qs); p.r_scale = dev(rsc);
                p.k_ring = dev(kr); p.v_ring = dev(vr); p.k_cache = dev(kc); p.v_cache = dev(vc); p.cap = k.cap;
                kv_set(kv, p);
                p.q = zeros<float>((size_t) R * kHeads * kHeadDim); p.r = zeros<float>((size_t) R * kHeads * kRel);
                p.sink = zeros<float>((size_t) R * kHeads);
                AttnArgs& a = aa[i];
                a.q = p.q; a.r = p.r; a.sink = p.sink; a.rel_table = dev(table); a.pos = dpos; a.k_cache = p.k_cache; a.v_cache = p.v_cache;
                a.cap = k.cap;
                kv_set(kv, a);
                a.window = k.window ? kExtent : 0; a.gate = dy + kOffGate; a.gate_ld = kProj;
                a.q8 = zeros<uint8_t>((size_t) R * kHeads * kHeadDim / 32 * 36);
            }
            int64_t max_keys = 1024;
            while (max_keys < k.p0 + R) max_keys <<= 1;
            if (k.window) max_keys = kExtent;
            void* scr = zeros<uint8_t>(attention_decode_scratch(R, max_keys));
            decode_prepare(pa[0], R, nullptr);
            attention_decode(aa[0], R, max_keys, scr, nullptr, nullptr);
            attention_window(pa[1], aa[1], R, max_keys, scr, nullptr);
            cudaDeviceSynchronize();
            const size_t q8b = (size_t) R * kHeads * kHeadDim / 32 * 36, kvb = kc.size(), ringb = (size_t) kConvRing * 1024;
            const bool same = host((uint8_t*) aa[0].q8, q8b) == host((uint8_t*) aa[1].q8, q8b) &&
                              host((uint8_t*) pa[0].k_cache, kvb) == host((uint8_t*) pa[1].k_cache, kvb) &&
                              host((uint8_t*) pa[0].v_cache, kvb) == host((uint8_t*) pa[1].v_cache, kvb) &&
                              host(pa[0].k_ring, ringb) == host(pa[1].k_ring, ringb) && host(pa[0].v_ring, ringb) == host(pa[1].v_ring, ringb);
            char tag[96];
            std::snprintf(tag, sizeof tag, "attention_window (%s%s, %d rows at %d)", k.window ? "window" : "full", kv_tag(kv), R, k.p0);
            std::printf("%-46s %s\n", tag, same ? "bitwise = prepare + attention" : "FAIL");
            failures += !same;
            if (kv == kI8 || kv == kNvfp4) {
                bool pad = true;
                for (const void* c : {pa[1].k_cache, pa[1].v_cache}) {
                    const std::vector<uint8_t> b = host((const uint8_t*) c, kvb);
                    for (int r = 0; r < R; ++r)
                        for (int h = 0; h < kKvHeads; ++h)
                            for (size_t x = kv_pad_start(kv); x < kv_bytes(kv); ++x)
                                pad = pad && b[((size_t) (pos[r] % k.cap) * kKvHeads + h) * kv_bytes(kv) + x] == 0;
                }
                std::printf("%-46s %s\n", "  the written rows' padding zeroed", pad ? "ok" : "FAIL");
                failures += !pad;
            }
            std::vector<uint8_t> all = host((uint8_t*) aa[1].q8, q8b);
            for (const void* c : {pa[1].k_cache, pa[1].v_cache}) {
                std::vector<uint8_t> b = host((const uint8_t*) c, kvb);
                if (kv == kI8 || kv == kNvfp4)   // the hash covers codes and scales: the padding is checked above
                    for (size_t i = 0; i < b.size(); ++i)
                        if (i % kv_bytes(kv) >= kv_pad_start(kv)) b[i] = 0;
                all.insert(all.end(), b.begin(), b.end());
            }
            print_hash("q8_1 output and caches", all);
            if (k.window && R == 1) {
                std::printf("  %.1f us a call (1 row, 1 key, fused)  %.1f us (prepare + attention)%s\n",
                            time_us([&] { attention_window(pa[1], aa[1], 1, max_keys, scr, nullptr); }),
                            time_us([&] { decode_prepare(pa[0], 1, nullptr); attention_decode(aa[0], 1, max_keys, scr, nullptr, nullptr); }), kv_tag(kv));
            }
            if (!k.window && R == 8 && k.p0 == 700) {
                std::printf("  %.1f us a call (8 rows, 708 keys%s: one kernel)\n",
                            time_us([&] { attention_window(pa[1], aa[1], R, max_keys, scr, nullptr); }), kv_tag(kv));
            }
            if (k.window && R == 3) {
                std::printf("  %.1f us a call (1 row, 301 keys, fused)  %.1f us (prepare + attention)%s\n",
                            time_us([&] { attention_window(pa[1], aa[1], 1, max_keys, scr, nullptr); }),
                            time_us([&] { decode_prepare(pa[0], 1, nullptr); attention_decode(aa[0], 1, max_keys, scr, nullptr, nullptr); }), kv_tag(kv));
            }
        }
}

void test_post_attn() {
    for (bool boundary : {false, true}) {
        for (bool mix_only : {false, true}) {
            const int R = 4, nb = 2;
            std::vector<int> pos = {70, 71, 72, 73};
            const std::vector<float> o = randn((size_t) R * E, 0.4f), taps = randn((size_t) E * kConv, 0.3f),
                                     ring = randn((size_t) kConvRing * E, 0.4f), hid = randn((size_t) R * E, 1.0f), q = randn(E, 0.05f),
                                     w = randn(E, 0.1f, 1.f);
            std::vector<std::vector<float>> blocks(nb);
            PostAttn a;
            for (int i = 0; i < nb; ++i) {
                blocks[i] = randn((size_t) R * E, 0.7f + 0.5f * i);
                a.blocks[a.n_blocks++] = dev(blocks[i]);
            }
            a.o = dev(o); a.pos = dev(pos); a.taps = dev(taps); a.ring = dev(ring); a.hid = dev(hid); a.boundary = boundary;
            a.resid = zeros<float>((size_t) R * E); a.query = dev(q); a.norm = dev(w);
            a.xh = zeros<uint16_t>((size_t) R * E); a.norm_out = zeros<float>((size_t) R * E);
            if (mix_only) a.mix_out = zeros<float>((size_t) R * E);
            post_attn(a, R, nullptr);
            const std::vector<float> res = host(a.resid, (size_t) R * E);
            std::vector<double> rres(res.size());
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < E; ++c) {
                    double acc = 0;
                    for (int j = 0; j < kConv; ++j) acc += (double) taps[(size_t) c * kConv + (kConv - 1 - j)] * conv_input(o, E, ring, E, pos, r, j, c);
                    rres[(size_t) r * E + c] = (acc + o[(size_t) r * E + c]) / std::sqrt(5.0) + (boundary ? 0.0 : hid[(size_t) r * E + c]);
                }
            char name[80];
            std::snprintf(name, sizeof name, "post_attn%s%s: residual", boundary ? " (boundary)" : "", mix_only ? " (mix)" : "");
            report(name, res, rres, 2e-6);
            std::vector<const std::vector<float>*> sp;
            for (auto& b : blocks) sp.push_back(&b);
            if (boundary) sp.push_back(&hid);
            sp.push_back(&res);
            std::vector<double> ref((size_t) R * E);
            for (int r = 0; r < R; ++r) {
                std::vector<double> y = mix_ref(sp, q.data(), r);
                if (!mix_only) y = norm_ref(y, w);
                std::copy(y.begin(), y.end(), ref.begin() + (size_t) r * E);
            }
            const std::vector<float> got = host(mix_only ? a.mix_out : a.norm_out, (size_t) R * E);
            report(mix_only ? "  the MLP's mix" : "  the MLP's normed input", got, ref, 4e-6);
            if (!mix_only) check_xh("  its f16 expert rows", a.xh, got, R, E);
            const std::vector<float> nr = host(a.ring, (size_t) kConvRing * E);
            bool ring_ok = true;
            for (int r = 0; r < R; ++r) ring_ok = ring_ok && !std::memcmp(&nr[(size_t) (pos[r] % kConvRing) * E], &o[(size_t) r * E], E * 4);
            std::printf("%-34s %s\n", "  the ring", ring_ok ? "ok" : "FAIL");
            failures += !ring_ok;
            if (!boundary && !mix_only) {   // row 2 alone (its window rows before it read from a ring holding them)
                std::vector<float> ring2 = ring;
                for (int r = 0; r < 2; ++r) std::memcpy(&ring2[(size_t) (pos[r] % kConvRing) * E], &o[(size_t) r * E], E * 4);
                PostAttn one = a;
                one.o = a.o + 2 * E; one.pos = a.pos + 2; one.ring = dev(ring2); one.hid = a.hid + 2 * E;
                for (int i = 0; i < nb; ++i) one.blocks[i] = a.blocks[i] + 2 * E;
                one.resid = zeros<float>(E); one.norm_out = zeros<float>(E); one.xh = zeros<uint16_t>(E);
                post_attn(one, 1, nullptr);
                same_bits("  a row alone", host(one.norm_out, E).data(), &got[(size_t) 2 * E], (size_t) E * 4);
                std::printf("  %.1f us a call (1 row, %d blocks)\n", time_us([&] { post_attn(one, 1, nullptr); }), nb);
            }
        }
    }
}

// The guessed experts' prefetch over a stand-in blob table runs and reads only.
void test_expert_prefetch() {
    const int NE = 128;
    const size_t blob = 65536;
    uint8_t* blobs = zeros<uint8_t>((size_t) NE * blob);
    std::vector<unsigned long long> tab(NE);
    for (int e = 0; e < NE; ++e) tab[e] = (unsigned long long) (blobs + (size_t) e * blob);
    const std::vector<int32_t> ids = {3, 17, 64, 127, 0, 90, 41, 8};
    unsigned long long* dtab = dev(tab);
    int32_t* dids = dev(ids);
    uint32_t* sink = zeros<uint32_t>(1);
    expert_prefetch(dids, (int) ids.size(), dtab, blob, sink, nullptr);
    const bool ok = cudaDeviceSynchronize() == cudaSuccess;
    std::printf("%-34s %s\n", "expert_prefetch: runs", ok ? "ok" : "FAIL");
    failures += !ok;
    std::printf("  %.1f us a call (8 blobs of 64 KiB)\n", time_us([&] { expert_prefetch(dids, (int) ids.size(), dtab, blob, sink, nullptr); }));
    // experts in RAM (0 in the table, the CPU's) are skipped: some of them, then all
    for (int all : {0, 1}) {
        for (int e = 0; e < NE; ++e) tab[e] = all || e % 2 ? 0ull : (unsigned long long) (blobs + (size_t) e * blob);
        basalt::core::device_copy(dtab, tab.data(), NE * sizeof(tab[0]), cudaMemcpyHostToDevice);
        expert_prefetch(dids, (int) ids.size(), dtab, blob, sink, nullptr);
        const bool skip_ok = cudaDeviceSynchronize() == cudaSuccess;
        std::printf("%-34s %s\n", all ? "expert_prefetch: every one in RAM" : "expert_prefetch: some in RAM", skip_ok ? "ok" : "FAIL");
        failures += !skip_ok;
    }
}

}  // namespace inkling2_kernels_parity_detail
