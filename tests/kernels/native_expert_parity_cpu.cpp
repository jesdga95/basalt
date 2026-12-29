#include "native_expert_parity.hpp"

#include <random>

namespace native_expert_parity_test {


// NVFP4 random weights with the pack's magnitudes: block values in the thousands, FP32 per-expert scales in the
// blob's tail bring them back ({s_gate, s_up, s_down, 0}, s_gate == s_up).
std::vector<uint8_t> synthetic_nvfp4_blob(const cpu::NativeFmt& f, int seed) {
    const int64_t H = f.n_embd, FF = f.n_ff;
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    const float sgu = 4e-5f * (1.f + 0.1f * (float) (seed % 5)), sd = 9e-5f;
    auto quant = [&](float scale, int64_t rows, int64_t cols, uint8_t* dst) {
        std::vector<float> w((size_t) (rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            const float rs = 0.02f * (0.5f + (float) (r % 7) / 7.0f) / scale;
            for (int64_t c = 0; c < cols; ++c) w[(size_t) (r * cols + c)] = rs * nd(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_NVFP4, w.data(), dst, 0, rows, cols);
    };
    quant(sgu, FF, H, blob.data());
    quant(sgu, FF, H, blob.data() + f.up_off);
    quant(sd, H, FF, blob.data() + f.down_off);
    const float tail[4] = {sgu, sgu, sd, 0.f};
    std::memcpy(blob.data() + f.bytes - f.tail, tail, sizeof tail);
    return blob;
}

// NVFP4 on the CPU tier: (1) the AVX2 and AVX-512 vec_dot against the plain-C one on the expert's own rows and Q8_0
// activations (the same integer sums: float order only); (2) the CPU expert (native_gu_rows / native_down_rows, the
// tail's scales applied) against a double-precision expert on ggml's to_float weights with s_gate/s_up before SwiGLU
// and s_down on the output; (3) a single-thread microbench line; (4) the GPU (gpu_nvfp4).
int gpu_nvfp4(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, const std::vector<float>& x,
              const std::vector<float>& G, const std::vector<float>& U, const std::vector<float>& D, const float* sc,
              const std::vector<float>& ref, const std::vector<float>& got_c, cudaStream_t s);

// NVFP4 multi-token AVX-512 kernel against the single-token ggml dot this CPU would otherwise run (gate/up with s_gate,
// s_up and SwiGLU, down with s_down): bitwise equal for every token count 1..9 (9 crosses the 8-token pass) and for
// a row range that splits a down row pair; then a single-thread microbench, ggml dot vs the kernel, 1/2/4/8 tokens.


int check_nvfp4_multi(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, bool avx2) {
    const int64_t H = f.n_embd, FF = f.n_ff;
    const char* isa = avx2 ? "avx2" : "avx512";
    if (!avx2 && !cpu::cpu_avx512_ok()) { std::printf("          nvfp4 multi-token avx512: no AVX-512 on this CPU\n"); return 0; }
    if (avx2 && !cpu::cpu_avx2_ok()) { std::printf("          nvfp4 multi-token avx2: no AVX2 on this CPU\n"); return 0; }
    constexpr int MT = 9;
    float sc[4];
    std::memcpy(sc, blob.data() + f.bytes - f.tail, sizeof sc);
    const ggml_vec_dot_t dot = x86_nvfp4_table(avx2)->vec_dot;
    std::mt19937 rng(23 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(MT, std::vector<uint8_t>(f.act_bytes)), hq(MT, std::vector<uint8_t>(f.h_bytes));
    std::vector<float> x(H), h(FF);
    const void* a[MT];
    const void* hp[MT];
    const void* const* a_ = a;
    const void* const* hp_ = hp;
    // the kernel under test: the AVX2 one is called directly, so an AVX-512 CPU checks it too
    auto new_gu = [&](int nt, float* const* ff, int r0, int r1) {
        if (avx2) cpu::nvfp4_256_gu_rows(blob.data(), f.gu_row, f.up_off, (int) H, sc[0], sc[1], {}, a_, nt, ff, r0, r1);
        else cpu::native_gu_rows(f, blob.data(), a_, nt, ff, r0, r1);
    };
    auto new_down = [&](int nt, float* const* out, int r0, int r1) {
        if (avx2) cpu::nvfp4_256_down_rows(blob.data() + f.down_off, f.d_row, (int) FF, sc[2], hp_, nt, out, r0, r1);
        else cpu::native_down_rows(f, blob.data(), hp_, nt, out, r0, r1);
    };
    for (int t = 0; t < MT; ++t) {
        for (auto& v : x) v = nd(rng) * (t == 4 ? 30.f : 1.f);
        for (auto& v : h) v = 0.05f * nd(rng);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::native_quant_h(f, h.data(), hq[t].data());
        a[t] = act[t].data();
        hp[t] = hq[t].data();
    }
    // the reference path: one ggml dot per row and token
    auto old_gu = [&](int nt, float* const* ff, int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t) {
                float g = 0.f, u = 0.f;
                dot((int) H, &g, 0, blob.data() + r * f.gu_row, 0, a[t], 0, 1);
                dot((int) H, &u, 0, blob.data() + f.up_off + r * f.gu_row, 0, a[t], 0, 1);
                g *= sc[0];
                u *= sc[1];
                ff[t][r] = (g / (1.f + std::exp(-g))) * u;
            }
    };
    auto old_down = [&](int nt, float* const* out, int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t) {
                float v = 0.f;
                dot((int) FF, &v, 0, blob.data() + f.down_off + r * f.d_row, 0, hp[t], 0, 1);
                out[t][r] = v * sc[2];
            }
    };
    std::vector<std::vector<float>> f0(MT, std::vector<float>(FF)), f1(MT, std::vector<float>(FF));
    std::vector<std::vector<float>> o0(MT, std::vector<float>(H)), o1(MT, std::vector<float>(H));
    float* pf0[MT]; float* pf1[MT]; float* po0[MT]; float* po1[MT];
    for (int t = 0; t < MT; ++t) { pf0[t] = f0[t].data(); pf1[t] = f1[t].data(); po0[t] = o0[t].data(); po1[t] = o1[t].data(); }
    size_t diff = 0, total = 0;
    old_gu(MT, pf0, 0, (int) FF);
    old_down(MT, po0, 0, (int) H);
    for (int nt = 1; nt <= MT; ++nt) {
        for (int t = 0; t < MT; ++t) { std::fill(f1[t].begin(), f1[t].end(), -1.f); std::fill(o1[t].begin(), o1[t].end(), -1.f); }
        new_gu(nt, pf1, 0, 7);   // two calls: a split row range
        new_gu(nt, pf1, 7, (int) FF);
        new_down(nt, po1, 0, 5);
        new_down(nt, po1, 5, (int) H);
        for (int t = 0; t < nt; ++t) {
            diff += std::memcmp(f0[t].data(), f1[t].data(), FF * 4) != 0;
            diff += std::memcmp(o0[t].data(), o1[t].data(), H * 4) != 0;
            total += 2;
        }
    }
    std::printf("          nvfp4 %s multi-token vs ggml dot: %zu token-rowsets, %zu differ  %s\n", isa, total, diff,
                diff == 0 ? "bitwise ok" : "FAIL");
    // microbench: one thread, the blob cache-resident across passes
    const int it = 30;
    std::string line = std::string("          bench: nvfp4 ") + isa + " expert 1 thread, us per expert (ggml dot / multi-token):";
    for (int nt : {1, 2, 4, 8}) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i) { old_gu(nt, pf0, 0, (int) FF); old_down(nt, po0, 0, (int) H); }
        const double us0 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i) {
            new_gu(nt, pf1, 0, (int) FF);
            new_down(nt, po1, 0, (int) H);
        }
        const double us1 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        char b[128];
        std::snprintf(b, sizeof b, "  %dt %.0f/%.0f (x%.2f, %.1f GB/s)", nt, us0, us1, us0 / us1,
                      (double) f.bytes / us1 * 1e-3);
        line += b;
    }
    std::printf("%s\n", line.c_str());
    return diff == 0 ? 0 : 1;
}

int check_nvfp4_cpu(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, const std::string& label,
                    cudaStream_t s) {
    const int64_t H = f.n_embd, FF = f.n_ff;
    int failures = 0;
    float sc[4];
    std::memcpy(sc, blob.data() + f.bytes - f.tail, sizeof sc);
    std::mt19937 rng(11 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    // (1) the dots
    {
        // x86-64: the AVX2 table always (the engine's floor there), the AVX-512 one where the CPU has it; Arm64: NEON
        const ggml_type_traits_cpu* isa[2] = {nullptr, nullptr};
        const char* name[2] = {"avx2", "avx512"};
        if constexpr (basalt::platform::kArm64) {
            isa[0] = ggml_get_type_traits_cpu_neon(GGML_TYPE_NVFP4);
            name[0] = "neon";
            name[1] = "(none)";
        } else {
            isa[0] = ggml_get_type_traits_cpu_avx2(GGML_TYPE_NVFP4);
            isa[1] = cpu::cpu_avx512_ok() ? ggml_get_type_traits_cpu_avx512(GGML_TYPE_NVFP4) : nullptr;
        }
        std::vector<uint8_t> xq(ggml_row_size(GGML_TYPE_Q8_0, H)), hq(ggml_row_size(GGML_TYPE_Q8_0, FF));
        std::vector<float> h(FF);
        for (auto& v : h) v = 0.05f * nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), xq.data(), 0, 1, H);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, h.data(), hq.data(), 0, 1, FF);
        for (int i = 0; i < 2; ++i) {
            if (isa[i] == nullptr) {
                if (i == 0 || basalt::platform::kX86) std::printf("          nvfp4 %s dot: not on this CPU\n", name[i]);
                continue;
            }
            std::vector<float> want, got;
            for (int64_t r = 0; r < FF; ++r) {
                float a = 0.f, b = 0.f;
                ggml_vec_dot_nvfp4_q8_0_ref((int) H, &a, blob.data() + r * f.gu_row, xq.data());
                isa[i]->vec_dot((int) H, &b, 0, blob.data() + r * f.gu_row, 0, xq.data(), 0, 1);
                want.push_back(a); got.push_back(b);
            }
            for (int64_t r = 0; r < H; ++r) {
                float a = 0.f, b = 0.f;
                ggml_vec_dot_nvfp4_q8_0_ref((int) FF, &a, blob.data() + f.down_off + r * f.d_row, hq.data());
                isa[i]->vec_dot((int) FF, &b, 0, blob.data() + f.down_off + r * f.d_row, 0, hq.data(), 0, 1);
                want.push_back(a); got.push_back(b);
            }
            const double e = rel(got, want);
            std::printf("          nvfp4 %-6s dot vs plain C: %zu rows, rel %.2e  %s\n", name[i], want.size(), e,
                        e < 1e-6 ? "ok" : "FAIL");
            if (!(e < 1e-6)) ++failures;
        }
    }
    // (2) the expert
    const auto* tt = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> G((size_t) FF * H), U((size_t) FF * H), D((size_t) H * FF);
    for (int64_t r = 0; r < FF; ++r) {
        tt->to_float(blob.data() + r * f.gu_row, G.data() + r * H, H);
        tt->to_float(blob.data() + f.up_off + r * f.gu_row, U.data() + r * H, H);
    }
    for (int64_t r = 0; r < H; ++r) tt->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * FF, FF);
    std::vector<float> ref((size_t) NT * H), got((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        std::vector<double> h(FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { g += (double) G[r * H + i] * x[k * H + i]; u += (double) U[r * H + i] * x[k * H + i]; }
            g *= sc[0];
            u *= sc[1];
            h[r] = g / (1.0 + std::exp(-g)) * u;
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0;
            for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * h[i];
            ref[k * H + r] = (float) (o * sc[2]);
        }
    }
    std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<std::vector<uint8_t>> hqv(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
    std::vector<std::vector<float>> ff(NT, std::vector<float>(FF));
    const void* a[NT];
    const void* hp[NT];
    float* ffp[NT];
    float* op[NT];
    for (int k = 0; k < NT; ++k) {
        cpu::native_quant_act(f, x.data() + k * H, act[k].data());
        a[k] = act[k].data();
        ffp[k] = ff[k].data();
        op[k] = got.data() + k * H;
        hp[k] = hqv[k].data();
    }
    cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
    for (int k = 0; k < NT; ++k) cpu::native_quant_h(f, ff[k].data(), hqv[k].data());
    cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) H);
    // (3) one token, one thread: gate/up rows and down rows (the blob stays cache-resident across passes)
    const int it = 20;
    float* f1[1] = {ffp[0]};
    float* o1[1] = {op[0]};
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i) {
        cpu::native_gu_rows(f, blob.data(), a, 1, f1, 0, (int) FF);
        cpu::native_down_rows(f, blob.data(), hp, 1, o1, 0, (int) H);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
    for (int k = 0; k < NT; ++k) {   // the timing loop overwrote token 0
        cpu::native_gu_rows(f, blob.data(), a, 1, ffp + k, 0, (int) FF);
        cpu::native_down_rows(f, blob.data(), hp + k, 1, op + k, 0, (int) H);
    }
    // the same double expert on the CPU's own Q8_0 activations (x and h as the CPU rounded them): what is left is
    // float order, so the scales sit where the reference puts them
    std::vector<float> ref_q((size_t) NT * H);
    {
        const auto* t8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
        std::vector<float> xd(H), hd(FF);
        for (int k = 0; k < NT; ++k) {
            t8->to_float(act[k].data(), xd.data(), H);
            t8->to_float(hqv[k].data(), hd.data(), FF);
            for (int64_t r = 0; r < H; ++r) {
                double o = 0;
                for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * hd[i];
                ref_q[k * H + r] = (float) (o * sc[2]);
            }
        }
    }
    const double e = rel(got, ref), eq = rel(got, ref_q);
    const bool ok = e < 3e-2 && std::isfinite(e) && eq < 1e-5;
    std::printf("%-9s nvfp4/nvfp4 blob %8zu  scales g %.3g u %.3g d %.3g  cpu rel %.2e (vs its own q8_0 h: %.2e)  %s\n",
                label.c_str(), f.bytes, sc[0], sc[1], sc[2], e, eq, ok ? "ok" : "FAIL");
    std::printf("          bench: cpu expert 1 token 1 thread %.0f us (%.2f GB/s of weights)\n", us,
                (double) f.bytes / us * 1e-3);
    failures += check_nvfp4_multi(f, blob, seed, false);
    failures += check_nvfp4_multi(f, blob, seed, true);
    failures += gpu_nvfp4(f, blob, x, G, U, D, sc, ref, got, s);
    return failures + (ok ? 0 : 1);
}

// NVFP4 on the GPU's generic grouped kernels (native_expert_grouped: Fmt<40> dp4a dot, the tail's scales applied in
// the gate/up and down kernels).  Checks, on one group of NT entries:
//  - gate, up (scaled, read back from the scratch) and the output against a double-precision expert on the GPU's
//    OWN q8_1 activations (x and h as the kernels rounded them, from the scratch): the same integer sums, so only
//    float order and the fp32 products are left -> rel < 1e-5 (measured ~1e-7);
//  - the output against the double expert on the unrounded x (rel < 3e-2, as every format: the q8_1 rounding of x
//    and h) and against the CPU tier (printed; the two round their activations differently, q8_0 vs q8_1);
//  - the dequantizers against ggml's to_float: fp32 bit for bit (E2M1 x UE4M3 is exact in fp32), and the scaled fp16
//    gate/up/down of the prompt fallback equal to fp16(to_float * s) in every value;
//  - a microbench line: one token, the blob L2-resident.
int gpu_nvfp4(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, const std::vector<float>& x,
              const std::vector<float>& G, const std::vector<float>& U, const std::vector<float>& D, const float* sc,
              const std::vector<float>& ref, const std::vector<float>& got_c, cudaStream_t s) {
    const int64_t H = f.n_embd, FF = f.n_ff;
    namespace K = basalt::kernels;
    int failures = 0;
    if (!K::native_expert_supported(f.gu_type, f.d_type, H, FF)) {
        std::printf("          gpu: NVFP4 is not a pair the GPU expert kernels take  FAIL\n");
        return 1;
    }
    const auto L = K::native_expert_layout(f.gu_type, f.d_type, H, FF);
    if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off) {
        std::printf("          gpu layout %zu B differs from the CPU's %zu B  FAIL\n", L.bytes, f.bytes);
        return 1;
    }
    const size_t scr_bytes = K::native_expert_scratch_bytes(NT, FF);
    uint8_t *dblob, *dxq, *dscr;
    float *dx, *dout;
    unsigned long long* dptr;
    int32_t *dstart, *dn, *didx;
    cudaMalloc((void**) &dblob, blob.size());
    cudaMalloc((void**) &dx, x.size() * 4);
    cudaMalloc((void**) &dxq, (size_t) NT * H / 32 * 36);
    cudaMalloc((void**) &dscr, scr_bytes);
    cudaMalloc((void**) &dout, (size_t) NT * H * 4);
    cudaMalloc((void**) &dptr, 8);
    cudaMalloc((void**) &dstart, 8);
    cudaMalloc((void**) &dn, 4);
    cudaMalloc((void**) &didx, NT * 4);
    cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    const unsigned long long p = (unsigned long long) dblob;
    const int32_t st[2] = {0, NT}, one = 1, idx[NT] = {0, 1, 2};
    cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dstart, st, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(didx, idx, NT * 4, cudaMemcpyHostToDevice);
    cudaMemset(dscr, 0, scr_bytes);
    K::quantize_q8_1_rows(dx, NT, H, dxq, s);
    K::native_expert_grouped(L, dptr, dstart, dn, didx, didx, 1, NT, dxq, dscr, dout, s);
    cudaStreamSynchronize(s);
    std::vector<float> got((size_t) NT * H), gate((size_t) NT * FF), up((size_t) NT * FF);
    std::vector<uint8_t> xq((size_t) NT * H / 32 * 36), hq((size_t) NT * FF / 32 * 36);
    // the scratch: gate, up, h (fp32, cap x n_ff each, 256-aligned), then h as q8_1
    const size_t fa = (((size_t) NT * FF * 4) + 255) & ~(size_t) 255;
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gate.data(), dscr, gate.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(up.data(), dscr + fa, up.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hq.data(), dscr + 3 * fa, hq.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
    const cudaError_t ce = cudaGetLastError();
    // q8_1 blocks: {half d, half s} then 32 int8
    auto deq8_1 = [](const uint8_t* b, int64_t n, std::vector<double>& o) {
        o.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            const uint8_t* blk = b + (i / 32) * 36;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            o[(size_t) i] = (double) ggml_fp16_to_fp32(dh) * (double) (int8_t) blk[4 + i % 32];
        }
    };
    std::vector<float> rg((size_t) NT * FF), ru((size_t) NT * FF), ro((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        std::vector<double> xd, hd;
        deq8_1(xq.data() + (size_t) k * H / 32 * 36, H, xd);
        deq8_1(hq.data() + (size_t) k * FF / 32 * 36, FF, hd);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { g += (double) G[r * H + i] * xd[i]; u += (double) U[r * H + i] * xd[i]; }
            rg[k * FF + r] = (float) (g * sc[0]);
            ru[k * FF + r] = (float) (u * sc[1]);
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0;
            for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * hd[i];
            ro[k * H + r] = (float) (o * sc[2]);
        }
    }
    const double eg = rel(gate, rg), eu = rel(up, ru), eo = rel(got, ro), e = rel(got, ref), ecg = rel(got, got_c);
    const bool ok = ce == cudaSuccess && eg < 1e-5 && eu < 1e-5 && eo < 1e-5 && e < 3e-2 && std::isfinite(e);
    std::printf("          gpu: gate %.2e up %.2e down %.2e vs double on its own q8_1 x/h; vs double ref %.2e; "
                "cpu-gpu %.2e  %s\n", eg, eu, eo, e, ecg, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
    {   // the dequantizers: fp32 unscaled vs to_float bitwise; fp16 scaled (the prompt fallback) vs fp16(to_float * s)
        float* dq = nullptr;
        uint16_t* dh = nullptr;
        cudaMalloc((void**) &dq, (size_t) FF * H * 4);
        cudaMalloc((void**) &dh, (size_t) 2 * FF * H * 2);
        std::vector<float> got_dq((size_t) FF * H);
        std::vector<uint16_t> got_h((size_t) 2 * FF * H);
        const float* dtail = (const float*) (dblob + f.bytes - f.tail);
        size_t differ = 0, h_differ = 0;
        const struct { const uint8_t* src; const std::vector<float>* want; } mats[3] = {
            {dblob, &G}, {dblob + f.up_off, &U}, {dblob + f.down_off, &D}};
        for (const auto& m : mats) {
            K::iq_dequant_f32(GGML_TYPE_NVFP4, m.src, FF * H, dq, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got_dq.data(), dq, got_dq.size() * 4, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < got_dq.size(); ++i) differ += std::memcmp(&got_dq[i], &(*m.want)[i], 4) != 0;
        }
        K::iq_dequant_gu_f16(GGML_TYPE_NVFP4, dblob, dblob + f.up_off, FF, H, dh, s, dtail);
        cudaStreamSynchronize(s);
        cudaMemcpy(got_h.data(), dh, got_h.size() * 2, cudaMemcpyDeviceToHost);
        for (int64_t r = 0; r < FF; ++r)
            for (int64_t c = 0; c < H; ++c) {
                h_differ += got_h[(size_t) (2 * r) * H + c] != ggml_fp32_to_fp16(G[r * H + c] * sc[0]);
                h_differ += got_h[(size_t) (2 * r + 1) * H + c] != ggml_fp32_to_fp16(U[r * H + c] * sc[1]);
            }
        K::iq_dequant_f16(GGML_TYPE_NVFP4, dblob + f.down_off, FF * H, dh, s, dtail + 2);
        cudaStreamSynchronize(s);
        cudaMemcpy(got_h.data(), dh, (size_t) FF * H * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < (size_t) FF * H; ++i) h_differ += got_h[i] != ggml_fp32_to_fp16(D[i] * sc[2]);
        cudaFree(dq); cudaFree(dh);
        std::printf("          gpu dequant: fp32 vs to_float %zu of %lld differ in any bit; scaled fp16 (prompt "
                    "fallback) vs fp16(to_float * s): %zu differ  %s\n", differ, (long long) (3 * FF * H), h_differ,
                    differ || h_differ ? "FAIL" : "ok");
        if (differ || h_differ) ++failures;
    }
    {   // microbench: one entry, one group, the blob L2-resident (repeated launches); the generic per-entry kernels
        const int32_t st1[2] = {0, 1};
        cudaMemcpy(dstart, st1, 8, cudaMemcpyHostToDevice);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int i = 0; i < 20; ++i) K::native_expert_grouped(L, dptr, dstart, dn, didx, didx, 1, 1, dxq, dscr, dout, s);
        const int it = 200;
        cudaEventRecord(a, s);
        for (int i = 0; i < it; ++i) K::native_expert_grouped(L, dptr, dstart, dn, didx, didx, 1, 1, dxq, dscr, dout, s);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        const double us = 1e3 * ms / it;
        std::printf("          bench: gpu expert (native_expert_grouped, 1 entry) %.1f us (%.0f GB/s of weights)\n", us,
                    (double) f.bytes / us * 1e-3);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    cudaFree(dblob); cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout); cudaFree(dptr);
    cudaFree(dstart); cudaFree(dn); cudaFree(didx);
    return failures;
}

// The CPU tier alone on random blobs of one pair (no GPU): each ISA build of the ggml dot against a double
// reference over the dequantized weights and activations, the multi-row expert against the float expert, and the
// time of one thread's gate/up rows.
struct IsaTable {
    const char* name;
    const ggml_type_traits_cpu* (*get)(ggml_type);
    bool ok;
};
// The ggml dot tables this build has, and whether this CPU runs each.
std::vector<IsaTable> isa_tables() {
    if constexpr (basalt::platform::kArm64) {
        return {{"neon", ggml_get_type_traits_cpu_neon, cpu::cpu_neon_ok()}};
    } else {
        return {{"avx2", ggml_get_type_traits_cpu_avx2, cpu::cpu_avx2_ok()},
                {"avx512", ggml_get_type_traits_cpu_avx512, cpu::cpu_avx512_ok()}};
    }
}

int check_cpu_pair(int gu, int dn, int seed) {
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, dn, H, FF, f, err)) {
        std::printf("%s/%s: %s\n", ggml_type_name((ggml_type) gu), ggml_type_name((ggml_type) dn), err.c_str());
        return 1;
    }
    const std::vector<uint8_t> blob = synthetic_blob(f, seed);
    const auto* tg = ggml_get_type_traits((ggml_type) gu);
    const auto* td = ggml_get_type_traits((ggml_type) dn);
    std::mt19937 rng(11 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
    const void* a[NT];
    for (int k = 0; k < NT; ++k) {
        cpu::native_quant_act(f, x.data() + k * H, act[k].data());
        a[k] = act[k].data();
    }
    // the activations the dot sees (Q8_K), dequantized
    std::vector<float> xd((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        if (f.gu_act != GGML_TYPE_Q8_K) {
            std::printf("  the pair's activation is not Q8_K\n");
            return 1;
        }
        // block_q8_K: float d, int8 qs[256], int16 bsums[16]
        for (int64_t b = 0; b < H / 256; ++b) {
            const uint8_t* blk = act[k].data() + b * 292;
            float d;
            std::memcpy(&d, blk, 4);
            for (int i = 0; i < 256; ++i) xd[k * H + b * 256 + i] = d * (float) (int8_t) blk[4 + i];
        }
    }
    std::vector<float> G((size_t) FF * H), U((size_t) FF * H), D((size_t) H * FF);
    for (int64_t r = 0; r < FF; ++r) {
        tg->to_float(blob.data() + r * f.gu_row, G.data() + r * H, H);
        tg->to_float(blob.data() + f.up_off + r * f.gu_row, U.data() + r * H, H);
    }
    for (int64_t r = 0; r < H; ++r) td->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * FF, FF);
    const std::vector<IsaTable> isas = isa_tables();
    for (const auto& isa : isas) {
        if (!isa.ok) continue;
        const auto* tc = isa.get((ggml_type) gu);
        if (tc == nullptr || tc->vec_dot == nullptr) {
            std::printf("          %s: no dot for %s\n", isa.name, ggml_type_name((ggml_type) gu));
            ++failures;
            continue;
        }
        double worst = 0.0;
        for (int k = 0; k < NT; ++k)
            for (int64_t r = 0; r < FF; ++r) {
                float got = 0.f;
                tc->vec_dot((int) H, &got, 0, blob.data() + r * f.gu_row, 0, a[k], 0, 1);
                double want = 0.0, mag = 0.0;
                for (int64_t i = 0; i < H; ++i) {
                    const double t = (double) G[r * H + i] * xd[k * H + i];
                    want += t;
                    mag += std::fabs(t);
                }
                worst = std::max(worst, std::fabs(got - want) / (mag + 1e-30));
            }
        std::printf("          %s %s dot vs double reference: worst error / sum|terms| %.2e\n", isa.name,
                    ggml_type_name((ggml_type) gu), worst);
        if (worst > 1e-5) {
            std::printf("          %s %s dot MISMATCH\n", isa.name, ggml_type_name((ggml_type) gu));
            ++failures;
        }
        const int it = 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i)
            for (int64_t r = 0; r < FF; ++r) {
                float gg, uu;
                tc->vec_dot((int) H, &gg, 0, blob.data() + r * f.gu_row, 0, a[0], 0, 1);
                tc->vec_dot((int) H, &uu, 0, blob.data() + f.up_off + r * f.gu_row, 0, a[0], 0, 1);
            }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        std::printf("          gate+up one token one thread: %s %s %.0f us (%.2f GB/s, weights cache-resident)\n",
                    isa.name, ggml_type_name((ggml_type) gu), us, 2.0 * f.up_off / us / 1e3);
    }
    // the expert through the tier's own entry points against the float expert
    std::vector<std::vector<uint8_t>> hq(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
    std::vector<std::vector<float>> ff(NT, std::vector<float>(FF));
    std::vector<float> got((size_t) NT * H), ref((size_t) NT * H);
    float* ffp[NT];
    const void* hp[NT];
    float* op[NT];
    for (int k = 0; k < NT; ++k) ffp[k] = ff[k].data();
    cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
    for (int k = 0; k < NT; ++k) {
        cpu::native_quant_h(f, ff[k].data(), hq[k].data());
        hp[k] = hq[k].data();
        op[k] = got.data() + k * H;
    }
    cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) H);
    for (int k = 0; k < NT; ++k) {
        std::vector<float> h(FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { g += (double) G[r * H + i] * x[k * H + i]; u += (double) U[r * H + i] * x[k * H + i]; }
            h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0;
            for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * h[i];
            ref[k * H + r] = (float) o;
        }
    }
    const double ec = rel(got, ref);
    std::printf("  %s/%s cpu expert vs float reference: rel %.2e\n", ggml_type_name((ggml_type) gu),
                ggml_type_name((ggml_type) dn), ec);
    if (ec > 3e-2) ++failures;
    return failures;
}

// The AVX-512 Q8_K activation quantizer against ggml's reference quantizer: every byte of every block equal, on
// random vectors of the model's width (dense, sparse, tied maxima, all-zero blocks, wide dynamic range).
// One quantizer against ggml's reference: bitwise on random, sparse, tied, wide-range and all-zero-block vectors, and a
// per-vector timing line.
int check_q8k_one(const char* tag, void (*quant)(const float*, void*, int64_t)) {
    const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const size_t bytes = ggml_row_size(GGML_TYPE_Q8_K, H);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pick(0, 9);
    std::vector<float> x((size_t) H);
    std::vector<uint8_t> a(bytes), b(bytes);
    int bad = 0;
    const int N = 200000;
    for (int it = 0; it < N; ++it) {
        const int kind = it % 6;
        for (int64_t i = 0; i < H; ++i) {
            float v = nd(rng);
            if (kind == 1 && pick(rng) != 0) v = 0.f;                          // sparse
            if (kind == 2) v = (float) (pick(rng) - 5);                        // ties and equal +-max
            if (kind == 3) v *= std::exp((float) pick(rng) * 2.f - 9.f);       // wide dynamic range
            if (kind == 4 && (i / 256) % 3 == 0) v = 0.f;                      // all-zero blocks
            x[(size_t) i] = v;
        }
        std::fill(a.begin(), a.end(), 0xA5);
        std::fill(b.begin(), b.end(), 0xA5);
        tr->from_float(x.data(), a.data(), H);
        quant(x.data(), b.data(), H);
        // ggml leaves the bsums of an all-zero block unwritten; they are zero there
        const size_t blk = bytes / (H / 256);
        for (int64_t k = 0; k < H / 256; ++k) {
            const auto* ya = a.data() + (size_t) k * blk;
            float d;
            std::memcpy(&d, ya, 4);
            if (d == 0.f) std::memset(a.data() + (size_t) k * blk + 4 + 256, 0, 32);
        }
        if (std::memcmp(a.data(), b.data(), bytes) != 0) ++bad;
    }
    std::vector<uint8_t> o(bytes);
    for (int i = 0; i < 1000; ++i) {
        for (int64_t j = 0; j < H; ++j) x[(size_t) j] = nd(rng);
        quant(x.data(), o.data(), H);
    }
    auto t0 = std::chrono::steady_clock::now();
    const int R = 200000;
    for (int i = 0; i < R; ++i) tr->from_float(x.data(), a.data(), H);
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < R; ++i) quant(x.data(), b.data(), H);
    auto t2 = std::chrono::steady_clock::now();
    const double ur = std::chrono::duration<double, std::micro>(t1 - t0).count() / R;
    const double uf = std::chrono::duration<double, std::micro>(t2 - t1).count() / R;
    std::printf("q8_K quantizer %s: %d of %d vectors differ from ggml's reference (bitwise)\n", tag, bad, N);
    std::printf("q8_K quantizer microbench, %lld floats: ggml reference %.3f us, %s %.3f us (%.1fx)\n", (long long) H, ur, tag, uf, ur / uf);
    return bad != 0 ? 1 : 0;
}

int check_q8k_quant() {
    int failures = 0;
    if (cpu::cpu_avx512_ok()) failures += check_q8k_one("AVX-512", cpu::quantize_q8_K_avx512);
    else std::printf("q8_K quantizer: no AVX-512 on this CPU, skipped\n");
    if (cpu::cpu_avx2_ok()) failures += check_q8k_one("AVX-2", cpu::quantize_q8_K_avx2);
    return failures;
}

}  // namespace native_expert_parity_test
