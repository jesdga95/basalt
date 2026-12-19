#include "native_expert_parity.hpp"
#include "basalt/kernels/cpu/mxfp4_neon.hpp"

namespace native_expert_parity_test {

// The Q8_0 token embedding at the model's geometry (2560 x 248,320) in mapped host memory with its first
// NativeEmbed::kHotRows rows also in VRAM: iq_embed_rows with the hot copy against the same gather without it and
// against ggml's dequantize_row_q8_0, bit for bit, on ids across the boundary; then the per-call time of each.
int check_q8_embd_hot(cudaStream_t s) {
    constexpr int kQ80 = 8;
    const int64_t H = 2560, V = 248320, NHOT = basalt::core::NativeEmbed::kHotRows, NT = 512;
    const size_t rb = basalt::kernels::iq_row_bytes(kQ80, H);
    if (rb != (size_t) (H / 32) * 34) { std::printf("q8_0 embedding: row bytes wrong\n"); return 1; }
    void* host = nullptr;
    if (cudaHostAlloc(&host, rb * V, cudaHostAllocMapped) != cudaSuccess) { std::printf("q8_0 embedding: no pinned table\n"); return 1; }
    auto* table = (uint8_t*) host;
    std::mt19937 rng(808);
    for (size_t i = 0; i < rb * V; i += 4) { const uint32_t r = rng(); std::memcpy(table + i, &r, std::min<size_t>(4, rb * V - i)); }
    for (size_t blk = 0; blk < rb * V / 34; ++blk) {   // d (the first two bytes of a block): a finite half
        const ggml_fp16_t d = ggml_fp32_to_fp16(((float) (rng() % 2000) - 1000.0f) / 8192.0f);
        std::memcpy(table + blk * 34, &d, 2);
    }
    void* mapped = nullptr;
    cudaHostGetDevicePointer(&mapped, host, 0);
    void* hot = nullptr;
    cudaMalloc(&hot, rb * NHOT);
    cudaMemcpy(hot, host, rb * NHOT, cudaMemcpyHostToDevice);
    std::vector<int32_t> tok((size_t) NT);
    const int32_t edge[] = {0, 1, (int32_t) NHOT - 1, (int32_t) NHOT, (int32_t) NHOT + 1, (int32_t) V - 1};
    for (int64_t i = 0; i < NT; ++i)
        tok[(size_t) i] = i < 6 ? edge[i] : (int32_t) (i % 2 ? rng() % NHOT : rng() % V);
    tok.back() = edge[3];
    int32_t* dtok = nullptr;
    float *da = nullptr, *db = nullptr;
    cudaMalloc((void**) &dtok, tok.size() * 4);
    cudaMalloc((void**) &da, (size_t) (NT * H) * 4);
    cudaMalloc((void**) &db, (size_t) (NT * H) * 4);
    cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
    basalt::kernels::iq_embed_rows(kQ80, mapped, rb, dtok, NT, H, da, s, hot, NHOT);
    basalt::kernels::iq_embed_rows(kQ80, mapped, rb, dtok, NT, H, db, s);
    cudaStreamSynchronize(s);
    std::vector<float> a((size_t) (NT * H)), b(a.size()), ref((size_t) H);
    cudaMemcpy(a.data(), da, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), db, b.size() * 4, cudaMemcpyDeviceToHost);
    const auto* tq = ggml_get_type_traits(GGML_TYPE_Q8_0);
    size_t vs_mapped = 0, vs_ref = 0;
    for (int64_t r = 0; r < NT; ++r) {
        tq->to_float(table + (size_t) tok[(size_t) r] * rb, ref.data(), H);
        vs_mapped += std::memcmp(&a[(size_t) (r * H)], &b[(size_t) (r * H)], (size_t) H * 4) != 0;
        vs_ref += std::memcmp(&a[(size_t) (r * H)], ref.data(), (size_t) H * 4) != 0;
    }
    std::printf("q8_0 embedding, %lld hot rows: %lld gathered rows, %zu differ from the mapped-only gather, %zu from ggml\n",
                (long long) NHOT, (long long) NT, vs_mapped, vs_ref);
    // Repeat the verified short gather across the grid.y limit, including both hot and cold ids in the tail.
    constexpr int64_t long_rows = 65537;
    std::vector<int32_t> long_ids((size_t) long_rows);
    for (int64_t r = 0; r < long_rows; ++r) long_ids[(size_t) r] = tok[(size_t) r % NT];
    int32_t* dlong_ids = nullptr;
    float* dlong = nullptr;
    size_t vs_short = 0;
    bool long_ok = cudaMalloc((void**) &dlong_ids, long_ids.size() * sizeof(int32_t)) == cudaSuccess &&
                   cudaMalloc((void**) &dlong, (size_t) (long_rows * H) * sizeof(float)) == cudaSuccess &&
                   cudaMemcpy(dlong_ids, long_ids.data(), long_ids.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice) == cudaSuccess;
    if (long_ok) {
        basalt::kernels::iq_embed_rows(kQ80, mapped, rb, dlong_ids, long_rows, H, dlong, s, hot, NHOT);
        long_ok = cudaStreamSynchronize(s) == cudaSuccess;
        for (int64_t r = 0; long_ok && r < long_rows; r += NT) {
            const int64_t count = (std::min)(NT, long_rows - r);
            const size_t bytes = (size_t) (count * H) * sizeof(float);
            long_ok = cudaMemcpy(b.data(), dlong + r * H, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (long_ok && std::memcmp(b.data(), a.data(), bytes) != 0) ++vs_short;
        }
    }
    cudaFree(dlong_ids);
    cudaFree(dlong);
    if (long_ok) {
        std::printf("q8_0 embedding: %lld rows, %zu blocks differ from the short gathers\n",
                    (long long) long_rows, vs_short);
    } else {
        std::printf("q8_0 embedding: long gather failed\n");
    }
    // per call: fresh ids each call (a hit in L2 would hide the PCIe read), rows 1 and 3
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int iters = 400;
    for (int T : {1, 3}) {
        for (int mode = 0; mode < 3; ++mode) {   // 0 mapped only, 1 hot copy with hot ids, 2 hot copy with cold ids
            std::vector<int32_t> ids((size_t) (iters * T));
            for (auto& v : ids) v = (int32_t) (mode == 1 ? rng() % NHOT : NHOT + rng() % (V - NHOT));
            int32_t* dids = nullptr;
            cudaMalloc((void**) &dids, ids.size() * 4);
            cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
            const void* h = mode == 0 ? nullptr : hot;
            for (int it = 0; it < 20; ++it) basalt::kernels::iq_embed_rows(kQ80, mapped, rb, dids + it * T, T, H, da, s, h, NHOT);
            cudaEventRecord(e0, s);
            for (int it = 0; it < iters; ++it)
                basalt::kernels::iq_embed_rows(kQ80, mapped, rb, dids + it * T, T, H, da, s, h, NHOT);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1000.0 * ms / iters;
            std::printf("  bench: embed rows %d, %-24s %6.2f us per call, %5.2f GB/s\n", T,
                        mode == 0 ? "mapped" : mode == 1 ? "hot copy, hot ids" : "hot copy, cold ids", us,
                        (double) (T * rb) / (us * 1e3));
            cudaFree(dids);
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(hot); cudaFree(dtok); cudaFree(da); cudaFree(db);
    cudaFreeHost(host);
    return vs_mapped || vs_ref || !long_ok || vs_short ? 1 : 0;
}

// MXFP4 down experts at the deepseek41 expert geometry (n_embd 5120, n_ff 2304 - the shape of DeepSeek-V4.1-Flash's
// MXFP4 layers), the CPU tier only:
//  (1) the dequantizer bit for bit against the format's own definition (e2m1 x 2^(e-128), all 255 scale exponents
//      and every code);
//  (2) ggml_vec_dot_mxfp4_q8_0 (both ISA builds) for block counts that run the two-block SIMD loop and its scalar
//      tail: against ggml's scalar fallback (the same integer sums - float order only) and against a double
//      reference of the dequantized weights against the dequantized Q8_0 activation;
//  (3) one native expert with IQ2_XXS gate/up and MXFP4 down (native_gu_rows / native_down_rows / the tier's
//      quantizers) against a double expert over ggml's dequantize_row_mxfp4 / dequantize_row_iq2_xxs weights:
//      3e-2 with the raw x and h (every format's activation rounding) and 1e-5 for the down rows against the
//      double expert on the CPU's own Q8_0-rounded h.
int check_mxfp4(int gu, int seed) {
    constexpr int64_t HD = 5120, FD = 2304;
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, GGML_TYPE_MXFP4, HD, FD, f, err)) {
        std::printf("mxfp4: %s\n", err.c_str());
        return 1;
    }
    const auto* tm = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const auto* tg = ggml_get_type_traits((ggml_type) gu);
    if (tm == nullptr || tg == nullptr || f.gu_act != GGML_TYPE_Q8_K) {
        std::printf("mxfp4: gate %s must be a Q8_K-activation format with a dequantizer\n",
                    ggml_type_name((ggml_type) gu));
        return 1;
    }
    // (1) dequantization, bit for bit, from the format definition: value = e2m1[c] x 2^(e - 127), the E8M0 scale;
    // exact in fp32 (the e2m1 values are a small integer times a power of two)
    {
        static const int kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};   // doubled e2m1
        std::mt19937 rng(4000 + seed);
        std::vector<uint8_t> blocks(255 * 17);
        for (int e = 0; e < 255; ++e) {   // 255 is the scale's NaN, as in engram_rows_test
            blocks[(size_t) e * 17] = (uint8_t) e;
            for (int j = 0; j < 16; ++j) blocks[(size_t) e * 17 + 1 + j] = (uint8_t) rng();
        }
        std::vector<float> got(255 * 32), want(255 * 32);
        tm->to_float(blocks.data(), got.data(), 255 * 32);
        for (int e = 0; e < 255; ++e) {
            const double d = std::ldexp(1.0, e - 128);   // 2^(e - 128) on the doubled table
            for (int j = 0; j < 32; ++j) {
                const uint8_t byte = blocks[(size_t) e * 17 + 1 + (j % 16)];
                const int c = j < 16 ? (byte & 0xf) : (byte >> 4);
                want[(size_t) e * 32 + j] = (float) ((double) kE2M1x2[c] * d);
            }
        }
        size_t differ = 0;
        for (size_t i = 0; i < want.size(); ++i) differ += std::memcmp(&got[i], &want[i], 4) != 0;
        std::printf("mxfp4 dequant: %zu of %zu values (all exponents 0..254, random codes) differ from the "
                    "definition  %s\n", differ, want.size(), differ ? "FAIL" : "bitwise ok");
        if (differ) ++failures;
    }
    // (2) the dot itself: several block counts x several rows, each ISA build, ggml's scalar fallback and a
    // double reference on the dequantized weights and the dequantized Q8_0 activation
    {
        const ggml_type_traits_cpu* isa[2] = {
            basalt::platform::kArm64 ? ggml_get_type_traits_cpu(GGML_TYPE_MXFP4) : x86_table(true, GGML_TYPE_MXFP4),
            (!basalt::platform::kArm64 && cpu::cpu_avx512_ok()) ? x86_table(false, GGML_TYPE_MXFP4) : nullptr};
        const char* isan[2] = {basalt::platform::kArm64 ? "neon" : "avx2", "avx512"};
        std::mt19937 rng(500 + seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        constexpr int kRows = 8;
        for (int i = 0; i < (basalt::platform::kArm64 ? 1 : 2); ++i) {
            if (isa[i] == nullptr) { std::printf("mxfp4 %-6s dot: not on this CPU\n", isan[i]); continue; }
            double worst_dbl = 0.0, worst_dbl_abs = 0.0;
            std::vector<float> gots, refs_v;
            for (int nb : {1, 2, 3, 5, 17, 72}) {   // odd counts end in the scalar tail of the last block
                const int n = nb * 32;
                const size_t rb = ggml_row_size(GGML_TYPE_MXFP4, n);
                std::vector<uint8_t> w((size_t) kRows * rb);
                for (auto& b : w) b = (uint8_t) rng();
                for (int r = 0; r < kRows; ++r)   // sane scale exponents (2^-11 .. 2^-4)
                    for (int blk = 0; blk < nb; ++blk) w[(size_t) r * rb + (size_t) blk * 17] = (uint8_t) (116 + rng() % 8);
                std::vector<float> x((size_t) n), wd((size_t) n);
                for (auto& v : x) v = nd(rng);
                std::vector<uint8_t> xq(ggml_row_size(GGML_TYPE_Q8_0, n));
                ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), xq.data(), 0, 1, n);
                std::vector<float> xqf((size_t) n);
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(xq.data(), xqf.data(), n);
                for (int r = 0; r < kRows; ++r) {
                    const uint8_t* row = w.data() + (size_t) r * ggml_row_size(GGML_TYPE_MXFP4, n);
                    tm->to_float(row, wd.data(), n);
                    float got = 0.f, refs = 0.f;
                    isa[i]->vec_dot(n, &got, 0, row, 0, xq.data(), 0, 1);
                    ggml_vec_dot_mxfp4_q8_0_ref(n, &refs, row, xq.data());
                    double want = 0.0, mag = 0.0;
                    for (int j = 0; j < n; ++j) {
                        const double t = (double) wd[(size_t) j] * xqf[(size_t) j];
                        want += t;
                        mag += std::fabs(t);
                    }
                    worst_dbl = std::max(worst_dbl, std::fabs((double) got - want) / (mag + 1e-30));
                    worst_dbl_abs = std::max(worst_dbl_abs, std::fabs((double) got - want));
                    gots.push_back(got);
                    refs_v.push_back(refs);
                }
            }
            const double e_ref = rel(gots, refs_v);   // float order only: the SIMD keeps its block sums in lanes
            const bool ok = e_ref < 1e-6 && worst_dbl < 1e-5;
            std::printf("mxfp4 %-6s dot, %zu dots at 1..72 blocks: vs ggml's scalar fallback rel %.2e max abs %.2e, "
                        "vs double on the dequantized row and Q8_0 act rel %.2e max abs %.2e  %s\n", isan[i],
                        gots.size(), e_ref, maxabs(gots, refs_v), worst_dbl, worst_dbl_abs, ok ? "ok" : "FAIL");
            if (!ok) ++failures;
        }
    }
    // (3) the native expert: IQ2_XXS (or IQ3_XXS) gate/up, MXFP4 down, at the model's geometry
    {
        std::mt19937 rng(900 + seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<uint8_t> blob(f.bytes);
        for (auto& b : blob) b = (uint8_t) rng();   // random IQ2_XXS / MXFP4 rows are all valid...
        for (int64_t r = 0; r < FD; ++r)            // ...but the gates' scales: finite halves where the block's d sits
            for (int64_t blk = 0; blk < HD / 256; ++blk) {
                const ggml_fp16_t d = ggml_fp32_to_fp16(((float) (rng() % 64) - 32.f) / 4096.f);
                const size_t at = (size_t) r * f.gu_row + (size_t) blk * (f.gu_row / (HD / 256));
                std::memcpy(blob.data() + at, &d, 2);
                std::memcpy(blob.data() + f.up_off + at, &d, 2);
            }
        for (int64_t r = 0; r < HD; ++r)   // down: sane MXFP4 scale exponents (2^-10 .. 2^-3)
            for (int64_t blk = 0; blk < FD / 32; ++blk)
                blob[f.down_off + (size_t) r * f.d_row + (size_t) blk * 17] = (uint8_t) (117 + rng() % 8);
        const int NT2 = 2;
        std::vector<float> x((size_t) NT2 * HD);
        for (auto& v : x) v = nd(rng);
        std::vector<std::vector<uint8_t>> act(NT2, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(NT2, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<std::vector<float>> ff(NT2, std::vector<float>(FD));
        std::vector<float> got((size_t) NT2 * HD), ref((size_t) NT2 * HD), ref_q((size_t) NT2 * HD);
        const void* a[NT2];
        const void* hp[NT2];
        float* ffp[NT2];
        float* op[NT2];
        for (int k = 0; k < NT2; ++k) {
            cpu::native_quant_act(f, x.data() + (size_t) k * HD, act[k].data());
            a[k] = act[k].data();
            ffp[k] = ff[k].data();
            hp[k] = hq[k].data();
            op[k] = got.data() + (size_t) k * HD;
        }
        cpu::native_gu_rows(f, blob.data(), a, NT2, ffp, 0, (int) FD);
        for (int k = 0; k < NT2; ++k) cpu::native_quant_h(f, ff[k].data(), hq[k].data());
        cpu::native_down_rows(f, blob.data(), hp, NT2, op, 0, (int) HD);
        std::vector<float> G((size_t) FD * HD), U((size_t) FD * HD), D((size_t) HD * FD);
        for (int64_t r = 0; r < FD; ++r) {
            tg->to_float(blob.data() + (size_t) r * f.gu_row, G.data() + (size_t) r * HD, HD);
            tg->to_float(blob.data() + f.up_off + (size_t) r * f.gu_row, U.data() + (size_t) r * HD, HD);
        }
        for (int64_t r = 0; r < HD; ++r)
            tm->to_float(blob.data() + f.down_off + (size_t) r * f.d_row, D.data() + (size_t) r * FD, FD);
        std::vector<float> hd((size_t) FD);
        for (int k = 0; k < NT2; ++k) {
            std::vector<float> h(FD);
            for (int64_t r = 0; r < FD; ++r) {
                double g = 0, u = 0;
                for (int64_t i = 0; i < HD; ++i) {
                    g += (double) G[(size_t) r * HD + i] * x[(size_t) k * HD + i];
                    u += (double) U[(size_t) r * HD + i] * x[(size_t) k * HD + i];
                }
                h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
            }
            for (int64_t r = 0; r < HD; ++r) {
                double o = 0;
                for (int64_t i = 0; i < FD; ++i) o += (double) D[(size_t) r * FD + i] * h[i];
                ref[(size_t) k * HD + r] = (float) o;
            }
            // the down rows against the double expert on the CPU's own h, rounded as the tier rounds it (Q8_0):
            // only float order is left
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(hq[k].data(), hd.data(), FD);
            for (int64_t r = 0; r < HD; ++r) {
                double o = 0;
                for (int64_t i = 0; i < FD; ++i) o += (double) D[(size_t) r * FD + i] * hd[i];
                ref_q[(size_t) k * HD + r] = (float) o;
            }
        }
        const double e = rel(got, ref), eq = rel(got, ref_q);
        const bool ok = e < 3e-2 && eq < 1e-5 && std::isfinite(e);
        std::printf("%s/mxfp4 at %lld x %lld blob %8zu  cpu rel %.2e max abs %.2e (down vs its own q8_0 h: "
                    "rel %.2e max abs %.2e)  %s\n",
                    ggml_type_name((ggml_type) gu), (long long) HD, (long long) FD, f.bytes, e, maxabs(got, ref),
                    eq, maxabs(got, ref_q), ok ? "ok" : "FAIL");
        if (!ok) ++failures;
        // microbench (informational, pass/fail stands on its own): the down rows at this shape, the same Q8_0 h,
        // one thread, 50 calls of the whole product: ggml's scalar fallback timed once, each SIMD build of the dot
        // against that one number.
        {
            const ggml_vec_dot_t simd[2] = {
                basalt::platform::kArm64 ? ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot
                                         : (cpu::cpu_avx2_ok() ? x86_table(true, GGML_TYPE_MXFP4)->vec_dot : nullptr),
                (!basalt::platform::kArm64 && cpu::cpu_avx512_ok()) ? x86_table(false, GGML_TYPE_MXFP4)->vec_dot : nullptr};
            const char* simd_n[2] = {basalt::platform::kArm64 ? "neon" : "avx2", "avx512"};
            const double dbytes = (double) (f.bytes - f.down_off);
            float sink = 0.0f;
            const int it = 50;
            const auto g0 = std::chrono::steady_clock::now();
            for (int t = 0; t < it; ++t)
                for (int64_t r = 0; r < HD; ++r) {
                    const uint8_t* dr = blob.data() + f.down_off + (size_t) r * f.d_row;
                    for (int k = 0; k < NT2; ++k) ggml_vec_dot_mxfp4_q8_0_ref((int) FD, &sink, dr, hp[k]);
                }
            const auto g1 = std::chrono::steady_clock::now();
            const double usg = std::chrono::duration<double, std::micro>(g1 - g0).count() / it;
            for (int i = 0; i < (basalt::platform::kArm64 ? 1 : 2); ++i) {
                if (simd[i] == nullptr) continue;
                const auto t0 = std::chrono::steady_clock::now();
                for (int t = 0; t < it; ++t)
                    for (int64_t r = 0; r < HD; ++r) {
                        const uint8_t* dr = blob.data() + f.down_off + (size_t) r * f.d_row;
                        for (int k = 0; k < NT2; ++k) simd[i]((int) FD, &sink, 0, dr, 0, hp[k], 0, 1);
                    }
                const auto t1 = std::chrono::steady_clock::now();
                const double usn = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
                std::printf("down %d tokens one thread: %s %.0f us (%.2f GB/s) vs ggml %.0f us (%.2f GB/s)\n",
                            NT2, simd_n[i], usn, dbytes / usn / 1e3, usg, dbytes / usg / 1e3);
            }
        }
    }
    // (4) MXFP4 gate/up + MXFP4 down with SiTU-GLU softcap (4.0, 25.0) at ERNIE 5.5's 2048 x 2048 latent geometry
    {
        constexpr int64_t HE = 2048, FE = 2048;
        cpu::NativeFmt fe;
        std::string er;
        if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, HE, FE, fe, er)) {
            std::printf("mxfp4/mxfp4: %s\n", er.c_str());
            ++failures;
        } else {
            fe.gate_softcap = 4.0f;
            fe.up_softcap = 25.0f;
            std::mt19937 rng(1200 + seed);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<uint8_t> blob(fe.bytes);
            for (auto& b : blob) b = (uint8_t) rng();
            for (size_t off : {(size_t) 0, fe.up_off, fe.down_off})
                for (int64_t r = 0; r < HE; ++r)
                    for (int64_t blk = 0; blk < FE / 32; ++blk)
                        blob[off + (size_t) r * fe.gu_row + (size_t) blk * 17] = (uint8_t) (117 + rng() % 8);
            const int NT2 = 2;
            std::vector<float> x((size_t) NT2 * HE);
            for (auto& v : x) v = nd(rng);
            std::vector<std::vector<uint8_t>> act(NT2, std::vector<uint8_t>(cpu::kNativeActBytes));
            std::vector<std::vector<uint8_t>> hq(NT2, std::vector<uint8_t>(cpu::kNativeHBytes));
            std::vector<std::vector<float>> ff(NT2, std::vector<float>(FE));
            std::vector<float> got((size_t) NT2 * HE), ref((size_t) NT2 * HE), ref_q((size_t) NT2 * HE);
            const void* a[NT2];
            const void* hp[NT2];
            float* ffp[NT2];
            float* op[NT2];
            for (int k = 0; k < NT2; ++k) {
                cpu::native_quant_act(fe, x.data() + (size_t) k * HE, act[k].data());
                a[k] = act[k].data();
                ffp[k] = ff[k].data();
                hp[k] = hq[k].data();
                op[k] = got.data() + (size_t) k * HE;
            }
            cpu::native_gu_rows(fe, blob.data(), a, NT2, ffp, 0, (int) FE);
            for (int k = 0; k < NT2; ++k) cpu::native_quant_h(fe, ff[k].data(), hq[k].data());
            cpu::native_down_rows(fe, blob.data(), hp, NT2, op, 0, (int) HE);
            std::vector<float> G((size_t) FE * HE), U((size_t) FE * HE), D((size_t) HE * FE);
            for (int64_t r = 0; r < FE; ++r) {
                tm->to_float(blob.data() + (size_t) r * fe.gu_row, G.data() + (size_t) r * HE, HE);
                tm->to_float(blob.data() + fe.up_off + (size_t) r * fe.up_row, U.data() + (size_t) r * HE, HE);
                tm->to_float(blob.data() + fe.down_off + (size_t) r * fe.d_row, D.data() + (size_t) r * FE, FE);
            }
            std::vector<float> hd((size_t) FE);
            for (int k = 0; k < NT2; ++k) {
                std::vector<float> h(FE);
                for (int64_t r = 0; r < FE; ++r) {
                    double g = 0, u = 0;
                    for (int64_t i = 0; i < HE; ++i) {
                        g += (double) G[(size_t) r * HE + i] * x[(size_t) k * HE + i];
                        u += (double) U[(size_t) r * HE + i] * x[(size_t) k * HE + i];
                    }
                    const double sg = (4.0 * std::tanh(g / 4.0)) * (1.0 / (1.0 + std::exp(-g)));
                    const double su = 25.0 * std::tanh(u / 25.0);
                    h[r] = (float) (sg * su);
                }
                for (int64_t r = 0; r < HE; ++r) {
                    double o = 0;
                    for (int64_t i = 0; i < FE; ++i) o += (double) D[(size_t) r * FE + i] * h[i];
                    ref[(size_t) k * HE + r] = (float) o;
                }
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(hq[k].data(), hd.data(), FE);
                for (int64_t r = 0; r < HE; ++r) {
                    double o = 0;
                    for (int64_t i = 0; i < FE; ++i) o += (double) D[(size_t) r * FE + i] * hd[i];
                    ref_q[(size_t) k * HE + r] = (float) o;
                }
            }
            const double e = rel(got, ref), eq = rel(got, ref_q);
            const bool ok = e < 3e-2 && eq < 1e-5 && std::isfinite(e);
            std::printf("mxfp4/mxfp4 (situ 4/25) at %lld x %lld blob %8zu  cpu rel %.2e max abs %.2e (down vs its own q8_0 h: "
                        "rel %.2e max abs %.2e)  %s\n",
                        (long long) HE, (long long) FE, fe.bytes, e, maxabs(got, ref), eq, maxabs(got, ref_q),
                        ok ? "ok" : "FAIL");
            if (!ok) ++failures;

            // Bitwise multi-token parity: mxfp4_{256,neon}_{gu,down}_rows at nt = 1..8 vs single-token ggml dot
            if (basalt::platform::kArm64 || basalt::kernels::cpu::cpu_avx2_ok()) {
                const int max_t = 8;
                std::vector<uint8_t> acts((size_t) max_t * fe.act_bytes);
                const void* ap[max_t];
                for (int t = 0; t < max_t; ++t) {
                    std::vector<float> xt((size_t) HE);
                    for (int i = 0; i < HE; ++i) xt[(size_t) i] = 0.25f * std::sin(0.017f * (t * 97 + i));
                    basalt::kernels::cpu::native_quant_act(fe, xt.data(), acts.data() + (size_t) t * fe.act_bytes);
                    ap[t] = acts.data() + (size_t) t * fe.act_bytes;
                }
                const basalt::kernels::cpu::SwiGlu glu{0.f, 4.f, 25.f};
                const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
                std::vector<float> ref_gu((size_t) max_t * FE), ref_dn((size_t) max_t * HE);
                for (int r = 0; r < FE; ++r) {
                    const uint8_t* gr = blob.data() + (size_t) r * fe.gu_row;
                    const uint8_t* ur = blob.data() + fe.up_off + (size_t) r * fe.gu_row;
                    for (int t = 0; t < max_t; ++t) {
                        float g = 0.f, u = 0.f;
                        tr->vec_dot((int) HE, &g, 0, gr, 0, ap[t], 0, 1);
                        tr->vec_dot((int) HE, &u, 0, ur, 0, ap[t], 0, 1);
                        ref_gu[(size_t) t * FE + r] = basalt::kernels::cpu::swiglu(glu, g, u);
                    }
                }
                for (int r = 0; r < HE; ++r) {
                    const uint8_t* dr = blob.data() + fe.down_off + (size_t) r * fe.d_row;
                    for (int t = 0; t < max_t; ++t) {
                        float v = 0.f;
                        tr->vec_dot((int) FE, &v, 0, dr, 0, ap[t], 0, 1);
                        ref_dn[(size_t) t * HE + r] = v;
                    }
                }
                for (int nt : {1, 2, 3, 5, 7, 8}) {
                    std::vector<float> g_base((size_t) nt * FE), d_base((size_t) nt * HE);
                    float *gp[max_t], *dp[max_t];
                    for (int t = 0; t < nt; ++t) {
                        gp[t] = g_base.data() + (size_t) t * FE;
                        dp[t] = d_base.data() + (size_t) t * HE;
                    }
                    if constexpr (basalt::platform::kArm64) {
                        basalt::kernels::cpu::mxfp4_neon_gu_rows(blob.data(), fe.gu_row, fe.up_off, (int) HE, glu, ap,
                                                                 nt, gp, 0, (int) FE);
                        basalt::kernels::cpu::mxfp4_neon_down_rows(blob.data() + fe.down_off, fe.d_row, (int) FE, ap,
                                                                   nt, dp, 0, (int) HE);
                        const bool n_ok = std::memcmp(g_base.data(), ref_gu.data(), (size_t) nt * FE * 4) == 0 &&
                                          std::memcmp(d_base.data(), ref_dn.data(), (size_t) nt * HE * 4) == 0;
                        std::printf("mxfp4_neon multi-token nt=%d: %s (bitwise vs ggml)\n", nt, n_ok ? "ok" : "FAIL");
                        if (!n_ok) ++failures;
                    } else {
                        basalt::kernels::cpu::mxfp4_256_gu_rows_base(blob.data(), fe.gu_row, fe.up_off, (int) HE, glu,
                                                                     ap, nt, gp, 0, (int) FE);
                        basalt::kernels::cpu::mxfp4_256_down_rows_base(blob.data() + fe.down_off, fe.d_row, (int) FE,
                                                                       ap, nt, dp, 0, (int) HE);
                        const bool b_ok = std::memcmp(g_base.data(), ref_gu.data(), (size_t) nt * FE * 4) == 0 &&
                                          std::memcmp(d_base.data(), ref_dn.data(), (size_t) nt * HE * 4) == 0;
                        bool v_ok = true;
                        if (basalt::kernels::cpu::cpu_avxvnni_ok()) {
                            std::vector<float> g_vnni((size_t) nt * FE), d_vnni((size_t) nt * HE);
                            for (int t = 0; t < nt; ++t) {
                                gp[t] = g_vnni.data() + (size_t) t * FE;
                                dp[t] = d_vnni.data() + (size_t) t * HE;
                            }
                            basalt::kernels::cpu::mxfp4_256_gu_rows_vnni(blob.data(), fe.gu_row, fe.up_off, (int) HE,
                                                                         glu, ap, nt, gp, 0, (int) FE);
                            basalt::kernels::cpu::mxfp4_256_down_rows_vnni(blob.data() + fe.down_off, fe.d_row,
                                                                           (int) FE, ap, nt, dp, 0, (int) HE);
                            v_ok = std::memcmp(g_vnni.data(), ref_gu.data(), (size_t) nt * FE * 4) == 0 &&
                                   std::memcmp(d_vnni.data(), ref_dn.data(), (size_t) nt * HE * 4) == 0;
                        }
                        std::printf("mxfp4_256 multi-token nt=%d: base=%s vnni=%s (bitwise vs ggml)\n",
                                    nt, b_ok ? "ok" : "FAIL", v_ok ? "ok" : "FAIL");
                        if (!b_ok || !v_ok) ++failures;
                    }
                }
            }
        }
    }
    return failures;
}

// Gemma 4's experts at its geometry (2816 wide, 704 inner, the GELU gate in tanh form): NVFP4 (the scale tail) and MXFP8
// (the down rows padded with zero columns to 768, whole 128-value blocks), each three ways: a double expert on
// ggml's to_float weights and unrounded activations, the CPU tier (native_gu_rows / native_down_rows, Q8_0 activations)
// and the GPU's grouped kernels (q8_1 activations). Each differs from the reference by its activation rounding (about
// 1e-2 relative); the two round alike and differ from each other by far less.
int check_gemma4(cudaStream_t s) {
    namespace K = basalt::kernels;
    constexpr int64_t GE = 2816, GF = 704;
    constexpr int GT = 3;
    int failures = 0;
    for (const int type : {(int) GGML_TYPE_NVFP4, (int) GGML_TYPE_MXFP8}) {
        const char* name = type == GGML_TYPE_NVFP4 ? "nvfp4" : "mxfp8";
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, type, GE, GF, f, err)) {
            std::printf("gemma4 %s: %s  FAIL\n", name, err.c_str());
            ++failures;
            continue;
        }
        f.gelu = true;
        K::NativeExpertLayout L = K::native_expert_layout(type, type, GE, GF);
        L.gelu = true;
        if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off || L.d_row != f.d_row) {
            std::printf("gemma4 %s: gpu layout %zu B (down row %zu) differs from the CPU's %zu B (%zu)  FAIL\n", name, L.bytes,
                        L.d_row, f.bytes, f.d_row);
            ++failures;
            continue;
        }
        // random weights at the pack's magnitudes; NVFP4's tail scales, MXFP8's per-expert scale folded in
        const int64_t FK = f.n_ffk;
        std::vector<uint8_t> blob(f.bytes, 0);
        std::mt19937 rng(29 + type);
        std::normal_distribution<float> nd(0.f, 1.f);
        const float sgu = type == GGML_TYPE_NVFP4 ? 4e-5f : 1.f, sd = type == GGML_TYPE_NVFP4 ? 9e-5f : 1.f;
        const auto* tt = ggml_get_type_traits((ggml_type) type);
        auto quant = [&](float scale, int64_t rows, int64_t cols, int64_t k, size_t row_bytes, uint8_t* dst) {
            std::vector<float> w((size_t) k, 0.f);
            for (int64_t r = 0; r < rows; ++r) {
                const float rs = 0.02f * (0.5f + (float) (r % 7) / 7.0f) / scale;
                for (int64_t c = 0; c < cols; ++c) w[(size_t) c] = rs * nd(rng);
                tt->from_float_ref(w.data(), dst + (size_t) r * row_bytes, k);
            }
        };
        quant(sgu, GF, GE, GE, f.gu_row, blob.data());
        quant(sgu, GF, GE, GE, f.up_row, blob.data() + f.up_off);
        quant(sd, GE, GF, FK, f.d_row, blob.data() + f.down_off);
        float sc[3] = {1.f, 1.f, 1.f};
        if (f.tail) {
            const float tail[4] = {sgu, sgu, sd, 0.f};
            std::memcpy(blob.data() + f.bytes - f.tail, tail, sizeof tail);
            std::memcpy(sc, tail, sizeof sc);
        }
        std::vector<float> G((size_t) GF * GE), U((size_t) GF * GE), D((size_t) GE * FK);
        for (int64_t r = 0; r < GF; ++r) {
            tt->to_float(blob.data() + r * f.gu_row, G.data() + r * GE, GE);
            tt->to_float(blob.data() + f.up_off + r * f.up_row, U.data() + r * GE, GE);
        }
        for (int64_t r = 0; r < GE; ++r) tt->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * FK, FK);
        std::vector<float> x((size_t) GT * GE);
        for (auto& v : x) v = nd(rng);
        // (a) the double reference
        std::vector<float> ref((size_t) GT * GE);
        for (int t = 0; t < GT; ++t) {
            std::vector<double> h((size_t) FK, 0.0);
            for (int64_t r = 0; r < GF; ++r) {
                double g = 0, u = 0;
                for (int64_t i = 0; i < GE; ++i) {
                    g += (double) G[r * GE + i] * x[t * GE + i];
                    u += (double) U[r * GE + i] * x[t * GE + i];
                }
                g *= sc[0];
                u *= sc[1];
                h[(size_t) r] = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
            }
            for (int64_t r = 0; r < GE; ++r) {
                double o = 0;
                for (int64_t i = 0; i < FK; ++i) o += (double) D[r * FK + i] * h[(size_t) i];
                ref[t * GE + r] = (float) (o * sc[2]);
            }
        }
        // (b) the CPU tier
        std::vector<float> got_c((size_t) GT * GE);
        {
            std::vector<std::vector<uint8_t>> act(GT, std::vector<uint8_t>(cpu::kNativeActBytes)), hq(GT, std::vector<uint8_t>(cpu::kNativeHBytes));
            std::vector<std::vector<float>> ff(GT, std::vector<float>((size_t) cpu::kNativeMaxFF, 0.f));
            const void* ap[GT];
            const void* hp[GT];
            float* fp[GT];
            float* op[GT];
            for (int t = 0; t < GT; ++t) {
                cpu::native_quant_act(f, x.data() + t * GE, act[t].data());
                ap[t] = act[t].data();
                hp[t] = hq[t].data();
                fp[t] = ff[t].data();
                op[t] = got_c.data() + t * GE;
            }
            cpu::native_gu_rows(f, blob.data(), ap, GT, fp, 0, (int) GF);
            for (int t = 0; t < GT; ++t) cpu::native_quant_h(f, ff[t].data(), hq[t].data());
            cpu::native_down_rows(f, blob.data(), hp, GT, op, 0, (int) GE);
        }
        // (c) the GPU
        std::vector<float> got_g((size_t) GT * GE);
        {
            const size_t scr_bytes = K::native_expert_scratch_bytes(GT, GF);
            uint8_t *dblob, *dxq, *dscr;
            float *dx, *dout;
            unsigned long long* dptr;
            int32_t *dstart, *dn, *didx;
            cudaMalloc((void**) &dblob, blob.size());
            cudaMalloc((void**) &dx, x.size() * 4);
            cudaMalloc((void**) &dxq, (size_t) GT * GE / 32 * 36);
            cudaMalloc((void**) &dscr, scr_bytes);
            cudaMalloc((void**) &dout, (size_t) GT * GE * 4);
            cudaMalloc((void**) &dptr, 8);
            cudaMalloc((void**) &dstart, 12);
            cudaMalloc((void**) &dn, 4);
            cudaMalloc((void**) &didx, GT * 4);
            cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            const unsigned long long p = (unsigned long long) dblob;
            const int32_t st[3] = {0, GT, GT}, one = 1, idx[GT] = {0, 1, 2};
            cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dstart, st, 12, cudaMemcpyHostToDevice);
            cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(didx, idx, GT * 4, cudaMemcpyHostToDevice);
            cudaMemset(dscr, 0, scr_bytes);
            K::quantize_q8_1_rows(dx, GT, GE, dxq, s);
            K::native_expert_grouped(L, dptr, dstart, dn, didx, didx, 1, GT, dxq, dscr, dout, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got_g.data(), dout, got_g.size() * 4, cudaMemcpyDeviceToHost);
            const cudaError_t ce = cudaGetLastError();
            for (void* q : {(void*) dblob, (void*) dx, (void*) dxq, (void*) dscr, (void*) dout, (void*) dptr, (void*) dstart,
                            (void*) dn, (void*) didx})
                cudaFree(q);
            if (ce != cudaSuccess) {
                std::printf("gemma4 %s: gpu %s  FAIL\n", name, cudaGetErrorString(ce));
                ++failures;
                continue;
            }
        }
        const double ec = rel(got_c, ref), eg = rel(got_g, ref), ecg = rel(got_c, got_g);
        // each path against the reference: its activation rounding (Q8_0 or q8_1 per 32 values, then H again), about 1e-2
        // here; the two paths against each other: the same roundings, so far closer
        const bool ok = ec < 3e-2 && eg < 3e-2 && ecg < 1e-4;
        std::printf("gemma4 %s/%s gelu %lldx%lld (down %lld): cpu vs ref rel %.2e, gpu vs ref %.2e, cpu vs gpu %.2e  %s\n", name,
                    name, (long long) GE, (long long) GF, (long long) FK, ec, eg, ecg, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    return failures;
}

// Nemotron-H's experts at Nemotron 3 Super's geometry (1024 wide, the latent width, 2688 inner), not gated: [up | down]
// blobs, h = relu(u)^2. NVFP4 (the tail {s_up, s_up, s_down, 0}) and the heretic pack's IQ4_XS up with IQ4_NL down, each
// three ways as check_gemma4 does: a double expert on ggml's to_float weights, the CPU tier and the GPU's grouped kernels.
int check_nemotronh(cudaStream_t s) {
    namespace K = basalt::kernels;
    constexpr int64_t NE = 1024, NF = 2688;
    constexpr int NTOK = 3;
    int failures = 0;
    for (const auto& [up_type, d_type] : {std::pair<int, int>{GGML_TYPE_NVFP4, GGML_TYPE_NVFP4}, {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL}}) {
        const char* name = up_type == GGML_TYPE_NVFP4 ? "nvfp4/nvfp4" : "iq4_xs/iq4_nl";
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(up_type, d_type, NE, NF, f, err)) {
            std::printf("nemotronh %s: %s  FAIL\n", name, err.c_str());
            ++failures;
            continue;
        }
        cpu::native_fmt_gateless(f, 0.f);
        K::NativeExpertLayout L = K::native_expert_layout(up_type, d_type, NE, NF);
        K::native_expert_gateless(L, 0.f);
        if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off || L.d_row != f.d_row || !L.relu2) {
            std::printf("nemotronh %s: gpu layout %zu B differs from the CPU's %zu B  FAIL\n", name, L.bytes, f.bytes);
            ++failures;
            continue;
        }
        std::vector<uint8_t> blob(f.bytes, 0);
        std::mt19937 rng(41 + up_type);
        std::normal_distribution<float> nd(0.f, 1.f);
        const bool nv = up_type == GGML_TYPE_NVFP4;
        const float su = nv ? 4e-5f : 1.f, sd = nv ? 9e-5f : 1.f;
        auto quant = [&](int type, float scale, int64_t rows, int64_t cols, size_t row_bytes, uint8_t* dst) {
            std::vector<float> w((size_t) cols);
            for (int64_t r = 0; r < rows; ++r) {
                const float rs = 0.05f * (0.5f + (float) (r % 7) / 7.0f) / scale;
                for (auto& v : w) v = rs * nd(rng);
                ggml_quantize_chunk((ggml_type) type, w.data(), dst + (size_t) r * row_bytes, 0, 1, cols);
            }
        };
        quant(up_type, su, NF, NE, f.gu_row, blob.data());
        quant(d_type, sd, NE, NF, f.d_row, blob.data() + f.down_off);
        float sc_u = 1.f, sc_d = 1.f;
        if (f.tail) {
            const float tail[4] = {su, su, sd, 0.f};
            std::memcpy(blob.data() + f.bytes - f.tail, tail, sizeof tail);
            sc_u = su;
            sc_d = sd;
        }
        std::vector<float> U((size_t) NF * NE), D((size_t) NE * NF);
        for (int64_t r = 0; r < NF; ++r) ggml_get_type_traits((ggml_type) up_type)->to_float(blob.data() + r * f.gu_row, U.data() + r * NE, NE);
        for (int64_t r = 0; r < NE; ++r)
            ggml_get_type_traits((ggml_type) d_type)->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * NF, NF);
        std::vector<float> x((size_t) NTOK * NE);
        for (auto& v : x) v = nd(rng);
        std::vector<float> ref((size_t) NTOK * NE);
        for (int t = 0; t < NTOK; ++t) {
            std::vector<double> h((size_t) NF, 0.0);
            for (int64_t r = 0; r < NF; ++r) {
                double u = 0;
                for (int64_t i = 0; i < NE; ++i) u += (double) U[r * NE + i] * x[t * NE + i];
                u = std::max(u * sc_u, 0.0);
                h[(size_t) r] = u * u;
            }
            for (int64_t r = 0; r < NE; ++r) {
                double o = 0;
                for (int64_t i = 0; i < NF; ++i) o += (double) D[r * NF + i] * h[(size_t) i];
                ref[t * NE + r] = (float) (o * sc_d);
            }
        }
        std::vector<float> got_c((size_t) NTOK * NE);
        {
            std::vector<std::vector<uint8_t>> act(NTOK, std::vector<uint8_t>(cpu::kNativeActBytes)), hq(NTOK, std::vector<uint8_t>(cpu::kNativeHBytes));
            std::vector<std::vector<float>> ff(NTOK, std::vector<float>((size_t) cpu::kNativeMaxFF, 0.f));
            const void* ap[NTOK];
            const void* hp[NTOK];
            float* fp[NTOK];
            float* op[NTOK];
            for (int t = 0; t < NTOK; ++t) {
                cpu::native_quant_act(f, x.data() + t * NE, act[t].data());
                ap[t] = act[t].data();
                hp[t] = hq[t].data();
                fp[t] = ff[t].data();
                op[t] = got_c.data() + t * NE;
            }
            cpu::native_gu_rows(f, blob.data(), ap, NTOK, fp, 0, (int) NF);
            for (int t = 0; t < NTOK; ++t) cpu::native_quant_h(f, ff[t].data(), hq[t].data());
            cpu::native_down_rows(f, blob.data(), hp, NTOK, op, 0, (int) NE);
        }
        std::vector<float> got_g((size_t) NTOK * NE);
        {
            const size_t scr_bytes = K::native_expert_scratch_bytes(NTOK, NF);
            uint8_t *dblob, *dxq, *dscr;
            float *dx, *dout;
            unsigned long long* dptr;
            int32_t *dstart, *dn, *didx;
            cudaMalloc((void**) &dblob, blob.size());
            cudaMalloc((void**) &dx, x.size() * 4);
            cudaMalloc((void**) &dxq, (size_t) NTOK * NE / 32 * 36);
            cudaMalloc((void**) &dscr, scr_bytes);
            cudaMalloc((void**) &dout, (size_t) NTOK * NE * 4);
            cudaMalloc((void**) &dptr, 8);
            cudaMalloc((void**) &dstart, 12);
            cudaMalloc((void**) &dn, 4);
            cudaMalloc((void**) &didx, NTOK * 4);
            cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            const unsigned long long p = (unsigned long long) dblob;
            const int32_t st[3] = {0, NTOK, NTOK}, one = 1, idx[NTOK] = {0, 1, 2};
            cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dstart, st, 12, cudaMemcpyHostToDevice);
            cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(didx, idx, NTOK * 4, cudaMemcpyHostToDevice);
            cudaMemset(dscr, 0, scr_bytes);
            K::quantize_q8_1_rows(dx, NTOK, NE, dxq, s);
            K::native_expert_grouped(L, dptr, dstart, dn, didx, didx, 1, NTOK, dxq, dscr, dout, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got_g.data(), dout, got_g.size() * 4, cudaMemcpyDeviceToHost);
            const cudaError_t ce = cudaGetLastError();
            for (void* q : {(void*) dblob, (void*) dx, (void*) dxq, (void*) dscr, (void*) dout, (void*) dptr, (void*) dstart,
                            (void*) dn, (void*) didx})
                cudaFree(q);
            if (ce != cudaSuccess) {
                std::printf("nemotronh %s: gpu %s  FAIL\n", name, cudaGetErrorString(ce));
                ++failures;
                continue;
            }
        }
        const double ec = rel(got_c, ref), eg = rel(got_g, ref), ecg = rel(got_c, got_g);
        // each path against the reference: its activation rounding, doubled by the square; the paths against each other:
        // the same input rounding (NVFP4: both q8 per 32 values) or ggml's Q8_K for the i-quants on the CPU
        const bool ok = ec < 5e-2 && eg < 5e-2 && ecg < (nv ? 1e-3 : 5e-2);
        std::printf("nemotronh %s relu2 %lldx%lld: cpu vs ref rel %.2e, gpu vs ref %.2e, cpu vs gpu %.2e  %s\n", name,
                    (long long) NE, (long long) NF, ec, eg, ecg, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    return failures;
}

}  // namespace native_expert_parity_test
