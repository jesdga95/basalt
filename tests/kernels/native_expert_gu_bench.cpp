// tests/kernels/native_expert_gu_bench.cpp - the gate/up half of the gateless MXFP4 expert (768 latent, 4,096 inner) over G groups of n
// entries, as a second card runs a decode or batch window's share: us a call (gate/up + SwiGLU alone, and all phases) over rotating
// cold blobs with the gate/up kernel that overlaps a warp's two row pairs off and on, and whether the rows are the same bits.
#include "native_expert_parity.hpp"

namespace native_expert_parity_test {

int bench_gu(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr int NB = 64, NBASE = 4, NCALL = 16, kMaxG = 144, kTok = 64;
    const int t39 = GGML_TYPE_MXFP4;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) {
        std::printf("gu bench: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, 16.f);
    auto L = basalt::kernels::native_expert_layout(t39, t39, GH, GF);
    basalt::kernels::native_expert_gateless(L, 16.f);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 0.05f);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::vector<std::vector<uint8_t>> base(NBASE, std::vector<uint8_t>(f.bytes));
    std::vector<float> row((size_t) std::max(GH, GF));
    for (auto& blob : base) {
        for (int64_t r = 0; r < GF; ++r) {
            for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
            tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
        }
        for (int64_t r = 0; r < GH; ++r) {
            for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
            tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
        }
    }
    std::vector<unsigned long long> ptrs(NB);
    for (int b = 0; b < NB; ++b) {
        void* p = nullptr;
        cudaMalloc(&p, f.bytes);
        cudaMemcpy(p, base[b % NBASE].data(), f.bytes, cudaMemcpyHostToDevice);
        ptrs[b] = (unsigned long long) p;
    }
    std::normal_distribution<float> xd(0.f, 4.f);
    std::vector<float> x((size_t) kTok * GH);
    for (auto& v : x) v = xd(rng);
    float *dx, *dout;
    void *dxq, *dscr;
    unsigned long long* dptr;
    int32_t *dstart, *dn, *ddst, *dtok;
    const int64_t cap_e = 10 * kTok;
    cudaMalloc((void**) &dx, x.size() * 4);
    cudaMalloc(&dxq, (size_t) kTok * GH / 32 * 36);
    cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(L, cap_e));
    cudaMalloc((void**) &dout, (size_t) cap_e * GH * 4);
    cudaMalloc((void**) &dptr, (size_t) NCALL * kMaxG * 8);
    cudaMalloc((void**) &dstart, (kMaxG + 2) * 4);
    cudaMalloc((void**) &dn, 4);
    cudaMalloc((void**) &ddst, cap_e * 4);
    cudaMalloc((void**) &dtok, cap_e * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    basalt::kernels::quantize_q8_1_rows(dx, kTok, GH, dxq, s);
    cudaStreamSynchronize(s);
    int failures = 0;
    const int variants[] = {0, 1};
    std::printf("gateless mxfp4 768x4096, G groups of n entries over R window rows, us a call (cold blobs): gate/up+relu2 | all\n"
                "   R   G n | grid |  overlap off: gu    all |  overlap on: gu    all | same bits\n");
    struct Case { int rows, groups, n; std::vector<int> gys; };
    const Case cases[] = {{1, 1, 1, {3}}, {1, 4, 1, {3}}, {1, 8, 1, {3}}, {4, 4, 1, {9}}, {4, 8, 2, {9}}, {4, 12, 3, {9}},
                          {32, 90, 2, {65}}, {64, 135, 3, {129}}};
    for (const Case& c : cases) {
        const int G = c.groups, n = c.n, pairs = 10 * c.rows;
        if (G * n > pairs || n > c.rows || G > kMaxG) continue;
        std::vector<unsigned long long> plan((size_t) NCALL * kMaxG, 0);
        for (int i = 0; i < NCALL; ++i)
            for (int g = 0; g < G; ++g) plan[(size_t) i * kMaxG + g] = ptrs[(i * G + g) % NB];
        std::vector<int32_t> st(kMaxG + 2, 0), tok(cap_e, 0), dst(cap_e, 0);
        for (int g = 0; g <= G; ++g) st[g] = g * n;
        for (int e = 0; e < G * n; ++e) tok[e] = e % n, dst[e] = e;
        cudaMemcpy(dptr, plan.data(), plan.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), cap_e * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), cap_e * 4, cudaMemcpyHostToDevice);
        for (const int gy_i : c.gys) {
        const int64_t gy = gy_i;
        auto call = [&](int i) {
            basalt::kernels::native_expert_grouped(L, dptr + (size_t) i * kMaxG, dstart, dn, ddst, dtok, pairs, pairs, dxq, dscr, dout, s, gy);
        };
        auto timed = [&](int phase) {
            basalt::kernels::native_expert_set_mode(-1, phase);
            cudaGraph_t g;
            cudaGraphExec_t ge;
            cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            for (int i = 0; i < NCALL; ++i) call(i);
            cudaStreamEndCapture(s, &g);
            cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
            cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            std::vector<double> ts;
            for (int rep = 0; rep < 7; ++rep) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0), cudaEventCreate(&e1);
                cudaEventRecord(e0, s);
                for (int k = 0; k < 2; ++k) cudaGraphLaunch(ge, s);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                ts.push_back(ms * 1000.0 / (2 * NCALL));
                cudaEventDestroy(e0), cudaEventDestroy(e1);
            }
            cudaGraphExecDestroy(ge), cudaGraphDestroy(g);
            basalt::kernels::native_expert_set_mode(-1, 0);
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };
        std::printf("  %2d %3d %d | %3lld |", c.rows, G, n, (long long) gy);
        std::vector<float> ref((size_t) G * n * GH), cur(ref.size());
        std::string bits;
        for (int v : variants) {
            basalt::kernels::native_grouped_set_gu_overlap(v == 1);
            const double t1 = timed(1), t0 = timed(0);
            cudaMemset(dout, 0, (size_t) cap_e * GH * 4);
            call(0);
            cudaStreamSynchronize(s);
            cudaMemcpy(cur.data(), dout, cur.size() * 4, cudaMemcpyDeviceToHost);
            if (v == 0) ref = cur;
            const bool same = std::memcmp(ref.data(), cur.data(), ref.size() * 4) == 0 && cudaGetLastError() == cudaSuccess;
            if (!same) ++failures;
            bits = same ? " equal" : " DIFFER";
            std::printf(" %7.1f %6.1f |", t1, t0);
        }
        basalt::kernels::native_grouped_set_gu_overlap(true);
        std::printf("%s\n", bits.c_str());

        }
    }
    return failures;
}

}  // namespace native_expert_parity_test
