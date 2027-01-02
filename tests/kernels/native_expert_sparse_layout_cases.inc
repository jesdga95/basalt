// After the column-major checks, reuse those allocations for three private resident experts.
int check_down_sectors(const SpExperts& X, cudaStream_t s) {
    using namespace cpu::sectors;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1;
    if (prop.major != 12 || prop.minor != 0 || prop.sharedMemPerBlockOptin < kParity) return 0;
    auto L = X.L;
    L.down_sectors = true;
    uint8_t* planes[3];
    for (int g = 0; g < 3; ++g) {
        auto* dst = reinterpret_cast<uint8_t*>(X.cm[g]);
        if (cudaMemcpy(dst, reinterpret_cast<void*>(X.rm[g]), L.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return 1;
        planes[g] = dst + L.down_off;
    }
    bool valid = false;
    if (!bk::resident_mxfp4(planes, 3, false, valid) || !valid) return 1;
    std::vector<uint8_t> original(kPlane), got(kPlane);
    const auto* src = reinterpret_cast<uint8_t*>(X.rm[0]) + L.down_off;
    if (cudaMemcpy(original.data(), src, kPlane, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(got.data(), planes[0], kPlane, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    if constexpr (basalt::platform::kX86) {
        if (cpu::cpu_avx512_ok()) {
            auto packed = original;
            if (!arrange(packed.data()) || packed != got) return 1;
        }
    }
    revert(got.data());
    if (got != original) return 1;

    // Ten routes per token select the paired lookup through width three. Exercise full
    // triples and partial tails, with sparse, zero and dense rows scattered in reverse.
    std::vector<float> prior[3][32];
    double worst_abs = 0, worst_rel = 0, worst_scaled = 0;
    for (int rows : {1, 2, 3, 4, 8, 16, 32}) {
        SpCall C(X.GH, X.GF, 10 * rows, 10 * rows, rows);
        C.tokens(sp_tokens(rows, X.GH, {0.9f, 100.f, -6.f, 0.5f}, 11), s);
        const std::vector<int> n = {rows, std::max(1, rows - 1), 1};
        std::vector<int32_t> tok, dst;
        for (int count : n)   // same seeded tokens, different positions as the window grows
            for (int i = count - 1; i >= 0; --i) tok.push_back(i);
        C.plan(X, n, tok);
        for (int i = C.E - 1; i >= 0; --i) dst.push_back(i);
        const size_t bytes = (size_t) C.E * X.GH * sizeof(float);
        if (cudaMemcpy(C.ddst, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
        std::vector<float> expected((size_t) C.E * X.GH), actual(expected.size());
        C.call(X.L, s);
        if (cudaStreamSynchronize(s) != cudaSuccess ||
            cudaMemcpy(expected.data(), C.dout, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        const auto hq = C.hq();
        for (bool chain : {true, false}) {
            if (cudaMemsetAsync(C.dout, 0xff, bytes, s) != cudaSuccess) return 1;
            const bool prev = bk::native_grouped_set_dependents(chain);
            C.call(L, s);
            bk::native_grouped_set_dependents(prev);
            if (cudaStreamSynchronize(s) != cudaSuccess ||
                cudaMemcpy(actual.data(), C.dout, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
            if (std::memcmp(expected.data(), actual.data(), bytes)) {
                std::printf("down sectors: mismatch at %d rows, chained=%d, max abs %.3e\n", rows, chain, maxabs(expected, actual));
                return 1;
            }
        }
        float *host = nullptr, *reply = nullptr;
        if (cudaHostAlloc((void**) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return 1;
        std::unique_ptr<float, decltype(&cudaFreeHost)> pinned(host, cudaFreeHost);
        if (cudaHostGetDevicePointer((void**) &reply, host, 0) != cudaSuccess) return 1;
        std::memset(host, 0xff, bytes);
        const bool prev = bk::native_grouped_set_dependents(false);
        C.call(L, s, reply);
        bk::native_grouped_set_dependents(prev);
        if (cudaStreamSynchronize(s) != cudaSuccess || std::memcmp(host, actual.data(), bytes)) {
            std::printf("down sectors: mapped reply differs at %d rows\n", rows);
            return 1;
        }
        for (int g = 0, e = 0; g < C.G; ++g) {
            for (int j = 0; j < n[g]; ++j, ++e) {
                const float* y = host + (size_t) dst[e] * X.GH;
                auto& first = prior[g][tok[e]];
                if (first.empty()) first.assign(y, y + X.GH);
                else if (std::memcmp(first.data(), y, X.GH * sizeof(float))) {
                    std::printf("down sectors: expert %d token %d changed at %d rows, position %d\n", g, tok[e], rows, j);
                    return 1;
                }
                double density = 0, peak = 0;
                const auto ref = sp_ref(X, g, hq.data() + (size_t) e * X.GF / 32 * 36, density);
                for (double v : ref) peak = std::max(peak, std::fabs(v));
                for (int64_t i = 0; i < X.GH; ++i) {
                    const double d = std::fabs(y[i] - ref[i]);
                    if (!std::isfinite(d) || (peak == 0 && d != 0)) return 1;
                    worst_abs = std::max(worst_abs, d);
                    if (ref[i] != 0) worst_rel = std::max(worst_rel, d / std::fabs(ref[i]));
                    if (peak != 0) worst_scaled = std::max(worst_scaled, d / peak);
                }
            }
        }
        if (rows == 2 || rows == 3) {
            // Replay DOWN alone on the same resident q8_1 rows. Count each expert's weights once per call.
            constexpr int calls = 32, replays = 8;
            const int phase = bk::native_expert_phase();
            bk::native_expert_set_mode(-1, 2);
            std::iota(dst.begin(), dst.end(), 0);
            if (cudaMemcpy(C.ddst, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
                return 1;
            // The compact path must deliver its result to the same pinned destination.
            const auto time_down = [&](bool mapped) {
                const auto* table = C.dptr + C.cap_g;
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                cudaEvent_t start = nullptr, end = nullptr;
                if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
                for (int i = 0; i < calls; ++i) {
                    bk::native_expert_grouped(L, table, C.dstart, C.dn, C.ddst, C.dtok, C.G, C.E, C.dxq, C.dscr,
                                              mapped ? reply : C.dout, s, 0, mapped);
                    if (!mapped) bk::scatter_rows_f32(C.dout, reply, C.ddst, C.E, X.GH, s);
                }
                float ms = 0;
                bool ok = cudaStreamEndCapture(s, &graph) == cudaSuccess &&
                          cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess &&
                          cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess &&
                          cudaGraphLaunch(exec, s) == cudaSuccess && cudaEventRecord(start, s) == cudaSuccess;
                for (int i = 0; ok && i < replays; ++i) ok = cudaGraphLaunch(exec, s) == cudaSuccess;
                ok = ok && cudaEventRecord(end, s) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
                     cudaEventElapsedTime(&ms, start, end) == cudaSuccess;
                if (start) cudaEventDestroy(start);
                if (end) cudaEventDestroy(end);
                if (exec) cudaGraphExecDestroy(exec);
                if (graph) cudaGraphDestroy(graph);
                if (ok) {
                    const double us = ms * 1000.0 / (calls * replays);
                    std::printf("warm DOWN %d rows, %d experts, %d entries, %s: %.3f us/call, %.1f logical GB/s\n",
                                rows, C.G, C.E, mapped ? "mapped sectors" : "sectors + scatter",
                                us, C.G * kPlane / (1000.0 * us));
                }
                return ok;
            };
            const bool saved = bk::native_grouped_set_dependents(false);
            const bool mapped_ok = time_down(false) && time_down(true);
            bk::native_grouped_set_dependents(saved);
            bk::native_expert_set_mode(-1, phase);
            if (!mapped_ok) return 1;
        }
    }
    std::printf("down sectors and mapped replies vs row-major max abs 0, relative 0, vs FP64 max abs %.3e, relative (nonzero) %.3e, "
                "relative to row peak %.3e\n", worst_abs, worst_rel, worst_scaled);
    if (worst_scaled > 1e-5) return 1;
    if (!bk::resident_mxfp4(planes, 3, true, valid) ||
        cudaMemcpy(got.data(), planes[0], kPlane, cudaMemcpyDeviceToHost) != cudaSuccess || got != original) return 1;
    // An unsupported final scale must signal rejection and survive rollback byte for byte.
    original[kPlane - 17] = 171;
    if (cudaMemset(planes[0] + kPlane - 17, 171, 1) != cudaSuccess ||
        !bk::resident_mxfp4(planes, 1, false, valid) || valid || !bk::resident_mxfp4(planes, 1, true, valid) ||
        cudaMemcpy(got.data(), planes[0], kPlane, cudaMemcpyDeviceToHost) != cudaSuccess || got != original) return 1;
    std::printf("down sectors 768x4096: bitwise equal to row-major at 1, 2, 3, 4, 8, 16 and 32 rows, rollback exact\n");
    return 0;
}

}  // namespace

// colmajor_down against the row-major kernels and an FP64 product of the same q8_1 rows: the full grouped call over
// G = 1, 12, 24, 35 groups of 1..12 entries, sparse, all-zero, dense and mixed tokens, chained (PDL) and plain, eager and
// through a CUDA graph; then the down kernel alone on crafted rows (one active column at 0, 31, the last).
int check_down_colmajor(cudaStream_t s) {
    int failures = 0;
    const int nlist[] = {1, 2, 3, 4, 5, 8, 12};
    for (const auto& [GH, GF] : {std::pair<int64_t, int64_t>{768, 4096}, {192, 4096}}) {
        SpExperts X(GH, GF, 8, 8, 21 + (int) GH);
        if (!X.ok) return failures + 1;
        constexpr int kTok = 48;
        const int64_t cap_g = 40, cap_e = 40 * 12;
        SpCall C(GH, GF, cap_g, cap_e, kTok);
        struct Kind { const char* name; std::vector<float> bias; };
        const Kind kinds[] = {{"sparse", {0.9f}}, {"zero", {100.f}}, {"dense", {-6.f}}, {"mixed", {0.9f, 100.f, -6.f, 0.5f}}};
        double worst_abs = 0, worst_rel = 0, worst_ref = 0, dens_sum = 0, kind_abs[4] = {}, kind_max[4] = {};
        int dens_n = 0;
        bool bits_ok = true, zero_ok = true, det_ok = true, hq_ok = true, chain_ok = true, alone_ok = true;
        for (const Kind& k : kinds) {
            const int ki = (int) (&k - kinds);
            C.tokens(sp_tokens(kTok, GH, k.bias, 7), s);
            for (const int G : {1, 12, 24, 35}) {
                std::vector<int> n;
                std::vector<int32_t> tok;
                for (int g = 0; g < G; ++g) n.push_back(nlist[(g + G) % 7]);
                if (G == 1) n = {12};
                for (int g = 0, e = 0; g < G; ++g)
                    for (int i = 0; i < n[g]; ++i, ++e) tok.push_back((e * 7 + g) % kTok);
                C.plan(X, n, tok);
                std::vector<float> ref_out, cm_out[2];
                std::vector<uint8_t> hq_rm, hq_cm;
                for (const bool chain : {true, false}) {
                    const bool prev = bk::native_grouped_set_dependents(chain);
                    if (chain) {
                        C.call(X.L, s);
                        ref_out = C.out();
                        hq_rm = C.hq();
                    }
                    C.call(X.Lc, s);
                    cm_out[chain] = C.out();
                    if (chain) hq_cm = C.hq();
                    C.call(X.Lc, s);   // again: the same bits
                    det_ok = det_ok && C.out() == cm_out[chain];
                    bk::native_grouped_set_dependents(prev);
                }
                chain_ok = chain_ok && std::memcmp(cm_out[0].data(), cm_out[1].data(), cm_out[0].size() * 4) == 0;
                hq_ok = hq_ok && hq_rm == hq_cm;
                const std::vector<float>& got = cm_out[1];
                double scale = 1e-30;
                for (float v : ref_out) scale = std::max(scale, (double) std::fabs(v));
                for (size_t i = 0; i < got.size(); ++i) {
                    const double d = std::fabs((double) got[i] - ref_out[i]);
                    worst_abs = std::max(worst_abs, d);
                    kind_abs[ki] = std::max(kind_abs[ki], d);
                    kind_max[ki] = std::max(kind_max[ki], std::fabs((double) ref_out[i]));
                    worst_rel = std::max(worst_rel, d / scale);
                    if (std::isnan(got[i]) || (k.bias[0] == 100.f && got[i] != 0.0f)) zero_ok = false;
                }
                for (int e = 0; e < std::min(C.E, 6); ++e) {   // FP64 over the rows the kernels read
                    int g = 0;
                    for (int acc = n[0]; acc <= e; acc += n[++g]) {}
                    double dens = 0;
                    const std::vector<double> r = sp_ref(X, g % 8, hq_cm.data() + (size_t) e * GF / 32 * 36, dens);
                    dens_sum += dens, ++dens_n;
                    double sc = 1e-30;
                    for (double v : r) sc = std::max(sc, std::fabs(v));
                    for (int64_t i = 0; i < GH; ++i)
                        worst_ref = std::max(worst_ref, std::fabs(got[(size_t) e * GH + i] - r[i]) / (sc > 1e-20 ? sc : 1.0));
                }
                if (G == 1) {   // an entry alone: the same bits as beside the other eleven
                    std::vector<int32_t> one = {tok[5]};
                    C.plan(X, {1}, one);
                    C.call(X.Lc, s);
                    const std::vector<float> a = C.out();
                    alone_ok = alone_ok && std::memcmp(a.data(), got.data() + 5 * GH, GH * 4) == 0;
                }
            }
        }
        // a CUDA graph of the chained and plain call, replayed: the eager bits
        for (const bool chain : {true, false}) {
            const bool prev = bk::native_grouped_set_dependents(chain);
            std::vector<int> n;
            std::vector<int32_t> tok;
            for (int g = 0; g < 35; ++g) n.push_back(nlist[g % 7]);
            for (int e = 0; e < 35 * 12; ++e) tok.push_back(e % kTok);
            tok.resize(std::accumulate(n.begin(), n.end(), 0));
            C.tokens(sp_tokens(kTok, GH, {0.9f, -1.f}, 9), s);
            C.plan(X, n, tok);
            C.call(X.Lc, s);
            const std::vector<float> eager = C.out();
            cudaMemset(C.dout, 0, (size_t) C.E * GH * 4);
            cudaGraph_t gph;
            cudaGraphExec_t ge;
            cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            C.call(X.Lc, s);
            cudaStreamEndCapture(s, &gph);
            cudaGraphInstantiate(&ge, gph, nullptr, nullptr, 0);
            for (int i = 0; i < 3; ++i) cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            bits_ok = bits_ok && C.out() == eager;
            cudaGraphExecDestroy(ge), cudaGraphDestroy(gph);
            bk::native_grouped_set_dependents(prev);
        }
        const bool err = cudaGetLastError() != cudaSuccess;
        std::printf("down colmajor %lldx%lld: max abs vs row-major (largest output) by kind: sparse %.2e (%.3g), zero %.2e, "
                    "dense %.2e (%.3g), mixed %.2e (%.3g)\n", (long long) GH, (long long) GF, kind_abs[0], kind_max[0],
                    kind_abs[1], kind_abs[2], kind_max[2], kind_abs[3], kind_max[3]);
        std::printf("down colmajor %lldx%lld: vs row-major max abs %.2e (%.2e of the largest output), vs FP64 %.2e; codes "
                    "nonzero %.1f%%; q8_1 rows %s; all-zero rows %s; reruns %s; chained = plain %s; alone %s; graph %s\n",
                    (long long) GH, (long long) GF, worst_abs, worst_rel, worst_ref, 100.0 * dens_sum / std::max(dens_n, 1),
                    hq_ok ? "equal" : "DIFFER", zero_ok ? "exactly 0" : "NOT ZERO", det_ok ? "bitwise equal" : "DIFFER",
                    chain_ok ? "bitwise" : "DIFFER", alone_ok ? "bitwise equal" : "DIFFER", bits_ok ? "bitwise equal" : "DIFFER");
        if (worst_rel > 1e-5 || worst_ref > 1e-5 || !hq_ok || !zero_ok || !det_ok || !chain_ok || !alone_ok || !bits_ok || err)
            ++failures;

        // the down kernel alone (phase 2) on crafted q8_1 rows and masks: one active column, none, and random codes
        {
            const int ng = (int) (GF / 32);
            const int ne = 12;
            std::vector<int> n = {1, 2, 3, 4, 2};   // 12 entries
            std::vector<int32_t> tok(ne, 0);
            C.plan(X, n, tok);
            std::mt19937 rng(3);
            std::uniform_int_distribution<int> qd(-127, 127);
            std::uniform_real_distribution<float> ud(0.f, 1.f);
            double worst = 0, worst_r = 0;
            bool single_ok = true;
            for (const int col : {0, 31, (int) GF - 1, -1, -2}) {   // -1: no column, -2: random 18% codes
                std::vector<uint8_t> hq((size_t) ne * ng * 36, 0);
                std::vector<uint32_t> mask((size_t) ne * ng, 0);
                for (int e = 0; e < ne; ++e)
                    for (int cg = 0; cg < ng; ++cg) {
                        uint8_t* b = hq.data() + ((size_t) e * ng + cg) * 36;
                        const uint16_t dh = 0x2266;   // ~0.0125
                        std::memcpy(b, &dh, 2);
                        for (int c = 0; c < 32; ++c) {
                            int q = 0;
                            if (col == -2) q = ud(rng) < 0.18f ? qd(rng) : 0;
                            else if (col >= 0 && cg * 32 + c == col) q = (e % 2) ? -127 : 127;
                            b[4 + c] = (uint8_t) (int8_t) q;
                            if (q) mask[(size_t) e * ng + cg] |= 1u << c;
                        }
                    }
                cudaMemcpy((uint8_t*) C.dscr + 3 * C.fa(), hq.data(), hq.size(), cudaMemcpyHostToDevice);
                cudaMemcpy((uint8_t*) C.dscr + 2 * C.fa(), mask.data(), mask.size() * 4, cudaMemcpyHostToDevice);
                bk::native_expert_set_mode(-1, 2);
                C.call(X.L, s);
                const std::vector<float> a = C.out();
                C.call(X.Lc, s);
                const std::vector<float> b = C.out();
                bk::native_expert_set_mode(-1, 0);
                for (int e = 0, g = 0, acc = n[0]; e < ne; ++e) {
                    if (e >= acc) acc += n[++g];
                    double dens = 0;
                    const std::vector<double> r = sp_ref(X, g % 8, hq.data() + (size_t) e * ng * 36, dens);
                    for (int64_t i = 0; i < GH; ++i) {
                        const double gv = b[(size_t) e * GH + i];
                        worst = std::max(worst, std::fabs(gv - a[(size_t) e * GH + i]));
                        worst_r = std::max(worst_r, std::fabs(gv - r[i]));
                        if (col == -1 && gv != 0.0) single_ok = false;
                        if (col >= 0 && gv != (float) r[i]) single_ok = false;   // one product: exact
                    }
                }
            }
            std::printf("down colmajor %lldx%lld alone on crafted rows (one column at 0, 31, %lld; none; random 18%%): max abs "
                        "%.2e vs row-major, %.2e vs FP64; one column and none %s\n", (long long) GH, (long long) GF,
                        (long long) GF - 1, worst, worst_r, single_ok ? "exact" : "NOT EXACT");
            if (worst > 1e-5 || worst_r > 1e-5 || !single_ok || cudaGetLastError() != cudaSuccess) ++failures;
        }
        if (GH == 768) failures += check_down_sectors(X, s);
    }
    return failures;
}
