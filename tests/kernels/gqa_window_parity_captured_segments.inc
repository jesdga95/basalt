static void check_captured_segments(cudaStream_t S, int& fails) {
    // gqa_window_attn_segs with pos_dev != nullptr must derive the sliding-window chunk base on-device so a single
    // captured graph matches direct pos_dev == nullptr bitwise across ring wraparound, min_pos floors, and wide/int8.
    {
        constexpr int W_DF = 2048, CAP_DF = W_DF + 64, B_DF = 8, NH_DF = 32, NKV_DF = 4;
        const int64_t scr_cells = CAP_DF + 64;
        std::mt19937 rng_df(7771);
        std::vector<float> hq_df((size_t) B_DF * NH_DF * HD);
        std::vector<uint16_t> hk_df((size_t) CAP_DF * NKV_DF * HD), hv_df((size_t) CAP_DF * NKV_DF * HD);
        for (float& x : hq_df) x = ((int) (rng_df() & 2047) - 1024) / 512.0f;
        for (uint16_t& x : hk_df) x = basalt::kernels::f16_from_f32(((int) (rng_df() & 2047) - 1024) / 512.0f);
        for (uint16_t& x : hv_df) x = basalt::kernels::f16_from_f32(((int) (rng_df() & 2047) - 1024) / 512.0f);
        Cache8 q8_df;
        std::vector<uint16_t> deq_k, deq_v;
        quantize(hk_df, q8_df.k, q8_df.ks, deq_k);
        quantize(hv_df, q8_df.v, q8_df.vs, deq_v);
        q8_df.d.k = dev<int8_t>(q8_df.k.size());
        q8_df.d.v = dev<int8_t>(q8_df.v.size());
        q8_df.d.ks = dev<uint16_t>(q8_df.ks.size());
        q8_df.d.vs = dev<uint16_t>(q8_df.vs.size());
        ck(cudaMemcpy(q8_df.d.k, q8_df.k.data(), q8_df.k.size(), cudaMemcpyHostToDevice), "df cp k8");
        ck(cudaMemcpy(q8_df.d.v, q8_df.v.data(), q8_df.v.size(), cudaMemcpyHostToDevice), "df cp v8");
        ck(cudaMemcpy(q8_df.d.ks, q8_df.ks.data(), q8_df.ks.size() * 2, cudaMemcpyHostToDevice), "df cp ks8");
        ck(cudaMemcpy(q8_df.d.vs, q8_df.vs.data(), q8_df.vs.size() * 2, cudaMemcpyHostToDevice), "df cp vs8");

        float* dq_df = dev<float>(hq_df.size());
        uint16_t* dk_df = dev<uint16_t>(hk_df.size());
        uint16_t* dv_df = dev<uint16_t>(hv_df.size());
        float* dscr_df = dev<float>(basalt::kernels::gqa_decode_scratch_floats(scr_cells, B_DF, NH_DF, HD));
        float* do_ref = dev<float>(hq_df.size());
        float* do_dev = dev<float>(hq_df.size());
        uint16_t* do16_ref = dev<uint16_t>(hq_df.size());
        uint16_t* do16_dev = dev<uint16_t>(hq_df.size());
        int32_t* dpos_df = dev<int32_t>(1);
        ck(cudaMemcpy(dq_df, hq_df.data(), hq_df.size() * 4, cudaMemcpyHostToDevice), "df cp q");
        ck(cudaMemcpy(dk_df, hk_df.data(), hk_df.size() * 2, cudaMemcpyHostToDevice), "df cp k");
        ck(cudaMemcpy(dv_df, hv_df.data(), hv_df.size() * 2, cudaMemcpyHostToDevice), "df cp v");

        std::vector<float> a(hq_df.size()), b(hq_df.size());
        std::vector<uint16_t> a16(hq_df.size()), b16(hq_df.size());
        int pd_ok = 0, pd_tot = 0;
        double pd_ref_abs = 0, pd_ref_rel = 0;
        const auto run_suite = [&](const char* tag, int64_t min_pos, bool causal, bool block, bool wide_mode, bool use_i8,
                                   const std::vector<int64_t>& positions, bool check_double_last) {
            basalt::kernels::GqaWindowSeg cap_seg{};
            cap_seg.k_cache = use_i8 ? nullptr : dk_df;
            cap_seg.v_cache = use_i8 ? nullptr : dv_df;
            cap_seg.q8 = use_i8 ? q8_df.d : basalt::kernels::KvInt8{};
            cap_seg.pos0 = min_pos;
            cap_seg.T = B_DF;
            cap_seg.hi = min_pos + B_DF;
            cap_seg.window = W_DF;
            cap_seg.cap = CAP_DF;
            cap_seg.block = block;
            cap_seg.min_pos = min_pos;
            cap_seg.causal = causal;
            cap_seg.pos_dev = dpos_df;
            const int32_t init_p = (int32_t) min_pos;
            ck(cudaMemcpy(dpos_df, &init_p, 4, cudaMemcpyHostToDevice), "df cp init pos");
            basalt::kernels::gqa_window_attn_segs(dq_df, NH_DF, NKV_DF, HD, &cap_seg, 1, dscr_df, scr_cells, do_dev, S,
                                                  wide_mode, do16_dev);
            ck(cudaStreamSynchronize(S), "df warm");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal), "df cap begin");
            basalt::kernels::gqa_window_attn_segs(dq_df, NH_DF, NKV_DF, HD, &cap_seg, 1, dscr_df, scr_cells, do_dev, S,
                                                  wide_mode, do16_dev);
            ck(cudaStreamEndCapture(S, &graph), "df cap end");
            ck(cudaGraphInstantiate(&exec, graph, 0), "df cap inst");
            ck(cudaGraphDestroy(graph), "df cap destroy");

            for (size_t pi = 0; pi < positions.size(); ++pi) {
                const int64_t p0 = positions[pi];
                ++pd_tot;
                const int32_t p32 = (int32_t) p0;
                ck(cudaMemcpy(dpos_df, &p32, 4, cudaMemcpyHostToDevice), "df cp pos");
                basalt::kernels::GqaWindowSeg ref_seg = cap_seg;
                ref_seg.pos0 = p0;
                ref_seg.hi = p0 + B_DF;
                ref_seg.pos_dev = nullptr;
                ck(cudaMemsetAsync(do_ref, 0, hq_df.size() * 4, S), "z ref");
                ck(cudaMemsetAsync(do_dev, 0, hq_df.size() * 4, S), "z dev");
                ck(cudaMemsetAsync(do16_ref, 0, hq_df.size() * 2, S), "z ref16");
                ck(cudaMemsetAsync(do16_dev, 0, hq_df.size() * 2, S), "z dev16");
                basalt::kernels::gqa_window_attn_segs(dq_df, NH_DF, NKV_DF, HD, &ref_seg, 1, dscr_df, scr_cells, do_ref, S,
                                                      wide_mode, do16_ref);
                ck(cudaGraphLaunch(exec, S), "df graph launch");
                ck(cudaStreamSynchronize(S), "df sync");
                ck(cudaMemcpy(a.data(), do_ref, a.size() * 4, cudaMemcpyDeviceToHost), "rd a");
                ck(cudaMemcpy(b.data(), do_dev, b.size() * 4, cudaMemcpyDeviceToHost), "rd b");
                ck(cudaMemcpy(a16.data(), do16_ref, a16.size() * 2, cudaMemcpyDeviceToHost), "rd a16");
                ck(cudaMemcpy(b16.data(), do16_dev, b16.size() * 2, cudaMemcpyDeviceToHost), "rd b16");
                size_t diffs = 0, nonzero = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (!std::isfinite(b[i]) || std::memcmp(&a[i], &b[i], 4) != 0 || a16[i] != b16[i]) ++diffs;
                    if (std::isfinite(b[i]) && b[i] != 0.0f) ++nonzero;
                }
                if (diffs > 0 || nonzero == 0) {
                    std::printf("FAIL pos_dev %s causal=%d pos=%lld min_pos=%lld diffs=%zu nonzero=%zu\n", tag, (int) causal,
                                (long long) p0, (long long) min_pos, diffs, nonzero);
                    ++fails;
                } else {
                    ++pd_ok;
                }
                if (check_double_last && pi + 1 == positions.size()) {
                    for (int t = 0; t < B_DF; ++t) {
                        const int64_t lo = std::max<int64_t>(min_pos, p0 + (block ? 0 : t) - W_DF + 1);
                        const int64_t hi = causal ? p0 + t + 1 : p0 + B_DF;
                        for (int h = 0; h < NH_DF; ++h) {
                            const int kvh = h / (NH_DF / NKV_DF);
                            std::vector<double> sc((size_t) (hi - lo));
                            double mx = -1e300;
                            for (int64_t p = lo; p < hi; ++p) {
                                const size_t cell = (size_t) (p % CAP_DF);
                                double dot = 0;
                                for (int d = 0; d < HD; ++d)
                                    dot += (double) hq_df[((size_t) t * NH_DF + h) * HD + d] *
                                           h2f(hk_df[(cell * NKV_DF + kvh) * HD + d]);
                                sc[(size_t) (p - lo)] = dot / std::sqrt((double) HD);
                                mx = std::max(mx, sc[(size_t) (p - lo)]);
                            }
                            double sum = 0;
                            for (double& v : sc) { v = std::exp(v - mx); sum += v; }
                            for (int d = 0; d < HD; ++d) {
                                double acc = 0;
                                for (int64_t p = lo; p < hi; ++p) {
                                    const size_t cell = (size_t) (p % CAP_DF);
                                    acc += sc[(size_t) (p - lo)] * h2f(hv_df[(cell * NKV_DF + kvh) * HD + d]);
                                }
                                const double want = acc / sum;
                                const double err = std::fabs((double) b[((size_t) t * NH_DF + h) * HD + d] - want);
                                const double rel = err / std::max(std::fabs(want), 1e-2);
                                if (!(err <= pd_ref_abs)) pd_ref_abs = err;
                                if (!(rel <= pd_ref_rel)) pd_ref_rel = rel;
                            }
                        }
                    }
                }
            }
            ck(cudaGraphExecDestroy(exec), "df exec destroy");
        };

        const std::vector<int64_t> wrap_pos = {0, 1, 31, 32, 2040, 2047, 2048, 2078, 2079, 2080, 2208, 3500, 4096, 131072, 256000};
        const std::vector<int64_t> floor_pos = {130000, 130031, 130032, 131000, 132047, 132048, 132079, 132080, 135000, 256000};
        const std::vector<int64_t> wide_pos = {0, 2078, 2079, 2208, 131072, 256000};
        for (int causal = 0; causal <= 1; ++causal) {
            run_suite("plain", 0, causal != 0, false, false, false, wrap_pos, causal == 0);
            run_suite("floor", 130000, causal != 0, false, false, false, floor_pos, false);
        }
        run_suite("wide_fp16", 0, false, true, true, false, wide_pos, false);
        run_suite("wide_causal", 0, true, false, true, false, wide_pos, false);
        run_suite("wide_int8", 0, false, true, true, true, wide_pos, false);
        const bool ref_bad = !(pd_ref_abs <= 2e-3);
        std::printf("pos_dev captured sliding-window parity (0..256000, floor, wide fp16/int8): %d/%d bitwise equal; "
                    "pos=256000 vs double: max abs %.3g rel %.3g%s\n",
                    pd_ok, pd_tot, pd_ref_abs, pd_ref_rel, ref_bad ? "  FAIL" : "");
        if (ref_bad) ++fails;

        cudaFree(q8_df.d.k); cudaFree(q8_df.d.v); cudaFree(q8_df.d.ks); cudaFree(q8_df.d.vs);
        cudaFree(dq_df); cudaFree(dk_df); cudaFree(dv_df); cudaFree(dscr_df);
        cudaFree(do_ref); cudaFree(do_dev); cudaFree(do16_ref); cudaFree(do16_dev); cudaFree(dpos_df);
    }
}
