// The second card's STQ products over a mixed-rate PAIR1 layer at the real geometry: the same experts the main card
// would run fused (<= 24 rows) or FP16-dequant + GEMM (> 24 rows), some of their blobs on the peer card, some in
// pinned RAM, against the single-card reference over the same blobs. Skips cleanly without a second card.
void test_stq_peer_prefill(dstest::Verdict& v) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("stq peer prefill: skipped, no second card\n");
        return;
    }
    constexpr int T2 = 96;
    constexpr float kLimit2 = 10.0f;
    // six experts mixing PAIR1 rates 24/28/36: small fused rows (8, 24, 16) and large GEMM rows (64, 128, 32),
    // blobs on the peer card and in pinned RAM
    const auto p1 = [](int n) { return kc::kStqPairTypeBase + (n - 24) / 2; };
    struct PExp {
        int gu_t, d_t, rows;
        bool on_peer;
    };
    const PExp pex[6] = {
        {p1(24), p1(24), 8, true},    {p1(28), p1(28), 24, false}, {p1(36), p1(24), 64, true},
        {p1(24), p1(36), 128, false}, {p1(36), p1(36), 16, false}, {p1(28), p1(28), 32, true},
    };
    std::mt19937 rng2(4321);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.25f, 4.0f);
    struct PE {
        kg::NativeExpertLayout L;
        std::vector<uint8_t> blob;              // the host copy both placements and the reference upload from
        const uint8_t* peer_blob = nullptr;     // on GPU 1 when on_peer
        const uint8_t* pin_blob = nullptr;      // pinned host RAM when !on_peer
        std::vector<int32_t> tok;
        int64_t row_off = 0;
    };
    std::vector<PE> pes(6);
    int64_t total_rows = 0;
    uint64_t max_blob = 0;
    for (int i = 0; i < 6; ++i) {
        PE& pe = pes[(size_t) i];
        pe.L = kg::exl3_expert_layout(pex[i].gu_t, pex[i].d_t, H, FF);
        pe.blob.resize(pe.L.bytes);
        // trellis bytes: the codebook's masks fix the exponent of every decoded weight, so any bytes decode to
        // finite fp16 - random bytes are valid, deterministic weights
        for (uint8_t& b : pe.blob) b = (uint8_t) byte_d(rng2);
        // the blob's six fp16 vectors (the suh/svh scales): small finite values
        {
            std::vector<__half> vec(kc::exl3_vec_bytes(H, FF) / 2);
            for (__half& h : vec) h = __float2half(scale_d(rng2));
            std::memcpy(pe.blob.data() + (pe.L.bytes - kc::exl3_vec_bytes(H, FF)), vec.data(),
                        vec.size() * sizeof(__half));
        }
        pe.tok.resize((size_t) pex[i].rows);
        for (int r = 0; r < pex[i].rows; ++r) pe.tok[(size_t) r] = (int32_t) ((i * 37 + r * 13) % T2);
        pe.row_off = total_rows;
        total_rows += pex[i].rows;
        max_blob = std::max<uint64_t>(max_blob, pe.L.bytes);
        if (pex[i].on_peer) {
            check(cudaSetDevice(1), "set device 1");
            check(cudaMalloc((void**) &pe.peer_blob, pe.L.bytes), "peer blob alloc");
            check(cudaMemcpy((void*) pe.peer_blob, pe.blob.data(), pe.L.bytes, cudaMemcpyHostToDevice), "peer blob copy");
        } else {
            check(cudaMallocHost((void**) &pe.pin_blob, pe.L.bytes), "pinned blob alloc");
            std::memcpy((void*) pe.pin_blob, pe.blob.data(), pe.L.bytes);
        }
    }
    check(cudaSetDevice(0), "set device 0");

    cudaStream_t st2;
    check(cudaStreamCreate(&st2), "peer test stream");
    const std::vector<float> x2 = dstest::randn((size_t) T2 * H, 99);
    Dev<float> dx2(x2), ref_out((size_t) total_rows * H), ref_f16_out((size_t) total_rows * H),
        peer_out((size_t) total_rows * H);
    Dev<uint16_t> dx2_f16((size_t) T2 * H);
    cast_f32_to_f16(dx2.p, dx2_f16.p, (int64_t) T2 * H, st2);
    std::vector<int32_t> tok_all, ident((size_t) total_rows);
    for (int64_t i = 0; i < total_rows; ++i) ident[(size_t) i] = (int32_t) i;
    for (const PE& pe : pes) tok_all.insert(tok_all.end(), pe.tok.begin(), pe.tok.end());
    Dev<int32_t> dtok_all(tok_all), dident(ident);

    // the single-card reference over the same blobs: fused STQ-PAIR1 block-MMA for all PAIR1 experts (matching the
    // single-card prompt path), plus a legacy FP16-dequant + cuBLAS cross-check on the large experts
    cublasHandle_t blas2 = nullptr;
    v.expect(cublasCreate(&blas2) == CUBLAS_STATUS_SUCCESS, "cublasCreate in the peer parity test");
    v.expect(cublasSetStream(blas2, st2) == CUBLAS_STATUS_SUCCESS, "cublasSetStream in the peer parity test");
    const int64_t max_large = 128;
    Dev<uint16_t> dq_gu2((size_t) 2 * FF * H), dq_dn2((size_t) H * FF), xq1_2((size_t) max_large * H),
        xq2_2((size_t) max_large * FF);
    Dev<float> gu2((size_t) max_large * 2 * FF), legacy_out((size_t) total_rows * H);
    void* stq_scr2 = nullptr;
    check(cudaMalloc(&stq_scr2, basalt::prefill::stq::scratch_bytes(max_large, 1, H, FF)), "peer test stq scratch");
    const float one = 1.0f, zero = 0.0f;
    for (int i = 0; i < 6; ++i) {
        const PE& pe = pes[(size_t) i];
        const int rows = pex[i].rows;
        uint8_t* blob0 = nullptr;
        check(cudaMalloc(&blob0, pe.L.bytes), "reference blob alloc");
        check(cudaMemcpy(blob0, pe.blob.data(), pe.L.bytes, cudaMemcpyHostToDevice), "reference blob upload");
        basalt::prefill::stq::Batch sb;
        sb.n = 1;
        sb.ex[0] = basalt::prefill::stq::make_expert(pe.L.gu_type, pe.L.gu_type, pe.L.d_type, H, FF, blob0);
        sb.row0[0] = (int32_t) pe.row_off;
        sb.n_rows[0] = rows;
        basalt::prefill::stq::RunArgs sa;
        sa.n_embd = H;
        sa.n_ff = FF;
        sa.cap_rows = max_large;
        sa.max_group = 1;
        sa.x = dx2.p;
        sa.x_f16 = nullptr;
        sa.src_ids = dtok_all.p;
        sa.dm = ref_out.p;
        sa.scratch = stq_scr2;
        sa.swiglu_limit = kLimit2;
        basalt::prefill::stq::run(sb, sa, st2);
        sa.x = nullptr;
        sa.x_f16 = dx2_f16.p;
        sa.dm = ref_f16_out.p;
        basalt::prefill::stq::run(sb, sa, st2);
        if (rows > 24) {
            kg::exl3_dequant_gu_f16(pe.L, blob0, dq_gu2.p, st2);
            kg::exl3_dequant_down_f16(pe.L, blob0, dq_dn2.p, st2);
            gather_f32_to_f16(dx2.p, dtok_all.p + pe.row_off, xq1_2.p, rows, H, st2);
            v.expect(cublasGemmEx(blas2, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, rows, H, &one, dq_gu2.p, CUDA_R_16F, H,
                                  xq1_2.p, CUDA_R_16F, H, &zero, gu2.p, CUDA_R_32F, 2 * FF, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                     "reference gate/up GEMM");
            swiglu_interleaved_clamped_f16(gu2.p, xq2_2.p, rows, FF, kLimit2, st2);
            v.expect(cublasGemmEx(blas2, CUBLAS_OP_T, CUBLAS_OP_N, H, rows, FF, &one, dq_dn2.p, CUDA_R_16F, FF,
                                  xq2_2.p, CUDA_R_16F, FF, &zero, legacy_out.p + (size_t) pe.row_off * H, CUDA_R_32F, H,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                     "reference down GEMM");
        }
        check(cudaStreamSynchronize(st2), "reference expert sync");
        check(cudaFree(blob0), "reference blob free");
    }
    check(cudaStreamSynchronize(st2), "peer reference sync");
    {
        const std::vector<float> ref_v = ref_out.down(), leg_v = legacy_out.down();
        double se = 0.0, sr = 0.0, max_abs = 0.0;
        for (int i = 0; i < 6; ++i)
            if (pex[i].rows > 24)
                for (size_t j = (size_t) pes[(size_t) i].row_off * H;
                     j < (size_t) (pes[(size_t) i].row_off + pex[i].rows) * H; ++j) {
                    const double d = dstest::abs_diff(ref_v[j], leg_v[j]);
                    max_abs = std::max(max_abs, d);
                    se += d * d;
                    sr += (double) leg_v[j] * (double) leg_v[j];
                }
        const double rms_rel = std::sqrt(se / std::fmax(sr, 1e-300));
        std::printf("stq pair1 vs legacy fp16+cuBLAS (large): max abs %.2e rms rel %.2e\n", max_abs, rms_rel);
        v.expect(rms_rel < 5e-3, "fused PAIR1 matches legacy FP16+cuBLAS reference");
    }

    // the second card over the same experts: run() + join() into the main card's row block
    StqPeerPrefill sp;
    StqPeerPrefill::Dims dims;
    dims.main_device = 0;
    dims.peer_device = 1;
    dims.n_embd = H;
    dims.n_ff = FF;
    dims.max_tokens = T2;
    dims.max_rows = total_rows;
    dims.max_blob_bytes = max_blob;
    dims.peer_reserve_bytes = 0;
    dims.enable_reduce = true;
    std::vector<StqPeerPrefill::Expert> pex_meta;
    for (int i = 0; i < 6; ++i) {
        const PE& pe = pes[(size_t) i];
        StqPeerPrefill::Expert xe;
        xe.blob = pex[i].on_peer ? pe.peer_blob : pe.pin_blob;
        xe.on_peer = pex[i].on_peer;
        xe.L = pe.L;
        xe.ebytes = pe.L.bytes;
        xe.tok = pe.tok.data();
        xe.n = pex[i].rows;
        xe.out_off = pe.row_off;
        pex_meta.push_back(xe);
    }
    // the largest difference over the rows of the large experts, or of the small ones: those take the fused kernel, which
    // gives the same bits on every card, so the wide bound of two different cards is not for them
    const auto rows_diff = [&](const std::vector<float>& got, const std::vector<float>& ref, bool large) {
        double m = 0.0;
        for (const auto& xe : pex_meta)
            if ((xe.n > prefillp::kStqPeerFusedRows) == large)
                for (size_t i = (size_t) xe.out_off * H; i < (size_t) (xe.out_off + xe.n) * H; ++i)
                    m = std::max(m, dstest::abs_diff(got[i], ref[i]));
        return m;
    };
    {
        const std::vector<float> ref32 = ref_out.down(), ref16 = ref_f16_out.down();
        double se = 0.0, sr = 0.0, max_abs = 0.0;
        for (size_t j = 0; j < ref32.size(); ++j) {
            const double d = dstest::abs_diff(ref16[j], ref32[j]);
            max_abs = std::max(max_abs, d);
            se += d * d;
            sr += (double) ref32[j] * (double) ref32[j];
        }
        const double rms_rel = std::sqrt(se / std::fmax(sr, 1e-300));
        std::printf("stq pair1 fp16-x vs fp32-x: max abs %.2e rms rel %.2e\n", max_abs, rms_rel);
        v.expect(rms_rel < 5e-3, "fused PAIR1 FP16-x matches FP32-x reference");
    }
    std::string perr;
    const bool opened = sp.open(dims, perr);
    if (!opened) std::printf("StqPeerPrefill open failed: %s\n", perr.c_str());
    v.expect(opened, "StqPeerPrefill open");
    if (opened) {
        for (int pass = 0; pass < 2; ++pass) {   // a second back-to-back call verifies stream/event reuse
            if (!sp.run(dx2.p, T2, kLimit2, pex_meta, peer_out.p, st2, perr)) {
                std::printf("StqPeerPrefill run failed: %s\n", perr.c_str());
                v.expect(false, "StqPeerPrefill run");
                break;
            }
            if (!sp.join(st2, perr)) {
                std::printf("StqPeerPrefill join failed: %s\n", perr.c_str());
                v.expect(false, "StqPeerPrefill join");
                break;
            }
            check(cudaStreamSynchronize(st2), "peer sync");
            const std::vector<float> got = peer_out.down();
            const std::vector<float> ref = ref_out.down();
            const double small = rows_diff(got, ref, false), large = rows_diff(got, ref, true);
            std::printf("stq peer prefill pass %d: max abs small %.2e large %.2e\n", pass, small, large);
            v.expect(small < 1e-4, "peer rows of small experts match the single-card reference");
            v.expect(large < dstest::peer_tol(ref), "peer rows of large experts match the single-card reference");
            v.expect(std::all_of(got.begin(), got.end(), [](float f) { return std::isfinite(f); }),
                     "peer outputs finite");
        }
        // Pre-converted FP16 activation path: cast_f32_to_f16 + StqPeerPrefill::run(..., x_f16)
        // (1) On Blackwell peers (supports_pair1), all PAIR1 experts consume FP16 x natively at every row count
        //     (matching single-card ref_f16_out bitwise); non-Blackwell peers fall back cleanly to FP32 x_main.
        const bool p1_f16 = sp.supports_pair1();
        {
            if (!sp.run(dx2.p, T2, kLimit2, pex_meta, peer_out.p, st2, perr, dx2_f16.p) || !sp.join(st2, perr)) {
                v.expect(false, "StqPeerPrefill mixed with x_f16");
            } else {
                check(cudaStreamSynchronize(st2), "peer mixed x_f16 sync");
                const std::vector<float> got = peer_out.down(), ref = p1_f16 ? ref_f16_out.down() : ref_out.down();
                const double small = rows_diff(got, ref, false), large = rows_diff(got, ref, true);
                std::printf("stq peer prefill mixed+x_f16 (%s): max abs small %.2e large %.2e\n",
                            p1_f16 ? "native pair1" : "fp32 fallback", small, large);
                v.expect(small < 1e-4 && large < dstest::peer_tol(ref), "mixed+x_f16 matches reference");
            }
        }
        // (2) All-large subset takes the half-size FP16 transfer path and matches single-card reference.
        {
            std::vector<StqPeerPrefill::Expert> large_only;
            for (const auto& xe : pex_meta)
                if (xe.n > 24) large_only.push_back(xe);
            Dev<float> peer_large((size_t) total_rows * H);
            check(cudaMemsetAsync(peer_large.p, 0, (size_t) total_rows * H * sizeof(float), st2), "zero peer_large");
            if (!sp.run(dx2.p, T2, kLimit2, large_only, peer_large.p, st2, perr, dx2_f16.p) || !sp.join(st2, perr)) {
                v.expect(false, "StqPeerPrefill all-large FP16 x path");
            } else {
                check(cudaStreamSynchronize(st2), "peer large x_f16 sync");
                const std::vector<float> got_l = peer_large.down();
                const std::vector<float> ref_l = p1_f16 ? ref_f16_out.down() : legacy_out.down();
                const double max_abs = rows_diff(got_l, ref_l, true);
                std::printf("stq peer prefill all-large FP16 x: max abs %.2e\n", max_abs);
                v.expect(max_abs < dstest::peer_tol(ref_l), "all-large FP16 x matches single-card reference");
            }
        }
        // (3) Peer-side weighted-sum reduction + on_main VRAM P2P blob staging + weighted_sum_tokens(..., peer_acc)
        v.expect(sp.has_reduce(), "StqPeerPrefill allocates peer reduction buffer");
        if (sp.has_reduce()) {
            // Experts 0,1,2,4,5 have rows <= 64 < T2 with gcd(13, T2) == 1 -> strictly unique token ids per expert.
            const int red_idx[5] = {0, 1, 2, 4, 5};
            uint8_t* main_blob5 = nullptr;
            check(cudaMalloc(&main_blob5, pes[5].L.bytes), "on_main blob alloc");
            check(cudaMemcpy(main_blob5, pes[5].blob.data(), pes[5].L.bytes, cudaMemcpyHostToDevice), "on_main blob copy");
            std::vector<int32_t> pair_buf;
            std::vector<float> h_w((size_t) total_rows);
            for (int64_t r = 0; r < total_rows; ++r) h_w[(size_t) r] = 0.05f + 0.01f * (float) (r % 17);
            Dev<float> dw_main(h_w), d_peer_acc((size_t) T2 * H);
            std::vector<StqPeerPrefill::Expert> red_ex;
            std::vector<size_t> pair_off;
            for (int idx : red_idx) {
                const PE& pe = pes[(size_t) idx];
                pair_off.push_back(pair_buf.size());
                for (int r = 0; r < pex[idx].rows; ++r) pair_buf.push_back((int32_t) (pe.row_off + r));
            }
            for (size_t k = 0; k < 5; ++k) {
                const int idx = red_idx[k];
                const PE& pe = pes[(size_t) idx];
                StqPeerPrefill::Expert xe;
                if (idx == 5) {
                    xe.blob = main_blob5;
                    xe.on_main = true;
                } else {
                    xe.blob = pex[idx].on_peer ? pe.peer_blob : pe.pin_blob;
                    xe.on_peer = pex[idx].on_peer;
                }
                xe.L = pe.L;
                xe.ebytes = pe.L.bytes;
                xe.tok = pe.tok.data();
                xe.pair = pair_buf.data() + pair_off[k];
                xe.n = pex[idx].rows;
                red_ex.push_back(xe);
            }
            const std::vector<float> ref_rows = p1_f16 ? ref_f16_out.down() : ref_out.down();
            std::vector<float> ref_acc((size_t) T2 * H, 0.0f);
            for (int idx : red_idx) {
                const PE& pe = pes[(size_t) idx];
                for (int r = 0; r < pex[idx].rows; ++r) {
                    const float wt = h_w[(size_t) (pe.row_off + r)];
                    const int t = pe.tok[(size_t) r];
                    for (int c = 0; c < H; ++c) {
                        const size_t oi = (size_t) t * H + c;
                        ref_acc[oi] = std::fmaf(wt, ref_rows[(size_t) (pe.row_off + r) * H + c], ref_acc[oi]);
                    }
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                if (!sp.run(dx2.p, T2, kLimit2, red_ex, d_peer_acc.p, st2, perr, dx2_f16.p, dw_main.p, (int) total_rows) ||
                    !sp.join(st2, perr)) {
                    std::printf("StqPeerPrefill reduce pass %d failed: %s\n", pass, perr.c_str());
                    v.expect(false, "StqPeerPrefill reduce path");
                    break;
                }
                check(cudaStreamSynchronize(st2), "peer reduce sync");
                const dstest::Err er = dstest::compare(d_peer_acc.down(), ref_acc);
                std::printf("stq peer prefill reduce+on_main pass %d: max abs %.2e max rel %.2e\n", pass, er.max_abs, er.max_rel);
                v.expect(er.max_abs < dstest::peer_tol(ref_acc), "peer reduced accumulator matches reference");
            }
            // Combine peer_acc with weighted_sum_tokens (slot 0 from main ref, slot 1 masked -1 for peer)
            std::vector<int32_t> h_map((size_t) T2 * 2, -1);
            std::vector<float> h_ws((size_t) T2 * 2, 0.0f);
            std::vector<float> ref_comb = ref_acc;
            for (int t = 0; t < T2; ++t) {
                h_map[(size_t) t * 2] = t;
                h_ws[(size_t) t * 2] = 0.25f;
                for (int c = 0; c < H; ++c) {
                    const size_t oi = (size_t) t * H + c;
                    ref_comb[oi] = std::fmaf(0.25f, ref_rows[(size_t) t * H + c], ref_comb[oi]);
                }
            }
            Dev<int32_t> d_map(h_map);
            Dev<float> d_ws(h_ws), d_comb((size_t) T2 * H);
            weighted_sum_tokens(p1_f16 ? ref_f16_out.p : ref_out.p, d_map.p, d_ws.p, T2, 2, H, d_comb.p, st2,
                                d_peer_acc.p);
            check(cudaStreamSynchronize(st2), "wsum peer_acc sync");
            const dstest::Err er_c = dstest::compare(d_comb.down(), ref_comb);
            std::printf("weighted_sum_tokens+peer_acc: max abs %.2e max rel %.2e\n", er_c.max_abs, er_c.max_rel);
            v.expect(er_c.max_abs < dstest::peer_tol(ref_comb), "weighted_sum_tokens with peer_acc matches reference");
            check(cudaFree(main_blob5), "on_main blob free");
        }
        sp.close();
    }

    // graceful refusal when the peer reserve exceeds the peer card's free VRAM: a clean false, no leak
    {
        size_t free_b = 0, tot_b = 0;
        check(cudaSetDevice(1), "set device 1");
        check(cudaMemGetInfo(&free_b, &tot_b), "peer mem info");
        check(cudaSetDevice(0), "set device 0");
        StqPeerPrefill sp2;
        StqPeerPrefill::Dims d2 = dims;
        d2.peer_reserve_bytes = (uint64_t) free_b + (1ull << 30);
        std::string e2;
        v.expect(!sp2.open(d2, e2), "open refuses when the peer reserve exceeds free VRAM");
        v.expect(!sp2.is_open(), "refused open leaves the instance closed");
        sp2.close();   // a clean no-op on a refused open
        std::string e3;
        d2.peer_reserve_bytes = 0;
        d2.enable_reduce = false;
        v.expect(sp2.open(d2, e3), "the refused instance opens cleanly afterwards");
        v.expect(!sp2.has_reduce(), "enable_reduce=false skips peer reduction buffer");
        sp2.close();

        // Tight peer VRAM between FP16-x and FP32-x footprints: declines without allow_fp16_x, opens in fp16_x_only
        // mode with allow_fp16_x, rejects null x_f16, and matches the single-card reference.
        prefillp::StqPeerDims pd{H, FF, T2, total_rows, max_blob,
                                 kg::exl3_expert_scratch_bytes(prefillp::kStqPeerFusedRows, H, FF), 64};
        const uint64_t fp32 = prefillp::stq_peer_footprint(pd, prefillp::kStqPeerMinChunkRows, false, false);
        const uint64_t fp16 = prefillp::stq_peer_footprint(pd, prefillp::kStqPeerMinChunkRows, false, true);
        if (free_b > fp32 + prefillp::kStqPeerSlackBytes) {
            StqPeerPrefill::Dims dt = dims;
            dt.enable_reduce = false;
            dt.peer_reserve_bytes = (uint64_t) free_b - (fp16 + prefillp::kStqPeerSlackBytes + (fp32 - fp16) / 2);
            dt.allow_fp16_x = false;
            std::string et;
            v.expect(!sp2.open(dt, et), "tight peer VRAM refuses without allow_fp16_x");
            dt.allow_fp16_x = true;
            const bool ok_f16 = sp2.open(dt, et);
            v.expect(ok_f16 && sp2.fp16_x_only(), "tight peer VRAM opens in fp16_x_only mode");
            if (ok_f16) {
                v.expect(!sp2.run(dx2.p, T2, kLimit2, pex_meta, peer_out.p, st2, et, nullptr),
                         "fp16_x_only rejects null x_f16_main");
                Dev<float> f16_out((size_t) total_rows * H);
                check(cudaMemsetAsync(f16_out.p, 0, (size_t) total_rows * H * sizeof(float), st2), "zero f16_out");
                if (!sp2.run(dx2.p, T2, kLimit2, pex_meta, f16_out.p, st2, et, dx2_f16.p) || !sp2.join(st2, et)) {
                    v.expect(false, "fp16_x_only run");
                } else {
                    check(cudaStreamSynchronize(st2), "peer fp16_x_only sync");
                    const bool p1_tight = sp2.supports_pair1();
                    const std::vector<float> got_f = f16_out.down(),
                                             ref_f = p1_tight ? ref_f16_out.down() : legacy_out.down();
                    const double small_max = rows_diff(got_f, ref_f, false);
                    const double large_max = rows_diff(got_f, ref_f, true);
                    std::printf("stq peer prefill fp16_x_only (tight VRAM, %s): small max abs %.2e large max abs %.2e\n",
                                p1_tight ? "native pair1" : "legacy", small_max, large_max);
                    if (p1_tight)
                        v.expect(small_max < 1e-4, "fp16_x_only small PAIR1 experts match single-card FP16-x reference");
                    v.expect(large_max < dstest::peer_tol(ref_f), "fp16_x_only large experts match single-card reference");
                    v.expect(std::all_of(got_f.begin(), got_f.end(), [](float f) { return std::isfinite(f); }),
                             "fp16_x_only outputs finite");
                }
                sp2.close();
            }
        }
    }

    for (PE& pe : pes) {
        if (pe.peer_blob) {
            check(cudaSetDevice(1), "set device 1");
            check(cudaFree((void*) pe.peer_blob), "peer blob free");
        }
        if (pe.pin_blob) cudaFreeHost((void*) pe.pin_blob);
    }
    check(cudaSetDevice(0), "set device 0");
    cudaFree(stq_scr2);
    v.expect(cublasDestroy(blas2) == CUBLAS_STATUS_SUCCESS, "cublasDestroy");
    check(cudaStreamDestroy(st2), "peer test stream destroy");
}
