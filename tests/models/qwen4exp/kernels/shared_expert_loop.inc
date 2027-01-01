    // the looped adapter's shared-expert LoRA route (shared_expert.cpp runs this kernel for a chunk):
    // width invariance, bitwise - a token's bits must not depend on the chunk's width, and the
    // prompt path adds r_narrow and the combine on top, so the chain is checked as a whole
    {
        std::printf("\nshared-expert LoRA route: widths vs the one-token call, bitwise\n");
        basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kMoeShape;   // r_narrow dispatch
        std::printf("  CHK shape pinned embd %d\n", (int) basalt::models::qwen4exp::active_shape().embd);
        const int rank = 8;
        for (const auto& shape : {std::make_pair(2048, 512), std::make_pair(1024, 1024)}) {
            const int ne = shape.first, nf = shape.second;
            std::mt19937 r3(4321 + ne);
            std::normal_distribution<float> gn(0.0f, 1.0f);
            auto q6k = [&](int n_in, int n_out) {
                std::vector<uint8_t> w((size_t) n_out * (n_in / 256) * 210);
                for (size_t b = 0; b < w.size(); b += 210) {
                    for (int i = 0; i < 208; ++i) w[b + i] = (uint8_t) (r3() & 0xFF);
                    for (int i = 192; i < 208; ++i) w[b + i] = (uint8_t) ((int8_t) ((int) (r3() % 64) - 32));
                    const uint16_t d = f32_to_f16(0.002f * (1.0f + (float) (r3() % 100) / 100.0f));
                    std::memcpy(&w[b + 208], &d, 2);
                }
                return w;
            };
            const std::vector<uint8_t> wg = q6k(ne, nf), wu = q6k(ne, nf), wd = q6k(nf, ne);
            std::printf("  CHK weights built wg=%zu wu=%zu wd=%zu\n", wg.size(), wu.size(), wd.size());
            const int wmax = 641;   // two calls of kSharedMultiRows plus one row: the kernel's own row
                                    // split, taken twice, which is what a production prefill chunk does
                                    // (a chunk of 641 rows is two 320-row calls and one 1-row call)
            // Every row must be the SAME token: the sweep's point is that rows 1..w-1 come out bitwise
            // equal to the one-token reference, and independent draws per row made that comparison
            // meaningless (it counted 2048 of 4097, 320 of 321 rows as differing - correctly so).
            std::vector<float> xall((size_t) wmax * ne);
            for (auto& v : xall) v = gn(r3);
            for (int t = 1; t < wmax; ++t)
                std::memcpy(&xall[(size_t) t * ne], &xall[0], (size_t) ne * 4);
            // gate_inp_bf16 is x's shape: shared_expert.cpp passes wgi->data, T rows of N uint16s
            std::vector<uint16_t> gi((size_t) wmax * ne);
            for (int i = 0; i < ne; ++i) gi[i] = basalt::kernels::bf16_from_f32(0.05f * gn(r3));
            for (int t = 1; t < wmax; ++t)
                std::memcpy(&gi[(size_t) t * ne], &gi[0], (size_t) ne * 2);
            std::printf("  CHK x gi built x=%zu gi=%zu\n", xall.size(), gi.size());
            // the three pairs: a is [rank, in], b is [out, rank] (kernels::LoopLora's shape)
            auto pair_vec = [&](int in, int out) {
                std::vector<float> a((size_t) rank * in), b((size_t) out * rank);
                for (auto& v : a) v = 0.02f * gn(r3);
                for (auto& v : b) v = 0.02f * gn(r3);
                return std::make_pair(a, b);
            };
            const auto pg = pair_vec(ne, nf), pu = pair_vec(ne, nf), pd = pair_vec(nf, ne);
            std::printf("  CHK pairs built a=%zu b=%zu\n", pg.first.size(), pg.second.size());
            float *d_a[3], *d_b[3];
            for (int i = 0; i < 3; ++i) {
                const std::pair<std::vector<float>, std::vector<float>>& p = i == 0 ? pg : i == 1 ? pu : pd;
                check(cudaMalloc(&d_a[i], p.first.size() * 4), "lora a"), check(cudaMalloc(&d_b[i], p.second.size() * 4), "lora b");
                check(cudaMemcpy(d_a[i], p.first.data(), p.first.size() * 4, cudaMemcpyHostToDevice), "lora ca");
                check(cudaMemcpy(d_b[i], p.second.data(), p.second.size() * 4, cudaMemcpyHostToDevice), "lora cb");
            }
            std::printf("  CHK lora uploaded\n");
            // The plane is sized the way `prefill/layout.cpp` reserves it in production: one kernel
            // call's rows, `native_q8_1_bytes(N, min(T, kSharedMultiRows))`. `native_q8_1_bytes`
            // validates its column count against MAX_QUANT_NCOLS = 320 (it throws
            // std::invalid_argument, not a CUDA error), and 320 is the same ceiling as
            // kSharedMultiRows, which now lives in shared_expert.hpp for exactly that reason. This is
            // the regression half of the check: `shared_expert_multi` used to advance its plane by
            // t0 * (n_embd/32) * 36 bytes per 320-row chunk, so a chunk of 321 rows wrote one row past
            // a plane of this size and a chunk of 641 rows wrote 321 past it - and `layout.cpp`
            // reserved only min(T, kLoopRows = 256) rows, which is where the cycle of token id 0 came
            // from. The bytes past the plane are guarded: they are poisoned, and a width that writes
            // into them fails the test even if its outputs happen to look right.
            const size_t q_bytes = basalt::kernels::native_q8_1_bytes(
                ne, std::min(wmax, basalt::kernels::kSharedMultiRows));
            const size_t guard_bytes = basalt::kernels::native_q8_1_bytes(ne, basalt::kernels::kSharedMultiRows);
            void *d_wg, *d_wu, *d_wd, *d_q;
            float *d_x, *d_gate, *d_up, *d_g, *d_out, *d_tmp;
            uint16_t* d_gi;
            check(cudaMalloc(&d_wg, wg.size()), "lx wg"); std::printf("  CHK a1 wg\n");
            check(cudaMalloc(&d_wu, wu.size()), "lx wu"); std::printf("  CHK a2 wu\n");
            check(cudaMalloc(&d_wd, wd.size()), "lx wd"); std::printf("  CHK a3 wd\n");
            check(cudaMalloc(&d_q, q_bytes + guard_bytes), "lx q");
            std::printf("  CHK a4 q plane=%llu guard=%llu\n", (unsigned long long) q_bytes,
                        (unsigned long long) guard_bytes);
            check(cudaMemset((char*)d_q + q_bytes, 0xA5, guard_bytes), "lx guard");
            check(cudaMalloc(&d_x, xall.size() * 4), "lx x"); std::printf("  CHK a5 x\n");
            check(cudaMalloc(&d_gi, gi.size() * 2), "lx gi"); std::printf("  CHK a6 gi\n");
            check(cudaMalloc(&d_gate, (size_t) wmax * nf * 4), "lx gate"); std::printf("  CHK a7 gate\n");
            check(cudaMalloc(&d_up, (size_t) wmax * nf * 4), "lx up"); std::printf("  CHK a8 up\n");
            check(cudaMalloc(&d_g, (size_t) wmax * 4), "lx g"); std::printf("  CHK a9 g\n");
            check(cudaMalloc(&d_out, (size_t) wmax * ne * 4), "lx out"); std::printf("  CHK a10 out\n");
            check(cudaMalloc(&d_tmp, (size_t) wmax * rank * 4), "lx tmp"); std::printf("  CHK a11 tmp\n");
            check(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice), "lx cwg"); std::printf("  CHK c1 wg\n");
            check(cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice), "lx cwu"); std::printf("  CHK c2 wu\n");
            check(cudaMemcpy(d_wd, wd.data(), wd.size(), cudaMemcpyHostToDevice), "lx cwd"); std::printf("  CHK c3 wd\n");
            check(cudaMemcpy(d_x, xall.data(), xall.size() * 4, cudaMemcpyHostToDevice), "lx cx"); std::printf("  CHK c4 x\n");
            check(cudaMemcpy(d_gi, gi.data(), gi.size() * 2, cudaMemcpyHostToDevice), "lx cgi"); std::printf("  CHK c5 gi\n");
            cudaStream_t st;
            check(cudaStreamCreate(&st), "lx stream"); std::printf("  CHK stream created\n");
            std::printf("  CHK allocs done tmp=%llu q=%llu gate=%llu out=%llu x=%llu\n",
                        (unsigned long long) ((size_t) wmax * rank * 4),
                        (unsigned long long) q_bytes,
                        (unsigned long long) ((size_t) wmax * nf * 4),
                        (unsigned long long) ((size_t) wmax * ne * 4),
                        (unsigned long long) xall.size() * 4);
            basalt::kernels::NativeSharedWeights nw;
            nw.gate_type = nw.up_type = nw.down_type = 14;
            nw.gate_data = d_wg; nw.up_data = d_wu; nw.down_data = d_wd; nw.q8_1 = d_q;
            const int in_of[3] = {ne, ne, nf}, out_of[3] = {nf, nf, ne};
            basalt::kernels::LoopLora lora[3];
            for (int i = 0; i < 3; ++i) {
                lora[i].a = d_a[i]; lora[i].b = d_b[i]; lora[i].in = in_of[i]; lora[i].out = out_of[i]; lora[i].rank = rank;
            }
            const basalt::kernels::LoopSharedLora sl{&lora[0], &lora[1], &lora[2], d_tmp};
            try {
                basalt::kernels::shared_expert_multi(1, d_x, nw, d_gi, d_gate, d_up, d_g, d_out, ne, nf, st, nullptr, false, true, &sl);
            } catch (const std::exception& e) { std::fprintf(stderr, "shared_expert_multi lora n=1: %s\n", e.what()); return 1; }
            std::printf("  CHK ref call returned\n");
            check(cudaStreamSynchronize(st), "lx sync1");
            std::printf("  CHK ref sync done\n");
            std::vector<float> ref_out((size_t) ne), ref_g(1);
            check(cudaMemcpy(ref_out.data(), d_out, ref_out.size() * 4, cudaMemcpyDeviceToHost), "lx co");
            check(cudaMemcpy(ref_g.data(), d_g, 4, cudaMemcpyDeviceToHost), "lx cg");
            std::printf("  CHK ref copies done, ref[0]=%.6g g[0]=%.6g\n", ref_out[0], ref_g[0]);
            int fails = 0;
            for (const int w : {2, 7, 320, 321, 640, 641}) {
                check(cudaMemset(d_out, 0, (size_t) w * ne * 4), "lx zero");
                check(cudaMemset(d_g, 0, (size_t) w * 4), "lx zerog");
                check(cudaMemset((char*)d_q + q_bytes, 0xA5, guard_bytes), "lx repp");   // fresh poison
                std::printf("  CHK width %4d calling\n", w);
                try {
                    basalt::kernels::shared_expert_multi(w, d_x, nw, d_gi, d_gate, d_up, d_g, d_out, ne, nf, st, nullptr, false, true, &sl);
                } catch (const std::exception& e) { std::fprintf(stderr, "shared_expert_multi lora n=%d: %s\n", w, e.what()); return 1; }
                std::printf("  CHK width %4d call returned\n", w);
                check(cudaStreamSynchronize(st), "lx sync");
                std::printf("  CHK width %4d synced\n", w);
                std::vector<float> got((size_t) w * ne), g(w);
                check(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "lx cg2");
                check(cudaMemcpy(g.data(), d_g, (size_t) w * 4, cudaMemcpyDeviceToHost), "lx cg3");
                int diff = 0;
                for (int t = 0; t < w; ++t)
                    for (int i = 0; i < ne; ++i)
                        diff += std::memcmp(&got[(size_t) t * ne + i], &ref_out[(size_t) i], 4) != 0;
                diff += std::memcmp(&g[0], &ref_g[0], 4) != 0;   // token 0's gate too
                // the plane half: bytes past min(w, kSharedMultiRows) rows must still be poison. Under
                // the old kernel they were written by the second and later 320-row calls, which is the
                // overrun `layout.cpp`'s min(T, kLoopRows) reservation never covered.
                std::vector<unsigned char> gd(guard_bytes);
                check(cudaMemcpy(gd.data(), (const char*)d_q + q_bytes, guard_bytes, cudaMemcpyDeviceToHost), "lx cguard");
                int overrun = 0;
                for (size_t b = 0; b < guard_bytes; ++b) overrun += gd[b] != 0xA5;
                std::printf("  CHK width %4d plane overrun %d of %zu guard bytes\n", w, overrun, guard_bytes);
                const bool ok = diff == 0 && overrun == 0;
                std::printf("  n_embd %5d n_ff %5d width %4d: %d of %d outputs differ, %d of %zu plane bytes overrun %s\n",
                            ne, nf, w, diff, w * ne + 1, overrun, guard_bytes, ok ? "ok" : "*** FAIL ***");
                if (!ok) ++fails;
            }
            // the prompt path's chain on top: r_narrow of the FP32 rows, then the combine over them
            // (shared_expert.cpp); the width-1 run is the reference for every width
            // `moe_combine` is shape-bound: its kernel indexes `constexpr int N = Q4_SHAPE.embd` (the
            // entry point takes only T and k), so with the MoE shape active it reads and writes T * 2048
            // elements. A fixture built on this test's 256-wide `ne` under-allocates by 8x and the
            // kernel runs off the end of its buffers. Same for `shared`: the narrowed rows are N wide.
            const int Kk = 8;   // a pick count moe_combine has a built kernel for (10, 8, dyn)
            const int NN = (int) basalt::models::qwen4exp::active_shape().embd;   // 2048 for kMoe
            std::vector<float> Dm((size_t) wmax * Kk * NN), wt((size_t) wmax * Kk), sg(wmax);
            std::vector<float> rowf((size_t) wmax * NN);   // the down projection's FP32 rows, N wide
            for (auto& v : Dm) v = gn(r3);
            for (auto& v : wt) v = gn(r3);
            for (auto& v : sg) v = 0.5f + gn(r3);
            for (auto& v : rowf) v = gn(r3);
            std::vector<int32_t> slot((size_t) wmax * Kk);
            for (auto& v : slot) v = (int32_t) (r3() % (unsigned) (wmax * Kk));
            float *d_D, *d_w2, *d_sg, *d_row;
            int32_t* d_slot;
            uint16_t* d_bo;
            check(cudaMalloc(&d_D, Dm.size() * 4), "lc D"); check(cudaMalloc(&d_w2, wt.size() * 4), "lc w");
            check(cudaMalloc(&d_sg, sg.size() * 4), "lc sg"); check(cudaMalloc(&d_slot, slot.size() * 4), "lc slot");
            check(cudaMalloc(&d_row, rowf.size() * 4), "lc row");
            check(cudaMalloc(&d_bo, (size_t) wmax * NN * 2), "lc bo");
            check(cudaMemcpy(d_D, Dm.data(), Dm.size() * 4, cudaMemcpyHostToDevice), "lc cD");
            check(cudaMemcpy(d_w2, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice), "lc cw");
            check(cudaMemcpy(d_sg, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice), "lc csg");
            check(cudaMemcpy(d_slot, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice), "lc cslot");
            check(cudaMemcpy(d_row, rowf.data(), rowf.size() * 4, cudaMemcpyHostToDevice), "lc crow");
            // r_narrow reads reinterpret_cast<const float*>(R)[i] (byte 4i) and writes R[i] (byte 2i),
            // so it narrows the FP32 rows into the front half of the same allocation - and in doing so
            // clobbers the floats below its own count. Every narrow must therefore be preceded by a
            // fresh upload of the rows it is about to read, or the second sweep converts garbage.
            std::vector<uint16_t> bo1((size_t) NN);
            check(cudaMemcpy(d_row, rowf.data(), (size_t) NN * 4, cudaMemcpyHostToDevice), "lc crow1");
            basalt::prefill::r_narrow((uint16_t*) d_row, NN, st);   // the width-1 FP32 rows -> BF16 in their first half
            // the narrow's BF16 rows land in the first half of the allocation, exactly where the
            // prompt path's `m.shared` handle points after the narrow: combine reads them there
            basalt::prefill::moe_combine(d_D, d_slot, d_w2, (const uint16_t*) d_row, d_sg, d_bo, (int64_t) 1, Kk, st);
            check(cudaStreamSynchronize(st), "lc sync1");
            check(cudaMemcpy(bo1.data(), d_bo, bo1.size() * 2, cudaMemcpyDeviceToHost), "lc cbo");
            for (const int w : {2, 321}) {
                check(cudaMemset(d_bo, 0, (size_t) w * NN * 2), "lc zerobo");
                check(cudaMemcpy(d_row, rowf.data(), (size_t) w * NN * 4, cudaMemcpyHostToDevice), "lc crow2");
                basalt::prefill::r_narrow((uint16_t*) d_row, (int64_t) w * NN, st);   // the width-w rows, same buffer, same rounding
                basalt::prefill::moe_combine(d_D, d_slot, d_w2, (const uint16_t*) d_row, d_sg, d_bo, (int64_t) w, Kk, st);
                check(cudaStreamSynchronize(st), "lc sync");
                std::vector<uint16_t> bo2((size_t) w * NN);
                check(cudaMemcpy(bo2.data(), d_bo, bo2.size() * 2, cudaMemcpyDeviceToHost), "lc cbo2");
                int diff = 0;
                for (int i = 0; i < NN; ++i) diff += std::memcmp(&bo2[(size_t) i], &bo1[(size_t) i], 2) != 0;   // token 0's row
                const bool ok = diff == 0;
                std::printf("  shape embd %5d width %4d picks %2d: %d of %d BF16 combine outputs differ %s\n", NN, w, Kk,
                            diff, NN, ok ? "ok" : "*** FAIL ***");
                if (!ok) ++fails;
            }
            cudaStreamDestroy(st);
            cudaFree(d_D); cudaFree(d_w2); cudaFree(d_sg); cudaFree(d_slot); cudaFree(d_row); cudaFree(d_bo);
            cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_q); cudaFree(d_x); cudaFree(d_gi);
            cudaFree(d_gate); cudaFree(d_up); cudaFree(d_g); cudaFree(d_out); cudaFree(d_tmp);
            for (int i = 0; i < 3; ++i) { cudaFree(d_a[i]); cudaFree(d_b[i]); }
            if (fails) bad += fails;
        }
    }
