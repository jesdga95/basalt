// The batch indexer against independent decode calls and a CPU oracle with exactly representable dots, with H indexer
// heads (4, or Flash's 8).
void test_idx_segs(cudaStream_t st, bool bench, int H = 4) {
    constexpr int K = 2048;
    struct Slot { int rows, visible, keys; };
    const auto run = [&](const std::vector<Slot>& slots, bool reorder, bool tiled) {
        const int count = (int) slots.size();
        std::vector<SdsaCache> caches(slots.size());
        std::vector<IdxSeg> segs;
        std::vector<int32_t> pos;
        std::vector<std::vector<float>> values(slots.size());
        std::mt19937 rng(517);
        int ld = 0;
        size_t key_bytes = 0;
        for (int i = 0; i < count; ++i) {
            const Slot s = slots[i];
            auto& c = caches[i];
            c.idx_cs = i % 2 ? 144 : kIdxRowBytes;
            // Back only the visible keys, not the padded bucket. Different strides, scales and key permutations
            // make crossing sessions observable. A small alphabet forces ties across chunk and merge boundaries.
            std::vector<uint8_t> keys((size_t) s.visible * c.idx_cs);
            const float scale = std::ldexp(1.f, i % 5 - 3);
            for (int p = 0; p < s.visible; ++p) {
                uint8_t* key = keys.data() + (size_t) p * c.idx_cs;
                key[0] = (uint8_t) (0x30 + rng() % 24);
                std::memcpy(key + kIdxDim, &scale, sizeof(scale));
                values[i].push_back(host_e4m3(key[0]) * scale);
            }
            c.idx = dev(keys);
            segs.push_back({&c, (int) pos.size(), s.rows, s.keys});
            for (int j = 0; j < s.rows; ++j) pos.push_back(s.visible - s.rows + j);
            if (s.visible > K) key_bytes += (size_t) s.visible * kIdxRowBytes;
            ld = std::max(ld, s.keys);
        }
        const int rows = (int) pos.size();
        std::vector<float> q((size_t) rows * H * kIdxDim), weights((size_t) rows * H);
        for (int j = 0; j < rows * H; ++j) {
            q[(size_t) j * kIdxDim] = (float) (1 + rng() % 4);
            weights[j] = (float) (1 + rng() % 8) / 32.f;
        }
        // An all-tied row must choose precisely [0,K), including at the maximum legal depth.
        std::fill_n(weights.end() - H, H, 0.f);
        auto* d_q = dev(q);
        auto* d_w = dev(weights);
        auto* d_pos = dev(pos);
        const int64_t cap = (int64_t) std::min(rows, kRows) * ld;
        auto* scores = zeros<float>(cap + 1);
        auto* reference = zeros<float>(cap);
        auto* scratch = zeros<uint8_t>(std::max<size_t>(256, idx_topk_scratch_bytes(rows, K, ld)));
        auto* selected = zeros<int32_t>((size_t) rows * K);
        auto* separate = zeros<int32_t>((size_t) rows * K);
        // Leave the allocation intact but advertise one float too few. Reject before launching any work.
        const IdxSeg& first = segs.front();
        float* live_score = scores + (first.rows - 1) * first.keys;
        ck(cudaMemsetAsync(live_score, 0xff, sizeof(float), st), "undersized tile guard");
        bool rejected = false;
        try {
            idx_select_segs(d_q, d_w, d_pos, &first, 1, H, K, scores, first.rows * first.keys - 1,
                            selected, scratch, st);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        ck(cudaGetLastError(), "undersized segment launch status");
        ck(cudaStreamSynchronize(st), "undersized segment stream status");
        expect(rejected, "reject an undersized first segment score tile");
        expect(std::isnan(host(live_score, 1)[0]), "rejected segment leaves scores untouched");
        const auto capture = [&](bool batch, size_t& launches) {
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "segment capture");
            if (batch) {
                idx_select_segs(d_q, d_w, d_pos, segs.data(), count, H, K, scores, cap, selected, scratch, st);
            } else {
                for (const auto& sg : segs) {
                    const int b = sg.row0;
                    float* out = reference + (tiled ? 0 : (size_t) b * ld);
                    const int64_t pitch = tiled ? sg.keys : ld;
                    idx_scores(d_q + b * H * kIdxDim, d_w + b * H, d_pos + b, sg.rows, H, K, *sg.cache,
                               sg.keys, out, pitch, st);
                    idx_topk(out, pitch, d_pos + b, sg.rows, K, sg.keys, separate + b * K, scratch, st);
                }
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamEndCapture(st, &graph), "segment capture end");
            ck(cudaGraphGetNodes(graph, nullptr, &launches), "segment launches");
            ck(cudaGraphInstantiate(&exec, graph, 0), "segment instantiate");
            ck(cudaGraphDestroy(graph), "segment graph destroy");
            return exec;
        };
        for (int order = 0; order <= (int) reorder; ++order) {
            if (order) std::reverse(caches.begin(), caches.end());   // equal shape, different slot identity
            size_t a = 0, b = 0;
            auto ref = capture(false, a), batch = capture(true, b);
            expect(b < a, "fewer captured score/select kernels for the same segments");
            for (int back : {0, 1}) {
                auto live = pos;
                for (auto& p : live) p -= back;
                ck(cudaMemcpyAsync(d_pos, live.data(), live.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "segment positions");
                ck(cudaMemsetAsync(scores, 0xff, (cap + 1) * sizeof(float), st), "score guard");
                ck(cudaMemsetAsync(selected, 0xff, (size_t) rows * K * sizeof(int32_t), st), "selection guard");
                ck(cudaMemsetAsync(separate, 0xff, (size_t) rows * K * sizeof(int32_t), st), "reference guard");
                ck(cudaGraphLaunch(ref, st), "independent index");
                ck(cudaGraphLaunch(batch, st), "segmented index");
                ck(cudaStreamSynchronize(st), "segment replay");
                const auto got = host(selected, (size_t) rows * K);
                expect(got == host(separate, got.size()), "segmented selection bits including bypass rows");
                expect(std::isnan(host(scores + cap, 1)[0]), "segment score tile guard");
                if (tiled) continue;
                const auto sc = host(scores, cap), old = host(reference, cap);
                for (int i = 0; i < count; ++i) for (int j = 0; j < segs[i].rows; ++j) {
                    const int r = segs[i].row0 + j, n = live[r] + 1;
                    const float* row = sc.data() + (size_t) r * ld;
                    if (n <= K) {
                        expect(std::isnan(row[0]) && got[r * K] == -1, "short rows not scored or selected");
                        continue;
                    }
                    expect(std::memcmp(row, old.data() + (size_t) r * ld, n * sizeof(float)) == 0, "segmented score bits");
                    if (n < ld) expect(std::isnan(row[n]), "no score beyond causal end");
                    double dot = 0;
                    for (int h = r * H; h < (r + 1) * H; ++h) dot += (double) q[h * kIdxDim] * weights[h];
                    const auto& v = values[order ? count - 1 - i : i];
                    bool exact = true;
                    for (int p = 0; p < n; ++p) exact = exact && row[p] == dot * v[p];
                    expect(exact, "segmented scores equal exact double reference");
                    const auto ids = cpu_topk_ref(row, n, K);
                    expect(std::equal(ids.begin(), ids.end(), got.begin() + r * K), "lower tie index and ascending selected IDs");
                }
            }
            std::printf("idx_segs H=%d slots=%d rows=%d bucket=%d kernels=%zu -> %zu\n", H, count, rows, ld, a, b);
            if (bench && tiled && !order) {
                cudaEvent_t start, stop;
                ck(cudaEventCreate(&start), "segment start"); ck(cudaEventCreate(&stop), "segment stop");
                for (auto exec : {ref, batch}) {
                    ck(cudaEventRecord(start, st), "segment start");
                    for (int i = 0; i < 20; ++i) ck(cudaGraphLaunch(exec, st), "segment timing");
                    ck(cudaEventRecord(stop, st), "segment stop"); ck(cudaEventSynchronize(stop), "segment elapsed");
                    float ms = 0.f;
                    ck(cudaEventElapsedTime(&ms, start, stop), "segment time");
                    const double us = 1000. * ms / 20;
                    std::printf("BENCH idx_segs %s rows=%d %.2f us %.2f GB/s key payload\n",
                                exec == ref ? "separate" : "batched", rows, us, key_bytes / (us * 1000.));
                }
                cudaEventDestroy(start); cudaEventDestroy(stop);
            }
            cudaGraphExecDestroy(ref); cudaGraphExecDestroy(batch);
        }
        for (auto& c : caches) cudaFree(c.idx);
        cudaFree(d_q); cudaFree(d_w); cudaFree(d_pos); cudaFree(scores); cudaFree(reference);
        cudaFree(scratch); cudaFree(selected); cudaFree(separate);
    };
    run({{3, 2049, 4096}, {1, 2048, 2048}, {4, 8193, 16384}, {2, 32769, 65536}}, false, false);
    run({{1, 65536, 65536}, {2, 131072, 131072}, {3, 262144, 262144}, {4, 524288, 524288},
         {2, 1048576, 1048576}}, false, false);
    run({{1, 8192, 8192}, {3, 8192, 8192}, {2, 8192, 8192}, {4, 8192, 8192}}, true, false);
    // Wide segments flank narrow groups that overflow one tile together. Resume grouping after each boundary.
    run({{9, 8192, 8192}, {4, 4095, 4096}, {4, 8191, 8192}, {8, 8192, 8192}, {2, 4096, 4096},
         {3, 8192, 8192}, {16, 8192, 8192}, {4, 8191, 8192}, {1, 4096, 4096}}, false, true);
    run(std::vector<Slot>(24, {1, 32768, 32768}), true, true);
    run(std::vector<Slot>(24, {4, 65536, 65536}), false, true);
}

void test_idx_selection(cudaStream_t st, bool bench) {
    test_idx_topk_parity(st);
    test_idx_topk_mixed_depth(st);
    test_idx_segs(st, bench);
    test_idx_segs(st, false, 8);
}
