// Replay one graph with different cache addresses, segment boundaries and positions. The small alphabet makes
// every dot exact and forces ties across key tiles. Short rows must leave the entire selection untouched.
void test_idx_batch() {
    constexpr int R = 16, H = 4, K = 2048, N = 5, L = 8192, S = 144;
    constexpr int depths[N] = {512, K, 2500, 4096, L};
    constexpr int widths[][N] = {{2, 1, 4, 3, 6}, {1, 2, 1, 10, 2}, {4, 4, 2, 3, 3}};
    constexpr uint64_t hashes[] = {0xfe353fc7ce623cbcull, 0x54045034df40d716ull, 0x398f771a626c2311ull};
    Rng rng(511);
    SdsaCache cache[N];
    std::vector<std::vector<uint8_t>> keys(N);
    for (int i = 0; i < N; ++i) {
        keys[i].resize((size_t) depths[i] * S);
        for (int k = 0; k < depths[i]; ++k) {
            uint8_t* v = keys[i].data() + k * S;
            for (int h = 0; h < H; ++h) v[h] = (uint8_t) (0x30 + rng.next() % 24);
            const float scale = 0.5f;
            std::memcpy(v + kIdxDim, &scale, sizeof(scale));
        }
        cache[i].idx = dev(keys[i]);
        cache[i].idx_cs = S;
    }
    std::vector<float> q(R * H * kIdxDim), w(R * H);
    for (int j = 0; j < R * H; ++j) {
        q[j * kIdxDim + j % H] = (float) (1 + rng.next() % 4);
        w[j] = (float) (1 + rng.next() % 8) / 32.f;
    }
    auto* dq = dev(q);
    auto* dw = dev(w);
    auto* pos = zeros<int32_t>(R);
    auto* seg = zeros<GdpSeg>(N);
    auto* table = zeros<uint8_t*>(R);
    auto* scores = zeros<float>(R * L + 1);
    auto* scratch = zeros<uint8_t>(idx_topk_scratch_bytes(R, K, L));
    auto* got = zeros<int32_t>(R * K);
    auto* ref = zeros<int32_t>(R * K);
    const auto check = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    };
    cudaStream_t st;
    check(cudaStreamCreate(&st));
    for (int cap : {R * L, 5 * L}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        idx_select_batch(dq, dw, pos, R, seg, N, table, S, H, K, L, scores, cap, got, scratch, st);
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphDestroy(graph));
        for (int t = 0; t < 3; ++t) {
            int32_t p[R];
            GdpSeg gs[N];
            IdxSeg old[N];
            uint8_t* addr[R];
            std::vector<int32_t> cpu(R * K, -1);
            int r = 0;
            for (int i = 0; i < N; ++i) {
                const int slot = (i + t) % N, width = widths[t][i];
                const int end = t == 2 && slot == 2 ? K + 1 : depths[slot] - t;
                gs[i].row0 = r;
                gs[i].rows = width;
                old[i] = {&cache[slot], r, width, depths[slot]};
                for (int j = 0; j < width; ++j, ++r) {
                    addr[r] = cache[slot].idx;
                    const int n = end - width + j + 1;
                    p[r] = n - 1;
                    if (n <= K) continue;
                    std::vector<double> values(n);
                    std::vector<int32_t> ids(n);
                    std::iota(ids.begin(), ids.end(), 0);
                    for (int k = 0; k < n; ++k)
                        for (int h = 0; h < H; ++h) {
                            const int a = r * H + h;
                            values[k] += 0.5 * e4m3(keys[slot][k * S + h]) * q[a * kIdxDim + h] * w[a];
                        }
                    std::partial_sort(ids.begin(), ids.begin() + K, ids.end(), [&](int a, int b) {
                        return values[a] != values[b] ? values[a] > values[b] : a < b;
                    });
                    std::sort(ids.begin(), ids.begin() + K);
                    std::copy_n(ids.begin(), K, cpu.begin() + r * K);
                }
            }
            check(cudaMemcpyAsync(pos, p, sizeof(p), cudaMemcpyHostToDevice, st));
            check(cudaMemcpyAsync(seg, gs, sizeof(gs), cudaMemcpyHostToDevice, st));
            check(cudaMemcpyAsync(table, addr, sizeof(addr), cudaMemcpyHostToDevice, st));
            check(cudaMemsetAsync(ref, 0xff, R * K * sizeof(int32_t), st));
            check(cudaMemsetAsync(got, 0xff, R * K * sizeof(int32_t), st));
            const auto baseline = [&] { idx_select_segs(dq, dw, pos, old, N, H, K, scores, R * L, ref, scratch, st); };
            baseline();
            check(cudaMemsetAsync(scores, 0xff, (cap + 1) * sizeof(float), st));
            check(cudaGraphLaunch(exec, st));
            check(cudaStreamSynchronize(st));
            const auto result = host(got, R * K);
            expect(result == host(ref, R * K), "idx_select_batch: segmented selection bits");
            expect(result == cpu, "idx_select_batch: exact double reference");
            expect(std::isnan(host(scores + cap, 1)[0]), "idx_select_batch: score tile guard");
            const uint64_t hash = fnv1a64(result.data(), result.size() * sizeof(int32_t));
            expect(hash == hashes[t], "idx_select_batch: frozen selection bits");
            std::printf("idx_select_batch pass=%d layout=%d picks=%d hash=%016llx\n", cap / L, t, R * K,
                        (unsigned long long) hash);
            if (!t && cap == R * L) {
                const double before = time_us(baseline);
                const double after = time_us([&] { check(cudaGraphLaunch(exec, st)); });
                const double bytes = (2500 + 4096 + L) * kIdxRowBytes;
                std::printf("bench idx_select_batch direct %.2f us replay %.2f us (%.1f effective key GB/s)\n",
                            before, after, bytes / (after * 1e3));
            }
        }
        check(cudaGraphExecDestroy(exec));
    }
    check(cudaStreamDestroy(st));
    for (auto& c : cache) cudaFree(c.idx);
    for (auto* ptr : {dq, dw, scores}) cudaFree(ptr);
    for (auto* ptr : {pos, got, ref}) cudaFree(ptr);
    cudaFree(seg);
    cudaFree(table);
    cudaFree(scratch);
}
