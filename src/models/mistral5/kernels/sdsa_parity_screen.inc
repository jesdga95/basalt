// src/models/mistral5/kernels/sdsa_parity_screen.inc - idx_select_screened (the wide scorer's screen at 4 and 8 heads)
// against idx_scores + idx_topk and an FP64 CPU selection, and its cost per 32-row group beside the dense pair.
// Included inside sdsa_parity.cpp's anonymous namespace.

// Random FP8 indexer keys (scale 2^-4..2^3) in a packed or pooled cache of `keys` rows.
SdsaCache screen_cache(int64_t keys, int64_t cs, unsigned seed) {
    std::mt19937 g(seed);
    std::vector<uint8_t> raw((size_t) keys * (size_t) cs, 0);
    for (int64_t k = 0; k < keys; ++k) {
        uint8_t* row = raw.data() + (size_t) k * (size_t) cs;
        for (int d = 0; d < kIdxDim; ++d) { const uint8_t c = (uint8_t) g(); row[d] = (c & 0x7F) == 0x7F ? c ^ 1 : c; }
        const float s = std::ldexp(1.0f, (int) (g() % 8) - 4);
        std::memcpy(row + kIdxDim, &s, 4);
    }
    SdsaCache c{};
    c.fmt = KvFmt::Fp8;
    c.cs = cs == (int64_t) kIdxRowBytes ? 0 : cs;
    c.idx = dev(raw);
    return c;
}

// Random e4m3 queries of `rows` rows at `heads` heads and weights in [0.1, 1].
void screen_queries(int rows, int heads, unsigned seed, float*& qf, float*& qw) {
    std::mt19937 g(seed);
    std::vector<float> q((size_t) rows * heads * kIdxDim);
    for (float& x : q) { const uint8_t c = (uint8_t) g(); x = host_e4m3((c & 0x7F) == 0x7F ? c ^ 1 : c); }
    qf = dev(q);
    qw = dev(rnd((size_t) rows * heads, 0.1f, 1.f, seed + 1));
}

// The positions a screen selected again: the last `rows` words of its rows * ld scores, -1 for a screened row.
std::vector<int32_t> screen_retry(const float* scores, int rows, int64_t ld) {
    return host(reinterpret_cast<const int32_t*>(scores + (size_t) rows * (size_t) ld) - rows, (size_t) rows);
}

void test_idx_select_screened(cudaStream_t st, int heads) {
    constexpr int k = 2048, ld = 1 << 20, rows = 96;
    std::printf("idx_select_screened: %d heads\n", heads);
    auto* scores = zeros<float>((size_t) rows * ld);
    auto* sel = zeros<int32_t>((size_t) rows * k);
    const size_t scratch_bytes = idx_topk_scratch_bytes(rows, k, ld);
    auto* scratch = zeros<uint8_t>(scratch_bytes);
    float *qf = nullptr, *qw = nullptr;
    screen_queries(rows, heads, 1201u + (unsigned) heads, qf, qw);
    // Random data, packed and pooled caches, at the bounds the prompt path takes (the key count's power of two).
    struct Case { int64_t live, cs; };
    for (const Case& cs : {Case{131072, (int64_t) kIdxRowBytes}, Case{200003, 720}, Case{524289, (int64_t) kIdxRowBytes},
                           Case{ld, (int64_t) kIdxRowBytes}}) {
        int64_t kb = 1024;
        while (kb < cs.live) kb <<= 1;
        const SdsaCache c = screen_cache(cs.live, cs.cs, 1301u + (unsigned) cs.live);
        std::vector<int32_t> pos(rows);
        std::iota(pos.begin(), pos.end(), (int32_t) (cs.live - rows));
        auto* d_pos = dev(pos);
        idx_scores(qf, qw, d_pos, rows, heads, k, c, kb, scores, kb, st);
        idx_topk(scores, kb, d_pos, rows, k, kb, sel, scratch, st);
        ck(cudaStreamSynchronize(st), "screen dense");
        const auto dense = host(sel, (size_t) rows * k);
        ck(cudaMemsetAsync(sel, 0xff, (size_t) rows * k * sizeof(*sel), st), "clear selection");
        ck(cudaMemsetAsync(scores, 0xff, (size_t) rows * kb * sizeof(*scores), st), "clear scores");
        ck(cudaMemsetAsync(scratch, 0xff, scratch_bytes, st), "clear scratch");
        expect(idx_select_screened(qf, qw, d_pos, rows, heads, k, c, kb, cs.live - rows + 1, scores, kb, sel, scratch, st),
               "screened selection taken");
        ck(cudaStreamSynchronize(st), "screen");
        const auto got = host(sel, (size_t) rows * k);
        const auto rt = screen_retry(scores, rows, kb);
        const int retried = (int) std::count_if(rt.begin(), rt.end(), [](int32_t p) { return p >= 0; });
        char msg[160];
        std::snprintf(msg, sizeof(msg), "screened = dense selection (H=%d live=%lld cs=%lld, %d of %d rows retried)", heads,
                      (long long) cs.live, (long long) cs.cs, retried, rows);
        std::printf("%s\n", msg);
        expect(got == dense, msg);
        expect(retried < rows / 8, "random rows rarely fall back to the full selection");
        cudaFree(d_pos);
        cudaFree(c.idx);
    }
    expect(!idx_select_screened(qf, qw, sel, 33, heads, k, SdsaCache{}, ld, ld, scores, ld, sel, scratch, st),
           "a partial group is refused");
    expect(!idx_select_screened(qf, qw, sel, 32, heads, 1024, SdsaCache{}, ld, ld, scores, ld, sel, scratch, st),
           "another top_k is refused");
    expect(!idx_select_screened(qf, qw, sel, 32, heads, k, SdsaCache{}, ld, ld, scores, 8192, sel, scratch, st),
           "a bound past ld is refused");
    expect(!idx_select_screened(qf, qw, sel, 32, heads, k, SdsaCache{}, ld, 2 * 8192 - 1, scores, ld, sel, scratch, st),
           "a first row shorter than two samples is refused");

    // One-hot queries (head h reads dimension 128 h / heads): every score is an exact sum, so an FP64 CPU top-k is the
    // reference. The edge case interleaves rows of all-equal scores, short lists and a stripe that overflows (as
    // test_idx_panel_select).
    const int r32 = 32, stride = kIdxDim / heads;
    std::vector<float> q((size_t) r32 * heads * kIdxDim, 0.f);
    for (int r = 0; r < r32; ++r)
        for (int h = 0; h < heads; ++h) q[((size_t) r * heads + h) * kIdxDim + stride * h] = 1.f;
    auto* d_q = dev(q);
    std::mt19937 rng(749);
    for (int live : {ld / 2 + 1, ld}) {
        const bool edge = live != ld;
        std::vector<uint8_t> raw((size_t) live * kIdxRowBytes, 0);
        for (int i = 0; i < live; ++i) {
            uint8_t* p = raw.data() + (size_t) i * kIdxRowBytes;
            for (int h = 0; h < heads; ++h) p[h * stride] = uint8_t(32 + rng() % 64);
            const float one = 1.f;
            std::memcpy(p + kIdxDim, &one, 4);
            if (edge) {
                p[0] = 0;
                p[stride] = (i / 128) % 16 == 0 ? 0x38 : 0;   // the winners of head 1 in one stripe
            }
        }
        if (edge)   // one high score of head 0 a sample group, fewer than k across the row
            for (unsigned j = 0; j < 1024; ++j) {
                const unsigned tick = j * 64 + ((j * 2654435761u + 980026789u) >> 26);
                const auto band = (uint64_t(tick) * ((live - 31) / 8)) >> 16;
                raw[band * 8 * kIdxRowBytes] = 0x38;
            }
        std::vector<float> w((size_t) r32 * heads);
        for (int r = 0; r < r32; ++r)
            for (int h = 0; h < heads; ++h)
                w[(size_t) r * heads + h] = edge ? float(r % 3 < 2 && r % 3 == h) : float(1 << ((h + r) % 4));
        SdsaCache c{};
        c.fmt = KvFmt::Fp8;
        c.idx = dev(raw);
        std::vector<int32_t> pos(r32);
        std::iota(pos.begin(), pos.end(), live - r32);
        auto* d_pos = dev(pos);
        auto* d_w = dev(w);
        idx_scores(d_q, d_w, d_pos, r32, heads, k, c, ld, scores, ld, st);
        idx_topk(scores, ld, d_pos, r32, k, ld, sel, scratch, st);
        ck(cudaStreamSynchronize(st), "one-hot dense");
        const auto dense = host(sel, (size_t) r32 * k);
        ck(cudaMemsetAsync(sel, 0xff, (size_t) r32 * k * sizeof(*sel), st), "clear selection");
        expect(idx_select_screened(d_q, d_w, d_pos, r32, heads, k, c, ld, live - r32 + 1, scores, ld, sel, scratch, st),
               "one-hot screen taken");
        ck(cudaStreamSynchronize(st), "one-hot screen");
        const auto got = host(sel, (size_t) r32 * k);
        expect(got == dense, "one-hot screened = dense selection");
        const auto rt = screen_retry(scores, r32, ld);
        if (edge) {
            for (int r = 0; r < r32; ++r)
                expect(rt[(size_t) r] == (r % 3 == 2 ? -1 : pos[(size_t) r]), "only short or overflowing rows retried");
        } else {
            expect(std::count(rt.begin(), rt.end(), -1) == r32, "no one-hot row retried");
        }
        for (int r : {0, 1, 2, 31}) {
            std::vector<float> ref((size_t) pos[(size_t) r] + 1);
            for (int i = 0; i <= pos[(size_t) r]; ++i) {
                double dot = 0;
                for (int h = 0; h < heads; ++h)
                    dot += double(w[(size_t) r * heads + h]) * host_e4m3(raw[(size_t) i * kIdxRowBytes + stride * h]);
                ref[(size_t) i] = float(dot);
            }
            const auto ids = cpu_topk_ref(ref.data(), pos[(size_t) r] + 1, k);
            expect(std::equal(ids.begin(), ids.end(), got.begin() + (size_t) r * k), "screened = FP64 CPU selection");
        }
        if (!edge) {
            // The first query alone, then as the last row of a group ending at its own key.
            const int end = pos.front() + 1;
            idx_scores(d_q, d_w, d_pos, 1, heads, k, c, end, scores, ld, st);
            idx_topk(scores, ld, d_pos, 1, k, end, sel, scratch, st);
            ck(cudaStreamSynchronize(st), "single query");
            const auto single = host(sel, k);
            expect(std::equal(single.begin(), single.end(), got.begin()), "group row 0 = a single query");
            std::iota(pos.begin(), pos.end(), end - r32);
            ck(cudaMemcpyAsync(d_pos, pos.data(), r32 * sizeof(*d_pos), cudaMemcpyHostToDevice, st), "shift group");
            ck(cudaMemcpyAsync(d_w + (size_t) (r32 - 1) * heads, d_w, heads * sizeof(*d_w), cudaMemcpyDeviceToDevice, st),
               "move weights");
            ck(cudaMemcpyAsync(d_q + (size_t) (r32 - 1) * heads * kIdxDim, d_q, heads * kIdxDim * sizeof(*d_q),
                               cudaMemcpyDeviceToDevice, st), "move query");
            expect(idx_select_screened(d_q, d_w, d_pos, r32, heads, k, c, ld, end - r32 + 1, scores, ld, sel, scratch, st),
                   "shifted group taken");
            ck(cudaStreamSynchronize(st), "shifted group");
            expect(host(sel + (size_t) (r32 - 1) * k, k) == single, "selection independent of the row's place in its group");
        }
        cudaFree(d_pos);
        cudaFree(d_w);
        cudaFree(c.idx);
    }
    for (void* p : {(void*) scores, (void*) sel, (void*) scratch, (void*) qf, (void*) qw, (void*) d_q})
        cudaFree(p);
}

// The full selection again for some rows of a pass at the prompt path's shapes (the pass rows its score buffer holds at
// each bound): the even rows read only dimensions 0..15, which only the keys of stripe 0 (every 16th tile) hold, so those
// rows' best keys overflow one list; the odd rows read the other dimensions. Retried rows go through idx_topk's sampled and chunked paths beside screened ones.
void test_idx_select_retry(cudaStream_t st, int heads) {
    constexpr int k = 2048;
    std::printf("idx_select_screened retries: %d heads\n", heads);
    struct Case { int rows; int64_t live; };
    for (const Case& cs : {Case{512, 131072}, Case{256, 262144}, Case{128, 524288}, Case{64, 1 << 20}}) {
        const int64_t kb = cs.live;
        std::mt19937 g(1501u + (unsigned) cs.rows);
        std::vector<uint8_t> raw((size_t) cs.live * kIdxRowBytes);
        for (int64_t key = 0; key < cs.live; ++key) {
            uint8_t* row = raw.data() + (size_t) key * kIdxRowBytes;
            const bool loud = (key / 128) % 16 == 0;
            for (int d = 0; d < kIdxDim; ++d) {
                const uint8_t c = (uint8_t) g();
                row[d] = d < 16 ? (loud ? uint8_t(0x60 + c % 16) : 0) : (c & 0x7F) == 0x7F ? c ^ 1 : c;   // 32..120
            }
            const float one = 1.f;
            std::memcpy(row + kIdxDim, &one, 4);
        }
        SdsaCache c{};
        c.fmt = KvFmt::Fp8;
        c.idx = dev(raw);
        std::vector<float> q((size_t) cs.rows * heads * kIdxDim);
        for (int r = 0; r < cs.rows; ++r)
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < kIdxDim; ++d) {
                    const uint8_t cc = (uint8_t) g();
                    q[((size_t) r * heads + h) * kIdxDim + d] =
                        (d < 16) == (r % 2 == 0) ? (r % 2 == 0 ? 8.f : host_e4m3((cc & 0x7F) == 0x7F ? cc ^ 1 : cc)) : 0.f;
                }
        float* qf = dev(q);
        float* qw = dev(rnd((size_t) cs.rows * heads, 0.1f, 1.f, 1502u));
        std::vector<int32_t> pos((size_t) cs.rows);
        std::iota(pos.begin(), pos.end(), (int32_t) (cs.live - cs.rows));
        auto* d_pos = dev(pos);
        auto* scores = zeros<float>((size_t) cs.rows * kb);
        auto* sel = zeros<int32_t>((size_t) cs.rows * k);
        const size_t scratch_bytes = idx_topk_scratch_bytes(cs.rows, k, kb);
        auto* scratch = zeros<uint8_t>(scratch_bytes);
        idx_scores(qf, qw, d_pos, cs.rows, heads, k, c, kb, scores, kb, st);
        idx_topk(scores, kb, d_pos, cs.rows, k, kb, sel, scratch, st);
        ck(cudaStreamSynchronize(st), "retry dense");
        const auto dense = host(sel, (size_t) cs.rows * k);
        ck(cudaMemsetAsync(sel, 0xff, (size_t) cs.rows * k * sizeof(*sel), st), "clear selection");
        ck(cudaMemsetAsync(scratch, 0xff, scratch_bytes, st), "clear scratch");
        expect(idx_select_screened(qf, qw, d_pos, cs.rows, heads, k, c, kb, cs.live - cs.rows + 1, scores, kb, sel, scratch, st),
               "retry pass screened");
        ck(cudaStreamSynchronize(st), "retry screen");
        const auto got = host(sel, (size_t) cs.rows * k);
        const auto rt = screen_retry(scores, cs.rows, kb);
        int retried = 0, wrong = 0;
        for (int r = 0; r < cs.rows; ++r) {
            retried += rt[(size_t) r] >= 0;
            wrong += (rt[(size_t) r] >= 0) != (r % 2 == 0);
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "partly retried pass = dense selection (H=%d rows=%d keys=%lld, %d retried, %d unexpected)",
                      heads, cs.rows, (long long) cs.live, retried, wrong);
        std::printf("%s\n", msg);
        expect(got == dense && wrong == 0, msg);
        for (void* p : {(void*) c.idx, (void*) qf, (void*) qw, (void*) d_pos, (void*) scores, (void*) sel, (void*) scratch})
            cudaFree(p);
    }
}

// idx_topk against the host order on rows with NaNs of both signs, +-inf and +-0: the CPU reference takes the
// GPU's order, every NaN below -inf.
void test_idx_topk_special(cudaStream_t st) {
    constexpr int k = 2048, n = 4096;
    std::mt19937 g(1601);
    std::vector<float> row((size_t) n);
    for (float& x : row) x = std::ldexp((float) (g() % 2000) - 1000.f, -6);
    const uint32_t qnan_n = 0xffc00000u, qnan_p = 0x7fc00000u;
    float nn, np;
    std::memcpy(&nn, &qnan_n, 4);
    std::memcpy(&np, &qnan_p, 4);
    row[5] = np, row[6] = nn, row[7] = INFINITY, row[8] = -INFINITY, row[9] = 0.f, row[10] = -0.f;
    for (int i = 2048; i < n; i += 97) row[(size_t) i] = np;   // NaNs beyond the top 2,048 rows' cut
    std::vector<float> two(row);
    two[0] = np;   // a second row: a NaN where the first has a finite score
    std::vector<float> all(row);
    all.insert(all.end(), two.begin(), two.end());
    float* d = dev(all);
    std::vector<int32_t> pos = {n - 1, n - 1};
    int32_t* d_pos = dev(pos);
    int32_t* sel = zeros<int32_t>((size_t) 2 * k);
    void* scratch = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(2, k, n), 16));
    idx_topk(d, n, d_pos, 2, k, n, sel, scratch, st);
    ck(cudaStreamSynchronize(st), "topk special");
    const auto got = host(sel, (size_t) 2 * k);
    const auto want0 = cpu_topk_ref(row.data(), n, k), want1 = cpu_topk_ref(two.data(), n, k);
    expect(std::equal(want0.begin(), want0.end(), got.begin()) && std::equal(want1.begin(), want1.end(), got.begin() + k),
           "idx_topk = host order with NaN, +-inf, +-0");
    expect(std::find(want0.begin(), want0.end(), 5) == want0.end(), "the host order puts a positive NaN below -inf");
    for (void* p : {(void*) d, (void*) d_pos, (void*) sel, scratch}) cudaFree(p);
}

// Microseconds per 32-row group: idx_scores + idx_topk in the prompt path's passes (rows = 2^26 / bound, at most 1,024)
// against idx_select_screened over the same passes, at `heads` heads. The crossover sets kIdxScreenMinKeys.
void bench_idx_select_screened(cudaStream_t st, int heads, int64_t only = 0) {
    constexpr int k = 2048, ld = 1 << 20, kMaxPass = 1024;
    constexpr int64_t kScoreCap = (int64_t) 1 << 26;   // the prompt path's score buffer at a 1M context
    auto* scores = zeros<float>((size_t) kScoreCap);
    auto* sel = zeros<int32_t>((size_t) kMaxPass * k);
    const size_t scratch_bytes = idx_topk_scratch_bytes(kMaxPass, k, ld);
    auto* scratch = zeros<uint8_t>(scratch_bytes);
    float *qf = nullptr, *qw = nullptr;
    screen_queries(kMaxPass, heads, 1401u, qf, qw);
    const SdsaCache c = screen_cache(ld, 720, 1402u);   // a pooled cache, as a session holds it
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    auto time_us = [&](auto&& fn) {
        fn();
        ck(cudaStreamSynchronize(st), "warm");
        float best = 1e30f;
        for (int it = 0; it < 5; ++it) {
            ck(cudaEventRecord(e0, st), "e0");
            fn();
            ck(cudaEventRecord(e1, st), "e1");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            best = std::min(best, ms);
        }
        return 1e3 * best;
    };
    std::vector<int64_t> lives = {49152, 65536, 98304, 131072, 163840, 196608, 212992, 229376, 245760, 262144, 327680, 393216,
                                  524288, 786432, 1048576};
    if (only > 0) lives = {only};
    for (int64_t live : lives) {
        int64_t kb = 1024;
        while (kb < live) kb <<= 1;
        const int pass = (int) std::min<int64_t>(kMaxPass, kScoreCap / kb);
        const int rows = std::max(pass, 256);   // rows of the same depth (a chunk's 256 more keys change little)
        std::vector<int32_t> pos((size_t) rows);
        std::iota(pos.begin(), pos.end(), (int32_t) (live - rows));
        auto* d_pos = dev(pos);
        const double dense = time_us([&] {
            for (int r0 = 0; r0 < rows; r0 += pass) {
                const int n = std::min(pass, rows - r0);
                idx_scores(qf + (size_t) (r0 % kMaxPass) * heads * kIdxDim, qw + (size_t) (r0 % kMaxPass) * heads, d_pos + r0,
                           n, heads, k, c, kb, scores, kb, st);
                idx_topk(scores, kb, d_pos + r0, n, k, kb, sel, scratch, st);
            }
        });
        const double screened = time_us([&] {
            for (int r0 = 0; r0 < rows; r0 += pass) {
                const int n = std::min(pass, rows - r0);
                idx_select_screened(qf + (size_t) (r0 % kMaxPass) * heads * kIdxDim, qw + (size_t) (r0 % kMaxPass) * heads,
                                    d_pos + r0, n, heads, k, c, kb, live - rows + r0 + 1, scores, kb, sel, scratch, st);
            }
        });
        ck(cudaStreamSynchronize(st), "bench screen");
        const auto rt = screen_retry(scores, rows - (rows - 1) / pass * pass, kb);
        const int retried = (int) std::count_if(rt.begin(), rt.end(), [](int32_t p) { return p >= 0; });
        std::printf("BENCH_SCREEN H=%d keys=%-7lld kb=%-7lld pass=%-4d  dense %8.2f us/group  screened %8.2f us/group  "
                    "%.3fx  (last pass: %d of %d rows retried)\n",
                    heads, (long long) live, (long long) kb, pass, dense * 32 / rows, screened * 32 / rows, dense / screened,
                    retried, pass);
        cudaFree(d_pos);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (void* p : {(void*) scores, (void*) sel, (void*) scratch, (void*) qf, (void*) qw, (void*) c.idx})
        cudaFree(p);
}
