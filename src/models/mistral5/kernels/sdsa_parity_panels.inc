// src/models/mistral5/kernels/sdsa_parity_panels.inc - bit-exact parity and microbenches for paired-head SM120 FP8
// Tensor Core SDSA indexer panels (idx_panels + idx_panel_scores). Included inside sdsa_parity.cpp's anonymous namespace.

struct PanelCmp {
    size_t diffs = 0;
    size_t checked = 0;
    size_t oob_diffs = 0;
    double max_abs = 0.0;
    uint32_t max_ulp = 0;
};

PanelCmp compare_scores_bits(const std::vector<float>& ref, const std::vector<float>& got,
                             const std::vector<int32_t>& pos, int rows, int64_t ld, int top_k, float sentinel) {
    PanelCmp c;
    uint32_t sent_bits = 0;
    std::memcpy(&sent_bits, &sentinel, 4);
    for (int r = 0; r < rows; ++r) {
        const int n = pos[(size_t) r] + 1;
        const int valid = n > top_k ? n : 0;
        for (int64_t k = 0; k < ld; ++k) {
            const size_t idx = (size_t) r * (size_t) ld + (size_t) k;
            uint32_t rb = 0, gb = 0;
            std::memcpy(&rb, &ref[idx], 4);
            std::memcpy(&gb, &got[idx], 4);
            if (k < valid) {
                ++c.checked;
                if (rb != gb) {
                    ++c.diffs;
                    const double d = std::fabs((double) ref[idx] - (double) got[idx]);
                    if (d > c.max_abs) c.max_abs = d;
                    const bool same_sign = ((rb ^ gb) & 0x80000000u) == 0;
                    if (same_sign) {
                        const uint32_t ulp = rb > gb ? rb - gb : gb - rb;
                        if (ulp > c.max_ulp) c.max_ulp = ulp;
                    } else {
                        c.max_ulp = 0xffffffffu;
                    }
                }
            } else if (gb != sent_bits || rb != sent_bits) {
                ++c.oob_diffs;
            }
        }
    }
    return c;
}

void fill_sentinel_f32(float* dst, size_t n, float val, cudaStream_t st) {
    std::vector<float> h(std::min<size_t>(n, 1u << 20), val);
    size_t done = 0;
    while (done < n) {
        const size_t take = std::min(h.size(), n - done);
        ck(cudaMemcpyAsync(dst + done, h.data(), take * sizeof(float), cudaMemcpyHostToDevice, st), "fill sentinel");
        done += take;
    }
}

void test_idx_panels_split(cudaStream_t st);

void test_idx_panels_parity(cudaStream_t st) {
    constexpr int kH = 4;
    constexpr int kMaxRows = 1024;
    constexpr int64_t kMaxKeys = 65536;
    constexpr float kSent = -12345.0f;

    auto q_raw = rnd((size_t) kMaxRows * kH * kIdxDim, -2.f, 2.f, 701);
    auto kw_raw = rnd((size_t) kMaxKeys * (kIdxDim + kH), -2.f, 2.f, 702);
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 703);
    auto kb = rnd(kIdxDim, -0.2f, 0.2f, 704);
    std::vector<int32_t> kpos((size_t) kMaxKeys);
    std::iota(kpos.begin(), kpos.end(), 0);

    SdsaCache packed{}, strided{};
    packed.fmt = strided.fmt = KvFmt::Fp8;
    packed.cs = 0;
    packed.idx = zeros<uint8_t>((size_t) kMaxKeys * kIdxRowBytes);
    strided.cs = 720;
    strided.idx = zeros<uint8_t>((size_t) kMaxKeys * (size_t) strided.cs);

    float* d_kw = dev(kw_raw);
    float* d_kn = dev(kn);
    float* d_kb = dev(kb);
    int32_t* d_kpos = dev(kpos);
    float* d_q = dev(q_raw);
    float* d_qf = zeros<float>((size_t) kMaxRows * kH * kIdxDim);
    float* d_qw = zeros<float>((size_t) kMaxRows * kH);
    idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) kMaxKeys, 0, 0.04419417f, packed,
                nullptr, nullptr, st);
    idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) kMaxKeys, 0, 0.04419417f, strided,
                nullptr, nullptr, st);
    idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, kMaxRows, kH, 0.04419417f, packed, d_qf, d_qw, st);
    ck(cudaStreamSynchronize(st), "panels prepare");

    const size_t max_sc = (size_t) kMaxRows * (size_t) kMaxKeys;
    float* d_ref = zeros<float>(max_sc);
    float* d_got = zeros<float>(max_sc);
    uint32_t* d_kpan = zeros<uint32_t>(idx_panel_key_bytes((int) kMaxKeys) / sizeof(uint32_t));
    float* d_qpan = zeros<float>(idx_panel_query_bytes(kMaxRows) / sizeof(float));
    int32_t* d_pos = zeros<int32_t>(kMaxRows);

    struct Case {
        int rows;
        int64_t keys;
        int top_k;
        int pos0;
        int cs_mode;
    };
    const std::vector<Case> cases = {
        {32, 2048, 512, 0, 0},
        {32, 2048, 2048, 0, 0},
        {32, 2049, 2048, 0, 0},
        {32, 2049, 2048, 100, 1},
        {32, 4096, 2048, 123, 0},
        {128, 4096, 2048, 0, 0},
        {128, 16384, 2048, 512, 1},
        {192, 4096, 2048, 77, 0},
        {192, 65536, 2048, 60000, 0},    // > 32 MiB (.cs)
        {1024, 16384, 2048, 15000, 0},   // > 32 MiB (.cs)
        {1024, 65536, 2048, 64512, 0},   // > 32 MiB (.cs)
        {1024, 65536, 2048, 64512, 1},   // > 32 MiB (.cs), strided pooled cache
    };

    for (const Case& cs : cases) {
        const SdsaCache& c = cs.cs_mode == 0 ? packed : strided;
        const int64_t ld = (cs.keys + 1) & ~(int64_t) 1;   // even ld
        std::vector<int32_t> pos_h((size_t) cs.rows);
        for (int r = 0; r < cs.rows; ++r) {
            const int64_t p = (int64_t) cs.pos0 + r;
            pos_h[(size_t) r] = (int32_t) std::min<int64_t>(p, cs.keys - 1);
        }
        if (cs.rows == 32 && cs.keys == 4096 && cs.pos0 == 123) {
            // Non-monotonic pos within a single 32-row block: row 0 exceeds top_k, row 31 is short.
            std::fill(pos_h.begin(), pos_h.end(), 100);
            pos_h[0] = 4095;
            pos_h[15] = 2048;
            pos_h[31] = 1500;
        }
        ck(cudaMemcpyAsync(d_pos, pos_h.data(), (size_t) cs.rows * 4, cudaMemcpyHostToDevice, st), "panels pos");
        const size_t sc_n = (size_t) cs.rows * (size_t) ld;
        fill_sentinel_f32(d_ref, sc_n, kSent, st);
        fill_sentinel_f32(d_got, sc_n, kSent, st);
        idx_scores(d_qf, d_qw, d_pos, cs.rows, kH, cs.top_k, c, cs.keys, d_ref, ld, st);
        idx_panels(c, (int) cs.keys, d_qf, cs.rows, d_kpan, d_qpan, st);
        idx_panel_scores(d_qpan, d_qw, d_pos, cs.rows, cs.top_k, d_kpan, (int) cs.keys, d_got, ld, st);
        ck(cudaStreamSynchronize(st), "panels run");
        const auto h_ref = host(d_ref, sc_n);
        const auto h_got = host(d_got, sc_n);
        const PanelCmp cmp = compare_scores_bits(h_ref, h_got, pos_h, cs.rows, ld, cs.top_k, kSent);
        int l2_bytes = 0, dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) != cudaSuccess)
            l2_bytes = 32 << 20;
        const uint64_t cs_thresh = (size_t) l2_bytes >= (96ull << 20) ? (68ull << 20) : (32ull << 20);
        const bool is_cs = (uint64_t) cs.rows * (uint64_t) ld * sizeof(float) > cs_thresh;
        char msg[220];
        std::snprintf(msg, sizeof(msg),
                      "idx_panels R=%d keys=%lld ld=%lld top_k=%d pos0=%d strided=%d cs=%d (diffs=%zu/%zu oob=%zu max_abs=%.3e max_ulp=%u)",
                      cs.rows, (long long) cs.keys, (long long) ld, cs.top_k, cs.pos0, cs.cs_mode, (int) is_cs,
                      cmp.diffs, cmp.checked, cmp.oob_diffs, cmp.max_abs, cmp.max_ulp);
        std::printf("%s\n", msg);
        expect(cmp.diffs == 0 && cmp.oob_diffs == 0, msg);
    }

    // Subrange offset check: pack 192 rows once, score [0..128) and [128..192) separately.
    {
        const int rows = 192;
        const int64_t keys = 4096, ld = 4096;
        std::vector<int32_t> pos_h((size_t) rows);
        for (int r = 0; r < rows; ++r) pos_h[(size_t) r] = 3500 + (r % 596);
        ck(cudaMemcpyAsync(d_pos, pos_h.data(), (size_t) rows * 4, cudaMemcpyHostToDevice, st), "subrange pos");
        const size_t sc_n = (size_t) rows * (size_t) ld;
        fill_sentinel_f32(d_ref, sc_n, kSent, st);
        fill_sentinel_f32(d_got, sc_n, kSent, st);
        idx_scores(d_qf, d_qw, d_pos, rows, kH, 2048, packed, keys, d_ref, ld, st);
        idx_panels(packed, (int) keys, d_qf, rows, d_kpan, d_qpan, st);
        idx_panel_scores(d_qpan, d_qw, d_pos, 128, 2048, d_kpan, (int) keys, d_got, ld, st);
        idx_panel_scores(d_qpan + (size_t) 128 * kIdxDim, d_qw + (size_t) 128 * kH, d_pos + 128, 64, 2048, d_kpan,
                         (int) keys, d_got + (size_t) 128 * ld, ld, st);
        ck(cudaStreamSynchronize(st), "subrange run");
        const PanelCmp cmp = compare_scores_bits(host(d_ref, sc_n), host(d_got, sc_n), pos_h, rows, ld, 2048, kSent);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "idx_panels subrange 128+64 (diffs=%zu/%zu oob=%zu max_abs=%.3e)",
                      cmp.diffs, cmp.checked, cmp.oob_diffs, cmp.max_abs);
        std::printf("%s\n", msg);
        expect(cmp.diffs == 0 && cmp.oob_diffs == 0, msg);
    }

    // K-chunked score + top-k + merge parity against full idx_scores + idx_topk (including partial tail & 2-level merge).
    {
        struct KCase {
            int rows;
            int keys;
            int k_chunk;
            int cs_mode;
            int non_mono;
        };
        const std::vector<KCase> kcases = {
            {160, 65000, 16384, 0, 1},
            {160, 65536, 16384, 1, 0},
            {64, 65536, 7680, 0, 1},
        };
        constexpr int kTop = 2048;
        int32_t* d_sel_ref = zeros<int32_t>(160 * kTop);
        int32_t* d_sel_got = zeros<int32_t>(160 * kTop);
        const size_t kc_scr_max = (size_t) 160 * 10 * ((size_t) kTop * sizeof(uint64_t) + sizeof(int)) + 4096;
        uint8_t* d_kc_scr = zeros<uint8_t>(kc_scr_max);
        uint8_t* d_ref_scr = zeros<uint8_t>(idx_topk_scratch_bytes(160, kTop, kMaxKeys) + 512);
        for (const KCase& kc : kcases) {
            const SdsaCache& c = kc.cs_mode == 0 ? packed : strided;
            std::vector<int32_t> pos_h((size_t) kc.rows);
            for (int r = 0; r < kc.rows; ++r) {
                if (kc.non_mono && r % 17 == 0) pos_h[(size_t) r] = 100 + r;
                else if (kc.non_mono && r % 13 == 0) pos_h[(size_t) r] = kTop;
                else pos_h[(size_t) r] = std::min(kc.keys - 1, 40000 + r * 150);
            }
            ck(cudaMemcpyAsync(d_pos, pos_h.data(), (size_t) kc.rows * 4, cudaMemcpyHostToDevice, st), "kchunk pos");
            idx_scores(d_qf, d_qw, d_pos, kc.rows, kH, kTop, c, kc.keys, d_ref, kc.keys, st);
            idx_topk(d_ref, kc.keys, d_pos, kc.rows, kTop, kc.keys, d_sel_ref, d_ref_scr, st);
            idx_panels(c, kc.keys, d_qf, kc.rows, d_kpan, d_qpan, st);
            const int nkc = (kc.keys + kc.k_chunk - 1) / kc.k_chunk;
            for (int i = 0; i < nkc; ++i) {
                const int k0 = i * kc.k_chunk;
                const int kcnt = std::min(kc.k_chunk, kc.keys - k0);
                idx_panel_scores_kchunk(d_qpan, d_qw, d_pos, kc.rows, kTop, d_kpan, k0, kcnt, d_got, kc.k_chunk, st);
                idx_topk_kchunk(d_got, kc.k_chunk, d_pos, kc.rows, kTop, kc.k_chunk, i, nkc, d_kc_scr, st);
            }
            idx_topk_kchunk_merge(d_pos, kc.rows, kTop, kc.k_chunk, nkc, d_sel_got, d_kc_scr, st);
            ck(cudaStreamSynchronize(st), "kchunk run");
            const auto h_ref = host(d_sel_ref, (size_t) kc.rows * kTop);
            const auto h_got = host(d_sel_got, (size_t) kc.rows * kTop);
            size_t diffs = 0;
            for (int r = 0; r < kc.rows; ++r) {
                const int n = pos_h[(size_t) r] + 1;
                if (n <= kTop) continue;
                for (int j = 0; j < kTop; ++j)
                    if (h_ref[(size_t) r * kTop + j] != h_got[(size_t) r * kTop + j]) ++diffs;
            }
            char msg[160];
            std::snprintf(msg, sizeof(msg), "idx_kchunk R=%d keys=%d k_chunk=%d nkc=%d strided=%d (sel_diffs=%zu)",
                          kc.rows, kc.keys, kc.k_chunk, nkc, kc.cs_mode, diffs);
            std::printf("%s\n", msg);
            expect(diffs == 0, msg);
        }
        cudaFree(d_sel_ref);
        cudaFree(d_sel_got);
        cudaFree(d_kc_scr);
        cudaFree(d_ref_scr);
    }

    for (void* p : {(void*) packed.idx, (void*) strided.idx, (void*) d_kw, (void*) d_kn, (void*) d_kb,
                    (void*) d_kpos, (void*) d_q, (void*) d_qf, (void*) d_qw, (void*) d_ref, (void*) d_got,
                    (void*) d_kpan, (void*) d_qpan, (void*) d_pos})
        cudaFree(p);
    test_idx_panels_split(st);
}

void test_idx_panels_split(cudaStream_t st) {
    // Exercise split k_panels (> 699,008-key w.go cliff) plus partial final chunk and 2-level merge (kNkc > kIdxTopkMergeFan).
    constexpr int kH = 4, kTop = 2048, kRows = 32;
    constexpr int kChunk = 104448, kSplit = 5 * kChunk, kKeys = 860160;
    constexpr int kNkc = (kKeys + kChunk - 1) / kChunk;
    constexpr int kGroups = kNkc > kIdxTopkMergeFan ? (kNkc + kIdxTopkMergeFan - 1) / kIdxTopkMergeFan : 0;
    constexpr int kPrepChunk = 65536;
    static_assert(kSplit == 522240 && (kSplit % 128) == 0 && kNkc == 9 && kGroups == 2);
    SdsaCache cache{};
    cache.fmt = KvFmt::Fp8;
    cache.cs = 0;
    cache.idx = zeros<uint8_t>((size_t) kKeys * kIdxRowBytes);
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 913), kb = rnd(kIdxDim, -0.2f, 0.2f, 914);
    auto q_raw = rnd((size_t) kRows * kH * kIdxDim, -2.f, 2.f, 915);
    float *d_kn = dev(kn), *d_kb = dev(kb), *d_q = dev(q_raw);
    float *d_qf = zeros<float>((size_t) kRows * kH * kIdxDim), *d_qw = zeros<float>((size_t) kRows * kH);
    for (int p0 = 0; p0 < kKeys; p0 += kPrepChunk) {
        const int n = std::min(kPrepChunk, kKeys - p0);
        auto kw = rnd((size_t) n * (kIdxDim + kH), -2.f, 2.f, 920 + p0 / kPrepChunk);
        std::vector<int32_t> kp((size_t) n);
        std::iota(kp.begin(), kp.end(), p0);
        float* d_kw = dev(kw);
        int32_t* d_kp = dev(kp);
        idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kp, n, 0,
                    0.04419417f, cache, nullptr, nullptr, st);
        if (p0 == 0)
            idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kp, kRows, kH,
                        0.04419417f, cache, d_qf, d_qw, st);
        cudaFree(d_kw);
        cudaFree(d_kp);
    }
    std::vector<int32_t> pos_h((size_t) kRows);
    for (int r = 0; r < kRows; ++r)
        pos_h[(size_t) r] = r == 0 ? 400000 : r == 1 ? (kSplit - 1) : r == 2 ? kSplit : r == 3 ? (8 * kChunk - 1) : (kKeys - 1 - (r & 3) * 137);
    int32_t* d_pos = dev(pos_h);
    float* d_qpan = zeros<float>(idx_panel_query_bytes(kRows) / sizeof(float));
    uint32_t* d_klo = zeros<uint32_t>(idx_panel_key_bytes(kSplit) / sizeof(uint32_t));
    uint32_t* d_khi = zeros<uint32_t>(idx_panel_key_bytes(kKeys - kSplit) / sizeof(uint32_t));
    float* d_ref = zeros<float>((size_t) kRows * kKeys);
    float* d_kc = zeros<float>((size_t) kRows * kChunk);
    int32_t* d_sel_ref = zeros<int32_t>((size_t) kRows * kTop);
    int32_t* d_sel_got = zeros<int32_t>((size_t) kRows * kTop);
    void* d_ref_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kRows, kTop, kKeys), 256));
    const size_t kc_scr_b = (size_t) kRows * (kNkc + kGroups) * ((size_t) kTop * sizeof(uint64_t) + sizeof(int)) + 4096;
    void* d_kc_scr = zeros<uint8_t>(kc_scr_b);
    idx_scores(d_qf, d_qw, d_pos, kRows, kH, kTop, cache, kKeys, d_ref, kKeys, st);
    idx_topk(d_ref, kKeys, d_pos, kRows, kTop, kKeys, d_sel_ref, d_ref_scr, st);
    idx_panels_split(cache, kSplit, kKeys, d_qf, kRows, d_qpan, d_klo, d_khi, st);
    for (int i = 0; i < kNkc; ++i) {
        const int k0 = i * kChunk, kcnt = std::min(kChunk, kKeys - k0);
        const bool hi = k0 >= kSplit;
        idx_panel_scores_kchunk(d_qpan, d_qw, d_pos, kRows, kTop, hi ? d_khi : d_klo, k0, kcnt, d_kc, kChunk, st,
                                hi ? kSplit : 0);
        idx_topk_kchunk(d_kc, kChunk, d_pos, kRows, kTop, kChunk, i, kNkc, d_kc_scr, st);
    }
    idx_topk_kchunk_merge(d_pos, kRows, kTop, kChunk, kNkc, d_sel_got, d_kc_scr, st);
    ck(cudaStreamSynchronize(st), "idx_panels_split parity");
    const auto h_ref = host(d_sel_ref, (size_t) kRows * kTop), h_got = host(d_sel_got, (size_t) kRows * kTop);
    size_t diffs = 0;
    for (int r = 0; r < kRows; ++r)
        for (int j = 0; j < kTop; ++j)
            if (h_ref[(size_t) r * kTop + j] != h_got[(size_t) r * kTop + j]) ++diffs;
    char msg[160];
    std::snprintf(msg, sizeof(msg), "idx_panels_split >700K (keys=%d split=%d nkc=%d diffs=%zu)", kKeys, kSplit, kNkc, diffs);
    std::printf("%s\n", msg);
    expect(diffs == 0, msg);
    for (void* p : {(void*) cache.idx, (void*) d_kn, (void*) d_kb, (void*) d_q, (void*) d_qf, (void*) d_qw,
                    (void*) d_pos, (void*) d_qpan, (void*) d_klo, (void*) d_khi, (void*) d_ref, (void*) d_kc,
                    (void*) d_sel_ref, (void*) d_sel_got, d_ref_scr, d_kc_scr})
        cudaFree(p);
}

void bench_idx_panels(cudaStream_t st) {
    constexpr int kH = 4, kTop = 2048;
    constexpr int kMaxR = 16384;
    constexpr int64_t kMaxK = 65536;
    auto q_raw = rnd((size_t) kMaxR * kH * kIdxDim, -2.f, 2.f, 801);
    auto kw_raw = rnd((size_t) kMaxK * (kIdxDim + kH), -2.f, 2.f, 802);
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 803);
    auto kb = rnd(kIdxDim, -0.2f, 0.2f, 804);
    std::vector<int32_t> kpos((size_t) kMaxK);
    std::iota(kpos.begin(), kpos.end(), 0);
    SdsaCache c{};
    c.fmt = KvFmt::Fp8;
    c.idx = zeros<uint8_t>((size_t) kMaxK * kIdxRowBytes);
    float* d_kw = dev(kw_raw);
    float* d_kn = dev(kn);
    float* d_kb = dev(kb);
    int32_t* d_kpos = dev(kpos);
    float* d_q = dev(q_raw);
    float* d_qf = zeros<float>((size_t) kMaxR * kH * kIdxDim);
    float* d_qw = zeros<float>((size_t) kMaxR * kH);
    idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) kMaxK, 0, 0.04419417f, c, nullptr,
                nullptr, st);
    idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, kMaxR, kH, 0.04419417f, c, d_qf, d_qw, st);
    float* d_scores = zeros<float>((size_t) 1024 * (size_t) kMaxK);   // 256 MiB pass buffer
    uint32_t* d_kpan = zeros<uint32_t>(idx_panel_key_bytes((int) kMaxK) / sizeof(uint32_t));
    float* d_qpan = zeros<float>(idx_panel_query_bytes(kMaxR) / sizeof(float));
    int32_t* d_pos = zeros<int32_t>(kMaxR);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "ev0");
    ck(cudaEventCreate(&e1), "ev1");

    auto time_med = [&](auto&& fn, int warm = 3, int iters = 10) -> double {
        for (int i = 0; i < warm; ++i) fn();
        ck(cudaStreamSynchronize(st), "bench warm");
        std::vector<float> ms((size_t) iters);
        for (int i = 0; i < iters; ++i) {
            ck(cudaEventRecord(e0, st), "e0");
            fn();
            ck(cudaEventRecord(e1, st), "e1");
            ck(cudaEventSynchronize(e1), "sync");
            ck(cudaEventElapsedTime(&ms[(size_t) i], e0, e1), "elapsed");
        }
        std::sort(ms.begin(), ms.end());
        return ms[(size_t) (iters / 2)];
    };

    struct BenchCase {
        int R;
        int64_t keys;
        int pass;
    };
    for (const BenchCase& bc : {BenchCase{1960, 16384, 1024}, BenchCase{1024, 65536, 1024}, BenchCase{16384, 65536, 1024}}) {
        std::vector<int32_t> pos_h((size_t) bc.R);
        const int64_t p0 = bc.keys - bc.R;
        for (int r = 0; r < bc.R; ++r) pos_h[(size_t) r] = (int32_t) (p0 + r);
        ck(cudaMemcpyAsync(d_pos, pos_h.data(), (size_t) bc.R * 4, cudaMemcpyHostToDevice, st), "bench pos");
        const double old_ms = time_med([&] {
            for (int r0 = 0; r0 < bc.R; r0 += bc.pass) {
                const int nn = std::min(bc.pass, bc.R - r0);
                idx_scores(d_qf + (size_t) r0 * kH * kIdxDim, d_qw + (size_t) r0 * kH, d_pos + r0, nn, kH, kTop, c,
                           bc.keys, d_scores, bc.keys, st);
            }
        });
        const int n_panel_tot = (bc.R / 32) * 32;
        const double pack_ms = time_med([&] { idx_panels(c, (int) bc.keys, d_qf, n_panel_tot, d_kpan, d_qpan, st); });
        const double pan_ms = time_med([&] {
            idx_panels(c, (int) bc.keys, d_qf, n_panel_tot, d_kpan, d_qpan, st);
            for (int r0 = 0; r0 < bc.R; r0 += bc.pass) {
                const int nn = std::min(bc.pass, bc.R - r0);
                const int np = (nn / 32) * 32;
                if (np > 0) {
                    const int live = (int) (p0 + r0 + np);
                    idx_panel_scores(d_qpan + (size_t) r0 * kIdxDim, d_qw + (size_t) r0 * kH, d_pos + r0, np, kTop,
                                     d_kpan, live, d_scores, bc.keys, st);
                }
                if (np < nn) {
                    idx_scores(d_qf + (size_t) (r0 + np) * kH * kIdxDim, d_qw + (size_t) (r0 + np) * kH,
                               d_pos + r0 + np, nn - np, kH, kTop, c, bc.keys, d_scores + (size_t) np * bc.keys,
                               bc.keys, st);
                }
            }
        });
        std::printf("BENCH_PANELS R=%-5d keys=%-5lld pass=%-4d  idx_scores=%7.3f ms  pack=%6.3f ms  panels_total=%7.3f ms  speedup=%.2fx\n",
                    bc.R, (long long) bc.keys, bc.pass, old_ms, pack_ms, pan_ms, old_ms / pan_ms);
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (void* p : {(void*) c.idx, (void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_kpos, (void*) d_q,
                    (void*) d_qf, (void*) d_qw, (void*) d_scores, (void*) d_kpan, (void*) d_qpan, (void*) d_pos})
        cudaFree(p);
}

void bench_rows_tc(cudaStream_t st) {
    constexpr int kTop = 2048; const int64_t n_keys = 16384;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
    std::vector<int32_t> all_pos((size_t) n_keys), sel_h((size_t) 2048 * kTop), pos_h(2048, (int32_t) (n_keys - 1));
    std::iota(all_pos.begin(), all_pos.end(), 0);
    for (int r = 0; r < 2048; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 8 + (r & 7)) % n_keys);
    float *dk = dev(rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 501)), *dv = dev(rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 502));
    float *dq = dev(rnd((size_t) 2048 * 16 * kSdsaHeadDim, -1.f, 1.f, 503)), *dout = zeros<float>((size_t) 2048 * 16 * kSdsaHeadDim);
    int32_t *d_all = dev(all_pos), *d_pos = dev(pos_h), *d_sel = dev(sel_h);
    for (KvFmt fmt : {KvFmt::Int8, KvFmt::Fp8}) {
        SdsaCache c{}; c.fmt = fmt; c.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(dk, dv, kSdsaHeadDim, d_all, (int) n_keys, c, st);
        for (int H : {8, 16}) for (int R : {1024, 2048}) {
            for (int i = 0; i < 5; ++i) sdsa_attend_rows(dq, (int64_t) H * kSdsaHeadDim, d_pos, d_sel, R, H, kTop, scale, c, dout, st);
            ck(cudaStreamSynchronize(st), "warm rows");
            std::vector<float> ms_v(20);
            for (int i = 0; i < 20; ++i) {
                ck(cudaEventRecord(ev0, st), "ev0");
                sdsa_attend_rows(dq, (int64_t) H * kSdsaHeadDim, d_pos, d_sel, R, H, kTop, scale, c, dout, st);
                ck(cudaEventRecord(ev1, st), "ev1"); ck(cudaEventSynchronize(ev1), "sync");
                ck(cudaEventElapsedTime(&ms_v[(size_t) i], ev0, ev1), "elapsed");
            }
            std::sort(ms_v.begin(), ms_v.end());
            const double med = ms_v[10], tflops = (double) R * 4.0 * H * kTop * kSdsaHeadDim / (med * 1e9);
            std::printf("BENCH_ROWS fmt=%-4s H=%-2d R=%-4d k=%lld nk=%d  %7.3f ms (%5.1f TFLOP/s eff)\n",
                        fmt == KvFmt::Int8 ? "int8" : "fp8", H, R, (long long) n_keys, kTop, med, tflops);
        }
        cudaFree(c.kv);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (void* p : {(void*) dk, (void*) dv, (void*) dq, (void*) dout, (void*) d_all, (void*) d_pos, (void*) d_sel}) cudaFree(p);
}

// Compare one or four screened panels with separate dense passes. Vary one-hot
// query amplitudes across panels while keeping the first and last queries equal.
void test_idx_panel_shape(cudaStream_t st, bool bench, int rows, int ld) {
    constexpr int heads = 4, k = 2048;
    auto* keys = zeros<uint32_t>(size_t(ld) * kIdxRowBytes / 4);
    auto* queries = zeros<float>(rows * kIdxDim);
    auto* scores = zeros<float>(size_t(32) * ld);
    auto* sel = zeros<int32_t>(rows * k);
    const size_t scratch_bytes = idx_topk_scratch_bytes(32, k, ld);
    auto* scratch = zeros<uint8_t>(scratch_bytes);
    std::vector<float> q(rows * heads * kIdxDim);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            q[(r * heads + h) * kIdxDim + 32 * h] = r == rows - 1 || !r ? 1.f : float(1 << (h * (r / 32) % 4));
    auto* d_q = dev(q);
    std::mt19937 rng(749);
    for (int live : {ld / 2 + rows - 31, ld}) {
        const bool edge = live != ld;
        std::vector<uint8_t> raw(size_t(live) * kIdxRowBytes);
        std::vector<float> w(rows * heads);
        std::vector<int32_t> pos(rows);
        std::iota(pos.begin(), pos.end(), live - rows);
        for (int i = 0; i < live; ++i) {
            auto* p = raw.data() + size_t(i) * kIdxRowBytes;
            for (int h = 0; h < heads; ++h) p[h * 32] = uint8_t(32 + rng() % 64);
            const float scale = 1.f;
            std::memcpy(p + kIdxDim, &scale, sizeof(scale));
            if (edge) {
                p[0] = 0;
                p[32] = (i / 128) % 16 == 0 ? 0x38 : 0;   // concentrate winners in one stripe
            }
        }
        if (edge) {
            // Each panel samples many winners, but the whole prefix has at most 1,024.
            for (int r = 0; r < rows; r += 32) {
                for (unsigned j = 0; j < 1024u / unsigned(rows / 32); ++j) {
                    const unsigned tick = j * 64 + ((j * 2654435761u + 980026789u) >> 26);
                    const auto band = (uint64_t(tick) * ((live - rows + r + 1) / 8)) >> 16;
                    raw[band * 8 * kIdxRowBytes] = 0x38;
                }
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                // Interleave short lists, overflowing stripes and exact ties in one panel.
                w[r * heads + h] = edge ? float(r % 3 < 2 && r % 3 == h) : float(1 << ((h + r) % 4));
            }
        }
        SdsaCache cache{};
        cache.idx = dev(raw);
        auto* d_pos = dev(pos);
        auto* d_w = dev(w);
        idx_panels(cache, live, d_q, rows, keys, queries, st);
        auto separate = [&](bool filter) {
            for (int r = 0; r < rows; r += 32) {
                const int end = live - rows + r + 32;
                if (filter) {
                    expect(idx_panel_select(queries + r * kIdxDim, d_w + r * heads, d_pos + r, keys, 32, end, scores,
                                            ld, sel + r * k, scratch, st), "separate screen selected");
                } else {
                    idx_panel_scores(queries + r * kIdxDim, d_w + r * heads, d_pos + r, 32, k, keys, end, scores, ld, st);
                    idx_topk(scores, ld, d_pos + r, 32, k, end, sel + r * k, scratch, st);
                }
            }
        };
        auto run = [&](int count, int end, void* tmp) {
            return idx_panel_select(queries, d_w, d_pos, keys, count, end, scores, ld, sel, tmp, st);
        };
        expect(!run(rows, ld / 2 + rows - 32, scratch), "short first panel refused");
        expect(!run(rows, live, nullptr), "missing scratch refused");
        expect(!run(rows, live, scratch + 4), "unaligned scratch refused");
        if (rows == 128) expect(!run(64, live, scratch), "partial panel group refused");
        if (ld == 524288) expect(!run(32, live, scratch), "solo panel in smaller bucket refused");
        separate(false);
        ck(cudaStreamSynchronize(st), "dense panel");
        const auto baseline = host(sel, rows * k);
        const bool prior_screen = rows == 128 && ld == 1048576;
        if (prior_screen) {
            separate(true);
            ck(cudaStreamSynchronize(st), "separate screens");
            expect(host(sel, rows * k) == baseline, "separate screens match dense selection");
        }
        ck(cudaMemsetAsync(sel, 0xff, rows * k * sizeof(*sel), st), "clear panel selection");
        ck(cudaMemsetAsync(scores, 0xff, size_t(32) * ld * sizeof(*scores), st), "clear panel scores");
        ck(cudaMemsetAsync(scratch, 0xff, scratch_bytes, st), "clear panel scratch");
        expect(run(rows, live, scratch), "screen selected");
        ck(cudaStreamSynchronize(st), "screened panel");
        const auto got = host(sel, rows * k);
        expect(got == baseline, "screened panel matches all dense selections");
        const auto retry = host(reinterpret_cast<int32_t*>(scratch), rows);
        if (edge) {
            for (int r = 0; r < rows; ++r)
                expect(retry[r] == (r % 3 == 2 ? -1 : pos[r]), "retry only short or overflowing rows");
        } else {
            expect(std::find(retry.begin(), retry.end(), -1) != retry.end(), "screening avoids a full fallback");
        }
        for (int r = 0; r < rows; ++r) {
            if (r % 32 > 2 && r % 32 != 31) continue;
            std::vector<float> ref(pos[r] + 1);
            for (int i = 0; i <= pos[r]; ++i) {
                double dot = 0;
                for (int h = 0; h < heads; ++h)
                    dot += double(w[r * heads + h]) * q[(r * heads + h) * kIdxDim + 32 * h] *
                           host_e4m3(raw[size_t(i) * kIdxRowBytes + 32 * h]);
                ref[i] = float(dot);
            }
            const auto ids = cpu_topk_ref(ref.data(), pos[r] + 1, k);
            expect(std::equal(ids.begin(), ids.end(), got.begin() + r * k), "screened panel matches CPU selection");
        }
        std::printf("TOPKHASH %s_%d %016llx\n", rows == 32 ? "panel" : "group", live,
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        if (bench && !edge) {
            cudaEvent_t start, end;
            ck(cudaEventCreate(&start), "panel start");
            ck(cudaEventCreate(&end), "panel end");
            for (bool filtered : {false, true, true, false}) {
                ck(cudaEventRecord(start, st), "panel start");
                for (int i = 0; i < 100; ++i) {
                    if (filtered) expect(run(rows, live, scratch), "timed screen selected");
                    else separate(prior_screen);
                }
                ck(cudaEventRecord(end, st), "panel end");
                ck(cudaEventSynchronize(end), "panel sync");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, start, end), "panel elapsed");
                const double keys_read = double(rows / 32) * (live - (rows - 32) / 2);
                std::printf("BENCH idx_panel rows=%d ld=%d %-8s %.2f us/call (%.1f GB/s logical key input)\n",
                            rows, ld, filtered ? "screen" : prior_screen ? "separate" : "dense",
                            ms * 10, keys_read * kIdxRowBytes / (ms * 1e4));
            }
            cudaEventDestroy(start);
            cudaEventDestroy(end);
        }
        if (!edge) {
            // Replay the first query by itself and as the last row of a panel ending at the same key.
            const int end = pos.front() + 1;
            idx_scores(d_q, d_w, d_pos, 1, heads, k, cache, end, scores, ld, st);
            idx_topk(scores, ld, d_pos, 1, k, end, sel, scratch, st);
            ck(cudaStreamSynchronize(st), "single query");
            const auto single = host(sel, k);
            expect(std::equal(single.begin(), single.end(), got.begin()), "panel matches a single query");
            std::iota(pos.begin(), pos.end(), end - rows);
            ck(cudaMemcpyAsync(d_pos, pos.data(), rows * sizeof(*d_pos), cudaMemcpyHostToDevice, st), "shift panel");
            ck(cudaMemcpyAsync(d_w + (rows - 1) * heads, d_w, heads * sizeof(*d_w), cudaMemcpyDeviceToDevice, st), "move weights");
            expect(run(rows, end, scratch), "shifted panel selected");
            ck(cudaStreamSynchronize(st), "shifted panel");
            expect(host(sel + (rows - 1) * k, k) == single, "selection independent of panel position");
        }
        cudaFree(d_pos);
        cudaFree(d_w);
        cudaFree(cache.idx);
    }
    for (void* p : {(void*) keys, (void*) queries, (void*) scores, (void*) sel, (void*) scratch, (void*) d_q}) cudaFree(p);
}

void test_idx_panel_select(cudaStream_t st, bool bench) {
    test_idx_panel_shape(st, bench, 32, 1 << 20);
    test_idx_panel_shape(st, bench, 128, 1 << 19);
    test_idx_panel_shape(st, bench, 128, 1 << 20);
}
