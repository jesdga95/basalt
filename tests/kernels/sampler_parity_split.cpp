#include "sampler_parity.hpp"

#include <random>

namespace sampler_parity_test {

// The probe (sample_tokens_probe): the same picks as sample_tokens, bit for bit; each row's query probability against
// the double reference; a row's probability the same whatever the window it is in.  Real vocabulary, random rows.
int probe_parity() {
    const int NV = 248320;
    int bad = 0;
    std::mt19937 rng(4242);
    std::normal_distribution<float> g(0.0f, 3.0f);
    struct Case { const char* name; int top_k; float top_p, min_p, temp; };
    const Case cases[] = {{"top_k 20, top_p .95, temp 0.6", 20, 0.95f, 0.0f, 0.6f},
                          {"top_k 20, top_p .95, temp 1.0", 20, 0.95f, 0.0f, 1.0f},
                          {"top_k 64, min_p .05, temp 1.5", 64, 1.0f, 0.05f, 1.5f},
                          {"top_k 0 (all), top_p .95, temp 0.6", 0, 0.95f, 0.0f, 0.6f},
                          {"top_k 1000, min_p .05, temp 1.5", 1000, 1.0f, 0.05f, 1.5f},
                          {"top_k 0 (all), top_p 1, temp 1.0", 0, 1.0f, 0.0f, 1.0f}};
    for (int T : {7, 70}) {   // 70 rows: the one-block kernel
        std::vector<float> l((size_t) NV * T);
        for (auto& v : l) v = g(rng);
        for (int t = 0; t < T; t += 2) l[(size_t) t * NV + (size_t) (t * 977) % NV] += 14.0f + (float) t;   // peaked rows
        float* d_l = nullptr;
        int *d_o = nullptr, *d_r = nullptr, *d_q = nullptr;
        float* d_p = nullptr;
        check(cudaMalloc(&d_l, l.size() * sizeof(float)), "probe logits");
        check(cudaMalloc(&d_o, (size_t) T * sizeof(int)), "probe out");
        check(cudaMalloc(&d_r, (size_t) T * sizeof(int)), "probe ref out");
        check(cudaMalloc(&d_q, (size_t) T * sizeof(int)), "probe query");
        check(cudaMalloc(&d_p, (size_t) T * sizeof(float)), "probe probs");
        check(cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "probe copy");
        for (const Case& c : cases) {
            basalt::kernels::SamplerParams p;
            p.top_k = c.top_k; p.top_p = c.top_p; p.min_p = c.min_p; p.temperature = c.temp; p.seed = 77; p.counter = 1000;
            const int k = sampled_k(p.top_k, NV);
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t) lists.push_back(mirror_sorted(l.data() + (size_t) t * NV, NV, {}, p));
            // per row: the top token, the second, the last of the list, and a token past it (the whole row: the
            // 900th), in turn
            std::vector<int> q((size_t) T);
            for (int t = 0; t < T; ++t) {
                const int m = t % 4;
                const SelList& sl = lists[(size_t) t];
                q[(size_t) t] = m == 0 ? sl.ids[0] : m == 1 ? sl.ids[1] : m == 2 ? sl.ids[(size_t) k - 1]
                              : sl.ids[(size_t) (k < NV ? k : 900)];
            }
            const int nq = T - 1;   // as the verifier asks: the last row has no draft
            check(cudaMemcpy(d_q, q.data(), (size_t) T * sizeof(int), cudaMemcpyHostToDevice), "probe query copy");
            check(cudaMemset(d_p, 0xFF, (size_t) T * sizeof(float)), "probe fill");
            basalt::kernels::sample_tokens(d_l, T, NV, nullptr, 0, p, d_r, nullptr);
            basalt::kernels::sample_tokens_probe(d_l, T, NV, nullptr, 0, p, d_o, d_q, nq, d_p, nullptr);
            check(cudaDeviceSynchronize(), "probe sync");
            std::vector<int> ref((size_t) T), got((size_t) T);
            std::vector<float> pr((size_t) T);
            check(cudaMemcpy(ref.data(), d_r, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "probe back");
            check(cudaMemcpy(got.data(), d_o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "probe back");
            check(cudaMemcpy(pr.data(), d_p, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost), "probe back");
            int pick_diff = 0, untouched = 0;
            double max_abs = 0.0, max_rel = 0.0;
            for (int t = 0; t < T; ++t) {
                if (got[(size_t) t] != ref[(size_t) t]) ++pick_diff;
                if (t >= nq) {
                    uint32_t bits;
                    std::memcpy(&bits, &pr[(size_t) t], 4);
                    if (bits != 0xFFFFFFFFu) ++untouched;   // a row past n_query is not written
                    continue;
                }
                const double want = mirror_prob_any(lists[(size_t) t], k, p, q[(size_t) t]);
                const double e = std::fabs((double) pr[(size_t) t] - want);
                max_abs = std::max(max_abs, e);
                if (want > 0.0) max_rel = std::max(max_rel, e / want);
                if ((want == 0.0) != (pr[(size_t) t] == 0.0f)) ++pick_diff;
            }
            // width: each row alone gives the same probability, bit for bit
            int width_diff = 0;
            for (int t = 0; t < std::min(nq, 8); ++t) {
                basalt::kernels::SamplerParams p1 = p;
                p1.counter = p.counter + (uint64_t) t;
                basalt::kernels::sample_tokens_probe(d_l + (size_t) t * NV, 1, NV, nullptr, 0, p1, d_o, d_q + t, 1, d_p, nullptr);
                float one = 0.0f;
                int pick1 = 0;
                check(cudaMemcpy(&one, d_p, 4, cudaMemcpyDeviceToHost), "probe width back");
                check(cudaMemcpy(&pick1, d_o, 4, cudaMemcpyDeviceToHost), "probe width back");
                if (std::memcmp(&one, &pr[(size_t) t], 4) != 0 || pick1 != ref[(size_t) t]) ++width_diff;
            }
            const bool fail = pick_diff > 0 || untouched > 0 || width_diff > 0 || max_abs > 1e-6;
            std::printf("  probe %2d rows, %-30s picks %s, prob max abs %.2e rel %.2e vs double, width %s%s\n", T, c.name,
                        pick_diff ? "DIFFER" : "identical", max_abs, max_rel, width_diff ? "DIFFERS" : "identical",
                        fail ? "  *** WRONG ***" : "");
            bad += fail ? 1 : 0;
        }
        cudaFree(d_l); cudaFree(d_o); cudaFree(d_r); cudaFree(d_q); cudaFree(d_p);
    }
    return bad;
}

// `--bench`: the sampled path alone at the engine's vocabulary, per call, on the path the environment selects.
void bench_sampled() {
    const int NV = 248320;
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(20);
    std::normal_distribution<float> g(0.0f, 3.0f);
    for (int T : {1, 4, 8}) {
        std::vector<float> l((size_t) NV * T);
        for (auto& v : l) v = g(rng);
        float* d_l = nullptr;
        int* d_o = nullptr;
        check(cudaMalloc(&d_l, l.size() * sizeof(float)), "bench logits");
        check(cudaMalloc(&d_o, (size_t) T * sizeof(int)), "bench out");
        check(cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "bench copy");
        for (int k : {20, 64, 1000, 0}) {   // 1000 and 0 (the whole vocabulary): the wide path
            basalt::kernels::SamplerParams p;
            p.top_k = k; p.top_p = 0.95f; p.temperature = 0.7f; p.seed = 1;
            for (int w = 0; w < 3; ++w) basalt::kernels::sample_tokens(d_l, T, NV, nullptr, 0, p, d_o, s);
            check(cudaStreamSynchronize(s), "bench warmup");
            cudaEvent_t e0, e1;
            check(cudaEventCreate(&e0), "event");
            check(cudaEventCreate(&e1), "event");
            const int iters = 50;
            check(cudaEventRecord(e0, s), "record");
            for (int it = 0; it < iters; ++it) {
                p.counter = (uint64_t) it;
                basalt::kernels::sample_tokens(d_l, T, NV, nullptr, 0, p, d_o, s);
            }
            check(cudaEventRecord(e1, s), "record");
            check(cudaEventSynchronize(e1), "bench sync");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("  bench: n_vocab %d, rows %d, top_k %4d, top_p 0.95: %8.1f us per call\n", NV, T, k,
                        1000.0 * (double) ms / iters);
            int* d_q = nullptr;
            float* d_p = nullptr;
            check(cudaMalloc(&d_q, (size_t) T * sizeof(int)), "bench query");
            check(cudaMalloc(&d_p, (size_t) T * sizeof(float)), "bench probs");
            check(cudaMemset(d_q, 0, (size_t) T * sizeof(int)), "bench query fill");
            check(cudaEventRecord(e0, s), "record");
            for (int it = 0; it < iters; ++it) {
                p.counter = (uint64_t) it;
                basalt::kernels::sample_tokens_probe(d_l, T, NV, nullptr, 0, p, d_o, d_q, T, d_p, s);
            }
            check(cudaEventRecord(e1, s), "record");
            check(cudaEventSynchronize(e1), "bench sync");
            check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("  bench: the same with the query probe:              %8.1f us per call\n",
                        1000.0 * (double) ms / iters);
            cudaFree(d_q);
            cudaFree(d_p);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(d_l);
        cudaFree(d_o);
    }
    cudaStreamDestroy(s);
}

// `--split`: the one-launch splits (sample_tokens_split 1, 2) and the wide path (3, at every length) against the
// two-launch split (0) on random rows at real and edge geometry: the same picks and the same probe probabilities, bit
// for bit.  A list longer than 64 takes the wide path in every split.  On narrow lists the splits 0..2 also hand out
// the same kept lists (top_ids), which hold the pick and match the host chain on rows without a bias or -inf.
// `bench`: then the per-call time of each at the engine's vocabulary and the default chain (top_k 20, top_p 0.95,
// temperature 0.6), rows 1..8, and the engine's split with its kept lists out.
int split_parity(bool bench) {
    using namespace basalt::kernels;
    int bad = 0;
    std::mt19937 rng(91);
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    const int max_t = 8, H = 80;
    constexpr int kSplits = 4;
    int* d_o[kSplits] = {};
    float* d_p[kSplits] = {};
    int* d_top[kSplits] = {};
    const int NTOP = 8;
    int* d_q = nullptr;
    int* d_h = nullptr;
    float* d_b = nullptr;
    float* d_l = nullptr;
    for (int v = 0; v < kSplits; ++v) {
        check(cudaMalloc(&d_o[v], max_t * sizeof(int)), "out");
        check(cudaMalloc(&d_p[v], max_t * sizeof(float)), "probs");
        check(cudaMalloc(&d_top[v], (size_t) max_t * NTOP * sizeof(int)), "kept lists");
    }
    const int vocabs[] = {248320, 262144, 106299, 4097, 4096, 300, 20, 7};
    const int max_nv = 262144;
    check(cudaMalloc(&d_q, max_t * sizeof(int)), "query");
    check(cudaMalloc(&d_h, (size_t) max_t * H * sizeof(int)), "history");
    check(cudaMalloc(&d_b, (size_t) max_nv * sizeof(float)), "bias");
    check(cudaMalloc(&d_l, (size_t) max_t * max_nv * sizeof(float)), "logits");
    int ncase = 0, nfail = 0, nref = 0, nref_fail = 0;
    for (int nv : vocabs) {
        for (int c = 0; c < 40; ++c) {
            const int T = 1 + c % max_t;
            std::normal_distribution<float> g(0.0f, c % 3 == 0 ? 1.0f : 4.0f);
            std::vector<float> l((size_t) T * nv);
            for (auto& v : l) v = g(rng);
            if (c % 4 == 1) for (auto& v : l) v = std::round(v * 4.0f) / 4.0f;            // many exact ties
            if (c % 7 == 2) for (size_t i = 0; i < l.size(); i += 3) l[i] = l[0];        // a wide tie
            if (c % 9 == 4) for (size_t i = 0; i < l.size(); i += 5) l[i] = -std::numeric_limits<float>::infinity();
            SamplerParams p;
            const int tk[] = {20, 0, 1, 64, 5, 20, 100, 40};
            p.top_k = tk[c % 8];
            p.top_p = (c % 5 == 0) ? 1.0f : (c % 5 == 3 ? 0.5f : 0.95f);
            p.min_p = (c % 6 == 3) ? 0.05f : 0.0f;
            p.temperature = (c % 4 == 2) ? 1.3f : 0.6f;
            p.seed = 5000 + (uint64_t) c;
            p.counter = (uint64_t) (rng() % 100000);
            const bool pen = c % 3 == 1;
            std::vector<int> hist((size_t) T * H, -1);
            if (pen) {
                p.penalty_last_n = 64; p.penalty_repeat = 1.1f; p.penalty_freq = 0.05f; p.penalty_present = 0.3f;
                for (auto& v : hist) v = (int) (rng() % (unsigned) std::min(nv, 6000)) - 3;   // some ids out of range
            }
            const bool bias = c % 10 == 7;
            if (bias) {
                std::vector<float> b((size_t) nv, 0.0f);
                for (int i = 0; i < nv; i += 13) b[(size_t) i] = (i % 2) ? 2.5f : -std::numeric_limits<float>::infinity();
                check(cudaMemcpy(d_b, b.data(), (size_t) nv * 4, cudaMemcpyHostToDevice), "bias");
                p.logit_bias = d_b;
            }
            std::vector<int> q((size_t) T);
            for (int t = 0; t < T; ++t) q[(size_t) t] = (int) (rng() % (unsigned) nv);
            check(cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "logits");
            check(cudaMemcpy(d_h, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice), "history");
            check(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "query");
            std::vector<int> o[kSplits], top[kSplits];
            std::vector<uint32_t> pb[kSplits];
            const bool narrow = sampled_k(p.top_k, nv) <= 64;   // the wide path keeps no list
            for (int v = 0; v < kSplits; ++v) {
                check(cudaMemset(d_p[v], 0xff, max_t * sizeof(float)), "probs fill");
                check(cudaMemset(d_top[v], 0x7f, (size_t) max_t * NTOP * sizeof(int)), "kept lists fill");
                SamplerParams pv = p;
                if (narrow && v < 3) { pv.top_ids = d_top[v]; pv.n_top = NTOP; }
                // Reuse the same stream's counters across a sort/fused boundary and a change of row count.
                if (v == 2 && nv == 248320 && narrow) {
                    SamplerParams prev = pv;
                    for (int k : {32, 33, 64, 1}) {
                        prev.top_k = k;
                        sample_tokens_split(v, d_l, k == 33 ? 1 : T, nv, pen ? d_h : nullptr, pen ? H : 0,
                                            prev, d_o[v], nullptr, 0, nullptr, s);
                    }
                }
                sample_tokens_split(v, d_l, T, nv, pen ? d_h : nullptr, pen ? H : 0, pv, d_o[v], d_q, T, d_p[v], s);
                check(cudaStreamSynchronize(s), "sync");
                o[v].resize((size_t) T);
                pb[v].resize((size_t) T);
                top[v].resize((size_t) T * NTOP);
                check(cudaMemcpy(o[v].data(), d_o[v], (size_t) T * 4, cudaMemcpyDeviceToHost), "out");
                check(cudaMemcpy(pb[v].data(), d_p[v], (size_t) T * 4, cudaMemcpyDeviceToHost), "probs");
                check(cudaMemcpy(top[v].data(), d_top[v], top[v].size() * 4, cudaMemcpyDeviceToHost), "kept lists");
            }
            ++ncase;
            for (int v = 1; v < kSplits; ++v) {
                bool same = o[v] == o[0];
                for (int t = 0; t < T && same; ++t) {
                    if (v < 3 || !narrow) { same = pb[v][(size_t) t] == pb[0][(size_t) t]; continue; }
                    float a, b;   // the wide path's chunked sums: the same probability to a float's last bit or two
                    std::memcpy(&a, &pb[v][(size_t) t], 4);
                    std::memcpy(&b, &pb[0][(size_t) t], 4);
                    same = (std::isnan(a) && std::isnan(b)) || std::fabs((double) a - (double) b) <= 4e-7 * std::fabs((double) b) + 1e-30;
                }
                if (!same) {
                    ++nfail;
                    std::printf("  FAIL split %d nv %d case %d T %d top_k %d: picks or probe values differ from the "
                                "two-launch split\n", v, nv, c, T, p.top_k);
                }
            }
            if (narrow) {
                for (int v = 1; v < 3; ++v)
                    if (top[v] != top[0]) {
                        ++nfail;
                        std::printf("  FAIL split %d nv %d case %d T %d: kept lists differ from the two-launch split\n",
                                    v, nv, c, T);
                    }
                // each row's pick is in its kept list, -1 only after the list
                for (int t = 0; t < T; ++t) {
                    const int* row_top = top[0].data() + (size_t) t * NTOP;
                    bool in = false, shape = true;
                    for (int i = 0; i < NTOP; ++i) {
                        if (row_top[i] == o[0][(size_t) t]) in = true;
                        if (i > 0 && row_top[i - 1] < 0 && row_top[i] >= 0) shape = false;
                        if (row_top[i] < -1 || row_top[i] >= nv) shape = false;
                    }
                    if (!shape || (!in && row_top[NTOP - 1] < 0)) {
                        ++nfail;
                        std::printf("  FAIL nv %d case %d row %d: the kept list is malformed or misses the pick\n", nv,
                                    c, t);
                    }
                }
                // and is the host chain's, on rows without a bias or -inf
                if (!bias && c % 9 != 4 && nv <= 106299)
                    for (int t = 0; t < T; ++t) {
                        const std::vector<float> row(l.begin() + (size_t) t * nv, l.begin() + (size_t) (t + 1) * nv);
                        const std::vector<int> h(hist.begin() + (size_t) t * H, hist.begin() + (size_t) (t + 1) * H);
                        std::vector<int> want = kept_reference(row, h, p);
                        want.resize((size_t) NTOP, -1);
                        ++nref;
                        if (!std::equal(want.begin(), want.end(), top[0].begin() + (size_t) t * NTOP)) {
                            ++nref_fail;
                            std::printf("  FAIL nv %d case %d row %d: the kept list differs from the host chain's\n", nv,
                                        c, t);
                        }
                    }
            }
        }
    }
    std::printf("split parity: %d cases x 2 one-launch splits and the wide path, %d mismatches; kept lists vs the host "
                "chain: %d rows, %d mismatches\n", ncase, nfail, nref, nref_fail);
    bad += nfail + nref_fail;
    {   // sample_rows_sorted parity across mixed top_k (<= 32 and 33..64), greedy skip, history penalties,
        // 16 repeated counters, and cross-kernel consistency (top_k <= 32 row in sort32 vs mixed sort64 batch).
        const int NV = 248320, R = max_t;
        std::normal_distribution<float> g(0.0f, 3.0f);
        std::vector<float> l((size_t) R * NV);
        for (auto& v : l) v = g(rng);
        for (int i = 0; i < NV; i += 7) l[(size_t) 2 * NV + i] = std::round(l[(size_t) 2 * NV + i] * 4.0f) / 4.0f;
        check(cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "rows logits");
        std::vector<int> hist((size_t) R * H, -1);
        for (auto& v : hist) v = (int) (rng() % 6000u) - 3;
        check(cudaMemcpy(d_h, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice), "rows history");
        const int r_tk[8] = {20, 32, 64, 50, 1, 64, 33, 48};
        int rows_bad = 0;
        for (int with_hist = 0; with_hist < 2; ++with_hist) {
            for (int rep = 0; rep < 16; ++rep) {
                std::vector<SamplerParams> hp((size_t) R);
                for (int t = 0; t < R; ++t) {
                    hp[(size_t) t].top_k = r_tk[t % 8];
                    hp[(size_t) t].top_p = (t % 3 == 0) ? 0.95f : 1.0f;
                    hp[(size_t) t].min_p = (t % 2 == 1) ? 0.05f : 0.0f;
                    if (t == 3) hp[(size_t) t].typical_p = 0.85f;
                    if (t == 7) { hp[(size_t) t].xtc_prob = 0.5f; hp[(size_t) t].xtc_thresh = 0.1f; }
                    hp[(size_t) t].temperature = (t == 4) ? 0.0f : (0.6f + 0.1f * (float) t);
                    hp[(size_t) t].greedy = (t == 4);
                    hp[(size_t) t].seed = 9000 + (uint64_t) t;
                    hp[(size_t) t].counter = 100 + (uint64_t) rep * 37 + (uint64_t) t * 17;
                    if (with_hist) {
                        hp[(size_t) t].penalty_last_n = 64;
                        hp[(size_t) t].penalty_repeat = 1.1f;
                        hp[(size_t) t].penalty_freq = 0.05f;
                        hp[(size_t) t].penalty_present = 0.3f;
                    }
                }
                if (!sample_rows_supported(hp.data(), R, NV, s)) {
                    ++rows_bad;
                    continue;
                }
                check(cudaMemset(d_o[2], 0x55, (size_t) R * sizeof(int)), "rows fill");
                sample_rows_sorted(d_l, R, NV, with_hist ? d_h : nullptr, with_hist ? H : 0, hp.data(), d_o[2], s);
                check(cudaStreamSynchronize(s), "rows sync");
                std::vector<int> got((size_t) R);
                check(cudaMemcpy(got.data(), d_o[2], (size_t) R * sizeof(int), cudaMemcpyDeviceToHost), "rows out");
                for (int t = 0; t < R; ++t) {
                    if (hp[(size_t) t].greedy) {
                        if (got[(size_t) t] != 0x55555555) ++rows_bad;
                        continue;
                    }
                    int ref = -1;
                    sample_tokens_split(0, d_l + (size_t) t * NV, 1, NV, with_hist ? d_h + (size_t) t * H : nullptr,
                                        with_hist ? H : 0, hp[(size_t) t], d_o[0], nullptr, 0, nullptr, s);
                    check(cudaStreamSynchronize(s), "rows ref sync");
                    check(cudaMemcpy(&ref, d_o[0], sizeof(int), cudaMemcpyDeviceToHost), "rows ref out");
                    if (got[(size_t) t] != ref) ++rows_bad;
                }
                // Cross-kernel consistency: top_k <= 32 rows in an all-<=32 batch (sort32) must match the mixed batch (sort64).
                if (rep < 8 && !with_hist) {
                    std::vector<SamplerParams> small_p{hp[0], hp[1]};
                    sample_rows_sorted(d_l, 2, NV, nullptr, 0, small_p.data(), d_o[1], s);
                    check(cudaStreamSynchronize(s), "rows small sync");
                    int sm[2] = {};
                    check(cudaMemcpy(sm, d_o[1], 2 * sizeof(int), cudaMemcpyDeviceToHost), "rows small out");
                    if (sm[0] != got[0] || sm[1] != got[1]) ++rows_bad;
                }
            }
        }
        std::printf("sample_rows_sorted mixed top_k<=64 + filters (top_p/min_p/typical_p/xtc/history): %d sampled draws + %d greedy skips, %d mismatches\n",
                    (R - 1) * 32, 32, rows_bad);
        bad += rows_bad;
    }
    if (bench) {
        const int NV = 248320;
        std::normal_distribution<float> g(0.0f, 3.0f);
        std::vector<float> l((size_t) max_t * NV);
        for (auto& v : l) v = g(rng);
        check(cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "logits");
        std::vector<int> q((size_t) max_t, 0);
        check(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "query");
        cudaEvent_t e0, e1;
        check(cudaEventCreate(&e0), "event");
        check(cudaEventCreate(&e1), "event");
        const char* names[] = {"two launches", "one launch rounds", "one launch sorted"};
        for (int top_k : {20, 64}) {
            for (int T : {1, 2, 3, 4, 7}) {
                for (int v = 0; v < 3; ++v) {
                    SamplerParams p;
                    p.top_k = top_k; p.top_p = 0.95f; p.temperature = 0.6f; p.seed = 3;
                    const int iters = 400;
                    for (int w = 0; w < 10; ++w) sample_tokens_split(v, d_l, T, NV, nullptr, 0, p, d_o[v], d_q, T - 1, d_p[v], s);
                    check(cudaStreamSynchronize(s), "warmup");
                    check(cudaEventRecord(e0, s), "record");
                    for (int it = 0; it < iters; ++it) {
                        p.counter = (uint64_t) it;
                        sample_tokens_split(v, d_l, T, NV, nullptr, 0, p, d_o[v], d_q, T - 1, d_p[v], s);
                    }
                    check(cudaEventRecord(e1, s), "record");
                    check(cudaEventSynchronize(e1), "sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                    const double us = 1000.0 * (double) ms / iters;
                    const double gbps = ((double) T * NV * sizeof(float)) / (us * 1e3);
                    std::printf("  bench: split n_vocab %d rows %d top_k %2d top_p 0.95 probe %-16s %7.2f us/call (%6.1f GB/s)\n",
                                NV, T, top_k, names[v], us, gbps);
                }
                if (top_k == 20) {
                    SamplerParams p;
                    p.top_k = top_k; p.top_p = 0.95f; p.temperature = 0.6f; p.seed = 3;
                    p.top_ids = d_top[2]; p.n_top = NTOP;
                    const int iters = 400;
                    for (int w = 0; w < 10; ++w) sample_tokens_split(2, d_l, T, NV, nullptr, 0, p, d_o[2], d_q, T - 1, d_p[2], s);
                    check(cudaStreamSynchronize(s), "warmup");
                    check(cudaEventRecord(e0, s), "record");
                    for (int it = 0; it < iters; ++it) {
                        p.counter = (uint64_t) it;
                        sample_tokens_split(2, d_l, T, NV, nullptr, 0, p, d_o[2], d_q, T - 1, d_p[2], s);
                    }
                    check(cudaEventRecord(e1, s), "record");
                    check(cudaEventSynchronize(e1), "sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                    const double us = 1000.0 * (double) ms / iters;
                    const double gbps = ((double) T * NV * sizeof(float)) / (us * 1e3);
                    std::printf("  bench: split n_vocab %d rows %d top_k %2d top_p 0.95 probe %-16s %7.2f us/call (%6.1f GB/s)\n",
                                NV, T, top_k, "sorted + kept", us, gbps);
                }
            }
        }
        // Batched sample_rows_sorted vs per-row sample_tokens (homogeneous top_k=64 and mixed top_k=20/64)
        for (int mixed = 0; mixed < 2; ++mixed) {
            std::vector<SamplerParams> hp((size_t) max_t);
            for (int t = 0; t < max_t; ++t) {
                hp[(size_t) t].top_k = (mixed && (t & 1)) ? 20 : 64;
                hp[(size_t) t].top_p = 0.95f;
                hp[(size_t) t].temperature = 0.8f;
                hp[(size_t) t].seed = 100 + (uint64_t) t;
            }
            const int iters = 200;
            for (int w = 0; w < 10; ++w) sample_rows_sorted(d_l, max_t, NV, nullptr, 0, hp.data(), d_o[2], s);
            check(cudaStreamSynchronize(s), "warmup rows");
            check(cudaEventRecord(e0, s), "record");
            for (int it = 0; it < iters; ++it) {
                for (int t = 0; t < max_t; ++t) hp[(size_t) t].counter = (uint64_t) it;
                sample_rows_sorted(d_l, max_t, NV, nullptr, 0, hp.data(), d_o[2], s);
            }
            check(cudaEventRecord(e1, s), "record");
            check(cudaEventSynchronize(e1), "sync");
            float ms_b = 0.0f;
            check(cudaEventElapsedTime(&ms_b, e0, e1), "elapsed");
            for (int w = 0; w < 10; ++w)
                for (int t = 0; t < max_t; ++t)
                    sample_tokens(d_l + (size_t) t * NV, 1, NV, nullptr, 0, hp[(size_t) t], d_o[0] + t, s);
            check(cudaStreamSynchronize(s), "warmup per-row");
            check(cudaEventRecord(e0, s), "record");
            for (int it = 0; it < iters; ++it) {
                for (int t = 0; t < max_t; ++t) {
                    hp[(size_t) t].counter = (uint64_t) it;
                    sample_tokens(d_l + (size_t) t * NV, 1, NV, nullptr, 0, hp[(size_t) t], d_o[0] + t, s);
                }
            }
            check(cudaEventRecord(e1, s), "record");
            check(cudaEventSynchronize(e1), "sync");
            float ms_s = 0.0f;
            check(cudaEventElapsedTime(&ms_s, e0, e1), "elapsed");
            const double us_b = 1000.0 * (double) ms_b / iters, us_s = 1000.0 * (double) ms_s / iters;
            const double gbps_b = ((double) max_t * NV * sizeof(float)) / (us_b * 1e3);
            std::printf("  bench: sample_rows_sorted rows %d %-10s: %7.2f us/call (%6.1f GB/s) vs %dx sample_tokens %7.2f us/call\n",
                        max_t, mixed ? "mixed20/64" : "all_top64", us_b, gbps_b, max_t, us_s);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    for (int v = 0; v < kSplits; ++v) { cudaFree(d_o[v]); cudaFree(d_p[v]); cudaFree(d_top[v]); }
    cudaFree(d_q); cudaFree(d_h); cudaFree(d_b); cudaFree(d_l);
    cudaStreamDestroy(s);
    return bad;
}

// ---- `--dist`: the engine's final distribution of one logit row, for a reference outside this file.
// tools/koboldcpp_sampler_reference.py writes a case as two lines - the parameters, then the logits - and reads
// back the probability of every token under the chain's last step (0 outside the survivors).  The row is repeated
// once per token so that `sample_tokens_split` can be asked for each token's probability in turn.
int dist_loop() {
    for (long case_no = 1;; ++case_no) {
        int nv = 0, top_k = 0, split = 0;
        basalt::kernels::SamplerParams p;
        int read = std::scanf("%d %d %f %f %f %f %f %f %f %f %f %f %f %f %f %d", &nv, &top_k, &p.top_p, &p.min_p,
                              &p.temperature, &p.tfs_z, &p.typical_p, &p.top_a, &p.xtc_prob, &p.xtc_thresh,
                              &p.dyna_low, &p.dyna_high, &p.dyna_exp, &p.smooth_factor, &p.smooth_curve, &split);
        if (read == EOF) break;
        if (read != 16 || nv < 2 || nv > 4096) {
            std::fprintf(stderr, "--dist: case %ld malformed (%d fields, n_vocab %d)\n", case_no, read, nv);
            return 2;
        }
        std::vector<float> one((size_t) nv);
        for (int v = 0; v < nv; ++v) {
            if (std::scanf("%f", &one[(size_t) v]) != 1) {
                std::fprintf(stderr, "--dist: case %ld: %d logits expected, fewer read\n", case_no, nv);
                return 2;
            }
        }
        p.top_k = top_k;
        p.min_keep = 1;
        if (split < 0) split = (top_k <= 0 || top_k > basalt::kernels::kSamplerNarrowMax) ? 3 : 2;
        // one row per token, every row the same logits, so qprob[t] is the probability of token t
        std::vector<float> rows((size_t) nv * nv);
        std::vector<int> query((size_t) nv), out((size_t) nv);
        for (int t = 0; t < nv; ++t) {
            std::copy(one.begin(), one.end(), rows.begin() + (size_t) t * nv);
            query[(size_t) t] = t;
        }
        float *dl = nullptr, *dp = nullptr;
        int *dq = nullptr, *do_ = nullptr;
        check(cudaMalloc(&dl, rows.size() * sizeof(float)), "dist logits");
        check(cudaMalloc(&dp, out.size() * sizeof(float)), "dist probs");
        check(cudaMalloc(&dq, query.size() * sizeof(int)), "dist query");
        check(cudaMalloc(&do_, out.size() * sizeof(int)), "dist out");
        check(cudaMemcpy(dl, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice), "dist upload logits");
        check(cudaMemcpy(dq, query.data(), query.size() * sizeof(int), cudaMemcpyHostToDevice), "dist upload query");
        check(cudaMemset(dp, 0xFF, out.size() * sizeof(float)), "dist fill probs");
        basalt::kernels::sample_tokens_split(split, dl, nv, nv, nullptr, 0, p, do_, dq, nv, dp, nullptr);
        check(cudaDeviceSynchronize(), "dist run");
        std::vector<float> prob((size_t) nv);
        check(cudaMemcpy(prob.data(), dp, prob.size() * sizeof(float), cudaMemcpyDeviceToHost), "dist back");
        for (int v = 0; v < nv; ++v) std::printf(v ? " %.9g" : "%.9g", prob[(size_t) v]);
        std::printf("\n");
        std::fflush(stdout);
        cudaFree(dl);
        cudaFree(dp);
        cudaFree(dq);
        cudaFree(do_);
    }
    return 0;
}


// ---- drawn drafts (speculative sampling): rows that carry a draft drawn from a proposal q keep it by min(1, p / q), else
// draw the residual.  Over many draws each row's token must follow the row's own distribution p (what plain sampling
// gives, read back through qprob), and the draft must be the token as often as sum min(p, q).  q is unlike p on purpose:
// flatter over the top, and with mass on ids p does not keep (outside top_k) and a zero on one p keeps.
int drawn_parity() {
    int bad = 0;
    const int vocab = 248320, rows = 15, Q = 16;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> one((size_t) vocab);
    for (int v = 0; v < vocab; ++v) one[(size_t) v] = 0.5f * nd(rng);
    const int top[6] = {101, 2002, 30003, 77, 123456, 248000};
    const float boost[6] = {6.0f, 5.6f, 5.2f, 4.9f, 4.4f, 4.0f};
    for (int i = 0; i < 6; ++i) one[(size_t) top[i]] = boost[i];
    std::vector<float> l((size_t) rows * vocab);
    for (int t = 0; t < rows; ++t) std::copy(one.begin(), one.end(), l.begin() + (size_t) t * vocab);
    float* dl = nullptr;
    check(cudaMalloc(&dl, l.size() * sizeof(float)), "drawn logits");
    check(cudaMemcpy(dl, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "drawn logits upload");
    // q: the six boosted ids flattened, a zero on top[3], and mass on ids outside the kept list
    std::vector<int> qid = {101, 2002, 30003, 77, 123456, 248000, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    std::vector<float> qp = {0.22f, 0.2f, 0.16f, 0.0f, 0.14f, 0.12f, 0.03f, 0.02f, 0.02f, 0.02f, 0.02f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    double qs = 0;
    for (float x : qp) qs += x;
    for (float& x : qp) x = (float) (x / qs);
    std::vector<int> hq((size_t) rows * Q);
    std::vector<float> hp((size_t) rows * Q);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < Q; ++j) { hq[(size_t) t * Q + j] = qid[(size_t) j]; hp[(size_t) t * Q + j] = qp[(size_t) j]; }
    int *dq = nullptr, *dd = nullptr, *dout = nullptr, *dquery = nullptr;
    float *dqp = nullptr, *dprob = nullptr;
    check(cudaMalloc(&dq, hq.size() * sizeof(int)), "q ids");
    check(cudaMalloc(&dqp, hp.size() * sizeof(float)), "q p");
    check(cudaMalloc(&dd, rows * sizeof(int)), "drafts");
    check(cudaMalloc(&dout, rows * sizeof(int)), "out");
    check(cudaMalloc(&dquery, rows * sizeof(int)), "query");
    check(cudaMalloc(&dprob, rows * sizeof(float)), "prob");
    check(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(int), cudaMemcpyHostToDevice), "q ids upload");
    check(cudaMemcpy(dqp, hp.data(), hp.size() * sizeof(float), cudaMemcpyHostToDevice), "q p upload");
    std::discrete_distribution<int> qdraw(qp.begin(), qp.end());
    int* dtop = nullptr;
    check(cudaMalloc(&dtop, (size_t) rows * 32 * sizeof(int)), "kept lists");
    for (const int top_k : {20, 32}) for (const int split : {0, 1, 2}) {
        basalt::kernels::SamplerParams p;
        p.top_k = top_k; p.top_p = 0.95f; p.temperature = 0.9f; p.seed = 99;
        // the ids that can come out: the kept list (top_ids) and q's; p of each queried through qprob (rows ask for
        // different ids)
        p.top_ids = dtop; p.n_top = 32;
        basalt::kernels::sample_tokens_split(split, dl, rows, vocab, nullptr, 0, p, dout, nullptr, 0, nullptr, nullptr);
        std::vector<int> kept_list(32);
        check(cudaMemcpy(kept_list.data(), dtop, 32 * sizeof(int), cudaMemcpyDeviceToHost), "kept list read");
        p.top_ids = nullptr; p.n_top = 0;
        std::vector<int> ids = qid;
        for (int v : kept_list)
            if (v >= 0 && std::find(ids.begin(), ids.end(), v) == ids.end()) ids.push_back(v);
        std::vector<double> pw(ids.size(), 0.0);
        for (size_t i0 = 0; i0 < ids.size(); i0 += rows) {
            std::vector<int> qq((size_t) rows, ids[0]);
            for (int t = 0; t < rows && i0 + t < ids.size(); ++t) qq[(size_t) t] = ids[i0 + t];
            std::vector<float> pr((size_t) rows);
            check(cudaMemcpy(dquery, qq.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "query upload");
            basalt::kernels::sample_tokens_split(split, dl, rows, vocab, nullptr, 0, p, dout, dquery, rows, dprob, nullptr);
            check(cudaMemcpy(pr.data(), dprob, rows * sizeof(float), cudaMemcpyDeviceToHost), "prob read");
            for (int t = 0; t < rows && i0 + t < ids.size(); ++t) pw[i0 + t] = pr[(size_t) t];
        }
        double pin = 0, keep_want = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            pin += pw[i];
            if (i < qp.size()) keep_want += std::min(pw[i], (double) qp[i]);
        }
        if (pin < 0.999) { std::printf("drawn: the test's ids hold only %.4f of p\n", pin); ++bad; continue; }
        // many windows: drafts drawn from q on the host, the rows drawn with the window's counter
        p.q_ids = dq; p.q_p = dqp; p.q_n = Q; p.drafts = dd; p.n_drawn = rows;
        const int calls = 12000;
        std::vector<double> hist(ids.size(), 0.0);
        double kept = 0, other = 0, n = 0;
        std::vector<int> dr((size_t) rows), out((size_t) rows);
        for (int c = 0; c < calls; ++c) {
            for (int t = 0; t < rows; ++t) dr[(size_t) t] = qid[(size_t) qdraw(rng)];
            check(cudaMemcpy(dd, dr.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "drafts upload");
            p.counter = (uint64_t) c * rows;
            basalt::kernels::sample_tokens_split(split, dl, rows, vocab, nullptr, 0, p, dout, nullptr, 0, nullptr, nullptr);
            check(cudaMemcpy(out.data(), dout, rows * sizeof(int), cudaMemcpyDeviceToHost), "out read");
            for (int t = 0; t < rows; ++t) {
                n += 1;
                kept += out[(size_t) t] == dr[(size_t) t];
                const auto it = std::find(ids.begin(), ids.end(), out[(size_t) t]);
                if (it == ids.end()) other += 1;
                else hist[(size_t) (it - ids.begin())] += 1;
            }
        }
        double tv = other / n;
        for (size_t i = 0; i < ids.size(); ++i) tv += std::fabs(hist[i] / n - pw[i]);
        tv *= 0.5;
        const double keep = kept / n;
        // 180,000 draws: the TV of an exact sampler over these few ids is about 0.003
        const bool ok = tv < 0.008 && std::fabs(keep - keep_want) < 0.006 && other == 0;
        std::printf("drawn: top_k %d split %d  TV %.4f  kept %.4f (sum min(p,q) %.4f)%s\n", top_k, split, tv, keep,
                    keep_want, ok ? "" : "  FAIL");
        bad += ok ? 0 : 1;
    }
    // Wide drawn drafts (top_k > 64 and top_k = 0 across 248,320 logits): verified against sample_wide's qprob over
    // multi-pass windows (rows = 15 > kWideRows = 8), plus per-call timing on 8 rows vs plain sample_wide.
    {
        std::vector<float> wone = one;
        const int wtop[10] = {101, 2002, 30003, 77, 123456, 248000, 5, 6, 7, 8};
        const float wboost[10] = {16.2f, 15.8f, 15.4f, 15.0f, 14.5f, 14.1f, 13.5f, 13.0f, 12.4f, 11.8f};
        for (int i = 0; i < 10; ++i) wone[(size_t) wtop[i]] = wboost[i];
        std::vector<float> wl((size_t) rows * vocab);
        for (int t = 0; t < rows; ++t) std::copy(wone.begin(), wone.end(), wl.begin() + (size_t) t * vocab);
        check(cudaMemcpy(dl, wl.data(), wl.size() * sizeof(float), cudaMemcpyHostToDevice), "wide drawn logits upload");
        for (const int top_k : {256, 0}) {
            basalt::kernels::SamplerParams p;
            p.top_k = top_k; p.top_p = 0.90f; p.temperature = 0.9f; p.seed = 137;
            std::vector<int> ids = qid;
            std::vector<double> pw(ids.size(), 0.0);
            for (size_t i0 = 0; i0 < ids.size(); i0 += rows) {
                std::vector<int> qq((size_t) rows, ids[0]);
                for (int t = 0; t < rows && i0 + t < ids.size(); ++t) qq[(size_t) t] = ids[i0 + t];
                std::vector<float> pr((size_t) rows);
                check(cudaMemcpy(dquery, qq.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "wide query upload");
                basalt::kernels::sample_tokens_split(3, dl, rows, vocab, nullptr, 0, p, dout, dquery, rows, dprob, nullptr);
                check(cudaMemcpy(pr.data(), dprob, rows * sizeof(float), cudaMemcpyDeviceToHost), "wide prob read");
                for (int t = 0; t < rows && i0 + t < ids.size(); ++t) pw[i0 + t] = pr[(size_t) t];
            }
            double pin = 0, keep_want = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                pin += pw[i];
                if (i < qp.size()) keep_want += std::min(pw[i], (double) qp[i]);
            }
            if (pin < 0.999) { std::printf("drawn wide: ids hold only %.4f of p\n", pin); ++bad; continue; }
            p.q_ids = dq; p.q_p = dqp; p.q_n = Q; p.drafts = dd; p.n_drawn = rows;
            const int calls = 12000;
            std::vector<double> hist(ids.size(), 0.0);
            double kept = 0, other = 0, n = 0;
            std::vector<int> dr((size_t) rows), out((size_t) rows);
            for (int c = 0; c < calls; ++c) {
                for (int t = 0; t < rows; ++t) dr[(size_t) t] = qid[(size_t) qdraw(rng)];
                check(cudaMemcpy(dd, dr.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "wide drafts upload");
                p.counter = (uint64_t) c * rows;
                basalt::kernels::sample_tokens_split(3, dl, rows, vocab, nullptr, 0, p, dout, nullptr, 0, nullptr, nullptr);
                check(cudaMemcpy(out.data(), dout, rows * sizeof(int), cudaMemcpyDeviceToHost), "wide out read");
                for (int t = 0; t < rows; ++t) {
                    n += 1;
                    kept += out[(size_t) t] == dr[(size_t) t];
                    const auto it = std::find(ids.begin(), ids.end(), out[(size_t) t]);
                    if (it == ids.end()) other += 1;
                    else hist[(size_t) (it - ids.begin())] += 1;
                }
            }
            double tv = other / n;
            for (size_t i = 0; i < ids.size(); ++i) tv += std::fabs(hist[i] / n - pw[i]);
            tv *= 0.5;
            const double keep = kept / n;
            cudaStream_t gs = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            check(cudaStreamCreate(&gs), "wide bench stream");
            check(cudaEventCreate(&e0), "e0");
            check(cudaEventCreate(&e1), "e1");
            const int b_rows = 8, iters = 400;
            basalt::kernels::sampler_wide_reserve(vocab, gs);
            basalt::kernels::SamplerParams pb = p;
            pb.n_drawn = b_rows - 1;
            for (int w = 0; w < 20; ++w) basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            check(cudaStreamSynchronize(gs), "warm couple");
            check(cudaEventRecord(e0, gs), "rec0");
            for (int it = 0; it < iters; ++it) {
                pb.counter = (uint64_t) it * b_rows;
                basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            }
            check(cudaEventRecord(e1, gs), "rec1");
            check(cudaEventSynchronize(e1), "sync1");
            float ms_couple = 0.0f, ms_plain = 0.0f;
            check(cudaEventElapsedTime(&ms_couple, e0, e1), "el couple");
            pb.n_drawn = 0;
            for (int w = 0; w < 20; ++w) basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            check(cudaStreamSynchronize(gs), "warm plain");
            check(cudaEventRecord(e0, gs), "rec2");
            for (int it = 0; it < iters; ++it) {
                pb.counter = (uint64_t) it * b_rows;
                basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            }
            check(cudaEventRecord(e1, gs), "rec3");
            check(cudaEventSynchronize(e1), "sync3");
            check(cudaEventElapsedTime(&ms_plain, e0, e1), "el plain");
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaStreamDestroy(gs);
            const double us_couple = (double) ms_couple * 1000.0 / iters;
            const double us_plain = (double) ms_plain * 1000.0 / iters;
            const double gbps = ((double) b_rows * vocab * sizeof(float)) / (us_couple * 1e3);
            const bool ok = tv < 0.008 && std::fabs(keep - keep_want) < 0.006 && other == 0;
            std::printf("drawn: top_k %d split 3  TV %.4f  kept %.4f (sum min(p,q) %.4f)  %.1f us/call (%.1f GB/s, plain %.1f us)%s\n",
                        top_k, tv, keep, keep_want, us_couple, gbps, us_plain, ok ? "" : "  FAIL");
            bad += ok ? 0 : 1;
        }
    }
    cudaFree(dl); cudaFree(dq); cudaFree(dqp); cudaFree(dd); cudaFree(dout); cudaFree(dquery); cudaFree(dprob); cudaFree(dtop);
    return bad;
}

}  // namespace sampler_parity_test
