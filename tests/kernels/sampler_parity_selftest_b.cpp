#include "sampler_parity.hpp"
#include "basalt/kernels/sampler_compact.hpp"

#include <random>

namespace sampler_parity_test {

// One full verification window with tied scores, varying candidate counts and absolute draw counters.
static int compact_parity() {
    using namespace basalt::kernels;
    constexpr int nv = 262144, rows = 32;
    constexpr size_t bytes = rows * 3072 * sizeof(float);
    std::vector<float> logits((size_t) nv * rows, -INFINITY);
    // The first row has finite mass below the compact prefix. It still counts towards top-p.
    std::fill_n(logits.begin(), nv, -9.f);
    for (int t = 0; t < rows; ++t) {
        const int count = t == 0 ? 1024 : 65 + 3 * t;
        for (int j = 0; j < count; ++j)
            logits[(size_t) t * nv + (j * 4099 + t) % nv] = -(j % 8) * 0.125f;
    }
    DeviceRows d(logits, rows, {}, 0);
    void* scratch = nullptr;
    check(cudaMalloc(&scratch, bytes), "compact scratch");
    SamplerParams p;
    p.seed = 654321;
    p.counter = (1ull << 32) - 3;
    p.temperature = 0.75f;
    p.min_keep = 5;
    auto draw = [&](int n, size_t room) {
        return try_sample_compact(d.l, n, nv, p, d.o, scratch, room, nullptr);
    };
    int bad = 0;
    auto compare = [&] {
        const auto want = d.sample(p, nullptr);
        check(cudaMemset(d.o, 0xfe, rows * sizeof(int)), "clear compact picks");
        if (!draw(rows, bytes)) ++bad;
        std::vector<int> got(rows);
        check(cudaMemcpy(got.data(), d.o, rows * sizeof(int), cudaMemcpyDeviceToHost), "compact picks");
        for (int t = 0; t < rows; ++t) bad += got[t] < 0 || got[t] != want[t];
        return got[0];
    };
    for (int k : {33, 64, 0}) {
        p.top_k = k;
        p.min_p = k == 33 ? 0.f : k == 64 ? 0.75f : 0.25f;
        p.top_p = k == 0 ? 1.f : 0.8f;
        compare();
    }
    const auto floor = p;
    p.min_keep = 1;
    p.top_p = .9f;
    const auto sel = mirror_sorted(logits.data(), nv, {}, p);
    for (float min_p : {0.f, .005f, .75f}) {
        p.min_p = min_p;
        const int want = mirror_pick_any(sel, nv, p, 0);
        bad += compare() != want;
        // The same counter and logits must give the same pick in a solo draw.
        p.top_k = -1;
        check(cudaMemset(d.o, 0xfe, sizeof(int)), "clear solo nucleus pick");
        if (!draw(1, bytes)) ++bad;
        int solo = -1;
        check(cudaMemcpy(&solo, d.o, sizeof(solo), cudaMemcpyDeviceToHost), "solo nucleus pick");
        bad += solo != want;
        p.top_k = 0;
    }
    p = floor;
    auto expect_retry = [&] {
        check(cudaMemset(d.o, 0xfe, 2 * sizeof(int)), "clear compact fallback");
        if (!draw(2, bytes)) ++bad;
        int got[2];
        check(cudaMemcpy(got, d.o, sizeof(got), cudaMemcpyDeviceToHost), "compact fallback");
        bad += got[0] != -1 || got[1] != -1;
    };
    // Both candidate overflow and an all-masked row must request a retry.
    std::fill_n(logits.begin(), nv, 0.f);
    std::fill_n(logits.begin() + nv, nv, -INFINITY);
    check(cudaMemcpy(d.l, logits.data(), 2 * nv * sizeof(float), cudaMemcpyHostToDevice), "compact fallback rows");
    for (int k : {0, 64}) {
        p.top_k = k;
        expect_retry();
    }
    p.top_k = 0;
    p.min_keep = 1;
    p.top_p = .9f;
    p.min_p = 0.f;
    expect_retry();
    p = floor;
    // Exactly on a nucleus boundary, then too much tail mass to certify the prefix.
    std::fill_n(logits.begin(), nv, -INFINITY);
    logits[0] = logits[1] = 0.f;
    std::fill_n(logits.begin() + nv, nv, -9.f);
    logits[nv] = 0.f;
    check(cudaMemcpy(d.l, logits.data(), 2 * nv * sizeof(float), cudaMemcpyHostToDevice), "nucleus retry rows");
    p.top_k = 0;
    p.top_p = .5f;
    p.min_p = 0.f;
    if (draw(2, bytes)) ++bad;  // min_keep > 1
    p.min_keep = 1;
    expect_retry();
    if (draw(rows, 0)) ++bad;
    p.penalty_last_n = 1;
    if (draw(rows, bytes)) ++bad;
    check(cudaFree(scratch), "free compact scratch");
    std::printf("  compact sampler: %d mismatches\n", bad);
    return bad;
}

void selftest_b(int& bad) {
    bad += compact_parity();
    const int NV = 512, NT = 4;

    // ---- fixture 13: HISTORY IDS OUTSIDE THE VOCABULARY ARE IGNORED.  The bitmap is sized for n_vocab bits; an id >=
    // n_vocab would set a bit past its end (a shared-memory write out of bounds - compute-sanitizer memcheck reports
    // it).  They can never be a candidate, so the result equals the reference without them.
    {
        std::mt19937 rng(13); std::normal_distribution<float> g(0.0f, 1.0f);
        const int H = 16;
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> hist((size_t) NT * H, -1), valid_only((size_t) NT * H, -1);
        const int junk[] = {NV, NV + 1000, 0x7fffffff, -5, 1 << 20};
        for (int t = 0; t < NT; ++t) {
            for (int j = 0; j < H; ++j) {
                const bool bogus = j % 3 == 0;
                const int v = bogus ? junk[(size_t) (j / 3) % 5] : (int) (rng() % NV);
                hist[(size_t) t * H + j] = v;
                if (!bogus) valid_only[(size_t) t * H + j] = v;
            }
            l[(size_t) t * NV + hist[(size_t) t * H + 1]] = 4.0f;     // a penalised favourite, so penalties matter
        }
        basalt::kernels::SamplerParams gp;
        gp.greedy = true; gp.temperature = 0.0f; gp.top_k = 0; gp.top_p = 1.0f;
        gp.penalty_last_n = H; gp.penalty_present = 3.0f;
        basalt::kernels::SamplerParams sp2 = gp;
        sp2.greedy = false; sp2.temperature = 0.8f; sp2.top_k = 20; sp2.top_p = 0.95f; sp2.seed = 13;
        std::vector<int> gwant((size_t) NT), swant((size_t) NT);
        for (int t = 0; t < NT; ++t) {
            const std::vector<float> lr(l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV);
            const std::vector<int> ok(valid_only.begin() + (size_t) t * H, valid_only.begin() + (size_t) (t + 1) * H);
            {   // the greedy reference with the penalty (reference_pick has none)
                int best = 0; float bv = 0; bool first = true;
                for (int v = 0; v < NV; ++v) {
                    int c = 0; for (int h : ok) if (h == v) ++c;
                    float s = lr[(size_t) v];
                    if (c > 0) { if (s <= 0.0f) s *= gp.penalty_repeat; else s /= gp.penalty_repeat; s -= gp.penalty_present; }
                    if (first || s > bv) { bv = s; best = v; first = false; }
                }
                gwant[(size_t) t] = best;
            }
            swant[(size_t) t] = sampled_reference(lr, ok, sp2, t);
        }
        bad += run("out-of-vocab history ids (greedy)", l, NT, gp, gwant, hist, H);
        bad += run("out-of-vocab history ids (sampled)", l, NT, sp2, swant, hist, H);
    }

    // ---- fixture 14: THE top_k CONTRACT.  As given: 64, 65 and 100 keep that many; 0 ("off"), a negative value and
    // anything wider than the row keep the whole row - and every row is written (an unwritten row would be read by a
    // verify window as a token; `run` pre-fills -1 so that fails here).  The rows are flat, so the list's length
    // decides the draw: the fixture must see 64, 100 and the whole row pick differently.
    {
        std::mt19937 rng(14); std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng) * 0.3f;
        basalt::kernels::SamplerParams base;
        base.top_p = 1.0f; base.temperature = 1.5f; base.seed = 14;
        auto want_of = [&](int top_k) {
            basalt::kernels::SamplerParams p = base; p.top_k = top_k;
            std::vector<int> want((size_t) NT);
            for (int t = 0; t < NT; ++t)
                want[(size_t) t] = sampled_reference({l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV},
                                                     {}, p, t);
            return want;
        };
        const std::vector<int> w64 = want_of(64), w100 = want_of(100), wall = want_of(0);
        const bool seen = w64 != w100 && w100 != wall && w64 != wall;
        std::printf("  %-34s %s\n", "top_k lengths change the draw", seen ? "yes" : "*** NO: the fixture cannot see it ***");
        bad += seen ? 0 : 1;
        struct K { const char* name; int top_k; const std::vector<int>* want; };
        const K ks[] = {{"sampled top_k=64", 64, &w64}, {"sampled top_k=65", 65, nullptr},
                        {"sampled top_k=100", 100, &w100}, {"sampled top_k=0 is the whole row", 0, &wall},
                        {"sampled top_k=-3 is the whole row", -3, &wall},
                        {"sampled top_k > n_vocab is the whole row", NV + 5, &wall}};
        for (const K& k : ks) {
            basalt::kernels::SamplerParams p = base; p.top_k = k.top_k;
            bad += run(k.name, l, NT, p, k.want ? *k.want : want_of(k.top_k));
        }
    }

    // ---- fixture 15: `penalty_rows`, host only, against the plain definition: row t = the last h tokens of tail +
    // window[0..t], -1 padded in front.  Covers a tail shorter than, equal to and longer than h.
    {
        int wrong = 0, cases = 0;
        for (int n_tail : {0, 1, 5, 63, 64, 65, 300}) {
            for (int T : {1, 3, 8}) {
                for (int h : {1, 4, 64, 100}) {
                    std::vector<int32_t> tail((size_t) n_tail), window((size_t) T);
                    for (int i = 0; i < n_tail; ++i) tail[(size_t) i] = 1000 + i;
                    for (int i = 0; i < T; ++i) window[(size_t) i] = 5000 + i;
                    std::vector<int32_t> rows((size_t) T * h, 12345);
                    basalt::kernels::penalty_rows(tail.data(), n_tail, window.data(), T, h, rows.data());
                    for (int t = 0; t < T; ++t) {
                        std::vector<int32_t> seq(tail);
                        seq.insert(seq.end(), window.begin(), window.begin() + t + 1);
                        std::vector<int32_t> expect((size_t) h, -1);
                        const int take = (int) std::min<size_t>((size_t) h, seq.size());
                        for (int j = 0; j < take; ++j) expect[(size_t) (h - take + j)] = seq[seq.size() - take + j];
                        if (!std::equal(expect.begin(), expect.end(), rows.begin() + (size_t) t * h)) ++wrong;
                        ++cases;
                    }
                    // row 0 = the old single-row staging: consumed tail, then the fed-back head last
                    std::vector<int32_t> old((size_t) h, -1);
                    const int take0 = (int) std::min<int64_t>(h, (int64_t) n_tail + 1);
                    for (int j = 0; j < take0 - 1; ++j) old[(size_t) (h - take0 + j)] = tail[(size_t) (n_tail - (take0 - 1) + j)];
                    old[(size_t) (h - 1)] = window[0];
                    if (!std::equal(old.begin(), old.end(), rows.begin())) ++wrong;
                    ++cases;
                }
            }
        }
        std::printf("  %-34s %s (%d of %d rows differ)\n", "penalty_rows layout", wrong ? "*** WRONG ***" : "matches",
                    wrong, cases);
        bad += wrong;
    }

    // A continuous stream and individual decode calls consume the same draw counters.
    {
        constexpr int count = 32, vocab = 16;
        std::vector<float> uniform(count * vocab, 0.0f);
        float* input = nullptr;
        int* output = nullptr;
        check(cudaMalloc(&input, uniform.size() * sizeof(float)), "counter logits");
        check(cudaMalloc(&output, count * sizeof(int)), "counter output");
        check(cudaMemcpy(input, uniform.data(), uniform.size() * sizeof(float), cudaMemcpyHostToDevice), "counter upload");
        basalt::kernels::SamplerParams p;
        p.top_k = vocab; p.top_p = 1.0f; p.seed = 123; p.counter = (uint64_t(1) << 32) + 7;
        basalt::kernels::sample_tokens(input, count, vocab, nullptr, 0, p, output, nullptr);
        std::vector<int> batch(count), singles(count), repeated(count);
        check(cudaMemcpy(batch.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost), "counter batch");
        for (int i = 0; i < count; ++i) {
            auto one = p; one.counter += i;
            basalt::kernels::sample_tokens(input, 1, vocab, nullptr, 0, one, output + i, nullptr);
        }
        check(cudaMemcpy(singles.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost), "counter singles");
        basalt::kernels::sample_tokens(input, count, vocab, nullptr, 0, p, output, nullptr);
        check(cudaMemcpy(repeated.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost), "counter repeated");
        bool varies = false;
        for (int i = 1; i < count; ++i) varies |= batch[i] != batch[0];
        const bool valid = batch == singles && batch == repeated && varies;
        std::printf("  sampler draw counter segmentation/repeat: %s\n", valid ? "PASS" : "FAIL");
        bad += !valid;
        cudaFree(input); cudaFree(output);
    }

    // ---- fixture 16: THE WHOLE top_k LIST, POSITION BY POSITION, UNDER TIES.  A pick shows the list
    // through one draw; this reads the list itself.  Every row holds a +inf logit, so the tail's arithmetic is NaN
    // (inf - inf), no cut fires and no draw lands: the chain returns its LAST kept entry, sel_ids[k - 1].  Launching
    // top_k = 1..64 then reads the list one position at a time - its set and its order - and 65, 100, 1,000 and the
    // whole row (0, -3) read the wide path's sorted list the same way.  The rows make the order
    // rest on the tie rule: hundreds of logits share the top finite values, spread over every split block, warp and
    // lane; -0 and +0 tie; -inf and NaN are mixed in; a row has fewer finite logits than 64 (the sentinel id 0 must
    // come out); a penalised row lands its penalised tokens exactly on other tokens' values.  Vocabularies: the
    // engine's 248,320 (a partial last split block), 100,003, 262,144 (the widest split), 262,145 (one more: the
    // one-block fallback) and 1,000.
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        int wrong = 0, probes = 0, sentinels = 0;
        for (int nv : {248320, 100003, 262144, 262145, 1000}) {
            const int T = 4, H = 64;
            std::mt19937 rng((unsigned) (1600 + nv));
            std::normal_distribution<float> g(0.0f, 1.0f);
            std::vector<float> l((size_t) nv * T);
            for (auto& v : l) v = std::floor(g(rng) * 4.0f) / 4.0f;          // quarter steps: ties everywhere
            auto spread = [&](int j) { return (int) (((int64_t) j * 7919 + 13) % nv); };
            // row 0: 20 logits at 6.25 and 300 at 6.0 over the whole row, two +inf
            float* r0 = l.data();
            for (int j = 0; j < 320; ++j) r0[spread(j)] = j < 20 ? 6.25f : 6.0f;
            r0[nv / 2] = inf;
            r0[nv - 1] = inf;
            // row 1: nothing above 0, every zero signed by its id's parity (-0 at even ids), one +inf
            float* r1 = l.data() + (size_t) nv;
            for (int v = 0; v < nv; ++v) {
                r1[v] = -std::fabs(r1[v]);
                if (r1[v] == 0.0f) r1[v] = (v & 1) ? 0.0f : -0.0f;
            }
            r1[3] = inf;
            // row 2: -inf everywhere but ten finite logits (two values), two NaN and a +inf: 11 candidates in all
            float* r2 = l.data() + (size_t) 2 * nv;
            for (int v = 0; v < nv; ++v) r2[v] = -inf;
            for (int j = 0; j < 10; ++j) r2[spread(j + 400)] = j < 5 ? 1.0f : 0.5f;
            r2[spread(500)] = qnan;
            r2[spread(501)] = qnan;
            r2[spread(502)] = inf;
            // row 3: penalties.  Window ids on block and warp edges, repeats, and ids outside the vocabulary; the
            // penalised tokens sit at 9.0, which repeat 2 / freq 0.25 / present 0.5 turns into 4.0 - 0.25 x count
            // (3.75, 3.5, ...), values the quarter-step logits share.
            float* r3 = l.data() + (size_t) 3 * nv;
            std::vector<int> hist((size_t) T * H, -1);
            int* h3 = hist.data() + (size_t) 3 * H;
            const int edges[] = {0, 1023, 1024, 4095, 4096, 8191, 8192, 12345, nv / 2 + 1, nv - 2};
            int hn = 0;
            for (int e : edges)
                if (e < nv && e != nv / 2) {
                    h3[hn++] = e;
                    if (hn % 3 == 0) h3[hn++] = e;                              // counted twice
                    r3[e] = 9.0f;
                }
            h3[hn++] = nv;                                                      // ignored: outside
            h3[hn++] = nv + 77;
            h3[hn++] = -5;
            for (int j = 0; j < 30; ++j) r3[spread(j + 600)] = j < 15 ? 3.75f : 3.5f;
            r3[nv / 2] = inf;                                                   // not in the window

            basalt::kernels::SamplerParams base;
            base.top_p = 1.0f; base.min_p = 0.0f; base.temperature = 0.8f; base.seed = 16;
            base.penalty_last_n = H; base.penalty_repeat = 2.0f; base.penalty_freq = 0.25f;
            base.penalty_present = 0.5f;
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t)
                lists.push_back(mirror_sorted(l.data() + (size_t) t * nv, nv, window_of(hist, H, t, H), base));
            DeviceRows rows(l, T, hist, H);
            std::vector<int> top_ks;
            for (int k = 1; k <= 64; ++k) top_ks.push_back(k);
            for (int k : {65, 100, 1000, 0, -3}) top_ks.push_back(k);
            for (int top_k : top_ks) {
                basalt::kernels::SamplerParams p = base;
                p.top_k = top_k;
                p.top_p = (top_k & 1) ? 0.5f : 1.0f;                            // both tail branches (NaN: no cut)
                p.counter = (uint64_t) (top_k + 3);
                const int k = sampled_k(p.top_k, nv);
                const std::vector<int> got = rows.sample(p, nullptr);
                for (int t = 0; t < T; ++t) {
                    const int want = lists[(size_t) t].ids[(size_t) (k - 1)];
                    sentinels += (t == 2 && k > 11);
                    ++probes;
                    if (got[(size_t) t] != want) {
                        if (wrong < 8)
                            std::printf("    n_vocab %d row %d top_k %d: position %d want id %d got %d\n", nv, t,
                                        p.top_k, k - 1, want, got[(size_t) t]);
                        ++wrong;
                    }
                }
            }
        }
        // the fixture must reach the sentinel (row 2 has 11 candidates) or it cannot see the "nothing left" rule
        std::printf("  %-34s %s (%d of %d positions differ; %d sentinel positions)\n", "top_k list under ties",
                    wrong || !sentinels ? "*** WRONG ***" : "matches", wrong, probes, sentinels);
        bad += wrong + (sentinels == 0);
    }

    // ---- fixture 17: SAMPLED DRAWS UNDER TIES.  The realistic chain - finite logits on half steps,
    // so dozens of tokens share each value near the top - through every stage: top_k 1 / 20 / 64 / 100 / 0 (the whole
    // row, the wide path), top_p 0.9 / 1,
    // min_p 0 / 0.05, a hot temperature that spreads the draws over the whole list, penalties off and on (half of
    // each window on the row's head, so they reorder it).  17 rows (the split's scratch is first sized for 16: this
    // regrows it), on the legacy stream and on a created one.  Observability: some picks must be tokens that tie
    // with another kept token, or the tie rule would go untested.
    {
        const int T = 17, H = 64;
        cudaStream_t cs = nullptr;
        check(cudaStreamCreate(&cs), "fixture 17 stream");
        int wrong = 0, draws = 0, tied = 0;
        for (int nv : {248320, 512}) {
            std::mt19937 rng((unsigned) (1700 + nv));
            std::normal_distribution<float> g(0.0f, 1.5f);
            std::vector<float> l((size_t) nv * T);
            for (auto& v : l) v = std::floor(g(rng) * 2.0f) / 2.0f;
            if (nv == 512)
                for (auto& v : l) v = std::floor(v / 2.0f);                    // whole steps: a few big tie groups
            std::vector<int> hist((size_t) T * H);
            for (int t = 0; t < T; ++t) {
                const float* row = l.data() + (size_t) t * nv;
                const float mx = *std::max_element(row, row + nv);
                std::vector<int> head;
                for (int v = 0; v < nv; ++v)
                    if (row[v] >= mx - 1.0f) head.push_back(v);
                for (int j = 0; j < H; ++j)
                    hist[(size_t) t * H + j] = (j & 1) ? (int) (rng() % (unsigned) nv)
                                                       : head[(size_t) (rng() % (unsigned) head.size())];
            }
            DeviceRows rows(l, T, hist, H);
            int config = 0;
            for (int pen = 0; pen < 2; ++pen) {
                basalt::kernels::SamplerParams base;
                base.temperature = 2.5f; base.seed = 17;
                base.penalty_last_n = pen ? H : 0;
                base.penalty_repeat = 1.25f; base.penalty_freq = 0.25f; base.penalty_present = 0.5f;
                std::vector<SelList> lists;
                for (int t = 0; t < T; ++t)
                    lists.push_back(mirror_sorted(l.data() + (size_t) t * nv, nv,
                                                  window_of(hist, H, t, base.penalty_last_n), base));
                for (int top_k : {1, 20, 64, 100, 0})
                    for (float top_p : {0.9f, 1.0f})
                        for (float min_p : {0.0f, 0.05f})
                            for (cudaStream_t st : {(cudaStream_t) nullptr, cs}) {
                                basalt::kernels::SamplerParams p = base;
                                p.top_k = top_k; p.top_p = top_p; p.min_p = min_p;
                                p.counter = (uint64_t) (1000 * ++config);
                                const int k = sampled_k(top_k, nv);
                                const std::vector<int> got = rows.sample(p, st);
                                for (int t = 0; t < T; ++t) {
                                    const SelList& sl = lists[(size_t) t];
                                    const int want = mirror_pick_any(sl, k, p, t);
                                    ++draws;
                                    int same = 0;
                                    for (int i = 0; i < k; ++i) {
                                        if (sl.ids[(size_t) i] != want) continue;
                                        for (int j = 0; j < k; ++j) same += sl.logit[(size_t) j] == sl.logit[(size_t) i];
                                        break;
                                    }
                                    tied += same > 1;
                                    if (got[(size_t) t] != want) {
                                        if (wrong < 8)
                                            std::printf("    n_vocab %d row %d top_k %d top_p %.2f min_p %.2f pen %d: "
                                                        "want %d got %d\n", nv, t, top_k, (double) top_p,
                                                        (double) min_p, pen, want, got[(size_t) t]);
                                        ++wrong;
                                    }
                                }
                            }
            }
        }
        cudaStreamDestroy(cs);
        std::printf("  %-34s %s (%d of %d draws differ; %d picks tie with another kept token)\n",
                    "sampled draws under ties", wrong || !tied ? "*** WRONG ***" : "matches", wrong, draws, tied);
        bad += wrong + (tied == 0);
    }

    // ---- fixture 18: THE DEFAULT PATH'S AUTOMATIC FALLBACKS.  (a) A stream under graph capture
    // (ThreadLocal mode) gets the one-block kernel, penalty bitmap in dynamic shared memory, inside the graph: the
    // capture must succeed and the replayed graph (twice) must pick the mirror's tokens; the same stream uncaptured
    // then takes the split path (its scratch is first allocated after the capture) and picks the same.  (b) More
    // rows than a split launch takes (64) fall back to one block; exactly 64 stay split.
    {
        int wrong = 0, draws = 0;
        const int H = 64;
        auto compare = [&](const char* what, const std::vector<int>& got, const std::vector<SelList>& lists, int k,
                           const basalt::kernels::SamplerParams& p) {
            for (size_t t = 0; t < got.size(); ++t) {
                const int want = mirror_pick(lists[t], k, p, (int) t);
                ++draws;
                if (got[t] != want) {
                    if (wrong < 8) std::printf("    %s row %zu: want %d got %d\n", what, t, want, got[t]);
                    ++wrong;
                }
            }
        };
        auto make = [&](int nv, int T, unsigned seed, std::vector<float>& l, std::vector<int>& hist) {
            std::mt19937 rng(seed);
            std::normal_distribution<float> g(0.0f, 1.5f);
            l.assign((size_t) nv * T, 0.0f);
            for (auto& v : l) v = std::floor(g(rng) * 2.0f) / 2.0f;
            hist.assign((size_t) T * H, 0);
            for (auto& h : hist) h = (int) (rng() % (unsigned) nv);
        };
        {
            const int nv = 248320, T = 3;
            std::vector<float> l;
            std::vector<int> hist;
            make(nv, T, 1800u, l, hist);
            basalt::kernels::SamplerParams p;
            p.top_k = 20; p.top_p = 0.9f; p.temperature = 2.5f; p.seed = 18; p.counter = 77;
            p.penalty_last_n = H; p.penalty_repeat = 1.25f; p.penalty_freq = 0.25f; p.penalty_present = 0.5f;
            const int k = sampled_k(p.top_k, nv);
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t)
                lists.push_back(mirror_select(l.data() + (size_t) t * nv, nv, window_of(hist, H, t, H), p, k));
            DeviceRows rows(l, T, hist, H);
            cudaStream_t cs = nullptr;
            check(cudaStreamCreate(&cs), "fixture 18 stream");
            check(cudaMemset(rows.o, 0xFF, (size_t) T * sizeof(int)), "fixture 18 fill");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
            basalt::kernels::sample_tokens(rows.l, T, nv, rows.h, H, p, rows.o, cs);
            check(cudaStreamEndCapture(cs, &graph), "end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            for (int replay = 0; replay < 2; ++replay) {
                check(cudaMemset(rows.o, 0xFF, (size_t) T * sizeof(int)), "fixture 18 refill");
                check(cudaGraphLaunch(exec, cs), "graph launch");
                check(cudaStreamSynchronize(cs), "graph sync");
                std::vector<int> got((size_t) T);
                check(cudaMemcpy(got.data(), rows.o, got.size() * sizeof(int), cudaMemcpyDeviceToHost), "back");
                compare("captured graph", got, lists, k, p);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            compare("same stream, uncaptured", rows.sample(p, cs), lists, k, p);
            cudaStreamDestroy(cs);
        }
        for (int T : {64, 70}) {
            const int nv = 512;
            std::vector<float> l;
            std::vector<int> hist;
            make(nv, T, 1810u + (unsigned) T, l, hist);
            basalt::kernels::SamplerParams p;
            p.top_k = 64; p.top_p = 1.0f; p.temperature = 2.5f; p.seed = 18; p.counter = (uint64_t) T;
            const int k = sampled_k(p.top_k, nv);
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t) lists.push_back(mirror_select(l.data() + (size_t) t * nv, nv, {}, p, k));
            DeviceRows rows(l, T, hist, 0);
            compare(T > 64 ? "70 rows (one block)" : "64 rows (split)", rows.sample(p, nullptr), lists, k, p);
        }
        std::printf("  %-34s %s (%d of %d draws differ)\n", "fallbacks: graph capture, row cap",
                    wrong ? "*** WRONG ***" : "matches", wrong, draws);
        bad += wrong;
    }

    // 19. Packed uint32_t allow_mask: bitwise identical to equivalent -inf entries in logit_bias across greedy,
    //     one-block (captured graph), two-launch split, fused, bitonic sort, wide sort, penalties, -inf user_bias on
    //     allowed tokens, and an all-zero mask.
    {
        int wrong = 0, draws = 0;
        cudaStream_t cap_stream = nullptr;
        check(cudaStreamCreate(&cap_stream), "fixture 19 stream");
        for (int nv : {248320, 4099}) {
            const int T = 4, H = 32;
            const size_t n_words = ((size_t) nv + 31u) / 32u;
            std::mt19937 rng(1919u + (unsigned) nv);
            std::normal_distribution<float> g(0.0f, 1.5f);
            std::uniform_real_distribution<float> ub(-2.0f, 2.0f);
            std::vector<float> l((size_t) nv * T, 0.0f);
            for (auto& v : l) v = std::floor(g(rng) * 2.0f) / 2.0f;
            std::vector<int> hist((size_t) T * H, 0);
            for (auto& h : hist) h = (int) (rng() % (unsigned) nv);
            std::vector<uint32_t> h_mask(n_words, 0u);
            std::vector<uint32_t> h_zero(n_words, 0u);
            std::vector<float> h_user((size_t) nv, 0.0f);
            std::vector<float> h_comb_only((size_t) nv, -std::numeric_limits<float>::infinity());
            std::vector<float> h_comb_user((size_t) nv, -std::numeric_limits<float>::infinity());
            std::vector<float> h_all_inf((size_t) nv, -std::numeric_limits<float>::infinity());
            for (int v = 0; v < nv; ++v) {
                if (v == 3) h_user[(size_t) v] = -std::numeric_limits<float>::infinity();
                else h_user[(size_t) v] = (v % 11 == 0) ? ub(rng) : 0.0f;
                if ((v % 19) == 3 || v == nv - 1) {
                    h_mask[(size_t) v >> 5] |= 1u << ((unsigned) v & 31u);
                    h_comb_only[(size_t) v] = 0.0f;
                    h_comb_user[(size_t) v] = h_user[(size_t) v];
                }
            }
            uint32_t* d_mask = nullptr;
            uint32_t* d_zero = nullptr;
            float* d_user = nullptr;
            float* d_comb_only = nullptr;
            float* d_comb_user = nullptr;
            float* d_all_inf = nullptr;
            check(cudaMalloc(&d_mask, n_words * sizeof(uint32_t)), "fixture 19 d_mask");
            check(cudaMalloc(&d_zero, n_words * sizeof(uint32_t)), "fixture 19 d_zero");
            check(cudaMalloc(&d_user, (size_t) nv * sizeof(float)), "fixture 19 d_user");
            check(cudaMalloc(&d_comb_only, (size_t) nv * sizeof(float)), "fixture 19 d_comb_only");
            check(cudaMalloc(&d_comb_user, (size_t) nv * sizeof(float)), "fixture 19 d_comb_user");
            check(cudaMalloc(&d_all_inf, (size_t) nv * sizeof(float)), "fixture 19 d_all_inf");
            check(cudaMemcpy(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice), "fixture 19 mask h2d");
            check(cudaMemcpy(d_zero, h_zero.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice), "fixture 19 zero h2d");
            check(cudaMemcpy(d_user, h_user.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 user h2d");
            check(cudaMemcpy(d_comb_only, h_comb_only.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 comb0 h2d");
            check(cudaMemcpy(d_comb_user, h_comb_user.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 combu h2d");
            check(cudaMemcpy(d_all_inf, h_all_inf.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 allinf h2d");
            DeviceRows rows(l, T, hist, H);
            check(basalt::kernels::sampler_wide_reserve(nv, nullptr) ? cudaSuccess : cudaErrorMemoryAllocation, "fixture 19 wide reserve");
            auto run_one_block = [&](const basalt::kernels::SamplerParams& p, int use_pen) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                check(cudaMemset(rows.o, 0xFF, (size_t) T * sizeof(int)), "fixture 19 ob fill");
                check(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal), "fixture 19 ob begin");
                basalt::kernels::sample_tokens(rows.l, T, nv, use_pen ? rows.h : nullptr, use_pen ? H : 0, p, rows.o, cap_stream);
                check(cudaStreamEndCapture(cap_stream, &gr), "fixture 19 ob end");
                check(cudaGraphInstantiate(&ex, gr, 0), "fixture 19 ob inst");
                check(cudaGraphLaunch(ex, cap_stream), "fixture 19 ob launch");
                check(cudaStreamSynchronize(cap_stream), "fixture 19 ob sync");
                std::vector<int> out((size_t) T);
                check(cudaMemcpy(out.data(), rows.o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "fixture 19 ob d2h");
                cudaGraphExecDestroy(ex);
                cudaGraphDestroy(gr);
                return out;
            };
            for (int use_user : {0, 1}) {
                for (int use_pen : {0, 1}) {
                    auto run_pair = [&](basalt::kernels::SamplerParams base, int split_mode, bool all_zero = false) {
                        if (use_pen) {
                            base.penalty_last_n = H;
                            base.penalty_repeat = 1.25f;
                            base.penalty_freq = 0.25f;
                            base.penalty_present = 0.5f;
                        }
                        basalt::kernels::SamplerParams p_ref = base;
                        p_ref.logit_bias = all_zero ? d_all_inf : (use_user ? d_comb_user : d_comb_only);
                        p_ref.allow_mask = nullptr;
                        basalt::kernels::SamplerParams p_bit = base;
                        p_bit.logit_bias = use_user ? d_user : nullptr;
                        p_bit.allow_mask = all_zero ? d_zero : d_mask;
                        std::vector<int> ref((size_t) T), got((size_t) T);
                        if (split_mode == -2) {
                            ref = run_one_block(p_ref, use_pen);
                            got = run_one_block(p_bit, use_pen);
                        } else if (split_mode < 0) {
                            ref = rows.sample(p_ref, nullptr);
                            got = rows.sample(p_bit, nullptr);
                        } else {
                            basalt::kernels::sample_tokens_split(split_mode, rows.l, T, nv, use_pen ? rows.h : nullptr,
                                                                 use_pen ? H : 0, p_ref, rows.o, nullptr, 0, nullptr, nullptr);
                            check(cudaDeviceSynchronize(), "fixture 19 ref sync");
                            check(cudaMemcpy(ref.data(), rows.o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "fixture 19 ref d2h");
                            basalt::kernels::sample_tokens_split(split_mode, rows.l, T, nv, use_pen ? rows.h : nullptr,
                                                                 use_pen ? H : 0, p_bit, rows.o, nullptr, 0, nullptr, nullptr);
                            check(cudaDeviceSynchronize(), "fixture 19 bit sync");
                            check(cudaMemcpy(got.data(), rows.o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "fixture 19 bit d2h");
                        }
                        for (int t = 0; t < T; ++t) {
                            ++draws;
                            if (got[(size_t) t] != ref[(size_t) t]) ++wrong;
                        }
                    };
                    basalt::kernels::SamplerParams gp;
                    gp.greedy = true;
                    gp.temperature = 0.0f;
                    run_pair(gp, -1);
                    run_pair(gp, -1, true);

                    basalt::kernels::SamplerParams sp;
                    sp.top_k = 20; sp.top_p = 0.95f; sp.temperature = 0.8f; sp.seed = 19; sp.counter = 42;
                    run_pair(sp, -2);
                    run_pair(sp, 0);
                    run_pair(sp, 1);
                    run_pair(sp, 2);
                    run_pair(sp, 2, true);
                    sp.top_k = 0;
                    run_pair(sp, 3);
                }
            }
            cudaFree(d_mask);
            cudaFree(d_zero);
            cudaFree(d_user);
            cudaFree(d_comb_only);
            cudaFree(d_comb_user);
            cudaFree(d_all_inf);
        }
        cudaStreamDestroy(cap_stream);
        std::printf("  %-34s %s (%d of %d draws differ)\n", "allow_mask bitmask parity",
                    wrong ? "*** WRONG ***" : "matches", wrong, draws);
        bad += wrong;
    }

    // ---- the draft pick's two calls where there are no thread-block clusters: each row's softmax probability of its
    // pick against the host, and the pick through a token map. 300 rows: more than one block of map_ids.
    {
        const int V = 1027, R = 300;
        std::mt19937 rng(14);
        std::normal_distribution<float> g(0.0f, 3.0f);
        std::vector<float> l((size_t) V * R), probs((size_t) R);
        std::vector<int32_t> ids((size_t) R), table((size_t) V), mapped((size_t) R);
        for (auto& v : l) v = g(rng);
        for (int i = 0; i < V; ++i) table[(size_t) i] = 5 * i + 3;
        for (auto& id : ids) id = (int32_t) (rng() % (unsigned) V);
        float *d_l = nullptr, *d_p = nullptr;
        int32_t *d_i = nullptr, *d_t = nullptr;
        check(cudaMalloc(&d_l, l.size() * 4), "malloc logits");
        check(cudaMalloc(&d_p, probs.size() * 4), "malloc probs");
        check(cudaMalloc(&d_i, ids.size() * 4), "malloc ids");
        check(cudaMalloc(&d_t, table.size() * 4), "malloc table");
        check(cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "copy");
        check(cudaMemcpy(d_i, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "copy");
        check(cudaMemcpy(d_t, table.data(), table.size() * 4, cudaMemcpyHostToDevice), "copy");
        basalt::kernels::row_top_prob(d_l, R, V, d_i, d_p, nullptr);
        basalt::kernels::map_ids(d_i, d_t, R, nullptr);
        check(cudaMemcpy(probs.data(), d_p, probs.size() * 4, cudaMemcpyDeviceToHost), "back");
        check(cudaMemcpy(mapped.data(), d_i, mapped.size() * 4, cudaMemcpyDeviceToHost), "back");
        int wrong = 0;
        for (int r = 0; r < R; ++r) {
            const float* row = l.data() + (size_t) r * V;
            double sum = 0;
            for (int i = 0; i < V; ++i) sum += std::exp((double) row[i] - (double) row[ids[(size_t) r]]);
            const double want = 1.0 / sum;
            if (!(std::fabs(probs[(size_t) r] - want) <= 1e-4 * want) || mapped[(size_t) r] != table[(size_t) ids[(size_t) r]]) ++wrong;
        }
        std::printf("  %-34s %s (%d of %d rows differ)\n", "row_top_prob + map_ids",
                    wrong ? "*** WRONG ***" : "matches", wrong, R);
        bad += wrong;
        cudaFree(d_l);
        cudaFree(d_p);
        cudaFree(d_i);
        cudaFree(d_t);
    }

    // ---- microbench: the probability of 4 picks over a draft vocabulary of 2,048 rows.
    {
        const int V = 2048, R = 4, N = 200;
        std::vector<float> l((size_t) V * R, 0.5f);
        const std::vector<int32_t> ids((size_t) R, 7);
        float *d_l = nullptr, *d_p = nullptr;
        int32_t* d_i = nullptr;
        cudaEvent_t a, b;
        check(cudaMalloc(&d_l, l.size() * 4), "malloc logits");
        check(cudaMalloc(&d_p, (size_t) R * 4), "malloc probs");
        check(cudaMalloc(&d_i, ids.size() * 4), "malloc ids");
        check(cudaEventCreate(&a), "event");
        check(cudaEventCreate(&b), "event");
        check(cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "copy");
        check(cudaMemcpy(d_i, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "copy");
        basalt::kernels::row_top_prob(d_l, R, V, d_i, d_p, nullptr);
        check(cudaEventRecord(a, nullptr), "record");
        for (int k = 0; k < N; ++k) basalt::kernels::row_top_prob(d_l, R, V, d_i, d_p, nullptr);
        check(cudaEventRecord(b, nullptr), "record");
        check(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        std::printf("  %-34s %.1f us a call (%d x %d)\n", "row_top_prob", ms * 1000.0f / N, R, V);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaFree(d_l);
        cudaFree(d_p);
        cudaFree(d_i);
    }
}

}  // namespace sampler_parity_test
