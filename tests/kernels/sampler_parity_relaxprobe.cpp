// tests/kernels/sampler_parity_relaxprobe.cpp - the greedy relaxed-drafting probe against a double reference.
//
// greedy_relax_probe is the lossy flag's probe: for every row of a greedy verify window it writes the raw
// temperature-1 probability of that row's draft-child token (the query), so the tree walk can keep a near-tie
// child the exact argmax pick missed.  The pick itself is not here and never relaxes; what must be exact is the
// probability, because the walk's keep/drop decision compares it against the relax fraction of the pick's
// probability.  The reference is the softmax in double precision; the kernel is float with a two-pass
// (max, then sum of exp) reduction, so the bound is relative, not bitwise.
#include "sampler_parity.hpp"

namespace sampler_parity_test {

// the temperature-1 softmax probability of token q in the row, in double; 0 for a query outside the vocabulary
static double relax_ref_prob(const float* row, int n_vocab, int q) {
    if (q < 0 || q >= n_vocab) return 0.0;
    double mx = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < n_vocab; ++v) mx = std::max(mx, (double) row[v]);
    double sum = 0.0;
    for (int v = 0; v < n_vocab; ++v) sum += std::exp((double) row[v] - mx);
    return sum > 0.0 ? std::exp((double) row[q] - mx) / sum : 0.0;
}

int relax_probe_parity() {
    const int NV = 248320;   // the engine's vocabulary, as the probe test's
    int bad = 0;
    std::mt19937 rng(9797);
    std::normal_distribution<float> g(0.0f, 3.0f);
    for (int T : {7, 70}) {
        std::vector<float> l((size_t) NV * T);
        for (auto& v : l) v = g(rng);
        for (int t = 0; t < T; t += 2) l[(size_t) t * NV + (size_t) (t * 977) % NV] += 14.0f + (float) t;   // peaked rows
        float* d_l = nullptr;
        int* d_q = nullptr;
        float* d_p = nullptr;
        check(cudaMalloc(&d_l, l.size() * sizeof(float)), "relax logits");
        check(cudaMalloc(&d_q, (size_t) T * sizeof(int)), "relax query");
        check(cudaMalloc(&d_p, (size_t) T * sizeof(float)), "relax probs");
        check(cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "relax copy");
        // the query mix a verify window really carries: the row's own argmax (probability near the top), a
        // mid-list token, a tail token, and the rows that end a window or have no surviving child (q < 0,
        // q past the vocabulary - both must write exactly 0.0f, never leave the slot unwritten)
        std::vector<int> q((size_t) T);
        for (int t = 0; t < T; ++t) {
            const float* row = l.data() + (size_t) t * NV;
            const int am = (int) (std::max_element(row, row + NV) - row);
            q[(size_t) t] = t % 5 == 0 ? am : t % 5 == 1 ? (t * 131) % NV : t % 5 == 2 ? (NV - 1 - (t * 17) % 1000)
                            : t % 5 == 3 ? -1 : NV + 7;
        }
        check(cudaMemcpy(d_q, q.data(), (size_t) T * sizeof(int), cudaMemcpyHostToDevice), "relax query copy");
        check(cudaMemset(d_p, 0xFF, (size_t) T * sizeof(float)), "relax fill");
        basalt::kernels::greedy_relax_probe(d_l, T, NV, d_q, d_p, nullptr);
        check(cudaDeviceSynchronize(), "relax sync");
        std::vector<float> pr((size_t) T);
        check(cudaMemcpy(pr.data(), d_p, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost), "relax back");
        int unwritten = 0, zero_wrong = 0;
        double max_abs = 0.0, max_rel = 0.0;
        for (int t = 0; t < T; ++t) {
            uint32_t bits;
            std::memcpy(&bits, &pr[(size_t) t], 4);
            if (bits == 0xFFFFFFFFu) { ++unwritten; continue; }   // every row is written, valid query or not
            const double want = relax_ref_prob(l.data() + (size_t) t * NV, NV, q[(size_t) t]);
            if ((want == 0.0) != (pr[(size_t) t] == 0.0f)) ++zero_wrong;
            const double e = std::fabs((double) pr[(size_t) t] - want);
            max_abs = std::max(max_abs, e);
            if (want > 0.0) max_rel = std::max(max_rel, e / want);
        }
        // width: a row alone in the batch gives the same probability, bit for bit (the kernel is one block a row)
        int width_diff = 0;
        for (int t = 0; t < std::min(T, 8); ++t) {
            basalt::kernels::greedy_relax_probe(d_l + (size_t) t * NV, 1, NV, d_q + t, d_p, nullptr);
            float one = 0.0f;
            check(cudaMemcpy(&one, d_p, 4, cudaMemcpyDeviceToHost), "relax width back");
            if (std::memcmp(&one, &pr[(size_t) t], 4) != 0) ++width_diff;
        }
        // the walk compares the probe against a fraction of the pick's probability - ratios, so the relative
        // error is the criterion that matters.  the absolute one stays as a coarse sanity bound: float's two-pass
        // reduction over 248k entries rounds near-1 probabilities by a few 1e-6 absolutely (rel ~5e-6), which is
        // reduction noise, not error; an absolute slip past 1e-4 no rounding explains.
        const bool fail = unwritten > 0 || zero_wrong > 0 || width_diff > 0 || max_abs > 1e-4 || max_rel > 1e-4;
        std::printf("  relax-probe %2d rows: written %s, zeros %s, width %s, prob max abs %.2e rel %.2e vs double%s\n",
                    T, unwritten ? "MISSING *** WRONG ***" : "all", zero_wrong ? "MISMATCH *** WRONG ***" : "exact",
                    width_diff ? "DIFFERS *** WRONG ***" : "identical", max_abs, max_rel, fail ? "  *** WRONG ***" : "");
        bad += fail ? 1 : 0;
        cudaFree(d_l); cudaFree(d_q); cudaFree(d_p);
    }
    return bad;
}

// `--bench`: the probe alone at the engine's vocabulary, per call, against the bytes it must move - one read of the
// row per pass, two passes, so 2x rows x n_vocab x 4 bytes at the card's bandwidth is the roofline.
void bench_relax_probe() {
    const int NV = 248320;
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(31);
    std::normal_distribution<float> g(0.0f, 3.0f);
    for (int T : {4, 16}) {   // the verify windows of the engine's drafting depths
        std::vector<float> l((size_t) NV * T);
        for (auto& v : l) v = g(rng);
        std::vector<int> q((size_t) T, 42);
        float* d_l = nullptr;
        int* d_q = nullptr;
        float* d_p = nullptr;
        check(cudaMalloc(&d_l, l.size() * sizeof(float)), "bench relax logits");
        check(cudaMalloc(&d_q, (size_t) T * sizeof(int)), "bench relax query");
        check(cudaMalloc(&d_p, (size_t) T * sizeof(float)), "bench relax probs");
        check(cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "bench relax copy");
        check(cudaMemcpy(d_q, q.data(), (size_t) T * sizeof(int), cudaMemcpyHostToDevice), "bench relax qcopy");
        for (int w = 0; w < 3; ++w) basalt::kernels::greedy_relax_probe(d_l, T, NV, d_q, d_p, s);
        check(cudaStreamSynchronize(s), "bench relax warmup");
        cudaEvent_t e0, e1;
        check(cudaEventCreate(&e0), "event");
        check(cudaEventCreate(&e1), "event");
        const int iters = 200;
        check(cudaEventRecord(e0, s), "event");
        for (int i = 0; i < iters; ++i) basalt::kernels::greedy_relax_probe(d_l, T, NV, d_q, d_p, s);
        check(cudaEventRecord(e1, s), "event");
        check(cudaStreamSynchronize(s), "bench relax sync");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        const double us = (double) ms * 1000.0 / iters;
        const double bytes = 2.0 * (double) T * NV * 4.0;   // two passes over every row
        std::printf("  relax-probe bench: %2d rows x %d vocab: %.1f us/call, %.0f GB/s of %.0f MB moved\n", T, NV, us,
                    bytes / (us * 1e-6) / 1e9, bytes / 1e6);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(d_l); cudaFree(d_q); cudaFree(d_p);
    }
    check(cudaStreamDestroy(s), "stream destroy");
}

}  // namespace sampler_parity_test
