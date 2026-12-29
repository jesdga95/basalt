// src/models/mistral5/kernels/route_skip_parity.cpp - GPU parity for --route-tail-skip on Mistral 5:
//   1. latent_combine past a dropped entry (weight 0), whatever its stale row holds
//   2. route_tail_skip over a decode window of up to 16 rows against the rule written out on the host, and its microbench
//   3. moe_plan leaves the dropped entries (id -1) out of the groups
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The largest |got - ref| / (|ref| + floor) over the values.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, double floor) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + floor);
        m = std::isfinite(e) ? std::max(m, e) : HUGE_VAL;   // a NaN or Inf fails the check, std::max would drop it
    }
    return m;
}

void test_latent_combine_dropped() {
    const int R = 5;
    const float eps = 1e-5f;
    // an entry of weight 0 (one route_tail_skip dropped) adds nothing, whatever its row holds: here NaN, in both the
    // register columns and the loop past them, and a row of which every entry is dropped
    for (const auto& [K3, L3] : {std::pair<int, int>{10, 768}, {10, 1280}, {16, 1024}, {3, 1000}}) {
        auto e3 = rnd((size_t) R * K3 * L3, -1, 1, 14), w3 = rnd((size_t) R * K3, 0.1f, 1, 15), n3 = rnd(L3, 0.5f, 1.5f, 16);
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < K3; ++j)
                if (r == 0 || (r + j) % 3 == 0) {
                    w3[(size_t) r * K3 + j] = 0.f;
                    for (int i = 0; i < L3; ++i) e3[((size_t) r * K3 + j) * L3 + i] = std::nanf("");
                }
        float *d_e3 = dev(e3), *d_w3 = dev(w3), *d_n3 = dev(n3), *d_o3 = dev(std::vector<float>((size_t) R * L3, 1.f));
        latent_combine(d_e3, d_w3, R, K3, L3, d_n3, eps, d_o3, nullptr);
        std::vector<double> ref((size_t) R * L3);
        for (int r = 0; r < R; ++r) {
            double ss = 0;
            for (int i = 0; i < L3; ++i) {
                double v = 0;
                for (int j = 0; j < K3; ++j)
                    if (w3[(size_t) r * K3 + j] != 0.f) v += (double) w3[(size_t) r * K3 + j] * e3[((size_t) r * K3 + j) * L3 + i];
                ref[(size_t) r * L3 + i] = v;
                ss += v * v;
            }
            for (int i = 0; i < L3; ++i) ref[(size_t) r * L3 + i] *= n3[i] / std::sqrt(ss / L3 + eps);
        }
        expect(rel_err(host(d_o3, ref.size()), ref, 1e-2) < 1e-4, "latent_combine with dropped entries");
        cudaFree(d_e3);
        cudaFree(d_w3);
        cudaFree(d_n3);
        cudaFree(d_o3);
    }
}

// ---- --route-tail-skip over a decode window ----------------------------------------------------------------------

// basalt::kernels::route_tail_skip (a table of slots, -1 off the card) against the rule written out on the host: an entry whose expert is off the card is
// dropped (id -1, weight 0) when every entry of the window naming that expert ranks R or lower by weight in its token
// (the heavier first, a tie to the lower slot); the others are untouched. The counts are the entries, those off the card
// and those dropped. The weights tie on purpose and a small expert pool repeats experts across the rows.
void skip_window(int32_t* ids, float* w, const int32_t* tab, int n, int k, int R, int n_expert, unsigned long long* counts) {
    basalt::kernels::ResidentTabs held;
    held.add(tab);
    basalt::kernels::route_tail_skip(ids, w, held, n, k, R, n_expert, counts, nullptr, basalt::kernels::kRouteTailSkipWide);
}

void test_route_tail_skip() {
    const int n_expert = 40, k = 10;
    std::mt19937 g(21);
    int dropped = 0, kept_off = 0;
    for (const int rows : {1, 4, 16}) {
        for (const int R : {1, 2, 4, 6, 9}) {
            const int n = rows * k;
            std::vector<int32_t> ids(n);
            std::vector<float> w(n);
            for (int r = 0; r < rows; ++r) {
                std::vector<int32_t> pool(n_expert);
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), g);
                for (int j = 0; j < k; ++j) {
                    ids[(size_t) r * k + j] = pool[j];
                    w[(size_t) r * k + j] = (float) (g() % 6 + 1) / 8.f;
                }
            }
            std::vector<int32_t> tab(n_expert);
            for (auto& t : tab) t = g() % 2 ? (int32_t) (g() % 4) : -1;

            std::vector<uint8_t> tail(n);
            for (int i = 0; i < n; ++i) {
                const int base = i - i % k;
                int rank = 0;
                for (int j = 0; j < k; ++j) rank += w[base + j] > w[i] || (w[base + j] == w[i] && base + j < i);
                tail[i] = rank >= R;
            }
            std::vector<int32_t> want_ids = ids;
            std::vector<float> want_w = w;
            unsigned long long want_c[3] = {(unsigned long long) n, 0, 0};
            for (int i = 0; i < n; ++i) {
                const bool off = tab[ids[i]] < 0;
                bool drop = off;
                for (int j = 0; drop && j < n; ++j) drop = ids[j] != ids[i] || tail[j];
                want_c[1] += off;
                want_c[2] += drop;
                if (drop) want_ids[i] = -1, want_w[i] = 0.f;
                dropped += drop;
                kept_off += off && !drop;
            }

            int32_t* d_ids = dev(ids);
            float* d_w = dev(w);
            int32_t* d_tab = dev(tab);
            unsigned long long* d_c = zeros<unsigned long long>(3);
            skip_window(d_ids, d_w, d_tab, n, k, R, n_expert, d_c);
            const auto got_c = host(d_c, 3);
            char label[96];
            std::snprintf(label, sizeof label, "route_tail_skip %d rows, R=%d", rows, R);
            expect(host(d_ids, n) == want_ids && host(d_w, n) == want_w, label);
            expect(got_c[0] == want_c[0] && got_c[1] == want_c[1] && got_c[2] == want_c[2], "route_tail_skip counts");

            // the same window without the counters
            cudaMemcpy(d_ids, ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), n * sizeof(float), cudaMemcpyHostToDevice);
            skip_window(d_ids, d_w, d_tab, n, k, R, n_expert, nullptr);
            expect(host(d_ids, n) == want_ids && host(d_w, n) == want_w, "route_tail_skip without counts");

            // a rank outside 1..k-1 leaves the window as it is, and the counters too
            for (const int bad : {-1, 0, k}) {
                cudaMemcpy(d_ids, ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_w, w.data(), n * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemset(d_c, 0, 3 * sizeof(unsigned long long));
                skip_window(d_ids, d_w, d_tab, n, k, bad, n_expert, d_c);
                expect(host(d_ids, n) == ids && host(d_w, n) == w && host(d_c, 3) == std::vector<unsigned long long>(3),
                       "route_tail_skip leaves an out-of-range rank alone");
            }
            cudaFree(d_ids);
            cudaFree(d_w);
            cudaFree(d_tab);
            cudaFree(d_c);
        }
    }
    expect(dropped > 0 && kept_off > 0, "route_tail_skip test drops some entries and keeps some off the card");

    // the limit is max_entries (kRouteTailSkipMax unless the caller asks for more) and never past kRouteTailSkipWide
    const auto limit = [&](int n, bool wide, bool runs) {
        std::vector<int32_t> ids(n);
        for (int i = 0; i < n; ++i) ids[(size_t) i] = i % 2;   // expert 1 ranks last in every token of 2: dropped if it runs
        const std::vector<float> w(n, 0.5f);
        const std::vector<int32_t> tab(8, -1);
        int32_t* d_ids = dev(ids);
        float* d_w = dev(w);
        int32_t* d_tab = dev(tab);
        unsigned long long* d_c = zeros<unsigned long long>(3);
        basalt::kernels::ResidentTabs held;
        held.add(d_tab);
        if (wide)
            basalt::kernels::route_tail_skip(d_ids, d_w, held, n, 2, 1, 8, d_c, nullptr, basalt::kernels::kRouteTailSkipWide);
        else
            basalt::kernels::route_tail_skip(d_ids, d_w, held, n, 2, 1, 8, d_c, nullptr);
        const std::vector<unsigned long long> want =
            runs ? std::vector<unsigned long long>{(unsigned long long) n, (unsigned long long) n, (unsigned long long) n / 2}
                 : std::vector<unsigned long long>(3);
        char label[96];
        std::snprintf(label, sizeof label, "route_tail_skip limit: %d entries, %s", n, wide ? "wide" : "default");
        expect(host(d_c, 3) == want && (runs || (host(d_ids, n) == ids && host(d_w, n) == w)), label);
        cudaFree(d_ids);
        cudaFree(d_w);
        cudaFree(d_tab);
        cudaFree(d_c);
    };
    limit(basalt::kernels::kRouteTailSkipMax, false, true);
    limit(basalt::kernels::kRouteTailSkipMax + 2, false, false);
    limit(basalt::kernels::kRouteTailSkipWide, true, true);
    limit(basalt::kernels::kRouteTailSkipWide + 2, true, false);

    // a decode window of 16 rows
    const int rows = 16, n = rows * k;
    std::vector<int32_t> ids(n);
    std::vector<float> w = rnd(n, 0.f, 1.f, 22);
    for (int i = 0; i < n; ++i) ids[i] = (int32_t) (i % k + (i / k % 3) * k);
    std::vector<int32_t> tab(n_expert, -1);
    int32_t *d_ids = dev(ids), *d_ids0 = dev(ids);
    float *d_w = dev(w), *d_w0 = dev(w);
    int32_t* d_tab = dev(tab);
    // a call drops entries, so each timed call starts from the window as routed, restored outside the timed span
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    double total_ms = 0;
    const int reps = 200;
    skip_window(d_ids, d_w, d_tab, n, k, 4, n_expert, nullptr);
    for (int r = 0; r < reps; ++r) {
        cudaMemcpy(d_ids, d_ids0, n * sizeof(int32_t), cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_w, d_w0, n * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaDeviceSynchronize();
        cudaEventRecord(t0, nullptr);
        skip_window(d_ids, d_w, d_tab, n, k, 4, n_expert, nullptr);
        cudaEventRecord(t1, nullptr);
        cudaEventSynchronize(t1);
        float ms = 0;
        cudaEventElapsedTime(&ms, t0, t1);
        total_ms += ms;
    }
    std::printf("bench route_tail_skip %d entries: %.2f us\n", n, total_ms * 1000.0 / reps);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_ids);
    cudaFree(d_ids0);
    cudaFree(d_w);
    cudaFree(d_w0);
    cudaFree(d_tab);
}

// ---- the grouped experts' plan past dropped entries ----------------------------------------------------------------

// moe_plan with ids of -1 against the plan written out on the host: a dropped entry is in no group and in no tally, as an
// expert off the card is. Every second window has nothing left on the card.
void test_moe_plan_dropped() {
    const int k = 10;
    std::mt19937 g(31);
    for (const int n_expert : {40, 512})
        for (const int rows : {1, 4, 16})
            for (const bool all_dropped : {false, true}) {
                const int n = rows * k;
                std::vector<unsigned long long> blobs(n_expert);
                for (int e = 0; e < n_expert; ++e) blobs[e] = e % 4 == 2 ? 0ull : 0x1000ull * (e + 1);   // the first and the last on the card; never read through
                std::vector<int32_t> ids(n);
                for (int i = 0; i < n; ++i) ids[i] = all_dropped || i % 3 == 0 ? -1 : (int32_t) (g() % n_expert);

                std::vector<unsigned long long> want_ptr;
                std::vector<int32_t> want_start, want_dst, want_tok;
                std::vector<uint32_t> want_tally(n_expert);
                for (int e = 0; e < n_expert; ++e) {
                    const size_t first = want_dst.size();
                    for (int i = 0; blobs[e] && i < n; ++i)
                        if (ids[i] == e) want_dst.push_back(i), want_tok.push_back(i / k);
                    want_tally[e] = (uint32_t) (want_dst.size() - first);
                    if (want_tally[e]) want_ptr.push_back(blobs[e]), want_start.push_back((int32_t) first);
                }
                want_start.push_back((int32_t) want_dst.size());
                const size_t groups = want_ptr.size(), entries = want_dst.size();

                int32_t *d_ids = dev(ids), *start = zeros<int32_t>(n + 2), *ng = dev(std::vector<int32_t>{-1});
                int32_t *dst = zeros<int32_t>(n), *tok = zeros<int32_t>(n);
                unsigned long long *d_blobs = dev(blobs), *ptr = zeros<unsigned long long>(n);
                uint32_t* tally = zeros<uint32_t>(n_expert);
                basalt::kernels::moe_plan(d_ids, rows, k, n_expert, d_blobs, ptr, start, ng, dst, tok, nullptr, tally);
                char label[96];
                std::snprintf(label, sizeof label, "moe_plan %d rows of %d experts, %s dropped", rows, n_expert, all_dropped ? "all" : "some");
                expect(host(ng, 1)[0] == (int32_t) groups && host(ptr, groups) == want_ptr && host(start, groups + 1) == want_start &&
                           host(dst, entries) == want_dst && host(tok, entries) == want_tok && host(tally, n_expert) == want_tally,
                       label);
                for (void* q : {(void*) d_ids, (void*) start, (void*) ng, (void*) dst, (void*) tok, (void*) d_blobs, (void*) ptr, (void*) tally})
                    cudaFree(q);
            }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_route_skip_parity: no GPU\n");
        return 1;
    }
    test_latent_combine_dropped();
    test_route_tail_skip();
    test_moe_plan_dropped();
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_route_skip_parity: %d failed\n" : "mistral5_route_skip_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
