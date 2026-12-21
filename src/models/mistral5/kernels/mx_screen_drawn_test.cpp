// src/models/mistral5/kernels/mx_screen_drawn_test.cpp - unit, graph-capture, and end-to-end Leviathan/Chen
// losslessness tests for stochastic mx_screen_top1 draft sampling.
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace {
namespace bk = basalt::kernels;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dev_alloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    return p;
}

template <class T>
T* dev_copy(const std::vector<T>& v) {
    T* p = dev_alloc<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return p;
}

template <class T>
std::vector<T> host_copy(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return v;
}

float e4m3_val(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}

// Builds a synthetic MXFP8 head [N, K] and its dequantized float matrix.
void make_head(int N, int K, uint32_t seed, std::vector<uint8_t>& head, std::vector<float>& deq) {
    constexpr int kBlk = 132;
    std::mt19937 g(seed);
    head.resize((size_t) N * (K / 128) * kBlk);
    deq.resize((size_t) N * K);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 128; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * (K / 128) + b) * kBlk;
            for (int j = 0; j < 4; ++j) blk[j] = (uint8_t) (118 + g() % 4);
            for (int i = 0; i < 128; ++i) {
                uint8_t c;
                do c = (uint8_t) (g() & 0xff); while ((c & 0x7f) == 0x7f || ((c >> 3) & 15) > 9);
                blk[4 + i] = c;
                deq[(size_t) r * K + b * 128 + i] = std::ldexp(1.0f, blk[i / 32] - 127) * e4m3_val(c);
            }
        }
    }
}

bool check_valid_proposal(int32_t pick, const std::vector<int32_t>& q_ids, const std::vector<float>& q_p,
                          const char* label) {
    std::set<int32_t> seen;
    double sum = 0.0;
    bool saw_end = false;
    bool pick_found = false;
    for (int i = 0; i < bk::kMxScreenQMax; ++i) {
        const int32_t id = q_ids[(size_t) i];
        const float p = q_p[(size_t) i];
        if (id < 0) {
            saw_end = true;
            if (p != 0.0f) {
                std::printf("  %s: non-zero prob %.6f at padded slot %d\n", label, p, i);
                return false;
            }
            continue;
        }
        if (saw_end) {
            std::printf("  %s: valid id %d after -1 padding at slot %d\n", label, id, i);
            return false;
        }
        if (!seen.insert(id).second) {
            std::printf("  %s: duplicate token id %d in q_ids\n", label, id);
            return false;
        }
        if (!(p >= 0.0f) || !std::isfinite(p)) {
            std::printf("  %s: invalid prob %.6f at slot %d\n", label, p, i);
            return false;
        }
        sum += p;
        if (id == pick && p > 0.0f) pick_found = true;
    }
    if (!pick_found || std::fabs(sum - 1.0) > 1e-4) {
        std::printf("  %s: pick=%d found=%d sum=%.6f\n", label, pick, (int) pick_found, sum);
        return false;
    }
    return true;
}

std::map<int32_t, double> cpu_target_probs(const std::vector<float>& logits, const bk::SamplerParams& sp) {
    const int V = (int) logits.size();
    const int k = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
    std::vector<std::pair<float, int32_t>> items;
    items.reserve((size_t) V);
    for (int v = 0; v < V; ++v) items.push_back({logits[(size_t) v], v});
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    std::partial_sort(items.begin(), items.begin() + k, items.end(), cmp);
    int n_keep = k;
    const float mx = items[0].first;
    if (sp.top_p < 1.0f && n_keep > 1) {
        std::vector<double> ex((size_t) n_keep);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            ex[(size_t) i] = std::exp((double) items[(size_t) i].first - (double) mx);
            sum += ex[(size_t) i];
        }
        double cum = 0.0;
        int cut = n_keep;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[(size_t) i] / sum;
            if (cum >= (double) sp.top_p) { cut = i + 1; break; }
        }
        const int mk = sp.min_keep > 1 ? sp.min_keep : 1;
        if (cut < mk) cut = std::min(mk, n_keep);
        n_keep = std::min(cut, n_keep);
    }
    if (sp.min_p > 0.0f && n_keep > 1) {
        const float thresh = mx + std::log(sp.min_p);
        for (int i = 1; i < n_keep; ++i)
            if (items[(size_t) i].first < thresh) { n_keep = i; break; }
    }
    const float inv_t = 1.0f / sp.temperature;
    const double smx = (double) (items[0].first * inv_t);
    std::vector<double> e2((size_t) n_keep);
    double z = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        e2[(size_t) i] = std::exp((double) (items[(size_t) i].first * inv_t) - smx);
        z += e2[(size_t) i];
    }
    std::map<int32_t, double> out;
    for (int i = 0; i < n_keep; ++i) out[items[(size_t) i].second] = e2[(size_t) i] / z;
    return out;
}

void test_invariants_and_graph() {
    constexpr int K = 3072, N = 2048;
    std::vector<uint8_t> head;
    std::vector<float> deq;
    make_head(N, K, 123, head, deq);

    // Plant 12 competing rows near the activation so mx_screen_top1 has a rich multi-token support.
    const int planted[12] = {7, 19, 64, 131, 255, 509, 777, 1023, 1200, 1400, 1750, 2001};
    const float weights[12] = {10.5f, 10.2f, 9.9f, 9.5f, 9.1f, 8.8f, 8.4f, 8.0f, 7.6f, 7.2f, 6.8f, 6.4f};
    std::vector<float> x(K, 0.0f);
    for (int c = 0; c < 12; ++c)
        for (int i = 0; i < K; ++i) x[(size_t) i] += weights[c] * deq[(size_t) planted[c] * K + i];

    // Map with intentional duplicate token IDs (like mistral5 unused draft_ctx spare rows) and negative masks.
    std::vector<int32_t> h_map(N);
    for (int r = 0; r < N; ++r) h_map[(size_t) r] = 100 + r;
    h_map[(size_t) planted[2]] = h_map[(size_t) planted[0]];   // duplicate of top-1 candidate
    h_map[(size_t) planted[5]] = h_map[(size_t) planted[1]];   // duplicate of top-2 candidate
    h_map[(size_t) planted[7]] = -1;                           // masked row

    std::vector<int32_t> h_all_masked(N, -1);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    uint8_t* d_head = dev_copy(head);
    uint8_t* d_screen = dev_alloc<uint8_t>(bk::mx_screen_bytes(K, N));
    uint8_t* d_scr = dev_alloc<uint8_t>(bk::mx_screen_scratch_bytes(N));
    bk::mx_screen_pack(d_head, K, N, d_screen, st);

    float* d_x = dev_copy(x);
    uint8_t* d_xq = dev_alloc<uint8_t>((size_t) K / 32 * 36);
    bk::native_quantize_q8_1(d_x, d_xq, K, 1, st);

    int32_t* d_map = dev_copy(h_map);
    int32_t* d_masked = dev_copy(h_all_masked);
    int32_t* d_id = dev_alloc<int32_t>(1);
    float* d_prob = dev_alloc<float>(1);
    float* d_lp = dev_alloc<float>(1);
    int32_t* d_qids = dev_alloc<int32_t>(bk::kMxScreenQMax);
    float* d_qp = dev_alloc<float>(bk::kMxScreenQMax);
    bk::MxScreenDraw* d_meta = dev_alloc<bk::MxScreenDraw>(1);

    // 1. Greedy bit-exact parity: draw == nullptr vs draw->temperature == 0.0f (both mapped & unmapped)
    for (const bool mapped : {false, true}) {
        const int32_t* mp = mapped ? d_map : nullptr;
        bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, mp, d_scr, d_id, d_prob, d_lp, st);
        ck(cudaStreamSynchronize(st), "greedy null");
        const int32_t id0 = host_copy(d_id, 1)[0];
        const float p0 = host_copy(d_prob, 1)[0], lp0 = host_copy(d_lp, 1)[0];

        bk::MxScreenDraw zero{};
        ck(cudaMemcpyAsync(d_meta, &zero, sizeof(zero), cudaMemcpyHostToDevice, st), "meta zero");
        bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, mp, d_scr, d_id, d_prob, d_lp, st, d_meta, 0, d_qids, d_qp);
        ck(cudaStreamSynchronize(st), "greedy temp0");
        const int32_t id1 = host_copy(d_id, 1)[0];
        const float p1 = host_copy(d_prob, 1)[0], lp1 = host_copy(d_lp, 1)[0];
        expect(id0 == id1 && std::memcmp(&p0, &p1, 4) == 0 && std::memcmp(&lp0, &lp1, 4) == 0,
               mapped ? "mx_screen_top1 greedy temp=0 matches null (mapped)"
                      : "mx_screen_top1 greedy temp=0 matches null (unmapped)");
    }

    // 2. Stochastic proposal invariants across edge configs + duplicate mapped IDs
    const bk::MxScreenDraw cfgs[] = {
        {20, 1, 0.6f, 0.95f, 0.0f, 10, 42ull},
        {0, 1, 1.0f, 0.95f, 0.05f, 20, 99ull},
        {8, 3, 0.8f, 1.0f, 0.0f, 30, 777ull},
        {64, 2, 0.7f, 0.0f, 0.0f, 40, 1234ull},
        {32, 1, 0.7f, 1.0f, 1.5f, 50, 5678ull},
    };
    for (int ci = 0; ci < 5; ++ci) {
        ck(cudaMemcpyAsync(d_meta, &cfgs[ci], sizeof(bk::MxScreenDraw), cudaMemcpyHostToDevice, st), "meta cfg");
        bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, d_map, d_scr, d_id, d_prob, nullptr, st, d_meta, ci, d_qids, d_qp);
        ck(cudaStreamSynchronize(st), "cfg sync");
        const int32_t pick1 = host_copy(d_id, 1)[0];
        const auto qids1 = host_copy(d_qids, bk::kMxScreenQMax);
        const auto qp1 = host_copy(d_qp, bk::kMxScreenQMax);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "cfg_%d", ci);
        expect(check_valid_proposal(pick1, qids1, qp1, lbl), "mx_screen_top1 valid deduplicated stochastic proposal");
        // Determinism under fixed (seed, pos, step)
        bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, d_map, d_scr, d_id, d_prob, nullptr, st, d_meta, ci, d_qids, d_qp);
        ck(cudaStreamSynchronize(st), "cfg det sync");
        expect(host_copy(d_id, 1)[0] == pick1 && host_copy(d_qids, bk::kMxScreenQMax) == qids1 &&
                   host_copy(d_qp, bk::kMxScreenQMax) == qp1,
               "mx_screen_top1 deterministic under fixed (seed, pos, step)");
    }

    // 3. All-masked fallback (n == 0)
    {
        const bk::MxScreenDraw dm{20, 1, 0.8f, 0.95f, 0.0f, 10, 42ull};
        ck(cudaMemcpyAsync(d_meta, &dm, sizeof(dm), cudaMemcpyHostToDevice, st), "meta masked");
        bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, d_masked, d_scr, d_id, d_prob, nullptr, st, d_meta, 0, d_qids, d_qp);
        ck(cudaStreamSynchronize(st), "masked sync");
        const int32_t pick = host_copy(d_id, 1)[0];
        const auto qids = host_copy(d_qids, bk::kMxScreenQMax);
        const auto qp = host_copy(d_qp, bk::kMxScreenQMax);
        expect(pick >= 0 && qids[0] == pick && qp[0] == 1.0f && check_valid_proposal(pick, qids, qp, "all_masked"),
               "mx_screen_top1 all-masked fallback");
    }

    // 4. CUDA Graph capture once, replay with dynamic draw_meta (switching greedy <-> stochastic)
    {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "cap begin");
        bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, d_map, d_scr, d_id, d_prob, nullptr, st, d_meta, 2, d_qids, d_qp);
        ck(cudaStreamEndCapture(st, &gr), "cap end");
        ck(cudaGraphInstantiateWithFlags(&ge, gr, 0), "cap inst");
        cudaGraphDestroy(gr);

        const bk::MxScreenDraw replays[] = {
            {0, 1, 0.0f, 1.0f, 0.0f, 1, 1ull},
            {20, 1, 0.8f, 0.95f, 0.02f, 100, 111ull},
            {12, 1, 1.1f, 0.90f, 0.0f, 200, 222ull},
        };
        for (int ri = 0; ri < 3; ++ri) {
            ck(cudaMemcpyAsync(d_meta, &replays[ri], sizeof(bk::MxScreenDraw), cudaMemcpyHostToDevice, st), "rep meta");
            ck(cudaGraphLaunch(ge, st), "rep launch");
            ck(cudaStreamSynchronize(st), "rep sync");
            const int32_t gid = host_copy(d_id, 1)[0];
            const auto gqids = host_copy(d_qids, bk::kMxScreenQMax);
            const auto gqp = host_copy(d_qp, bk::kMxScreenQMax);

            bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, d_map, d_scr, d_id, d_prob, nullptr, st, d_meta, 2, d_qids, d_qp);
            ck(cudaStreamSynchronize(st), "eager sync");
            const bool same = host_copy(d_id, 1)[0] == gid &&
                              (replays[ri].temperature <= 0.0f ||
                               (host_copy(d_qids, bk::kMxScreenQMax) == gqids && host_copy(d_qp, bk::kMxScreenQMax) == gqp));
            expect(same, "mx_screen_top1 CUDA graph replay matches eager");
        }
        cudaGraphExecDestroy(ge);
    }

    for (void* p : {(void*) d_head, (void*) d_screen, (void*) d_scr, (void*) d_x, (void*) d_xq, (void*) d_map,
                    (void*) d_masked, (void*) d_id, (void*) d_prob, (void*) d_lp, (void*) d_qids, (void*) d_qp,
                    (void*) d_meta})
        cudaFree(p);
    cudaStreamDestroy(st);
}

// End-to-end Leviathan/Chen losslessness: mx_screen_top1 -> bk::sample_tokens(..., n_drawn=1)
void test_leviathan_lossless(int top_k, const char* label) {
    constexpr int K = 3072, N = 1024, V = 4096, kDraws = 12000;
    std::vector<uint8_t> head;
    std::vector<float> deq;
    make_head(N, K, 456, head, deq);

    // Plant 8 competing tokens in the draft head with distinct weights.
    const int rows[8] = {5, 42, 111, 230, 389, 512, 701, 900};
    const float q_w[8] = {9.5f, 9.2f, 8.9f, 8.6f, 8.2f, 7.8f, 7.4f, 7.0f};
    std::vector<float> x(K, 0.0f);
    for (int c = 0; c < 8; ++c)
        for (int i = 0; i < K; ++i) x[(size_t) i] += q_w[c] * deq[(size_t) rows[c] * K + i];

    std::vector<int32_t> h_map(N);
    for (int r = 0; r < N; ++r) h_map[(size_t) r] = 50 + r * 3;
    // Duplicate one non-top row onto rows[0]'s token id to exercise mapped deduplication in the lossless path.
    h_map[999] = h_map[(size_t) rows[0]];

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    uint8_t* d_head = dev_copy(head);
    uint8_t* d_screen = dev_alloc<uint8_t>(bk::mx_screen_bytes(K, N));
    uint8_t* d_scr = dev_alloc<uint8_t>(bk::mx_screen_scratch_bytes(N));
    bk::mx_screen_pack(d_head, K, N, d_screen, st);

    float* d_x = dev_copy(x);
    uint8_t* d_xq = dev_alloc<uint8_t>((size_t) K / 32 * 36);
    bk::native_quantize_q8_1(d_x, d_xq, K, 1, st);
    int32_t* d_map = dev_copy(h_map);

    // Run once to read the exact proposal distribution Q exported by mx_screen_top1.
    int32_t* d_draft = dev_alloc<int32_t>(1);
    int32_t* d_out = dev_alloc<int32_t>(1);
    int32_t* d_qids = dev_alloc<int32_t>(bk::kMxScreenQMax);
    float* d_qp = dev_alloc<float>(bk::kMxScreenQMax);
    bk::MxScreenDraw* d_meta = dev_alloc<bk::MxScreenDraw>(1);

    bk::MxScreenDraw dm{top_k, 1, 0.9f, 0.95f, 0.02f, 0, 987654321ull};
    ck(cudaMemcpyAsync(d_meta, &dm, sizeof(dm), cudaMemcpyHostToDevice, st), "dm");
    bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, d_map, d_scr, d_draft, nullptr, nullptr, st, d_meta, 0, d_qids, d_qp);
    ck(cudaStreamSynchronize(st), "q probe");
    const auto qids = host_copy(d_qids, bk::kMxScreenQMax);
    const auto qp = host_copy(d_qp, bk::kMxScreenQMax);
    expect(check_valid_proposal(host_copy(d_draft, 1)[0], qids, qp, label), "lossless probe valid proposal");

    std::map<int32_t, double> q_map;
    for (int i = 0; i < bk::kMxScreenQMax; ++i)
        if (qids[(size_t) i] >= 0) q_map[qids[(size_t) i]] = qp[(size_t) i];

    // Intentionally mismatched target logits P over full vocab V (including tokens outside Q's support).
    std::vector<float> p_logits(V, -20.0f);
    const float p_vals[8] = {3.2f, 4.1f, 3.6f, 2.5f, 3.9f, 2.9f, 2.1f, 1.8f};
    for (int c = 0; c < 8; ++c) p_logits[(size_t) h_map[(size_t) rows[c]]] = p_vals[c];
    p_logits[17] = 3.4f;     // outside draft_map entirely (Q = 0, P > 0)
    p_logits[3999] = 2.8f;   // outside draft_map entirely (Q = 0, P > 0)
    float* d_plog = dev_copy(p_logits);

    bk::SamplerParams sp{};
    sp.greedy = false;
    sp.temperature = dm.temperature;
    sp.top_k = dm.top_k;
    sp.top_p = dm.top_p;
    sp.min_p = dm.min_p;
    sp.min_keep = dm.min_keep;
    sp.seed = dm.seed;
    sp.draw_drafts = true;
    sp.drafts = d_draft;
    sp.q_ids = d_qids;
    sp.q_p = d_qp;
    sp.q_n = bk::kMxScreenQMax;
    sp.n_drawn = 1;

    const auto p_map = cpu_target_probs(p_logits, sp);
    double alpha_theory = 0.0;
    for (const auto& [tok, pv] : p_map) {
        auto it = q_map.find(tok);
        if (it != q_map.end()) alpha_theory += std::min(pv, it->second);
    }

    int32_t* h_pair = nullptr;
    ck(cudaHostAlloc(&h_pair, 2 * sizeof(int32_t), cudaHostAllocDefault), "pinned pair");
    std::map<int32_t, int> counts;
    int accepted = 0;
    for (int d = 0; d < kDraws; ++d) {
        dm.pos = d;
        ck(cudaMemcpyAsync(d_meta, &dm, sizeof(dm), cudaMemcpyHostToDevice, st), "dm loop");
        bk::mx_screen_top1(d_screen, d_head, d_xq, K, N, d_map, d_scr, d_draft, nullptr, nullptr, st, d_meta, 0, d_qids, d_qp);
        sp.counter = (uint64_t) d;
        bk::sample_tokens(d_plog, 1, V, nullptr, 0, sp, d_out, st);
        ck(cudaMemcpyAsync(h_pair + 0, d_draft, 4, cudaMemcpyDeviceToHost, st), "d copy");
        ck(cudaMemcpyAsync(h_pair + 1, d_out, 4, cudaMemcpyDeviceToHost, st), "o copy");
        ck(cudaStreamSynchronize(st), "draw sync");
        if (h_pair[0] == h_pair[1]) ++accepted;
        ++counts[h_pair[1]];
    }

    const double alpha_emp = (double) accepted / (double) kDraws;
    double max_z = 0.0;
    bool outside_support = false;
    for (const auto& [tok, cnt] : counts) {
        if (p_map.find(tok) == p_map.end()) outside_support = true;
    }
    for (const auto& [tok, pv] : p_map) {
        const double exp_n = pv * (double) kDraws;
        if (exp_n < 20.0) continue;
        const double obs = (double) counts[tok];
        const double sd = std::sqrt(exp_n * (1.0 - pv));
        max_z = std::max(max_z, std::fabs(obs - exp_n) / sd);
    }
    std::printf("%-24s alpha=%.4f (theory=%.4f) max_z=%.2f\n", label, alpha_emp, alpha_theory, max_z);
    expect(!outside_support, "drawn_pick never emits token outside target support P");
    expect(std::fabs(alpha_emp - alpha_theory) < 0.025, "empirical acceptance matches sum min(P, Q)");
    expect(max_z < 4.5, "empirical distribution matches exact target P");

    cudaFreeHost(h_pair);
    for (void* p : {(void*) d_head, (void*) d_screen, (void*) d_scr, (void*) d_x, (void*) d_xq, (void*) d_map,
                    (void*) d_draft, (void*) d_out, (void*) d_qids, (void*) d_qp, (void*) d_meta, (void*) d_plog})
        cudaFree(p);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_mx_screen_drawn_test: no GPU\n");
        return 1;
    }
    test_invariants_and_graph();
    test_leviathan_lossless(20, "lossless_narrow_k20");
    test_leviathan_lossless(0, "lossless_wide_k0");
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_mx_screen_drawn_test: %d failed\n" : "mistral5_mx_screen_drawn_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
