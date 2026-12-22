// tests/models/qwen4exp/kernels/decode_cluster_parity.cpp - the decode kernels on thread-block clusters against the ones
// they replace, bit for bit (GPU, synthetic, no model).
//
//   QSA top-k : qsa_block_topk_cluster vs qsa_block_topk_ref -
//               every id of every row of the `cap`-wide buffer,
//               including the entries past the width that neither may write.
//   argmax    : sample_greedy_cluster vs sample_tokens' one-block greedy kernel.
//
// Inputs: random scores like a real indexer's, and adversarial ones - all equal, a few distinct values (ties at the
// threshold across the CTAs of a cluster), NaN, +-inf, -0.0 against +0.0, denormals, monotone rows, all NaN; contexts
// from below the selection width (the identity) to the kernel's reach (65,535 blocks a CTA), every tail weight
// (n_kv mod 4), 1-16 queries; and one CUDA graph that captures both cluster launches, replayed with new inputs.
//
//   decode_cluster_parity --selftest     parity (exit 0 = identical everywhere); skipped (exit 0) without cluster support
//   decode_cluster_parity --bench        per-call times, old vs new, at 32K / 128K / 262K
//
// The one-CTA references are qsa_block_topk_ref and the one-block greedy kernel (greedy_one_block).
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

// The one-block greedy kernel through the public dispatcher: a one-token neutral penalty window keeps the cluster
// kernel out of it (sample_tokens takes the cluster path only without a penalty window).
void greedy_one_block(const float* logits, int T, int nv, int* out, void* stream) {
    static int32_t* hist = nullptr;
    static int cap = 0;
    if (cap < T) {
        if (hist != nullptr) cudaFree(hist);
        std::vector<int32_t> h((size_t) T, -1);
        ck(cudaMalloc(&hist, (size_t) T * 4), "cudaMalloc");
        ck(cudaMemcpy(hist, h.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "up");
        cap = T;
    }
    k::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.f;
    sp.penalty_last_n = 1;
    k::sample_tokens(logits, T, nv, hist, 1, sp, out, stream);
}

template <typename T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc(&p, count * sizeof(T) + 64), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    void put(const std::vector<T>& h) {
        ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
        // a pageable cudaMemcpy can return before its DMA lands, and the graph replays and the timing
        // cases run on a cudaStreamNonBlocking stream that does not wait for the legacy stream - so wait here
        ck(cudaDeviceSynchronize(), "up landed");
    }
    std::vector<T> get() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
        return h;
    }
};

const float kNaN = std::numeric_limits<float>::quiet_NaN(), kInf = std::numeric_limits<float>::infinity();

// ---- QSA top-k fixtures
enum Pattern { kRandom, kAllEqual, kFewValues, kNaNs, kInfs, kSignedZero, kDenormal, kAscending, kDescending, kAllNaN,
               kQuantized, kPatterns };
const char* pattern_name(int p) {
    static const char* n[] = {"random", "all-equal", "few-values", "nan", "inf", "signed-zero", "denormal", "ascending",
                              "descending", "all-nan", "quantized"};
    return n[p];
}

// one query's row of block scores (blocks 0..n_bid); the tail block gets the +1e9 the score kernel gives it
void fill_row(float* row, int64_t n_kv, int64_t n_bid, int pattern, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pick(0, 99);
    for (int64_t b = 0; b <= n_bid; ++b) {
        float v = 0.f;
        const float g = nd(rng);
        switch (pattern) {
            case kRandom: v = std::fmax(0.f, g) * 3.f + std::fmax(0.f, nd(rng)); break;   // relu sums: exact zeros too
            case kAllEqual: v = 1.f; break;
            case kFewValues: v = (float) (pick(rng) % 4) * 0.5f; break;
            case kNaNs: v = pick(rng) < 15 ? kNaN : std::fabs(g); break;
            case kInfs: {
                const int r = pick(rng);
                v = r < 5 ? kInf : r < 15 ? -kInf : r < 30 ? -std::fabs(g) : g;
                break;
            }
            case kSignedZero: v = pick(rng) < 50 ? -0.0f : (pick(rng) < 50 ? 0.0f : -std::fabs(g) * 1e-3f); break;
            case kDenormal: v = (float) (pick(rng) % 7) * 1e-41f; break;
            case kAscending: v = (float) b; break;
            case kDescending: v = (float) (n_bid - b); break;
            case kAllNaN: v = kNaN; break;
            case kQuantized: v = std::round(std::fabs(g) * 8.f) / 8.f; break;
        }
        row[b] = v;
    }
    if (n_kv % 4 != 0 && pattern != kAllNaN && pattern != kAllEqual) row[n_bid] += 1e9f;
}

struct TopkCase {
    int64_t ctx;         // the last query's n_kv
    int64_t capacity;    // --max-context: max_blocks = capacity / 4 + 2 (the engine's rule)
    int nq;
    int pattern;
    int cluster_size = 0;   // 0 = auto, or explicit 8 / 4 / 2
};

int run_topk_case(const TopkCase& c, std::mt19937& rng, bool verbose) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = c.capacity / 4 + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<float> sc((size_t) (c.nq * max_blocks), 0.f);
    std::vector<int32_t> steps((size_t) c.nq * k::kStepCount);
    for (int i = 0; i < c.nq; ++i) {
        const int64_t n_kv = c.ctx - (c.nq - 1 - i);   // the window's queries, one cell apart, the last at ctx
        int32_t* st = steps.data() + (size_t) i * k::kStepCount;
        st[k::kStepPos] = (int32_t) (n_kv - 1);
        st[k::kStepNKv] = (int32_t) n_kv;
        st[k::kStepNBid] = (int32_t) (n_kv / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
        fill_row(sc.data() + (size_t) i * max_blocks, n_kv, n_kv / s.idx_block, c.pattern, rng);
    }
    Dev<float> d_sc(sc.size());
    const size_t n_ids = (size_t) (c.nq * cap);
    Dev<int32_t> d_st(steps.size()), d_new(n_ids), d_disp(n_ids), d_ref(n_ids);
    d_sc.put(sc);
    d_st.put(steps);
    ck(cudaMemset(d_new.p, 0xA5, d_new.n * 4), "memset");
    ck(cudaMemset(d_disp.p, 0xA5, d_disp.n * 4), "memset");
    ck(cudaMemset(d_ref.p, 0xA5, d_ref.n * 4), "memset");
    if (!k::qsa_block_topk_cluster(d_sc.p, d_st.p, c.nq, max_blocks, cap, s, d_new.p, nullptr, c.cluster_size)) {
        std::printf("FAIL topk ctx %lld cap %lld nq %d cl %d: the cluster kernel did not run\n", (long long) c.ctx,
                    (long long) c.capacity, c.nq, c.cluster_size);
        return 1;
    }
    k::qsa_block_topk(d_sc.p, d_st.p, c.nq, max_blocks, cap, s, d_disp.p, nullptr);
    k::qsa_block_topk_ref(d_sc.p, d_st.p, c.nq, max_blocks, cap, s, d_ref.p, nullptr);
    ck(cudaDeviceSynchronize(), "topk sync");
    const std::vector<int32_t> a = d_new.get(), b = d_disp.get(), r = d_ref.get();
    int64_t diff_disp = 0, diff_ref = 0, first = -1;
    for (size_t i = 0; i < a.size(); ++i) {
        if (b[i] != r[i]) { ++diff_disp; if (first < 0) first = (int64_t) i; }
        if (a[i] != r[i]) { ++diff_ref; if (first < 0) first = (int64_t) i; }
    }
    const bool ok = diff_disp == 0 && diff_ref == 0;
    if (!ok || verbose)
        std::printf("%s topk ctx %7lld cap %7lld nq %2d cl %d %-11s: %lld ids differ (dispatch vs ref), %lld (cluster vs "
                    "ref)%s\n", ok ? "ok  " : "FAIL", (long long) c.ctx, (long long) c.capacity, c.nq,
                    c.cluster_size, pattern_name(c.pattern), (long long) diff_disp, (long long) diff_ref,
                    first >= 0 ? (" (first at " + std::to_string(first) + ")").c_str() : "");
    return ok ? 0 : 1;
}

// ---- argmax fixtures
enum AmPattern { aRandom, aTies, aAllEqual, aAllNegInf, aAllNaN, aNaNMax, aPosInf, aSignedZero, aLast, aFirst,
                 aDenormal, aTiesAcross, aPatterns };
const char* am_name(int p) {
    static const char* n[] = {"random", "ties", "all-equal", "all--inf", "all-nan", "nan+max", "+inf", "signed-zero",
                              "max-last", "max-first", "denormal", "ties-across"};
    return n[p];
}

void fill_logits(float* l, int nv, int pattern, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 3.f);
    std::uniform_int_distribution<int> at(0, nv - 1);
    for (int v = 0; v < nv; ++v) l[v] = nd(rng);
    switch (pattern) {
        case aRandom: break;
        case aTies: { const int n = 1 + at(rng) % 9; for (int i = 0; i < n; ++i) l[at(rng)] = 100.f; break; }
        case aAllEqual: for (int v = 0; v < nv; ++v) l[v] = 0.25f; break;
        case aAllNegInf: for (int v = 0; v < nv; ++v) l[v] = -kInf; break;
        case aAllNaN: for (int v = 0; v < nv; ++v) l[v] = kNaN; break;
        case aNaNMax:
            for (int v = 0; v < nv; ++v) if (at(rng) % 3 == 0) l[v] = kNaN;
            l[at(rng)] = 50.f;
            l[at(rng)] = 50.f;
            break;
        case aPosInf: for (int i = 0; i < 4; ++i) l[at(rng)] = kInf; break;
        case aSignedZero:
            for (int v = 0; v < nv; ++v) l[v] = -std::fabs(l[v]) - 1.f;
            for (int i = 0; i < 6; ++i) l[at(rng)] = (i & 1) ? 0.0f : -0.0f;
            break;
        case aLast: l[nv - 1] = 1e30f; break;
        case aFirst: l[0] = 1e30f; if (nv > 1) l[nv - 1] = 1e30f; break;
        case aDenormal: for (int v = 0; v < nv; ++v) l[v] = (float) (at(rng) % 5) * 1e-42f - 1e-30f * (v & 1); break;
        case aTiesAcross:   // the same maximum in several CTAs' and threads' ranges (8 x 1024 stride), plus -inf, NaN
            for (int v = 0; v < nv; v += 1 + at(rng) % 9000) l[v] = 7.f;
            for (int v = 3; v < nv; v += 11) l[v] = kNaN;
            for (int v = 5; v < nv; v += 13) l[v] = -kInf;
            break;
    }
}

int run_argmax_case(int nv, int T, int pattern, std::mt19937& rng, bool verbose) {
    std::vector<float> l((size_t) nv * T);
    for (int t = 0; t < T; ++t) fill_logits(l.data() + (size_t) t * nv, nv, t % 2 == 0 ? pattern : aRandom, rng);
    Dev<float> d_l(l.size());
    Dev<int> d_new((size_t) T), d_old((size_t) T);
    d_l.put(l);
    ck(cudaMemset(d_new.p, 0xA5, (size_t) T * 4), "memset");
    ck(cudaMemset(d_old.p, 0x5A, (size_t) T * 4), "memset");
    if (!k::sample_greedy_cluster(d_l.p, T, nv, d_new.p, nullptr)) {
        std::printf("FAIL argmax nv %d T %d: the cluster kernel did not run\n", nv, T);
        return 1;
    }
    greedy_one_block(d_l.p, T, nv, d_old.p, nullptr);
    ck(cudaDeviceSynchronize(), "argmax sync");
    const std::vector<int> a = d_new.get(), b = d_old.get();
    // and an independent host answer: the lowest index of the largest non-NaN value above -inf, else 0
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const float* r = l.data() + (size_t) t * nv;
        int hb = -1;
        for (int v = 0; v < nv; ++v)
            if (r[v] > -kInf && (hb < 0 || r[v] > r[hb])) hb = v;
        if (hb < 0) hb = 0;
        if (a[(size_t) t] != b[(size_t) t] || a[(size_t) t] != hb) ++bad;
    }
    if (bad || verbose)
        std::printf("%s argmax nv %6d T %d %-11s: %d rows differ (new %d, old %d)\n", bad ? "FAIL" : "ok  ", nv, T,
                    am_name(pattern), bad, a[0], b[0]);
    return bad ? 1 : 0;
}

// both cluster launches captured in one graph, replayed over new inputs written into the same buffers
int run_graph_case(std::mt19937& rng) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int nq = 5, nv = 248320;
    const int64_t capacity = 131072 + 272, max_blocks = capacity / 4 + 2;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    Dev<float> d_sc((size_t) (nq * max_blocks)), d_l((size_t) nv * nq);
    Dev<int32_t> d_st((size_t) nq * k::kStepCount), d_new((size_t) (nq * cap)), d_old((size_t) (nq * cap));
    Dev<int> a_new((size_t) nq), a_old((size_t) nq);
    ck(cudaMemset(d_new.p, 0, d_new.n * 4), "memset");   // the entries past a row's width: written by neither
    ck(cudaMemset(d_old.p, 0, d_old.n * 4), "memset");
    cudaStream_t cs;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream");
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
    const bool l1 = k::qsa_block_topk_cluster(d_sc.p, d_st.p, nq, max_blocks, cap, s, d_new.p, cs);
    const bool l2 = k::sample_greedy_cluster(d_l.p, nq, nv, a_new.p, cs);
    ck(cudaStreamEndCapture(cs, &g), "end capture");
    if (!l1 && !l2) {   // no cluster code here (a card or a build without cluster support): nothing to compare
        if (g) cudaGraphDestroy(g);
        cudaStreamDestroy(cs);
        return -1;
    }
    if (!l1) { std::printf("FAIL graph: QSA cluster kernel did not run\n"); if (g) cudaGraphDestroy(g); cudaStreamDestroy(cs); return 1; }
    if (!l2) { std::printf("FAIL graph: argmax cluster kernel did not run\n"); if (g) cudaGraphDestroy(g); cudaStreamDestroy(cs); return 1; }
    ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    int fails = 0;
    for (int rep = 0; rep < 6; ++rep) {
        const int64_t ctx = 100000 + rep * 4001 + rep % 4;
        std::vector<float> sc((size_t) (nq * max_blocks), 0.f), l((size_t) nv * nq);
        std::vector<int32_t> steps((size_t) nq * k::kStepCount);
        for (int i = 0; i < nq; ++i) {
            const int64_t n_kv = ctx - (nq - 1 - i);
            int32_t* st = steps.data() + (size_t) i * k::kStepCount;
            st[k::kStepPos] = (int32_t) (n_kv - 1);
            st[k::kStepNKv] = (int32_t) n_kv;
            st[k::kStepNBid] = (int32_t) (n_kv / 4);
            st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
            fill_row(sc.data() + (size_t) i * max_blocks, n_kv, n_kv / 4, rep % 2 ? kFewValues : kRandom, rng);
            fill_logits(l.data() + (size_t) i * nv, nv, rep % 2 ? aTiesAcross : aRandom, rng);
        }
        d_sc.put(sc);
        d_st.put(steps);
        d_l.put(l);
        ck(cudaGraphLaunch(ge, cs), "graph launch");
        k::qsa_block_topk_ref(d_sc.p, d_st.p, nq, max_blocks, cap, s, d_old.p, cs);
        greedy_one_block(d_l.p, nq, nv, a_old.p, cs);
        ck(cudaStreamSynchronize(cs), "graph sync");
        const auto x = d_new.get(), y = d_old.get();
        const auto u = a_new.get(), v = a_old.get();
        int64_t d1 = 0, d2 = 0;
        for (size_t i = 0; i < x.size(); ++i) d1 += x[i] != y[i];
        for (size_t i = 0; i < u.size(); ++i) d2 += u[i] != v[i];
        if (d1 || d2) ++fails;
        std::printf("%s graph replay %d (ctx %lld): %lld ids, %lld tokens differ\n", d1 || d2 ? "FAIL" : "ok  ", rep,
                    (long long) ctx, (long long) d1, (long long) d2);
    }
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaStreamDestroy(cs);
    return fails;
}

// back-to-back launches on `cs` (the engine's are too: one stream, inside a graph)
template <typename F> float time_us(cudaStream_t cs, F&& f, int reps = 300) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 5; ++i) f();
    cudaEventRecord(a, cs);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(b, cs);
    ck(cudaEventSynchronize(b), "time");
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms * 1000.f / (float) reps;
}

// Captures a single qsa_block_topk (or qsa_block_topk_cluster) launch and returns the launched cluster width:
// 8 / 4 / 2 for a cluster launch, 1 for a one-CTA fallback, 0 if nothing launched.
int capture_launched_width(const float* sc, const int32_t* st, int64_t nq, int64_t max_blocks, int64_t cap,
                           const k::QsaShapes& s, int32_t* ids, bool use_dispatch, int cluster_size) {
    cudaStream_t cs;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cap stream");
    cudaGraph_t g = nullptr;
    ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "cap begin");
    bool launched = true;
    if (use_dispatch) k::qsa_block_topk(sc, st, nq, max_blocks, cap, s, ids, cs);
    else launched = k::qsa_block_topk_cluster(sc, st, nq, max_blocks, cap, s, ids, cs, cluster_size);
    ck(cudaStreamEndCapture(cs, &g), "cap end");
    int width = 0;
    if (launched && g != nullptr) {
        size_t n_nodes = 0;
        ck(cudaGraphGetNodes(g, nullptr, &n_nodes), "graph nodes count");
        if (n_nodes == 1) {
            cudaGraphNode_t node = nullptr;
            ck(cudaGraphGetNodes(g, &node, &n_nodes), "graph node");
            cudaGraphNodeType ntype{};
            ck(cudaGraphNodeGetType(node, &ntype), "graph node type");
            if (ntype == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                ck(cudaGraphKernelNodeGetParams(node, &kp), "kernel params");
                if (nq == 1) width = (int) kp.gridDim.x;
                else if (kp.gridDim.y == (unsigned) nq) width = (int) kp.gridDim.x;
                else if (kp.gridDim.y == 1 && kp.gridDim.x == (unsigned) nq) width = 1;
            }
        }
    }
    if (g) cudaGraphDestroy(g);
    cudaStreamDestroy(cs);
    return width;
}

int run_dispatch_and_edge_tests(std::mt19937& rng, int& cases) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    int fails = 0;
    // 1. Verify production qsa_block_topk dispatch transitions across nq (8 -> 4 -> 2 -> 1) via captured grid dims
    {
        Dev<float> d_sc(16);
        Dev<int32_t> d_st(k::kStepCount), d_out((size_t) cap);
        int cap8 = 0, cap4 = 0, cap2 = 0, prev_w = 8;
        for (int nq = 1; nq <= 256; ++nq) {
            const int w = capture_launched_width(d_sc.p, d_st.p, nq, 1024, cap, s, d_out.p, true, 0);
            if (w != 8 && w != 4 && w != 2 && w != 1) {
                std::printf("FAIL dispatch nq=%d: unexpected width %d\n", nq, w);
                ++fails;
                break;
            }
            if (w > prev_w) {
                std::printf("FAIL dispatch nq=%d: non-monotonic width %d after %d\n", nq, w, prev_w);
                ++fails;
            }
            if (w == 8) cap8 = nq;
            else if (w == 4) cap4 = nq;
            else if (w == 2) cap2 = nq;
            prev_w = w;
        }
        ++cases;
        if (cap8 < 1 || cap4 <= cap8 || cap2 <= cap4) {
            std::printf("FAIL dispatch caps: cap8=%d cap4=%d cap2=%d\n", cap8, cap4, cap2);
            ++fails;
        } else {
            // Confirm boundary +1 transitions explicitly
            if (capture_launched_width(d_sc.p, d_st.p, cap8 + 1, 1024, cap, s, d_out.p, true, 0) != 4 ||
                capture_launched_width(d_sc.p, d_st.p, cap4 + 1, 1024, cap, s, d_out.p, true, 0) != 2 ||
                capture_launched_width(d_sc.p, d_st.p, cap2 + 1, 1024, cap, s, d_out.p, true, 0) != 1) {
                std::printf("FAIL dispatch boundary check (cap8=%d cap4=%d cap2=%d)\n", cap8, cap4, cap2);
                ++fails;
            }
            std::printf("ok   dispatch caps: CL8<=%d, CL4<=%d, CL2<=%d, 1-CTA>%d\n", cap8, cap4, cap2, cap2);
        }
        ++cases;
        // 2. Reach-aware boundaries at nq=1: 524,280 -> CL8, 524,281..524,288 -> CL4, 524,289 -> 1-CTA / false
        const int w_524280 = capture_launched_width(d_sc.p, d_st.p, 1, 524280, cap, s, d_out.p, true, 0);
        const int w_524281 = capture_launched_width(d_sc.p, d_st.p, 1, 524281, cap, s, d_out.p, true, 0);
        const int w_524288 = capture_launched_width(d_sc.p, d_st.p, 1, 524288, cap, s, d_out.p, true, 0);
        const int w_524289 = capture_launched_width(d_sc.p, d_st.p, 1, 524289, cap, s, d_out.p, true, 0);
        const int d_524281 = capture_launched_width(d_sc.p, d_st.p, 1, 524281, cap, s, d_out.p, false, 0);
        const int d_524289 = capture_launched_width(d_sc.p, d_st.p, 1, 524289, cap, s, d_out.p, false, 0);
        const int e8_524281 = capture_launched_width(d_sc.p, d_st.p, 1, 524281, cap, s, d_out.p, false, 8);
        const int e4_524288 = capture_launched_width(d_sc.p, d_st.p, 1, 524288, cap, s, d_out.p, false, 4);
        const int e2_524288 = capture_launched_width(d_sc.p, d_st.p, 1, 524288, cap, s, d_out.p, false, 2);
        if (w_524280 != 8 || w_524281 != 4 || w_524288 != 4 || w_524289 != 1 ||
            d_524281 != 4 || d_524289 != 0 || e8_524281 != 0 || e4_524288 != 4 || e2_524288 != 2) {
            std::printf("FAIL reach dispatch: w=%d/%d/%d/%d d=%d/%d e8=%d e4=%d e2=%d\n",
                        w_524280, w_524281, w_524288, w_524289, d_524281, d_524289, e8_524281, e4_524288, e2_524288);
            ++fails;
        }
        ++cases;
    }
    // 3. Exact live capacity (nbe == max_blocks) including mask-word boundaries and CL4/CL2 reach 524,288
    for (const int64_t mb : {65536LL, 131072LL, 262144LL, 524280LL, 524288LL}) {
        const int64_t n_kv = mb * 4 - 1;   // n_bid = mb - 1, wtail = 3 -> nbe == mb == max_blocks!
        for (const int pat : {kRandom, kAllEqual}) {
            std::vector<float> sc((size_t) mb, 0.f);
            fill_row(sc.data(), n_kv, n_kv / 4, pat, rng);
            std::vector<int32_t> st(k::kStepCount);
            st[k::kStepPos] = (int32_t) (n_kv - 1);
            st[k::kStepNKv] = (int32_t) n_kv;
            st[k::kStepNBid] = (int32_t) (n_kv / 4);
            st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
            Dev<float> d_sc(sc.size());
            Dev<int32_t> d_st(st.size()), d_ref((size_t) cap), d_got((size_t) cap);
            d_sc.put(sc);
            d_st.put(st);
            k::qsa_block_topk_ref(d_sc.p, d_st.p, 1, mb, cap, s, d_ref.p, nullptr);
            ck(cudaDeviceSynchronize(), "nbe ref");
            const auto ref = d_ref.get();
            for (const int cl : {8, 4, 2}) {
                if (cl == 8 && mb > 524280) continue;
                ck(cudaMemset(d_got.p, 0xA5, d_got.n * 4), "memset");
                if (!k::qsa_block_topk_cluster(d_sc.p, d_st.p, 1, mb, cap, s, d_got.p, nullptr, cl)) {
                    std::printf("FAIL exact nbe=%lld cl=%d: refused\n", (long long) mb, cl);
                    ++fails;
                    continue;
                }
                ck(cudaDeviceSynchronize(), "nbe cl");
                if (d_got.get() != ref) {
                    std::printf("FAIL exact nbe=%lld pat=%s cl=%d\n", (long long) mb, pattern_name(pat), cl);
                    ++fails;
                }
                ++cases;
            }
        }
    }
    // 4. 80-row mixed-context batch (identity rows + short/mid/deep rows) through production qsa_block_topk
    {
        const int nq = 80;
        const int64_t mb = 262144 / 4 + 2;
        std::vector<float> sc((size_t) (nq * mb), 0.f);
        std::vector<int32_t> st((size_t) nq * k::kStepCount);
        const int64_t mix_ctx[] = {12, 512, 2048, 2051, 8192, 32769, 131072, 262143};
        for (int i = 0; i < nq; ++i) {
            const int64_t n_kv = mix_ctx[i % 8] - (i / 8 % 4);
            int32_t* p = st.data() + (size_t) i * k::kStepCount;
            p[k::kStepPos] = (int32_t) (n_kv - 1);
            p[k::kStepNKv] = (int32_t) n_kv;
            p[k::kStepNBid] = (int32_t) (n_kv / 4);
            p[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
            fill_row(sc.data() + (size_t) i * mb, n_kv, n_kv / 4, i % kPatterns, rng);
        }
        Dev<float> d_sc(sc.size());
        Dev<int32_t> d_st(st.size()), d_ref((size_t) (nq * cap)), d_got((size_t) (nq * cap));
        d_sc.put(sc);
        d_st.put(st);
        ck(cudaMemset(d_ref.p, 0xA5, d_ref.n * 4), "memset");
        ck(cudaMemset(d_got.p, 0xA5, d_got.n * 4), "memset");
        k::qsa_block_topk_ref(d_sc.p, d_st.p, nq, mb, cap, s, d_ref.p, nullptr);
        k::qsa_block_topk(d_sc.p, d_st.p, nq, mb, cap, s, d_got.p, nullptr);
        ck(cudaDeviceSynchronize(), "mix80");
        if (d_got.get() != d_ref.get()) {
            std::printf("FAIL mixed 80-row batch\n");
            ++fails;
        }
        ++cases;
    }
    // 5. Captured PDL producer-consumer chain (qsa_block_scores -> qsa_block_topk) across nq = 5, 24, 48
    {
        const int64_t ctx = 131072, mb = ctx / 4 + 2;
        std::normal_distribution<float> nd(0.f, 0.5f);
        std::vector<float> h_pooled((size_t) (mb * s.idx_dim)), h_dead((size_t) s.idx_dim);
        for (float& x : h_pooled) x = nd(rng);
        for (float& x : h_dead) x = nd(rng);
        Dev<float> d_pooled(h_pooled.size()), d_dead(h_dead.size());
        d_pooled.put(h_pooled);
        d_dead.put(h_dead);
        for (const int nq : {5, 24, 48}) {
            std::vector<float> h_q((size_t) (nq * s.idx_n_head * s.idx_dim));
            for (float& x : h_q) x = nd(rng);
            Dev<float> d_q(h_q.size()), d_sc((size_t) (nq * mb));
            Dev<int32_t> d_st((size_t) nq * k::kStepCount), d_got((size_t) (nq * cap)), d_ref((size_t) (nq * cap));
            d_q.put(h_q);
            ck(cudaMemset(d_got.p, 0, d_got.n * 4), "memset");
            ck(cudaMemset(d_ref.p, 0, d_ref.n * 4), "memset");
            cudaStream_t pcs;
            ck(cudaStreamCreateWithFlags(&pcs, cudaStreamNonBlocking), "pdl stream");
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(pcs, cudaStreamCaptureModeThreadLocal), "pdl begin");
            k::qsa_block_scores(d_pooled.p, s.idx_dim, d_dead.p, d_q.p, d_st.p, nq, mb, s, d_sc.p, pcs);
            {
                k::PdlScope ps(true);
                k::qsa_block_topk(d_sc.p, d_st.p, nq, mb, cap, s, d_got.p, pcs);
            }
            ck(cudaStreamEndCapture(pcs, &gr), "pdl end");
            ck(cudaGraphInstantiate(&ge, gr, 0), "pdl inst");
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<int32_t> st((size_t) nq * k::kStepCount);
                for (int i = 0; i < nq; ++i) {
                    const int64_t n_kv = 65536 + rep * 21317 - i;
                    int32_t* p = st.data() + (size_t) i * k::kStepCount;
                    p[k::kStepPos] = (int32_t) (n_kv - 1);
                    p[k::kStepNKv] = (int32_t) n_kv;
                    p[k::kStepNBid] = (int32_t) (n_kv / 4);
                    p[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
                }
                d_st.put(st);
                ck(cudaGraphLaunch(ge, pcs), "pdl launch");
                k::qsa_block_scores(d_pooled.p, s.idx_dim, d_dead.p, d_q.p, d_st.p, nq, mb, s, d_sc.p, pcs);
                k::qsa_block_topk_ref(d_sc.p, d_st.p, nq, mb, cap, s, d_ref.p, pcs);
                ck(cudaStreamSynchronize(pcs), "pdl sync");
                if (d_got.get() != d_ref.get()) {
                    std::printf("FAIL PDL graph nq=%d rep=%d\n", nq, rep);
                    ++fails;
                }
                ++cases;
            }
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(gr);
            cudaStreamDestroy(pcs);
        }
    }
    return fails;
}

int bench() {
    std::mt19937 rng(11);
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    cudaStream_t cs;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream");
    auto fmt_us = [](float v, char* buf, size_t n) {
        if (v < 0.f) std::snprintf(buf, n, "   n/a");
        else std::snprintf(buf, n, "%6.1f", v);
    };
    auto run_row = [&](int64_t capacity, int64_t ctx, int nq) {
        const int64_t max_blocks = capacity / 4 + 2;
        std::vector<float> sc((size_t) (nq * max_blocks), 0.f);
        std::vector<int32_t> steps((size_t) nq * k::kStepCount);
        for (int i = 0; i < nq; ++i) {
            const int64_t n_kv = ctx - (nq - 1 - i);
            int32_t* st = steps.data() + (size_t) i * k::kStepCount;
            st[k::kStepPos] = (int32_t) (n_kv - 1);
            st[k::kStepNKv] = (int32_t) n_kv;
            st[k::kStepNBid] = (int32_t) (n_kv / 4);
            st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
            fill_row(sc.data() + (size_t) i * max_blocks, n_kv, n_kv / 4, kRandom, rng);
        }
        Dev<float> d_sc(sc.size());
        Dev<int32_t> d_st(steps.size()), d_ids((size_t) (nq * cap));
        d_sc.put(sc);
        d_st.put(steps);
        const float* sp = d_sc.p;
        const int32_t* st = d_st.p;
        int32_t* ids = d_ids.p;
        const float t_disp = time_us(cs, [&] { k::qsa_block_topk(sp, st, nq, max_blocks, cap, s, ids, cs); }, 100);
        const float t_ref = time_us(cs, [&] { k::qsa_block_topk_ref(sp, st, nq, max_blocks, cap, s, ids, cs); }, 100);
        auto time_cl = [&](int cl) -> float {
            if (!k::qsa_block_topk_cluster(sp, st, nq, max_blocks, cap, s, ids, cs, cl)) return -1.f;
            ck(cudaStreamSynchronize(cs), "cl probe");
            return time_us(cs, [&] {
                if (!k::qsa_block_topk_cluster(sp, st, nq, max_blocks, cap, s, ids, cs, cl)) {
                    std::fprintf(stderr, "unexpected cluster refusal cl=%d\n", cl);
                    std::exit(2);
                }
            }, 100);
        };
        char b8[16], b4[16], b2[16];
        fmt_us(time_cl(8), b8, sizeof(b8));
        fmt_us(time_cl(4), b4, sizeof(b4));
        fmt_us(time_cl(2), b2, sizeof(b2));
        std::printf("  cap %6lld ctx %6lld nq %2d: dispatch %6.1f  (ref %7.1f)  cl8 %s  cl4 %s  cl2 %s\n",
                    (long long) capacity, (long long) ctx, nq, t_disp, t_ref, b8, b4, b2);
    };
    std::printf("QSA top-k, per call (us); tight capacity = context + 272\n");
    for (const int64_t ctx : {32768LL, 131072LL, 262144LL - 272, 450000LL})
        for (const int nq : {1, 5, 20, 40, 64}) run_row(ctx + 272, ctx, nq);
    std::printf("QSA top-k, per call (us); fixed --max-context 524288\n");
    for (const int64_t ctx : {8192LL, 32768LL, 131072LL, 262144LL, 450000LL})
        for (const int nq : {20, 40, 64, 80}) run_row(524288LL, ctx, nq);
    std::printf("argmax, per call (us)\n");
    for (const int nv : {248320, 32768}) {
        for (const int T : {1, 5}) {
            std::vector<float> l((size_t) nv * T);
            for (int t = 0; t < T; ++t) fill_logits(l.data() + (size_t) t * nv, nv, aRandom, rng);
            Dev<float> d_l(l.size());
            Dev<int> d_o((size_t) T);
            d_l.put(l);
            const float t_old = time_us(cs, [&] { greedy_one_block(d_l.p, T, nv, d_o.p, cs); });
            const float t_new = time_us(cs, [&] { k::sample_greedy_cluster(d_l.p, T, nv, d_o.p, cs); });
            std::printf("  n_vocab %6d T %d: one block %6.1f  cluster %5.1f  -> %.1fx\n", nv, T, t_old, t_new,
                        t_old / t_new);
        }
    }
    cudaStreamDestroy(cs);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool do_bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const bool verbose = argc > 2 && std::strcmp(argv[2], "-v") == 0;
    int dev = 0, major = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    std::mt19937 rng(20261002);
    // first, so that both kernels' first calls (their per-device checks and opt-ins) happen inside a stream capture,
    // as in the engine's decode graphs
    const int gfails = run_graph_case(rng);
    if (gfails < 0) {
        std::printf("SKIP: no thread-block clusters on this card / build (compute capability %d)\n", major);
        return 0;
    }
    if (gfails > 0) return 1;
    if (do_bench) return bench();
    int fails = 0, cases = 0;
    fails += run_dispatch_and_edge_tests(rng, cases);
    // contexts: below the width (identity), at it, just past it, odd tails, the register kernel's range, past it
    // (block_topk_wide_kernel), up to CL_N=8's reach (524,280 blocks; CL_N=4,2 reach 524,288, tested above);
    // capacities: tight (the speed runs), 262,144 and 1,048,576 (a long --max-context) and kReach itself
    constexpr int64_t kReach = (int64_t) 8 * 65535 * 4 - 8;   // max_blocks = capacity / 4 + 2 = 8 x 65,535 (CL8 reach)
    const int64_t ctxs[] = {7, 2050, 2051, 2052, 2053, 2054, 2055, 3001, 9000, 32768, 32769, 65538, 100003,
                            131072, 135170, 135171, 200001, 262142, 262143, 262144, 524289, 800003, 1048574,
                            1048575, 1048576, kReach - 273, kReach - 272};
    for (const int64_t ctx : ctxs) {
        for (const int64_t capacity : {ctx + 272, (int64_t) 262144 + 272, (int64_t) 1048576 + 272, kReach}) {
            if (capacity < ctx) continue;
            for (int p = 0; p < kPatterns; ++p) {
                const int nq = (p % 3 == 0) ? 1 : (p % 3 == 1 ? 5 : 16);
                if (nq > ctx) continue;
                const int cl = (p % 4 == 0) ? 0 : (p % 4 == 1 ? 8 : (p % 4 == 2 ? 4 : 2));
                fails += run_topk_case({ctx, capacity, nq, p, cl}, rng, verbose);
                ++cases;
            }
        }
    }
    // Multi-slot batch query counts exercising CL_N=4, CL_N=2 and auto-dispatch across short, mid and deep contexts
    for (const int64_t ctx : {2053LL, 32769LL, 131072LL, 262143LL, 524288LL}) {
        for (const int nq : {20, 40, 64}) {
            for (const int cl : {0, 8, 4, 2}) {
                fails += run_topk_case({ctx, ctx + 272, nq, (nq + cl) % kPatterns, cl}, rng, verbose);
                ++cases;
            }
        }
    }
    // Graph capture and replay for CL_N=4 (nq=24) and CL_N=2 (nq=48)
    for (const int cl : {4, 2}) {
        const k::QsaShapes s = k::qsa_real_shapes();
        const int nq = cl == 4 ? 24 : 48;
        const int64_t capacity = 262144 + 272, max_blocks = capacity / 4 + 2;
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
        Dev<float> d_sc((size_t) (nq * max_blocks));
        Dev<int32_t> d_st((size_t) nq * k::kStepCount), d_new((size_t) (nq * cap)), d_ref((size_t) (nq * cap));
        ck(cudaMemset(d_new.p, 0, d_new.n * 4), "memset");
        ck(cudaMemset(d_ref.p, 0, d_ref.n * 4), "memset");
        cudaStream_t gcs;
        ck(cudaStreamCreateWithFlags(&gcs, cudaStreamNonBlocking), "stream");
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(gcs, cudaStreamCaptureModeThreadLocal), "begin capture");
        const bool ok_cl = k::qsa_block_topk_cluster(d_sc.p, d_st.p, nq, max_blocks, cap, s, d_new.p, gcs, cl);
        ck(cudaStreamEndCapture(gcs, &gr), "end capture");
        if (!ok_cl) { ++fails; }
        else {
            ck(cudaGraphInstantiate(&ge, gr, 0), "instantiate");
            for (int rep = 0; rep < 3; ++rep) {
                const int64_t ctx = 131072 + rep * 43211 + rep % 4;
                std::vector<float> sc((size_t) (nq * max_blocks), 0.f);
                std::vector<int32_t> steps((size_t) nq * k::kStepCount);
                for (int i = 0; i < nq; ++i) {
                    const int64_t n_kv = ctx - (nq - 1 - i);
                    int32_t* st = steps.data() + (size_t) i * k::kStepCount;
                    st[k::kStepPos] = (int32_t) (n_kv - 1);
                    st[k::kStepNKv] = (int32_t) n_kv;
                    st[k::kStepNBid] = (int32_t) (n_kv / 4);
                    st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
                    fill_row(sc.data() + (size_t) i * max_blocks, n_kv, n_kv / 4, rep % 2 ? kFewValues : kRandom, rng);
                }
                d_sc.put(sc);
                d_st.put(steps);
                ck(cudaGraphLaunch(ge, gcs), "graph launch");
                k::qsa_block_topk_ref(d_sc.p, d_st.p, nq, max_blocks, cap, s, d_ref.p, gcs);
                ck(cudaStreamSynchronize(gcs), "graph sync");
                const auto x = d_new.get(), y = d_ref.get();
                if (x != y) { ++fails; std::printf("FAIL graph cl=%d rep=%d\n", cl, rep); }
                ++cases;
            }
            cudaGraphExecDestroy(ge);
        }
        if (gr) cudaGraphDestroy(gr);
        cudaStreamDestroy(gcs);
    }
    // Rejection checks: invalid cluster_size and capacity past reach return false cleanly
    {
        const k::QsaShapes s = k::qsa_real_shapes();
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
        Dev<float> d_sc(16);
        Dev<int32_t> d_st(k::kStepCount), d_out((size_t) cap);
        for (const int bad_cl : {-1, 1, 3, 16}) {
            if (k::qsa_block_topk_cluster(d_sc.p, d_st.p, 1, 16, cap, s, d_out.p, nullptr, bad_cl)) {
                std::printf("FAIL: accepted invalid cluster_size %d\n", bad_cl);
                ++fails;
            }
            ++cases;
        }
        for (const int cl : {8, 4, 2}) {
            if (k::qsa_block_topk_cluster(d_sc.p, d_st.p, 1, 524289, cap, s, d_out.p, nullptr, cl)) {
                std::printf("FAIL: cl=%d accepted max_blocks=524289 past reach\n", cl);
                ++fails;
            }
            ++cases;
        }
    }
    std::printf("QSA top-k: %d cases, %d failed\n", cases, fails);
    int afails = 0, acases = 0;
    for (const int nv : {248320, 248321, 248319, 32771, 24576, 8193, 1000, 33, 1}) {
        for (int p = 0; p < aPatterns; ++p) {
            for (const int T : {1, 5}) {
                afails += run_argmax_case(nv, T, p, rng, verbose);
                ++acases;
            }
        }
    }
    std::printf("argmax: %d cases, %d failed\n", acases, afails);
    const int total = fails + afails + gfails;
    std::printf("%s\n", total == 0 ? "PASS: the cluster kernels are bitwise identical" : "FAIL");
    return total == 0 ? 0 : 1;
}
