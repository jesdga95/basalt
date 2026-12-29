// tests/models/qwen4exp/kernels/i8p_head_parity.cpp - the int8 head held as bit planes (i8p_head.hpp) against the int8
// rows' product (prefill/i8_gemm, the head's arithmetic), synthetic rows and activations:
//   i8p_head and i8p_head_rows: every logit bit for bit, 1..8 columns (and the wide pass past 8);
//   i8p_vhead with k 1..64: the K largest entries of every column, their order and their bits are the exact head's, every
//   other entry is the exact logit or below the K-th largest; k 0: every logit bit for bit; twice in a row (the scratch).
//
//   build/i8p_head_parity [n_out] [seeds] [--bench]
// --bench: us per call at the real head's 248320 rows (median of 21 graph replays), the int8 rows' product beside.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace i8 = basalt::prefill::i8;
using namespace basalt::kernels;

constexpr int K = 2048, TM = 8, TW = 40, TB = 144;   // the warp-a-row kernels' widest window, the widest checked

struct Head {
    int n_out = 0;
    void* plane = nullptr;    // the int8 rows, then the scales
    void* planes = nullptr;   // the same, rewritten as bit planes
};

Head make_head(int n_out, std::mt19937& rng) {
    Head h;
    h.n_out = n_out;
    const size_t bytes = w8a8_plane_bytes(n_out, K);
    std::vector<int8_t> codes((size_t) n_out * K);
    std::vector<float> scales(n_out);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.25f, 2.0f);
    for (int r = 0; r < n_out; ++r) {
        const float spread = ud(rng) * 30.0f;   // rows of different spreads, a few at full scale
        for (int k = 0; k < K; ++k) {
            const int q = (int) std::lrint(nd(rng) * spread);
            codes[(size_t) r * K + k] = (int8_t) std::max(-127, std::min(127, q));
        }
        if (r % 97 == 0) codes[(size_t) r * K + (r * 7) % K] = (int8_t) ((r & 1) ? 127 : -127);
        scales[r] = ud(rng) / 127.0f;
    }
    CK(cudaMalloc(&h.plane, bytes));
    CK(cudaMalloc(&h.planes, bytes));
    CK(cudaMemcpy(h.plane, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(i8::plane_scales(h.plane, n_out, K), scales.data(), scales.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(h.planes, h.plane, bytes, cudaMemcpyDeviceToDevice));
    i8p_pack(h.planes, K, n_out, nullptr);
    CK(cudaDeviceSynchronize());
    return h;
}

// the int8 rows' product: the head's arithmetic
void reference(const Head& h, const void* key, int T, float* y, cudaStream_t s) {
    const i8::Segment seg{h.plane, h.n_out, y, h.n_out, nullptr};
    i8::gemm_segmented(&seg, 1, K, w8a8_act(key, K, T), T, i8::Epilogue::Store, s);
}

std::vector<float> down(const float* d, size_t n) {
    std::vector<float> v(n);
    CK(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost));
    return v;
}

size_t differ(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
    return n;
}

// the column's rows in the order a top-k takes them: larger first, the lower row on a tie
std::vector<int> order(const float* y, int n) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return y[a] > y[b]; });
    return o;
}

int fails = 0;
void fail(const char* what, int T, int k, long a = 0, long b = 0) {
    ++fails;
    std::printf("FAIL %s: T %d k %d (%ld %ld)\n", what, T, k, a, b);
}

void check_head(const Head& h, const float* x, const void* key, float* y, float* yr, int* kd, void* scratch,
                cudaStream_t s, std::mt19937& rng) {
    const int n = h.n_out;
    size_t exact_d = 0, rows_d = 0;
    long listed = 0, columns = 0;
    std::vector<int32_t> ids(1000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (rng() % (unsigned) n) - (i % 50 == 0 ? n : 0);
    int32_t* idd = nullptr;
    CK(cudaMalloc(&idd, ids.size() * 4));
    CK(cudaMemcpy(idd, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    for (int T = 1; T <= TW; ++T) {
        w8a8_quantize(x, key, K, T, s);
        reference(h, key, T, yr, s);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> ref = down(yr, (size_t) T * n);
        i8p_head(h.planes, K, n, key, T, y, s);
        CK(cudaStreamSynchronize(s));
        const size_t d = differ(down(y, (size_t) T * n), ref);
        exact_d += d;
        if (d != 0) fail("i8p_head vs int8 rows", T, -1, (long) d);
        CK(cudaMemset(y, 0xff, (size_t) T * ids.size() * 4));
        i8p_head_rows(h.planes, K, n, idd, (int) ids.size(), key, T, y, s);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> got = down(y, (size_t) T * ids.size());
        size_t dr = 0;
        for (int t = 0; t < T; ++t)
            for (size_t i = 0; i < ids.size(); ++i)
                dr += std::memcmp(&got[(size_t) t * ids.size() + i], &ref[(size_t) t * n + std::max(ids[i], 0)], 4) != 0;
        rows_d += dr;
        if (dr != 0) fail("i8p_head_rows vs int8 rows", T, -1, (long) dr);
        if (T > TM) continue;
        for (int keep : {1, 2, 5, 20, 64, 0})
            for (int rep = 0; rep < 2; ++rep) {
                CK(cudaMemcpyAsync(kd, &keep, 4, cudaMemcpyHostToDevice, s));
                CK(cudaMemsetAsync(y, 0x7f, (size_t) T * n * 4, s));
                i8p_vhead(h.planes, K, n, key, T, y, kd, scratch, s);
                CK(cudaStreamSynchronize(s));
                const std::vector<float> v = down(y, (size_t) T * n);
                if (keep == 0) {
                    const size_t dz = differ(v, ref);
                    if (dz != 0) fail("i8p_vhead k 0 vs int8 rows", T, keep, (long) dz);
                    continue;
                }
                for (int t = 0; t < T; ++t) {
                    const float* rc = ref.data() + (size_t) t * n;
                    const float* vc = v.data() + (size_t) t * n;
                    const std::vector<int> ro = order(rc, n), vo = order(vc, n);
                    long scored = 0;
                    for (int r = 0; r < n; ++r) scored += std::memcmp(&rc[r], &vc[r], 4) == 0;
                    listed += scored;
                    ++columns;
                    for (int i = 0; i < keep; ++i)
                        if (ro[i] != vo[i] || std::memcmp(&rc[ro[i]], &vc[vo[i]], 4) != 0) {
                            fail("i8p_vhead top k vs int8 rows", T, keep, i, ro[i]);
                            break;
                        }
                    const float kth = rc[ro[keep - 1]];
                    for (int r = 0; r < n; ++r)
                        if (std::memcmp(&rc[r], &vc[r], 4) != 0 && !(vc[r] < kth)) {
                            fail("i8p_vhead unscored entry at or above the K-th", T, keep, r);
                            break;
                        }
                }
            }
    }
    for (int T : {65, 144}) {
        w8a8_quantize(x, key, K, T, s);
        reference(h, key, T, yr, s);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> ref = down(yr, (size_t) T * n);
        i8p_head(h.planes, K, n, key, T, y, s);
        CK(cudaStreamSynchronize(s));
        const size_t d = differ(down(y, (size_t) T * n), ref);
        exact_d += d;
        if (d != 0) fail("i8p_head wide vs int8 rows", T, -1, (long) d);
    }
    for (int T : {12, 64, 144}) {
        w8a8_quantize(x, key, K, T, s);
        const void* act = w8a8_act(key, K, T);
        // Epilogue::Add parity (bit-exact vs int8 rows)
        CK(cudaMemsetAsync(yr, 0x3f, (size_t) T * n * 4, s));
        CK(cudaMemsetAsync(y, 0x3f, (size_t) T * n * 4, s));
        const i8::Segment seg_ref{h.plane, n, yr, n, nullptr, false};
        const i8::Segment seg_pl{h.planes, n, y, n, nullptr, true};
        i8::gemm_segmented(&seg_ref, 1, K, act, T, i8::Epilogue::Add, s);
        i8::gemm_segmented(&seg_pl, 1, K, act, T, i8::Epilogue::Add, s);
        CK(cudaStreamSynchronize(s));
        const size_t da = differ(down(y, (size_t) T * n), down(yr, (size_t) T * n));
        exact_d += da;
        if (da != 0) fail("i8_planes Add vs int8 rows", T, -1, (long) da);
        // Epilogue::StoreBF16 parity (bit-exact vs int8 rows)
        CK(cudaMemsetAsync(yr, 0, (size_t) T * n * 2, s));
        CK(cudaMemsetAsync(y, 0, (size_t) T * n * 2, s));
        i8::gemm_segmented(&seg_ref, 1, K, act, T, i8::Epilogue::StoreBF16, s);
        i8::gemm_segmented(&seg_pl, 1, K, act, T, i8::Epilogue::StoreBF16, s);
        CK(cudaStreamSynchronize(s));
        std::vector<uint16_t> br((size_t) T * n), bp((size_t) T * n);
        CK(cudaMemcpy(br.data(), yr, br.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bp.data(), y, bp.size() * 2, cudaMemcpyDeviceToHost));
        size_t db = 0;
        for (size_t i = 0; i < br.size(); ++i) db += br[i] != bp[i];
        exact_d += db;
        if (db != 0) fail("i8_planes StoreBF16 vs int8 rows", T, -1, (long) db);
    }
    std::printf("n_out %d: i8p_head T 1..%d,65,144 (+Add/StoreBF16) values that differ from the int8 rows: %zu; i8p_head_rows (%zu rows, T 1..%d): "
                "%zu; i8p_vhead: exact entries a column %.1f (mean over k 1..64)\n",
                n, TW, exact_d, ids.size(), TW, rows_d, columns ? (double) listed / (double) columns : 0.0);
    CK(cudaFree(idd));
}

template <class F>
double graph_us(cudaStream_t s, F&& body) {
    cudaGraph_t g;
    cudaGraphExec_t e;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    body();
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&e, g, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(e, s));
    std::vector<float> ms;
    for (int r = 0; r < 21; ++r) {
        CK(cudaEventRecord(a, s));
        CK(cudaGraphLaunch(e, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float t;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    CK(cudaGraphExecDestroy(e));
    CK(cudaGraphDestroy(g));
    return ms[ms.size() / 2] * 1e3;
}

}  // namespace

int main(int argc, char** argv) {
    int n_out = 20096, seeds = 2;
    bool bench = false;
    std::vector<int> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") bench = true;
        else pos.push_back(std::atoi(argv[i]));
    }
    if (pos.size() > 0) n_out = pos[0];
    if (pos.size() > 1) seeds = pos[1];
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("i8p_head_parity: no CUDA device, skipped\n");
        return 77;
    }
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (major < 8 || (major == 8 && minor < 9)) {
        std::printf("i8p_head_parity: bit planes require sm_89+ (skipped on sm_%d%d)\n", major, minor);
        return 77;
    }
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    float *x, *y, *yr;
    int* kd;
    void* scratch;
    const int nb = bench ? 248320 : n_out;
    CK(cudaMalloc(&x, (size_t) TB * K * 4));
    CK(cudaMalloc(&y, (size_t) TB * nb * 4));
    CK(cudaMalloc(&yr, (size_t) TB * nb * 4));
    CK(cudaMalloc(&kd, 4));
    CK(cudaMalloc(&scratch, i8p_vhead_scratch_bytes()));
    CK(cudaMemset(scratch, 0, i8p_vhead_scratch_bytes()));
    const void* key = x;   // the activations' plane is kept for this buffer
    for (int seed = 1; seed <= seeds && !bench; ++seed) {
        std::mt19937 rng(seed);
        Head h = make_head(n_out, rng);
        std::vector<float> xs((size_t) TB * K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < xs.size(); ++i) xs[i] = nd(rng) * (i % 211 == 0 ? 20.0f : 1.0f);
        CK(cudaMemcpy(x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
        check_head(h, x, key, y, yr, kd, scratch, s, rng);
        CK(cudaFree(h.plane));
        CK(cudaFree(h.planes));
    }
    if (bench) {
        std::mt19937 rng(7);
        Head h = make_head(nb, rng);
        std::vector<float> xs((size_t) TB * K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < xs.size(); ++i) xs[i] = nd(rng);
        CK(cudaMemcpy(x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
        std::printf("bench: us per call, %d rows (the head read from DRAM each call)\n  T  int8 rows  i8p exact  "
                    "vhead k1  vhead k20  vhead k64\n", nb);
        for (int T : {1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32, 64, 144}) {
            w8a8_quantize(x, key, K, T, s);
            const double r = graph_us(s, [&] { reference(h, key, T, yr, s); });
            const double e = graph_us(s, [&] { i8p_head(h.planes, K, nb, key, T, y, s); });
            double v[3] = {0, 0, 0};
            if (T <= i8p_vhead_columns())
                for (int i = 0; i < 3; ++i) {
                    const int keep = i == 0 ? 1 : i == 1 ? 20 : 64;
                    CK(cudaMemcpy(kd, &keep, 4, cudaMemcpyHostToDevice));
                    v[i] = graph_us(s, [&] { i8p_vhead(h.planes, K, nb, key, T, y, kd, scratch, s); });
                }
            std::printf("%3d %10.1f %10.1f %9.1f %10.1f %10.1f\n", T, r, e, v[0], v[1], v[2]);
        }
    }
    std::printf("i8p_head_parity: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
