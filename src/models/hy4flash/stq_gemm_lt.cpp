// src/models/hy4flash/stq_gemm_lt.cpp - see stq_gemm_lt.hpp.
#include "models/hy4flash/stq_gemm_lt.hpp"

#include "basalt/core/on_device.hpp"

#include <array>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace basalt::models::hy4flash {
namespace {

constexpr int kFastWidthMax = 2048;
constexpr int kProbeWidths[] = {1, 7, 16, 17, 25, 32, 64, 128, 256, 512, 1024, 2048};
constexpr int kBucketHi[] = {32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048};
constexpr size_t kNumBuckets = sizeof(kBucketHi) / sizeof(kBucketHi[0]);

struct BucketEntry {
    bool tried = false;
    bool ok = false;
    cublasLtMatmulAlgo_t algo{};
};

struct WidthEntry {
    bool ready = false;
    bool ok = false;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct Shape {
    bool tried = false;
    bool ok = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x M (FP16, ld = K)
    cublasLtMatmulAlgo_t ref_algo{};
    int ref_id = -1;
    std::array<BucketEntry, kNumBuckets> buckets{};
    std::vector<WidthEntry> fast_widths;   // indexed by N in [1, kFastWidthMax]
    std::map<int, WidthEntry> wide_widths;
};

using ShapeKey = std::tuple<int, int, int, int>;   // (ref_device, peer_device, M, K)

std::mutex g_mu;
std::map<int, cublasLtHandle_t> g_probe_lt;        // per-device handle used only under g_mu for heuristics/checks
std::map<ShapeKey, Shape> g_shapes;

cublasLtHandle_t probe_lt_for(int dev) {
    auto it = g_probe_lt.find(dev);
    if (it != g_probe_lt.end()) return it->second;
    const core::OnDevice on(dev);
    cublasLtHandle_t h = nullptr;
    if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
    (void) cudaGetLastError();
    g_probe_lt.emplace(dev, h);
    return h;
}

bool algo_is_single_pass_zero_ws(const cublasLtMatmulAlgo_t& algo, size_t ws, int* out_id) {
    if (ws != 0) return false;
    int sk = 0, red = -1, id = -1;
    size_t ret = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof sk, &ret) !=
            CUBLAS_STATUS_SUCCESS ||
        sk != 1)
        return false;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof red, &ret) !=
            CUBLAS_STATUS_SUCCESS ||
        red != (int) CUBLASLT_REDUCTION_SCHEME_NONE)
        return false;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &ret) !=
        CUBLAS_STATUS_SUCCESS)
        return false;
    if (out_id) *out_id = id;
    return true;
}

bool check_algo_on_dev(int dev, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                       cublasLtMatrixLayout_t c, const cublasLtMatmulAlgo_t& algo) {
    cublasLtHandle_t h = probe_lt_for(dev);
    if (!h) return false;
    const core::OnDevice on(dev);
    cublasLtMatmulHeuristicResult_t chk{};
    const bool ok = cublasLtMatmulAlgoCheck(h, op, a, b, c, c, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize == 0;
    (void) cudaGetLastError();
    return ok;
}

bool check_algo_both(int ref_dev, int peer_dev, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                     cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c, const cublasLtMatmulAlgo_t& algo) {
    if (!check_algo_on_dev(ref_dev, op, a, b, c, algo)) return false;
    if (peer_dev >= 0 && peer_dev != ref_dev && !check_algo_on_dev(peer_dev, op, a, b, c, algo)) return false;
    return true;
}

bool check_algo_at_width(int ref_dev, int peer_dev, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, int M, int N,
                         int K, const cublasLtMatmulAlgo_t& algo) {
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    bool ok = cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) M, (uint64_t) N, M) == CUBLAS_STATUS_SUCCESS &&
              check_algo_both(ref_dev, peer_dev, op, a, b, c, algo);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    return ok;
}

Shape& shape_of(int ref_dev, int peer_dev, int M, int K) {
    const int pdev = (peer_dev >= 0 && peer_dev != ref_dev) ? peer_dev : -1;
    Shape& s = g_shapes[{ref_dev, pdev, M, K}];
    if (s.tried) return s;
    s.tried = true;

    cublasLtHandle_t ref_h = probe_lt_for(ref_dev);
    if (!ref_h) return s;

    const core::OnDevice on(ref_dev);
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = cublasLtMatmulDescCreate(&s.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&s.a, CUDA_R_16F, (uint64_t) K, (uint64_t) M, K) == CUBLAS_STATUS_SUCCESS;

    cublasLtMatrixLayout_t b512 = nullptr, c512 = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    const size_t ws0 = 0;
    ok = ok &&
         cublasLtMatrixLayoutCreate(&b512, CUDA_R_16F, (uint64_t) K, 512, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c512, CUDA_R_32F, (uint64_t) M, 512, M) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws0, sizeof ws0) ==
             CUBLAS_STATUS_SUCCESS;

    cublasLtMatmulHeuristicResult_t rs[32]{};
    int got = 0;
    if (ok)
        ok = cublasLtMatmulAlgoGetHeuristic(ref_h, s.op, s.a, b512, c512, c512, pref, 32, rs, &got) ==
             CUBLAS_STATUS_SUCCESS;
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (b512) cublasLtMatrixLayoutDestroy(b512);
    if (c512) cublasLtMatrixLayoutDestroy(c512);

    bool found = false;
    for (int i = 0; ok && i < got && !found; ++i) {
        if (rs[i].state != CUBLAS_STATUS_SUCCESS) continue;
        int id = -1;
        if (!algo_is_single_pass_zero_ws(rs[i].algo, rs[i].workspaceSize, &id)) continue;
        bool valid_all = true;
        for (int pw : kProbeWidths) {
            if (!check_algo_at_width(ref_dev, pdev, s.op, s.a, M, pw, K, rs[i].algo)) {
                valid_all = false;
                break;
            }
        }
        if (valid_all) {
            s.ref_algo = rs[i].algo;
            s.ref_id = id;
            found = true;
        }
    }
    if (found) s.fast_widths.resize((size_t) kFastWidthMax + 1);
    s.ok = ok && found;
    (void) cudaGetLastError();
    return s;
}

size_t bucket_index(int N) {
    for (size_t i = 0; i < kNumBuckets; ++i)
        if (N <= kBucketHi[i]) return i;
    return kNumBuckets - 1;
}

const cublasLtMatmulAlgo_t& bucket_algo(Shape& s, size_t bi, int ref_dev, int pdev, int M, int K) {
    BucketEntry& be = s.buckets[bi];
    if (be.tried) return be.ok ? be.algo : s.ref_algo;
    be.tried = true;

    cublasLtHandle_t ref_h = probe_lt_for(ref_dev);
    if (!ref_h) return s.ref_algo;

    const int hi = kBucketHi[bi];
    const core::OnDevice on(ref_dev);
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    const size_t ws0 = 0;
    bool ok = cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, (uint64_t) K, (uint64_t) hi, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) M, (uint64_t) hi, M) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws0, sizeof ws0) ==
                  CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[32]{};
    int got = 0;
    if (ok)
        ok = cublasLtMatmulAlgoGetHeuristic(ref_h, s.op, s.a, b, c, c, pref, 32, rs, &got) == CUBLAS_STATUS_SUCCESS;
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);

    for (int i = 0; ok && i < got; ++i) {
        if (rs[i].state != CUBLAS_STATUS_SUCCESS) continue;
        int id = -1;
        if (!algo_is_single_pass_zero_ws(rs[i].algo, rs[i].workspaceSize, &id)) continue;
        if (id != s.ref_id) continue;   // stay within the reference algorithm family for cross-width bit identity
        if (check_algo_at_width(ref_dev, pdev, s.op, s.a, M, hi, K, rs[i].algo) &&
            check_algo_at_width(ref_dev, pdev, s.op, s.a, M, hi - 1, K, rs[i].algo)) {
            be.algo = rs[i].algo;
            be.ok = true;
            break;
        }
    }
    (void) cudaGetLastError();
    return be.ok ? be.algo : s.ref_algo;
}

WidthEntry& width_entry(Shape& s, int N, int ref_dev, int pdev, int M, int K) {
    WidthEntry& we = (N >= 1 && N <= kFastWidthMax) ? s.fast_widths[(size_t) N] : s.wide_widths[N];
    if (we.ready) return we;
    we.ready = true;
    if (cublasLtMatrixLayoutCreate(&we.b, CUDA_R_16F, (uint64_t) K, (uint64_t) N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&we.c, CUDA_R_32F, (uint64_t) M, (uint64_t) N, M) != CUBLAS_STATUS_SUCCESS) {
        if (we.b) cublasLtMatrixLayoutDestroy(we.b);
        if (we.c) cublasLtMatrixLayoutDestroy(we.c);
        we.b = we.c = nullptr;
        return we;
    }
    const cublasLtMatmulAlgo_t& cand = bucket_algo(s, bucket_index(N), ref_dev, pdev, M, K);
    if (check_algo_both(ref_dev, pdev, s.op, s.a, we.b, we.c, cand)) {
        we.algo = cand;
        we.ok = true;
    } else if (check_algo_both(ref_dev, pdev, s.op, s.a, we.b, we.c, s.ref_algo)) {
        we.algo = s.ref_algo;
        we.ok = true;
    }
    return we;
}

}  // namespace

bool stq_lt_gemm_f16(cublasLtHandle_t lt, int dev, int ref_device, int peer_device, int M, int N, int K,
                     const uint16_t* W, const uint16_t* X, float* Y, cudaStream_t stream) {
    if (!lt || M <= 0 || N <= 0 || K <= 0) return false;
    (void) dev;
    const int pdev = (peer_device >= 0 && peer_device != ref_device) ? peer_device : -1;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    {
        std::lock_guard<std::mutex> lk(g_mu);
        Shape& s = shape_of(ref_device, pdev, M, K);
        if (!s.ok) return false;
        const WidthEntry& we = width_entry(s, N, ref_device, pdev, M, K);
        if (!we.ok) return false;
        op = s.op;
        a = s.a;
        b = we.b;
        c = we.c;
        algo = we.algo;
    }
    const float one = 1.0f, zero = 0.0f;
    return cublasLtMatmul(lt, op, &one, W, a, X, b, &zero, Y, c, Y, c, &algo, nullptr, 0, stream) ==
           CUBLAS_STATUS_SUCCESS;
}

}  // namespace basalt::models::hy4flash
