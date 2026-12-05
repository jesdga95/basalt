// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>


#include <climits>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"


namespace basalt::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}


// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (type, N, K, strides) at the width a full
// window is read with, and every width of that shape runs it through cublasLt.  The algorithm is the heuristic's best
// at that width with split-K 1, so the K reduction stays one pass, when that one is valid at every probed width.
// Otherwise it is the first, in the heuristic's order at the pin width and then at the other probed widths, that is
// valid at every probed width and reduces in a fixed order: split-K 1, or a fixed K split whose parts are summed by a
// separate reduction (COMPUTE_TYPE or OUTPUT_TYPE scheme), never in place.  A narrow product (a few outputs over a long
// K) has no fast split-K 1 kernel, and a fixed split does not depend on T.  The order is fixed, so every run of a build
// on a card picks the same algorithm.  A shape with no such algorithm takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time (a split's workspace grows with T); a chunk wider than every probed width then runs as slices of
// the widest, and only a width that still fails falls back to cublasGemmEx, saying so once per shape, because its bits
// can then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, reducing in a fixed order
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<int64_t, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> bc;   // T -> (X, Y)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, int64_t>, Pinned> g_pinned;   // type, N, K, ldw, ldx, ldy
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldw, int64_t ldx, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldw, ldx, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, ldw) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    // (X, Y) layouts of every probed width, the pin width first
    std::vector<int64_t> widths{PIN_T};
    for (int64_t t : PIN_PROBE)
        if (t != PIN_T) widths.push_back(t);
    std::vector<std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> lay(widths.size(), {nullptr, nullptr});
    for (size_t w = 0; ok && w < widths.size(); w++)
        ok = cublasLtMatrixLayoutCreate(&lay[w].first, dt, (uint64_t) K, (uint64_t) widths[w], ldx) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(&lay[w].second, CUDA_R_32F, (uint64_t) N, (uint64_t) widths[w], ldy) ==
                 CUBLAS_STATUS_SUCCESS;
    // Candidates in order: the pin width's in its ranking, then the other widths' that it did not offer.
    std::vector<cublasLtMatmulHeuristicResult_t> cand;
    int best_one_pass = -1;                 // the pin width's best split-K 1 candidate
    for (size_t w = 0; ok && w < widths.size(); w++) {
        cublasLtMatmulHeuristicResult_t rs[32]{};
        int got = 0;
        if (cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, lay[w].first, lay[w].second, lay[w].second, pref, 32, rs,
                                           &got) != CUBLAS_STATUS_SUCCESS)
            continue;
        for (int i = 0; i < got; i++) {
            int sp = 0;
            uint32_t scheme = CUBLASLT_REDUCTION_SCHEME_NONE;
            size_t ret = 0;
            if (rs[i].state != CUBLAS_STATUS_SUCCESS || rs[i].workspaceSize > ws ||
                cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) !=
                    CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &scheme,
                                                     sizeof scheme, &ret) != CUBLAS_STATUS_SUCCESS)
                continue;
            if (sp != 1 && scheme != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE && scheme != CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE)
                continue;
            const bool seen = std::any_of(cand.begin(), cand.end(), [&](const cublasLtMatmulHeuristicResult_t& c) {
                return std::memcmp(&c.algo, &rs[i].algo, sizeof c.algo) == 0;
            });
            if (seen) continue;
            if (w == 0 && sp == 1 && best_one_pass < 0) best_one_pass = (int) cand.size();
            cand.push_back(rs[i]);
        }
    }
    // valid at every probed width, with the workspace the widest asks for
    const auto valid_everywhere = [&](const cublasLtMatmulHeuristicResult_t& r, size_t& need) {
        need = r.workspaceSize;
        for (size_t w = 0; w < widths.size(); w++) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, lay[w].first, lay[w].second, lay[w].second, &r.algo, &chk) !=
                    CUBLAS_STATUS_SUCCESS ||
                chk.workspaceSize > ws)
                return false;
            need = std::max(need, chk.workspaceSize);
        }
        return true;
    };
    bool found = false;
    size_t need = 0;
    if (ok && best_one_pass >= 0 && valid_everywhere(cand[(size_t) best_one_pass], need)) {
        p.algo = cand[(size_t) best_one_pass].algo;
        p.need_ws = need;
        found = true;
    }
    for (size_t i = 0; ok && !found && i < cand.size(); i++) {
        if (valid_everywhere(cand[i], need)) {
            p.algo = cand[i].algo;
            p.need_ws = need;
            found = true;
        }
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    for (auto& [bt, ct] : lay) {
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
    }
    ok = ok && found;                       // no fixed-order algorithm valid at every width: every width takes cublasGemmEx
    p.ok = ok;
    if (!ok)
        basalt::log::warn("basalt", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts of one width of a shape, made once.
std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> pinned_layouts(Pinned& p, int type, int64_t N, int64_t K, int64_t T,
                                                                        int64_t ldx, int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (const auto it = p.bc.find(T); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, ldx) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {nullptr, nullptr};
    }
    return p.bc.emplace(T, std::make_pair(b, c)).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    return true;
}

Gemm::~Gemm() {
    const core::OnDevice od(device_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    // the main card's pinned algorithm runs through this handle; a peer takes it under --diag-main-card-bits
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // every failure names the call and the real status, so "no VRAM" can be told from a broken install
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    ws_bytes_ = ws;
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16BF, X, K, W, K, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void Gemm::f32(const float* X, int64_t ldx, const float* W, int64_t ldw, float* Y, int64_t ldy, int64_t T, int64_t N,
               int64_t K, float beta) {
    if (T <= 0 || N <= 0) return;
    product(CUDA_R_32F, X, ldx, W, ldw, Y, T, N, K, ldy, beta, "cublasGemmEx f32");
}

void Gemm::product(int type, const void* X, int64_t ldx, const void* W, int64_t ldw, float* Y, int64_t T, int64_t N,
                   int64_t K, int64_t ldy, float beta, const char* what) {
    const float alpha = 1.0f;
    const size_t x_elem = type == CUDA_R_32F ? sizeof(float) : sizeof(uint16_t);
    if (lt_ != nullptr && (device_ == 0 || basalt::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldw, ldx, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            // a split-K algorithm's workspace grows with T: a width past the probed ones can ask for more than there is
            const auto fits = [&](int64_t t) {
                const auto bc = pinned_layouts(p, type, N, K, t, ldx, ldy);
                cublasLtMatmulHeuristicResult_t chk{};
                return bc.first != nullptr &&
                       cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, p.op, p.a, bc.first, bc.second, bc.second, &p.algo,
                                               &chk) == CUBLAS_STATUS_SUCCESS &&
                       chk.workspaceSize <= ws_bytes_;
            };
            const auto run = [&](int64_t t0, int64_t t) {
                const auto bc = pinned_layouts(p, type, N, K, t, ldx, ldy);
                const void* x = static_cast<const char*>(X) + (size_t) (t0 * ldx) * x_elem;
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, x, bc.first, &beta, Y + t0 * ldy, bc.second,
                                  Y + t0 * ldy, bc.second, &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
            };
            if (fits(T)) {
                run(0, T);
                return;
            }
            // A row's output does not depend on the launch's width, so a chunk the algorithm rejects runs as slices of
            // the widest probed width; every slice width is checked before the first launch (beta reads Y).
            const int64_t S = PIN_PROBE[std::size(PIN_PROBE) - 1];
            if (T > S && fits(S) && (T % S == 0 || fits(T % S))) {
                for (int64_t t0 = 0; t0 < T; t0 += S) run(t0, std::min(S, T - t0));
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) ldw, X, (cudaDataType_t) type, (int) ldx, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
            bf16(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    basalt::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16F, X, K, W, K, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

}  // namespace basalt::prefill
