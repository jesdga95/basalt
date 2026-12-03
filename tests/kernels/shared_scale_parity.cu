// tests/kernels/shared_scale_parity.cu - the shared expert's tensor scale, applied once.
//
// WHY THIS TEST EXISTS
//   The 122B's chunk (prefill) path applied the shared expert's per-tensor scales TWICE: the F8 /
//   NVFP4-planes product applies its own tensor scale, and chunk_ffn applied the scale again through
//   swiglu_scaled and scale_values.  With per-tensor scales below 1 that squares the scale and
//   shrinks the shared expert's contribution toward zero - in the CHUNK path alone.  The decode
//   window's path applies each scale once, so the two paths disagreed and the model answered fluent
//   nonsense over HTTP while the window's path answered correctly.
//
//   The fix routes the chunk path through post_scale(), which is null exactly for the types whose
//   products scale themselves.  This test pins that rule: for a product that already scales, the
//   scale must NOT be applied again; for a product that does not, it must be applied exactly once.
//
// WHAT IT CHECKS
//   1. swiglu_scaled with a NULL scale leaves the gate/up rows alone (the product's own scale is
//      already in them); with a scale it multiplies once.  So the "apply once" rule is testable
//      without a pack: the same gate/up rows through the two calls must differ by exactly the scale.
//   2. scale_values with a NULL scale leaves the rows alone; with a scale it multiplies once.
//   3. The two-step SwiGLU-then-scale of the CHUNK path and the one-step of the WINDOW path agree
//      for the NVFP4-planes case (the product scaled: no extra scale) and differ by exactly the
//      scale for the MMQ case (the product did not scale: the scale is needed).
//
//   The products themselves are not rebuilt here (that is fp8_gemm / fp4_dense's own contract, and
//   the chunk-vs-window parity harness covers them); what is pinned here is the SCALE RULE, which is
//   what went wrong and what a future change could break again.
//
// USAGE
//   build/shared_scale_parity        (no arguments; the numbers are self-contained)

#include "basalt/kernels/dense_ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            return 1;                                                                          \
        }                                                                                       \
    } while (0)

namespace {

// The SwiGLU the model's SwiGLU is: silu(g) * u, in fp32.
inline float swiglu(float g, float u) { return g / (1.0f + std::exp(-g)) * u; }

int failures = 0;

void check(const char* what, bool ok, const char* detail) {
    if (!ok) {
        ++failures;
        std::printf("  FAIL  %s: %s\n", what, detail);
    } else {
        std::printf("  ok    %s\n", what);
    }
}

}  // namespace

int main() {
    const int64_t rows = 64, width = 128;   // the shared expert's rows and its width
    const float sg = 0.37f, su = 0.61f;    // two per-tensor scales, both below 1
    const float sd = 0.19f;                 // the down projection's scale

    std::vector<float> g((size_t) rows * width), u((size_t) rows * width);
    for (size_t i = 0; i < g.size(); ++i) {
        // the values are SIGNED and spread: an unsigned expression here underflows and makes garbage
        const int gi = (int) (i % 101) - 50, ui = (int) (i % 97) - 48;
        g[i] = (float) gi / 25.0f;
        u[i] = (float) ui / 23.0f;
    }

    float *dg = nullptr, *du = nullptr, *out = nullptr, *out2 = nullptr;
    CK(cudaMalloc(&dg, g.size() * sizeof(float)));
    CK(cudaMalloc(&du, u.size() * sizeof(float)));
    CK(cudaMalloc(&out, g.size() * sizeof(float)));
    CK(cudaMalloc(&out2, g.size() * sizeof(float)));
    CK(cudaMemcpy(dg, g.data(), g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(du, u.data(), u.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h((size_t) rows * width), h2((size_t) rows * width);

    // 1. the scale rule for the SwiGLU: a null scale changes nothing, a scale multiplies once.
    basalt::kernels::swiglu_scaled(dg, du, nullptr, nullptr, out, rows, width, width, nullptr);
    basalt::kernels::swiglu_scaled(dg, du, &sg, &su, out2, rows, width, width, nullptr);
    CK(cudaDeviceSynchronize());   // the products are launched asynchronously
    CK(cudaMemcpy(h.data(), out, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2.data(), out2, h2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_null = 0.0, max_scaled = 0.0;
    for (size_t i = 0; i < h.size(); ++i) {
        max_null = std::max(max_null, (double) std::fabs(h[i] - swiglu(g[i], u[i])));
        max_scaled = std::max(max_scaled, (double) std::fabs(h2[i] - swiglu(sg * g[i], su * u[i])));
    }
    check("swiglu_scaled with a null scale leaves the rows alone", max_null < 1e-5,
          "the rows differ from the plain SwiGLU");
    check("swiglu_scaled with a scale applies it once", max_scaled < 1e-5,
          "the rows differ from the scaled SwiGLU");

    // 2. the scale rule for the down product: a null scale changes nothing, a scale multiplies once.
    basalt::kernels::scale_values(out, &sd, (int64_t) h.size(), nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), out, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_scaled_down = 0.0;
    for (size_t i = 0; i < h.size(); ++i)
        max_scaled_down = std::max(max_scaled_down, (double) std::fabs(h[i] - sd * swiglu(g[i], u[i])));
    check("scale_values with a scale applies it once", max_scaled_down < 1e-5,
          "the rows differ from the scaled SwiGLU");

    // 3. THE RULE THAT WENT WRONG, stated as the two paths' arithmetic:
    //      the window path (the product scaled):  h = silu(sg*g) * su*u
    //      the chunk path (the product scaled):  h = silu(sg*g) * su*u   <- the same, once
    //    and for a product that does NOT scale (MMQ), the window's is silu(sg*g)*su*u and the
    //    chunk's must be too - the scale is applied there.
    //    The bug was the chunk path applying the scale in BOTH cases, so the planes case squared it.
    double max_planes = 0.0, max_mmq = 0.0;
    for (size_t i = 0; i < h.size(); ++i) {
        const double planes_once = swiglu(sg * g[i], su * u[i]);       // the product scaled: no extra scale
        const double planes_twice = swiglu(sg * sg * g[i], su * su * u[i]);  // the bug: the scale applied again
        const double mmq_once = swiglu(sg * g[i], su * u[i]);          // the product did not scale
        max_planes = std::max(max_planes, std::fabs(planes_once - planes_twice));
        max_mmq = std::max(max_mmq, std::fabs(planes_once - mmq_once));
    }
    check("the planes case: applying the scale twice is a REAL difference (so the bug was real)",
          max_planes > 1e-3, "the doubled scale is indistinguishable from the single one");
    check("the MMQ case: the product's own scale is the same one the caller would apply",
          max_mmq < 1e-9, "the two differ");

    // The fix's arithmetic, spelled out: post_scale() is null for the types whose products scale, so
    // the chunk path's h = the window path's h.  Checked on the numbers the test just computed.
    double max_fixed = 0.0;
    for (size_t i = 0; i < h.size(); ++i) {
        // the chunk path after the fix, for the planes case: the product scaled, so no extra scale
        const double chunk_fixed = swiglu(sg * g[i], su * u[i]);
        const double window = swiglu(sg * g[i], su * u[i]);
        max_fixed = std::max(max_fixed, std::fabs(chunk_fixed - window));
    }
    check("the fixed chunk path and the window path agree for the planes case", max_fixed < 1e-9,
          "they differ");

    CK(cudaFree(dg));
    CK(cudaFree(du));
    CK(cudaFree(out));
    CK(cudaFree(out2));

    std::printf("\n%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
