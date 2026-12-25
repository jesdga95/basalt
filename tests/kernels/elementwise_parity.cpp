// tests/kernels/elementwise_parity.cpp - test for the layer glue.
//
// The ops are small; the CONVENTIONS in them are not, and each one is a place where a plausible reading
// gives a plausible number:
//
//   1. `softplus` HAS A LARGE-x BRANCH.  `log1p(exp(x))` overflows f32 at x > 88 and loses relative precision
//      well before that; `ggml_compute_softplus_f32` returns `x` above 20.  A rival without the branch is
//      asserted observable, because a gate that saturates to +inf makes `exp(gate)` inf and the whole
//      recurrence NaN - which reads as a state bug and not as a missing branch.
//   2. `ssm_a` IS NEGATIVE.  `gate = softplus(...) * ssm_a`, so `exp(gate) < 1` and the state DECAYS.  A
//      fixture with a positive `ssm_a` would still produce finite output and the recurrence would blow up
//      instead of decaying, so the sign is checked as a property and not assumed.
//   3. `silu` IS COMPUTED IN DOUBLE then cast, because the Python reference's numpy does.  f32 `expf` differs in the
//      last bits, and the test measures that rather than asserting it away.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

int test_copy_peer_parity_and_bench(bool bench) {
    constexpr int kStreams = 3;
    constexpr int kEmbd = 5120;
    const int row_cases[] = {16, 352};

    int prev_dev = 0;
    check(cudaGetDevice(&prev_dev), "copy_peer get device");
    int ndev = 0;
    check(cudaGetDeviceCount(&ndev), "copy_peer device count");

    int src_dev = prev_dev;
    int dst_dev = prev_dev;
    bool peer_active = false;
    for (int a = 0; a < ndev && !peer_active; ++a) {
        for (int b = 0; b < ndev && !peer_active; ++b) {
            if (a == b) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can) {
                if (cudaSetDevice(a) == cudaSuccess) {
                    const cudaError_t pe = cudaDeviceEnablePeerAccess(b, 0);
                    if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) {
                        if (pe == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
                        src_dev = a;
                        dst_dev = b;
                        peer_active = true;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
    }

    check(cudaSetDevice(src_dev), "copy_peer set src_dev");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "copy_peer stream");

    int wrong = 0;
    for (int rows : row_cases) {
        const int64_t n = (int64_t) rows * kStreams * kEmbd;
        const size_t bytes = (size_t) n * sizeof(float);
        std::vector<float> h_src((size_t) n), h_got((size_t) n);
        for (size_t i = 0; i < (size_t) n; ++i) {
            const uint32_t bits = (uint32_t) (i * 2654435761u ^ (uint32_t) rows * 97u);
            h_src[i] = (float) ((int32_t) (bits & 0xffffu) - 32768) * 0.0078125f;
        }

        float* d_src = nullptr;
        float* d_dst = nullptr;
        check(cudaSetDevice(src_dev), "copy_peer set src");
        check(cudaMalloc(&d_src, bytes), "copy_peer malloc src");
        check(cudaMemcpy(d_src, h_src.data(), bytes, cudaMemcpyHostToDevice), "copy_peer h2d src");
        check(cudaStreamSynchronize(nullptr), "copy_peer sync src h2d");

        check(cudaSetDevice(dst_dev), "copy_peer set dst");
        check(cudaMalloc(&d_dst, bytes), "copy_peer malloc dst");
        check(cudaMemset(d_dst, 0x5a, bytes), "copy_peer memset dst");
        check(cudaStreamSynchronize(nullptr), "copy_peer sync dst memset");

        check(cudaSetDevice(src_dev), "copy_peer set src launch");
        basalt::kernels::copy_peer(d_dst, d_src, n, (void*) stream);
        check(cudaStreamSynchronize(stream), "copy_peer sync");

        check(cudaSetDevice(dst_dev), "copy_peer set dst d2h");
        check(cudaMemcpy(h_got.data(), d_dst, bytes, cudaMemcpyDeviceToHost), "copy_peer d2h dst");
        if (std::memcmp(h_got.data(), h_src.data(), bytes) != 0) ++wrong;

        if (bench) {
            check(cudaSetDevice(src_dev), "copy_peer set src bench");
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            check(cudaEventCreate(&e0), "copy_peer e0");
            check(cudaEventCreate(&e1), "copy_peer e1");
            for (int w = 0; w < 20; ++w) basalt::kernels::copy_peer(d_dst, d_src, n, (void*) stream);
            const int reps = 200;
            check(cudaEventRecord(e0, stream), "copy_peer rec0");
            for (int r = 0; r < reps; ++r) basalt::kernels::copy_peer(d_dst, d_src, n, (void*) stream);
            check(cudaEventRecord(e1, stream), "copy_peer rec1");
            check(cudaEventSynchronize(e1), "copy_peer bench sync");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, e0, e1), "copy_peer elapsed");
            const double us = 1e3 * (double) ms / (double) reps;
            const double gbps = (double) bytes / (us * 1e3);
            std::printf("  copy_peer %dx%dx%d (%s %d->%d): %.2f us/call (%.1f GB/s)\n",
                        rows, kStreams, kEmbd, peer_active ? "peer" : "device", src_dev, dst_dev, us, gbps);
            check(cudaEventDestroy(e0), "copy_peer destroy e0");
            check(cudaEventDestroy(e1), "copy_peer destroy e1");
        }

        check(cudaSetDevice(dst_dev), "copy_peer free dst dev");
        check(cudaFree(d_dst), "copy_peer free dst");
        check(cudaSetDevice(src_dev), "copy_peer free src dev");
        check(cudaFree(d_src), "copy_peer free src");
    }

    check(cudaSetDevice(src_dev), "copy_peer destroy stream dev");
    check(cudaStreamDestroy(stream), "copy_peer destroy stream");
    check(cudaSetDevice(prev_dev), "copy_peer restore dev");
    std::printf("  %-44s %s (%d wrong)\n", "copy_peer parity",
                wrong ? "*** FAIL ***" : "bitwise", wrong);
    return wrong ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else if (std::string(argv[i]) == "--bench") bench = true;
        else { std::fprintf(stderr, "usage: elementwise_parity [--selftest] [--bench]\n"); return 2; }
    }
    int bad = 0;
    const int64_t H_V = 48;

    // ---- 1. gdn_gate, with the reference's own softplus
    {
        const int n = (int) H_V;
        std::mt19937 rng(11);
        std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> alpha(n), dt(n), a(n), want(n);
        for (int i = 0; i < n; ++i) {
            // A MIXTURE THAT ACTUALLY CROSSES THE BRANCH.  The first version drew alpha from a normal with
            // sigma 3, so the largest value was about 9 and `softplus` never took its `x > 20` path - the
            // "branch is observable" check then reported **0.00% apart, 0 non-finite**, which is the fixture
            // saying it cannot see the thing it was written to see.  Every third head is now large.
            const bool large = (i % 3) == 0;
            // Up to ~120, so the fixture spans WELL PAST f32's `exp` overflow at 88.  A fixture that stopped
            // at 88 would show the branch as unobservable and would be right: `log1pf(expf(x))` equals `x` to
            // f32 precision for the whole range 20..88, so ggml's threshold of 20 is CONSERVATIVE and the
            // behaviour only actually changes where `expf` overflows.
            alpha[i] = large ? (22.0f + 6.0f * (float) (i % 17)) : g(rng) * 3.0f;
            dt[i] = g(rng) * 0.5f;
            // NEGATIVE, as the artifact's `ssm_a = -exp(A_log)` is.  Checked below as a property.
            a[i] = -(std::fabs(g(rng)) + 0.1f);
            const double x = (double) alpha[i] + (double) dt[i];
            const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
            want[(size_t) i] = (float) (sp * (double) a[i]);
        }
        // the fixture must EXERCISE the branch, or check 1 below measures nothing
        {
            int over = 0, past_overflow = 0;
            for (int i = 0; i < n; ++i) {
                const float x = alpha[(size_t) i] + dt[(size_t) i];
                if (x > 20.0f) ++over;
                if (x > 88.0f) ++past_overflow;
            }
            std::printf("  %-44s %s (%d above 20, %d above 88)\n", "the fixture crosses the branch",
                        over ? "yes" : "*** NO ***", over, past_overflow);
            if (!over) ++bad;
        }
        // the sign property, asserted rather than assumed
        int positive = 0;
        for (int i = 0; i < n; ++i) if (a[(size_t) i] >= 0.0f) ++positive;
        std::printf("  %-44s %s (%d of %d non-negative)\n", "the fixture's ssm_a is negative",
                    positive ? "*** NO ***" : "yes", positive, n);
        if (positive) ++bad;

        float *d_a = nullptr, *d_dt = nullptr, *d_sa = nullptr, *d_g = nullptr;
        check(cudaMalloc(&d_a, n * 4), "a");
        check(cudaMalloc(&d_dt, n * 4), "dt");
        check(cudaMalloc(&d_sa, n * 4), "sa");
        check(cudaMalloc(&d_g, n * 4), "g");
        check(cudaMemcpy(d_a, alpha.data(), n * 4, cudaMemcpyHostToDevice), "ca");
        check(cudaMemcpy(d_dt, dt.data(), n * 4, cudaMemcpyHostToDevice), "cd");
        check(cudaMemcpy(d_sa, a.data(), n * 4, cudaMemcpyHostToDevice), "cs");
        basalt::kernels::gdn_gate(d_a, d_dt, d_sa, d_g, 1, H_V, nullptr);
        std::vector<float> got((size_t) n);
        check(cudaMemcpy(got.data(), d_g, n * 4, cudaMemcpyDeviceToHost), "cg");

        const double rel = rel_l1(want, got);
        std::printf("  %-44s rel %.3e\n", "gdn_gate vs the reference", rel);
        // double softplus and double multiply on both sides, then one cast
        if (!(rel <= 1e-6)) { std::printf("    *** over 1e-6 ***\n"); ++bad; }

        // TRAP: no large-x branch.  `log1p(exp(x))` in f32, with no `x > 20` path.
        //
        // AND THE MEASUREMENT SAYS WHERE THE BRANCH ACTUALLY MATTERS.  The first version of this fixture
        // spanned 20..88 and reported **0 heads differ**: `log1pf(expf(x))` agrees with `x` to f32 precision
        // over that whole range, so ggml's threshold of 20 is CONSERVATIVE - the branch changes the answer only
        // where `expf` OVERFLOWS, at about 88.  The check reports the smallest x at which the two readings
        // part company, so the number is in the output rather than in this comment.
        {
            int wrong = 0, differing = 0;
            float first_differ = -1.0f;
            std::vector<float> rival((size_t) n);
            for (int i = 0; i < n; ++i) {
                const float x = alpha[(size_t) i] + dt[(size_t) i];
                const float sp = std::log1p(std::exp(x));       // no branch, f32
                rival[(size_t) i] = sp * a[(size_t) i];
                if (!std::isfinite(sp)) ++wrong;
                const float branched = x > 20.0f ? x : std::log1pf(std::exp(x));
                if (sp != branched) {
                    ++differing;
                    if (first_differ < 0.0f || x < first_differ) first_differ = x;
                }
            }
            const double r = rel_l1(want, rival);
            const bool visible = r > 0.05 || wrong > 0;
            std::printf("  %-44s %s (%.2f%% apart, %d non-finite, %d heads differ, first at x = %.1f)\n",
                        "the softplus large-x branch is observable", visible ? "yes" : "*** NO ***",
                        r * 100, wrong, differing, (double) first_differ);
            if (!visible) ++bad;
        }
        // PROPERTY: exp(gate) < 1 for every element, which is what makes the state decay
        {
            int over = 0;
            for (float v : got) if (!(std::exp(v) < 1.0f)) ++over;
            std::printf("  %-44s %s (%d of %d not < 1)\n", "exp(gate) < 1 for every head",
                        over ? "*** NO ***" : "yes", over, n);
            if (over) ++bad;
        }
        cudaFree(d_a); cudaFree(d_dt); cudaFree(d_sa); cudaFree(d_g);
    }

    // ---- 2. silu, in double then cast
    {
        const int n = 4096;
        std::mt19937 rng(22);
        std::normal_distribution<float> g(0.0f, 3.0f);
        std::vector<float> x((size_t) n), want((size_t) n);
        for (int i = 0; i < n; ++i) {
            x[(size_t) i] = g(rng);
            const double v = (double) x[(size_t) i];
            want[(size_t) i] = (float) (v / (1.0 + std::exp(-v)));
        }
        float* d_x = nullptr;
        check(cudaMalloc(&d_x, n * 4), "sx");
        check(cudaMemcpy(d_x, x.data(), n * 4, cudaMemcpyHostToDevice), "csx");
        basalt::kernels::silu_inplace(d_x, n, nullptr);
        std::vector<float> got((size_t) n);
        check(cudaMemcpy(got.data(), d_x, n * 4, cudaMemcpyDeviceToHost), "csg");
        const double rel = rel_l1(want, got);
        std::printf("\n  %-44s rel %.3e\n", "silu (double) vs the reference", rel);
        if (!(rel <= 1e-7)) { std::printf("    *** over 1e-7 ***\n"); ++bad; }
        cudaFree(d_x);
    }

    // ---- 3. scale and the f32->f16 bridge
    {
        const int n = 1024;
        std::vector<float> x((size_t) n), want((size_t) n);
        for (int i = 0; i < n; ++i) x[(size_t) i] = (float) (i - n / 2) * 0.013f;
        const float s = 1.0f / std::sqrt(128.0f);
        for (int i = 0; i < n; ++i) want[(size_t) i] = x[(size_t) i] * s;

        float* d_x = nullptr;
        uint16_t* d_h = nullptr;
        check(cudaMalloc(&d_x, n * 4), "ex");
        check(cudaMalloc(&d_h, n * 2), "eh");
        check(cudaMemcpy(d_x, x.data(), n * 4, cudaMemcpyHostToDevice), "cex");
        basalt::kernels::scale_inplace(d_x, n, s, nullptr);
        std::vector<float> got((size_t) n);
        check(cudaMemcpy(got.data(), d_x, n * 4, cudaMemcpyDeviceToHost), "ceg");
        int diff = 0;
        for (int i = 0; i < n; ++i) if (got[(size_t) i] != want[(size_t) i]) ++diff;
        std::printf("  %-44s %d of %d differ\n", "scale_inplace is exact", diff, n);
        if (diff) ++bad;

        basalt::kernels::f32_to_f16_bulk(d_x, d_h, n, nullptr);
        std::vector<uint16_t> h((size_t) n);
        check(cudaMemcpy(h.data(), d_h, n * 2, cudaMemcpyDeviceToHost), "ceh");
        int hbad = 0;
        for (int i = 0; i < n; ++i)
            if (h[(size_t) i] != basalt::kernels::f16_from_f32(got[(size_t) i])) ++hbad;
        std::printf("  %-44s %d of %d differ\n", "f32_to_f16_bulk uses the shared conversion", hbad, n);
        if (hbad) ++bad;
        cudaFree(d_x); cudaFree(d_h);
    }

    // ---- 4. rms_norm_weighted, and the TWO RIVAL READINGS it exists to be told apart from.
    //
    // This kernel's whole reason for being a separate entry point from `gdn_l2_norm` is that the two differ by
    // one `/ cols`, and that a swap produces a well-scaled, plausible tensor.  So the test computes BOTH wrong
    // readings and requires each to differ from the right one by more than the tolerance before it judges the
    // kernel - the same discipline the shared-expert test uses for silu-on-gate.
    {
        const int64_t rows = 24, cols = 256;          // the real `attn_q`-norm shape
        const float eps = 1e-6f;
        std::vector<float> x((size_t) (rows * cols));
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) std::sin((double) i * 0.017) * 1.7f + 0.4f;
        std::vector<float> w((size_t) cols);
        for (int64_t c = 0; c < cols; ++c) w[(size_t) c] = 0.5f + 0.002f * (float) (c % 97);

        // the oracle: f64, mean, times w
        auto ref = [&](bool use_sum, bool use_w) {
            std::vector<double> y((size_t) (rows * cols));
            for (int64_t r = 0; r < rows; ++r) {
                double ss = 0;
                for (int64_t c = 0; c < cols; ++c) {
                    const double v = x[(size_t) (r * cols + c)];
                    ss += v * v;
                }
                const double den = std::sqrt((use_sum ? ss : ss / (double) cols) + (double) eps);
                for (int64_t c = 0; c < cols; ++c) {
                    const double v = x[(size_t) (r * cols + c)];
                    y[(size_t) (r * cols + c)] = (v / den) * (use_w ? (double) w[(size_t) c] : 1.0);
                }
            }
            std::vector<float> out((size_t) (rows * cols));
            for (size_t i = 0; i < out.size(); ++i) out[i] = (float) y[i];
            return out;
        };
        const std::vector<float> want = ref(false, true);
        const std::vector<float> rival_sum = ref(true, false);    // what gdn_l2_norm computes
        const std::vector<float> rival_now = ref(false, false);   // the (1+w)-vs-w / no-weight confusion

        auto rel = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double d = 0, m = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                d += std::fabs((double) a[i] - (double) b[i]);
                m += std::fabs((double) a[i]);
            }
            return d / (m > 1e-30 ? m : 1e-30);
        };
        const double r_sum = rel(want, rival_sum), r_now = rel(want, rival_now);
        std::printf("  %-44s %.2f%% apart\n", "sum-vs-mean is observable", r_sum * 100);
        std::printf("  %-44s %.2f%% apart\n", "with-w-vs-without-w is observable", r_now * 100);
        // `sqrt(cols)` = 16 for the first and the weight's own spread for the second; a fixture that cannot
        // separate them is not testing the kernel that was written.
        if (!(r_sum > 0.5)) { std::printf("  *** the sum reading is NOT observable ***\n"); ++bad; }
        if (!(r_now > 0.5)) { std::printf("  *** the no-weight reading is NOT observable ***\n"); ++bad; }

        float* d_x = nullptr;
        float* d_w = nullptr;
        check(cudaMalloc(&d_x, x.size() * 4), "m rmsx");
        check(cudaMalloc(&d_w, w.size() * 4), "m rmsw");
        check(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "c rmsx");
        check(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "c rmsw");
        basalt::kernels::rms_norm_weighted(d_x, d_w, rows, cols, eps, nullptr);
        std::vector<float> got((size_t) (rows * cols));
        check(cudaMemcpy(got.data(), d_x, got.size() * 4, cudaMemcpyDeviceToHost), "c rmsg");

        const double r_got = rel(want, got);
        double worst = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double m = std::fabs((double) want[i]);
            const double e = std::fabs((double) got[i] - (double) want[i]) / (m > 1e-30 ? m : 1e-30);
            if (e > worst) worst = e;
        }
        int nonfinite = 0;
        for (float v : got) if (!std::isfinite(v)) ++nonfinite;
        std::printf("  %-44s rel %.3e  worst %.3e  nonfinite %d\n", "rms_norm_weighted vs f64 oracle", r_got,
                    worst, nonfinite);
        if (nonfinite) ++bad;
        // The kernel accumulates in f32 over 256 terms; 1e-6 is loose enough for that and far tighter than the
        // 16x the rival readings are off by.
        if (!(r_got < 1e-6)) { std::printf("  *** rms_norm_weighted is WRONG ***\n"); ++bad; }
        // and a null `w` must be legal, because the Python reference allows it.
        //
        // THE INPUT HAS TO BE RE-UPLOADED FIRST.  The kernel is IN PLACE, so `d_x` currently holds the
        // NORMALISED tensor from the call above; running it again normalises a second time and every element
        // differs.  That is exactly what the first version of this check reported - "6144 of 6144 differ" -
        // and it is a fixture bug rather than a kernel bug: the oracle reads the ORIGINAL `x`, so the two
        // sides were never looking at the same input.
        const std::vector<float> want_null = ref(false, false);
        check(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "c rmsx2");
        basalt::kernels::rms_norm_weighted(d_x, nullptr, rows, cols, eps, nullptr);
        check(cudaMemcpy(got.data(), d_x, got.size() * 4, cudaMemcpyDeviceToHost), "c rmsn");
        int null_bad = 0;
        for (size_t i = 0; i < got.size(); ++i)
            if (std::fabs((double) got[i] - (double) want_null[i]) > 1e-6) ++null_bad;
        std::printf("  %-44s %d of %zu differ\n", "a null weight is legal", null_bad, got.size());
        if (null_bad) ++bad;
        cudaFree(d_x);
        cudaFree(d_w);
    }

    // Packed embedding rows: every code width, scale-group size, optional offset,
    // row boundary and partial CUDA block. Compare bits with a scalar CPU decoder.
    // Volatile materializes the multiply so this oracle cannot silently use FMA.
    {
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "embedding stream");
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> values(-2.0f, 2.0f);
        int mismatches = 0, guards = 0, fma_diff = 0, cases = 0;
        for (const int bits : {2, 4, 8}) {
            const int bias = bits == 2 ? -1 : bits == 4 ? -7 : -16;
            const int per_byte = 8 / bits;
            const unsigned mask = (1u << bits) - 1u;
            for (const int group : {16, 32, 64}) {
                for (const int n : {320, 2560}) {
                    const int row_bytes = n / per_byte, row_groups = n / group;
                    std::vector<uint8_t> codes((size_t) 3 * row_bytes, 0);
                    std::vector<float> scales((size_t) 3 * row_groups), offsets(scales.size());
                    std::vector<int> unpacked((size_t) 3 * n);
                    for (size_t i = 0; i < unpacked.size(); ++i) {
                        const unsigned code = (unsigned) (i * 13 + i / n * 7) & mask;
                        unpacked[i] = (int) code;
                        codes[i / per_byte] |= (uint8_t) (code << ((i % per_byte) * bits));
                    }
                    for (size_t i = 0; i < scales.size(); ++i) {
                        scales[i] = values(rng);
                        offsets[i] = values(rng);
                    }
                    scales[0] = -0.0f;
                    offsets[0] = 0.0f;
                    uint8_t* dc = nullptr;
                    float *ds = nullptr, *dof = nullptr, *out = nullptr;
                    check(cudaMalloc(&dc, codes.size()), "embedding codes");
                    check(cudaMalloc(&ds, scales.size() * sizeof(float)), "embedding scales");
                    check(cudaMalloc(&dof, offsets.size() * sizeof(float)), "embedding offsets");
                    check(cudaMalloc(&out, ((size_t) n + 2) * sizeof(float)), "embedding output");
                    check(cudaMemcpyAsync(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice, stream), "embedding codes upload");
                    check(cudaMemcpyAsync(ds, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "embedding scales upload");
                    check(cudaMemcpyAsync(dof, offsets.data(), offsets.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "embedding offsets upload");
                    check(cudaStreamSynchronize(stream), "embedding upload sync");

                    for (const bool with_offset : {false, true}) {
                        for (int row = 0; row < 3; ++row) {
                            std::vector<float> want((size_t) n), got((size_t) n + 2, -12345.0f);
                            for (int i = 0; i < n; ++i) {
                                const size_t gi = (size_t) row * row_groups + i / group;
                                const float code = (float) (unpacked[(size_t) row * n + i] + bias);
                                volatile float product = code * scales[gi];
                                const float offset = with_offset ? offsets[gi] : 0.0f;
                                want[(size_t) i] = product + offset;
                                const float fused = std::fma(code, scales[gi], offset);
                                if (std::memcmp(&fused, &want[(size_t) i], sizeof(float)) != 0) ++fma_diff;
                            }
                            check(cudaMemcpyAsync(out, got.data(), got.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "embedding output guards");
                            basalt::kernels::embedding_gather(dc + (size_t) row * row_bytes,
                                ds + (size_t) row * row_groups,
                                with_offset ? dof + (size_t) row * row_groups : nullptr,
                                n, bits, bias, group, out + 1, stream);
                            check(cudaMemcpyAsync(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "embedding result");
                            check(cudaStreamSynchronize(stream), "embedding sync");
                            for (int i = 0; i < n; ++i) {
                                if (std::memcmp(&want[(size_t) i], &got[(size_t) i + 1], sizeof(float)) != 0) ++mismatches;
                            }
                            if (got.front() != -12345.0f || got.back() != -12345.0f) ++guards;
                            ++cases;

                            // Capturing the gather proves that it has no hidden synchronization.
                            // A following scale also checks that it uses the caller's stream.
                            if (row == 1) {
                                cudaGraph_t graph;
                                cudaGraphExec_t exec;
                                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "embedding capture");
                                basalt::kernels::embedding_gather(dc + (size_t) row * row_bytes,
                                    ds + (size_t) row * row_groups,
                                    with_offset ? dof + (size_t) row * row_groups : nullptr,
                                    n, bits, bias, group, out + 1, stream);
                                basalt::kernels::scale_inplace(out + 1, n, 2.0f, stream);
                                check(cudaStreamEndCapture(stream, &graph), "embedding capture end");
                                check(cudaGraphInstantiate(&exec, graph, 0), "embedding instantiate");
                                check(cudaGraphLaunch(exec, stream), "embedding replay");
                                check(cudaMemcpyAsync(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "embedding graph result");
                                check(cudaStreamSynchronize(stream), "embedding graph sync");
                                for (int i = 0; i < n; ++i) {
                                    const float expected = want[(size_t) i] * 2.0f;
                                    if (std::memcmp(&expected, &got[(size_t) i + 1], sizeof(float)) != 0) ++mismatches;
                                }
                                if (got.front() != -12345.0f || got.back() != -12345.0f) ++guards;
                                check(cudaGraphExecDestroy(exec), "embedding exec destroy");
                                check(cudaGraphDestroy(graph), "embedding graph destroy");
                            }
                        }
                    }
                    cudaFree(dc); cudaFree(ds); cudaFree(dof); cudaFree(out);
                }
            }
        }
        check(cudaStreamDestroy(stream), "embedding stream destroy");
        std::printf("  embedding gather: %d row cases, %d bit mismatches, %d guard failures, %d FMA differences\n",
                    cases, mismatches, guards, fma_diff);
        if (mismatches || guards || fma_diff == 0) ++bad;
    }

    // ---- THE f32 -> bf16 CONVERSIONS KEEP A NaN A NaN.  `f32_to_bf16_bulk` (the header's `bf16_from_f32`
    // on the device) and the prompt path's dequantizer (its own `f2bf`) against ggml_compute_fp32_to_bf16's rule;
    // before the fix 0x7FFFFFFF came back as -0 and 0x7F800001 as +inf.  `bf16_bits_test` covers every f32 on
    // the host; this is the same header compiled by nvcc, plus the second copy in dequant_bf16.cu.
    {
        auto ggml_bf16 = [](uint32_t u) -> uint16_t {
            if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64);
            return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
        };
        std::vector<uint32_t> bits = {0x7FFFFFFFu, 0xFFFFFFFFu, 0x7F800001u, 0xFF800001u, 0x7FC00000u, 0x7FBFFFFFu,
                                      0x7F800000u, 0xFF800000u, 0x7F7FFFFFu, 0x00000000u, 0x80000000u, 0x3F808000u,
                                      0x3F818000u, 0x00008000u, 0x7F7F8000u};
        std::mt19937 rng(13);
        while (bits.size() < 4096) bits.push_back((uint32_t) rng());
        const size_t n = bits.size();
        float* dx = nullptr;
        uint16_t* dy = nullptr;
        check(cudaMalloc(&dx, n * 4), "bf16 x");
        check(cudaMalloc(&dy, n * 2), "bf16 y");
        check(cudaMemcpy(dx, bits.data(), n * 4, cudaMemcpyHostToDevice), "bf16 cx");
        basalt::kernels::f32_to_bf16_bulk(dx, dy, (int64_t) n, nullptr);
        std::vector<uint16_t> got(n);
        check(cudaMemcpy(got.data(), dy, n * 2, cudaMemcpyDeviceToHost), "bf16 cy");
        int wrong = 0;
        for (size_t i = 0; i < n; ++i) wrong += got[i] != ggml_bf16(bits[i]);

        // A Q8_0 block (type 8) whose fp16 scale is a NaN: every dequantized value is NaN * q, a NaN, and it must
        // still be one in BF16.  A second block with an ordinary scale checks the finite path did not move.
        std::vector<uint8_t> blk(2 * 34, 0);
        blk[0] = 0x00; blk[1] = 0x7E;                        // fp16 quiet NaN
        blk[34] = 0x00; blk[35] = 0x3C;                      // fp16 1.0
        for (int j = 0; j < 32; ++j) {
            blk[(size_t) (2 + j)] = (uint8_t) (int8_t) (j - 16);
            blk[(size_t) (36 + j)] = (uint8_t) (int8_t) (3 * j - 50);
        }
        uint8_t* db = nullptr;
        uint16_t* dq = nullptr;
        check(cudaMalloc(&db, blk.size()), "q8 blk");
        check(cudaMalloc(&dq, 64 * 2), "q8 out");
        check(cudaMemcpy(db, blk.data(), blk.size(), cudaMemcpyHostToDevice), "q8 cblk");
        basalt::kernels::dequant_bf16(8, db, 0, 2, 32, dq, nullptr);
        check(cudaDeviceSynchronize(), "dequant_bf16");
        std::vector<uint16_t> q(64);
        check(cudaMemcpy(q.data(), dq, 64 * 2, cudaMemcpyDeviceToHost), "q8 cout");
        int dq_wrong = 0;
        for (int j = 0; j < 32; ++j) {
            if (!((q[(size_t) j] & 0x7FFFu) > 0x7F80u)) ++dq_wrong;           // row 0: NaN scale -> NaN
            const float v = (float) (3 * j - 50);                                // row 1: d = 1.0 -> the integer
            uint32_t vb;
            std::memcpy(&vb, &v, 4);
            if (q[(size_t) (32 + j)] != ggml_bf16(vb)) ++dq_wrong;
        }
        std::printf("  f32 -> bf16 (NaN kept): bulk %d of %zu differ from ggml, dequant_bf16 %d of 64 wrong\n",
                    wrong, n, dq_wrong);
        if (wrong || dq_wrong) ++bad;
        cudaFree(dx); cudaFree(dy); cudaFree(db); cudaFree(dq);
    }

    // ---- the window's inputs out of mapped pinned host memory: three arrays in one launch against three launches, at
    // the verify window's sizes (tokens T, steps T x 4, positions 8 x (24 + 2 + 4)), and one array empty
    {
        const int MT = 8, NPOS = MT * (24 + 2 + 4);
        int32_t *h0 = nullptr, *h1 = nullptr, *h2 = nullptr, *m0 = nullptr, *m1 = nullptr, *m2 = nullptr;
        check(cudaHostAlloc((void**) &h0, MT * 4, cudaHostAllocMapped), "h0");
        check(cudaHostAlloc((void**) &h1, MT * 4 * 4, cudaHostAllocMapped), "h1");
        check(cudaHostAlloc((void**) &h2, NPOS * 4, cudaHostAllocMapped), "h2");
        check(cudaHostGetDevicePointer((void**) &m0, h0, 0), "m0");
        check(cudaHostGetDevicePointer((void**) &m1, h1, 0), "m1");
        check(cudaHostGetDevicePointer((void**) &m2, h2, 0), "m2");
        std::mt19937 rng(23);
        for (int i = 0; i < MT; ++i) h0[i] = (int32_t) rng();
        for (int i = 0; i < MT * 4; ++i) h1[i] = (int32_t) rng();
        for (int i = 0; i < NPOS; ++i) h2[i] = (int32_t) rng();
        int32_t* d = nullptr;
        check(cudaMalloc(&d, 2 * (MT + MT * 4 + NPOS) * 4), "d");
        int32_t *a0 = d, *a1 = a0 + MT, *a2 = a1 + MT * 4, *b0 = a2 + NPOS, *b1 = b0 + MT, *b2 = b1 + MT * 4;
        cudaStream_t st = nullptr;
        check(cudaStreamCreate(&st), "stream");
        int wrong = 0;
        for (int t = 0; t <= MT; ++t) {   // t = 0: the token array empty
            check(cudaMemsetAsync(d, 0x5a, 2 * (MT + MT * 4 + NPOS) * 4, st), "clear");
            basalt::kernels::copy_i32_from_mapped(a0, m0, t, st);
            basalt::kernels::copy_i32_from_mapped(a1, m1, (int64_t) t * 4, st);
            basalt::kernels::copy_i32_from_mapped(a2, m2, NPOS, st);
            basalt::kernels::copy_i32x3_from_mapped(b0, m0, t, b1, m1, (int64_t) t * 4, b2, m2, NPOS, st);
            check(cudaStreamSynchronize(st), "copies");
            std::vector<int32_t> got((size_t) 2 * (MT + MT * 4 + NPOS));
            check(cudaMemcpy(got.data(), d, got.size() * 4, cudaMemcpyDeviceToHost), "down");
            const int32_t* ga = got.data();
            const int32_t* gb = ga + MT + MT * 4 + NPOS;
            for (int i = 0; i < MT + MT * 4 + NPOS; ++i) {
                const bool live = i < MT ? i < t : i < MT + MT * 4 ? i - MT < t * 4 : true;
                const int32_t want = i < MT ? h0[i] : i < MT + MT * 4 ? h1[i - MT] : h2[i - MT - MT * 4];
                if (ga[i] != gb[i] || (live && gb[i] != want)) ++wrong;
            }
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float ms3 = 0, ms1 = 0;
        const int reps = 200;
        cudaEventRecord(e0, st);
        for (int r = 0; r < reps; ++r) {
            basalt::kernels::copy_i32_from_mapped(a0, m0, 3, st);
            basalt::kernels::copy_i32_from_mapped(a1, m1, 12, st);
            basalt::kernels::copy_i32_from_mapped(a2, m2, NPOS, st);
        }
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms3, e0, e1);
        cudaEventRecord(e0, st);
        for (int r = 0; r < reps; ++r) basalt::kernels::copy_i32x3_from_mapped(b0, m0, 3, b1, m1, 12, b2, m2, NPOS, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms1, e0, e1);
        std::printf("  %-44s %s (%d wrong); T 3: three launches %.1f us, one %.1f us\n", "window inputs, one mapped copy",
                    wrong ? "*** FAIL ***" : "bitwise", wrong, 1e3 * ms3 / reps, 1e3 * ms1 / reps);
        if (wrong) ++bad;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(st);
        cudaFree(d);
        cudaFreeHost(h0); cudaFreeHost(h1); cudaFreeHost(h2);
    }

    // copy_2d_to_mapped: strided destinations (mapped portable host + device memory),
    // bitwise-exact data plus sentinel checks that nothing outside the written rows was touched.
    {
        struct Shape { int64_t cols, ld, rows, off; };
        const Shape shapes[] = {
            {2048, 5 * 2048, 9, 2 * 2048}, {2048, 5 * 2048, 9, 0}, {2048, 5 * 2048, 1, 4 * 2048},
            {16, 32, 7, 0}, {16, 32, 7, 4}, {16, 32, 7, 12}, {4, 12, 5, 4},
            {2048, 5 * 2048, 0, 2 * 2048}, {0, 32, 7, 0},
        };
        const char* const names[] = {"2048x9 ld10240 off4096 (slot 2)", "2048x9 ld10240 off0 (slot 0)",
                                     "2048x1 ld10240 off8192 (slot 4)", "16x7 ld32", "16x7 ld32 dst+4",
                                     "16x7 ld32 dst+12", "4x5 ld12 dst+4", "rows = 0 (no-op)", "cols = 0 (no-op)"};
        const int64_t cap = 96 * 1024;  // > max extent (rows-1)*ld + off + cols = 86016
        const uint32_t sent = 0x5a5a5a5au;
        std::vector<float> h_src((size_t) cap);
        std::vector<float> back((size_t) cap);
        uint32_t rs = 0x1234567u;
        for (int64_t i = 0; i < cap; ++i) {
            rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
            std::memcpy(&h_src[(size_t) i], &rs, sizeof(float));
            if (i % 977 == 0) h_src[(size_t) i] = -0.0f;  // exact bits must survive the copy
        }
        float* d_src = nullptr;
        check(cudaMalloc((void**) &d_src, (size_t) cap * sizeof(float)), "cudaMalloc src (copy_2d_to_mapped)");
        check(cudaMemcpy(d_src, h_src.data(), (size_t) cap * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy src");
        int wrong = 0;
        cudaStream_t stc;
        check(cudaStreamCreate(&stc), "cudaStreamCreate (copy_2d_to_mapped)");
        for (int kind = 0; kind < 2; ++kind) {
            const bool mapped = (kind == 0);
            float* dst = nullptr;
            float* dptr = nullptr;
            if (mapped) {
                check(cudaHostAlloc((void**) &dst, (size_t) cap * sizeof(float),
                                    cudaHostAllocMapped | cudaHostAllocPortable),
                      "cudaHostAlloc mapped");
                check(cudaHostGetDevicePointer((void**) &dptr, dst, 0), "cudaHostGetDevicePointer");
            } else {
                check(cudaMalloc((void**) &dst, (size_t) cap * sizeof(float)), "cudaMalloc dst (copy_2d_to_mapped)");
                dptr = dst;
            }
            for (int si = 0; si < 9; ++si) {
                const Shape& s = shapes[si];
                check(cudaMemsetAsync(dptr, 0x5a, (size_t) cap * sizeof(float), stc), "cudaMemsetAsync dst");
                basalt::kernels::copy_2d_to_mapped(dptr + s.off, s.ld, d_src, s.cols, s.rows, (void*) stc);
                check(cudaGetLastError(), "copy_2d_to_mapped launch");
                check(cudaStreamSynchronize(stc), "cudaStreamSynchronize (copy_2d_to_mapped)");
                const float* got = dst;
                if (!mapped) {
                    check(cudaMemcpy(back.data(), dst, (size_t) cap * sizeof(float), cudaMemcpyDeviceToHost),
                          "cudaMemcpy dst");
                    got = back.data();
                }
                const uint32_t* gb = reinterpret_cast<const uint32_t*>(got);
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(h_src.data());
                int w = 0;
                for (int64_t r = 0; r < s.rows; ++r)
                    for (int64_t c = 0; c < s.cols; ++c)
                        if (gb[r * s.ld + s.off + c] != sb[r * s.cols + c]) ++w;
                for (int64_t i = 0; i < cap; ++i) {
                    bool in = false;
                    for (int64_t r = 0; r < s.rows; ++r) {
                        const int64_t b = r * s.ld + s.off;
                        if (i >= b && i < b + s.cols) { in = true; break; }
                    }
                    if (!in && gb[i] != sent) ++w;
                }
                if (w) { ++wrong; std::printf("  %-44s %d wrong\n", names[si], w); }
            }
            if (mapped) check(cudaFreeHost(dst), "cudaFreeHost (copy_2d_to_mapped)");
            else check(cudaFree(dst), "cudaFree (copy_2d_to_mapped)");
        }
        // Microbench: copy_2d_to_mapped vs cudaMemcpy2DAsync at DFlash2 tap shapes (solo 2048x8, batch 2048x64, ld=10240),
        // including CUDA graph replay on both device and mapped portable host destinations.
        {
            const int64_t cols = 2048, ld = 5 * 2048, off = 2 * 2048;
            const int64_t bench_rows[2] = {8, 64};
            const size_t dst_bytes = (size_t) bench_rows[1] * (size_t) ld * sizeof(float);
            const size_t src_bytes = (size_t) bench_rows[1] * (size_t) cols * sizeof(float);
            float *d_bsrc = nullptr, *d_bdst = nullptr, *h_mdst = nullptr, *d_mdst = nullptr;
            check(cudaMalloc((void**) &d_bsrc, src_bytes), "bench malloc src");
            check(cudaMalloc((void**) &d_bdst, dst_bytes), "bench malloc dst");
            check(cudaHostAlloc((void**) &h_mdst, dst_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "bench hostalloc");
            check(cudaHostGetDevicePointer((void**) &d_mdst, h_mdst, 0), "bench getdevptr");
            check(cudaMemsetAsync(d_bsrc, 1, src_bytes, stc), "bench memset src");
            cudaEvent_t be0, be1;
            check(cudaEventCreate(&be0), "bench ev0");
            check(cudaEventCreate(&be1), "bench ev1");
            const int reps = 200;
            for (int ri = 0; ri < 2; ++ri) {
                const int64_t rows = bench_rows[ri];
                const double bytes = (double) rows * (double) cols * sizeof(float);
                for (int kind = 0; kind < 2; ++kind) {
                    const bool mapped = (kind == 1);
                    float* dst_p = (mapped ? d_mdst : d_bdst) + off;
                    // Warmup + measure copy_2d_to_mapped (direct)
                    for (int w = 0; w < 10; ++w)
                        basalt::kernels::copy_2d_to_mapped(dst_p, ld, d_bsrc, cols, rows, (void*) stc);
                    check(cudaEventRecord(be0, stc), "ev0");
                    for (int r = 0; r < reps; ++r)
                        basalt::kernels::copy_2d_to_mapped(dst_p, ld, d_bsrc, cols, rows, (void*) stc);
                    check(cudaEventRecord(be1, stc), "ev1");
                    check(cudaEventSynchronize(be1), "sync");
                    float ms_kern = 0.0f;
                    check(cudaEventElapsedTime(&ms_kern, be0, be1), "elapsed kern");

                    // Measure copy_2d_to_mapped (CUDA graph replay)
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    check(cudaStreamBeginCapture(stc, cudaStreamCaptureModeThreadLocal), "cap begin");
                    basalt::kernels::copy_2d_to_mapped(dst_p, ld, d_bsrc, cols, rows, (void*) stc);
                    check(cudaStreamEndCapture(stc, &gr), "cap end");
                    check(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "graph inst");
                    for (int w = 0; w < 10; ++w) check(cudaGraphLaunch(ge, stc), "graph warm");
                    check(cudaEventRecord(be0, stc), "ev0 g");
                    for (int r = 0; r < reps; ++r) check(cudaGraphLaunch(ge, stc), "graph launch");
                    check(cudaEventRecord(be1, stc), "ev1 g");
                    check(cudaEventSynchronize(be1), "sync g");
                    float ms_graph = 0.0f;
                    check(cudaEventElapsedTime(&ms_graph, be0, be1), "elapsed graph");
                    check(cudaGraphExecDestroy(ge), "ge destroy");
                    check(cudaGraphDestroy(gr), "gr destroy");

                    // Measure cudaMemcpy2DAsync baseline (D2D for device dst, D2H for mapped host dst)
                    const cudaMemcpyKind mk = mapped ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
                    void* mc_dst = mapped ? (void*) (h_mdst + off) : (void*) (d_bdst + off);
                    for (int w = 0; w < 10; ++w)
                        check(cudaMemcpy2DAsync(mc_dst, (size_t) ld * 4, d_bsrc, (size_t) cols * 4, (size_t) cols * 4,
                                                (size_t) rows, mk, stc), "mc warm");
                    check(cudaEventRecord(be0, stc), "ev0 mc");
                    for (int r = 0; r < reps; ++r)
                        check(cudaMemcpy2DAsync(mc_dst, (size_t) ld * 4, d_bsrc, (size_t) cols * 4, (size_t) cols * 4,
                                                (size_t) rows, mk, stc), "mc");
                    check(cudaEventRecord(be1, stc), "ev1 mc");
                    check(cudaEventSynchronize(be1), "sync mc");
                    float ms_mc = 0.0f;
                    check(cudaEventElapsedTime(&ms_mc, be0, be1), "elapsed mc");

                    const double us_k = 1e3 * ms_kern / reps;
                    const double us_g = 1e3 * ms_graph / reps;
                    const double us_m = 1e3 * ms_mc / reps;
                    const double gbs_k = bytes / (us_k * 1e3);
                    const double gbs_g = bytes / (us_g * 1e3);
                    const double gbs_m = bytes / (us_m * 1e3);
                    std::printf("  copy_2d_to_mapped %lldx%lld (%s): kern %.2f us (%.1f GB/s), graph %.2f us (%.1f GB/s), "
                                "memcpy2D %.2f us (%.1f GB/s)\n",
                                (long long) cols, (long long) rows, mapped ? "mapped" : "device",
                                us_k, gbs_k, us_g, gbs_g, us_m, gbs_m);
                }
            }
            check(cudaEventDestroy(be0), "ev0 d");
            check(cudaEventDestroy(be1), "ev1 d");
            check(cudaFreeHost(h_mdst), "bench freehost");
            check(cudaFree(d_bdst), "bench freedst");
            check(cudaFree(d_bsrc), "bench freesrc");
        }
        check(cudaStreamDestroy(stc), "cudaStreamDestroy (copy_2d_to_mapped)");
        check(cudaFree(d_src), "cudaFree src (copy_2d_to_mapped)");
        std::printf("  %-44s %s (%d wrong)\n", "copy_2d_to_mapped: mapped + device dst",
                    wrong ? "*** FAIL ***" : "bitwise + sentinels", wrong);
        if (wrong) ++bad;
    }

    // ---- scatter_rows_f32 + signal_word_if_nonzero + wait_word ----
    {
        int wrong = 0;
        cudaStream_t s_sig = nullptr;
        check(cudaStreamCreateWithFlags(&s_sig, cudaStreamNonBlocking), "cudaStreamCreate (scatter_signal)");
        const int64_t widths[] = {256, 2304, 5120};
        constexpr int64_t kCap = 16;
        constexpr int64_t kDstRows = 24;
        uint32_t* d_flag = nullptr;
        uint32_t* d_sigval = nullptr;
        int32_t* d_rows = nullptr;
        int32_t* d_cnt = nullptr;
        check(cudaMalloc(&d_flag, sizeof(uint32_t)), "malloc flag");
        check(cudaMalloc(&d_sigval, sizeof(uint32_t)), "malloc sigval");
        check(cudaMalloc(&d_rows, (size_t) kCap * sizeof(int32_t)), "malloc rows");
        check(cudaMalloc(&d_cnt, sizeof(int32_t)), "malloc cnt");
        check(cudaMemset(d_flag, 0, sizeof(uint32_t)), "memset flag");

        uint32_t expected_flag = 0;
        for (int64_t W : widths) {
            float* d_src = nullptr;
            float* d_dst = nullptr;
            check(cudaMalloc(&d_src, (size_t) kCap * (size_t) W * sizeof(float)), "malloc scatter src");
            check(cudaMalloc(&d_dst, (size_t) kDstRows * (size_t) W * sizeof(float)), "malloc scatter dst");
            std::vector<float> h_src((size_t) kCap * (size_t) W);
            std::vector<float> h_dst((size_t) kDstRows * (size_t) W);
            std::vector<float> h_got((size_t) kDstRows * (size_t) W);
            std::vector<int32_t> h_idx((size_t) kCap);
            for (int64_t r = 0; r < kCap; ++r) h_idx[(size_t) r] = (int32_t) ((r * 5 + 3) % kDstRows);
            check(cudaMemcpy(d_rows, h_idx.data(), (size_t) kCap * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy rows");

            struct Case { int32_t active; uint32_t sig; };
            const Case cases[] = {{0, 0}, {0, 7}, {1, 9}, {5, 0}, {5, 11}, {16, 23}};
            for (const Case& c : cases) {
                std::fill(h_dst.begin(), h_dst.end(), -3.5f);
                for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (float) ((int) c.sig * 17 + (int) (i % 97)) * 0.25f;
                check(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice, s_sig), "cpy src");
                check(cudaMemcpyAsync(d_dst, h_dst.data(), h_dst.size() * sizeof(float), cudaMemcpyHostToDevice, s_sig), "cpy dst");
                check(cudaMemcpyAsync(d_cnt, &c.active, sizeof(int32_t), cudaMemcpyHostToDevice, s_sig), "cpy cnt");
                check(cudaMemcpyAsync(d_sigval, &c.sig, sizeof(uint32_t), cudaMemcpyHostToDevice, s_sig), "cpy sig");

                basalt::kernels::scatter_rows_f32(d_src, d_dst, d_rows, kCap, W, (void*) s_sig, d_cnt);
                basalt::kernels::signal_word_if_nonzero(d_flag, d_sigval, (void*) s_sig);
                if (c.sig != 0u) {
                    expected_flag = c.sig;
                    basalt::kernels::wait_word(d_flag, c.sig, (void*) s_sig);
                }
                check(cudaMemcpyAsync(h_got.data(), d_dst, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost, s_sig), "cpy got");
                uint32_t h_flag = 0;
                check(cudaMemcpyAsync(&h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_sig), "cpy flag");
                check(cudaStreamSynchronize(s_sig), "sync scatter_signal");

                if (h_flag != expected_flag) ++wrong;
                for (int32_t r = 0; r < c.active; ++r) {
                    const int32_t dr = h_idx[(size_t) r];
                    std::memcpy(h_dst.data() + (size_t) dr * (size_t) W, h_src.data() + (size_t) r * (size_t) W,
                                (size_t) W * sizeof(float));
                }
                if (std::memcmp(h_got.data(), h_dst.data(), h_dst.size() * sizeof(float)) != 0) ++wrong;
            }
            check(cudaFree(d_src), "free scatter src");
            check(cudaFree(d_dst), "free scatter dst");
        }
        // Microbench: scatter_rows_f32 + signal_word_if_nonzero at W=5120 (rows=4, 16, 36) to mapped host vs device memory
        {
            constexpr int64_t kW = 5120, kMaxR = 64;
            float *d_bsrc = nullptr, *d_bdst = nullptr, *h_mdst = nullptr, *d_mdst = nullptr;
            int32_t* d_bidx = nullptr;
            check(cudaMalloc(&d_bsrc, (size_t) kMaxR * (size_t) kW * sizeof(float)), "mb src");
            check(cudaMalloc(&d_bdst, (size_t) kMaxR * (size_t) kW * sizeof(float)), "mb dst");
            check(cudaHostAlloc((void**) &h_mdst, (size_t) kMaxR * (size_t) kW * sizeof(float),
                                cudaHostAllocMapped | cudaHostAllocPortable), "mb host");
            check(cudaHostGetDevicePointer((void**) &d_mdst, h_mdst, 0), "mb map");
            check(cudaMalloc(&d_bidx, (size_t) kMaxR * sizeof(int32_t)), "mb idx");
            std::vector<int32_t> h_bidx((size_t) kMaxR);
            for (int64_t r = 0; r < kMaxR; ++r) h_bidx[(size_t) r] = (int32_t) ((r * 7) % kMaxR);
            check(cudaMemcpy(d_bidx, h_bidx.data(), (size_t) kMaxR * sizeof(int32_t), cudaMemcpyHostToDevice), "mb cpy idx");
            check(cudaMemsetAsync(d_bsrc, 1, (size_t) kMaxR * (size_t) kW * sizeof(float), s_sig), "mb memset");
            const uint32_t sv = 1u;
            check(cudaMemcpyAsync(d_sigval, &sv, sizeof(uint32_t), cudaMemcpyHostToDevice, s_sig), "mb sig");
            cudaEvent_t e0, e1;
            check(cudaEventCreate(&e0), "mb e0");
            check(cudaEventCreate(&e1), "mb e1");
            const int reps = 200;
            for (int32_t nr : {4, 16, 36}) {
                check(cudaMemcpyAsync(d_cnt, &nr, sizeof(int32_t), cudaMemcpyHostToDevice, s_sig), "mb cnt");
                const double bytes = 2.0 * (double) nr * (double) kW * sizeof(float);
                for (int kind = 0; kind < 2; ++kind) {
                    float* dst_p = kind == 0 ? d_mdst : d_bdst;
                    for (int w = 0; w < 20; ++w) {
                        basalt::kernels::scatter_rows_f32(d_bsrc, dst_p, d_bidx, nr, kW, (void*) s_sig, d_cnt);
                        basalt::kernels::signal_word_if_nonzero(d_flag, d_sigval, (void*) s_sig);
                    }
                    check(cudaEventRecord(e0, s_sig), "mb rec0");
                    for (int r = 0; r < reps; ++r) {
                        basalt::kernels::scatter_rows_f32(d_bsrc, dst_p, d_bidx, nr, kW, (void*) s_sig, d_cnt);
                        basalt::kernels::signal_word_if_nonzero(d_flag, d_sigval, (void*) s_sig);
                    }
                    check(cudaEventRecord(e1, s_sig), "mb rec1");
                    check(cudaEventSynchronize(e1), "mb sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, e0, e1), "mb elapsed");
                    const double us = 1e3 * ms / reps;
                    std::printf("  scatter+signal %dx%lld (%s): %.2f us/call (%.1f GB/s)\n",
                                nr, (long long) kW, kind == 0 ? "mapped" : "device", us, bytes / (us * 1e3));
                }
            }
            check(cudaEventDestroy(e0), "mb e0 d");
            check(cudaEventDestroy(e1), "mb e1 d");
            check(cudaFree(d_bidx), "mb free idx");
            check(cudaFreeHost(h_mdst), "mb free host");
            check(cudaFree(d_bdst), "mb free dst");
            check(cudaFree(d_bsrc), "mb free src");
        }
        check(cudaFree(d_flag), "free flag");
        check(cudaFree(d_sigval), "free sigval");
        check(cudaFree(d_rows), "free rows");
        check(cudaFree(d_cnt), "free cnt");
        check(cudaStreamDestroy(s_sig), "destroy scatter_signal stream");
        std::printf("  %-44s %s (%d wrong)\n", "scatter_rows_f32 + signal_word_if_nonzero",
                    wrong ? "*** FAIL ***" : "bitwise + signal", wrong);
        if (wrong) ++bad;
    }

    bad += test_copy_peer_parity_and_bench(bench);

    std::printf("\nelementwise: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("elementwise_parity OK\n");
    return 0;
}
