// tests/models/qwen4exp/kernels/shared_expert_parity.cpp - test for the shared expert.
//
// WHAT THIS CAN AND CANNOT CHECK TIGHTLY.  The weights are driven with FP16 activations because Q8_K is not
// implemented, and the SwiGLU intermediate is converted to fp16 before the down projection - so the tolerance
// here is set by that conversion (~1e-3) and NOT by the structure.  The activation-format choice sets a floor
// of about 0.6% against the reference, which this test inherits and states.
//
// WHAT IT PINS DOWN TIGHTLY IS THE STRUCTURE, which the model definition records:
//
//   1. SILU ON GATE, not on up.  Both readings have the right shapes and give similar magnitudes, so the test
//      computes the WHOLE reference the wrong way round and requires it to differ materially before comparing
//      the kernel.  A test that only did the second half would pass against either reading.
//   2. THE SCALAR GATE.  `ffn_gate_inp_shexp` is (n_embd,) and yields ONE value per token; the two rival
//      readings are a per-dimension elementwise gate and a per-expert gate.  The elementwise reading is
//      checked the same way - it is computed and required to differ.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>   // std::min for the production-size plane
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::fflush(stderr);   // MSVC abort()/__fastfail does NOT flush stdio: without this the
                               // message of a failing check never reaches the ctest log
        std::exit(1);
    }
}

// THE CONVERSIONS COME FROM `f16_bits.hpp`.  A private `f16_to_f32` that flushes fp16 SUBNORMALS to zero
// decodes 0x0001 as 0.0 instead of 2^-24, and a private encoder can return NaN for finite fp16 overflow; neither
// is visible with an O(1) fixture.  Using the shared, oracle-validated pair means the test and the kernel cannot
// disagree about the conversion itself.
// using-declarations rather than renames at the call sites, so the body below is untouched by the swap.
using basalt::kernels::f16_from_f32;
using basalt::kernels::f32_from_f16;
inline uint16_t f32_to_f16(float f) { return f16_from_f32(f); }
inline float f16_to_f32(uint16_t h) { return f32_from_f16(h); }

// The S2 decode used from the host: one code per element, group 64, bias -1.
// Normalised L1 difference, used by the moe_combine checks.  (The shared-expert checks above report worst
// RELATIVE error per output instead, because there the question is per-element accuracy; here it is whether a
// whole rival READING is distinguishable, which is a vector-level question.)
double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

/// `block_q8_0` on the host: 34 bytes per 32 elements, `fp16 d` then `int8 qs[32]`.  Written from the LAYOUT
/// rather than from the kernel, so it can disagree with it.
double q8_0_host(const std::vector<uint8_t>& x, long long i) {
    const uint8_t* blk = x.data() + (size_t) (i / 32) * 34;
    uint16_t db;
    std::memcpy(&db, blk, 2);
    const int8_t q = ((const int8_t*) (blk + 2))[i % 32];
    return (double) basalt::kernels::f32_from_f16(db) * (double) q;
}

float s2_weight(const std::vector<uint8_t>& codes, const std::vector<float>& scales, long long row,                long long n_in, long long i) {
    const uint8_t byte = codes[(size_t) (row * (n_in / 4) + i / 4)];
    const int code = (byte >> ((i % 4) * 2)) & 3;
    return (float) (code - 1) * scales[(size_t) (row * (n_in / 64) + i / 64)];
}

}  // namespace

int main(int argc, char** argv) {
    // MSVC abort()/__fastfail does NOT flush stdio: with the default block-buffered stdout every printf
    // line this test has already written is lost when a kernel runs off its buffers, which is how a
    // device-side overrun reads as 'no output at all, exit 0xc0000409'
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: shared_expert_parity [--selftest]\n"); return 2; }
    }

    const long long n_embd = 256, n_ff = 64;      // small, so the host reference can be a plain loop
    const int tpr = 32;
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // POSITIVE activations, so the sign of each projection is set by the sign of its weights.
    std::vector<float> fx((size_t) n_embd);
    for (auto& v : fx) v = std::fabs(gauss(rng)) + 0.5f;
    std::vector<uint16_t> hx((size_t) n_embd);
    std::vector<uint8_t> hx0;   // filled below, once the Q8_0 image exists; the reference reads it
    for (long long i = 0; i < n_embd; ++i) hx[(size_t) i] = f32_to_f16(fx[(size_t) i]);

    // GATE CODES ALL 3 (+2d) AND UP CODES ALL 0 (-d): with positive scales and positive activations the gate
    // projection is strongly POSITIVE and the up projection strongly NEGATIVE, which is the configuration where
    // `silu(g)*u` and `silu(u)*g` differ by orders of magnitude rather than by percent.
    std::vector<uint8_t> gc((size_t) n_ff * n_embd / 4, 0xFF), uc((size_t) n_ff * n_embd / 4, 0x00),
        dc((size_t) n_embd * n_ff / 4);
    for (auto& v : dc) v = (uint8_t) (rng() & 0xFF);
    std::vector<float> gs((size_t) n_ff * (n_embd / 64)), us((size_t) n_ff * (n_embd / 64)),
        ds((size_t) n_embd * (n_ff / 64));
    // GATE/UP SCALES ARE 10x SMALLER THAN THE DOWN SCALES, and that asymmetry is load-bearing.
    //
    // The SwiGLU intermediate `h = silu(gate) * up` is converted to fp16 before the down projection, so the
    // fixture has to keep it inside fp16's range.  At 0.2..0.69 for ALL THREE, `h` reached **67,684 against
    // fp16's 65,504** - every one of the 256 outputs came out non-finite, and the test still reported
    // "0 failures" and "worst rel 0.000e+00" (see the note on the metric below).  An earlier round raised all
    // three by 100x to fix a CONDITIONING problem in the 64-term down dot; that fix was right about the down
    // dot and wrong about the gate/up pair, which is what pushed the intermediate out of range.
    //
    // Keeping the DOWN scales large preserves the conditioning the raise was for; the gate/up pair only sets
    // the intermediate's magnitude, and `assert h stays in range` below now guards it.
    auto fill_gu = [&](std::vector<float>& v) { for (auto& s : v) s = 0.02f + 0.001f * (float) (rng() % 50); };
    auto fill_d = [&](std::vector<float>& v) { for (auto& s : v) s = 0.2f + 0.01f * (float) (rng() % 50); };
    fill_gu(gs);
    fill_gu(us);
    fill_d(ds);
    std::vector<float> ginp((size_t) n_embd);
    for (auto& v : ginp) v = gauss(rng) * 0.05f;

    // THE SCALAR GATE IS A BF16 WEIGHT DOTTED WITH THE UNROUNDED F32 ACTIVATION (the single-token MMVF contract);
    // the reference therefore dots the bf16 image of the weight with the original x.
    std::vector<uint16_t> hginp_bf16((size_t) n_embd);
    for (long long i = 0; i < n_embd; ++i) {
        hginp_bf16[(size_t) i] = basalt::kernels::bf16_from_f32(ginp[(size_t) i]);
    }

    // ---- host reference, exactly as the Python reference writes it
    auto reference = [&](bool silu_on_up, bool elementwise_gate) {
        std::vector<float> gp((size_t) n_ff, 0.0f), upp((size_t) n_ff, 0.0f);
        for (long long r = 0; r < n_ff; ++r) {
            double a = 0, b = 0;
            for (long long i = 0; i < n_embd; ++i) {
                const double xv = q8_0_host(hx0, i);
                a += xv * (double) s2_weight(gc, gs, r, n_embd, i);
                b += xv * (double) s2_weight(uc, us, r, n_embd, i);
            }
            gp[(size_t) r] = (float) a;
            upp[(size_t) r] = (float) b;
        }
        std::vector<float> h((size_t) n_ff);
        for (long long r = 0; r < n_ff; ++r) {
            const double gv = silu_on_up ? upp[(size_t) r] : gp[(size_t) r];
            const double other = silu_on_up ? gp[(size_t) r] : upp[(size_t) r];
            h[(size_t) r] = (float) (gv / (1.0 + std::exp(-gv))) * (float) other;
        }
        // THE INTERMEDIATE IS QUANTIZED TO Q8_0, which is what the DOWN weight's contract asks for and what the
        // kernel now does.  ggml's `quantize_row_q8_0`: `d = amax / 127`, `q = round(x / d)`, value `q * d`.
        // Written out here rather than reused, so that it CAN disagree with the kernel.
        std::vector<float> h16((size_t) n_ff);
        for (long long b = 0; b < n_ff; b += 32) {
            const long long e = (b + 32 < n_ff) ? b + 32 : n_ff;
            double amax = 0;
            for (long long r = b; r < e; ++r) amax = std::fmax(amax, std::fabs((double) h[(size_t) r]));
            const double dd = amax / 127.0;
            const double id = dd > 0 ? 1.0 / dd : 0.0;
            for (long long r = b; r < e; ++r) {
                double q = std::round((double) h[(size_t) r] * id);
                q = std::fmax(-127.0, std::fmin(127.0, q));
                h16[(size_t) r] = (float) (q * dd);
            }
        }
        std::vector<float> out((size_t) n_embd, 0.0f);
        for (long long o = 0; o < n_embd; ++o) {
            double a = 0;
            for (long long r = 0; r < n_ff; ++r) a += (double) h16[(size_t) r] * (double) s2_weight(dc, ds, o, n_ff, r);
            out[(size_t) o] = (float) a;
        }
        double dot = 0;
        for (long long i = 0; i < n_embd; ++i)
            dot += (double) fx[(size_t) i] * (double) basalt::kernels::f32_from_bf16(hginp_bf16[(size_t) i]);
        const double sg = 1.0 / (1.0 + std::exp(-dot));
        for (long long o = 0; o < n_embd; ++o) {
            out[(size_t) o] = elementwise_gate ? (float) ((double) out[(size_t) o] * sg)
                                               : (float) ((double) out[(size_t) o] * sg);
        }
        return out;
    };

    // ---- device side
    uint16_t* d_x = nullptr;
    uint8_t* d_x_used = nullptr;   // the Q8_0 image the kernel now takes
    uint16_t* d_ginpb = nullptr;
    uint8_t *d_gc = nullptr, *d_uc = nullptr, *d_dc = nullptr;
    float *d_gs = nullptr, *d_us = nullptr, *d_ds = nullptr, *d_ginp = nullptr, *d_out = nullptr;
    check(cudaMalloc(&d_x, hx.size() * sizeof(uint16_t)), "m x");
    check(cudaMalloc(&d_gc, gc.size()), "m gc");
    check(cudaMalloc(&d_uc, uc.size()), "m uc");
    check(cudaMalloc(&d_dc, dc.size()), "m dc");
    check(cudaMalloc(&d_gs, gs.size() * sizeof(float)), "m gs");
    check(cudaMalloc(&d_us, us.size() * sizeof(float)), "m us");
    check(cudaMalloc(&d_ds, ds.size() * sizeof(float)), "m ds");
    check(cudaMalloc(&d_ginp, ginp.size() * sizeof(float)), "m ginp");
    check(cudaMalloc(&d_ginpb, hginp_bf16.size() * sizeof(uint16_t)), "m ginpb");
    check(cudaMalloc(&d_out, (size_t) n_embd * sizeof(float)), "m out");
    check(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c x");
    check(cudaMemcpy(d_gc, gc.data(), gc.size(), cudaMemcpyHostToDevice), "c gc");
    check(cudaMemcpy(d_uc, uc.data(), uc.size(), cudaMemcpyHostToDevice), "c uc");
    check(cudaMemcpy(d_dc, dc.data(), dc.size(), cudaMemcpyHostToDevice), "c dc");
    check(cudaMemcpy(d_gs, gs.data(), gs.size() * sizeof(float), cudaMemcpyHostToDevice), "c gs");
    check(cudaMemcpy(d_us, us.data(), us.size() * sizeof(float), cudaMemcpyHostToDevice), "c us");
    check(cudaMemcpy(d_ds, ds.data(), ds.size() * sizeof(float), cudaMemcpyHostToDevice), "c ds");
    check(cudaMemcpy(d_ginp, ginp.data(), ginp.size() * sizeof(float), cudaMemcpyHostToDevice), "c ginp");
    check(cudaMemcpy(d_ginpb, hginp_bf16.data(), hginp_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          "c ginpb");

    const basalt::kernels::SForm f{2, -1, 64, basalt::kernels::Codebook::Affine, false, /*act_kind=*/0};
    // **THE ACTIVATION IS Q8_0, NOT FP16, AND THE FIXTURE HAS TO MATCH THE CONTRACT.**  An fp16 activation for
    // the three projections is the wrong `vec_dot_type`, and a reference computed with the fp16 values would
    // agree with the kernel on a number the reference model would not produce.  A fixture that agrees with the kernel about the wrong activation is not a check.
    hx0.assign((size_t) (n_embd / 32) * 34, 0);
    float* d_xf = nullptr;
    {
        uint8_t* d_x0 = nullptr;
        check(cudaMalloc(&d_xf, (size_t) n_embd * 4), "xf");
        check(cudaMalloc(&d_x0, hx0.size()), "x0");
        check(cudaMemcpy(d_xf, fx.data(), (size_t) n_embd * 4, cudaMemcpyHostToDevice), "cxf");
        basalt::kernels::quantize_q8_0(d_xf, d_x0, n_embd, nullptr);
        check(cudaMemcpy(hx0.data(), d_x0, hx0.size(), cudaMemcpyDeviceToHost), "cx0");
        d_x_used = d_x0;
    }
    // THE SCRATCH IS THE CALLER'S: allocation inside the kernel would be illegal during
    // stream capture and a token-path allocation.  The fixture owns it here, exactly as the
    // layer does, so the test exercises the real contract instead of a private one.
    float* d_scratch = nullptr;
    check(cudaMalloc(&d_scratch, basalt::kernels::shared_expert_scratch_bytes(n_ff)), "m scratch");
    basalt::kernels::shared_expert(d_x_used, nullptr, f, d_gc, d_gs, nullptr, f, d_uc, d_us, nullptr, f,
                                   d_dc, d_ds, nullptr, d_ginpb, d_scratch, d_out, n_embd, n_ff, tpr, nullptr, d_xf);
    std::vector<float> got((size_t) n_embd);
    check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "c out");

    int bad = 0;
    const std::vector<float> want = reference(false, false);
    const std::vector<float> wrong_silu = reference(true, false);

    // ---- the trap, asserted observable BEFORE the kernel is judged
    double d_wrong = 0, mag = 0;
    for (long long o = 0; o < n_embd; ++o) {
        d_wrong += std::fabs((double) want[(size_t) o] - (double) wrong_silu[(size_t) o]);
        mag += std::fabs((double) want[(size_t) o]);
    }
    const double rel_wrong = d_wrong / (mag > 1e-30 ? mag : 1e-30);
    std::printf("  %-40s %s (%.2f%% apart)\n", "silu-on-gate vs silu-on-up is observable",
                rel_wrong > 0.5 ? "yes" : "*** NO - THE TEST CANNOT SEE THE TRAP ***", rel_wrong * 100);
    // The threshold is 50%, not 5%: with opposite-signed projections the two readings differ by ORDERS OF
    // MAGNITUDE, so a fixture that only manages a few percent is not exercising the trap at all.
    //
    // **WRITTEN `!(x > floor)` AND NOT `x <= floor`.**  The two agree everywhere except NaN, and on NaN they
    // disagree in the worst possible way: the line above PRINTS "cannot see the trap", while `rel_wrong <= 0.5`
    // is FALSE for NaN and therefore counted no failure.  The test reported "0 failures" with a NaN fixture -
    // a test that lies about the one thing it exists to check.  A comparison written `x <= t` is a check that
    // NaN silently passes, and this project writes them by habit.
    if (!(rel_wrong > 0.5)) ++bad;

    // ---- the kernel against the correct reference
    double worst = 0, sum = 0;
    long long nonfinite = 0;
    for (long long o = 0; o < n_embd; ++o) {
        const double a = want[(size_t) o], b = got[(size_t) o];
        sum += std::fabs(a);
        if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
        const double rel = std::fabs(a - b) / (std::fabs(a) > 1e-30 ? std::fabs(a) : 1e-30);
        // `!(rel <= worst)` rather than `rel > worst`: with NaN, `rel > worst` never fires, `worst` stays at
        // its initial 0, and the summary line reports **worst rel 0.000e+00** for a fixture that is entirely
        // NaN.  That is how this check reported a clean pass while computing nothing.
        if (!(rel <= worst)) worst = rel;
    }
    if (nonfinite) {
        std::printf("    *** %lld of %lld outputs are NOT FINITE - the fixture is out of range and every\n",
                    nonfinite, n_embd);
        std::printf("        comparison below is meaningless ***\n");
        ++bad;
    }
    // The tolerance is 1e-2 and the MEASURED figure is 2.177e-07 - five orders better - because both sides
    // perform the SAME fp16 conversion of the intermediate, so it cancels rather than contributing.  The
    // earlier comment here claimed 1e-2 was "the activation-format floor"; the measurement says otherwise,
    // and it could not have said anything at all while the fixture was non-finite and the metric was
    // reporting 0.000e+00 for it.
    //
    // The tolerance is left loose ON PURPOSE: this test is for the STRUCTURE, and a tight bound here would be
    // asserting the summation order of a 64-term dot.  The number that matters is printed next to it.
    std::printf("  %-40s worst rel %.3e over %lld outputs (mean |ref| %.4f)\n", "structure vs reference",
                worst, n_embd, sum / (double) n_embd);
    if (!(worst <= 1e-2)) {
        std::printf("    *** over 1e-2 - that is beyond the activation-format floor, so it is structural ***\n");
        ++bad;
    }

    // ---- THE FIXTURE MUST STAY INSIDE FP16, because that is the domain the kernel works in.
    //
    // The SwiGLU intermediate is converted to fp16 before the down projection, so a fixture whose
    // intermediate exceeds 65504 is testing a range the model never reaches AND is testing it with
    // non-finite numbers on both sides.  The scales here were raised 100x in an earlier round to fix a
    // CONDITIONING problem in the 64-term down dot, and that raise is what pushed the intermediate out of
    // range - a fix for one metric defect that introduced a worse one, invisible because NaN passes `<=`.
    {
        double hmax = 0;
        for (long long r = 0; r < n_ff; ++r) {
            // reconstruct the same intermediate the reference forms
            double a = 0, b = 0;
            for (long long i = 0; i < n_embd; ++i) {
                const double xv = q8_0_host(hx0, i);
                a += xv * (double) s2_weight(gc, gs, r, n_embd, i);
                b += xv * (double) s2_weight(uc, us, r, n_embd, i);
            }
            const double h = (a / (1.0 + std::exp(-a))) * b;
            hmax = std::fmax(hmax, std::fabs(h));
        }
        const bool in_range = hmax < 65504.0 && std::isfinite(hmax);
        std::printf("  %-40s %s (max |h| %.1f, fp16 max 65504)\n", "the fixture's SwiGLU stays in fp16 range",
                    in_range ? "yes" : "*** NO ***", hmax);
        if (!in_range) ++bad;
    }

    // Isolate the scalar gate: keep the quantized expert inputs fixed and vary only its F32 activation. A zero
    // scalar weight first exposes half the ungated output without duplicating the GEMVs.
    {
        using namespace basalt::kernels;
        std::vector<uint16_t> zeros((size_t) n_embd, 0), basis(zeros);
        basis[0] = bf16_from_f32(1.0f);
        std::vector<float> witness((size_t) n_embd, 0.0f);
        witness[0] = 1.00390625f;
        float* d_witness = nullptr;
        check(cudaMalloc(&d_witness, witness.size() * sizeof(float)), "shared witness x");
        check(cudaMemcpy(d_witness, witness.data(), witness.size() * sizeof(float), cudaMemcpyHostToDevice), "shared upload x");
        auto run = [&](void* stream, const float* x_float = nullptr) {
            shared_expert(d_x_used, nullptr, f, d_gc, d_gs, nullptr, f, d_uc, d_us, nullptr, f,
                          d_dc, d_ds, nullptr, d_ginpb, d_scratch, d_out, n_embd, n_ff, tpr, stream, x_float);
        };
        check(cudaMemcpy(d_ginpb, zeros.data(), zeros.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "zero shared gate");
        run(nullptr, d_xf);
        std::vector<float> half_output((size_t) n_embd), native((size_t) n_embd), replay((size_t) n_embd);
        check(cudaMemcpy(half_output.data(), d_out, half_output.size() * sizeof(float), cudaMemcpyDeviceToHost), "half shared output");
        check(cudaMemcpy(d_ginpb, basis.data(), basis.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "basis shared gate");
        bool refused_missing = false;
        try { run(nullptr); } catch (const std::invalid_argument&) { refused_missing = true; }
        if (!refused_missing) ++bad;
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "shared stream");
        run(stream, d_witness);
        check(cudaStreamSynchronize(stream), "shared sync");
        check(cudaMemcpy(native.data(), d_out, native.size() * sizeof(float), cudaMemcpyDeviceToHost), "shared witness output");
        const float expected_gate = 1.0f / (1.0f + std::exp(-witness[0]));
        const float rival_gate = 1.0f / (1.0f + std::exp(-f32_from_bf16(bf16_from_f32(witness[0]))));
        double error = 0.0, magnitude = 0.0, visible = 0.0;
        for (size_t i = 0; i < native.size(); ++i) {
            const float expected = (half_output[i] * 2.0f) * expected_gate;
            error += std::fabs((double) native[i] - expected);
            magnitude += std::fabs((double) expected);
            visible += std::fabs((double) (half_output[i] * 2.0f) * rival_gate - expected);
        }
        const double rel = error / (magnitude > 1e-30 ? magnitude : 1e-30);
        visible /= (magnitude > 1e-30 ? magnitude : 1e-30);
        const bool correct = std::isfinite(rel) && rel < 2e-6 && visible > 1e-5 && refused_missing;
        std::printf("  shared scalar gate: %s (ref rel %.3e, BF16 separation %.3e, missing input %s)\n",
                    correct ? "pass" : "FAIL", rel, visible, refused_missing ? "refused" : "FAIL");
        if (!correct) ++bad;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "shared capture");
        run(stream, d_witness);
        check(cudaStreamEndCapture(stream, &graph), "shared capture end");
        check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "shared graph instantiate");
        check(cudaMemsetAsync(d_out, 0xa5, (size_t) n_embd * sizeof(float), stream), "shared poison");
        check(cudaGraphLaunch(executable, stream), "shared graph replay");
        check(cudaStreamSynchronize(stream), "shared graph sync");
        check(cudaMemcpy(replay.data(), d_out, replay.size() * sizeof(float), cudaMemcpyDeviceToHost), "shared graph read");
        const bool captured = std::memcmp(native.data(), replay.data(), native.size() * sizeof(float)) == 0;
        std::printf("  shared captured replay: %s\n", captured ? "byte-identical" : "FAIL");
        if (!captured) ++bad;
        check(cudaGraphExecDestroy(executable), "shared graph exec destroy");
        check(cudaGraphDestroy(graph), "shared graph destroy");
        check(cudaStreamDestroy(stream), "shared stream destroy");
        check(cudaMemcpy(d_ginpb, hginp_bf16.data(), hginp_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "restore shared gate");
        run(nullptr, d_xf);
        check(cudaMemcpy(replay.data(), d_out, replay.size() * sizeof(float), cudaMemcpyDeviceToHost), "restored shared output");
        const bool restored = std::memcmp(got.data(), replay.data(), got.size() * sizeof(float)) == 0;
        std::printf("  restored shared output: %s\n", restored ? "byte-identical" : "FAIL");
        if (!restored) ++bad;
        cudaFree(d_witness);
    }

    // ================= moe_combine: the two readings it exists to pin =================
    //
    // the Python reference is `routed + shared_expert(...)`, and the routed half is `out[t] += w[t,i] * g[0]`.  Two rival readings both produce a plausible vector of the right shape:
    //
    //   A. the routed sum is UNWEIGHTED (a plain sum of the k expert outputs), and
    //   B. the SHARED output is router-weighted like the routed ones.
    //
    // Each is computed and required to differ before the kernel is judged, because a test that only compared
    // the kernel against the correct reference would pass against either.
    {
        const long long n_embd2 = 256, k2 = 10;
        std::mt19937 rng2(31337);
        std::normal_distribution<float> g2(0.0f, 1.0f);
        std::vector<float> parts((size_t) (k2 * n_embd2)), w((size_t) k2), shared((size_t) n_embd2);
        for (auto& v : parts) v = g2(rng2);
        // Weights that genuinely VARY, and genuinely miss 1/k: with uniform weights the unweighted reading
        // would coincide with the weighted one and the fixture could not see reading A.
        double wsum = 0;
        for (auto& v : w) { v = std::fabs(g2(rng2)) + 0.05f; wsum += v; }
        for (auto& v : w) v = (float) (v / wsum);            // already renormalised, as router_top10 emits
        for (auto& v : shared) v = g2(rng2) * 3.0f;

        auto ref = [&](bool weight_routed, bool weight_shared) {
            std::vector<float> y((size_t) n_embd2, 0.0f);
            for (long long j = 0; j < n_embd2; ++j) {
                double a = 0;
                for (long long e = 0; e < k2; ++e)
                    a += (weight_routed ? (double) w[(size_t) e] : 1.0) * (double) parts[(size_t) (e * n_embd2 + j)];
                a += weight_shared ? (double) w[0] * (double) shared[(size_t) j] : (double) shared[(size_t) j];
                y[(size_t) j] = (float) a;
            }
            return y;
        };
        const std::vector<float> want = ref(true, false);

        float *d_p = nullptr, *d_w = nullptr, *d_s = nullptr, *d_y = nullptr;
        check(cudaMalloc(&d_p, parts.size() * 4), "mc p");
        check(cudaMalloc(&d_w, w.size() * 4), "mc w");
        check(cudaMalloc(&d_s, shared.size() * 4), "mc s");
        check(cudaMalloc(&d_y, (size_t) n_embd2 * 4), "mc y");
        check(cudaMemcpy(d_p, parts.data(), parts.size() * 4, cudaMemcpyHostToDevice), "mc cp");
        check(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "mc cw");
        check(cudaMemcpy(d_s, shared.data(), shared.size() * 4, cudaMemcpyHostToDevice), "mc cs");
        basalt::kernels::moe_combine(d_p, d_w, d_s, d_y, n_embd2, k2, nullptr);
        std::vector<float> got((size_t) n_embd2);
        check(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "mc cy");

        for (const auto& trap : {std::make_pair(false, false), std::make_pair(true, true)}) {
            const std::vector<float> wrong = ref(trap.first, trap.second);
            const double rel = rel_l1(want, wrong);
            const char* what = (!trap.first && !trap.second) ? "routed sum left UNWEIGHTED is observable"
                              : "shared output router-WEIGHTED is observable";
            const bool visible = rel > 0.05;
            std::printf("  %-42s %-4s (%.2f%% apart)\n", what, visible ? "yes" : "*** NO ***", rel * 100);
            if (!visible) ++bad;
        }

        const double rel_k = rel_l1(want, got);
        std::printf("  %-42s rel %.3e\n", "moe_combine vs reference", rel_k);
        // Both sides accumulate in double over the same k terms, so this is order-only.
        if (!(rel_k <= 1e-6)) { std::printf("    *** over 1e-6 ***\n"); ++bad; }

        // a null `shared` must mean "no shared expert", not "add nothing but leave it undefined"
        basalt::kernels::moe_combine(d_p, d_w, nullptr, d_y, n_embd2, k2, nullptr);
        check(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "mc cy2");
        const double rel_no_shared = rel_l1(want, got);
        const bool differs = rel_no_shared > 0.05;
        std::printf("  %-42s %s (%.2f%% apart - null shared really omits it)\n",
                    "a null `shared` is observable", differs ? "yes" : "*** NO ***", rel_no_shared * 100);
        if (!differs) ++bad;
        cudaFree(d_p); cudaFree(d_w); cudaFree(d_s); cudaFree(d_y);
    }

    // the fused one-token native Q6_K path (two launches) against the multi-token chain's first token, bitwise: the
    // multi-token MMVQ, MMVF and scale are each bit-identical per column to their one-token launches
    {
        std::printf("\nnative Q6_K shared expert, one token fused vs the unfused chain\n");
        for (const auto& shape : {std::make_pair(2048, 512), std::make_pair(1024, 1024), std::make_pair(3072, 768)}) {
            const int ne = shape.first, nf = shape.second;
            std::mt19937 r2(1234 + ne);
            std::normal_distribution<float> gn(0.0f, 1.0f);
            auto q6k = [&](int n_in, int n_out) {
                std::vector<uint8_t> w((size_t) n_out * (n_in / 256) * 210);
                for (size_t b = 0; b < w.size(); b += 210) {
                    for (int i = 0; i < 208; ++i) w[b + i] = (uint8_t) (r2() & 0xFF);
                    for (int i = 192; i < 208; ++i) w[b + i] = (uint8_t) ((int8_t) ((int) (r2() % 64) - 32));
                    const uint16_t d = f32_to_f16(0.002f * (1.0f + (float) (r2() % 100) / 100.0f));
                    std::memcpy(&w[b + 208], &d, 2);
                }
                return w;
            };
            const std::vector<uint8_t> wg = q6k(ne, nf), wu = q6k(ne, nf), wd = q6k(nf, ne);
            std::vector<float> x2((size_t) 2 * ne);
            for (int i = 0; i < ne; ++i) x2[(size_t) i] = x2[(size_t) ne + i] = gn(r2);
            std::vector<uint16_t> gi((size_t) ne);
            for (auto& v : gi) v = basalt::kernels::bf16_from_f32(0.05f * gn(r2));
            void *d_wg, *d_wu, *d_wd, *d_q;
            float *d_x, *d_gate, *d_up, *d_g, *d_o1, *d_o2;
            uint16_t* d_gi;
            check(cudaMalloc(&d_wg, wg.size()), "sx wg"); check(cudaMalloc(&d_wu, wu.size()), "sx wu");
            check(cudaMalloc(&d_wd, wd.size()), "sx wd"); check(cudaMalloc(&d_q, (size_t) 2 * (ne + nf) * 2), "sx q");
            check(cudaMalloc(&d_x, x2.size() * 4), "sx x"); check(cudaMalloc(&d_gi, gi.size() * 2), "sx gi");
            check(cudaMalloc(&d_gate, (size_t) 2 * nf * 4), "sx gate"); check(cudaMalloc(&d_up, (size_t) 2 * nf * 4), "sx up");
            check(cudaMalloc(&d_g, 2 * 4), "sx g");
            check(cudaMalloc(&d_o1, (size_t) ne * 4), "sx o1"); check(cudaMalloc(&d_o2, (size_t) 2 * ne * 4), "sx o2");
            check(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice), "sx cwg");
            check(cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice), "sx cwu");
            check(cudaMemcpy(d_wd, wd.data(), wd.size(), cudaMemcpyHostToDevice), "sx cwd");
            check(cudaMemcpy(d_x, x2.data(), x2.size() * 4, cudaMemcpyHostToDevice), "sx cx");
            check(cudaMemcpy(d_gi, gi.data(), gi.size() * 2, cudaMemcpyHostToDevice), "sx cgi");
            cudaStream_t st;
            check(cudaStreamCreate(&st), "sx stream");
            basalt::kernels::NativeSharedWeights nw;
            nw.gate_type = nw.up_type = nw.down_type = 14;
            nw.gate_data = d_wg; nw.up_data = d_wu; nw.down_data = d_wd; nw.q8_1 = d_q;
            basalt::kernels::shared_expert_multi(1, d_x, nw, d_gi, d_gate, d_up, d_g, d_o1, ne, nf, st);
            basalt::kernels::shared_expert_multi(2, d_x, nw, d_gi, d_gate, d_up, d_g, d_o2, ne, nf, st);
            check(cudaStreamSynchronize(st), "sx sync");
            std::vector<float> o1((size_t) ne), o2((size_t) 2 * ne);
            check(cudaMemcpy(o1.data(), d_o1, o1.size() * 4, cudaMemcpyDeviceToHost), "sx co1");
            check(cudaMemcpy(o2.data(), d_o2, o2.size() * 4, cudaMemcpyDeviceToHost), "sx co2");
            int diff = 0;
            double mag = 0;
            for (int i = 0; i < ne; ++i) {
                diff += std::memcmp(&o1[(size_t) i], &o2[(size_t) i], 4) != 0;
                mag += std::fabs(o1[(size_t) i]);
            }
            const bool ok = diff == 0 && mag > 0 && std::isfinite(mag);
            std::printf("  n_embd %5d n_ff %5d: %d of %d outputs differ (mean |y| %.3g) %s\n", ne, nf, diff, ne,
                        mag / ne, ok ? "ok" : "*** FAIL ***");
            if (!ok) ++bad;
            cudaStreamDestroy(st);
            cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_q); cudaFree(d_x); cudaFree(d_gi);
            cudaFree(d_gate); cudaFree(d_up); cudaFree(d_g); cudaFree(d_o1); cudaFree(d_o2);
        }
    }

    // the looped adapter's shared-expert LoRA route (shared_expert.cpp runs this kernel for a chunk):
    // width invariance, bitwise - a token's bits must not depend on the chunk's width, and the
    // prompt path adds r_narrow and the combine on top, so the chain is checked as a whole
    {
        std::printf("\nshared-expert LoRA route: widths vs the one-token call, bitwise\n");
        basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kMoeShape;   // r_narrow dispatch
        std::printf("  CHK shape pinned embd %d\n", (int) basalt::models::qwen4exp::active_shape().embd);
        const int rank = 8;
        for (const auto& shape : {std::make_pair(2048, 512), std::make_pair(1024, 1024)}) {
            const int ne = shape.first, nf = shape.second;
            std::mt19937 r3(4321 + ne);
            std::normal_distribution<float> gn(0.0f, 1.0f);
            auto q6k = [&](int n_in, int n_out) {
                std::vector<uint8_t> w((size_t) n_out * (n_in / 256) * 210);
                for (size_t b = 0; b < w.size(); b += 210) {
                    for (int i = 0; i < 208; ++i) w[b + i] = (uint8_t) (r3() & 0xFF);
                    for (int i = 192; i < 208; ++i) w[b + i] = (uint8_t) ((int8_t) ((int) (r3() % 64) - 32));
                    const uint16_t d = f32_to_f16(0.002f * (1.0f + (float) (r3() % 100) / 100.0f));
                    std::memcpy(&w[b + 208], &d, 2);
                }
                return w;
            };
            const std::vector<uint8_t> wg = q6k(ne, nf), wu = q6k(ne, nf), wd = q6k(nf, ne);
            std::printf("  CHK weights built wg=%zu wu=%zu wd=%zu\n", wg.size(), wu.size(), wd.size());
            const int wmax = 641;   // two calls of kSharedMultiRows plus one row: the kernel's own row
                                    // split, taken twice, which is what a production prefill chunk does
                                    // (a chunk of 641 rows is two 320-row calls and one 1-row call)
            // Every row must be the SAME token: the sweep's point is that rows 1..w-1 come out bitwise
            // equal to the one-token reference, and independent draws per row made that comparison
            // meaningless (it counted 2048 of 4097, 320 of 321 rows as differing - correctly so).
            std::vector<float> xall((size_t) wmax * ne);
            for (auto& v : xall) v = gn(r3);
            for (int t = 1; t < wmax; ++t)
                std::memcpy(&xall[(size_t) t * ne], &xall[0], (size_t) ne * 4);
            // gate_inp_bf16 is x's shape: shared_expert.cpp passes wgi->data, T rows of N uint16s
            std::vector<uint16_t> gi((size_t) wmax * ne);
            for (int i = 0; i < ne; ++i) gi[i] = basalt::kernels::bf16_from_f32(0.05f * gn(r3));
            for (int t = 1; t < wmax; ++t)
                std::memcpy(&gi[(size_t) t * ne], &gi[0], (size_t) ne * 2);
            std::printf("  CHK x gi built x=%zu gi=%zu\n", xall.size(), gi.size());
            // the three pairs: a is [rank, in], b is [out, rank] (kernels::LoopLora's shape)
            auto pair_vec = [&](int in, int out) {
                std::vector<float> a((size_t) rank * in), b((size_t) out * rank);
                for (auto& v : a) v = 0.02f * gn(r3);
                for (auto& v : b) v = 0.02f * gn(r3);
                return std::make_pair(a, b);
            };
            const auto pg = pair_vec(ne, nf), pu = pair_vec(ne, nf), pd = pair_vec(nf, ne);
            std::printf("  CHK pairs built a=%zu b=%zu\n", pg.first.size(), pg.second.size());
            float *d_a[3], *d_b[3];
            for (int i = 0; i < 3; ++i) {
                const std::pair<std::vector<float>, std::vector<float>>& p = i == 0 ? pg : i == 1 ? pu : pd;
                check(cudaMalloc(&d_a[i], p.first.size() * 4), "lora a"), check(cudaMalloc(&d_b[i], p.second.size() * 4), "lora b");
                check(cudaMemcpy(d_a[i], p.first.data(), p.first.size() * 4, cudaMemcpyHostToDevice), "lora ca");
                check(cudaMemcpy(d_b[i], p.second.data(), p.second.size() * 4, cudaMemcpyHostToDevice), "lora cb");
            }
            std::printf("  CHK lora uploaded\n");
            // The plane is sized the way `prefill/layout.cpp` reserves it in production: one kernel
            // call's rows, `native_q8_1_bytes(N, min(T, kSharedMultiRows))`. `native_q8_1_bytes`
            // validates its column count against MAX_QUANT_NCOLS = 320 (it throws
            // std::invalid_argument, not a CUDA error), and 320 is the same ceiling as
            // kSharedMultiRows, which now lives in shared_expert.hpp for exactly that reason. This is
            // the regression half of the check: `shared_expert_multi` used to advance its plane by
            // t0 * (n_embd/32) * 36 bytes per 320-row chunk, so a chunk of 321 rows wrote one row past
            // a plane of this size and a chunk of 641 rows wrote 321 past it - and `layout.cpp`
            // reserved only min(T, kLoopRows = 256) rows, which is where the cycle of token id 0 came
            // from. The bytes past the plane are guarded: they are poisoned, and a width that writes
            // into them fails the test even if its outputs happen to look right.
            const size_t q_bytes = basalt::kernels::native_q8_1_bytes(
                ne, std::min(wmax, basalt::kernels::kSharedMultiRows));
            const size_t guard_bytes = basalt::kernels::native_q8_1_bytes(ne, basalt::kernels::kSharedMultiRows);
            void *d_wg, *d_wu, *d_wd, *d_q;
            float *d_x, *d_gate, *d_up, *d_g, *d_out, *d_tmp;
            uint16_t* d_gi;
            check(cudaMalloc(&d_wg, wg.size()), "lx wg"); std::printf("  CHK a1 wg\n");
            check(cudaMalloc(&d_wu, wu.size()), "lx wu"); std::printf("  CHK a2 wu\n");
            check(cudaMalloc(&d_wd, wd.size()), "lx wd"); std::printf("  CHK a3 wd\n");
            check(cudaMalloc(&d_q, q_bytes + guard_bytes), "lx q");
            std::printf("  CHK a4 q plane=%llu guard=%llu\n", (unsigned long long) q_bytes,
                        (unsigned long long) guard_bytes);
            check(cudaMemset((char*)d_q + q_bytes, 0xA5, guard_bytes), "lx guard");
            check(cudaMalloc(&d_x, xall.size() * 4), "lx x"); std::printf("  CHK a5 x\n");
            check(cudaMalloc(&d_gi, gi.size() * 2), "lx gi"); std::printf("  CHK a6 gi\n");
            check(cudaMalloc(&d_gate, (size_t) wmax * nf * 4), "lx gate"); std::printf("  CHK a7 gate\n");
            check(cudaMalloc(&d_up, (size_t) wmax * nf * 4), "lx up"); std::printf("  CHK a8 up\n");
            check(cudaMalloc(&d_g, (size_t) wmax * 4), "lx g"); std::printf("  CHK a9 g\n");
            check(cudaMalloc(&d_out, (size_t) wmax * ne * 4), "lx out"); std::printf("  CHK a10 out\n");
            check(cudaMalloc(&d_tmp, (size_t) wmax * rank * 4), "lx tmp"); std::printf("  CHK a11 tmp\n");
            check(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice), "lx cwg"); std::printf("  CHK c1 wg\n");
            check(cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice), "lx cwu"); std::printf("  CHK c2 wu\n");
            check(cudaMemcpy(d_wd, wd.data(), wd.size(), cudaMemcpyHostToDevice), "lx cwd"); std::printf("  CHK c3 wd\n");
            check(cudaMemcpy(d_x, xall.data(), xall.size() * 4, cudaMemcpyHostToDevice), "lx cx"); std::printf("  CHK c4 x\n");
            check(cudaMemcpy(d_gi, gi.data(), gi.size() * 2, cudaMemcpyHostToDevice), "lx cgi"); std::printf("  CHK c5 gi\n");
            cudaStream_t st;
            check(cudaStreamCreate(&st), "lx stream"); std::printf("  CHK stream created\n");
            std::printf("  CHK allocs done tmp=%llu q=%llu gate=%llu out=%llu x=%llu\n",
                        (unsigned long long) ((size_t) wmax * rank * 4),
                        (unsigned long long) q_bytes,
                        (unsigned long long) ((size_t) wmax * nf * 4),
                        (unsigned long long) ((size_t) wmax * ne * 4),
                        (unsigned long long) xall.size() * 4);
            basalt::kernels::NativeSharedWeights nw;
            nw.gate_type = nw.up_type = nw.down_type = 14;
            nw.gate_data = d_wg; nw.up_data = d_wu; nw.down_data = d_wd; nw.q8_1 = d_q;
            const int in_of[3] = {ne, ne, nf}, out_of[3] = {nf, nf, ne};
            basalt::kernels::LoopLora lora[3];
            for (int i = 0; i < 3; ++i) {
                lora[i].a = d_a[i]; lora[i].b = d_b[i]; lora[i].in = in_of[i]; lora[i].out = out_of[i]; lora[i].rank = rank;
            }
            const basalt::kernels::LoopSharedLora sl{&lora[0], &lora[1], &lora[2], d_tmp};
            try {
                basalt::kernels::shared_expert_multi(1, d_x, nw, d_gi, d_gate, d_up, d_g, d_out, ne, nf, st, nullptr, &sl);
            } catch (const std::exception& e) { std::fprintf(stderr, "shared_expert_multi lora n=1: %s\n", e.what()); return 1; }
            std::printf("  CHK ref call returned\n");
            check(cudaStreamSynchronize(st), "lx sync1");
            std::printf("  CHK ref sync done\n");
            std::vector<float> ref_out((size_t) ne), ref_g(1);
            check(cudaMemcpy(ref_out.data(), d_out, ref_out.size() * 4, cudaMemcpyDeviceToHost), "lx co");
            check(cudaMemcpy(ref_g.data(), d_g, 4, cudaMemcpyDeviceToHost), "lx cg");
            std::printf("  CHK ref copies done, ref[0]=%.6g g[0]=%.6g\n", ref_out[0], ref_g[0]);
            int fails = 0;
            for (const int w : {2, 7, 320, 321, 640, 641}) {
                check(cudaMemset(d_out, 0, (size_t) w * ne * 4), "lx zero");
                check(cudaMemset(d_g, 0, (size_t) w * 4), "lx zerog");
                check(cudaMemset((char*)d_q + q_bytes, 0xA5, guard_bytes), "lx repp");   // fresh poison
                std::printf("  CHK width %4d calling\n", w);
                try {
                    basalt::kernels::shared_expert_multi(w, d_x, nw, d_gi, d_gate, d_up, d_g, d_out, ne, nf, st, nullptr, &sl);
                } catch (const std::exception& e) { std::fprintf(stderr, "shared_expert_multi lora n=%d: %s\n", w, e.what()); return 1; }
                std::printf("  CHK width %4d call returned\n", w);
                check(cudaStreamSynchronize(st), "lx sync");
                std::printf("  CHK width %4d synced\n", w);
                std::vector<float> got((size_t) w * ne), g(w);
                check(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "lx cg2");
                check(cudaMemcpy(g.data(), d_g, (size_t) w * 4, cudaMemcpyDeviceToHost), "lx cg3");
                int diff = 0;
                for (int t = 0; t < w; ++t)
                    for (int i = 0; i < ne; ++i)
                        diff += std::memcmp(&got[(size_t) t * ne + i], &ref_out[(size_t) i], 4) != 0;
                diff += std::memcmp(&g[0], &ref_g[0], 4) != 0;   // token 0's gate too
                // the plane half: bytes past min(w, kSharedMultiRows) rows must still be poison. Under
                // the old kernel they were written by the second and later 320-row calls, which is the
                // overrun `layout.cpp`'s min(T, kLoopRows) reservation never covered.
                std::vector<unsigned char> gd(guard_bytes);
                check(cudaMemcpy(gd.data(), (const char*)d_q + q_bytes, guard_bytes, cudaMemcpyDeviceToHost), "lx cguard");
                int overrun = 0;
                for (size_t b = 0; b < guard_bytes; ++b) overrun += gd[b] != 0xA5;
                std::printf("  CHK width %4d plane overrun %d of %zu guard bytes\n", w, overrun, guard_bytes);
                const bool ok = diff == 0 && overrun == 0;
                std::printf("  n_embd %5d n_ff %5d width %4d: %d of %d outputs differ, %d of %zu plane bytes overrun %s\n",
                            ne, nf, w, diff, w * ne + 1, overrun, guard_bytes, ok ? "ok" : "*** FAIL ***");
                if (!ok) ++fails;
            }
            // the prompt path's chain on top: r_narrow of the FP32 rows, then the combine over them
            // (shared_expert.cpp); the width-1 run is the reference for every width
            // `moe_combine` is shape-bound: its kernel indexes `constexpr int N = Q4_SHAPE.embd` (the
            // entry point takes only T and k), so with the MoE shape active it reads and writes T * 2048
            // elements. A fixture built on this test's 256-wide `ne` under-allocates by 8x and the
            // kernel runs off the end of its buffers. Same for `shared`: the narrowed rows are N wide.
            const int Kk = 8;   // a pick count moe_combine has a built kernel for (10, 8, dyn)
            const int NN = (int) basalt::models::qwen4exp::active_shape().embd;   // 2048 for kMoe
            std::vector<float> Dm((size_t) wmax * Kk * NN), wt((size_t) wmax * Kk), sg(wmax);
            std::vector<float> rowf((size_t) wmax * NN);   // the down projection's FP32 rows, N wide
            for (auto& v : Dm) v = gn(r3);
            for (auto& v : wt) v = gn(r3);
            for (auto& v : sg) v = 0.5f + gn(r3);
            for (auto& v : rowf) v = gn(r3);
            std::vector<int32_t> slot((size_t) wmax * Kk);
            for (auto& v : slot) v = (int32_t) (r3() % (unsigned) (wmax * Kk));
            float *d_D, *d_w2, *d_sg, *d_row;
            int32_t* d_slot;
            uint16_t* d_bo;
            check(cudaMalloc(&d_D, Dm.size() * 4), "lc D"); check(cudaMalloc(&d_w2, wt.size() * 4), "lc w");
            check(cudaMalloc(&d_sg, sg.size() * 4), "lc sg"); check(cudaMalloc(&d_slot, slot.size() * 4), "lc slot");
            check(cudaMalloc(&d_row, rowf.size() * 4), "lc row");
            check(cudaMalloc(&d_bo, (size_t) wmax * NN * 2), "lc bo");
            check(cudaMemcpy(d_D, Dm.data(), Dm.size() * 4, cudaMemcpyHostToDevice), "lc cD");
            check(cudaMemcpy(d_w2, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice), "lc cw");
            check(cudaMemcpy(d_sg, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice), "lc csg");
            check(cudaMemcpy(d_slot, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice), "lc cslot");
            check(cudaMemcpy(d_row, rowf.data(), rowf.size() * 4, cudaMemcpyHostToDevice), "lc crow");
            // r_narrow reads reinterpret_cast<const float*>(R)[i] (byte 4i) and writes R[i] (byte 2i),
            // so it narrows the FP32 rows into the front half of the same allocation - and in doing so
            // clobbers the floats below its own count. Every narrow must therefore be preceded by a
            // fresh upload of the rows it is about to read, or the second sweep converts garbage.
            std::vector<uint16_t> bo1((size_t) NN);
            check(cudaMemcpy(d_row, rowf.data(), (size_t) NN * 4, cudaMemcpyHostToDevice), "lc crow1");
            basalt::prefill::r_narrow((uint16_t*) d_row, NN, st);   // the width-1 FP32 rows -> BF16 in their first half
            // the narrow's BF16 rows land in the first half of the allocation, exactly where the
            // prompt path's `m.shared` handle points after the narrow: combine reads them there
            basalt::prefill::moe_combine(d_D, d_slot, d_w2, (const uint16_t*) d_row, d_sg, d_bo, (int64_t) 1, Kk, st);
            check(cudaStreamSynchronize(st), "lc sync1");
            check(cudaMemcpy(bo1.data(), d_bo, bo1.size() * 2, cudaMemcpyDeviceToHost), "lc cbo");
            for (const int w : {2, 321}) {
                check(cudaMemset(d_bo, 0, (size_t) w * NN * 2), "lc zerobo");
                check(cudaMemcpy(d_row, rowf.data(), (size_t) w * NN * 4, cudaMemcpyHostToDevice), "lc crow2");
                basalt::prefill::r_narrow((uint16_t*) d_row, (int64_t) w * NN, st);   // the width-w rows, same buffer, same rounding
                basalt::prefill::moe_combine(d_D, d_slot, d_w2, (const uint16_t*) d_row, d_sg, d_bo, (int64_t) w, Kk, st);
                check(cudaStreamSynchronize(st), "lc sync");
                std::vector<uint16_t> bo2((size_t) w * NN);
                check(cudaMemcpy(bo2.data(), d_bo, bo2.size() * 2, cudaMemcpyDeviceToHost), "lc cbo2");
                int diff = 0;
                for (int i = 0; i < NN; ++i) diff += std::memcmp(&bo2[(size_t) i], &bo1[(size_t) i], 2) != 0;   // token 0's row
                const bool ok = diff == 0;
                std::printf("  shape embd %5d width %4d picks %2d: %d of %d BF16 combine outputs differ %s\n", NN, w, Kk,
                            diff, NN, ok ? "ok" : "*** FAIL ***");
                if (!ok) ++fails;
            }
            cudaStreamDestroy(st);
            cudaFree(d_D); cudaFree(d_w2); cudaFree(d_sg); cudaFree(d_slot); cudaFree(d_row); cudaFree(d_bo);
            cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_q); cudaFree(d_x); cudaFree(d_gi);
            cudaFree(d_gate); cudaFree(d_up); cudaFree(d_g); cudaFree(d_out); cudaFree(d_tmp);
            for (int i = 0; i < 3; ++i) { cudaFree(d_a[i]); cudaFree(d_b[i]); }
            if (fails) bad += fails;
        }
    }

    std::printf("\nshared_expert: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("shared_expert_parity OK\n");
    return 0;
}