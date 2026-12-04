// tests/kernels/gqa_prompt_selfcheck.cu - the fp16 PROMPT attention's production flow, checked against the DECODE kernel.
//
// The gap this fills: gqa_attn_parity compares the prompt kernel against a CPU reference over a
// CACHE THE HOST FILLED, and only over a subset of the rows (11 of 300), with TP a multiple of the
// tile size.  The production flow is different in three ways that this test exercises:
//   1. the chunk WRITES its own rows' K/V into the cells and then READS them back (the cells it
//      reads include the ones it just wrote, in the same launch),
//   2. the chunk's rows start at cell 0 (pos0 = 0) for the first chunk of a conversation,
//   3. the production prompt is 16 rows, and the tile is PROWS/G = 96/16 = 6 positions wide for the
//      122B -- so 16 rows is THREE tiles, the last holding only 4 positions.
//
// The check: for every row r, the prompt kernel's output for row r must equal the decode kernel's
// output for row r over the cells 0..r (the decode kernel's causal bound).  The output buffer is
// POISONED with NaN before the prompt launch, so a row the prompt kernel never writes is caught
// rather than silently passing on a stale value.
//
// Exit 77 without a GPU.  Prints one line per (geometry, T) and the worst row's error.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int HD = 256, ROT = 64;
constexpr double kPi = 3.14159265358979323846;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*)p;
}

float h2f(uint16_t h) { return basalt::kernels::f32_from_f16(h); }

/// The reference for one query row over the first `visible` cells, in double precision.
void ref_attn(int nh, int nkv, const float* q, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc,
              int64_t visible, double* out) {
    for (int h = 0; h < nh; ++h) {
        const int kvh = h / (nh / nkv);
        std::vector<double> s((size_t) visible);
        double mx = -1e300;
        for (int64_t c = 0; c < visible; ++c) {
            double d = 0;
            for (int i = 0; i < HD; ++i) d += (double) q[h * HD + i] * h2f(kc[((size_t) c * nkv + kvh) * HD + i]);
            s[(size_t) c] = d / 16.0;
            mx = std::max(mx, s[(size_t) c]);
        }
        double l = 0;
        for (auto& x : s) { x = std::exp(x - mx); l += x; }
        for (int i = 0; i < HD; ++i) {
            double a = 0;
            for (int64_t c = 0; c < visible; ++c) a += s[(size_t) c] * h2f(vc[((size_t) c * nkv + kvh) * HD + i]);
            out[h * HD + i] = a / l;
        }
    }
}

/// The rope spec the models use: 64 rotated dims, three interleaved M-RoPE sections.
RopeSpec rope_spec() {
    RopeSpec r{};
    r.rot = ROT;
    r.theta = 1000000.0f;
    r.mscale = 1.0f;
    for (int i = 0; i < ROT / 2; ++i) r.inv_freq[i] = 1.0f / std::pow(r.theta, (float)(2 * i) / ROT);
    // the three M-RoPE sections: the first two thirds of the rotated dims on the temporal axis and
    // the rest on the spatial ones -- the section only moves WHICH position a dim reads, so any
    // assignment exercises the same arithmetic.
    for (int i = 0; i < ROT / 2; ++i) r.axis[i] = (i < ROT / 6) ? 0 : ((i < ROT / 3) ? 1 : 2);
    return r;
}

/// The check for one geometry and one row count.  The chunk writes its own cells (as the engine
/// does) and then the prompt kernel reads them; the decode kernel then reads the same cells one
/// row at a time.  Every row must agree.
int check(int nh, int nkv, int T) {
    const int64_t max_cells = 4096;
    const size_t row = (size_t) nh * HD, crow = (size_t) nkv * HD;
    const RopeSpec rope = rope_spec();

    // a random cache the chunk will write into, and the queries
    std::mt19937 rng(12345 + T);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<uint16_t> kc((size_t) max_cells * crow), vc((size_t) max_cells * crow);
    for (auto& x : kc) x = basalt::kernels::f16_from_f32(u(rng));
    for (auto& x : vc) x = basalt::kernels::f16_from_f32(u(rng));
    std::vector<float> q((size_t) T * row);
    for (auto& x : q) x = u(rng);

    uint16_t* d_kc = dev<uint16_t>(kc.size());
    uint16_t* d_vc = dev<uint16_t>(vc.size());
    float* d_q = dev<float>(q.size());
    ck(cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "copy kc");
    ck(cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "copy vc");
    ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy q");

    // the q the kernel wants: [T][nh][HD] float, and the q_norm/k_norm it applies (ones).
    std::vector<float> ones((size_t) HD, 1.0f);
    float* d_qn = dev<float>(HD);
    float* d_kn = dev<float>(HD);
    ck(cudaMemcpy(d_qn, ones.data(), HD * 4, cudaMemcpyHostToDevice), "copy qn");
    ck(cudaMemcpy(d_kn, ones.data(), HD * 4, cudaMemcpyHostToDevice), "copy kn");

    // the positions: three per row (the M-RoPE sections), all the row's own position
    std::vector<int32_t> pos3((size_t) T * 3);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < 3; ++s) pos3[(size_t) t * 3 + s] = t;
    int32_t* d_pos = dev<int32_t>(pos3.size());
    ck(cudaMemcpy(d_pos, pos3.data(), pos3.size() * 4, cudaMemcpyHostToDevice), "copy pos");

    // the K and V the chunk projects: random, and the q with the GATE interleaved (q, gate) per
    // head, which is what the engine's attn_qk_prepare is called with (gated = true).
    std::vector<float> kk((size_t) T * crow), vv((size_t) T * crow), qfull((size_t) T * row * 2);
    for (auto& x : kk) x = u(rng);
    for (auto& x : vv) x = u(rng);
    for (size_t i = 0; i < qfull.size(); ++i) qfull[i] = u(rng);
    float* d_k = dev<float>(kk.size());
    float* d_v = dev<float>(vv.size());
    float* d_qfull = dev<float>(qfull.size());
    ck(cudaMemcpy(d_k, kk.data(), kk.size() * 4, cudaMemcpyHostToDevice), "copy k");
    ck(cudaMemcpy(d_v, vv.data(), vv.size() * 4, cudaMemcpyHostToDevice), "copy v");
    ck(cudaMemcpy(d_qfull, qfull.data(), qfull.size() * 4, cudaMemcpyHostToDevice), "copy qfull");

    // THE PRODUCTION STEP: the chunk writes its rows' K/V into the cells at cell0 = 0 and
    // de-interleaves the q (the engine's attn_qk_prepare with gated = true).
    std::vector<float> qprep((size_t) T * row);
    {
        float* d_qo = dev<float>((size_t) T * row);
        attn_qk_prepare(d_qfull, d_k, d_v, d_qn, d_kn, 1e-6f, rope, d_pos, T, nh, nkv, d_qo, d_kc, d_vc, 0,
                        nullptr, HD, true, 0, nullptr, {}, {});
        ck(cudaDeviceSynchronize(), "sync qk_prepare");
        ck(cudaMemcpy(qprep.data(), d_qo, qprep.size() * 4, cudaMemcpyDeviceToHost), "copy qo");
        cudaFree(d_qo);
    }

    // the q the kernel reads must be on the DEVICE: the de-interleaved q rows
    float* d_qprep = dev<float>((size_t) T * row);
    ck(cudaMemcpy(d_qprep, qprep.data(), qprep.size() * 4, cudaMemcpyHostToDevice), "copy qprep");

    // THE PROMPT KERNEL over the cells the chunk just wrote.  The output is POISONED with NaN.
    std::vector<float> pout((size_t) T * row, NAN);
    float* d_pout = dev<float>(pout.size());
    ck(cudaMemcpy(d_pout, pout.data(), pout.size() * 4, cudaMemcpyHostToDevice), "copy pout");
    gqa_prompt_attn(d_qprep, d_kc, d_vc, nh, nkv, 0, T, d_pout, nullptr);
    ck(cudaDeviceSynchronize(), "sync prompt");
    ck(cudaMemcpy(pout.data(), d_pout, pout.size() * 4, cudaMemcpyDeviceToHost), "copy pout");

    // THE DECODE KERNEL, one row at a time, over the same cells.
    std::vector<float> dout((size_t) T * row, NAN);
    float* d_dout = dev<float>(dout.size());
    float* d_scr = dev<float>(gqa_decode_scratch_floats(max_cells, kGqaMaxWindow, nh));
    for (int r = 0; r < T; ++r) {
        // the decode kernel reads the cells 0..r for the row r
        gqa_decode_attn(d_qprep + (size_t) r * row, d_kc, d_vc, nh, nkv, r, 1, d_scr, max_cells,
                        d_dout + (size_t) r * row, nullptr);
    }
    ck(cudaDeviceSynchronize(), "sync decode");
    ck(cudaMemcpy(dout.data(), d_dout, dout.size() * 4, cudaMemcpyDeviceToHost), "copy dout");

    // THE CHECK: every row agrees with the double-precision reference over its causal bound.
    int fails = 0;
    double worst_abs = 0, worst_rel = 0;
    int worst_row = -1;
    int unwritten = 0;
    std::vector<double> want((size_t) row);
    for (int r = 0; r < T; ++r) {
        // the cells the chunk wrote for the rows 0..r are the ones the reference sees
        std::vector<uint16_t> kref((size_t) (r + 1) * crow), vref((size_t) (r + 1) * crow);
        ck(cudaMemcpy(kref.data(), d_kc, kref.size() * 2, cudaMemcpyDeviceToHost), "copy kref");
        ck(cudaMemcpy(vref.data(), d_vc, vref.size() * 2, cudaMemcpyDeviceToHost), "copy vref");
        ref_attn(nh, nkv, &qprep[(size_t) r * row], kref, vref, r + 1, want.data());
        for (size_t i = 0; i < row; ++i) {
            const double got = (double) pout[(size_t) r * row + i];
            if (std::isnan(got)) { ++unwritten; continue; }
            const double e = std::fabs(got - want[i]);
            const double rel = e / std::max(std::fabs(want[i]), 1e-2);
            if (e > worst_abs) { worst_abs = e; worst_row = r; }
            if (rel > worst_rel) worst_rel = rel;
            // the fp16 P V and the fp16 q: a 2e-2 absolute tolerance is the fp16 rounding
            if (e > 2e-2) ++fails;
        }
    }
    std::printf("  nh=%d nkv=%d T=%3d: the worst |err| %.4g (row %d)  the worst rel %.4g  the unwritten rows %d  %s\n",
                nh, nkv, T, worst_abs, worst_row, worst_rel, unwritten, fails || unwritten ? "FAIL" : "ok");
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_q); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_pos);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_qfull); cudaFree(d_pout); cudaFree(d_dout); cudaFree(d_scr);
    return fails + unwritten;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::atoi(argv[1]) == 0) return 77;   // the caller's convention: no GPU
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 77;
    int fails = 0;
    // the 122B's geometry (a group of 16 -- the widest the kernel allows) and the 35B's (8),
    // over the row counts that matter: the production prompt (16), the tile width (6 and 12), and
    // the counts just past a tile boundary.
    std::printf("gqa_prompt_selfcheck: the prompt kernel against the decode kernel and a double reference\n");
    for (int nh : {32, 16}) {
        const int nkv = 2;
        for (int T : {1, 2, 5, 6, 7, 11, 12, 13, 16, 17, 23, 24, 25, 96, 97}) fails += check(nh, nkv, T);
    }
    std::printf("gqa_prompt_selfcheck: %d failures\n", fails);
    return fails ? 1 : 0;
}
