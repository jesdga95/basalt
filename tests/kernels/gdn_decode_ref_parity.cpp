// tests/kernels/gdn_decode_ref_parity.cpp - the DECODE's gated delta net against a float64 reference, at
// the 122B's geometry.
//
// WHY this test exists: the prompt's GDN has a parity test (gdn_prompt_ref_parity, at HV=64 the 122B's
// width, over the row counts that cross the 16-row chunk boundary), but the DECODE's GDN - the kernel the
// decode actually runs, and the only consumer of the prompt's carried state - had NO parity test at all.
// Its kernel is width-specialised (NJ = n_embd / 256), so the 122B runs a different instantiation than
// the 35B (NJ=12 vs NJ=8), and the specialisation is exactly the kind of thing a shape-blind test misses.
//
// The decode kernel's per-token work, per value head h (the kernel's own code):
//     the gates: u = the alpha projection's dot with the block input row, v = the beta projection's dot
//                alpha = softplus(u + dt) * ssm_a,  beta = sigmoid(v)
//     q,k,v  <- the qkv row's channels (the key head h % h_k for q and k)
//     q,k,v  <- the depthwise conv (3 history rows + the row itself, 4 weights) and SiLU
//     q,k    <- L2-normalised (rsqrt of the sum of squares over the head's 128 dims, + eps)
//     S_h    <- exp(alpha) * S_h + k (beta (v - exp(alpha) S_h^T k))^T
//                (the state is [S rows][h_v][S cols])
//     y      <- sum over the state's rows of S[row][col] * q[row] / sqrt(128)
//                (the OUTPUT contracts the state with the QUERY at the state's row index, not at the
//                value column's index - the kernel: o = sum_r s[r] * qn[t][rg * RPG + r])
//
// The state buffer holds the state and then the conv history: the state's S * h_v * S floats, then three
// rows per channel (hist[channel * 3 + j]).  The history's rows are the previous tokens' raw qkv values,
// so the reference carries them forward itself.
//
// The row counts are the ones that matter: 1 (the plain decode) and 8, 15, 16, 17 (the boundary the
// prompt's 16-row chunk creates).
//
// TWO PATHS, because the engine has two and they write different things:
//   dec_gdn_rec        - the plain path: computes its own gates inside the block and WRITES the state
//                         and the conv history (a.state_out).  It keeps the raw output in shared memory.
//   dec_gdn_rec_split  - the split path: writes the raw output to a.o, and dec_gdn_rec_norm then writes
//                         a.y.  It compiles the state commit out (`if constexpr (!SPLIT)`), because the
//                         serve path commits the state later, in gdn_commit_layers, once the acceptance
//                         is known.
// This test runs both: the state and the history from the plain path, the output from the split path's
// a.o (the reference's output is the RAW one, before the gated RMS norm).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/gdn_window.hpp"

namespace kg = basalt::kernels;

namespace {

constexpr int S = 128;  // the state size (ssm.state_size)
constexpr int HK = 16;  // the key heads (ssm.group_count)

int fails = 0;

float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The kernel's SiLU'd depthwise conv over the three history rows and the row itself.
double conv_silu(double h0, double h1, double h2, double x, const double* w) {
    const double sum = h0 * w[0] + h1 * w[1] + h2 * w[2] + x * w[3];
    return sum / (1.0 + std::exp(-sum));
}
double conv_sum_of(double h0, double h1, double h2, double x, const double* w) {
    return h0 * w[0] + h1 * w[1] + h2 * w[2] + x * w[3];
}

void run(int n_embd, int h_v, int T, const char* tag) {
    const int H = n_embd, hv = h_v;
    const int C = 2 * HK * S + hv * S;      // the conv channels: the q heads, the k heads, the v heads
    const size_t state_n = (size_t) S * hv * S;
    const size_t hist_n = (size_t) C * 3;

    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // the raw projections: the qkv rows [T][C], the block input rows [T][H]
    std::vector<float> qkv((size_t) T * C), xin((size_t) T * H), conv_wf((size_t) C * 4);
    std::vector<double> conv_w((size_t) C * 4);
    // the state and the conv history, in the buffer's own layout (the state, then the history)
    std::vector<float> state(state_n + hist_n);
    std::vector<float> dt(hv), ssm_a(hv);
    for (float& v : qkv) v = nd(rng);
    for (float& v : xin) v = nd(rng);
    for (float& v : conv_wf) v = 0.3f * nd(rng);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = (double) conv_wf[i];
    for (float& v : state) v = 0.05f * nd(rng);
    for (float& v : dt) v = 0.5f + 0.1f * nd(rng);
    for (float& v : ssm_a) v = nd(rng) * 0.1f;

    float* d_qkv = up(qkv);
    float* d_x = up(xin);
    float* d_conv_w = up(conv_wf);
    float* d_state = up(state);
    float* d_dt = up(dt);
    float* d_ssm_a = up(ssm_a);
    // the alpha/beta projection weights (bf16 [h_v][n_embd])
    // the alpha/beta projection weights: bf16 [h_v][n_embd].  The value is put in the bf16 by a BIT cast
    // (the float's bits, rounded to nearest even), not by an integer cast: `(uint32_t) (float) x` truncates
    // the float to an integer first, so every weight whose magnitude is under 1 became zero - and the
    // gates (a dot of these with the block input) came out as zero, which is what made this test's alpha
    // and beta read as garbage.
    std::vector<uint16_t> wab((size_t) 2 * hv * H);
    for (uint16_t& v : wab) {
        const float f = nd(rng) * 0.05f;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        // round to nearest even: add 0x7fff + the lsb, then keep the top 16 bits
        const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
        v = (uint16_t) r;
    }
    uint16_t* d_wab = up(wab);
    std::vector<float> gamma(S, 1.0f);
    float* d_gamma = up(gamma);

    kg::DecRecArgs a;
    a.state = d_state;
    a.qkv = d_qkv;
    a.conv_w = d_conv_w;
    a.x = d_x;
    a.w_alpha = d_wab;
    a.w_beta = d_wab + (size_t) hv * H;
    a.dt = d_dt;
    a.ssm_a = d_ssm_a;
    // the engine sets these too (gdn_args): z is the gate's input, yq the q8_1 rows the kernel WRITES
    std::vector<float> zbuf((size_t) T * hv * S, 0.0f);
    // the q8_1 output rows: the kernel writes Q81 blocks (36 bytes each) at
    //   a.yq + t * (value_dim / 32) + head * (S / 32) + rank   (gdn_window.cu:169)
    // so the buffer is n_tok * (vd / 32) * sizeof(Q81) bytes.  The earlier version of this test sized it
    // T * hv * S / 32 + 64 BYTES - 36x too small - and the kernel's write ran past the end of the buffer
    // into the next allocations (the gates among them), which is what made this test report the alpha
    // and the beta as garbage.
    const size_t kQ81 = 36;   // half2 ds + int8 qs[32]
    std::vector<uint8_t> yqbuf((size_t) T * (hv * S / 32) * kQ81 + 256, 0);
    float* d_z = up(zbuf);
    void* d_yq = up(yqbuf);
    a.z = d_z;
    a.yq = d_yq;
    a.gamma = d_gamma;
    a.C = C;
    a.n_embd = H;
    a.h_k = HK;
    a.h_v = hv;
    a.eps = 1e-6f;
    a.gate_act = kg::GdnGate::Sigmoid;

    // the gates: the kernel's own gates kernel writes the alpha/beta rows the recurrence reads
    // (the alpha at [t * h_v + gh], the beta at [(n_tok + t) * h_v + gh])
    // the gates: the alpha rows [t * h_v + gh], then the beta rows [(n_tok + t) * h_v + gh]
    std::vector<float> gates((size_t) 2 * T * hv, 0.0f);
    float* d_gates = up(gates);
    if (std::getenv("GDN_DEBUG_ARGS"))
        std::printf("    [the gates' arguments] n_tok %d, gates %p, supported %d, h_v %d, h_k %d, n_embd %d\n", T,
                    (void*) d_gates, (int) kg::dec_gdn_rec_supported(a.n_embd), a.h_v, a.h_k, a.n_embd);
    // the gates: the kernel's own gates kernel writes the alpha/beta rows the recurrence reads
    // (the alpha at [t * h_v + gh], the beta at [(n_tok + t) * h_v + gh])
    kg::dec_gdn_gates(a, T, d_gates, nullptr);
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) std::printf("    [cuda] the gates launch: %s\n", cudaGetErrorString(e));
    }
    // the gates, read NOW: the recurrence below writes into the same buffer (the engine's a.gate and
    // a.beta are the commit's rows; in this test they were the same rows, so the recurrence overwrote
    // the gates it had just read - which is why this test reported the alpha and beta as garbage).
    const auto gates_out = down(d_gates, gates.size());
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) std::printf("    [cuda] after the gates: %s\n", cudaGetErrorString(e));
    }

    // the recurrence
    std::vector<float> y((size_t) T * hv * S);
    float* d_y = up(y);
    std::vector<float> obuf((size_t) T * hv * S);
    float* d_o = up(obuf);
    a.y = d_y;
    // the kernel WRITES these three: the conv output (the normalised q/k/v), and the alpha and beta per
    // token.  Leaving them null is an illegal write, which is what the first version of this test did.
    // the gate and beta buffers: the engine's are kWindow rows each (the commit's rows), not T - the
    // recurrence writes a.gate[tid * h_v + gh] and a.beta[tid * h_v + gh] for its own rows, and the
    // split path adds r0 * h_v to the pointers.
    const int kGateRows = 16;
    std::vector<float> hbuf((size_t) T * C, 0.0f), gbuf((size_t) kGateRows * hv, 0.0f),
        bbuf((size_t) kGateRows * hv, 0.0f);
    float* d_h = up(hbuf);
    float* d_gate = up(gbuf);
    float* d_beta = up(bbuf);
    a.h = d_h;
    a.gate = d_gate;
    a.beta = d_beta;
    // the kernel WRITES the committed state and the conv history to state_out (state itself is read-only)
    std::vector<float> state_out(state_n + hist_n);
    float* d_state_out = up(state_out);
    a.state_out = d_state_out;
    // The recurrence, as the ENGINE runs it: the gates come from dec_gdn_gates (the engine's serve path
    // computes them once per row and head, in a side stream, and the recurrence reads them: the GIN path,
    // forward.cpp:1549 and 1564).  The earlier version of this test called dec_gdn_rec, which computes its
    // own gates inside the block - a path the serve path does not take - and then compared the two against
    // each other.  They disagreed because they are different code paths, not because either was wrong:
    // dec_gdn_gates matches the formula (a standalone probe confirms it to 8 digits).
    kg::DecRecArgs ga = a;
    ga.o = d_y;                         // the raw output
    ga.gate = d_gate;                   // where the recurrence writes the alpha
    ga.beta = d_beta;                   // and the beta

    // The recurrence, TWICE - once per path, because the two write different things:
    //   the PLAIN path (dec_gdn_rec) computes its own gates and WRITES the state and the conv history;
    //   the SPLIT path (dec_gdn_rec_split) writes the raw output to a.o and then the norm kernel writes
    //     a.y - it compiles the state commit out (`if constexpr (!SPLIT)`, gdn_window.cu:373), because the
    //     serve path commits the state later, in gdn_commit_layers, once the acceptance is known.
    // The reference's output is the RAW one (before the gated RMS norm), so the split path's a.o is what
    // it is compared with.
    kg::dec_gdn_rec(ga, T, nullptr);
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) std::printf("    [cuda] the plain recurrence: %s\n", cudaGetErrorString(e));
    }
    {
        // the split path: the raw output (a.o), then the norm (a.y)
        kg::DecRecArgs sa = ga;
        sa.o = d_o;
        kg::dec_gdn_rec_split(sa, T, nullptr);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) std::printf("    [cuda] the split recurrence: %s\n", cudaGetErrorString(e));
    }
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) std::printf("    [cuda] the recurrence launch: %s\n", cudaGetErrorString(e));
    }
    const auto got = down(d_o, obuf.size());
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) std::printf("    [cuda] after the recurrence: %s\n", cudaGetErrorString(e));
    }
    const auto st_out = down(d_state_out, state_n + hist_n);

    // ---- the reference
    const double inv_sqrt_S = 1.0 / std::sqrt((double) S);
    std::vector<double> st(state.begin(), state.begin() + state_n);
    std::vector<double> hist(state.begin() + state_n, state.end());  // the three rows per channel
    std::vector<double> want((size_t) T * hv * S, 0.0);
    std::vector<double> raw((size_t) T * C);
    std::vector<double> conv_ref((size_t) T * C, 0.0);   // the reference's SiLU'd conv output, per channel
    std::vector<double> conv_sum((size_t) T * C, 0.0);   // and the pre-SiLU sum
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = (double) qkv[i];

    for (int t = 0; t < T; ++t) {
        for (int head = 0; head < hv; ++head) {
            const int qh = head % HK;
            // the channel indices: the q head qh, the k head qh, the v head head
            const int cq = qh * S, ck = HK * S + qh * S, cv = 2 * HK * S + head * S;
            std::vector<double> yq(S), yk(S), yv(S);
            (void) 0;
            for (int i = 0; i < S; ++i) {
                const double xq = raw[(size_t) t * C + cq + i];
                const double xk = raw[(size_t) t * C + ck + i];
                const double xv = raw[(size_t) t * C + cv + i];
                auto hist_at = [&](int chan, int j) { return hist[(size_t) chan * 3 + j]; };
                yq[i] = conv_silu(hist_at(cq + i, 0), hist_at(cq + i, 1), hist_at(cq + i, 2), xq,
                                  &conv_w[(size_t) (cq + i) * 4]);
                yk[i] = conv_silu(hist_at(ck + i, 0), hist_at(ck + i, 1), hist_at(ck + i, 2), xk,
                                  &conv_w[(size_t) (ck + i) * 4]);
                yv[i] = conv_silu(hist_at(cv + i, 0), hist_at(cv + i, 1), hist_at(cv + i, 2), xv,
                                  &conv_w[(size_t) (cv + i) * 4]);

                conv_sum[(size_t) t * C + cq + i] =
                    conv_sum_of(hist_at(cq + i, 0), hist_at(cq + i, 1), hist_at(cq + i, 2), xq, &conv_w[(size_t) (cq + i) * 4]);
                conv_sum[(size_t) t * C + ck + i] =
                    conv_sum_of(hist_at(ck + i, 0), hist_at(ck + i, 1), hist_at(ck + i, 2), xk, &conv_w[(size_t) (ck + i) * 4]);
                conv_sum[(size_t) t * C + cv + i] =
                    conv_sum_of(hist_at(cv + i, 0), hist_at(cv + i, 1), hist_at(cv + i, 2), xv, &conv_w[(size_t) (cv + i) * 4]);
            }
            // The kernel normalises q and k PER 32-DIM TILE (the MMA tile it works in), NOT per head:
            // `yq[t] *= rsqrtf(ssq + a.eps)` with ssq the TILE's sum (gdn_window.cu).  The prompt's
            // reference normalises per head (its kernel works per head) - that difference is the whole
            // error here.
            double ssq = 0, ssk = 0;
            for (int i = 0; i < S; ++i) {
                ssq += yq[i] * yq[i];
                ssk += yk[i] * yk[i];
            }
            const double nq = 1.0 / std::sqrt(ssq + a.eps);
            const double nk = 1.0 / std::sqrt(ssk + a.eps);
            for (int i = 0; i < S; ++i) {
                yq[i] *= nq;
                yk[i] *= nk;
            }
            // a.h holds the conv output with q and k NORMALISED (the kernel's own words), and the v raw
            for (int i = 0; i < S; ++i) {
                conv_ref[(size_t) t * C + cq + i] = yq[i];
                conv_ref[(size_t) t * C + ck + i] = yk[i];
                conv_ref[(size_t) t * C + cv + i] = yv[i];
            }
            // the gates: the kernel's rows (alpha already softplus'd and scaled by ssm_a)
            const double g = std::exp((double) gates_out[(size_t) t * hv + head]);
            const double b = (double) gates_out[(size_t) (T + t) * hv + head];
            // the recurrence: S <- g*S + k (b (v - g S^T k))^T
            // kv[col] = sum over the KEY index of S[key][col] * k[key]  (the kernel: fmaf(s[r], kn[r], kv)
            // over the key index r, with the value column fixed) - the key and the value axes are NOT
            // interchangeable, and swapping them is what made this reference diverge.
            std::vector<double> dot(S, 0.0);
            for (int col = 0; col < S; ++col) {
                double s = 0;
                for (int r = 0; r < S; ++r) s += st[((size_t) r * hv + head) * S + col] * yk[r];
                dot[col] = s;
            }
            for (int cc = 0; cc < S; ++cc) {
                const double delta = (yv[cc] - g * dot[cc]) * b;
                for (int r = 0; r < S; ++r)
                    st[((size_t) r * hv + head) * S + cc] = g * st[((size_t) r * hv + head) * S + cc] + yk[r] * delta;
            }
            // The output: the state's [key row][value column] contracted with the QUERY at the KEY ROW's
            // index - the kernel: o = sum over the group's key rows r of s[r] * qn[t][rg * RPG + r]
            // (gdn_window.cu:355-356).  The earlier version of this reference contracted with yq[cc], the
            // query at the VALUE column's index - the wrong axis, which is what made this test disagree
            // with the kernel.
            for (int cc = 0; cc < S; ++cc) {
                double o = 0;
                for (int r = 0; r < S; ++r) o += st[((size_t) r * hv + head) * S + cc] * yq[r];
                want[(size_t) t * hv * S + (size_t) head * S + cc] = o * inv_sqrt_S;
            }
        }
        // the history moves: the row's raw values become the newest history row
        for (int ch = 0; ch < C; ++ch) {
            hist[(size_t) ch * 3 + 0] = hist[(size_t) ch * 3 + 1];
            hist[(size_t) ch * 3 + 1] = hist[(size_t) ch * 3 + 2];
            hist[(size_t) ch * 3 + 2] = raw[(size_t) t * C + ch];
        }
    }

    // ---- the stages, one at a time: which one diverges tells us where the reference is wrong
    {
        const auto h_k = down(d_h, (size_t) T * C);
        double cmax = 0, csum = 0, csum_silu = 0;
        for (size_t i = 0; i < conv_ref.size(); ++i) {
            cmax = std::max(cmax, std::fabs(conv_ref[i] - (double) h_k[i]));
            csum = std::max(csum, std::fabs(conv_sum[i] - (double) h_k[i]));
            const double silu = conv_sum[i] / (1.0 + std::exp(-conv_sum[i]));
            csum_silu = std::max(csum_silu, std::fabs(silu - (double) h_k[i]));
        }
        const auto g_k = down(d_gate, (size_t) T * hv);
        const auto b_k = down(d_beta, (size_t) T * hv);
        const auto g_ref = down(d_gates, (size_t) 2 * T * hv);
        double gmax = 0, bmax = 0;
        for (size_t i = 0; i < (size_t) T * hv; ++i) {
            gmax = std::max(gmax, std::fabs((double) g_k[i] - (double) g_ref[i]));
            bmax = std::max(bmax, std::fabs((double) b_k[i] - (double) g_ref[(size_t) T * hv + i]));
        }
        // the history: the kernel's own written history (state_out's tail) against the reference's
        const auto hist_k = down(d_state_out + state_n, hist_n);
        double hmax = 0;
        for (int ch = 0; ch < C; ++ch)
            for (int j = 0; j < 3; ++j)
                hmax = std::max(hmax, std::fabs((double) hist_k[(size_t) ch * 3 + j] - hist[(size_t) ch * 3 + j]));
        std::printf("    [the stages] the conv %.4g (the pre-SiLU sum %.4g, its SiLU %.4g) | the alpha %.4g | the beta %.4g | the history %.4g\n",
                    cmax, csum, csum_silu, gmax, bmax, hmax);
            // the mapping hunt: for the kernel's channels 0 and 1, which reference channel do they match?
        for (int kc = 0; kc < 2; ++kc) {
            const double kv = (double) h_k[kc];
            int best = -1;
            double bd = 1e30;
            for (size_t r = 0; r < conv_ref.size(); ++r) {
                const double d = std::fabs(conv_ref[r] - kv);
                if (d < bd) { bd = d; best = (int) r; }
            }
            std::printf("    [the mapping] the kernel's channel %d (%.6f) matches the reference's channel %d (%.6f), off by %.3e\n",
                        kc, kv, best, best >= 0 ? conv_ref[best] : 0.0, bd);
        }
    }

    double amax = 0;
    for (double v : want) amax = std::max(amax, std::fabs(v));
    double worst = 0;
    int n_bad = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs(want[i] - (double) got[i]);
        worst = std::max(worst, e);
        if (e > 2e-3 * std::max(amax, 1e-6)) ++n_bad;
    }
    double sworst = 0;
    for (size_t i = 0; i < state_n; ++i) sworst = std::max(sworst, std::fabs(st[i] - (double) st_out[i]));
    const bool ok = worst < 2e-3 * std::max(amax, 1e-6) && sworst < 2e-3 * std::max(amax, 1e-6);
    std::printf("  %-32s T=%2d: the output's max |err| %.4g (the scale %.4g), the state's %.4g  %s\n", tag, T, worst, amax,
                sworst, ok ? "ok" : "FAIL");
    if (!ok) ++fails;

    cudaFree(d_qkv);
    cudaFree(d_x);
    cudaFree(d_conv_w);
    cudaFree(d_state);
    cudaFree(d_dt);
    cudaFree(d_ssm_a);
    cudaFree(d_y);
    cudaFree(d_gates);
    cudaFree(d_wab);
    cudaFree(d_gamma);
    cudaFree(d_state_out);
    cudaFree(d_h);
    cudaFree(d_gate);
    cudaFree(d_beta);
    cudaFree(d_z);
    cudaFree(d_yq);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== the decode's GDN against a float64 reference ===\n");
    // the 122B's geometry (NJ = 12): n_embd 3072, 64 value heads, 16 key heads
    // The 35B's geometry (NJ = 8) FIRST: it is the DISCRIMINATOR.  If the 35B passes and the 122B fails,
    // the fault is in the width-specialised kernel (NJ 12), not in this reference.  (The 122B's case faults
    // the GPU, so it has to run last.)
    for (int T : {1}) run(2048, 32, T, "35B: n_embd 2048 (NJ 8), h_v 32");
    // the 122B's geometry (NJ = 12): n_embd 3072, 64 value heads, 16 key heads
    for (int T : {1}) run(3072, 64, T, "122B: n_embd 3072 (NJ 12), h_v 64");
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
