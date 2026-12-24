// tests/kernels/mx_vhead_parity.cpp - the shared two-stage MXFP8 verify head (mx_vhead) against native_mxfp8_mmvq and
// a CPU reference, for n_in in {2048, 3072, 4096}, on random MXFP8 rows scaled to a head's logit spread and quantized
// random columns, 1..64 columns:
//   - the copy: a CPU fit of the dequantized rows gives the same levels and scales;
//   - the rows near each column's top are exact (the bits of native_mxfp8_mmvq), every other row is the CPU score of
//     the copy, and the argmax and top-64 match the exact reference;
//   - every column is bitwise the column computed alone, at every width;
//   - with the first k columns marked discarded (`col_from`), the others keep the full call's bits and the first k
//     their approximate scores; with every column discarded nothing is written, and the next call is exact again;
//   - with a `depth`, every row within it of the column's best is exact too and the others keep their bits;
//   - CUDA Graph capture and repeated replay match eager mx_vhead bit-for-bit;
//   - with a column stride ld_y > n_out (a vocab shard writing straight into the full logits: a gap after each column,
//     and the second half of a 2 n_out stride), every column is the contiguous call's bits and nothing outside the
//     columns' rows is written, also when col_from discards every column;
//   - the split stages (mx_vhead_score, mx_vhead_rescore) are mx_vhead's bits; over two row shards with each shard's
//     cutoffs raised to the shards' maximum, a row is rescored exactly iff its approximate logit reaches the raised
//     cutoff, every row the whole head's top 64 can come from is exact, the argmax holds, the scratch is left zeroed
//     but for the cutoffs and a repeat gives the same bits;
//   - at full vocabulary size, adversarial masks against the dense product and sampled CPU dots;
//   - on two cards, tp_allmax_f32 gives both ranks fmaxf(rank 0's, rank 1's) bitwise, over P2P and host memory;
// for two sets of columns: all at a head's spread, and with flat columns (a small spread puts most rows within the
// margin, as a prompt row folded into a window can); then a cold microbench of both kernels per set.
//   mx_vhead_parity [rows] [iters] [n_in] [spread|flat|masks]     (iters 0: no microbench, e.g. under compute-sanitizer)
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/tp_allreduce.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

constexpr int kMxBlk = 132;  // 4 UE8M0 scales + 128 E4M3 codes

float ue8m0_cpu(uint8_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    if (u == 0u) bits = 0x00400000u;
    if (u == 0xFFu) bits = 0u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float e4m3_cpu(uint8_t c) {
    if ((c & 0x7Fu) == 0x7Fu) return 0.0f;  // NaN code; generator avoids 0x7F/0xFF
    const float sign = (c & 0x80u) ? -1.0f : 1.0f;
    const int exp = (c >> 3) & 0xF;
    const int man = c & 0x7;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
    return sign * std::ldexp(static_cast<float>(8 + man), exp - 10);
}

uint8_t f32_to_e4m3_cpu(float v) {
    const uint8_t sign = v < 0.0f ? 0x80u : 0x00u;
    const float av = std::min(448.0f, std::fabs(v));
    if (av < 0.0009765625f) return sign;
    uint32_t bits = 0u;
    std::memcpy(&bits, &av, sizeof(bits));
    const int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -6) {
        const int man = std::min(7, std::max(0, static_cast<int>(std::lround(std::ldexp(av, 9)))));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(man));
    }
    const int e4 = exp_unbiased + 7;
    const int man = static_cast<int>(((bits >> 20) & 7u) + ((bits >> 19) & 1u));
    int code = (e4 << 3) + man;
    if (code > 126) code = 126;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
}

void dequant_row(const uint8_t* row, int qpr, float* out) {
    for (int q = 0; q < qpr; ++q) {
        const uint8_t* bp = row + static_cast<size_t>(q) * kMxBlk;
        for (int g = 0; g < 4; ++g) {
            const float sc = ue8m0_cpu(bp[g]);
            const uint8_t* qs = bp + 4 + g * 32;
            float* y = out + static_cast<size_t>(q) * 128 + static_cast<size_t>(g) * 32;
            for (int l = 0; l < 32; ++l) y[l] = sc * e4m3_cpu(qs[l]);
        }
    }
}

// Compare both rescore schedules to a dense product, masking it on the host. A device zero for
// col_from starts at the same column through the general path. Check the padding on both sides.
int rescore_cases(const void* w, const void* xq, float* y0, float* y1, float* ys, int* from, void* scratch,
                  cudaStream_t s, int rows, int n_in, const std::vector<uint8_t>& weights,
                  const std::vector<int8_t>& q, const std::vector<float>& scales) {
    constexpr int pad = 16;
    const int n = 4 * rows;
    std::vector<float> exact(n), data(n + 2 * pad), ref(data.size()), got(data.size()), dq(n_in);
    ck(cudaMemsetAsync(from, 0, sizeof(int), s), "column zero");
    k::native_mxfp8_mmvq(w, xq, y0, n_in, rows, 4, s);
    ck(cudaMemcpy(exact.data(), y0, n * sizeof(float), cudaMemcpyDeviceToHost), "dense product");

    double max_abs = 0, max_rel = 0;
    int bad = 0;
    for (int r = 0; r < rows; r += std::max(1, rows / 512)) {
        dequant_row(weights.data() + static_cast<size_t>(r) * (n_in / 128) * kMxBlk, n_in / 128, dq.data());
        for (int c = 0; c < 4; ++c) {
            double cpu = 0;
            for (int i = 0; i < n_in; ++i) {
                const int j = c * n_in + i;
                cpu += static_cast<double>(dq[i]) * q[j] * scales[j / 32];
            }
            const double err = std::fabs(exact[c * rows + r] - cpu);
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err / std::max(1e-12, std::fabs(cpu)));
            bad += !(err <= 1e-4 * (1 + std::fabs(cpu)));
        }
    }

    std::mt19937 rng(29);
    const float cut[4] = {0.0f, -0.0f, 0.5f, -0.5f};
    ck(cudaMemcpy(k::mx_vhead_cutoffs(scratch), cut, sizeof(cut), cudaMemcpyHostToDevice), "mask cutoffs");
    for (int nc : {2, 3, 4}) {
        auto run = [&] {
            k::mx_vhead_rescore(w, xq, y1 + pad, n_in, rows, nc, scratch, s, from);
            k::mx_vhead_rescore(w, xq, ys + pad, n_in, rows, nc, scratch, s);
        };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "start rescore");
        run();
        ck(cudaStreamEndCapture(s, &graph), "end rescore");
        ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "instantiate rescore");
        ck(cudaGraphDestroy(graph), "destroy rescore");
        const size_t bytes = (nc * rows + 2 * pad) * sizeof(float);
        for (int mode = 0; mode < 10; ++mode) {
            std::fill(data.begin(), data.end(), -17.0f);
            for (int c = 0; c < nc; ++c) {
                for (int r = 0; r < rows; ++r) {
                    bool hit = false;
                    switch (mode) {
                        case 0: break;  // no rows
                        case 1: hit = true; break;  // every score tied at its cutoff
                        case 2: hit = r % nc == c; break;  // disjoint columns with a full union
                        case 3: hit = r == 0 || r == rows - 1; break;
                        case 4: hit = r >= 1024 && r < 4096; break;
                        case 5:
                        case 6:
                        case 7: hit = r < 256 * 32 && r % 32 < mode + 10; break;  // 15, 16 or 17 per list
                        case 8: hit = (rng() & 31u) == 0; break;
                        case 9: hit = (r / 32) % 256 == r / (256 * 32); break;  // fill one rotated list
                    }
                    if (hit) data[pad + c * rows + r] = mode == 1 ? cut[c] : 1.0f;
                }
            }
            for (bool replay : {false, true}) {
                const int prior = bad;
                ck(cudaMemcpyAsync(y1, data.data(), bytes, cudaMemcpyHostToDevice, s), "general seed");
                ck(cudaMemcpyAsync(ys, data.data(), bytes, cudaMemcpyHostToDevice, s), "rescore seed");
                if (replay) ck(cudaGraphLaunch(exec, s), "replay rescore");
                else run();
                ck(cudaMemcpy(ref.data(), y1, bytes, cudaMemcpyDeviceToHost), "general output");
                ck(cudaMemcpy(got.data(), ys, bytes, cudaMemcpyDeviceToHost), "rescore output");
                bad += std::memcmp(ref.data(), got.data(), bytes) != 0;
                for (int i = -pad; i < nc * rows + pad; ++i) {
                    const float v = data[pad + i];
                    const float want = i >= 0 && i < nc * rows && v >= cut[i / rows] ? exact[i] : v;
                    bad += std::memcmp(&got[pad + i], &want, sizeof(float)) != 0;
                }
                if (bad != prior)
                    std::fprintf(stderr, "rescore mask %d width %d replay %d: %d differences\n", mode, nc, replay, bad - prior);
            }
        }
        ck(cudaGraphExecDestroy(exec), "free rescore");
    }
    std::printf("rescore masks: %d bad, dense vs CPU max abs %.7g rel %.7g\n", bad, max_abs, max_rel);
    return bad != 0;
}

int level(float w, float sh) {
    if (sh == 0.0f) return 2;   // A rounded-zero step reconstructs every level as zero.
    return std::min(3, std::max(0, static_cast<int>(std::floor(w / sh + 2.0f))));
}

// head_proxy.cuh's fit_group<true> on the CPU: the levels and the stored scale.
float fit_group(const float* w, int* q) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * static_cast<float>(t));
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = (static_cast<float>(level(w[l], sh)) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        q[l] = level(w[l], sh);
        ww += w[l] * w[l];
        wr += w[l] * (static_cast<float>(q[l]) - 1.5f) * sh;
    }
    return wr > 0.0f ? __half2float(__float2half(sh * std::sqrt(ww / wr))) : sh;
}

// The copy's level and scale of (row, group, l) as mx_vhead.cu lays them out.
struct Copy {
    const std::vector<uint32_t>& w;
    const std::vector<__half>& s;
    int vq;
    int lvl(int64_t row, int g, int l) const {
        const size_t tile = static_cast<size_t>(row >> 4);
        const int rr = static_cast<int>(row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        const int half = l / 16, t = (l % 16) / 4, bb = l % 4;
        const uint32_t word = w[((tile * static_cast<size_t>(vq) + static_cast<size_t>(q)) * 32 +
                                 static_cast<size_t>(gg * 4 + t)) *
                                    4 +
                                static_cast<size_t>(kk)];
        return static_cast<int>((word >> (8 * bb + 2 * (2 * half + hi8))) & 3u);
    }
    float scale(int64_t row, int g) const {
        const size_t tile = static_cast<size_t>(row >> 4);
        const int rr = static_cast<int>(row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        return __half2float(s[(((tile * static_cast<size_t>(vq) + static_cast<size_t>(q)) * 8 +
                                static_cast<size_t>(gg)) *
                                   4 +
                               static_cast<size_t>(kk)) *
                                  2 +
                              static_cast<size_t>(hi8)]);
    }
};

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

// tp_allmax_f32 on cards 0 and 1 over each link they have: both ranks get fmaxf(rank 0's, rank 1's) bitwise, through
// more epochs than the ring has slots, at 1, 37 and 64 floats with infinities and signed zeros.
int allmax_pair_test() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 2) {
        std::printf("tp_allmax_f32: fewer than two cards, skipped\n");
        return 0;
    }
    int fail = 0;
    for (const char* force : {"p2p", "host"}) {
        k::TpLink link = k::TpLink::P2P;
        std::string err;
        if (!k::tp_link_choose(0, 1, force, link, err)) {
            std::printf("tp_allmax_f32 %s: skipped (%s)\n", force, err.c_str());
            continue;
        }
        k::TpSync pair[2];
        if (!k::tp_sync_alloc(pair, 0, 1, 1024, 0, link, err)) {
            std::fprintf(stderr, "tp_allmax_f32 %s: tp_sync_alloc: %s\n", force, err.c_str());
            return 1;
        }
        float* d[2] = {};
        cudaStream_t st[2] = {};
        for (int r = 0; r < 2; ++r) {
            ck(cudaSetDevice(r), "allmax dev");
            ck(cudaMalloc(&d[r], 64 * 4), "allmax buf");
            ck(cudaStreamCreate(&st[r]), "allmax stream");
        }
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        long bad = 0;
        for (int rep = 0; rep < 11; ++rep) {
            const int n = rep % 3 == 0 ? 64 : rep % 3 == 1 ? 1 : 37;
            std::vector<float> h[2] = {std::vector<float>(64), std::vector<float>(64)}, out[2] = {h[0], h[1]};
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 64; ++i) h[r][(size_t) i] = nd(rng);
            h[0][1] = -INFINITY, h[1][2] = -INFINITY, h[0][3] = -INFINITY, h[1][3] = -INFINITY;
            h[0][4] = 0.0f, h[1][4] = -0.0f, h[0][5] = -0.0f, h[1][5] = 0.0f;
            for (int r = 0; r < 2; ++r) {
                ck(cudaSetDevice(r), "allmax dev");
                ck(cudaMemcpy(d[r], h[r].data(), 64 * 4, cudaMemcpyHostToDevice), "allmax up");
            }
            for (int r = 0; r < 2; ++r) {
                ck(cudaSetDevice(r), "allmax dev");
                k::tp_allmax_f32(d[r], n, pair[r], st[r]);
            }
            for (int r = 0; r < 2; ++r) {
                ck(cudaSetDevice(r), "allmax dev");
                ck(cudaStreamSynchronize(st[r]), "allmax sync");
                ck(cudaMemcpy(out[r].data(), d[r], 64 * 4, cudaMemcpyDeviceToHost), "allmax down");
            }
            for (int i = 0; i < 64; ++i) {
                const size_t u = (size_t) i;
                if (i >= n) {   // past n: untouched
                    bad += f32_bits(out[0][u]) != f32_bits(h[0][u]) || f32_bits(out[1][u]) != f32_bits(h[1][u]);
                    continue;
                }
                // the same bits on both ranks (a signed zero included), the larger value
                bad += f32_bits(out[0][u]) != f32_bits(out[1][u]) || out[0][u] != std::fmax(h[0][u], h[1][u]);
            }
        }
        const bool timed_out = k::tp_sync_timed_out(pair[0]) || k::tp_sync_timed_out(pair[1]);
        std::printf("tp_allmax_f32 %-4s: %ld bad  %s\n", force, bad, bad || timed_out ? "FAIL" : "OK");
        fail |= bad != 0 || timed_out;
        for (int r = 0; r < 2; ++r) {
            ck(cudaSetDevice(r), "allmax dev");
            ck(cudaFree(d[r]), "allmax free");
            ck(cudaStreamDestroy(st[r]), "allmax stream free");
        }
        k::tp_sync_free(pair);
    }
    ck(cudaSetDevice(0), "allmax dev 0");
    return fail;
}
}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) / 16 * 16 : 65536;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 20;
    int n_in = 3072;
    std::string only;
    for (int a = 3; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg == "spread" || arg == "flat" || arg == "masks") only = arg;
        else n_in = std::atoi(argv[a]);
    }
    if (!k::mx_vhead_supported(n_in, rows, 1) || (only == "masks" && (n_in != 3072 || rows != 262144))) {
        std::fprintf(stderr, "unsupported shape n_in=%d rows=%d\n", n_in, rows);
        return 2;
    }
    const int qpr = n_in / 128;
    const int xblk = n_in / 32;
    const int vq = qpr;
    const int MT = k::kMxVheadMaxCols;
    const size_t wbytes = static_cast<size_t>(rows) * static_cast<size_t>(qpr) * kMxBlk;

    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> hw(wbytes);
    // Populate realistic Gaussian-quantized MXFP8 blocks (shared UE8M0 scale per 32 weights, quantized E4M3 codes).
    float grp_w[32];
    for (size_t b = 0; b < static_cast<size_t>(rows) * static_cast<size_t>(qpr); ++b) {
        uint8_t* bp = &hw[b * kMxBlk];
        for (int g = 0; g < 4; ++g) {
            float amax = 1e-6f;
            for (int l = 0; l < 32; ++l) {
                grp_w[l] = nd(rng) * 0.04f;
                amax = std::max(amax, std::fabs(grp_w[l]));
            }
            const int exp = std::min(254, std::max(1, static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127));
            bp[g] = static_cast<uint8_t>(exp);
            const float inv_sc = 1.0f / ue8m0_cpu(bp[g]);
            for (int l = 0; l < 32; ++l) bp[4 + g * 32 + l] = f32_to_e4m3_cpu(grp_w[l] * inv_sc);
        }
    }

    void *w = nullptr, *xq = nullptr, *proxy = nullptr, *scratch = nullptr;
    float *x = nullptr, *y0 = nullptr, *y1 = nullptr, *ys = nullptr;
    ck(cudaMalloc(&w, wbytes), "w");
    ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up");

    std::vector<float> hx(static_cast<size_t>(MT) * static_cast<size_t>(n_in));
    for (auto& v : hx) v = nd(rng);
    ck(cudaMalloc(&x, hx.size() * 4), "x");
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
    const std::vector<float> hx0 = hx;

    ck(cudaMalloc(&xq, k::native_q8_1_bytes(n_in, MT)), "xq");
    ck(cudaMalloc(&y0, static_cast<size_t>(MT) * static_cast<size_t>(rows) * 4), "y0");
    ck(cudaMalloc(&y1, static_cast<size_t>(MT) * static_cast<size_t>(rows) * 4), "y1");
    const size_t ys_floats = 2 * static_cast<size_t>(MT) * static_cast<size_t>(rows) + 64;
    ck(cudaMalloc(&ys, ys_floats * 4), "ys");

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    k::native_quantize_q8_1(x, xq, n_in, MT, s);

    // Shift block exponents so column 0's logits have a realistic head spread (sd ~ 4).
    {
        k::native_mxfp8_mmvq(w, xq, y0, n_in, rows, 1, s);
        std::vector<float> l0(static_cast<size_t>(rows));
        ck(cudaMemcpy(l0.data(), y0, l0.size() * 4, cudaMemcpyDeviceToHost), "l0");
        double m1 = 0, m2 = 0;
        for (float v : l0) {
            m1 += v;
            m2 += static_cast<double>(v) * v;
        }
        const double sd = std::sqrt(std::max(1e-12, m2 / rows - (m1 / rows) * (m1 / rows)));
        const int delta_exp = static_cast<int>(std::lround(std::log2(4.0 / sd)));
        if (delta_exp != 0) {
            for (size_t b = 0; b < static_cast<size_t>(rows) * static_cast<size_t>(qpr); ++b) {
                uint8_t* bp = &hw[b * kMxBlk];
                for (int g = 0; g < 4; ++g) {
                    const int ne = std::min(254, std::max(1, static_cast<int>(bp[g]) + delta_exp));
                    bp[g] = static_cast<uint8_t>(ne);
                }
            }
            ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up2");
        }
    }

    const size_t pb = k::mx_vproxy_bytes(n_in, rows);
    ck(cudaMalloc(&proxy, pb), "proxy");
    ck(cudaMalloc(&scratch, k::mx_vhead_scratch_bytes()), "scratch");
    ck(cudaMemset(scratch, 0, k::mx_vhead_scratch_bytes()), "scratch0");
    k::mx_vproxy_pack(w, n_in, rows, proxy, s);
    // two row shards for the split stages, [0, hs[0]) and [hs[0], rows): each its own copy and scratch
    const int hs[2] = {rows / 32 * 16, rows - rows / 32 * 16};
    const bool split_on = hs[0] >= 16;
    const void* sw[2] = {w, static_cast<const char*>(w) + static_cast<size_t>(hs[0]) * static_cast<size_t>(qpr) * kMxBlk};
    void* sproxy[2] = {};
    void* sscr[2] = {};
    for (int sh = 0; sh < 2 && split_on; ++sh) {
        ck(cudaMalloc(&sproxy[sh], k::mx_vproxy_bytes(n_in, hs[sh])), "shard proxy");
        ck(cudaMalloc(&sscr[sh], k::mx_vhead_scratch_bytes()), "shard scratch");
        ck(cudaMemset(sscr[sh], 0, k::mx_vhead_scratch_bytes()), "shard scratch0");
        k::mx_vproxy_pack(sw[sh], n_in, hs[sh], sproxy[sh], s);
    }
    ck(cudaStreamSynchronize(s), "pack");
    int fail = 0;

    // Verify the packed 2-bit copy against the CPU fit.
    const size_t lv_words = static_cast<size_t>(rows) / 16 * static_cast<size_t>(vq) * 32 * 4;
    std::vector<uint32_t> hwq(lv_words);
    std::vector<__half> hsc(static_cast<size_t>(rows) / 16 * static_cast<size_t>(vq) * 8 * 8);
    ck(cudaMemcpy(hwq.data(), proxy, lv_words * 4, cudaMemcpyDeviceToHost), "copy w");
    ck(cudaMemcpy(hsc.data(), static_cast<char*>(proxy) + lv_words * 4, hsc.size() * 2, cudaMemcpyDeviceToHost),
       "copy s");
    const Copy cp{hwq, hsc, vq};
    {
        std::vector<float> dq(static_cast<size_t>(n_in));
        int q[32];
        long lv_bad = 0, sc_bad = 0, n_lv = 0;
        for (int r = 0; r < rows; r += std::max(1, rows / 3000)) {
            dequant_row(&hw[static_cast<size_t>(r) * static_cast<size_t>(qpr) * kMxBlk], qpr, dq.data());
            for (int g = 0; g < xblk; ++g) {
                const float sc = fit_group(&dq[static_cast<size_t>(g) * 32], q);
                sc_bad += std::fabs(sc - cp.scale(r, g)) > 1e-3f * std::fabs(sc);
                for (int l = 0; l < 32; ++l) lv_bad += q[l] != cp.lvl(r, g, l);
                n_lv += 32;
            }
        }
        std::printf("n_in %d rows %d copy: %ld of %ld levels and %ld scales differ from the CPU fit\n", n_in, rows,
                    lv_bad, n_lv, sc_bad);
        if (lv_bad > n_lv / 1000 || sc_bad > n_lv / 32 / 100) fail = 1;
    }

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    void* flush = nullptr;
    ck(cudaMalloc(&flush, 256u << 20), "flush");
    int* d_cf = nullptr;
    ck(cudaMalloc(&d_cf, sizeof(int)), "col_from");

    const std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 32, 40, 64};
    auto run_set = [&](const char* set, const float* scale) {
        for (int c = 0; c < MT; ++c)
            for (int i = 0; i < n_in; ++i)
                hx[static_cast<size_t>(c) * static_cast<size_t>(n_in) + static_cast<size_t>(i)] =
                    hx0[static_cast<size_t>(c) * static_cast<size_t>(n_in) + static_cast<size_t>(i)] * scale[c & 7];
        ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x set");
        k::native_quantize_q8_1(x, xq, n_in, MT, s);
        ck(cudaStreamSynchronize(s), "quantize");

        std::vector<int8_t> hq(static_cast<size_t>(MT) * static_cast<size_t>(n_in));
        std::vector<float> hd(static_cast<size_t>(MT) * static_cast<size_t>(xblk));
        {
            std::vector<uint8_t> raw(k::native_q8_1_bytes(n_in, MT));
            ck(cudaMemcpy(raw.data(), xq, raw.size(), cudaMemcpyDeviceToHost), "xq down");
            for (int b = 0; b < MT * xblk; ++b) {
                __half dh;
                std::memcpy(&dh, &raw[static_cast<size_t>(b) * 36], 2);
                hd[static_cast<size_t>(b)] = __half2float(dh);
                std::memcpy(&hq[static_cast<size_t>(b) * 32], &raw[static_cast<size_t>(b) * 36 + 4], 32);
            }
        }
        if (only == "masks" || (only.empty() && rows == 262144 && n_in == 3072 && std::strcmp(set, "spread") == 0)) {
            fail |= rescore_cases(w, xq, y0, y1, ys, d_cf, scratch, s, rows, n_in, hw, hq, hd);
            if (only == "masks") return;
        }
        std::vector<float> approx(static_cast<size_t>(MT) * static_cast<size_t>(rows));
        {
            std::vector<int> lv(static_cast<size_t>(n_in));
            std::vector<float> sc(static_cast<size_t>(xblk));
            std::vector<long> sq(static_cast<size_t>(MT) * static_cast<size_t>(xblk), 0);
            for (int c = 0; c < MT; ++c)
                for (int i = 0; i < n_in; ++i)
                    sq[static_cast<size_t>(c) * static_cast<size_t>(xblk) + static_cast<size_t>(i / 32)] +=
                        hq[static_cast<size_t>(c) * static_cast<size_t>(n_in) + static_cast<size_t>(i)];
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < xblk; ++g) {
                    sc[static_cast<size_t>(g)] = cp.scale(r, g);
                    for (int l = 0; l < 32; ++l) lv[static_cast<size_t>(g) * 32 + static_cast<size_t>(l)] = cp.lvl(r, g, l);
                }
                for (int c = 0; c < MT; ++c) {
                    double acc = 0;
                    const int8_t* qc = &hq[static_cast<size_t>(c) * static_cast<size_t>(n_in)];
                    for (int g = 0; g < xblk; ++g) {
                        int p = 0;
                        for (int l = 0; l < 32; ++l) p += lv[static_cast<size_t>(g) * 32 + static_cast<size_t>(l)] * qc[g * 32 + l];
                        acc += static_cast<double>(sc[static_cast<size_t>(g)]) *
                               static_cast<double>(hd[static_cast<size_t>(c) * static_cast<size_t>(xblk) + static_cast<size_t>(g)]) *
                               (static_cast<double>(p) -
                                1.5 * static_cast<double>(sq[static_cast<size_t>(c) * static_cast<size_t>(xblk) + static_cast<size_t>(g)]));
                    }
                    approx[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                        static_cast<float>(acc);
                }
            }
        }

        const size_t xcol = k::native_q8_1_bytes(n_in, 1);
        std::vector<float> alone(static_cast<size_t>(MT) * static_cast<size_t>(rows));
        for (int c = 0; c < MT; ++c) {
            k::mx_vhead(proxy, w, static_cast<const char*>(xq) + static_cast<size_t>(c) * xcol, y1, n_in, rows, 1,
                        scratch, s);
            ck(cudaMemcpy(&alone[static_cast<size_t>(c) * static_cast<size_t>(rows)], y1,
                          static_cast<size_t>(rows) * 4, cudaMemcpyDeviceToHost),
               "alone");
        }

        for (int nc : widths) {
            k::native_mxfp8_mmvq(w, xq, y0, n_in, rows, nc, s);
            k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
            ck(cudaStreamSynchronize(s), "sync");

            std::vector<float> a(static_cast<size_t>(nc) * static_cast<size_t>(rows));
            std::vector<float> b(static_cast<size_t>(nc) * static_cast<size_t>(rows));
            ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "b");

            long width_bad = 0;
            for (int c = 0; c < nc; ++c)
                width_bad += std::memcmp(&alone[static_cast<size_t>(c) * static_cast<size_t>(rows)],
                                         &b[static_cast<size_t>(c) * static_cast<size_t>(rows)],
                                         static_cast<size_t>(rows) * 4) != 0;

            long missed = 0, off_cpu = 0, n_exact = 0, argmax_bad = 0;
            double max_dev = 0;
            for (int c = 0; c < nc; ++c) {
                const float* ap = &approx[static_cast<size_t>(c) * static_cast<size_t>(rows)];
                const float* ac = &a[static_cast<size_t>(c) * static_cast<size_t>(rows)];
                const float* bc = &b[static_cast<size_t>(c) * static_cast<size_t>(rows)];
                std::vector<float> srt(ap, ap + rows);
                std::nth_element(srt.begin(), srt.begin() + 63, srt.end(), std::greater<float>());
                const float must = srt[63] - 3.99f;
                int am = 0, bm = 0;
                for (int r = 0; r < rows; ++r) {
                    const bool exact = std::memcmp(&ac[r], &bc[r], 4) == 0;
                    n_exact += exact;
                    if (ap[r] >= must && !exact) ++missed;
                    if (!exact) {
                        const double dv = std::fabs(static_cast<double>(bc[r]) - static_cast<double>(ap[r]));
                        max_dev = std::max(max_dev, dv);
                        off_cpu += dv > 2e-3 * (1.0 + std::fabs(static_cast<double>(ap[r])));
                    }
                    if (ac[r] > ac[am]) am = r;
                    if (bc[r] > bc[bm]) bm = r;
                }
                argmax_bad += am != bm;
            }
            const double avg_exact = static_cast<double>(n_exact) / nc;

            long skip_bad = 0;
            if (nc == 4 || nc == 8 || nc == 9 || nc == 16 || nc == 40 || nc == 64) {
                const int kk = nc == 9 ? 8 : nc == 16 ? 10 : nc == 40 ? 21 : nc / 2;
                const int all = nc;
                ck(cudaMemcpy(d_cf, &kk, sizeof(int), cudaMemcpyHostToDevice), "col_from k");
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip k");
                std::vector<float> cbuf(static_cast<size_t>(nc) * static_cast<size_t>(rows));
                ck(cudaMemcpy(cbuf.data(), y1, cbuf.size() * 4, cudaMemcpyDeviceToHost), "c");
                skip_bad += std::memcmp(&cbuf[static_cast<size_t>(kk) * static_cast<size_t>(rows)],
                                        &b[static_cast<size_t>(kk) * static_cast<size_t>(rows)],
                                        static_cast<size_t>(nc - kk) * static_cast<size_t>(rows) * 4) != 0;
                for (int col = 0; col < kk; ++col)
                    for (int r = 0; r < rows; ++r) {
                        const double ap = approx[static_cast<size_t>(col) * static_cast<size_t>(rows) + static_cast<size_t>(r)];
                        skip_bad += std::fabs(static_cast<double>(cbuf[static_cast<size_t>(col) * static_cast<size_t>(rows) +
                                                                       static_cast<size_t>(r)]) -
                                              ap) > 2e-3 * (1.0 + std::fabs(ap));
                    }
                ck(cudaMemcpy(d_cf, &all, sizeof(int), cudaMemcpyHostToDevice), "col_from all");
                ck(cudaMemset(y1, 0xff, static_cast<size_t>(nc) * static_cast<size_t>(rows) * 4), "sentinel");
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip all");
                std::vector<uint32_t> u(static_cast<size_t>(nc) * static_cast<size_t>(rows));
                ck(cudaMemcpy(u.data(), y1, u.size() * 4, cudaMemcpyDeviceToHost), "u");
                for (uint32_t v : u) skip_bad += v != 0xffffffffu;
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaStreamSynchronize(s), "after skip");
                ck(cudaMemcpy(cbuf.data(), y1, cbuf.size() * 4, cudaMemcpyDeviceToHost), "c2");
                skip_bad += std::memcmp(cbuf.data(), b.data(), cbuf.size() * 4) != 0;
            }

            // To a depth (a min_p list with no top_k): every row within it of the best is exact, by the exact logits and
            // by the copy's less the margin, and every other row is the full call's or its exact bits.
            long depth_bad = 0;
            for (float depth : {7.0f, 12.0f}) {
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, nullptr, 0, depth);
                ck(cudaStreamSynchronize(s), "depth");
                std::vector<float> d(b.size());
                ck(cudaMemcpy(d.data(), y1, d.size() * 4, cudaMemcpyDeviceToHost), "depth down");
                for (int c = 0; c < nc; ++c) {
                    const size_t at = static_cast<size_t>(c) * static_cast<size_t>(rows);
                    const float best = *std::max_element(&a[at], &a[at] + rows);
                    const float best_ap = *std::max_element(&approx[at], &approx[at] + rows);
                    for (size_t i = at; i < at + static_cast<size_t>(rows); ++i) {
                        const bool exact = std::memcmp(&d[i], &a[i], 4) == 0;
                        depth_bad += !exact && (a[i] >= best - depth || approx[i] >= best_ap - depth - 11.8f);
                        depth_bad += !exact && std::memcmp(&d[i], &b[i], 4) != 0;
                    }
                }
            }

            // CUDA Graph capture and repeated replay check for nc in {1, 4}.
            long graph_bad = 0;
            if (nc == 1 || nc == 4) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "graph begin");
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaStreamEndCapture(s, &graph), "graph end");
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph inst");
                std::vector<float> gbuf(static_cast<size_t>(nc) * static_cast<size_t>(rows));
                for (int rep = 0; rep < 2; ++rep) {
                    // Interleave a different grid width with graph replay on the same scratch.
                    k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc == 1 ? 4 : 1, scratch, s);
                    ck(cudaMemsetAsync(y1, 0, gbuf.size() * 4, s), "graph clear");
                    ck(cudaGraphLaunch(exec, s), "graph launch");
                    ck(cudaStreamSynchronize(s), "graph sync");
                    ck(cudaMemcpy(gbuf.data(), y1, gbuf.size() * 4, cudaMemcpyDeviceToHost), "graph copy");
                    graph_bad += std::memcmp(gbuf.data(), b.data(), gbuf.size() * 4) != 0;
                }
                ck(cudaGraphExecDestroy(exec), "graph exec destroy");
                ck(cudaGraphDestroy(graph), "graph destroy");
            }

            // Strided columns (ld_y > n_out): {ld rows + 48 at offset 0, ld 2 rows at offset rows}; the gap keeps its
            // sentinel and every column is the contiguous call's bits.
            long stride_bad = 0;
            if (nc == 1 || nc == 4 || nc == 9 || nc == 64) {
                const int64_t lds[2] = {static_cast<int64_t>(rows) + 48, 2 * static_cast<int64_t>(rows)};
                const size_t offs[2] = {0, static_cast<size_t>(rows)};
                std::vector<uint32_t> hs(ys_floats);
                for (int li = 0; li < 2; ++li) {
                    const int64_t ld = lds[li];
                    for (int discard = 0; discard < (nc == 9 ? 2 : 1); ++discard) {
                        ck(cudaMemset(ys, 0xab, ys_floats * 4), "ys sentinel");
                        const int all = nc;
                        if (discard) ck(cudaMemcpy(d_cf, &all, sizeof(int), cudaMemcpyHostToDevice), "col_from all");
                        k::mx_vhead(proxy, w, xq, ys + offs[li], n_in, rows, nc, scratch, s, discard ? d_cf : nullptr,
                                    ld);
                        ck(cudaStreamSynchronize(s), "strided");
                        ck(cudaMemcpy(hs.data(), ys, ys_floats * 4, cudaMemcpyDeviceToHost), "ys down");
                        for (size_t i = 0; i < ys_floats; ++i) {
                            const int64_t rel_i = static_cast<int64_t>(i) - static_cast<int64_t>(offs[li]);
                            const int64_t col = rel_i >= 0 ? rel_i / ld : -1, row = rel_i >= 0 ? rel_i % ld : -1;
                            if (discard || col < 0 || col >= nc || row >= rows) {
                                stride_bad += hs[i] != 0xababababu;   // nothing outside the columns' rows
                            } else {
                                stride_bad += std::memcmp(&hs[i], &b[static_cast<size_t>(col) * rows + row], 4) != 0;
                            }
                        }
                    }
                }
            }

            // The split stages: score then rescore is mx_vhead's bits.  Over the two shards (written into the full
            // columns, ld_y = rows) with both scratches' cutoffs raised to the shards' maximum, twice: a row is exact iff
            // its approximate logit reaches the raised cutoff, else it keeps the score's bits.
            long split_bad = 0;
            double resc_local = 0, resc_max = 0;
            if (split_on && (nc == 1 || nc == 4 || nc == 9 || nc == 64)) {
                const size_t n_all = static_cast<size_t>(nc) * static_cast<size_t>(rows);
                std::vector<float> f(n_all), sc(n_all), g[2] = {f, f}, cut[2] = {std::vector<float>(nc), std::vector<float>(nc)};
                std::vector<float> gcut(static_cast<size_t>(nc));
                k::mx_vhead_score(proxy, xq, y1, n_in, rows, nc, scratch, s);
                k::mx_vhead_rescore(w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaMemcpy(f.data(), y1, n_all * 4, cudaMemcpyDeviceToHost), "split full");
                split_bad += std::memcmp(f.data(), b.data(), n_all * 4) != 0;
                for (int rep = 0; rep < 2; ++rep) {
                    for (int sh = 0; sh < 2; ++sh)
                        k::mx_vhead_score(sproxy[sh], xq, y1 + (sh ? hs[0] : 0), n_in, hs[sh], nc, sscr[sh], s, nullptr,
                                          rows);
                    ck(cudaMemcpy(sc.data(), y1, n_all * 4, cudaMemcpyDeviceToHost), "split scores");
                    for (int sh = 0; sh < 2; ++sh)
                        ck(cudaMemcpy(cut[sh].data(), k::mx_vhead_cutoffs(sscr[sh]), static_cast<size_t>(nc) * 4,
                                      cudaMemcpyDeviceToHost), "cutoffs down");
                    for (int c = 0; c < nc; ++c) gcut[static_cast<size_t>(c)] = std::fmax(cut[0][c], cut[1][c]);
                    for (int sh = 0; sh < 2; ++sh) {
                        ck(cudaMemcpy(k::mx_vhead_cutoffs(sscr[sh]), gcut.data(), static_cast<size_t>(nc) * 4,
                                      cudaMemcpyHostToDevice), "cutoffs up");
                        k::mx_vhead_rescore(sw[sh], xq, y1 + (sh ? hs[0] : 0), n_in, hs[sh], nc, sscr[sh], s, nullptr,
                                            rows);
                    }
                    ck(cudaMemcpy(g[rep].data(), y1, n_all * 4, cudaMemcpyDeviceToHost), "split rescored");
                }
                split_bad += std::memcmp(g[0].data(), g[1].data(), n_all * 4) != 0;
                for (int c = 0; c < nc; ++c) {
                    const size_t o = static_cast<size_t>(c) * static_cast<size_t>(rows);
                    std::vector<float> srt(&approx[o], &approx[o] + rows);
                    std::nth_element(srt.begin(), srt.begin() + 63, srt.end(), std::greater<float>());
                    const float must = srt[63] - 3.99f;
                    int am = 0, gm = 0;
                    for (int r = 0; r < rows; ++r) {
                        const size_t i = o + static_cast<size_t>(r);
                        const bool resc = sc[i] >= gcut[static_cast<size_t>(c)];
                        resc_max += resc;
                        resc_local += sc[i] >= cut[r >= hs[0]][static_cast<size_t>(c)];
                        split_bad += std::memcmp(&g[0][i], resc ? &a[i] : &sc[i], 4) != 0;
                        split_bad += approx[i] >= must && std::memcmp(&g[0][i], &a[i], 4) != 0;
                        if (a[i] > a[o + static_cast<size_t>(am)]) am = r;
                        if (g[0][i] > g[0][o + static_cast<size_t>(gm)]) gm = r;
                    }
                    split_bad += am != gm;
                }
                for (int sh = 0; sh < 2; ++sh) {   // the scratch is zeroed but for the cutoffs
                    std::vector<uint8_t> raw(k::mx_vhead_scratch_bytes());
                    ck(cudaMemcpy(raw.data(), sscr[sh], raw.size(), cudaMemcpyDeviceToHost), "scratch down");
                    const size_t t0 = static_cast<size_t>(reinterpret_cast<char*>(k::mx_vhead_cutoffs(sscr[sh])) -
                                                          static_cast<char*>(sscr[sh]));
                    for (size_t i = 0; i < raw.size(); ++i) split_bad += (i < t0 || i >= t0 + MT * 4) && raw[i] != 0;
                }
                resc_local /= nc, resc_max /= nc;
            }

            float tot[3] = {0, 0, 0};
            for (int it = 0; it < iters; ++it)
                for (int v = 0; v < 3; ++v) {
                    if (v == 2 && nc <= 8) continue;
                    ck(cudaMemsetAsync(flush, it, 256u << 20, s), "flush");
                    ck(cudaEventRecord(e0, s), "e0 rec");
                    if (v == 0) k::native_mxfp8_mmvq(w, xq, y0, n_in, rows, nc, s);
                    else if (v == 1) k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                    else {
                        for (int c0 = 0; c0 < nc; c0 += 8) {
                            const int sc = std::min(8, nc - c0);
                            k::mx_vhead(proxy, w, static_cast<const char*>(xq) + static_cast<size_t>(c0) * xcol,
                                        y1 + static_cast<size_t>(c0) * rows, n_in, rows, sc, scratch, s);
                        }
                    }
                    ck(cudaEventRecord(e1, s), "e1 rec");
                    ck(cudaEventSynchronize(e1), "e1 sync");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                    tot[v] += ms;
                }

            const double u0 = iters > 0 ? 1e3 * tot[0] / iters : 0.0;
            const double u1 = iters > 0 ? 1e3 * tot[1] / iters : 0.0;
            const double u2 = iters > 0 && nc > 8 ? 1e3 * tot[2] / iters : 0.0;
            const bool no_prune = std::strcmp(set, "spread") == 0 && rows >= 4096 && avg_exact >= 0.5 * rows;
            const bool bad = missed || off_cpu || argmax_bad || width_bad || skip_bad || graph_bad || stride_bad ||
                             depth_bad || split_bad || no_prune;
            if (nc > 8) {
                std::printf(
                    "%-6s T=%-2d  exact=%7.0f (%4.1f%%)  missed=%ld off=%ld argmax=%ld wbad=%ld skip=%ld "
                    "graph=%ld stride=%ld depth=%ld  mmvq=%6.0f us  vhead=%6.0f us  (8x=%6.0f us)  x%.2f  %s\n",
                    set, nc, avg_exact, 100.0 * avg_exact / rows, missed, off_cpu, argmax_bad, width_bad,
                    skip_bad, graph_bad, stride_bad, depth_bad, u0, u1, u2, u1 > 0.0 ? u0 / u1 : 0.0, bad ? "FAIL" : "OK");
            } else {
                std::printf(
                    "%-6s T=%-2d  exact=%7.0f (%4.1f%%)  missed=%ld off=%ld argmax=%ld wbad=%ld skip=%ld "
                    "graph=%ld stride=%ld depth=%ld  mmvq=%6.0f us  vhead=%6.0f us  x%.2f  %s\n",
                    set, nc, avg_exact, 100.0 * avg_exact / rows, missed, off_cpu, argmax_bad, width_bad,
                    skip_bad, graph_bad, stride_bad, depth_bad, u0, u1, u1 > 0.0 ? u0 / u1 : 0.0, bad ? "FAIL" : "OK");
            }
            if (resc_max > 0 || split_bad)
                std::printf("        split: %ld bad, rescored rows/column %.0f at each shard's cutoff, %.0f at their max\n",
                            split_bad, resc_local, resc_max);
            if (bad) {
                std::fprintf(stderr, "  max_dev=%.6g no_prune=%d\n", max_dev, no_prune ? 1 : 0);
                fail = 1;
            }
        }
    };

    const float spread_scale[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const float flat_scale[8] = {1.0f, 0.05f, 1.0f, 0.02f, 1.0f, 0.1f, 0.05f, 1.0f};
    if (only.empty() || only == "spread" || only == "masks") run_set("spread", spread_scale);
    if (only.empty() || only == "flat") run_set("flat", flat_scale);

    // Repack one tile with a zero group, an underflowing group and one where only some trials round to zero.
    hw[0] = 127;
    hw[1] = 127 - 26;
    hw[2] = 127 - 24;
    std::fill_n(hw.data() + 4, 32, 0);
    for (int l = 32; l < 96; ++l) hw[4 + l] = f32_to_e4m3_cpu(l & 1 ? -1.f : 1.f);
    ck(cudaMemcpy(w, hw.data(), kMxBlk, cudaMemcpyHostToDevice), "tiny weights");
    k::mx_vproxy_pack(w, n_in, 16, proxy, s);
    ck(cudaStreamSynchronize(s), "tiny pack");
    ck(cudaMemcpy(hwq.data(), proxy, 32 * 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "tiny levels");
    ck(cudaMemcpy(hsc.data(), static_cast<char*>(proxy) + vq * 32 * 4 * sizeof(uint32_t),
                  64 * sizeof(__half), cudaMemcpyDeviceToHost), "tiny scales");
    float dq[128];
    dequant_row(hw.data(), 1, dq);
    for (int g = 0; g < 3; ++g) {
        int q[32];
        const float sc = fit_group(dq + g * 32, q);
        bool ok = cp.scale(0, g) == sc && (g < 2 ? sc == 0.f : sc > 0.f);
        for (int l = 0; l < 32; ++l) ok &= cp.lvl(0, g, l) == q[l] && (g == 2 || q[l] == 2);
        if (!ok) {
            std::fprintf(stderr, "tiny proxy group %d differs from CPU or expected zero-step encoding\n", g);
            fail = 1;
        }
    }
    fail |= allmax_pair_test();
    for (int sh = 0; sh < 2 && split_on; ++sh) {
        ck(cudaFree(sscr[sh]), "free shard scratch");
        ck(cudaFree(sproxy[sh]), "free shard proxy");
    }
    ck(cudaFree(d_cf), "free cf");
    ck(cudaFree(flush), "free flush");
    ck(cudaEventDestroy(e0), "free e0");
    ck(cudaEventDestroy(e1), "free e1");
    ck(cudaFree(scratch), "free scratch");
    ck(cudaFree(proxy), "free proxy");
    ck(cudaFree(ys), "free ys");
    ck(cudaFree(y1), "free y1");
    ck(cudaFree(y0), "free y0");
    ck(cudaFree(xq), "free xq");
    ck(cudaFree(x), "free x");
    ck(cudaFree(w), "free w");
    ck(cudaStreamDestroy(s), "free stream");
    return fail;
}
