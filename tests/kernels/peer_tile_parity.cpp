// tests/kernels/peer_tile_parity.cpp - the peer tier's tile products (moe_ffn.hpp: rows_xh, gate_up_layout, down_layout)
// on NVFP4 and MXFP8 experts at both widths the launcher is built for (hidden 2048 / width 512, hidden 2304 / width
// 1152), on random blobs and activations:
//   - the same plan and rows on device 0 and, when a second device is visible, on device 1 (the blobs copied there) give
//     bitwise equal rows;
//   - at hidden 2048 the rows are bitwise those of the main card's gate_up_tile / down_tile;
//   - against native_expert_grouped (q8_1 activations) the rows agree within the A8 rounding.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
namespace moe = basalt::kernels::moe;

namespace {
constexpr int K = 8, E = 32, kRows = 12;
std::mt19937 rng(7);
int fails = 0;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

template <class T> T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// one random matrix in rows of the type's blocks: NVFP4 36 bytes per 64 values (four UE4M3 scales, 32 code bytes), MXFP8 132
// per 128 (four UE8M0 scales, 128 E4M3 codes, never a NaN code)
void fill(std::vector<uint8_t>& b, size_t off, size_t bytes, bool mx) {
    const size_t blk = mx ? 132 : 36;
    for (size_t o = off; o < off + bytes; o += blk) {
        for (int s = 0; s < 4; ++s) b[o + s] = mx ? (uint8_t) (116 + rng() % 4) : (uint8_t) (0x28 + rng() % 12);
        for (size_t i = 4; i < blk; ++i) b[o + i] = mx ? (uint8_t) ((rng() % 0x7F) | (rng() & 0x80)) : (uint8_t) rng();
    }
}

struct Call {
    bk::NativeExpertLayout L;
    std::vector<uint8_t> blobs;   // E experts, `stride` bytes apart
    size_t stride = 0;
    std::vector<float> x;         // kRows x n_embd
    std::vector<int32_t> start, dst, tok;
    std::vector<int> expert;      // per group
};

Call make(int type, int n_embd, int n_ff) {
    Call c;
    c.L = bk::native_expert_layout(type, type, n_embd, n_ff);
    c.stride = (c.L.bytes + 255) / 256 * 256;
    c.blobs.assign((size_t) E * c.stride, 0);
    const bool mx = type == 46;
    for (int e = 0; e < E; ++e) {
        const size_t o = (size_t) e * c.stride;
        fill(c.blobs, o, c.L.down_off + (size_t) n_embd * c.L.d_row, mx);
        if (!mx) {   // the FP32 scale tail {gate, up, down}
            const float sc[4] = {0.02f, 0.03f, 0.04f, 0.0f};
            std::memcpy(&c.blobs[o + c.L.bytes - 16], sc, 16);
        }
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    c.x.resize((size_t) kRows * n_embd);
    for (float& v : c.x) v = 0.1f * nd(rng);
    // each row routes K distinct experts; the groups follow the experts' first use, entries in row order
    std::vector<std::vector<std::pair<int, int>>> by(E);   // expert -> (row, pair)
    std::vector<int> order;
    for (int r = 0; r < kRows; ++r) {
        std::vector<int> all(E);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        for (int k = 0; k < K; ++k) {
            if (by[all[(size_t) k]].empty()) order.push_back(all[(size_t) k]);
            by[all[(size_t) k]].push_back({r, r * K + k});
        }
    }
    for (int e : order) {
        c.start.push_back((int) c.tok.size());
        c.expert.push_back(e);
        for (const auto& [r, p] : by[(size_t) e]) { c.tok.push_back(r); c.dst.push_back(p); }
    }
    c.start.push_back((int) c.tok.size());
    return c;
}

// the call on device `dev`: the rows y [kRows * K][n_embd]; main: gate_up_tile / down_tile of the main card (hidden 2048), else
// the layout launches; q8: native_expert_grouped
enum Path { kMain, kLayout, kQ8 };

std::vector<float> run(const Call& c, int dev, Path path) {
    CK(cudaSetDevice(dev));
    const int n_embd = (int) c.L.n_embd, n_ff = (int) c.L.n_ff, ng = (int) c.expert.size(), pairs = (int) c.tok.size();
    uint8_t* blobs = up(c.blobs);
    std::vector<unsigned long long> pt;
    for (int e : c.expert) pt.push_back((unsigned long long) (uintptr_t) (blobs + (size_t) e * c.stride));
    unsigned long long* dpt = up(pt);
    int32_t *dst = up(c.start), *ddst = up(c.dst), *dtok = up(c.tok), *dng = up(std::vector<int32_t>{ng});
    float* dx = up(c.x);
    float* dy;
    CK(cudaMalloc(&dy, (size_t) kRows * K * n_embd * 4));
    CK(cudaMemset(dy, 0, (size_t) kRows * K * n_embd * 4));
    void* xh;
    CK(cudaMalloc(&xh, (size_t) kRows * std::max<size_t>(moe::tile_row_bytes(n_embd), (size_t) n_embd / 32 * 36)));
    const size_t scratch_bytes = std::max<size_t>(bk::native_expert_scratch_bytes(c.L, kRows * K), (size_t) pairs * n_ff * 2);
    void* scratch;
    CK(cudaMalloc(&scratch, scratch_bytes));
    const moe::TilePlan tp{dpt, dst, dng, ddst, dtok, pairs};
    if (path == kMain) {
        moe::Experts ex{blobs, c.stride, E, n_embd, n_ff};
        ex.type = c.L.gu_type;
        moe::gate_up_tile(ex, tp, dx, kRows, (uint16_t*) xh, (uint16_t*) scratch, nullptr);
        moe::down_tile(ex, tp, (const uint16_t*) scratch, dy, nullptr);
    } else if (path == kLayout) {
        moe::rows_xh(c.L, dx, kRows, (uint16_t*) xh, nullptr, nullptr, 0, nullptr);
        moe::gate_up_layout(c.L, E, tp, (const uint16_t*) xh, (uint16_t*) scratch, nullptr);
        moe::down_layout(c.L, E, tp, (const uint16_t*) scratch, dy, nullptr);
    } else {
        bk::quantize_q8_1_rows(dx, kRows, n_embd, xh, nullptr);
        bk::native_expert_grouped(c.L, dpt, dst, dng, ddst, dtok, ng, pairs, xh, scratch, dy, nullptr);
    }
    CK(cudaDeviceSynchronize());
    std::vector<float> y((size_t) kRows * K * n_embd);
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(blobs); cudaFree(dpt); cudaFree(dst); cudaFree(ddst); cudaFree(dtok); cudaFree(dng); cudaFree(dx); cudaFree(dy);
    cudaFree(xh); cudaFree(scratch);
    return y;
}

void check(const char* what, bool ok) {
    std::printf("  %-52s %s\n", what, ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    struct Shape { int type, n_embd, n_ff; const char* name; };
    const Shape shapes[] = {{40, 2048, 512, "NVFP4 2048 x 512"}, {46, 2048, 512, "MXFP8 2048 x 512"},
                            {40, 2304, 1152, "NVFP4 2304 x 1152"}, {46, 2304, 1152, "MXFP8 2304 x 1152"}};
    for (const Shape& sh : shapes) {
        std::printf("%s (%d devices):\n", sh.name, ndev);
        const Call c = make(sh.type, sh.n_embd, sh.n_ff);
        check("tile_layout_ok", moe::tile_layout_ok(c.L));
        const auto y0 = run(c, 0, kLayout);
        if (sh.n_embd == 2048) {
            const auto ym = run(c, 0, kMain);
            check("layout launches == the main card's tile calls (bitwise)", !std::memcmp(y0.data(), ym.data(), y0.size() * 4));
        }
        if (ndev > 1) {
            int major1 = 0;
            cudaDeviceGetAttribute(&major1, cudaDevAttrComputeCapabilityMajor, 1);
            if (major1 >= 12) {
                const auto y1 = run(c, 1, kLayout);
                check("device 1 == device 0 (bitwise)", !std::memcmp(y0.data(), y1.data(), y0.size() * 4));
            } else {
                // Tile products are Blackwell-only (peer_experts_run's tile_layer gate); on an
                // older peer (sm_110 Thor) only rows_xh runs there, so compare the rows.
                const auto rx = [&](int dev) {
                    CK(cudaSetDevice(dev));
                    float* dx = up(c.x);
                    void* xh;
                    CK(cudaMalloc(&xh, (size_t) kRows * moe::tile_row_bytes((int64_t) c.L.n_embd)));
                    moe::rows_xh(c.L, dx, kRows, (uint16_t*) xh, nullptr, nullptr, 0, nullptr);
                    CK(cudaDeviceSynchronize());
                    std::vector<uint8_t> b((size_t) kRows * moe::tile_row_bytes((int64_t) c.L.n_embd));
                    CK(cudaMemcpy(b.data(), xh, b.size(), cudaMemcpyDeviceToHost));
                    cudaFree(dx); cudaFree(xh);
                    return b;
                };
                check("device 1 rows_xh == device 0 (bitwise)", rx(0) == rx(1));
            }
        }
        const auto yq = run(c, 0, kQ8);
        double max_ref = 0, sq = 0, sd = 0;
        for (size_t i = 0; i < y0.size(); ++i) {
            max_ref = std::max(max_ref, (double) std::fabs(yq[i]));
            sq += (double) yq[i] * yq[i];
            sd += ((double) y0[i] - yq[i]) * ((double) y0[i] - yq[i]);
        }
        const double rms = std::sqrt(sd / std::max(sq, 1e-30));
        std::printf("    vs native_expert_grouped: rms rel %.3e (max |ref| %.3e)\n", rms, max_ref);
        check("A16 rows within the A8 rounding of the q8_1 rows", rms < 5e-2);
    }
    std::printf(fails ? "FAIL\n" : "all ok\n");
    return fails ? 1 : 0;
}
