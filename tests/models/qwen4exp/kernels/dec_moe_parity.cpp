// tests/models/qwen4exp/kernels/dec_moe_parity.cpp - DEC_MOE's kernels on real GGUF experts against the path they replace.
//
//     build/dec_moe_parity <shard1.gguf> [layer,layer,...] [--bench | --stress N]
//     build/dec_moe_parity --nvfp4 [--bench | --stress N]   (synthetic NVFP4 experts with their scale tail, no GGUF)
//     build/dec_moe_parity --a3b [--bench]       (the same NVFP4 experts at Qwen4-35B-A3B's widths: 2048 wide, 512-wide
//                                                 experts, 256 experts top-8, windows of 1..16 rows; CUDA0's tail only,
//                                                 the peer and VRAM kernels being built for 640-wide experts)
//     build/dec_moe_parity --kq [--bench]        (synthetic Q4_K / Q5_K / Q6_K gate/up with Q5_1 / Q8_0 down, and
//                                                 IQ2_XXS / IQ2_S / IQ3_XXS / IQ4_XS gate/up with Q5_0 down, and
//                                                 IQ2_S / IQ3_XXS / IQ3_S gate/up with Q5_1 down, no GGUF)
//
// Per layer (default: one of each gate/up + down format pair):
//   peer math   the persistent kernel's work items (dec_moe_peer_math_test) vs native_expert_grouped, every card
//   route       dec_moe_route's plan, kinds, q8_1 rows (vs quantize_q8_1_rows) and mapped publications
//   tail        route + native_expert_grouped + dec_moe_combine vs the old chain (grouped into hit rows, the mapped
//               CPU/peer rows copied, hit add, native_moe_combine_multi)
//   window      (two cards) 48 rings through the peer kernel: the peer rows vs native_expert_grouped on the peer
//   peers       two further peers: the route's kinds, every ring and doorbell (one launch, split, glue) vs a CPU
//               reference, and the combine reading their rows as it reads the first peer's
//   staged      (no peers) the share of CPU misses copied from host RAM into staging: the route's, the ring's, the
//               glue's and the stage kernel's kinds vs a CPU reference of the split, the staged lists and bytes, and the
//               tail against the same window with those experts resident in VRAM
// All bitwise. The mixed i-quant / Q5_1 pairs also check group width and a dequantized CPU reference.
// --bench adds: the VRAM share's grouped call (us, GB/s of expert bytes), and per ring on CUDA0 the route + wait
// with and without peer entries, alone and behind the VRAM call (what CUDA0 waits for the peer), and the staged
// share's copy (us, GB/s over the link).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace K = basalt::kernels;

namespace {

int g_fail = 0;
int64_t H = 2560, FF = 640, NE = 512, KK = 10, MT = 8;   // --a3b: 2048, 512, 256, 8, 16

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template<typename T> T* dmal(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    ck(cudaDeviceSynchronize(), "alloc sync");   // the tests' streams are non-blocking
    return p;
}
template<typename T> T* hmap(size_t n) {
    T* p = nullptr;
    ck(cudaHostAlloc((void**) &p, n * sizeof(T) + 256, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    std::memset((void*) p, 0, n * sizeof(T) + 256);
    return p;
}
template<typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
void report(const char* what, int layer, size_t ndiff, size_t n) {
    std::printf("  %-34s layer %2d: %s (%zu of %zu differ)\n", what, layer, ndiff ? "DIFFERS" : "bitwise equal", ndiff, n);
    if (ndiff) ++g_fail;
}
size_t ndiff_rows(const std::vector<float>& a, const std::vector<float>& b, const std::vector<int>& rows) {
    size_t d = 0;
    for (int r : rows)
        for (int64_t c = 0; c < H; ++c) d += std::memcmp(&a[(size_t) r * H + c], &b[(size_t) r * H + c], 4) != 0;
    return d;
}

// A UE4M3 sub-block scale byte.  Profile 0: exponent 1..4 (small blocks).  Profile 1: exponent 6..14, block values in
// the hundreds as the packs' are (their tails are 1e-5..1e-4).  Profile 2: profile 1 with the odd bytes mixed in: 0x7F
// (the NaN code, decoded as 0), the sign bit set (ignored), zero and subnormals.
uint8_t nvfp4_scale_byte(int prof, std::mt19937& rng) {
    if (prof == 0) return (uint8_t) (((1 + rng() % 4) << 3) | (rng() & 7));
    const uint8_t v = (uint8_t) (((6 + rng() % 9) << 3) | (rng() & 7));
    if (prof == 1) return v;
    switch (rng() % 8) {
        case 0: return 0x7F;
        case 1: return (uint8_t) (v | 0x80);
        case 2: return 0xFF;
        case 3: return 0x00;
        case 4: return (uint8_t) (rng() & 7);   // subnormal
        default: return v;
    }
}
// The FP32 tail scale: profile 0 in 0.5 .. 2, else log-uniform in 2e-5 .. 2e-4 (what the packs carry).
float nvfp4_tail_scale(int prof, std::mt19937& rng) {
    if (prof == 0) return std::uniform_real_distribution<float>(0.5f, 2.0f)(rng);
    return 2e-5f * std::exp(std::uniform_real_distribution<float>(0.0f, std::log(10.0f))(rng));
}
// NX synthetic NVFP4 expert blobs: random nibbles, UE4M3 sub-block scales, then the FP32 tail {s_gate, s_up, s_down, 0};
// expert x takes scale profile x % 3
std::vector<uint8_t> nvfp4_blobs(const K::NativeExpertLayout& L, int nx, std::mt19937& rng) {
    std::vector<uint8_t> b((size_t) nx * L.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    constexpr size_t bs = 36;   // block_nvfp4: 4 scale bytes, 32 nibble bytes
    for (int x = 0; x < nx; ++x) {
        uint8_t* p = b.data() + (size_t) x * L.bytes;
        const size_t q = L.bytes - 16;
        for (size_t i = 0; i < q; ++i) p[i] = (uint8_t) byte(rng);
        for (size_t o = 0; o < q; o += bs)
            for (int j = 0; j < 4; ++j) p[o + j] = nvfp4_scale_byte(x % 3, rng);
        const float t[4] = {nvfp4_tail_scale(x % 3, rng), nvfp4_tail_scale(x % 3, rng), nvfp4_tail_scale(x % 3, rng), 0.0f};
        std::memcpy(p + q, t, sizeof t);
    }
    return b;
}

// NX synthetic blobs of the K-quant, Q5_0 / Q8_0 and i-quant formats (Q4_K / Q5_K / Q8_0 / IQ gate/up, Q5_1 / Q5_0 / Q8_0
// down): random bytes, then finite small fp16 block scales (the first two halves of a Q4_K / Q5_K / Q5_1 block, the
// first half of the others; IQ3_S / IQ4_XS keep d in the block's first two bytes)
void kq_fix_scales(uint8_t* p, size_t bytes, int type, std::mt19937& rng) {
    const size_t bs = type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 7 ? 24 : type == 6 ? 22
                    : type == 16 ? 66 : type == 22 ? 82 : type == 18 ? 98 : type == 21 ? 110 : type == 23 ? 136 : 34;
    std::uniform_int_distribution<int> ex(2, 5), man(0, 1023);
    for (size_t o = 0; o + bs <= bytes; o += bs) {
        if (type == 14) {   // Q6_K: the fp16 scale ends the block
            const uint16_t h = (uint16_t) ((ex(rng) << 10) | man(rng));
            std::memcpy(p + o + 208, &h, 2);
            continue;
        }
        for (int j = 0; j < (type == 12 || type == 13 || type == 7 ? 2 : 1); ++j) {
            const uint16_t h = (uint16_t) ((ex(rng) << 10) | man(rng));
            std::memcpy(p + o + 2 * j, &h, 2);
        }
    }
}
std::vector<uint8_t> kq_blobs(const K::NativeExpertLayout& L, int nx, std::mt19937& rng) {
    std::vector<uint8_t> b((size_t) nx * L.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : b) v = (uint8_t) byte(rng);
    for (int x = 0; x < nx; ++x) {
        uint8_t* p = b.data() + (size_t) x * L.bytes;
        kq_fix_scales(p, L.down_off, L.gu_type, rng);
        kq_fix_scales(p + L.down_off, L.bytes - L.down_off, L.d_type, rng);
    }
    return b;
}

struct Groups {   // a grouped call's lists on one device
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start, dst, tok;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_n = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    void upload() {
        const int ng = (int) ptr.size();
        d_ptr = dmal<unsigned long long>(K::kDmCap);
        d_start = dmal<int32_t>(K::kDmCap + 1);
        d_n = dmal<int32_t>(4);
        d_dst = dmal<int32_t>(K::kDmCap);
        d_tok = dmal<int32_t>(K::kDmCap);
        ck(cudaMemcpy(d_ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_n, &ng, 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "up");
    }
};

// Compare the persistent kernel against a double-precision expert on the same encoded weights and q8_1 input.
void check_iq_q5_reference(const K::NativeExpertLayout& layout, const std::vector<uint8_t>& blobs,
                           const std::vector<uint8_t>& xq, const Groups& groups, const std::vector<float>& got,
                           int layer, const uint8_t* device_blobs) {
    const auto* gate_type = ggml_get_type_traits((ggml_type) layout.gu_type);
    const auto* down_type = ggml_get_type_traits((ggml_type) layout.d_type);
    std::vector<float> row(H);
    auto dot = [&](const ggml_type_traits* type, const uint8_t* weights, const double* activation, int64_t count) {
        type->to_float(weights, row.data(), count);
        double sum = 0;
        for (int64_t i = 0; i < count; ++i) sum += (double) row[i] * activation[i];
        return sum;
    };
    double max_abs = 0, max_rel = 0;
    bool finite = true;
    for (size_t group = 0; group < groups.ptr.size(); ++group) {
        const uint8_t* blob = blobs.data() + (groups.ptr[group] - reinterpret_cast<uintptr_t>(device_blobs));
        const int entry = groups.start[group];
        const uint8_t* encoded = xq.data() + (size_t) groups.tok[entry] * (H / 32 * 36);
        std::vector<double> activation(H), hidden(FF);
        for (int64_t block = 0; block < H / 32; ++block) {
            ggml_fp16_t scale;
            std::memcpy(&scale, encoded + block * 36, sizeof scale);
            const double d = ggml_fp16_to_fp32(scale);
            for (int i = 0; i < 32; ++i) activation[block * 32 + i] = d * (int8_t) encoded[block * 36 + 4 + i];
        }
        for (int64_t i = 0; i < FF; ++i) {
            const double gate = dot(gate_type, blob + i * layout.gu_row, activation.data(), H);
            const double up = dot(gate_type, blob + layout.up_off + i * layout.up_row, activation.data(), H);
            hidden[i] = gate / (1.0 + std::exp(-gate)) * up;
        }
        double row_error = 0, row_peak = 0;
        for (int64_t i = 0; i < H; ++i) {
            const double ref = dot(down_type, blob + layout.down_off + i * layout.d_row, hidden.data(), FF);
            const double error = std::fabs(got[(size_t) groups.dst[entry] * H + i] - ref);
            finite = finite && std::isfinite(error);
            row_error = std::max(row_error, error);
            row_peak = std::max(row_peak, std::fabs(ref));
        }
        finite = finite && row_peak > 0;
        max_abs = std::max(max_abs, row_error);
        if (row_peak > 0) max_rel = std::max(max_rel, row_error / row_peak);
    }
    // The device quantizes the SwiGLU result for the down projection; the reference retains it in double.
    const bool ok = finite && max_rel < 3e-2;
    std::printf("  peer math vs CPU double layer %2d: max abs %.3e, worst row rel %.3e %s\n",
                layer, max_abs, max_rel, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double time_us(cudaStream_t s, int iters, const std::function<void()>& f) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 5; ++i) f();
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        cudaEventRecord(e0, s);
        for (int i = 0; i < iters; ++i) f();
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        best = std::min(best, 1e3 * ms / iters);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best;
}

// --stress N: N peer windows (48 rings each) of random routings - T 1..8, rings with no, few, many or only peer
// entries, back to back, rung by CUDA0's route kernel or by the host, some abandoned midway - each under a watchdog:
// a window that does not finish within 5 s is a hang (the words and the kernel's abort record are printed).  Every
// finished window's last ring is checked bitwise against native_expert_grouped on the peer.  `dup` (--stress-dup) also
// routes tokens with repeated expert ids and ids past n_expert (the route kernel must keep them off the peer).
// `torn` (--stress-torn): the host-rung rings carry an expert id with different tiers in different tokens (what the route
// kernel publishes when it reads a residency table while an upload lands): the peer must neither hang nor fault.
// `gguf` null: synthetic NVFP4 experts (--nvfp4).  The peer's L2 warm-up runs in warm_pct % of the windows
// (--stress-warm, default 75), with random predictor rows.
void stress(const basalt::GgufFile* gguf, int l, int gt, int dt, int windows, bool dup, bool torn, unsigned seed,
            int warm_pct) {
    const auto L = K::native_expert_layout(gt, dt, H, FF);
    constexpr int NX0 = 32, NP = 48, NX1 = 64, RINGS = 48;
    std::mt19937 rng(seed);
    std::vector<uint8_t> blobs;
    if (gguf == nullptr) {
        blobs = nvfp4_blobs(L, NX1, rng);
    } else {
        const auto* tg = gguf->find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const auto* tu = gguf->find("blk." + std::to_string(l) + ".ffn_up_exps.weight");
        const auto* td = gguf->find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        blobs.resize((size_t) NX1 * L.bytes);
        for (int x = 0; x < NX1; ++x) {
            const size_t E = (size_t) ((x * 37 + 5) % NE);
            uint8_t* b = blobs.data() + (size_t) x * L.bytes;
            std::memcpy(b, gguf->tensor_data(*tg) + E * L.up_off, L.up_off);
            std::memcpy(b + L.up_off, gguf->tensor_data(*tu) + E * L.up_off, L.up_off);
            std::memcpy(b + L.down_off, gguf->tensor_data(*td) + E * (L.bytes - L.down_off), L.bytes - L.down_off);
        }
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> xh((size_t) MT * H);
    for (auto& v : xh) v = nd(rng);
    const size_t xq_stride = (size_t) MT * H / 32 * 36;
    // experts 0..NX0-1 on CUDA0, NX0..NX0+NP-1 on the peer (slot rotating with the layer), the rest on the CPU
    std::vector<int32_t> res0(NE, -1), res1(NE, -1);
    for (int e = 0; e < NX0; ++e) res0[e] = e;
    for (int e = NX0; e < NX0 + NP; ++e) res1[e] = e - NX0;
    auto slot1 = [&](int ly, int e) { return (e - NX0 + (ly % 5) * 7) % NX1; };
    cudaStream_t s0, s1;
    ck(cudaSetDevice(1), "dev1");
    ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "stream");
    uint8_t* blob1 = dmal<uint8_t>(blobs.size());
    ck(cudaMemcpy(blob1, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "blob1");
    std::vector<unsigned long long> ptab((size_t) RINGS * NE, 0ull);
    for (int ly = 0; ly < RINGS; ++ly)
        for (int e = NX0; e < NX0 + NP; ++e)
            ptab[(size_t) ly * NE + e] = (unsigned long long) (blob1 + (size_t) slot1(ly, e) * L.bytes);
    unsigned long long* d_ptab = dmal<unsigned long long>(ptab.size());
    ck(cudaMemcpy(d_ptab, ptab.data(), ptab.size() * 8, cudaMemcpyHostToDevice), "ptab");
    std::vector<K::NativeExpertLayout> lays(RINGS, L);
    K::NativeExpertLayout* d_lay = dmal<K::NativeExpertLayout>(RINGS);
    ck(cudaMemcpy(d_lay, lays.data(), RINGS * sizeof(K::NativeExpertLayout), cudaMemcpyHostToDevice), "lay");
    void* pscr = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes((int) H, (int) FF));
    unsigned int* parr = dmal<unsigned int>(16);
    // the warm-up's predictor rows (random: it predicts any expert, peer-held or not; the rows must not change)
    std::vector<int8_t> rqh((size_t) RINGS * NE * H);
    std::vector<float> rsh((size_t) RINGS * NE * (H / 32));
    for (auto& v : rqh) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& v : rsh) v = 1e-3f * (float) (1 + rng() % 100);
    int8_t* d_rq = dmal<int8_t>(rqh.size());
    float* d_rs = dmal<float>(rsh.size());
    ck(cudaMemcpy(d_rq, rqh.data(), rqh.size(), cudaMemcpyHostToDevice), "rq");
    ck(cudaMemcpy(d_rs, rsh.data(), rsh.size() * 4, cudaMemcpyHostToDevice), "rs");
    bool warm = true;   // per window: the peer's warm-up on (and the rings' rows always published) or off
    float* x1 = dmal<float>(xh.size());
    ck(cudaMemcpy(x1, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x1");
    void* xq1 = dmal<uint8_t>(xq_stride);
    K::quantize_q8_1_rows(x1, MT, H, xq1, nullptr);
    void* scr1 = dmal<uint8_t>(K::native_expert_scratch_bytes(K::kDmCap, FF));
    float* ref1 = dmal<float>((size_t) K::kDmCap * H);
    Groups G;
    G.upload();
    const int pblocks = K::dec_moe_peer_blocks(L.gu_type == 42);
    ck(cudaSetDevice(0), "dev0");
    ck(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "stream");
    uint8_t* blob0 = dmal<uint8_t>((size_t) NX0 * L.bytes);
    ck(cudaMemcpy(blob0, blobs.data(), (size_t) NX0 * L.bytes, cudaMemcpyHostToDevice), "blob0");
    int32_t* d_res0 = dmal<int32_t>(NE);
    int32_t* d_res1 = dmal<int32_t>(NE);
    ck(cudaMemcpy(d_res0, res0.data(), NE * 4, cudaMemcpyHostToDevice), "res0");
    ck(cudaMemcpy(d_res1, res1.data(), NE * 4, cudaMemcpyHostToDevice), "res1");
    float* d_x = dmal<float>(xh.size());
    ck(cudaMemcpy(d_x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x");
    K::DmPlan* d_plan = dmal<K::DmPlan>(1);
    void* d_xq = dmal<uint8_t>(xq_stride);
    int32_t* d_ids = dmal<int32_t>((size_t) RINGS * K::kDmCap);
    float* d_parts = dmal<float>((size_t) K::kDmCap * H);
    void* d_scr = dmal<uint8_t>(K::native_expert_scratch_bytes(K::kDmCap, FF));
    unsigned int* d_ctr = dmal<unsigned int>(16);
    K::DmRing* h_rings = hmap<K::DmRing>(RINGS);
    float* h_x = hmap<float>((size_t) RINGS * MT * H);
    uint8_t* h_xq = hmap<uint8_t>((size_t) RINGS * xq_stride);
    uint32_t* h_words = hmap<uint32_t>(64);   // [0] host seq [16] peer seq [32] peer done [48] host flag
    float* h_peer = hmap<float>((size_t) K::kDmCap * H);
    uint32_t* h_diag = hmap<uint32_t>(K::kDmDiagWords);
    std::printf("stress layer %d (gate/up %d, down %d), %d peer blocks, %d windows%s%s\n", l, gt, dt, pblocks, windows,
                dup ? ", repeated and invalid ids" : "", torn ? ", torn tiers" : "");

    auto peer_launch = [&](int steps) {
        std::memset(h_diag, 0, K::kDmDiagWords * 4);
        ck(cudaSetDevice(1), "dev1");
        ck(cudaMemsetAsync(parr, 0, 64, s1), "arrive");
        K::DmPeerArgs pa;
        pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
        pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_ptab; pa.lay = d_lay;
        pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF; pa.steps = steps;
        pa.scratch = pscr; pa.arrive = parr; pa.diag_m = h_diag;
        if (warm) { pa.rq = d_rq; pa.rs = d_rs; }
        if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
        ck(cudaSetDevice(0), "dev0");
    };
    auto stream_wait = [&](int dev, cudaStream_t s, double sec) {
        ck(cudaSetDevice(dev), "dev");
        const auto t0 = std::chrono::steady_clock::now();
        cudaError_t q;
        while ((q = cudaStreamQuery(s)) == cudaErrorNotReady &&
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < sec) {}
        ck(cudaSetDevice(0), "dev0");
        if (q != cudaErrorNotReady && q != cudaSuccess) {
            std::printf("CUDA error on device %d: %s\n", dev, cudaGetErrorString(q));
            std::exit(2);
        }
        return q == cudaSuccess;
    };
    auto diag_line = [&] {
        char b[512];
        std::snprintf(b, sizeof b, "words: host seq %u, peer seq %#x, peer done %u; peer: %s", h_words[0], h_words[16],
                      h_words[32], K::dec_moe_peer_diag(h_diag).c_str());
        return std::string(b);
    };
    auto hang = [&](const char* what, int w) {
        std::printf("HANG in window %d (%s): %s\n", w, what, diag_line().c_str());
        *(volatile uint32_t*) (h_words + 16) = UINT32_MAX;
        *(volatile uint32_t*) (h_words + 32) = UINT32_MAX;
        const bool p = stream_wait(1, s1, 2.0), c = stream_wait(0, s0, 2.0);
        std::printf("  after the release: peer kernel %s, CUDA0 %s; %s\n", p ? "exited" : "STILL RUNNING",
                    c ? "finished" : "STILL RUNNING", diag_line().c_str());
        std::fflush(stdout);
        std::_Exit(3);
    };
    // ring r's ids: T tokens of KK ids each; the share of peer entries per ring varies widely
    std::vector<int32_t> ids((size_t) RINGS * K::kDmCap);
    auto make_window = [&](int T) {
        for (int r = 0; r < RINGS; ++r) {
            const int mode = (int) (rng() % 6);   // 0: no peer, 1: one peer expert, 2-3: mixed, 4: mostly peer, 5: all
            const int pp = mode == 0 ? 0 : mode == 1 ? 8 : mode <= 3 ? 35 : mode == 4 ? 80 : 100;
            const int npool = mode == 1 ? 1 : 2 + (int) (rng() % (NP - 2));   // distinct peer experts available
            const int pbase = NX0 + (int) (rng() % (NP - npool + 1));
            const int rdup = dup ? (int) (rng() % 4) : 0;   // 1: a repeated id, 2: an id past n_expert, 3: both
            for (int t = 0; t < T; ++t) {
                std::vector<int> pick;
                int guard = 0;
                while ((int) pick.size() < KK) {
                    const int u = (int) (rng() % 100);
                    int e;
                    if (u < pp) e = pbase + (int) (rng() % npool);
                    else if (u < pp + (100 - pp) / 2) e = (int) (rng() % NX0);
                    else e = NX0 + NP + (int) (rng() % (NE - NX0 - NP));
                    if (++guard > 1000) e = NX0 + NP + (int) pick.size();
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                if ((rdup & 1) && t % 2 == 0) pick[KK - 1] = pick[(size_t) (rng() % (KK - 1))];
                if ((rdup & 2) && t == T - 1) pick[KK - 2] = (int) NE + 3;
                for (int j = 0; j < KK; ++j) ids[(size_t) r * K::kDmCap + t * KK + j] = pick[j];
            }
        }
        ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    };
    // CUDA0's rings (route, the VRAM share, the wait), the peer launched first or after the first rings
    auto routed = [&](int T, int w, int abandon_at) {
        std::memset(h_words, 0, 256);
        h_words[48] = 0xfffffff0u;   // the CPU tier: never waited for
        const bool late = rng() % 4 == 0;
        if (!late) peer_launch(RINGS);
        for (int r = 0; r < RINGS; ++r) {
            if (r == abandon_at) break;
            K::DmRouteArgs ra;
            ra.ids = d_ids + (size_t) r * K::kDmCap; ra.x = d_x; ra.n_tok = T; ra.k = (int) KK; ra.n_embd = (int) H;
            ra.n_expert = (int) NE; ra.layer = r; ra.res0 = d_res0; ra.res1 = d_res1; ra.cache_base = blob0;
            ra.blob = (long long) L.bytes; ra.plan = d_plan; ra.xq = d_xq; ra.ring_m = h_rings + r;
            ra.x_m = h_x + (size_t) r * MT * H; ra.xq_m = h_xq + r * xq_stride; ra.host_seq_m = h_words;
            ra.peer_seq_m = h_words + 16; ra.ring = (uint32_t) r + 1; ra.ctr = d_ctr; ra.rows = warm;
            K::dec_moe_route(ra, s0);
            if (r % 3 == 0)
                K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok,
                                         T * (int) KK, T * (int) KK, d_xq, d_scr, d_parts, s0);
            K::dec_moe_wait(d_plan, h_words + 32, h_words + 48, (uint32_t) r + 1, s0);
            if (late && r == 2) peer_launch(RINGS);
        }
        if (late && abandon_at >= 0 && abandon_at <= 2) peer_launch(RINGS);
        if (!stream_wait(0, s0, 5.0)) hang("routed, CUDA0", w);
        if (abandon_at >= 0) *(volatile uint32_t*) (h_words + 16) = UINT32_MAX;   // the peer stops at its next doorbell
        if (!stream_wait(1, s1, 5.0)) hang(abandon_at >= 0 ? "abandoned, peer" : "routed, peer", w);
    };
    // the peer alone, rung by the host over the rings the last routed window left (each doorbell right after the
    // previous ring landed, the first one before the kernel starts)
    // an earlier entry of a peer expert routed again in a later token moves to the CPU or CUDA0 tier
    auto tear = [&](int T) {
        const int n = T * (int) KK;
        for (int r = 0; r < RINGS; ++r) {
            K::DmRing& R = h_rings[r];
            for (int i = 0; i < n; ++i) {
                if (R.kind[i] != 2) continue;
                for (int j = (i / KK + 1) * KK; j < n; ++j)
                    if (R.ids[j] == R.ids[i] && R.kind[j] == 2 && rng() % 2 == 0) {
                        R.kind[i] = rng() % 2 ? -1 : 0;
                        break;
                    }
            }
            int np = 0;
            for (int i = 0; i < n; ++i) np += R.kind[i] == 2;
            R.n_peer = np;
        }
    };
    auto host_rung = [&](int T, int w) {
        std::memset(h_words, 0, 256);
        peer_launch(RINGS);
        for (int r = 0; r < RINGS; ++r) {
            *(volatile uint32_t*) (h_words + 16) =
                ((uint32_t) r + 1) | (uint32_t) T << 16 | (h_rings[r].n_peer > 0 ? 1u << 28 : 0u);
            if (h_rings[r].n_peer == 0) continue;
            const auto t0 = std::chrono::steady_clock::now();
            while (*(volatile uint32_t*) (h_words + 32) < (uint32_t) r + 1)
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 5.0)
                    hang("host-rung", w);
        }
        if (!stream_wait(1, s1, 5.0)) hang("host-rung, peer exit", w);
    };
    // the last ring's peer rows against native_expert_grouped on the peer
    auto check = [&](int T, int w) {
        const int r = RINGS - 1, n = T * (int) KK;
        G.ptr.clear(); G.start.clear(); G.dst.clear(); G.tok.clear();
        std::vector<int> rows;
        const int32_t* id = ids.data() + (size_t) r * K::kDmCap;
        for (int i = 0; i < n; ++i) {
            if (h_rings[r].kind[i] != 2) continue;
            bool first = true;
            for (int j = 0; j < i; ++j) first &= !(h_rings[r].kind[j] == 2 && id[j] == id[i]);
            if (!first) continue;
            G.ptr.push_back((unsigned long long) (blob1 + (size_t) slot1(r, id[i]) * L.bytes));
            G.start.push_back((int) G.dst.size());
            for (int j = i; j < n; ++j)
                if (h_rings[r].kind[j] == 2 && id[j] == id[i]) { G.dst.push_back(j); G.tok.push_back(j / KK); rows.push_back(j); }
        }
        if (rows.empty()) return 0;
        G.start.push_back((int) G.dst.size());
        ck(cudaSetDevice(1), "dev1");
        const int ng = (int) G.ptr.size();
        // on the stream that reads them: a pageable cudaMemcpy may return before its DMA lands
        ck(cudaMemcpyAsync(G.d_ptr, G.ptr.data(), G.ptr.size() * 8, cudaMemcpyHostToDevice, s1), "up");
        ck(cudaMemcpyAsync(G.d_start, G.start.data(), G.start.size() * 4, cudaMemcpyHostToDevice, s1), "up");
        ck(cudaMemcpyAsync(G.d_n, &ng, 4, cudaMemcpyHostToDevice, s1), "up");
        ck(cudaMemcpyAsync(G.d_dst, G.dst.data(), G.dst.size() * 4, cudaMemcpyHostToDevice, s1), "up");
        ck(cudaMemcpyAsync(G.d_tok, G.tok.data(), G.tok.size() * 4, cudaMemcpyHostToDevice, s1), "up");
        std::vector<float> b(h_peer, h_peer + (size_t) K::kDmCap * H);   // before anything else runs
        K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, K::kDmCap, K::kDmCap, xq1, scr1, ref1, s1);
        ck(cudaStreamSynchronize(s1), "ref");
        const auto a = down(ref1, (size_t) K::kDmCap * H);
        K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, K::kDmCap, K::kDmCap, xq1, scr1, ref1, s1);
        ck(cudaStreamSynchronize(s1), "ref");
        const auto a2 = down(ref1, (size_t) K::kDmCap * H);
        ck(cudaSetDevice(0), "dev0");
        const size_t nd = ndiff_rows(a, b, rows), nr = ndiff_rows(a, a2, rows);
        if (nd || nr) {
            std::vector<int> bad;
            for (int r : rows)
                if (std::memcmp(&a[(size_t) r * H], &b[(size_t) r * H], H * 4) != 0) bad.push_back(r);
            std::string br;
            for (int r : bad) br += " " + std::to_string(r);
            std::printf("  window %d T=%d: last ring's peer rows differ (%zu of %zu; rows%s)%s\n", w, T, nd,
                        rows.size() * H, br.c_str(), nr ? "; the reference differs between two calls" : "");
            ++g_fail;
        }
        return 1;
    };
    int checked = 0, aborted = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < windows; ++w) {
        const int T = 1 + (int) (rng() % MT);
        warm = (int) (rng() % 100) < warm_pct;
        make_window(T);
        const int kind = (int) (rng() % 8);   // 0-4 routed, 5 routed then host-rung, 6-7 abandoned midway
        if (kind <= 5) {
            routed(T, w, -1);
            if (!dup) checked += check(T, w);
            if (kind == 5 || torn) {
                if (torn) tear(T);
                host_rung(T, w);
                if (torn && h_diag[0] == 2u) h_diag[0] = 0;   // a refused ring is the right outcome
            }
        } else {
            routed(T, w, (int) (rng() % RINGS));
            if (h_diag[0] == 3u) h_diag[0] = 0;   // released inside a ring: expected when abandoned
        }
        if (h_diag[0] != 0) {
            ++aborted;
            if (aborted <= 5) std::printf("  window %d T=%d: %s\n", w, T, diag_line().c_str());
            ++g_fail;
        }
        if ((w + 1) % 500 == 0)
            std::printf("  %d windows, %.1f s\n", w + 1,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("stress: %d windows without a hang, %d aborted, %d checked bitwise (the warm-up on in %d%% of them)\n",
                windows, aborted, checked, warm_pct);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: dec_moe_parity <shard1.gguf> [layer,layer,...] [--bench | --stress N [--stress-dup] [--stress-torn] "
                     "[--stress-seed N] [--stress-warm PCT]]\n       dec_moe_parity --nvfp4 [--bench | --stress N]\n       dec_moe_parity --a3b [--bench]\n"
                     "       dec_moe_parity --kq [--bench]\n");
        return 2;
    }
    bool bench = false;
    int stress_n = 0;
    bool stress_dup = false, stress_torn = false;
    unsigned stress_seed = 4242u;
    int stress_warm = 75;
    std::vector<int> layers;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { bench = true; continue; }
        if (std::strcmp(argv[i], "--stress") == 0 && i + 1 < argc) { stress_n = std::atoi(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--stress-dup") == 0) { stress_dup = true; continue; }
        if (std::strcmp(argv[i], "--stress-torn") == 0) { stress_torn = true; continue; }
        if (std::strcmp(argv[i], "--stress-seed") == 0 && i + 1 < argc) { stress_seed = (unsigned) std::atoi(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--stress-warm") == 0 && i + 1 < argc) { stress_warm = std::atoi(argv[++i]); continue; }
        std::stringstream ss(argv[i]);
        std::string t;
        while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str()));
    }
    const bool a3b = std::strcmp(argv[1], "--a3b") == 0;
    const bool nvfp4 = a3b || std::strcmp(argv[1], "--nvfp4") == 0, kq = std::strcmp(argv[1], "--kq") == 0;
    if (a3b) { H = 2048; FF = 512; NE = 256; KK = 8; MT = K::kDmCap / 8; stress_n = 0; }
    const bool synth = nvfp4 || kq;
    std::unique_ptr<basalt::GgufFile> gguf_p;
    if (!synth) gguf_p = std::make_unique<basalt::GgufFile>(argv[1]);
    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "device count");
    const bool two = ndev >= 2;
    std::printf("dec_moe_parity: %d device(s)%s\n", ndev, two ? " (window test on device 1)" : "");
    // the layers' formats; by default the first layer of each pair
    std::vector<std::pair<int, int>> fmt(64, {-1, -1});
    std::vector<int> auto_layers;
    if (nvfp4) { fmt[0] = {40, 40}; auto_layers.push_back(0); layers.clear(); }
    if (kq) {
        fmt[0] = {12, 7}; fmt[1] = {12, 8}; fmt[2] = {13, 8}; fmt[3] = {8, 8}; fmt[4] = {14, 8};
        fmt[5] = {16, 6}; fmt[6] = {22, 6}; fmt[7] = {18, 6}; fmt[8] = {23, 6};
        fmt[9] = {21, 8}; fmt[10] = {23, 8};
        fmt[11] = {22, 7}; fmt[12] = {18, 7}; fmt[13] = {21, 7};
        auto_layers = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}; stress_n = 0;
    }
    for (int l = 0; !synth && l < 64; ++l) {
        const basalt::GgufFile& gguf = *gguf_p;
        const auto* g = gguf.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const auto* d = gguf.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        if (!g || !d) continue;
        fmt[l] = {(int) g->type, (int) d->type};
        bool seen = false;
        for (int a : auto_layers) seen |= fmt[a] == fmt[l];
        if (!seen) auto_layers.push_back(l);
    }
    if (layers.empty()) layers = auto_layers;
    if (stress_n > 0) {   // the first listed layer only
        if (!two || fmt[layers[0]].first < 0) { std::fprintf(stderr, "--stress: two cards and a layer with experts\n"); return 2; }
        stress(gguf_p.get(), layers[0], fmt[layers[0]].first, fmt[layers[0]].second, stress_n, stress_dup, stress_torn, stress_seed,
               stress_warm);
        std::printf("dec_moe_parity --stress: %s\n", g_fail ? "FAILED" : "no hang, bitwise equal");
        return g_fail ? 1 : 0;
    }

    cudaStream_t s0, s1 = nullptr;
    ck(cudaSetDevice(0), "dev0");
    ck(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "stream");
    if (two) {
        ck(cudaSetDevice(1), "dev1");
        ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "stream");
        ck(cudaSetDevice(0), "dev0");
    }
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);

    for (int l : layers) {
        if (l < 0 || l >= 64 || fmt[l].first < 0) { std::printf("layer %d: no experts\n", l); ++g_fail; continue; }
        const int gt = fmt[l].first, dt = fmt[l].second;
        const auto L = K::native_expert_layout(gt, dt, H, FF);
        // the peer and VRAM kernels: one expert width; CUDA0's tail (route, grouped, combine, staged): any the grouped
        // kernels take
        const bool peer_ok = K::dec_moe_formats_ok(gt, dt, H, FF), tail_ok = K::dec_moe_formats_ok(gt, dt, H, FF, -1, false);
        std::printf("layer %d: gate/up type %d, down type %d, %lld wide, %lld-wide experts, %.2f MB per expert, formats %s\n",
                    l, gt, dt, (long long) H, (long long) FF, L.bytes / 1e6,
                    peer_ok ? "covered" : tail_ok ? "covered on CUDA0 (no peer kernel)" : "NOT COVERED");
        if (!tail_ok || (!a3b && !peer_ok)) { ++g_fail; continue; }
        // NX distinct experts' blobs; expert id e uses blob e % NX
        constexpr int NX = 48;
        std::vector<uint8_t> blobs = nvfp4 ? nvfp4_blobs(L, NX, rng) : kq ? kq_blobs(L, NX, rng)
                                                                    : std::vector<uint8_t>((size_t) NX * L.bytes);
        for (int x = 0; !synth && x < NX; ++x) {
            const basalt::GgufFile& gguf = *gguf_p;
            const auto* tg = gguf.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            const auto* tu = gguf.find("blk." + std::to_string(l) + ".ffn_up_exps.weight");
            const auto* td = gguf.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            const size_t E = (size_t) ((x * 37 + 5) % NE);
            uint8_t* b = blobs.data() + (size_t) x * L.bytes;
            std::memcpy(b, gguf.tensor_data(*tg) + E * L.up_off, L.up_off);
            std::memcpy(b + L.up_off, gguf.tensor_data(*tu) + E * L.up_off, L.up_off);
            std::memcpy(b + L.down_off, gguf.tensor_data(*td) + E * (L.bytes - L.down_off), L.bytes - L.down_off);
        }
        std::vector<float> x((size_t) MT * H);
        for (auto& v : x) v = nd(rng);

        struct Dev {
            uint8_t* blob = nullptr;
            float* x = nullptr;
            void* xq = nullptr;
            void* scr = nullptr;
            void* scr2 = nullptr;
            float* out = nullptr;
            float* out2 = nullptr;
        } dv[2];
        for (int d = 0; d < (two ? 2 : 1); ++d) {
            ck(cudaSetDevice(d), "dev");
            dv[d].blob = dmal<uint8_t>(blobs.size());
            ck(cudaMemcpy(dv[d].blob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "blobs");
            dv[d].x = dmal<float>(x.size());
            ck(cudaMemcpy(dv[d].x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
            dv[d].xq = dmal<uint8_t>((size_t) MT * H / 32 * 36);
            K::quantize_q8_1_rows(dv[d].x, MT, H, dv[d].xq, nullptr);
            dv[d].scr = dmal<uint8_t>(K::native_expert_scratch_bytes(K::kDmCap, FF));
            dv[d].scr2 = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes((int) H, (int) FF));
            dv[d].out = dmal<float>((size_t) K::kDmCap * H);
            dv[d].out2 = dmal<float>((size_t) K::kDmCap * H);
        }
        ck(cudaSetDevice(0), "dev0");

        // ---- peer math: groups of 1..8 entries, scattered destinations
        if (!peer_ok) std::printf("  peer math, fused VRAM, two-card window: skipped (their kernels are built for 640-wide experts)\n");
        for (int d = 0; peer_ok && d < (two ? 2 : 1); ++d) {
            ck(cudaSetDevice(d), "dev");
            Groups G;
            const int sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2};
            int e = 0;
            std::vector<int> perm(K::kDmCap);
            for (int i = 0; i < K::kDmCap; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            std::vector<int> rows;
            for (int g = 0; g < 10; ++g) {
                G.ptr.push_back((unsigned long long) (dv[d].blob + (size_t) ((g * 5 + 1) % NX) * L.bytes));
                G.start.push_back(e);
                for (int j = 0; j < sizes[g]; ++j, ++e) {
                    G.tok.push_back((g + 3 * j) % MT);
                    G.dst.push_back(perm[e]);
                    rows.push_back(perm[e]);
                }
            }
            G.start.push_back(e);
            G.upload();
            const cudaStream_t s = d ? s1 : s0;
            ck(cudaMemsetAsync(dv[d].out, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
            ck(cudaMemsetAsync(dv[d].out2, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
            K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, K::kDmCap, K::kDmCap, dv[d].xq,
                                     dv[d].scr, dv[d].out, s);
            K::dec_moe_peer_math_test(L, G.d_ptr, G.d_start, (int) G.ptr.size(), G.d_tok, G.d_dst, dv[d].xq, dv[d].scr2,
                                      dv[d].out2, s);
            ck(cudaStreamSynchronize(s), "peer math");
            const auto a = down(dv[d].out, (size_t) K::kDmCap * H), b = down(dv[d].out2, (size_t) K::kDmCap * H);
            report(d ? "peer math (device 1)" : "peer math (device 0)", l, ndiff_rows(a, b, rows), rows.size() * H);
            if (d == 0 && kq && dt == GGML_TYPE_Q5_1 &&
                (gt == GGML_TYPE_IQ2_S || gt == GGML_TYPE_IQ3_XXS || gt == GGML_TYPE_IQ3_S)) {
                const auto xq = down(static_cast<const uint8_t*>(dv[d].xq), (size_t) MT * H / 32 * 36);
                check_iq_q5_reference(L, blobs, xq, G, b, l, dv[d].blob);

                // Compute the same entries as singleton groups, preserving their activations and destinations.
                std::vector<unsigned long long> singleton_ptrs(e);
                std::vector<int32_t> singleton_starts(e + 1);
                for (size_t group = 0; group < G.ptr.size(); ++group) {
                    for (int i = G.start[group]; i < G.start[group + 1]; ++i) {
                        singleton_ptrs[i] = G.ptr[group];
                        singleton_starts[i] = i;
                    }
                }
                singleton_starts[e] = e;
                ck(cudaMemcpy(G.d_ptr, singleton_ptrs.data(), singleton_ptrs.size() * sizeof(singleton_ptrs[0]),
                              cudaMemcpyHostToDevice), "singleton pointers");
                ck(cudaMemcpy(G.d_start, singleton_starts.data(), singleton_starts.size() * sizeof(singleton_starts[0]),
                              cudaMemcpyHostToDevice), "singleton starts");
                ck(cudaMemsetAsync(dv[d].out2, 0xff, (size_t) K::kDmCap * H * 4, s), "memset");
                K::dec_moe_peer_math_test(L, G.d_ptr, G.d_start, e, G.d_tok, G.d_dst, dv[d].xq, dv[d].scr2, dv[d].out2, s);
                ck(cudaStreamSynchronize(s), "singleton peer math");
                const auto singleton = down(dv[d].out2, (size_t) K::kDmCap * H);
                report("peer math (alone vs group)", l, ndiff_rows(b, singleton, rows), rows.size() * H);
            }
        }
        ck(cudaSetDevice(0), "dev0");

        // ---- route + tail on CUDA0, T = 1, 3, 8 (--a3b: up to the 16 rows of top-8 the tables hold)
        int32_t* d_res0 = dmal<int32_t>(NE);
        int32_t* d_res1 = dmal<int32_t>(NE);
        std::vector<int32_t> res0(NE), res1(NE);
        for (int e = 0; e < NE; ++e) {
            const int r = (int) (rng() % 8);
            res0[e] = r < 6 ? e % NX : -1;            // the slot = the blob
            res1[e] = r == 6 ? e % NX : -1;
        }
        if (a3b) { res0[7] = 7 % NX; res1[7] = -1; }   // the expert every token routes to is CUDA0's
        ck(cudaMemcpy(d_res0, res0.data(), NE * 4, cudaMemcpyHostToDevice), "res");
        ck(cudaMemcpy(d_res1, res1.data(), NE * 4, cudaMemcpyHostToDevice), "res");
        K::DmPlan* d_plan = dmal<K::DmPlan>(1);
        void* d_xq2 = dmal<uint8_t>((size_t) MT * H / 32 * 36);
        int32_t* d_ids = dmal<int32_t>(K::kDmCap);
        float* d_w = dmal<float>(K::kDmCap);
        float* d_sh = dmal<float>((size_t) MT * H);
        float* d_bo = dmal<float>((size_t) MT * H);
        float* d_bo2 = dmal<float>((size_t) MT * H);
        float* d_parts = dmal<float>((size_t) K::kDmCap * H);
        float* d_hit = dmal<float>((size_t) K::kDmCap * H);
        unsigned int* d_ctr = dmal<unsigned int>(4);
        void* d_vscr = dmal<uint8_t>(K::dec_moe_vram_scratch_bytes((int) FF));
        unsigned int* d_vsync = dmal<unsigned int>(K::kDmCap + 1);
        constexpr int RINGS = 48;
        K::DmRing* h_rings = hmap<K::DmRing>(RINGS);
        float* h_x = hmap<float>((size_t) RINGS * MT * H);
        uint8_t* h_xq = hmap<uint8_t>((size_t) RINGS * MT * H / 32 * 36);
        uint32_t* h_words = hmap<uint32_t>(64);   // [0] host seq [16] peer seq [32] peer done [48] host flag
        float* h_cpu = hmap<float>((size_t) K::kDmCap * H);
        float* h_peer = hmap<float>((size_t) K::kDmCap * H);
        float* h_ymiss = hmap<float>((size_t) K::kDmCap * H);
        const size_t xq_stride = (size_t) MT * H / 32 * 36;
        const std::vector<int> Ts = a3b ? std::vector<int>{1, 3, 8, 9, 12, 16} : std::vector<int>{1, 3, 8};
        for (int T : Ts) {
            const int n = T * (int) KK;
            std::vector<int32_t> ids(n);
            for (int t = 0; t < T; ++t) {
                std::vector<int> pick;
                while ((int) pick.size() < KK) {
                    const int e = (int) (rng() % 64);   // a small pool: tokens share experts
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                // --a3b: every token routes to expert 7 too, so a window of 16 rows makes a group of 16 entries
                if (a3b && std::find(pick.begin(), pick.end(), 7) == pick.end()) pick[(size_t) (t % KK)] = 7;
                for (int j = 0; j < KK; ++j) ids[t * KK + j] = pick[j];
            }
            std::vector<float> w(n), sh((size_t) T * H), cpu((size_t) n * H), peer((size_t) n * H);
            for (auto& v : w) v = std::fabs(nd(rng)) * 0.1f;
            for (auto& v : sh) v = nd(rng);
            for (auto& v : cpu) v = nd(rng);
            for (auto& v : peer) v = nd(rng);
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");
            ck(cudaMemcpy(d_w, w.data(), n * 4, cudaMemcpyHostToDevice), "w");
            ck(cudaMemcpy(d_sh, sh.data(), sh.size() * 4, cudaMemcpyHostToDevice), "sh");
            std::memcpy(h_cpu, cpu.data(), cpu.size() * 4);
            std::memcpy(h_peer, peer.data(), peer.size() * 4);
            std::memset(h_words, 0, 256);
            K::DmRouteArgs ra;
            ra.ids = d_ids; ra.x = dv[0].x; ra.n_tok = T; ra.k = (int) KK; ra.n_embd = (int) H; ra.n_expert = (int) NE;
            ra.layer = l; ra.res0 = d_res0; ra.res1 = d_res1; ra.cache_base = dv[0].blob; ra.slot_off = nullptr;
            ra.blob = (long long) L.bytes; ra.plan = d_plan; ra.xq = d_xq2; ra.ring_m = h_rings + 5;
            ra.x_m = h_x + (size_t) 5 * MT * H; ra.xq_m = h_xq + 5 * xq_stride; ra.host_seq_m = h_words;
            ra.peer_seq_m = h_words + 16; ra.ring = 6; ra.ctr = d_ctr;
            K::dec_moe_route(ra, s0);
            ck(cudaStreamSynchronize(s0), "route");
            // reference: kinds, groups, xq
            std::vector<int32_t> kind(n);
            int nc = 0, np = 0;
            for (int i = 0; i < n; ++i) {
                kind[i] = res0[ids[i]] >= 0 ? 0 : res1[ids[i]] >= 0 ? 2 : -1;
                nc += kind[i] < 0;
                np += kind[i] == 2;
            }
            K::DmPlan P;
            ck(cudaMemcpy(&P, d_plan, sizeof P, cudaMemcpyDeviceToHost), "plan");
            size_t bad = 0;
            std::vector<int> seen(n, 0);
            for (int g = 0; g < P.counts[0]; ++g)
                for (int e = P.start[g]; e < P.start[g + 1]; ++e) {
                    const int i = P.dst[e];
                    bad += i < 0 || i >= n || kind[i] != 0 || P.tok[e] != i / KK ||
                           P.ptr[g] != (unsigned long long) (dv[0].blob + (size_t) res0[ids[i]] * L.bytes);
                    if (i >= 0 && i < n) ++seen[i];
                }
            for (int i = 0; i < n; ++i) bad += (kind[i] == 0) != (seen[i] == 1) || P.kind[i] != kind[i] ||
                                               h_rings[5].kind[i] != kind[i] || h_rings[5].ids[i] != ids[i];
            bad += P.counts[2] != np || P.counts[3] != nc || h_rings[5].n_peer != np || h_rings[5].n_cpu != nc ||
                   h_rings[5].n_tok != T || h_words[0] != 6 || (h_words[16] & 0xffffu) != 6 ||
                   ((h_words[16] >> 16) & 0xffu) != (uint32_t) T || ((h_words[16] >> 28) & 1u) != (np > 0 ? 1u : 0u);
            const auto q1 = down((const uint8_t*) dv[0].xq, (size_t) T * H / 32 * 36);
            const auto q2 = down((const uint8_t*) d_xq2, (size_t) T * H / 32 * 36);
            bad += std::memcmp(q1.data(), q2.data(), q1.size()) != 0;
            if (np > 0) bad += std::memcmp(q1.data(), h_xq + 5 * xq_stride, q1.size()) != 0;
            if (nc > 0) bad += std::memcmp(x.data(), h_x + (size_t) 5 * MT * H, (size_t) T * H * 4) != 0;
            char what[64];
            std::snprintf(what, sizeof what, "route T=%d (%d cpu, %d peer)", T, nc, np);
            report(what, l, bad, (size_t) n);
            {   // the split route (mode 1 then mode 2) leaves every byte the one launch left
                const std::vector<uint8_t> ring0((const uint8_t*) (h_rings + 5), (const uint8_t*) (h_rings + 6));
                const std::vector<uint8_t> xm0((const uint8_t*) (h_x + (size_t) 5 * MT * H),
                                               (const uint8_t*) (h_x + (size_t) 5 * MT * H + (size_t) T * H));
                const std::vector<uint8_t> xqm0(h_xq + 5 * xq_stride, h_xq + 5 * xq_stride + q1.size());
                const uint32_t w0 = h_words[0], w16 = h_words[16];
                h_rings[5] = K::DmRing{};
                std::memset(h_x + (size_t) 5 * MT * H, 0, (size_t) T * H * 4);
                std::memset(h_xq + 5 * xq_stride, 0, q1.size());
                h_words[0] = h_words[16] = 0;
                ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                ck(cudaMemsetAsync(d_xq2, 0xee, q1.size(), s0), "memset");
                void* d_pub = dmal<uint8_t>(xq_stride);
                K::DmRouteArgs r1 = ra, r2 = ra;
                r1.mode = 1; r2.mode = 2; r2.xq_pub = d_pub;
                K::dec_moe_route(r1, s0);
                K::dec_moe_route(r2, s0);
                ck(cudaStreamSynchronize(s0), "split route");
                K::DmPlan P2;
                ck(cudaMemcpy(&P2, d_plan, sizeof P2, cudaMemcpyDeviceToHost), "plan");
                const auto q3 = down((const uint8_t*) d_xq2, q1.size());
                size_t bad2 = std::memcmp(P.counts, P2.counts, sizeof P.counts) != 0;
                for (int g = 0; g <= P.counts[0]; ++g) bad2 += P.start[g] != P2.start[g] || (g < P.counts[0] && P.ptr[g] != P2.ptr[g]);
                for (int e = 0; e < P.counts[1]; ++e) bad2 += P.dst[e] != P2.dst[e] || P.tok[e] != P2.tok[e];
                for (int i = 0; i < n; ++i) bad2 += P.kind[i] != P2.kind[i];
                bad2 += std::memcmp(q3.data(), q2.data(), q2.size()) != 0;
                bad2 += std::memcmp(ring0.data(), h_rings + 5, ring0.size()) != 0;
                if (nc > 0) bad2 += std::memcmp(xm0.data(), h_x + (size_t) 5 * MT * H, xm0.size()) != 0;
                if (np > 0) bad2 += std::memcmp(xqm0.data(), h_xq + 5 * xq_stride, xqm0.size()) != 0;
                bad2 += h_words[0] != w0 || h_words[16] != w16;
                cudaFree(d_pub);
                std::snprintf(what, sizeof what, "split route T=%d", T);
                report(what, l, bad2, (size_t) 6);
            }

            // tail: new = grouped into parts by the device plan, then dec_moe_combine reading the tiers' rows
            ck(cudaMemsetAsync(d_parts, 0xff, (size_t) K::kDmCap * H * 4, s0), "memset");
            K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok, n, n,
                                     d_xq2, dv[0].scr, d_parts, s0);
            h_words[32] = 6;
            h_words[48] = 6;
            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo, H, KK, T, h_words + 32, h_words + 48, 6, s0);
            // old: the mapped rows (CPU and peer rows, zeros at hits), copied with the hit rows zeroed, the hits
            // added, then the native combine
            for (int i = 0; i < n; ++i)
                std::memcpy(h_ymiss + (size_t) i * H, kind[i] == 0 ? std::vector<float>(H, 0.f).data()
                                                      : (kind[i] == 2 ? peer.data() : cpu.data()) + (size_t) i * H, H * 4);
            float* d_parts2 = d_hit + 0;   // reuse: hit rows go to d_hit, parts2 is a second buffer below
            float* d_p2 = dmal<float>((size_t) K::kDmCap * H);
            ck(cudaMemsetAsync(d_hit, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
            K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok, n, n,
                                     d_xq2, dv[0].scr, d_parts2, s0);
            K::copy_rows_from_mapped(d_p2, h_ymiss, n, H, d_plan->dst, d_plan->counts + 1, s0);
            K::moe_hit_add(d_p2, d_parts2, d_plan->dst, d_plan->counts + 1, n, H, s0);
            K::native_moe_combine_multi(d_p2, d_w, d_sh, d_bo2, H, KK, T, s0);
            ck(cudaStreamSynchronize(s0), "tail");
            const auto a = down(d_bo, (size_t) T * H), b = down(d_bo2, (size_t) T * H);
            size_t nd2 = 0;
            for (size_t i = 0; i < a.size(); ++i) nd2 += std::memcmp(&a[i], &b[i], 4) != 0;
            std::snprintf(what, sizeof what, "tail T=%d", T);
            report(what, l, nd2, a.size());
            cudaFree(d_p2);
            if (bench) {   // the combine alone, tiers landed 
                const double uc = time_us(s0, 200, [&] {
                    K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo, H, KK, T, h_words + 32,
                                       h_words + 48, 6, s0);
                });
                std::printf("  bench: combine T=%d (%d peer, %d cpu rows of %d): %.2f us per launch\n", T, np, nc, n, uc);
            }
            {   // the combine without its own wait (verify's call; DEC_GLUE & 4 takes the four-column kernel)
                float* d_bo3 = dmal<float>((size_t) MT * H);
                K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo3, H, KK, T, nullptr, nullptr, 6, s0);
                ck(cudaStreamSynchronize(s0), "combine");
                const auto c3 = down(d_bo3, (size_t) T * H);
                size_t nd3 = 0;
                for (size_t i = 0; i < a.size(); ++i) nd3 += std::memcmp(&a[i], &c3[i], 4) != 0;
                std::snprintf(what, sizeof what, "combine, no wait T=%d", T);
                report(what, l, nd3, a.size());
                if (bench) {
                    const double uc = time_us(s0, 200, [&] {
                        K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo3, H, KK, T, nullptr, nullptr, 6, s0);
                    });
                    std::printf("  bench: combine, no wait T=%d (%d peer, %d cpu rows of %d): %.2f us per launch\n", T, np,
                                nc, n, uc);
                }
                cudaFree(d_bo3);
            }
            // the combine waiting for the CPU pool's word itself (verify's call without --wait-stats, no wait launch):
            // the same sums with the words there from the start, and with the peer's rows and then the pool's word
            // landing while it waits; the peer rows it read hold the tag word again, cpu_seen holds the ring
            for (int late = 0; late < 2; ++late) {
                float* d_bo4 = dmal<float>((size_t) MT * H);
                unsigned* d_seen = dmal<unsigned>(1);
                const unsigned prev = 5;
                ck(cudaMemcpy(d_seen, &prev, 4, cudaMemcpyHostToDevice), "seen");
                const uint32_t tagw = K::dec_moe_tag_word();
                for (int i = 0; i < n; ++i)
                    if (kind[i] == 2)
                        for (int c = 0; c < (int) H; ++c)
                            if (late) std::memcpy(h_peer + (size_t) i * H + c, &tagw, 4);
                *(volatile uint32_t*) (h_words + 32) = late ? 5u : 6u;
                *(volatile uint32_t*) (h_words + 48) = late ? 5u : 6u;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo4, H, KK, T, nullptr, nullptr, 6, s0, false,
                                   h_words + 32, h_words + 48, d_seen);
                if (late) {   // the peer's rows land, then the pool's word
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    // Write each word once in order: glibc memcpy can issue overlapping 64-byte vector stores
                    // that overwrite the tag word the combine kernel already restored for that line.
                    for (int i = 0; i < n; ++i) {
                        if (kind[i] != 2) continue;
                        auto* dst = reinterpret_cast<volatile uint32_t*>(h_peer + (size_t) i * H);
                        const auto* src = reinterpret_cast<const uint32_t*>(peer.data() + (size_t) i * H);
                        for (int c = 0; c < (int) H; ++c) dst[c] = src[c];
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile uint32_t*) (h_words + 32) = 6u;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    *(volatile uint32_t*) (h_words + 48) = 6u;
                }
                ck(cudaStreamSynchronize(s0), "combine, own wait");
                const auto c4 = down(d_bo4, (size_t) T * H);
                size_t out_diff = 0, tag_diff = 0;
                for (size_t i = 0; i < a.size(); ++i) out_diff += std::memcmp(&a[i], &c4[i], 4) != 0;
                unsigned seen = 0;
                ck(cudaMemcpy(&seen, d_seen, 4, cudaMemcpyDeviceToHost), "seen");
                const size_t seen_diff = seen != 6u;
                for (int i = 0; i < n; ++i) {
                    if (kind[i] != 2) continue;
                    float* r = h_peer + (size_t) i * H;
                    for (int c = 0; c < (int) H; ++c) {
                        uint32_t u;
                        std::memcpy(&u, r + c, 4);
                        tag_diff += u != tagw;
                    }
                    std::memcpy(r, peer.data() + (size_t) i * H, H * 4);   // for the cases below
                }
                const size_t nd4 = out_diff + seen_diff + tag_diff;
                if (nd4)
                    std::printf("    detail: out=%zu seen=%u (want 6) tags_not_restored=%zu\n",
                                out_diff, seen, tag_diff);
                std::snprintf(what, sizeof what, "combine, own wait%s T=%d", late ? " (landing late)" : "", T);
                report(what, l, nd4, a.size());
                if (bench && !late) {   // one launch at a time: each puts back the tag words the next would wait on
                    cudaEvent_t b0, b1;
                    cudaEventCreate(&b0);
                    cudaEventCreate(&b1);
                    float best = 1e30f;
                    for (int rep = 0; rep < 25; ++rep) {
                        for (int i = 0; i < n; ++i)
                            if (kind[i] == 2) std::memcpy(h_peer + (size_t) i * H, peer.data() + (size_t) i * H, H * 4);
                        ck(cudaMemcpy(d_seen, &prev, 4, cudaMemcpyHostToDevice), "seen");
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        cudaEventRecord(b0, s0);
                        K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_bo4, H, KK, T, nullptr, nullptr, 6, s0,
                                           false, h_words + 32, h_words + 48, d_seen);
                        cudaEventRecord(b1, s0);
                        cudaEventSynchronize(b1);
                        float ms = 0.f;
                        cudaEventElapsedTime(&ms, b0, b1);
                        if (rep > 4) best = std::min(best, ms);
                    }
                    std::printf("  bench: combine, own wait T=%d (%d peer, %d cpu rows of %d): %.2f us per launch\n", T, np,
                                nc, n, 1e3 * best);
                    cudaEventDestroy(b0);
                    cudaEventDestroy(b1);
                    for (int i = 0; i < n; ++i)
                        if (kind[i] == 2) std::memcpy(h_peer + (size_t) i * H, peer.data() + (size_t) i * H, H * 4);
                }
                cudaFree(d_bo4);
                cudaFree(d_seen);
            }
            {   // the shared expert's gate applied in the combine (each variant) against the same combine of a shared
                // row gated before it (one IEEE product per value, as the shared expert's own gate kernel makes it)
                std::vector<float> g(T), shg(sh.size());
                for (auto& v : g) v = 1.0f / (1.0f + std::exp(-nd(rng)));
                for (int t = 0; t < T; ++t)
                    for (int c = 0; c < (int) H; ++c) {
                        volatile float p = sh[(size_t) t * H + c] * g[t];
                        shg[(size_t) t * H + c] = p;
                    }
                float* d_g = dmal<float>(MT);
                float* d_shg = dmal<float>((size_t) MT * H);
                float* d_b0 = dmal<float>((size_t) MT * H);
                float* d_b1 = dmal<float>((size_t) MT * H);
                unsigned* d_seen = dmal<unsigned>(1);
                ck(cudaMemcpy(d_g, g.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "g");
                ck(cudaMemcpy(d_shg, shg.data(), shg.size() * 4, cudaMemcpyHostToDevice), "shg");
                for (int var = 0; var < 3; ++var) {   // 0: no wait, 1: its own wait, 2: every block waits (peer_done)
                    for (int gated = 0; gated < 2; ++gated) {
                        const unsigned prev = 5;
                        ck(cudaMemcpy(d_seen, &prev, 4, cudaMemcpyHostToDevice), "seen");
                        *(volatile uint32_t*) (h_words + 32) = 6u;
                        *(volatile uint32_t*) (h_words + 48) = 6u;
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        float* const out = gated ? d_b1 : d_b0;
                        const float* const shr = gated ? d_sh : d_shg;
                        const float* const gp = gated ? d_g : nullptr;
                        if (var == 0)
                            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, shr, out, H, KK, T, nullptr, nullptr, 6,
                                               s0, false, nullptr, nullptr, nullptr, gp);
                        else if (var == 1)
                            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, shr, out, H, KK, T, nullptr, nullptr, 6,
                                               s0, false, h_words + 32, h_words + 48, d_seen, gp);
                        else
                            K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, shr, out, H, KK, T, h_words + 32,
                                               h_words + 48, 6, s0, false, nullptr, nullptr, nullptr, gp);
                        ck(cudaStreamSynchronize(s0), "gated combine");
                        for (int i = 0; i < n; ++i)   // the own-wait variant leaves the tag word in the peer rows it read
                            if (kind[i] == 2) std::memcpy(h_peer + (size_t) i * H, peer.data() + (size_t) i * H, H * 4);
                    }
                    const auto c0 = down(d_b0, (size_t) T * H), c1 = down(d_b1, (size_t) T * H);
                    size_t ndg = 0;
                    for (size_t i = 0; i < c0.size(); ++i) ndg += std::memcmp(&c0[i], &c1[i], 4) != 0;
                    std::snprintf(what, sizeof what, "combine, gate inside (%s) T=%d",
                                  var == 0 ? "no wait" : var == 1 ? "own wait" : "block waits", T);
                    report(what, l, ndg, c0.size());
                }
                cudaFree(d_g);
                cudaFree(d_shg);
                cudaFree(d_b0);
                cudaFree(d_b1);
                cudaFree(d_seen);
            }

            // DEC_GLUE: the plan built in the gate/up launch (+ the ring launch's kinds) vs the route's plan,
            // its rows vs native_expert_grouped's (d_parts2); needs DEC_GU2=2
            if (K::dec_moe_glue_ok(L)) {
                std::vector<unsigned long long> pt(NE);
                for (int e = 0; e < NE; ++e)
                    pt[e] = res0[e] >= 0 ? (unsigned long long) (dv[0].blob + (size_t) res0[e] * L.bytes) : 0ull;
                unsigned long long* d_pt = dmal<unsigned long long>(NE);
                ck(cudaMemcpy(d_pt, pt.data(), NE * 8, cudaMemcpyHostToDevice), "ptab");
                float* d_p4 = dmal<float>((size_t) K::kDmCap * H);
                void* d_pub = dmal<uint8_t>(xq_stride);
                ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                K::DmRouteArgs r2 = ra;
                r2.mode = 2; r2.xq_pub = d_pub; r2.kinds = true;
                K::dec_moe_route(r2, s0);
                K::DmGlueArgs ga;
                ga.ids = d_ids; ga.ptab = d_pt; ga.n_tok = T; ga.k = (int) KK; ga.n_expert = (int) NE;
                ga.plan = d_plan; ga.xq = d_xq2;
                K::dec_moe_glue(L, ga, dv[0].scr, d_p4, n, s0);
                ck(cudaStreamSynchronize(s0), "glue");
                K::DmPlan P2;
                ck(cudaMemcpy(&P2, d_plan, sizeof P2, cudaMemcpyDeviceToHost), "plan");
                size_t bad3 = std::memcmp(P.counts, P2.counts, sizeof P.counts) != 0;
                for (int g = 0; g <= P.counts[0]; ++g) bad3 += P.start[g] != P2.start[g] || (g < P.counts[0] && P.ptr[g] != P2.ptr[g]);
                for (int e = 0; e < P.counts[1]; ++e) bad3 += P.dst[e] != P2.dst[e] || P.tok[e] != P2.tok[e];
                for (int i = 0; i < n; ++i) bad3 += P.kind[i] != P2.kind[i];
                std::snprintf(what, sizeof what, "glue plan T=%d", T);
                report(what, l, bad3, (size_t) n);
                const auto a4 = down(d_parts2, (size_t) n * H), b4 = down(d_p4, (size_t) n * H);
                std::vector<int> rows;
                for (int i = 0; i < n; ++i) if (kind[i] == 0) rows.push_back(i);
                std::snprintf(what, sizeof what, "glue rows T=%d (%d groups)", T, P.counts[0]);
                report(what, l, ndiff_rows(a4, b4, rows), rows.size() * H);
                {   // the ring's work in the launch: the ring, the mapped rows, the words and the kinds as route's
                    const std::vector<uint8_t> ring0((const uint8_t*) (h_rings + 5), (const uint8_t*) (h_rings + 6));
                    const std::vector<uint8_t> xm0((const uint8_t*) (h_x + (size_t) 5 * MT * H),
                                                   (const uint8_t*) (h_x + (size_t) 5 * MT * H + (size_t) T * H));
                    const size_t nq = (size_t) T * H / 32 * 36;
                    const std::vector<uint8_t> xqm0(h_xq + 5 * xq_stride, h_xq + 5 * xq_stride + nq);
                    h_rings[5] = K::DmRing{};
                    std::memset(h_x + (size_t) 5 * MT * H, 0, (size_t) T * H * 4);
                    std::memset(h_xq + 5 * xq_stride, 0, nq);
                    h_words[0] = h_words[16] = 0;
                    ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                    ck(cudaMemsetAsync(d_p4, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                    K::DmGlueArgs gr = ga;
                    gr.ring_on = true; gr.ring = r2;
                    K::dec_moe_glue(L, gr, dv[0].scr, d_p4, n, s0);
                    ck(cudaStreamSynchronize(s0), "glue ring");
                    K::DmPlan P3;
                    ck(cudaMemcpy(&P3, d_plan, sizeof P3, cudaMemcpyDeviceToHost), "plan");
                    size_t bad4 = std::memcmp(P.counts, P3.counts, sizeof P.counts) != 0;
                    for (int g = 0; g <= P.counts[0]; ++g) bad4 += P.start[g] != P3.start[g] || (g < P.counts[0] && P.ptr[g] != P3.ptr[g]);
                    for (int e = 0; e < P.counts[1]; ++e) bad4 += P.dst[e] != P3.dst[e] || P.tok[e] != P3.tok[e];
                    for (int i = 0; i < n; ++i) bad4 += P.kind[i] != P3.kind[i];
                    bad4 += std::memcmp(ring0.data(), h_rings + 5, ring0.size()) != 0;
                    if (nc > 0) bad4 += std::memcmp(xm0.data(), h_x + (size_t) 5 * MT * H, xm0.size()) != 0;
                    if (np > 0) bad4 += std::memcmp(xqm0.data(), h_xq + 5 * xq_stride, nq) != 0;
                    bad4 += h_words[0] != 6 || (h_words[16] & 0xffffu) != 6;
                    std::snprintf(what, sizeof what, "glue ring T=%d", T);
                    report(what, l, bad4, (size_t) n);
                    const auto c4 = down(d_p4, (size_t) n * H);
                    std::snprintf(what, sizeof what, "glue ring rows T=%d", T);
                    report(what, l, ndiff_rows(a4, c4, rows), rows.size() * H);
                    // the ring's block started with the read and released by its counts (verify's call): the same header,
                    // kinds, words and q8_1 rows, every token's FFN input rows, the counts zeroed
                    {
                        std::memset(h_xq + 5 * xq_stride, 0, nq);
                        std::memset(h_x + (size_t) 5 * MT * H, 0, (size_t) T * H * 4);
                        h_rings[5] = K::DmRing{};
                        h_words[0] = h_words[16] = 0;
                        unsigned int* d_pc = dmal<unsigned int>(3);
                        const unsigned int counts[3] = {81, 1, 1};
                        ck(cudaMemcpy(d_pc, counts, 12, cudaMemcpyHostToDevice), "counts");
                        ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                        ck(cudaMemsetAsync(d_p4, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                        K::DmGlueArgs gp = ga;
                        gp.ring_on = true; gp.ring = r2; gp.ring.pub_ctr = d_pc; gp.ring.pub_target = counts[0];
                        K::dec_moe_glue(L, gp, dv[0].scr, d_p4, n, s0);
                        ck(cudaStreamSynchronize(s0), "glue ring, counted");
                        K::DmPlan P5;
                        ck(cudaMemcpy(&P5, d_plan, sizeof P5, cudaMemcpyDeviceToHost), "plan");
                        unsigned int left[3] = {1, 1, 1};
                        ck(cudaMemcpy(left, d_pc, 12, cudaMemcpyDeviceToHost), "counts");
                        size_t bad5 = std::memcmp(P.counts, P5.counts, sizeof P.counts) != 0 || left[0] != 0 || left[1] != 0 ||
                                      left[2] != 0;
                        for (int g = 0; g <= P.counts[0]; ++g) bad5 += P.start[g] != P5.start[g] || (g < P.counts[0] && P.ptr[g] != P5.ptr[g]);
                        for (int e = 0; e < P.counts[1]; ++e) bad5 += P.dst[e] != P5.dst[e] || P.tok[e] != P5.tok[e];
                        for (int i = 0; i < n; ++i) bad5 += P.kind[i] != P5.kind[i];
                        bad5 += std::memcmp(ring0.data(), h_rings + 5, ring0.size()) != 0;
                        bad5 += std::memcmp(q1.data(), h_xq + 5 * xq_stride, nq) != 0;
                        for (int t = 0; t < T; ++t) {   // every token's row is the FFN input
                            const float* row = h_x + (size_t) 5 * MT * H + (size_t) t * H;
                            bad5 += std::memcmp(row, x.data() + (size_t) t * H, H * 4) != 0;
                        }
                        bad5 += h_words[0] != 6 || (h_words[16] & 0xffffu) != 6 || ((h_words[16] >> 16) & 0xffu) != (uint32_t) T ||
                                ((h_words[16] >> 28) & 1u) != (np > 0 ? 1u : 0u);
                        std::snprintf(what, sizeof what, "glue ring, counted T=%d", T);
                        report(what, l, bad5, (size_t) n);
                        const auto c5 = down(d_p4, (size_t) n * H);
                        std::snprintf(what, sizeof what, "glue ring rows, counted T=%d", T);
                        report(what, l, ndiff_rows(a4, c5, rows), rows.size() * H);
                        // the landed words (an adaptive round's copies into the slots): with the layer's word at the
                        // need the rows are the launch's without the words; with the word short, the blobs are garbage
                        // until a copy on another stream puts them back and raises the word after them, and the launch
                        // must still be waiting when that starts and end with the same rows
                        {
                            unsigned int* d_lw = dmal<unsigned int>(2);
                            uint32_t* h_lw = nullptr;
                            uint8_t* h_blobs = nullptr;
                            ck(cudaHostAlloc((void**) &h_lw, 64, cudaHostAllocPortable), "pinned");
                            ck(cudaHostAlloc((void**) &h_blobs, blobs.size(), cudaHostAllocPortable), "pinned");
                            std::memcpy(h_blobs, blobs.data(), blobs.size());
                            h_lw[0] = 1u;
                            cudaStream_t sc;
                            ck(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking), "stream");
                            cudaEvent_t e_glue, e_word;
                            ck(cudaEventCreate(&e_glue), "event");
                            ck(cudaEventCreate(&e_word), "event");
                            for (int counted = 0; counted < 2; ++counted) {
                                for (int late = 0; late < 2; ++late) {
                                    K::DmGlueArgs gl = counted ? gp : gr;
                                    gl.landed = d_lw;
                                    gl.landed_need = d_lw + 1;
                                    ck(cudaMemset(d_lw, 0, 8), "words");
                                    if (late) {
                                        ck(cudaMemcpy(d_lw + 1, h_lw, 4, cudaMemcpyHostToDevice), "need");
                                        ck(cudaMemset(dv[0].blob, 0x5a, blobs.size()), "garble");
                                    }
                                    ck(cudaMemcpy(d_pc, counts, 12, cudaMemcpyHostToDevice), "counts");
                                    ck(cudaMemsetAsync(d_p4, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                                    ck(cudaDeviceSynchronize(), "landed setup");
                                    K::dec_moe_glue(L, gl, dv[0].scr, d_p4, n, s0);
                                    ck(cudaEventRecord(e_glue, s0), "event");
                                    bool early = false;
                                    if (late) {
                                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                                        early = cudaEventQuery(e_glue) == cudaSuccess;
                                        ck(cudaMemcpyAsync(dv[0].blob, h_blobs, blobs.size(), cudaMemcpyHostToDevice, sc), "blobs back");
                                        ck(cudaMemcpyAsync(d_lw, h_lw, 4, cudaMemcpyHostToDevice, sc), "word");
                                        ck(cudaEventRecord(e_word, sc), "event");
                                    }
                                    ck(cudaStreamSynchronize(s0), "landed glue");
                                    ck(cudaStreamSynchronize(sc), "landed copies");
                                    float after = 1.0f;
                                    if (late) ck(cudaEventElapsedTime(&after, e_word, e_glue), "elapsed");
                                    const auto c6 = down(d_p4, (size_t) n * H);
                                    std::snprintf(what, sizeof what, "glue rows, landed%s%s T=%d", counted ? ", counted" : "",
                                                  late ? " late" : "", T);
                                    report(what, l, ndiff_rows(a4, c6, rows) + (early ? 1 : 0) + (after < 0.0f ? 1 : 0),
                                           rows.size() * H);
                                }
                            }
                            cudaEventDestroy(e_glue);
                            cudaEventDestroy(e_word);
                            cudaStreamDestroy(sc);
                            cudaFreeHost(h_blobs);
                            cudaFreeHost(h_lw);
                            cudaFree(d_lw);
                        }
                        cudaFree(d_pc);
                    }
                    std::memcpy(h_x + (size_t) 5 * MT * H, xm0.data(), xm0.size());
                }
                if (bench) {
                    const double ug = time_us(s0, 200, [&] { K::dec_moe_glue(L, ga, dv[0].scr, d_p4, n, s0); });
                    const double ur = time_us(s0, 200, [&] {
                        K::DmRouteArgs r1 = ra;
                        r1.mode = 1;
                        K::dec_moe_route(r1, s0);
                        K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok,
                                                 n, n, d_xq2, dv[0].scr, d_parts2, s0);
                    });
                    unsigned int* d_lw0 = dmal<unsigned int>(2);   // landed words at their need: the check alone
                    K::DmGlueArgs gw = ga;
                    gw.landed = d_lw0;
                    gw.landed_need = d_lw0 + 1;
                    const double ul = time_us(s0, 200, [&] { K::dec_moe_glue(L, gw, dv[0].scr, d_p4, n, s0); });
                    cudaFree(d_lw0);
                    const double mb = (double) P.counts[0] * (double) L.bytes / 1e6;   // the VRAM groups' expert bytes
                    std::printf("  bench: T=%d route + grouped %.2f us, glue %.2f us, glue with landed words %.2f us (%d groups, "
                                "%.1f MB: %.0f vs %.0f GB/s)\n",
                                T, ur, ug, ul, P.counts[0], mb, mb * 1e3 / ur, mb * 1e3 / ug);
                }
                cudaFree(d_pt); cudaFree(d_p4); cudaFree(d_pub);
            } else {
                std::printf("  glue: skipped (DEC_GU2=2 not set or formats)\n");
            }

            // the staged share (no peers): the last stage_k[m] of a layer's m distinct CPU misses go to CUDA0, their blobs
            // copied from host RAM into staging (dec_moe_stage) and computed by its grouped kernel.  The route's, the
            // ring's, the glue's and the stage kernel's kinds against a CPU reference, the staged lists and bytes, and
            // the tail against the same window with those experts resident in VRAM (the same bits)
            if (L.bytes % 16 == 0) {
                const int64_t stride = K::dec_moe_stage_stride((int64_t) L.bytes);
                // host copies of the blobs, each 16-byte aligned at a varying offset within its 128-byte line
                const size_t hstride = ((size_t) L.bytes + 255) / 128 * 128;
                uint8_t* h_sb = hmap<uint8_t>((size_t) NX * hstride);
                for (int x2 = 0; x2 < NX; ++x2)
                    std::memcpy(h_sb + (size_t) x2 * hstride + (size_t) (x2 % 8) * 16, blobs.data() + (size_t) x2 * L.bytes,
                                L.bytes);
                uint8_t* d_alias = nullptr;
                ck(cudaHostGetDevicePointer((void**) &d_alias, h_sb, 0), "host alias");
                std::vector<unsigned long long> src(NE, 0ull);
                for (int e = 0; e < NE; ++e)   // a few experts have no host address: never staged
                    if (e % 11 != 7)
                        src[e] = (unsigned long long) (d_alias + (size_t) (e % NX) * hstride + (size_t) ((e % NX) % 8) * 16);
                unsigned long long* d_src = dmal<unsigned long long>(NE);
                ck(cudaMemcpy(d_src, src.data(), NE * 8, cudaMemcpyHostToDevice), "stage src");
                std::vector<int32_t> kt(K::kDmCap + 1, 0);
                for (int m = 1; m <= K::kDmCap; ++m) kt[m] = std::min(K::kDmStageMax, (2 * m + 2) / 5);
                int32_t* d_kt = dmal<int32_t>(K::kDmCap + 1);
                ck(cudaMemcpy(d_kt, kt.data(), kt.size() * 4, cudaMemcpyHostToDevice), "stage k");
                uint8_t* d_stg = dmal<uint8_t>((size_t) K::kDmStageMax * stride);
                // the reference: CUDA0's kinds, then the last stage_k[m] distinct misses with a host address, every
                // entry of theirs
                std::vector<int32_t> rk(n);
                for (int i = 0; i < n; ++i) rk[i] = res0[ids[i]] >= 0 ? 0 : -1;
                std::vector<int> firsts;
                for (int i = 0; i < n; ++i) {
                    bool first = rk[i] < 0;
                    for (int j = 0; first && j < i; ++j) first = !(ids[j] == ids[i] && rk[j] < 0);
                    if (first) firsts.push_back(i);
                }
                const int m = (int) firsts.size(), kk = kt[(size_t) m];
                std::vector<int> elig;
                for (int i : firsts) if (src[(size_t) ids[i]] != 0ull) elig.push_back(i);
                std::vector<int> staged;   // the staged experts
                for (size_t q = elig.size() > (size_t) kk ? elig.size() - (size_t) kk : 0; q < elig.size(); ++q)
                    staged.push_back(ids[elig[q]]);
                auto is_staged = [&](int e) { return std::find(staged.begin(), staged.end(), e) != staged.end(); };
                int rnc = 0;
                for (int i = 0; i < n; ++i) {
                    if (rk[i] < 0 && is_staged(ids[i])) rk[i] = 1;
                    rnc += rk[i] < 0;
                }
                uint32_t* sw = hmap<uint32_t>(64);
                K::DmRouteArgs rs = ra;
                rs.res1 = nullptr;
                rs.host_seq_m = sw; rs.peer_seq_m = sw + 16;
                rs.stage_src = d_src; rs.stage_k = d_kt;
                ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                std::memset((void*) (h_rings + 5), 0, sizeof(K::DmRing));
                K::dec_moe_route(rs, s0);
                K::dec_moe_stage(rs, d_stg, stride, (int64_t) L.bytes, 8, s0);
                ck(cudaStreamSynchronize(s0), "staged route");
                K::DmPlan S;
                ck(cudaMemcpy(&S, d_plan, sizeof S, cudaMemcpyDeviceToHost), "plan");
                size_t bst = 0;
                for (int i = 0; i < n; ++i) bst += S.kind[i] != rk[i] || h_rings[5].kind[i] != rk[i];
                bst += h_rings[5].n_cpu != rnc || S.counts[3] != rnc || S.scounts[0] != (int) staged.size();
                const auto stg = down(d_stg, (size_t) K::kDmStageMax * stride);
                std::vector<int> sseen(n, 0);
                int nse = 0;
                for (int g = 0; g < S.scounts[0] && g < K::kDmStageMax; ++g) {
                    const int e0 = S.sstart[g], e1 = S.sstart[g + 1];
                    const int ex = e1 > e0 && S.sdst[e0] >= 0 && S.sdst[e0] < n ? ids[S.sdst[e0]] : -1;
                    bst += ex < 0 || !is_staged(ex);
                    for (int e = e0; e < e1; ++e) {
                        const int i = S.sdst[e];
                        bst += i < 0 || i >= n || (i < n && ids[i] != ex) || S.stok[e] != i / KK;
                        if (i >= 0 && i < n) ++sseen[i];
                        ++nse;
                    }
                    const unsigned long long off = S.sptr[g] - (unsigned long long) (d_stg + (size_t) g * stride);
                    bst += ex < 0 || off != (src[(size_t) ex] & 127ull);
                    if (ex >= 0 && off < 128)
                        bst += std::memcmp(stg.data() + (size_t) g * stride + off, blobs.data() + (size_t) (ex % NX) * L.bytes,
                                           L.bytes) != 0;
                }
                bst += S.scounts[1] != nse;
                for (int i = 0; i < n; ++i) bst += (rk[i] == 1) != (sseen[i] == 1);
                std::snprintf(what, sizeof what, "staged split T=%d (%d of %d misses)", T, (int) staged.size(), m);
                report(what, l, bst, (size_t) n);
                // the tail: CUDA0's groups and the staged ones into parts, then the combine, against the window with the
                // staged experts resident at the slots of their blobs
                std::vector<int32_t> res2 = res0;
                for (int e : staged) res2[(size_t) e] = e % NX;
                int32_t* d_res2 = dmal<int32_t>(NE);
                ck(cudaMemcpy(d_res2, res2.data(), NE * 4, cudaMemcpyHostToDevice), "res2");
                K::DmPlan* d_plan2 = dmal<K::DmPlan>(1);
                float* d_pa = dmal<float>((size_t) K::kDmCap * H);
                float* d_pb = dmal<float>((size_t) K::kDmCap * H);
                float* d_ba = dmal<float>((size_t) MT * H);
                float* d_bb = dmal<float>((size_t) MT * H);
                K::DmRouteArgs rr = ra;
                rr.res0 = d_res2; rr.res1 = nullptr; rr.plan = d_plan2;
                rr.ring_m = h_rings + 7; rr.x_m = h_x + (size_t) 7 * MT * H; rr.xq_m = h_xq + 7 * xq_stride;
                rr.host_seq_m = sw + 32; rr.peer_seq_m = sw + 48;
                K::dec_moe_route(rr, s0);
                ck(cudaMemsetAsync(d_pa, 0xff, (size_t) K::kDmCap * H * 4, s0), "memset");
                ck(cudaMemsetAsync(d_pb, 0xff, (size_t) K::kDmCap * H * 4, s0), "memset");
                K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok, n, n,
                                         d_xq2, dv[0].scr, d_pa, s0);
                K::native_expert_grouped(L, d_plan->sptr, d_plan->sstart, d_plan->scounts, d_plan->sdst, d_plan->stok, n,
                                         n, d_xq2, dv[0].scr, d_pa, s0, 4);
                K::native_expert_grouped(L, d_plan2->ptr, d_plan2->start, d_plan2->counts, d_plan2->dst, d_plan2->tok, n,
                                         n, d_xq2, dv[0].scr, d_pb, s0);
                h_words[32] = 6;
                h_words[48] = 6;
                K::dec_moe_combine(d_pa, h_peer, h_cpu, d_plan, d_w, d_sh, d_ba, H, KK, T, h_words + 32, h_words + 48, 6, s0);
                K::dec_moe_combine(d_pb, h_peer, h_cpu, d_plan2, d_w, d_sh, d_bb, H, KK, T, h_words + 32, h_words + 48, 6,
                                   s0);
                ck(cudaStreamSynchronize(s0), "staged tail");
                std::vector<int> srows;
                for (int i = 0; i < n; ++i) if (rk[i] == 1) srows.push_back(i);
                const auto pa = down(d_pa, (size_t) n * H), pb = down(d_pb, (size_t) n * H);
                std::snprintf(what, sizeof what, "staged rows T=%d", T);
                report(what, l, ndiff_rows(pa, pb, srows), srows.size() * H);
                const auto ba = down(d_ba, (size_t) T * H), bb = down(d_bb, (size_t) T * H);
                size_t ndt = 0;
                for (size_t i = 0; i < ba.size(); ++i) ndt += std::memcmp(&ba[i], &bb[i], 4) != 0;
                std::snprintf(what, sizeof what, "staged tail T=%d", T);
                report(what, l, ndt, ba.size());
                if (K::dec_moe_glue_ok(L)) {   // the ring's kinds made inside the glue launch split the same way
                    std::vector<unsigned long long> pt(NE);
                    for (int e = 0; e < NE; ++e)
                        pt[(size_t) e] = res0[(size_t) e] >= 0 ? (unsigned long long) (dv[0].blob + (size_t) res0[(size_t) e] * L.bytes)
                                                              : 0ull;
                    unsigned long long* d_pt = dmal<unsigned long long>(NE);
                    ck(cudaMemcpy(d_pt, pt.data(), NE * 8, cudaMemcpyHostToDevice), "ptab");
                    void* d_pub = dmal<uint8_t>(xq_stride);
                    float* d_p4 = dmal<float>((size_t) K::kDmCap * H);
                    std::memset((void*) (h_rings + 5), 0, sizeof(K::DmRing));
                    ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                    K::DmRouteArgs r2 = rs;
                    r2.mode = 2; r2.xq_pub = d_pub; r2.kinds = true;
                    K::DmGlueArgs gs;
                    gs.ids = d_ids; gs.ptab = d_pt; gs.n_tok = T; gs.k = (int) KK; gs.n_expert = (int) NE;
                    gs.plan = d_plan; gs.xq = d_xq2; gs.ring_on = true; gs.ring = r2;
                    K::dec_moe_glue(L, gs, dv[0].scr, d_p4, n, s0);
                    ck(cudaStreamSynchronize(s0), "staged glue");
                    K::DmPlan G2;
                    ck(cudaMemcpy(&G2, d_plan, sizeof G2, cudaMemcpyDeviceToHost), "plan");
                    size_t badg = 0;
                    for (int i = 0; i < n; ++i) badg += G2.kind[i] != rk[i] || h_rings[5].kind[i] != rk[i];
                    badg += h_rings[5].n_cpu != rnc;
                    std::snprintf(what, sizeof what, "staged glue kinds T=%d", T);
                    report(what, l, badg, (size_t) n);
                    cudaFree(d_pt); cudaFree(d_pub); cudaFree(d_p4);
                }
                if (bench && !staged.empty())   // the copy over the link alone, by the blocks it launches
                    for (int blocks : {8, 16, 32, 64}) {
                        const double us = time_us(s0, 100, [&] {
                            K::dec_moe_stage(rs, d_stg, stride, (int64_t) L.bytes, blocks, s0);
                        });
                        const double mb = (double) staged.size() * (double) L.bytes / 1e6;
                        std::printf("  bench: staged copy T=%d, %d blobs (%.1f MB), %d blocks: %.1f us, %.1f GB/s\n", T,
                                    (int) staged.size(), mb, blocks, us, mb * 1e-3 / (us * 1e-6));
                    }
                if (bench && !staged.empty())   // the staged groups' compute, by the block rows it launches
                    for (int rows : {4, 16}) {
                        const double us = time_us(s0, 100, [&] {
                            K::native_expert_grouped(L, d_plan->sptr, d_plan->sstart, d_plan->scounts, d_plan->sdst,
                                                     d_plan->stok, n, n, d_xq2, dv[0].scr, d_pa, s0, rows);
                        });
                        std::printf("  bench: staged compute T=%d, %d groups, %d block rows: %.1f us\n", T, (int) staged.size(),
                                    rows, us);
                    }
                for (void* q : {(void*) d_src, (void*) d_kt, (void*) d_stg, (void*) d_res2, (void*) d_plan2, (void*) d_pa,
                                (void*) d_pb, (void*) d_ba, (void*) d_bb})
                    cudaFree(q);
                cudaFreeHost(h_sb);
                cudaFreeHost(sw);
                ck(cudaMemcpy(d_plan, &P, sizeof P, cudaMemcpyHostToDevice), "plan back");
            }

            // further peers: CPU-held experts split between two more tiers (some held by several: the first tier
            // that holds one takes it); the route in one launch, split in two and inside the glue launch, against a
            // CPU reference; the combine reading their rows as it reads the first peer's
            {
                // CUDA0 keeps every other expert it held, so the peers see enough entries
                std::vector<int32_t> rr0(NE, -1), rx0(NE, -1), rx1(NE, -1);
                for (int e = 0; e < NE; ++e) {
                    if (res0[e] >= 0 && e % 2 == 0) rr0[e] = res0[e];
                    if (rr0[e] < 0 && res1[e] < 0 && e % 3 != 2) (e % 3 == 0 ? rx0 : rx1)[e] = e % NX;
                    if (e % 6 == 0) rx1[e] = e % NX;                      // x0 holds it too: x0's
                    if (res1[e] >= 0 && e % 2 == 0) rx0[e] = e % NX;      // the first peer holds it too: its
                }
                int32_t* d_rr0 = dmal<int32_t>(NE);
                int32_t* d_rx0 = dmal<int32_t>(NE);
                int32_t* d_rx1 = dmal<int32_t>(NE);
                ck(cudaMemcpy(d_rr0, rr0.data(), NE * 4, cudaMemcpyHostToDevice), "rr0");
                ck(cudaMemcpy(d_rx0, rx0.data(), NE * 4, cudaMemcpyHostToDevice), "rx0");
                ck(cudaMemcpy(d_rx1, rx1.data(), NE * 4, cudaMemcpyHostToDevice), "rx1");
                K::DmRing* xr = hmap<K::DmRing>(2);
                uint32_t* xw = hmap<uint32_t>(32);   // [0] the first further peer's doorbell, [16] the second's
                K::DmRouteArgs rx = ra;
                rx.ring_m = h_rings + 6; rx.x_m = h_x + (size_t) 6 * MT * H; rx.xq_m = h_xq + 6 * xq_stride;
                rx.ring = 7; rx.n_x = 2; rx.res0 = d_rr0;
                rx.xres[0] = d_rx0; rx.xres[1] = d_rx1;
                rx.xring_m[0] = xr; rx.xring_m[1] = xr + 1;
                rx.xseq_m[0] = xw; rx.xseq_m[1] = xw + 16;
                std::vector<int32_t> xk(n);
                int xc = 0, xp0 = 0, xn[2] = {0, 0};
                for (int i = 0; i < n; ++i) {
                    const int e = ids[i];
                    xk[i] = rr0[e] >= 0 ? 0 : res1[e] >= 0 ? 2 : rx0[e] >= 0 ? 3 : rx1[e] >= 0 ? 4 : -1;
                    xc += xk[i] < 0;
                    xp0 += xk[i] == 2;
                    if (xk[i] >= 3) ++xn[xk[i] - 3];
                }
                const int xall = xp0 + xn[0] + xn[1];
                auto rings_ok = [&](const K::DmPlan& Q, bool plan_kinds) {
                    size_t b = 0;
                    for (int i = 0; i < n; ++i) {
                        b += h_rings[6].kind[i] != xk[i] || h_rings[6].ids[i] != ids[i];
                        if (plan_kinds) b += Q.kind[i] != xk[i];
                        for (int q = 0; q < 2; ++q)
                            b += xr[q].ids[i] != ids[i] || xr[q].kind[i] != (xk[i] == 3 + q ? 2 : xk[i] >= 0 ? 0 : -1);
                    }
                    if (plan_kinds) b += Q.counts[2] != xall || Q.counts[3] != xc;
                    b += h_rings[6].n_peer != xp0 || h_rings[6].n_cpu != xc || h_rings[6].n_tok != T;
                    for (int q = 0; q < 2; ++q) {
                        const uint32_t w = xw[16 * q];
                        b += xr[q].n_peer != xn[q] || xr[q].n_tok != T || (w & 0xffffu) != 7 ||
                             ((w >> 16) & 0xffu) != (uint32_t) T || ((w >> 28) & 1u) != (xn[q] > 0 ? 1u : 0u);
                    }
                    b += h_words[0] != 7 || (h_words[16] & 0xffffu) != 7 || ((h_words[16] >> 28) & 1u) != (xp0 > 0 ? 1u : 0u);
                    return b;
                };
                auto clear_rings = [&] {
                    std::memset((void*) (h_rings + 6), 0, sizeof(K::DmRing));
                    std::memset((void*) xr, 0, 2 * sizeof(K::DmRing));
                    h_words[0] = h_words[16] = 0;
                    xw[0] = xw[16] = 0;
                };
                clear_rings();
                K::dec_moe_route(rx, s0);
                ck(cudaStreamSynchronize(s0), "route, further peers");
                K::DmPlan PX;
                ck(cudaMemcpy(&PX, d_plan, sizeof PX, cudaMemcpyDeviceToHost), "plan");
                size_t bx = rings_ok(PX, true);
                if (xall > 0) bx += std::memcmp(down((const uint8_t*) d_xq2, (size_t) T * H / 32 * 36).data(),
                                                h_xq + 6 * xq_stride, (size_t) T * H / 32 * 36) != 0;
                std::snprintf(what, sizeof what, "route, peers T=%d (%d+%d+%d)", T, xp0, xn[0], xn[1]);
                report(what, l, bx, (size_t) n);
                const std::vector<uint8_t> rbytes((const uint8_t*) (h_rings + 6), (const uint8_t*) (h_rings + 7));
                const std::vector<uint8_t> xbytes((const uint8_t*) xr, (const uint8_t*) (xr + 2));
                {   // split: mode 1 then mode 2 leave the same rings and words
                    clear_rings();
                    void* d_pub = dmal<uint8_t>(xq_stride);
                    K::DmRouteArgs r1 = rx, r2 = rx;
                    r1.mode = 1; r2.mode = 2; r2.xq_pub = d_pub;
                    K::dec_moe_route(r1, s0);
                    K::dec_moe_route(r2, s0);
                    ck(cudaStreamSynchronize(s0), "split route, further peers");
                    size_t b2 = rings_ok(PX, false);
                    b2 += std::memcmp(rbytes.data(), h_rings + 6, rbytes.size()) != 0;
                    b2 += std::memcmp(xbytes.data(), xr, xbytes.size()) != 0;
                    cudaFree(d_pub);
                    std::snprintf(what, sizeof what, "split route, peers T=%d", T);
                    report(what, l, b2, (size_t) n);
                }
                if (K::dec_moe_glue_ok(L)) {   // the ring's work inside the gate/up launch
                    std::vector<unsigned long long> pt(NE);
                    for (int e = 0; e < NE; ++e)
                        pt[e] = rr0[e] >= 0 ? (unsigned long long) (dv[0].blob + (size_t) rr0[e] * L.bytes) : 0ull;
                    unsigned long long* d_pt = dmal<unsigned long long>(NE);
                    ck(cudaMemcpy(d_pt, pt.data(), NE * 8, cudaMemcpyHostToDevice), "ptab");
                    float* d_p4 = dmal<float>((size_t) K::kDmCap * H);
                    clear_rings();
                    ck(cudaMemsetAsync(d_plan, 0xee, sizeof(K::DmPlan), s0), "memset");
                    K::DmGlueArgs gx;
                    gx.ids = d_ids; gx.ptab = d_pt; gx.n_tok = T; gx.k = (int) KK; gx.n_expert = (int) NE;
                    gx.plan = d_plan; gx.xq = d_xq2;
                    gx.ring_on = true; gx.ring = rx; gx.ring.mode = 2; gx.ring.kinds = true;
                    K::dec_moe_glue(L, gx, dv[0].scr, d_p4, n, s0);
                    ck(cudaStreamSynchronize(s0), "glue ring, further peers");
                    K::DmPlan PG;
                    ck(cudaMemcpy(&PG, d_plan, sizeof PG, cudaMemcpyDeviceToHost), "plan");
                    size_t b3 = rings_ok(PG, true);
                    b3 += std::memcmp(xbytes.data(), xr, xbytes.size()) != 0;
                    std::snprintf(what, sizeof what, "glue ring, peers T=%d", T);
                    report(what, l, b3, (size_t) n);
                    cudaFree(d_pt); cudaFree(d_p4);
                    ck(cudaMemcpy(d_plan, &PX, sizeof PX, cudaMemcpyHostToDevice), "plan back");
                }
                // the combine: further peers' rows read from the peers' rows as the first peer's (kinds 3, 4 as 2)
                ck(cudaMemsetAsync(d_parts, 0xff, (size_t) K::kDmCap * H * 4, s0), "memset");
                K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok, n, n,
                                         d_xq2, dv[0].scr, d_parts, s0);
                float* d_ba = dmal<float>((size_t) MT * H);
                float* d_bb = dmal<float>((size_t) MT * H);
                K::DmPlan PO = PX;
                for (int i = 0; i < n; ++i) if (PO.kind[i] >= 3) PO.kind[i] = 2;
                K::DmPlan* d_po = dmal<K::DmPlan>(1);
                ck(cudaMemcpy(d_po, &PO, sizeof PO, cudaMemcpyHostToDevice), "plan, one peer");
                size_t b4 = 0;
                for (int tagged = 0; tagged < 2; ++tagged) {
                    const volatile uint32_t* td = tagged ? h_words + 32 : nullptr;
                    h_words[32] = 7;
                    std::memcpy(h_peer, peer.data(), peer.size() * 4);
                    K::dec_moe_combine(d_parts, h_peer, h_cpu, d_plan, d_w, d_sh, d_ba, H, KK, T, nullptr, nullptr, 7, s0,
                                       tagged != 0, td);
                    ck(cudaStreamSynchronize(s0), "combine, further peers");
                    std::memcpy(h_peer, peer.data(), peer.size() * 4);
                    K::dec_moe_combine(d_parts, h_peer, h_cpu, d_po, d_w, d_sh, d_bb, H, KK, T, nullptr, nullptr, 7, s0,
                                       tagged != 0, td);
                    ck(cudaStreamSynchronize(s0), "combine, one peer");
                    const auto ca = down(d_ba, (size_t) T * H), cb = down(d_bb, (size_t) T * H);
                    for (size_t i = 0; i < ca.size(); ++i) b4 += std::memcmp(&ca[i], &cb[i], 4) != 0;
                }
                std::memcpy(h_peer, peer.data(), peer.size() * 4);
                std::snprintf(what, sizeof what, "combine, peers T=%d", T);
                report(what, l, b4, (size_t) 2 * T * H);
                cudaFree(d_ba); cudaFree(d_bb); cudaFree(d_po); cudaFree(d_rr0); cudaFree(d_rx0); cudaFree(d_rx1);
                cudaFreeHost(xr); cudaFreeHost(xw);
                ck(cudaMemcpy(d_plan, &P, sizeof P, cudaMemcpyHostToDevice), "plan back");   // the checks below read it
            }

            // the fused VRAM call vs native_expert_grouped (d_parts2 holds the grouped rows)
            if (peer_ok) {
                float* d_p3 = dmal<float>((size_t) K::kDmCap * H);
                ck(cudaMemsetAsync(d_p3, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_p3, d_vsync, s0);
                ck(cudaStreamSynchronize(s0), "vram");
                const auto a3 = down(d_parts2, (size_t) n * H), b3 = down(d_p3, (size_t) n * H);
                std::vector<int> rows;
                for (int i = 0; i < n; ++i) if (kind[i] == 0) rows.push_back(i);
                std::snprintf(what, sizeof what, "fused VRAM T=%d (%d groups)", T, P.counts[0]);
                report(what, l, ndiff_rows(a3, b3, rows), rows.size() * H);
                ck(cudaMemsetAsync(d_p3, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                for (int kind : {1, 2, 3}) {
                    // the TMA kernel stages 8 gate/up or 32 down rows in 11776 bytes: wider rows have no such kernel
                    if (kind == 1 && (L.gu_row * 8 > 11776 || L.d_row * 32 > 11776)) continue;
                    ck(cudaMemsetAsync(d_p3, 0, (size_t) K::kDmCap * H * 4, s0), "memset");
                    K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_p3, d_vsync, s0, kind, n);
                    ck(cudaStreamSynchronize(s0), "vram kind");
                    const auto t3 = down(d_p3, (size_t) n * H);
                    std::snprintf(what, sizeof what, "VRAM kind %d T=%d (%d groups)", kind, T, P.counts[0]);
                    report(what, l, ndiff_rows(a3, t3, rows), rows.size() * H);
                }
                cudaFree(d_p3);
            }
            if (bench && T == 3 && peer_ok) {
                // eight copies of the blobs (past the L2), the route kernel pointing each call at the next one
                uint8_t* big = dmal<uint8_t>(8 * blobs.size());
                for (int c = 0; c < 8; ++c)
                    ck(cudaMemcpy(big + c * blobs.size(), blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "big");
                int rot = 0;
                auto route = [&] {
                    K::DmRouteArgs rb = ra;
                    rb.cache_base = big + (size_t) (rot++ % 8) * blobs.size();
                    K::dec_moe_route(rb, s0);
                };
                const double r0 = time_us(s0, 200, route);
                const double ug = time_us(s0, 200, [&] {
                    route();
                    K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok,
                                             n, n, d_xq2, dv[0].scr, d_parts, s0);
                }) - r0;
                const double uf = time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0); }) - r0;
                // the bulk-copy kernel stages 8 gate/up and 32 down rows: formats with wider rows are not timed (nan)
                const bool tma_fits = L.gu_row * 8 <= 11776 && L.d_row * 32 <= 11776;
                const double ut = !tma_fits ? std::nan("") :
                    time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0, 1); }) - r0;
                const double u2 = time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0, 2, n); }) - r0;
                const double u4 = time_us(s0, 200, [&] { route(); K::dec_moe_vram(L, d_plan, d_xq2, d_vscr, d_parts, d_vsync, s0, 3, n); }) - r0;
                auto phase = [&](int ph) {
                    K::native_expert_set_mode(-1, ph);
                    const double u = time_us(s0, 200, [&] {
                        route();
                        K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst, d_plan->tok,
                                                 n, n, d_xq2, dv[0].scr, d_parts, s0);
                    }) - r0;
                    K::native_expert_set_mode(-1, 0);
                    return u;
                };
                const double ugu = phase(1), udn = phase(2);
                std::printf("  bench: grouped phases: gate/up+SwiGLU %.1f us (%.0f GB/s), down %.1f us (%.0f GB/s)\n", ugu,
                            P.counts[0] * (double) (2 * L.up_off) / ugu / 1e3, udn,
                            P.counts[0] * (double) (L.bytes - L.down_off) / udn / 1e3);
                const double gb = P.counts[0] * (double) L.bytes / 1e3;
                std::printf("  bench: VRAM share T=%d, %d groups (%d entries, %.1f MB), past the L2: route %.1f us | "
                            "grouped %.1f us %.0f GB/s | fused %.1f us %.0f GB/s | TMA %.1f us %.0f GB/s | PF1 %.1f us %.0f GB/s | "
                            "PF2 %.1f us %.0f GB/s\n",
                            T, P.counts[0], P.counts[1], gb / 1e3, r0, ug, gb / ug, uf, gb / uf, ut, gb / ut, u2, gb / u2, u4, gb / u4);
                cudaFree(big);
            }
        }

        // ---- the window on two cards
        if (two && peer_ok) {
            ck(cudaSetDevice(1), "dev1");
            std::vector<unsigned long long> ptab((size_t) 64 * NE, 0ull);
            for (int e = 0; e < NE; ++e)
                if (res1[e] >= 0) ptab[(size_t) l * NE + e] = (unsigned long long) (dv[1].blob + (size_t) res1[e] * L.bytes);
            unsigned long long* d_ptab = dmal<unsigned long long>(ptab.size());
            ck(cudaMemcpy(d_ptab, ptab.data(), ptab.size() * 8, cudaMemcpyHostToDevice), "ptab");
            std::vector<K::NativeExpertLayout> lays(64, L);
            K::NativeExpertLayout* d_lay = dmal<K::NativeExpertLayout>(64);
            ck(cudaMemcpy(d_lay, lays.data(), 64 * sizeof(K::NativeExpertLayout), cudaMemcpyHostToDevice), "lay");
            void* pscr = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes((int) H, (int) FF));
            unsigned int* parr = dmal<unsigned int>(4);
            const int pblocks = K::dec_moe_peer_blocks(L.gu_type == 42);
            ck(cudaSetDevice(0), "dev0");
            const int T = 3, n = T * (int) KK;
            // one routing for every ring; peer entries guaranteed
            std::vector<int32_t> ids(n);
            int np = 0;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < KK; ++j) ids[t * KK + j] = (t * 7 + j * 13) % 64;
            for (int i = 0; i < n; ++i) np += res0[ids[i]] < 0 && res1[ids[i]] >= 0;
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");
            auto run_window = [&](bool peer_on, bool vram, int rings) {
                std::memset(h_words, 0, 256);
                h_words[48] = 0xfffffff0u;   // no CPU wait
                if (peer_on) {
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaMemsetAsync(parr, 0, 16, s1), "arrive");
                    K::DmPeerArgs pa;
                    pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                    pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_ptab; pa.lay = d_lay;
                    pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF; pa.steps = rings;
                    pa.scratch = pscr; pa.arrive = parr;
                    if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                    ck(cudaSetDevice(0), "dev0");
                }
                for (int r = 0; r < rings; ++r) {
                    K::DmRouteArgs ra;
                    ra.ids = d_ids; ra.x = dv[0].x + (size_t) (r % 2) * 4 * H;   // rings alternate inputs
                    ra.n_tok = T; ra.k = (int) KK; ra.n_embd = (int) H;
                    ra.n_expert = (int) NE; ra.layer = l; ra.res0 = d_res0; ra.res1 = peer_on ? d_res1 : nullptr;
                    ra.cache_base = dv[0].blob; ra.blob = (long long) L.bytes; ra.plan = d_plan; ra.xq = d_xq2;
                    ra.ring_m = h_rings + r; ra.x_m = h_x + (size_t) r * MT * H; ra.xq_m = h_xq + r * xq_stride;
                    ra.host_seq_m = h_words; ra.peer_seq_m = h_words + 16; ra.ring = (uint32_t) r + 1; ra.ctr = d_ctr;
                    K::dec_moe_route(ra, s0);
                    if (vram)
                        K::native_expert_grouped(L, d_plan->ptr, d_plan->start, d_plan->counts, d_plan->dst,
                                                 d_plan->tok, n, n, d_xq2, dv[0].scr, d_parts, s0);
                    K::dec_moe_wait(d_plan, h_words + 32, h_words + 48, (uint32_t) r + 1, s0);
                }
            };
            run_window(true, false, RINGS);
            ck(cudaStreamSynchronize(s0), "window");
            ck(cudaSetDevice(1), "dev1");
            ck(cudaStreamSynchronize(s1), "window peer");
            // reference for the last ring's peer rows: native_expert_grouped on device 1
            {
                Groups G;
                std::vector<int> rows;
                int e = 0;
                for (int i = 0; i < n; ++i) {
                    if (!(res0[ids[i]] < 0 && res1[ids[i]] >= 0)) continue;
                    bool first = true;
                    for (int j = 0; j < i; ++j) first &= ids[j] != ids[i];
                    if (!first) continue;
                    G.ptr.push_back((unsigned long long) (dv[1].blob + (size_t) res1[ids[i]] * L.bytes));
                    G.start.push_back(e);
                    for (int j = i; j < n; ++j)
                        if (ids[j] == ids[i]) { G.dst.push_back(j); G.tok.push_back(j / KK + 4); rows.push_back(j); ++e; }
                }
                G.start.push_back(e);
                G.upload();
                ck(cudaMemsetAsync(dv[1].out, 0, (size_t) K::kDmCap * H * 4, s1), "memset");
                K::native_expert_grouped(L, G.d_ptr, G.d_start, G.d_n, G.d_dst, G.d_tok, n, n, dv[1].xq, dv[1].scr,
                                         dv[1].out, s1);
                ck(cudaStreamSynchronize(s1), "peer ref");
                const auto a = down(dv[1].out, (size_t) K::kDmCap * H);
                std::vector<float> b(h_peer, h_peer + (size_t) K::kDmCap * H);
                char what[64];
                std::snprintf(what, sizeof what, "window peer rows (%d entries)", (int) rows.size());
                report(what, l, ndiff_rows(a, b, rows), rows.size() * H);
                // a window whose last ring sends the peer nothing has no done count to check
                bool done_ok = rows.empty() || h_words[32] == (uint32_t) RINGS;
                if (!done_ok) { std::printf("  peer done word %u, want %d\n", h_words[32], RINGS); ++g_fail; }
            }
            ck(cudaSetDevice(0), "dev0");
            if (bench) {
                auto wall = [&](bool peer_on, bool vram) {
                    double best = 1e30;
                    for (int rep = 0; rep < 5; ++rep) {
                        ck(cudaDeviceSynchronize(), "sync");
                        const auto t0 = std::chrono::steady_clock::now();
                        run_window(peer_on, vram, RINGS);
                        ck(cudaStreamSynchronize(s0), "w");
                        const auto t1 = std::chrono::steady_clock::now();
                        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / RINGS);
                        ck(cudaSetDevice(1), "dev1");
                        ck(cudaStreamSynchronize(s1), "w1");
                        ck(cudaSetDevice(0), "dev0");
                    }
                    return best;
                };
                // the peer alone, rung from the host (the rings the window above left in mapped memory)
                {
                    unsigned long long* h_st = hmap<unsigned long long>((size_t) RINGS * 8);
                    std::memset(h_words, 0, 256);
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaMemsetAsync(parr, 0, 16, s1), "arrive");
                    K::DmPeerArgs pa;
                    pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                    pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_ptab; pa.lay = d_lay;
                    pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF; pa.steps = RINGS;
                    pa.scratch = pscr; pa.arrive = parr; pa.stamps_m = h_st;
                    if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                    ck(cudaSetDevice(0), "dev0");
                    std::vector<double> rt;
                    for (int r = 0; r < RINGS; ++r) {
                        const auto t0 = std::chrono::steady_clock::now();
                        *(volatile uint32_t*) (h_words + 16) = ((uint32_t) r + 1) | (uint32_t) T << 16 | 1u << 28;
                        while (*(volatile uint32_t*) (h_words + 32) < (uint32_t) r + 1) {}
                        rt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    }
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaStreamSynchronize(s1), "lat");
                    ck(cudaSetDevice(0), "dev0");
                    std::sort(rt.begin() + 1, rt.end());
                    double ph[4] = {};
                    for (int r = 1; r < RINGS; ++r)
                        for (int i = 0; i < 4; ++i) ph[i] += (double) (h_st[r * 8 + i + 1] - h_st[r * 8 + i]) / 1e3 / (RINGS - 1);
                    std::printf("  bench: peer rung by the host: round trip median %.1f us (min %.1f); block 0 phases us: "
                                "fetch+sync %.1f group %.1f experts %.1f done %.1f\n",
                                rt[RINGS / 2], rt[1], ph[0], ph[1], ph[2], ph[3]);
                }
                // the same rings while an expert-sized copy from pinned host memory runs into this device on another
                // stream: a ring's round trip is counted as "during" when the copy has not finished at its start
                {
                    ck(cudaSetDevice(1), "dev1");
                    const size_t cb = L.bytes;
                    constexpr int kBurst = 10;
                    uint8_t* h_src = nullptr;
                    ck(cudaMallocHost((void**) &h_src, cb * kBurst), "copy src");
                    std::memset(h_src, 0x5a, cb * kBurst);
                    uint8_t* d_dst = dmal<uint8_t>(cb * kBurst);
                    cudaStream_t s2;
                    ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "copy stream");
                    cudaEvent_t e0, e1;
                    ck(cudaEventCreate(&e0), "e0");
                    ck(cudaEventCreate(&e1), "e1");
                    struct Shape { const char* name; int pieces; bool gap; int copies; };
                    const Shape shapes[] = {{"no copy", 0, false, 0},
                                            {"1 copy, whole", 1, false, 1},
                                            {"16 chunks back to back", 16, false, 1},
                                            {"16 chunks, host callback between", 16, true, 1},
                                            {"8 chunks, host callback between", 8, true, 1},
                                            {"4 chunks, host callback between", 4, true, 1},
                                            {"burst of 10 whole copies", 1, false, kBurst}};
                    std::printf("  bench: peer rings beside a %.2f MB copy into the peer (pinned host source, other stream):\n",
                                (double) cb / 1e6);
                    for (const Shape& sh : shapes) {
                        std::vector<double> during, idle, gbs;
                        for (int launch = 0; launch < 40; ++launch) {
                            std::memset(h_words, 0, 256);
                            ck(cudaSetDevice(1), "dev1");
                            ck(cudaMemsetAsync(parr, 0, 16, s1), "arrive");
                            K::DmPeerArgs pa;
                            pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                            pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_ptab; pa.lay = d_lay;
                            pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF;
                            pa.steps = RINGS; pa.scratch = pscr; pa.arrive = parr;
                            if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                            bool active = false;
                            int quiet = 0;
                            for (int r = 0; r < RINGS; ++r) {
                                if (sh.copies > 0 && !active && quiet >= 4 && r < RINGS - 6) {
                                    ck(cudaSetDevice(1), "dev1");
                                    ck(cudaEventRecord(e0, s2), "e0");
                                    for (int c = 0; c < sh.copies; ++c) {
                                        const size_t piece = (cb + sh.pieces - 1) / sh.pieces;
                                        for (int p = 0; p < sh.pieces; ++p) {
                                            const size_t off = (size_t) c * cb + p * piece;
                                            const size_t len = std::min(piece, cb - p * piece);
                                            ck(cudaMemcpyAsync(d_dst + off, h_src + off, len, cudaMemcpyHostToDevice, s2), "copy");
                                            if (sh.gap && p + 1 < sh.pieces)
                                                ck(cudaLaunchHostFunc(s2, [](void*) {}, nullptr), "gap");
                                        }
                                    }
                                    ck(cudaEventRecord(e1, s2), "e1");
                                    ck(cudaSetDevice(0), "dev0");
                                    active = true;
                                }
                                const bool busy = active && cudaEventQuery(e1) == cudaErrorNotReady;
                                if (active && !busy) {
                                    float ms = 0.0f;
                                    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                                    gbs.push_back((double) cb * sh.copies / 1e9 / (ms / 1e3));
                                    active = false;
                                    quiet = 0;
                                }
                                const auto t0 = std::chrono::steady_clock::now();
                                *(volatile uint32_t*) (h_words + 16) = ((uint32_t) r + 1) | (uint32_t) T << 16 | 1u << 28;
                                while (*(volatile uint32_t*) (h_words + 32) < (uint32_t) r + 1) {}
                                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                                if (r >= 2) (busy ? during : idle).push_back(us);
                                if (!busy && !active) ++quiet;
                            }
                            ck(cudaSetDevice(1), "dev1");
                            ck(cudaStreamSynchronize(s1), "rings");
                            ck(cudaStreamSynchronize(s2), "copy");
                            ck(cudaSetDevice(0), "dev0");
                        }
                        auto q = [](std::vector<double>& v, double f) {
                            if (v.empty()) return 0.0;
                            std::sort(v.begin(), v.end());
                            return v[(size_t) (f * (double) (v.size() - 1))];
                        };
                        std::printf("    %-34s idle rings median %.1f us | during the copy (%zu rings) median %.1f p90 %.1f us | "
                                    "copy %.1f GB/s\n", sh.name, q(idle, 0.5), during.size(), q(during, 0.5), q(during, 0.9),
                                    q(gbs, 0.5));
                    }
                    ck(cudaSetDevice(1), "dev1");
                    ck(cudaStreamDestroy(s2), "s2");
                    ck(cudaEventDestroy(e0), "e0");
                    ck(cudaEventDestroy(e1), "e1");
                    cudaFree(d_dst);
                    cudaFreeHost(h_src);
                    ck(cudaSetDevice(0), "dev0");
                }
                // the peer's L2 warm-up: host-rung rings with an idle gap between them, the ring's layer cycling over
                // LW layers whose peer experts are distinct blobs (each ring cold), the predictor's rows built so its top
                // k is the routed peer set; off: the same rings without the warm-up
                {
                    constexpr int LW = 8, NPOOL = 96;
                    constexpr double kGapUs = 120.0;
                    ck(cudaSetDevice(1), "dev1");
                    uint8_t* pool = dmal<uint8_t>((size_t) NPOOL * L.bytes);
                    for (int c = 0; c < NPOOL; ++c)
                        ck(cudaMemcpy(pool + (size_t) c * L.bytes, blobs.data() + (size_t) (c % NX) * L.bytes, L.bytes,
                                      cudaMemcpyHostToDevice), "pool");
                    std::vector<int> peer_ids;
                    for (int i = 0; i < n; ++i)
                        if (res0[ids[i]] < 0 && res1[ids[i]] >= 0 &&
                            std::find(peer_ids.begin(), peer_ids.end(), ids[i]) == peer_ids.end())
                            peer_ids.push_back(ids[i]);
                    const int npi = (int) peer_ids.size();
                    std::vector<unsigned long long> wtab((size_t) (LW + 1) * NE, 0ull);
                    for (int j = 0; j <= LW; ++j)
                        for (int q = 0; q < npi; ++q)
                            wtab[(size_t) j * NE + peer_ids[q]] =
                                (unsigned long long) (pool + (size_t) (((j % LW) * npi + q) % NPOOL) * L.bytes);
                    unsigned long long* d_wtab = dmal<unsigned long long>(wtab.size());
                    ck(cudaMemcpy(d_wtab, wtab.data(), wtab.size() * 8, cudaMemcpyHostToDevice), "wtab");
                    // a routed peer expert's row: the sum of the rings' token inputs (both alternating inputs), in int8
                    std::vector<float> sum((size_t) H, 0.0f);
                    for (int t = 0; t < T; ++t)
                        for (int h = 0; h < H; ++h) sum[h] += x[(size_t) t * H + h] + x[(size_t) (4 + t) * H + h];
                    std::vector<int8_t> rqh((size_t) (LW + 1) * NE * H, 0);
                    std::vector<float> rsh((size_t) (LW + 1) * NE * (H / 32), 0.0f);
                    for (int j = 0; j <= LW; ++j)
                        for (int e : peer_ids)
                            for (int b = 0; b < H / 32; ++b) {
                                float amax = 0.0f;
                                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(sum[b * 32 + i]));
                                const float d = amax / 127.0f;
                                rsh[((size_t) j * NE + e) * (H / 32) + b] = d;
                                for (int i = 0; i < 32; ++i)
                                    rqh[((size_t) j * NE + e) * H + b * 32 + i] =
                                        (int8_t) (d > 0.0f ? std::lrintf(sum[b * 32 + i] / d) : 0);
                            }
                    int8_t* d_rq = dmal<int8_t>(rqh.size());
                    float* d_rs = dmal<float>(rsh.size());
                    ck(cudaMemcpy(d_rq, rqh.data(), rqh.size(), cudaMemcpyHostToDevice), "rq");
                    ck(cudaMemcpy(d_rs, rsh.data(), rsh.size() * 4, cudaMemcpyHostToDevice), "rs");
                    unsigned int* warr = dmal<unsigned int>(16);
                    for (int r = 0; r < RINGS; ++r) h_rings[r].layer = r % LW;
                    ck(cudaSetDevice(0), "dev0");
                    auto gapped = [&](bool warm) {
                        std::memset(h_words, 0, 256);
                        ck(cudaSetDevice(1), "dev1");
                        ck(cudaMemsetAsync(warr, 0, 64, s1), "arrive");
                        K::DmPeerArgs pa;
                        pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = xq_stride; pa.seq_m = h_words + 16;
                        pa.done_m = h_words + 32; pa.rows_m = h_peer; pa.ptr = d_wtab; pa.lay = d_lay;
                        pa.n_expert = (int) NE; pa.k = (int) KK; pa.n_embd = (int) H; pa.n_ff = (int) FF;
                        pa.steps = RINGS; pa.scratch = pscr; pa.arrive = warr;
                        if (warm) { pa.rq = d_rq; pa.rs = d_rs; }
                        if (!K::dec_moe_peer_launch(pa, pblocks, s1, L.gu_type == 42)) std::exit(2);
                        ck(cudaSetDevice(0), "dev0");
                        std::vector<double> rt;
                        for (int r = 0; r < RINGS; ++r) {
                            const auto t0 = std::chrono::steady_clock::now();
                            *(volatile uint32_t*) (h_words + 16) = ((uint32_t) r + 1) | (uint32_t) T << 16 | 1u << 28;
                            while (*(volatile uint32_t*) (h_words + 32) < (uint32_t) r + 1) {}
                            const auto t1 = std::chrono::steady_clock::now();
                            rt.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                            while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() <
                                   kGapUs) {}
                        }
                        ck(cudaSetDevice(1), "dev1");
                        ck(cudaStreamSynchronize(s1), "gapped");
                        ck(cudaSetDevice(0), "dev0");
                        std::sort(rt.begin() + 1, rt.end());
                        return rt[RINGS / 2];
                    };
                    double off = 1e30, on = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        off = std::min(off, gapped(false));
                        on = std::min(on, gapped(true));
                    }
                    std::printf("  bench: peer warm-up, host-rung rings %.0f us apart, %d distinct peer experts a ring, "
                                "cold each ring: round trip median %.1f us off, %.1f us on\n", kGapUs, npi, off, on);
                    for (int r = 0; r < RINGS; ++r) h_rings[r].layer = l;
                    ck(cudaSetDevice(1), "dev1");
                    for (void* p : {(void*) pool, (void*) d_wtab, (void*) d_rq, (void*) d_rs, (void*) warr}) cudaFree(p);
                    ck(cudaSetDevice(0), "dev0");
                }
                const double a0 = wall(false, false), a1 = wall(true, false), b0 = wall(false, true), b1 = wall(true, true);
                std::printf("  bench: per ring on CUDA0 (T=%d, %d peer entries, %d peer blocks): route+wait %.1f us, "
                            "+peer %.1f us | route+VRAM+wait %.1f us, +peer %.1f us\n",
                            T, np, pblocks, a0, a1, b0, b1);
            }
        }
        if (a3b && gt == 40 && dt == 40 && H == 2048 && FF == 512) {
            int cc_major = 0, sms = 0;
            ck(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0), "cc");
            ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sms");
            if (cc_major >= 9) {
                namespace moe = basalt::kernels::moe;
                if (!moe::prepare_tile()) { std::printf("  dm_tile prepare_tile FAILED\n"); ++g_fail; }
                moe::Experts bad_ex{nullptr, L.bytes, (int) NE, 1024, (int) FF};
                moe::TilePlan bad_tp{nullptr, nullptr, nullptr, nullptr, nullptr, 8};
                if (moe::gate_up_tile_checked(bad_ex, bad_tp, nullptr, 1, nullptr, nullptr, s0, 0) ||
                    moe::down_tile_checked(bad_ex, bad_tp, nullptr, nullptr, s0, 0)) {
                    std::printf("  dm_tile bad-shape rejection FAILED\n");
                    ++g_fail;
                }
                const int res_sms = sms > 8 ? sms / 8 : 0;
                const float kCanary = -12345.625f;
                const size_t max_pairs = (size_t) MT * (size_t) KK;
                float* d_tile_x = dmal<float>((size_t) MT * (size_t) H);
                float* d_tile_y0 = dmal<float>(max_pairs * (size_t) H);
                float* d_tile_yr = dmal<float>(max_pairs * (size_t) H);
                float* d_nat_y = dmal<float>(max_pairs * (size_t) H);
                uint8_t* d_tile_h = dmal<uint8_t>(std::max(K::native_expert_scratch_bytes(L, (int64_t) max_pairs),
                                                           max_pairs * (size_t) FF * 4));
                uint16_t* d_tile_xh = dmal<uint16_t>((size_t) MT * (size_t) H);
                void* d_tile_xq = dmal<uint8_t>((size_t) MT * (size_t) (H / 32) * 36);
                K::DmPlan* d_tp = dmal<K::DmPlan>(1);
                int32_t* d_tids = dmal<int32_t>(max_pairs);
                int32_t* d_tres0 = dmal<int32_t>((size_t) NE);
                int32_t* d_tres1 = dmal<int32_t>((size_t) NE);
                unsigned* d_tctr = dmal<unsigned>(16);
                K::DmRing* h_tring = nullptr;
                float* h_tx = nullptr;
                uint8_t* h_txq = nullptr;
                uint32_t* h_tw = nullptr;
                ck(cudaHostAlloc(&h_tring, sizeof(K::DmRing), cudaHostAllocMapped), "tring");
                ck(cudaHostAlloc(&h_tx, (size_t) MT * (size_t) H * 4, cudaHostAllocMapped), "tx");
                ck(cudaHostAlloc(&h_txq, (size_t) MT * (size_t) (H / 32) * 36, cudaHostAllocMapped), "txq");
                ck(cudaHostAlloc(&h_tw, 256, cudaHostAllocMapped), "tw");
                ck(cudaMemcpy(d_tile_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "tx copy");
                ck(cudaMemset(d_tctr, 0, 64), "tctr");
                const int modes[] = {0, 1, 2, 3};   // 0: 0-hit, 1: 1-hit, 2: mixed+invalid+dup+peer, 3: all-hit
                const int ts[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
                int cases_ok = 0;
                for (int mode : modes) {
                    for (int T : ts) {
                        const int pairs = T * (int) KK;
                        std::vector<int32_t> r0((size_t) NE, -1), r1((size_t) NE, -1);
                        if (mode == 1) { r0[0] = 0; }
                        else if (mode == 2) {
                            for (int e = 0; e < (int) NE; ++e) {
                                if (e % 3 == 0) r0[e] = e % NX;
                                else if (e % 3 == 1) r1[e] = e % NX;
                            }
                        } else if (mode == 3) {
                            for (int e = 0; e < (int) NE; ++e) r0[e] = e % NX;
                        }
                        std::vector<int32_t> hids((size_t) pairs, 0);
                        for (int t = 0; t < T; ++t) {
                            for (int k = 0; k < (int) KK; ++k) {
                                if (mode == 1 && t == 0 && k == 0) hids[(size_t) t * KK + k] = 0;
                                else if (mode == 2 && (t + k) % 7 == 0) hids[(size_t) t * KK + k] = -1;   // invalid/dropped
                                else hids[(size_t) t * KK + k] = (int32_t) ((t * 3 + k * 5 + (mode == 1 ? 1 : 0)) % (int) NE);
                            }
                        }
                        ck(cudaMemcpy(d_tres0, r0.data(), r0.size() * 4, cudaMemcpyHostToDevice), "r0");
                        ck(cudaMemcpy(d_tres1, r1.data(), r1.size() * 4, cudaMemcpyHostToDevice), "r1");
                        ck(cudaMemcpy(d_tids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
                        std::memset(h_tw, 0, 256);
                        std::vector<float> can((size_t) pairs * (size_t) H, kCanary);
                        ck(cudaMemcpy(d_tile_y0, can.data(), can.size() * 4, cudaMemcpyHostToDevice), "can0");
                        ck(cudaMemcpy(d_tile_yr, can.data(), can.size() * 4, cudaMemcpyHostToDevice), "canr");
                        ck(cudaMemcpy(d_nat_y, can.data(), can.size() * 4, cudaMemcpyHostToDevice), "cann");
                        K::DmRouteArgs ra;
                        ra.ids = d_tids; ra.x = d_tile_x; ra.n_tok = T; ra.k = (int) KK; ra.n_embd = (int) H;
                        ra.n_expert = (int) NE; ra.layer = 0; ra.res0 = d_tres0; ra.res1 = d_tres1;
                        ra.cache_base = dv[0].blob; ra.blob = (long long) L.bytes; ra.plan = d_tp; ra.xq = d_tile_xq;
                        ra.ring_m = h_tring; ra.x_m = h_tx; ra.xq_m = h_txq; ra.host_seq_m = h_tw;
                        ra.peer_seq_m = h_tw + 16; ra.ring = 1; ra.ctr = d_tctr;
                        K::dec_moe_route(ra, s0);
                        moe::Experts ex{nullptr, L.bytes, (int) NE, (int) H, (int) FF};
                        moe::TilePlan tp{d_tp->ptr, d_tp->start, &d_tp->counts[0], d_tp->dst, d_tp->tok, pairs};
                        {
                            K::PdlScope ps(true);
                            if (!moe::gate_up_tile_checked(ex, tp, d_tile_x, T, d_tile_xh, (uint16_t*) d_tile_h, s0, 0) ||
                                !moe::down_tile_checked(ex, tp, (uint16_t*) d_tile_h, d_tile_y0, s0, 0) ||
                                !moe::gate_up_tile_checked(ex, tp, d_tile_x, T, d_tile_xh, (uint16_t*) d_tile_h, s0, res_sms) ||
                                !moe::down_tile_checked(ex, tp, (uint16_t*) d_tile_h, d_tile_yr, s0, res_sms)) {
                                std::printf("  dm_tile launch FAILED mode=%d T=%d\n", mode, T);
                                ++g_fail;
                                break;
                            }
                        }
                        K::native_expert_grouped(L, d_tp->ptr, d_tp->start, d_tp->counts, d_tp->dst, d_tp->tok,
                                                 pairs, pairs, d_tile_xq, d_tile_h, d_nat_y, s0);
                        ck(cudaStreamSynchronize(s0), "dm_tile sync");
                        K::DmPlan hp{};
                        ck(cudaMemcpy(&hp, d_tp, sizeof(hp), cudaMemcpyDeviceToHost), "hp");
                        if (mode == 0 && (hp.counts[0] != 0 || hp.counts[1] != 0)) {
                            std::printf("  dm_tile mode=0 expected 0 hits, got %d/%d\n", hp.counts[0], hp.counts[1]);
                            ++g_fail;
                        }
                        std::vector<float> y0(can.size()), yr(can.size()), yn(can.size());
                        ck(cudaMemcpy(y0.data(), d_tile_y0, y0.size() * 4, cudaMemcpyDeviceToHost), "y0");
                        ck(cudaMemcpy(yr.data(), d_tile_yr, yr.size() * 4, cudaMemcpyDeviceToHost), "yr");
                        ck(cudaMemcpy(yn.data(), d_nat_y, yn.size() * 4, cudaMemcpyDeviceToHost), "yn");
                        size_t bit_diff = 0, can_clobber = 0;
                        double dot = 0, n0 = 0, nn = 0;
                        for (int p = 0; p < pairs; ++p) {
                            const bool is_vram = (hp.kind[p] == 0);
                            for (int c = 0; c < (int) H; ++c) {
                                const size_t idx = (size_t) p * (size_t) H + (size_t) c;
                                if (std::memcmp(&y0[idx], &yr[idx], 4) != 0) ++bit_diff;
                                if (!is_vram) {
                                    if (std::memcmp(&yr[idx], &kCanary, 4) != 0) ++can_clobber;
                                } else {
                                    dot += (double) yr[idx] * (double) yn[idx];
                                    n0 += (double) yr[idx] * (double) yr[idx];
                                    nn += (double) yn[idx] * (double) yn[idx];
                                }
                            }
                        }
                        const double cos_sim = (n0 > 0 && nn > 0) ? dot / std::sqrt(n0 * nn) : 1.0;
                        if (bit_diff > 0 || can_clobber > 0 || (hp.counts[1] > 0 && cos_sim < 0.995)) {
                            std::printf("  dm_tile mode=%d T=%d FAIL: bit_diff=%zu canary_clobber=%zu cos=%.6f hits=%d\n",
                                        mode, T, bit_diff, can_clobber, cos_sim, hp.counts[1]);
                            ++g_fail;
                        } else {
                            ++cases_ok;
                        }
                    }
                }
                std::printf("  dm_tile mixed/0-hit/1-hit/all-hit (reserve %d/%d SMs): %d/40 cases bitwise-equal & canary-clean\n",
                            res_sms, sms, cases_ok);
                cudaFreeHost(h_tring); cudaFreeHost(h_tx); cudaFreeHost(h_txq); cudaFreeHost(h_tw);
                cudaFree(d_tile_x); cudaFree(d_tile_y0); cudaFree(d_tile_yr); cudaFree(d_nat_y);
                cudaFree(d_tile_h); cudaFree(d_tile_xh); cudaFree(d_tile_xq); cudaFree(d_tp);
                cudaFree(d_tids); cudaFree(d_tres0); cudaFree(d_tres1); cudaFree(d_tctr);
            }
        }
        for (int d = 0; d < (two ? 2 : 1); ++d) {
            ck(cudaSetDevice(d), "dev");
            ck(cudaDeviceSynchronize(), "sync");
            cudaFree(dv[d].blob);
        }
        ck(cudaSetDevice(0), "dev0");
    }
    std::printf("dec_moe_parity: %s\n", g_fail ? "FAILED" : "all bitwise equal");
    return g_fail ? 1 : 0;
}
