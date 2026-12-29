// tests/models/qwen4exp/kernels/dec_moe_peer_tile_parity.cpp - the peer window kernel's tensor-core experts (the f16 rows
// CUDA0 publishes, the tile build of dm_peer_kernel) against the main card's tile call on the same rows and blobs, at
// Qwen4-35B-A3B's widths (hidden 2048, expert width 512, top-8): NVFP4 experts with their scale tail, windows of 1 to
// kVerifyDmMaxRows rows, experts crowded on a few and spread over many.
//
//     build/dec_moe_peer_tile_parity
//
//   route   dec_moe_route's f16 rows (the ring's mapped rows) are the rows xt::xh_pos names, rounded to nearest from
//           the FFN input: bitwise vs a host conversion
//   peer    every entry's row from the persistent kernel (device 1 when there is one) is bitwise the row of
//           moe::gate_up_tile + moe::down_tile on device 0, and on the peer's own device, for every window width
// A device pair is not required: with one device the kernel runs on it beside the tile calls.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;
namespace moe = basalt::kernels::moe;

namespace {

constexpr int H = 2048, F = 512, NE = 256, KK = 8;
int g_fail = 0;
std::mt19937 rng(41);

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
    return p;
}
template<typename T> T* hmap(size_t n) {
    T* p = nullptr;
    ck(cudaHostAlloc((void**) &p, n * sizeof(T) + 256, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    std::memset((void*) p, 0, n * sizeof(T) + 256);
    return p;
}
template<typename T> T* dev_ptr(T* h) {
    void* d = nullptr;
    ck(cudaHostGetDevicePointer(&d, (void*) h, 0), "mapped pointer");
    return (T*) d;
}
template<typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

void report(const char* what, size_t ndiff, size_t n) {
    std::printf("  %-52s %s (%zu of %zu differ)\n", what, ndiff ? "DIFFERS" : "bitwise equal", ndiff, n);
    if (ndiff) ++g_fail;
}

// NVFP4 blobs as the pack lays them out: random nibbles, UE4M3 sub-block scales in the hundreds' range, then the FP32 tail
std::vector<uint8_t> nvfp4_blobs(const K::NativeExpertLayout& L, int nx) {
    std::vector<uint8_t> b((size_t) nx * L.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int x = 0; x < nx; ++x) {
        uint8_t* p = b.data() + (size_t) x * L.bytes;
        const size_t q = L.bytes - 16;
        for (size_t i = 0; i < q; ++i) p[i] = (uint8_t) byte(rng);
        for (size_t o = 0; o < q; o += 36)
            for (int j = 0; j < 4; ++j) p[o + j] = (uint8_t) (((4 + rng() % 8) << 3) | (rng() & 7));
        const float t[4] = {2e-3f * (1.0f + (float) (rng() % 64) / 64.0f), 2e-3f * (1.0f + (float) (rng() % 64) / 64.0f),
                            2e-3f * (1.0f + (float) (rng() % 64) / 64.0f), 0.0f};
        std::memcpy(p + q, t, sizeof t);
    }
    return b;
}

struct Device {
    int id = 0;
    uint8_t* blob = nullptr;   // NX expert blobs
    unsigned long long* tab = nullptr;   // [NE] blob address of expert e
};

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int pd = ndev > 1 ? 1 : 0;
    cudaDeviceProp pp;
    ck(cudaGetDeviceProperties(&pp, pd), "properties");
    ck(cudaSetDevice(pd), "peer device");
    if (!K::dec_moe_peer_tile_ok()) {
        std::printf("the tile kernel has no code for device %d (%s): skipped\n", pd, pp.name);
        return 77;
    }
    ck(cudaSetDevice(0), "device 0");
    const K::NativeExpertLayout L = K::native_expert_layout(40, 40, H, F, 0.0f, 40);
    if (L.bytes != moe::tail_offset(H, F) + 16) {
        std::printf("NVFP4 2048 x 512 blob is %zu bytes, the tile layout expects %zu: skipped\n", L.bytes, moe::tail_offset(H, F) + 16);
        return 77;
    }
    constexpr int NX = 48;   // distinct blobs; expert e is blob e % NX
    const std::vector<uint8_t> blobs = nvfp4_blobs(L, NX);
    std::printf("peer tile parity: NVFP4 %d x %d, top-%d, peer kernel on device %d (%s), tile calls on devices 0 and %d\n", H, F,
                KK, pd, pp.name, pd);

    Device dv[2];
    for (int d = 0; d < 2; ++d) {
        const int id = d == 0 ? 0 : pd;
        dv[d].id = id;
        ck(cudaSetDevice(id), "device");
        dv[d].blob = dmal<uint8_t>((size_t) NX * L.bytes);
        ck(cudaMemcpy(dv[d].blob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "blob");
        std::vector<unsigned long long> t((size_t) NE);
        for (int e = 0; e < NE; ++e) t[(size_t) e] = (unsigned long long) (dv[d].blob + (size_t) (e % NX) * L.bytes);
        dv[d].tab = dmal<unsigned long long>((size_t) NE);
        ck(cudaMemcpy(dv[d].tab, t.data(), t.size() * 8, cudaMemcpyHostToDevice), "tab");
    }

    constexpr int MT = K::kVerifyDmMaxRows;
    const std::vector<int> widths = {1, 2, 3, 5, 8, 12, 13, 24, MT};
    const int RINGS = (int) widths.size();

    // ---- the windows: rows, routes
    struct Window {
        int T;
        std::vector<float> x;      // [T][H]
        std::vector<int32_t> ids;  // [T * KK]
    };
    std::vector<Window> wins;
    for (int T : widths) {
        Window w;
        w.T = T;
        w.x.resize((size_t) T * H);
        std::normal_distribution<float> nd(0.0f, 0.6f);
        for (float& v : w.x) v = nd(rng);
        for (int t = 0; t < T; ++t) w.x[(size_t) t * H + rng() % H] *= 14.0f;   // outliers, as real activations have
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> tk{7};   // every token routes to expert 7: a group of T entries
            while ((int) tk.size() < KK) {
                const int32_t e = (T % 2 ? (int) (rng() % 12) : (int) (rng() % NE));   // crowded on 12, or spread
                if (std::find(tk.begin(), tk.end(), e) == tk.end()) tk.push_back(e);
            }
            std::shuffle(tk.begin(), tk.end(), rng);
            w.ids.insert(w.ids.end(), tk.begin(), tk.end());
        }
        wins.push_back(std::move(w));
    }

    // ---- the references: moe tile calls on both devices
    std::vector<std::vector<float>> ref0(wins.size()), refp(wins.size());
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(dv[d].id), "device");
        void* s = nullptr;
        for (size_t wi = 0; wi < wins.size(); ++wi) {
            const Window& w = wins[wi];
            const int n = w.T * KK;
            // groups in first-seen order, entries of a group in entry order
            std::vector<unsigned long long> gptr;
            std::vector<int32_t> start{0}, dst, tok;
            std::vector<int> seen;
            for (int i = 0; i < n; ++i) {
                if (std::find(seen.begin(), seen.end(), w.ids[(size_t) i]) != seen.end()) continue;
                seen.push_back(w.ids[(size_t) i]);
                gptr.push_back((unsigned long long) (dv[d].blob + (size_t) (w.ids[(size_t) i] % NX) * L.bytes));
                for (int j = i; j < n; ++j)
                    if (w.ids[(size_t) j] == w.ids[(size_t) i]) { dst.push_back(j); tok.push_back(j / KK); }
                start.push_back((int) dst.size());
            }
            const int ng = (int) gptr.size();
            unsigned long long* d_ptr = dmal<unsigned long long>((size_t) n);
            int32_t* d_start = dmal<int32_t>((size_t) n + 2);
            int32_t* d_ng = dmal<int32_t>(4);
            int32_t* d_dst = dmal<int32_t>((size_t) n);
            int32_t* d_tok = dmal<int32_t>((size_t) n);
            ck(cudaMemcpy(d_ptr, gptr.data(), gptr.size() * 8, cudaMemcpyHostToDevice), "up");
            ck(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "up");
            ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "up");
            ck(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "up");
            ck(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "up");
            float* d_x = dmal<float>(w.x.size());
            ck(cudaMemcpy(d_x, w.x.data(), w.x.size() * 4, cudaMemcpyHostToDevice), "x");
            uint16_t* d_xh = dmal<uint16_t>(w.x.size());
            uint16_t* d_h = dmal<uint16_t>((size_t) n * F);
            float* d_y = dmal<float>((size_t) n * H);
            moe::Experts ex;
            ex.n_expert = NE; ex.hidden = H; ex.ff = F; ex.type = 40;
            const moe::TilePlan tp{d_ptr, d_start, d_ng, d_dst, d_tok, n};
            moe::gate_up_tile(ex, tp, d_x, w.T, d_xh, d_h, s);
            moe::down_tile(ex, tp, d_h, d_y, s);
            ck(cudaDeviceSynchronize(), "tile call");
            (d == 0 ? ref0 : refp)[wi] = down(d_y, (size_t) n * H);
            cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
            cudaFree(d_x); cudaFree(d_xh); cudaFree(d_h); cudaFree(d_y);
        }
    }
    {
        size_t nd = 0, n = 0;
        for (size_t wi = 0; wi < wins.size(); ++wi) {
            nd += std::memcmp(ref0[wi].data(), refp[wi].data(), ref0[wi].size() * 4) != 0;
            ++n;
        }
        report("the tile call: device 0 vs the peer's device (windows)", nd, n);
    }

    // ---- CUDA0: dec_moe_route's rows (route check), the rings' headers, then the peer kernel
    ck(cudaSetDevice(0), "device 0");
    K::DmRing* h_rings = hmap<K::DmRing>((size_t) RINGS);
    const size_t xh_stride = K::dec_moe_xh_bytes(H);
    uint8_t* h_xh = hmap<uint8_t>((size_t) RINGS * xh_stride);
    uint8_t* h_xq = hmap<uint8_t>((size_t) RINGS * (size_t) MT * (H / 32) * 36);
    float* h_x = hmap<float>((size_t) RINGS * MT * H);
    uint32_t* h_words = hmap<uint32_t>(64);   // [16] peer seq [32] peer done [48] host seq
    float* h_rows = hmap<float>((size_t) K::kDmCap * H);
    uint32_t* h_diag = hmap<uint32_t>(K::kDmDiagWords);
    {
        size_t nd = 0, n = 0;
        std::vector<int32_t> res(NE, -1), res0(NE, -1);
        for (int e = 0; e < NE; ++e) res[(size_t) e] = e % NX;
        int32_t* d_res0 = dmal<int32_t>(NE);
        int32_t* d_res1 = dmal<int32_t>(NE);
        ck(cudaMemcpy(d_res0, res0.data(), NE * 4, cudaMemcpyHostToDevice), "res0");
        ck(cudaMemcpy(d_res1, res.data(), NE * 4, cudaMemcpyHostToDevice), "res1");
        K::DmPlan* d_plan = dmal<K::DmPlan>(1);
        unsigned int* d_ctr = dmal<unsigned int>(16);
        int32_t* d_ids = dmal<int32_t>(K::kDmCap);
        for (int s = 0; s < RINGS; ++s) {
            const Window& w = wins[(size_t) s];
            float* d_x = dmal<float>(w.x.size());
            ck(cudaMemcpy(d_x, w.x.data(), w.x.size() * 4, cudaMemcpyHostToDevice), "x");
            ck(cudaMemcpy(d_ids, w.ids.data(), w.ids.size() * 4, cudaMemcpyHostToDevice), "ids");
            void* d_xq = dmal<uint8_t>((size_t) MT * (H / 32) * 36);
            K::DmRouteArgs ra;
            ra.ids = d_ids; ra.x = d_x; ra.n_tok = w.T; ra.k = KK; ra.n_embd = H; ra.n_expert = NE; ra.layer = s;
            ra.res0 = d_res0; ra.res1 = d_res1; ra.plan = d_plan; ra.xq = d_xq;
            ra.ring_m = dev_ptr(h_rings) + s;
            ra.x_m = dev_ptr(h_x) + (size_t) s * MT * H;
            ra.xq_m = dev_ptr(h_xq) + (size_t) s * MT * (H / 32) * 36;
            ra.xh = true;
            ra.xh_m = dev_ptr(h_xh) + (size_t) s * xh_stride;
            ra.host_seq_m = dev_ptr(h_words) + 48;
            ra.peer_seq_m = dev_ptr(h_words) + 16;
            ra.ring = (uint32_t) (s + 1);
            ra.ctr = d_ctr;
            K::dec_moe_route(ra, nullptr);
            ck(cudaDeviceSynchronize(), "route");
            // the host's conversion of the same rows
            const uint32_t* got = (const uint32_t*) (h_xh + (size_t) s * xh_stride);
            for (int t = 0; t < w.T; ++t)
                for (int g = 0; g < H / 16; ++g)
                    for (int j = 0; j < 8; ++j) {
                        const __half2 p = __floats2half2_rn(w.x[(size_t) t * H + g * 16 + j], w.x[(size_t) t * H + g * 16 + j + 8]);
                        uint32_t want;
                        std::memcpy(&want, &p, 4);
                        nd += got[((size_t) t * (H / 16) + g) * 8 + j] != want;
                        ++n;
                    }
            cudaFree(d_x); cudaFree(d_xq);
        }
        report("route: the ring's f16 rows vs the host's conversion", nd, n);
        std::memset((void*) h_words, 0, 256);   // the route's doorbells were for the rows' sake
    }

    // ---- the peer kernel: one ring a window, the rows as the route left them
    ck(cudaSetDevice(pd), "peer device");
    std::vector<unsigned long long> ptab((size_t) RINGS * NE);
    {
        std::vector<unsigned long long> one((size_t) NE);
        ck(cudaMemcpy(one.data(), dv[1].tab, one.size() * 8, cudaMemcpyDeviceToHost), "tab");
        for (int s = 0; s < RINGS; ++s) std::copy(one.begin(), one.end(), ptab.begin() + (size_t) s * NE);
    }
    unsigned long long* d_ptab = dmal<unsigned long long>(ptab.size());
    ck(cudaMemcpy(d_ptab, ptab.data(), ptab.size() * 8, cudaMemcpyHostToDevice), "ptab");
    std::vector<K::NativeExpertLayout> lays((size_t) RINGS, L);
    K::NativeExpertLayout* d_lay = dmal<K::NativeExpertLayout>((size_t) RINGS);
    ck(cudaMemcpy(d_lay, lays.data(), lays.size() * sizeof(lays[0]), cudaMemcpyHostToDevice), "lay");
    void* pscr = dmal<uint8_t>(K::dec_moe_peer_scratch_bytes(H, F));
    unsigned int* parr = dmal<unsigned int>(16);
    const int pblocks = K::dec_moe_peer_blocks(true);
    if (pblocks <= 0) {
        std::printf("the tile kernel cannot launch cooperatively on device %d: skipped\n", pd);
        return 77;
    }
    ck(cudaStreamSynchronize(nullptr), "sync");
    cudaStream_t sp;
    ck(cudaStreamCreateWithFlags(&sp, cudaStreamNonBlocking), "stream");
    ck(cudaMemsetAsync(parr, 0, 64, sp), "arrive");
    std::memset((void*) h_diag, 0, K::kDmDiagWords * 4);
    // the rings' headers (CUDA0's route wrote them; the entries all belong to the peer)
    for (int s = 0; s < RINGS; ++s) {
        for (int i = 0; i < wins[(size_t) s].T * KK; ++i) h_rings[s].kind[i] = 2;
        h_rings[s].n_peer = wins[(size_t) s].T * KK;
    }
    K::DmPeerArgs pa;
    pa.rings_m = h_rings; pa.xq_m = h_xq; pa.xq_stride = (size_t) MT * (H / 32) * 36;
    pa.xh_m = h_xh; pa.xh_stride = xh_stride;
    pa.seq_m = h_words + 16; pa.done_m = h_words + 32; pa.rows_m = h_rows;
    pa.ptr = d_ptab; pa.lay = d_lay; pa.n_expert = NE; pa.k = KK; pa.n_embd = H; pa.n_ff = F; pa.steps = RINGS;
    pa.scratch = pscr; pa.arrive = parr; pa.diag_m = h_diag;
    if (!K::dec_moe_peer_launch(pa, pblocks, sp, true)) std::exit(2);
    for (int s = 0; s < RINGS; ++s) {
        const Window& w = wins[(size_t) s];
        const int n = w.T * KK;
        std::memset((void*) h_rows, 0xff, (size_t) n * H * 4);   // every row not yet written is a NaN pattern
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile uint32_t*) (h_words + 16) = (uint32_t) (s + 1) | (uint32_t) w.T << 16 | 1u << 28;
        const auto t0 = std::chrono::steady_clock::now();
        while (*(volatile uint32_t*) (h_words + 32) < (uint32_t) (s + 1)) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 20.0) {
                std::printf("the peer kernel did not finish ring %d (diag %u)\n", s, h_diag[0]);
                std::exit(2);
            }
        }
        std::vector<float> got((size_t) n * H);
        std::memcpy(got.data(), h_rows, got.size() * 4);
        char what[96];
        std::snprintf(what, sizeof what, "peer kernel T=%d (%d entries) vs the tile call on device 0", w.T, n);
        report(what, std::memcmp(got.data(), ref0[(size_t) s].data(), got.size() * 4) != 0 ? 1 : 0, 1);
        if (std::memcmp(got.data(), ref0[(size_t) s].data(), got.size() * 4) != 0) {
            size_t nd = 0;
            for (size_t i = 0; i < got.size(); ++i) nd += std::memcmp(&got[i], &ref0[(size_t) s][i], 4) != 0;
            std::printf("    %zu of %zu values differ\n", nd, got.size());
        }
    }
    ck(cudaStreamSynchronize(sp), "peer window");
    std::printf("%s\n", g_fail ? "FAIL" : "ok");
    return g_fail ? 1 : 0;
}
