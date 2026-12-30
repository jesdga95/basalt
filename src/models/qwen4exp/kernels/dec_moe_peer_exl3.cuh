// src/models/qwen4exp/kernels/dec_moe_peer_exl3.cuh - the peer window's EXL3 and STQ-PAIR1 experts: the grouped
// entries of a ring run the same multi-stage products as native_expert_grouped, on the peer's persistent grid
// (the in, gate/up rows, mid, down rows and out stages, separated by the peer's grid barriers).  Device code only,
// included by the EXL3 peer kernel's translation unit (dec_moe_peer_exl3.cu).
#pragma once

#include "../../../kernels/cuda/exl3_act.cuh"
#include "../../../kernels/cuda/exl3_rows_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// The EXL3 and STQ-PAIR1 types a layer's experts can have (one codebook per layer, uniform rates).
__device__ __forceinline__ bool dm_exl3_pair_type(int t) {
    return (t >= cpu::kStqPairTypeBase && t <= cpu::kStqPairTypeBase + (cpu::kStqPairMaxN - 24) / 2) ||
           (t >= cpu::kStqPairExtTypeBase && t < cpu::kStqPairExtTypeBase + cpu::kStqPairExtCount) ||
           (t >= cpu::kStqPairW18TypeBase &&
            t <= cpu::kStqPairW18TypeBase + (cpu::kStqPairW18MaxN - cpu::kStqPairW18MinN) / 2);
}
__device__ __forceinline__ int dm_exl3_pair_n(int t) {
    if (t >= cpu::kStqPairW18TypeBase) return cpu::kStqPairW18MinN + 2 * (t - cpu::kStqPairW18TypeBase);
    if (t >= cpu::kStqPairExtTypeBase) return cpu::kStqPairMinN + 2 * (t - cpu::kStqPairExtTypeBase);
    return 24 + 2 * (t - cpu::kStqPairTypeBase);
}
__device__ __forceinline__ int dm_exl3_pair_window(int t) {
    return t >= cpu::kStqPairW18TypeBase ? cpu::kStqPairW18Window : cpu::kStqPairWindow;
}
__device__ __forceinline__ int dm_exl3_k2(int t) {
    if (t < cpu::kExl3TypeBase + 2 || t > cpu::kExl3TypeBase + 16) return 0;
    const int k2 = t - cpu::kExl3TypeBase;
    return (k2 % 2 == 0 || k2 <= 7) ? k2 : 0;
}
__device__ __forceinline__ bool dm_exl3_family(int t) { return dm_exl3_pair_type(t) || dm_exl3_k2(t) != 0; }
__device__ __forceinline__ bool dm_exl3_layer(const NativeExpertLayout& L) {
    return dm_exl3_family(L.gu_type) && dm_exl3_family(L.d_type) &&
           dm_exl3_pair_type(L.gu_type) == dm_exl3_pair_type(L.d_type);
}

// Words from the start of a matrix's trellis to output band `band` (16 outputs); EXL3 stores [OT][IT][tile],
// PAIR1 stores [OT/2][IT][2][tile].
__device__ __forceinline__ size_t dm_exl3_band_words(bool pair, int rate, int band, int kt_n) {
    if (!pair) return (size_t) band * (size_t) kt_n * (size_t) (4 * rate);
    const int w = rate >> 1;
    return (size_t) (band >> 1) * (size_t) kt_n * (size_t) (2 * w) + (size_t) (band & 1) * (size_t) w;
}

// The band's rows of nc entries (the narrow fragment for nc <= 4, the wide one above, as the grouped kernels pick)
// with the warps 0 .. nwarp-1 taking runs of the input blocks and their partials summed in warp order.
template<int K2, bool NARROW>
__device__ __forceinline__ void dm_exl3_band_mul1(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                                  size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    band_rows<K2, 0, NARROW>(tiles, b0, b1, x, row0, nc, n_in, part, nullptr, lane, false);
}

// The input blocks [b0, b1) of one band for nc entries, into the calling warp's partials.  MUL1, PAIR: built with the EXL3
// rates, with the PAIR1 types.
template<bool MUL1, bool PAIR>
__device__ __forceinline__ void dm_peer_band_part(const uint32_t* __restrict__ tiles, bool pair, int rate, int window, int b0, int b1,
                                                   const ActRef& x, size_t row0, int nc, int n_in, float (*part)[16],
                                                   uint32_t (*wsmem)[4][32], int lane) {
    const bool narrow = nc <= 4;
    if constexpr (MUL1) {
        if (!pair) {
            switch (rate) {
#define DM_EXL3_RATE(K2)                                                                                       \
                case K2:                                                                                           \
                    if (narrow) dm_exl3_band_mul1<K2, true>(tiles, b0, b1, x, row0, nc, n_in, part, lane);         \
                    else dm_exl3_band_mul1<K2, false>(tiles, b0, b1, x, row0, nc, n_in, part, lane);               \
                    break;
                DM_EXL3_RATE(2) DM_EXL3_RATE(3) DM_EXL3_RATE(4) DM_EXL3_RATE(5) DM_EXL3_RATE(6) DM_EXL3_RATE(7)
                DM_EXL3_RATE(8) DM_EXL3_RATE(10) DM_EXL3_RATE(12) DM_EXL3_RATE(14) DM_EXL3_RATE(16)
#undef DM_EXL3_RATE
                default: break;
            }
            return;
        }
    }
    if constexpr (PAIR) {
        const PairRow p = pair_row_dyn(rate);
        const uint32_t m1 = pair_mask1_rot3(p);
        if (rate <= 42) {
            if (narrow) band_rows_pair_dyn<1, true, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in, part, wsmem, lane, false);
            else band_rows_pair_dyn<1, false, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in, part, wsmem, lane, false);
        } else if (window == cpu::kStqPairW18Window) {
            if (narrow) band_rows_pair_dyn<2, true, 18>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in, part, wsmem, lane, false);
            else band_rows_pair_dyn<2, false, 18>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in, part, wsmem, lane, false);
        } else {
            if (narrow) band_rows_pair_dyn<2, true, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in, part, wsmem, lane, false);
            else band_rows_pair_dyn<2, false, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in, part, wsmem, lane, false);
        }
    }
}

// One item's bands of a group for nc entries.  One band: the warps 0 .. nwarp-1 take runs of the input blocks and their
// partials are summed in warp order.  Two bands (nwarp <= 4): the low four warps run one over part[0..3] and the high four
// the other over part[4..7], so both keep the per-band warp order of the grouped kernels while eight warps stay busy.
template<bool MUL1, bool PAIR>
__device__ __forceinline__ void dm_peer_band_entries(const uint32_t* __restrict__ tiles0, const uint32_t* __restrict__ tiles1,
                                                     bool two, bool pair, int rate, int window, const ActRef& x, size_t row0,
                                                     int nc, int n_in, float* __restrict__ out, int n_out, int band,
                                                     float (*part)[8][16], uint32_t (*wsmem)[2][4][32], int nwarp) {
    const int tid = (int) threadIdx.x, lane = tid & 31, half = two ? tid >> 7 : 0, wn = two ? (tid >> 5) & 3 : tid >> 5;
    const int first = half * 4, nb = n_in / kHad;
    if (wn < nwarp)
        dm_peer_band_part<MUL1, PAIR>(half ? tiles1 : tiles0, pair, rate, window, wn * nb / nwarp, (wn + 1) * nb / nwarp, x, row0,
                                      nc, n_in, part[first + wn], wsmem[first + wn], lane);
    __syncthreads();
    const int t = two ? tid & 127 : tid;
    if (t < 16 * nc) {
        const int c = t >> 4, o = t & 15;
        float v = part[first][c][o];
        for (int w = 1; w < nwarp; ++w) v += part[first + w][c][o];
        out[(size_t) c * n_out + 16 * (band + half) + o] = v;
    }
    __syncthreads();
}

// A stage's product, the gate/up rows (mats 2) or the down rows (1): one item a (group, matrix, band of 16 outputs or two
// of them), its entries in chunks of 8.  A gate/up row is as wide as the model, a multiple of 512 (dec_moe_layer_ok): its
// EXL3 rates run one band an item, its PAIR1 types two.  The two stages have the rates' bodies each to itself: sharing them
// made a ring 7 % longer, calling them as functions 58 %.
template<bool DOWN>
__device__ __forceinline__ void dm_peer_exl3_rows(const DmShared& sm, int mats, size_t mat_off, size_t mat_step, bool pair,
                                                  int rate, int window, const ActRef& xa, int n_in, float* __restrict__ rows,
                                                  int n_out, float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    const int cap = kDmCap, nb_in = n_in / kHad;
    int nwarp = pair ? (nb_in % 4 == 0 ? 4 : (nb_in % 5 == 0 ? 5 : 8)) : (nb_in % 5 == 0 ? 5 : 8);
    // the grouped kernels' 8-warp split leaves empty warps when nb_in < 8: the active ones run in block order,
    // so a warp a block keeps the same partials and their sum order
    if (nwarp == 8 && nb_in < 8) nwarp = nb_in;
    const int kt = n_in / 16, bands = n_out / 16;
    const bool two = DOWN ? nwarp <= 4 && bands % 2 == 0 : pair;
    const int nbnd = two ? bands / 2 : bands;
    const int items = sm.ng * mats * nbnd;
    for (int it = (int) blockIdx.x; it < items; it += (int) gridDim.x) {
        const int g = it / (mats * nbnd);
        const int rem = it - g * (mats * nbnd);
        const int m = rem / nbnd, band = (rem - m * nbnd) * (two ? 2 : 1);
        const uint32_t* mat = (const uint32_t*) ((const uint8_t*) sm.gptr[g] + mat_off + (size_t) m * mat_step);
        const ActRef x{xa.hi + (size_t) m * cap * n_in, xa.lo + (size_t) m * cap * n_in, xa.inv + (size_t) m * cap * nb_in};
        float* out = rows + (size_t) m * cap * n_out;
        const int e1 = sm.start[g + 1];
        const uint32_t* t0 = mat + dm_exl3_band_words(pair, rate, band, kt);
        const uint32_t* t1 = two ? mat + dm_exl3_band_words(pair, rate, band + 1, kt) : t0;
        for (int e = sm.start[g]; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            float* oe = out + (size_t) e * n_out;
            if constexpr (DOWN)
                dm_peer_band_entries<true, true>(t0, t1, two, pair, rate, window, x, (size_t) e, nc, n_in, oe, n_out, band, part, wsmem, nwarp);
            else if (pair)
                dm_peer_band_entries<false, true>(t0, t1, true, true, rate, window, x, (size_t) e, nc, n_in, oe, n_out, band, part, wsmem, nwarp);
            else
                dm_peer_band_entries<true, false>(t0, t0, false, false, rate, window, x, (size_t) e, nc, n_in, oe, n_out, band, part, wsmem, nwarp);
        }
    }
}

// The peer's grid barrier between the EXL3 stages: all threads' writes are ordered before the barrier and the
// barrier's completion before the reads after it.  False when the window was aborted or released.
__device__ __forceinline__ bool dm_peer_exl3_sync(const DmWatch& w, unsigned int* bar, unsigned int& bars, int nb,
                                                  int32_t* s_ok) {
    __threadfence();
    const bool ok = dm_grid_sync(w, bar, ++bars * (unsigned int) nb, s_ok);
    __threadfence();
    return ok;
}

// sm's peer groups through the EXL3/STQ products: xf is the ring's float activation rows on this device, xscr the
// stage scratch (exl3_expert_scratch_bytes' layout), rows_m the mapped rows the entries land in.  Returns false when
// the window was released or aborted.
__device__ __forceinline__ bool dm_peer_exl3_ring(DmShared& sm, const NativeExpertLayout& L, const float* __restrict__ xf,
                                                  void* __restrict__ xscr, float* __restrict__ rows_m, float* shared,
                                                  const DmWatch& w, unsigned int* bar, unsigned int& bars, int32_t* s_ok,
                                                  uint32_t (*wsmem)[2][4][32], unsigned long long* st_out = nullptr) {
    auto st = [&](int i) {
        if (st_out != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            st_out[i] = t;
        }
    };
    st(0);
    const int tid = (int) threadIdx.x, b = (int) blockIdx.x, nb = (int) gridDim.x;
    const int cap = kDmCap, ng = sm.ng, ne = sm.ne;
    if (ng <= 0 || ne <= 0) return true;
    const int nE = (int) L.n_embd, nF = (int) L.n_ff;
    const size_t vec_off = L.bytes - (size_t) 6 * (size_t) (nE + nF);   // exl3_vec_bytes
    uint8_t* p = (uint8_t*) xscr;
    auto al = [](size_t v) { return (v + 255u) & ~(size_t) 255u; };
    auto split = [&](size_t rows, int n) {
        ActRef r;
        r.hi = (__half*) p;
        p += al(rows * (size_t) n * sizeof(__half));
        r.lo = (__half*) p;
        p += al(rows * (size_t) n * sizeof(__half));
        r.inv = (float*) p;
        p += al(rows * (size_t) (n / kHad) * sizeof(float));
        return r;
    };
    const ActRef xa = split(2 * (size_t) cap, nE);
    float* gu = (float*) p;
    p += al(2 * (size_t) cap * (size_t) nF * sizeof(float));
    const ActRef ha = split((size_t) cap, nF);
    float* dn = (float*) p;
    float* sm_fwht = shared;
    float* sm_smax = shared + 256;
    float (*part)[8][16] = (float (*)[8][16]) (shared + 272);
    const int half = tid >> 7;
    const bool pair = dm_exl3_pair_type(L.gu_type);
    const int gu_rate = pair ? dm_exl3_pair_n(L.gu_type) : dm_exl3_k2(L.gu_type);
    const int d_rate = pair ? dm_exl3_pair_n(L.d_type) : dm_exl3_k2(L.d_type);
    const int gu_window = pair ? dm_exl3_pair_window(L.gu_type) : 0;
    const int d_window = pair ? dm_exl3_pair_window(L.d_type) : 0;
    // the caller's row copies are complete before the first stage reads them, and every block has grouped
    if (!dm_peer_exl3_sync(w, bar, bars, nb, s_ok)) return false;
    st(1);
    // in: H (suh * x) for the gate and up matrices, split, two items a block (one per 128-thread half)
    {
        const int nblk = nE / kHad, total = ne * 2 * nblk;
        for (int it = 2 * b; it < total; it += 2 * nb) {
            const int item = it + half;
            bool act = item < total;
            int e = 0, m = 0, bb = 0, g = 0;
            if (act) {
                e = item / (2 * nblk);
                const int rem = item - e * 2 * nblk;
                m = rem / nblk;
                bb = rem - m * nblk;
                g = group_of(sm.start, ng, e);
                if (g < 0) act = false;
            }
            exl3_in_item(sm.gptr, sm.tok, xf, xa, vec_off, nullptr, nE, nF, cap, nullptr, nullptr, nullptr, e, g, m, bb,
                         (unsigned) tid, sm_fwht, sm_smax, act);
        }
    }
    if (!dm_peer_exl3_sync(w, bar, bars, nb, s_ok)) return false;
    st(2);

    dm_peer_exl3_rows<false>(sm, 2, 0, L.up_off, pair, gu_rate, gu_window, xa, nE, gu, nF, part, wsmem);
    if (!dm_peer_exl3_sync(w, bar, bars, nb, s_ok)) return false;
    st(3);

    // mid: SwiGLU of the gate/up inner products and H (suh_d * h), split, two items a block
    {
        const int nblk = nF / kHad, total = ne * nblk;
        for (int it = 2 * b; it < total; it += 2 * nb) {
            const int item = it + half;
            bool act = item < total;
            int e = 0, bb = 0, g = 0;
            if (act) {
                e = item / nblk;
                bb = item - e * nblk;
                g = group_of(sm.start, ng, e);
                if (g < 0) act = false;
            }
            exl3_mid_item(sm.gptr, gu, ha, vec_off, nullptr, nE, nF, cap, L.swiglu_limit, nullptr, nullptr, nullptr, e, g, bb,
                          (unsigned) tid, sm_fwht, sm_smax, act);
        }
    }
    if (!dm_peer_exl3_sync(w, bar, bars, nb, s_ok)) return false;
    st(4);

    dm_peer_exl3_rows<true>(sm, 1, L.down_off, 0, pair, d_rate, d_window, ha, nF, dn, nE, part, wsmem);
    if (!dm_peer_exl3_sync(w, bar, bars, nb, s_ok)) return false;
    st(5);

    // out: H (down inner) * svh_d into the ring's mapped rows, two items a block
    {
        const int nblk = nE / kHad, total = ne * nblk;
        for (int it = 2 * b; it < total; it += 2 * nb) {
            const int item = it + half;
            bool act = item < total;
            int e = 0, bb = 0, g = 0;
            if (act) {
                e = item / nblk;
                bb = item - e * nblk;
                g = group_of(sm.start, ng, e);
                if (g < 0) act = false;
            }
            exl3_out_item(sm.gptr, sm.dst, dn, rows_m, vec_off, nullptr, nE, nF, e, g, bb, (unsigned) tid, sm_fwht, act);
        }
    }
    st(6);
    return true;
}

}  // namespace
}  // namespace basalt::kernels
