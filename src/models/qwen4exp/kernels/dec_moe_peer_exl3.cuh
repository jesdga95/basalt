// src/models/qwen4exp/kernels/dec_moe_peer_exl3.cuh - the peer window's EXL3 and STQ-PAIR1 experts: the grouped
// entries of a ring run the same multi-stage products as native_expert_grouped, on the peer's persistent grid
// (the in, gate/up rows, mid, down rows and out stages, separated by the peer's grid barriers).  Device code only,
// included by the EXL3 peer kernel's translation units (dec_moe_peer_x_*.cu).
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

__device__ __forceinline__ void dm_peer_band_entries(const uint32_t* __restrict__ tiles, bool pair, int rate,
                                                     int window, const ActRef& x, size_t row0, int nc, int n_in,
                                                     float* __restrict__ out, int n_out, int band, float (*part)[8][16],
                                                     uint32_t (*wsmem)[2][4][32], int warp, int lane, int nwarp) {
    const int nb = n_in / kHad;
    if (warp < nwarp) {
        const int b0 = warp * nb / nwarp, b1 = (warp + 1) * nb / nwarp;
        const bool narrow = nc <= 4;
        if (!pair) {
            if (narrow) {
                switch (rate) {
                    case 2: dm_exl3_band_mul1<2, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 3: dm_exl3_band_mul1<3, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 4: dm_exl3_band_mul1<4, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 5: dm_exl3_band_mul1<5, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 6: dm_exl3_band_mul1<6, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 7: dm_exl3_band_mul1<7, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 8: dm_exl3_band_mul1<8, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 10: dm_exl3_band_mul1<10, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 12: dm_exl3_band_mul1<12, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 14: dm_exl3_band_mul1<14, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 16: dm_exl3_band_mul1<16, true>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    default: break;
                }
            } else {
                switch (rate) {
                    case 2: dm_exl3_band_mul1<2, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 3: dm_exl3_band_mul1<3, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 4: dm_exl3_band_mul1<4, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 5: dm_exl3_band_mul1<5, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 6: dm_exl3_band_mul1<6, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 7: dm_exl3_band_mul1<7, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 8: dm_exl3_band_mul1<8, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 10: dm_exl3_band_mul1<10, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 12: dm_exl3_band_mul1<12, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 14: dm_exl3_band_mul1<14, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    case 16: dm_exl3_band_mul1<16, false>(tiles, b0, b1, x, row0, nc, n_in, part[warp], lane); break;
                    default: break;
                }
            }
        } else {
            const PairRow p = pair_row_dyn(rate);
            const uint32_t m1 = pair_mask1_rot3(p);
            if (rate <= 42) {
                if (narrow)
                    band_rows_pair_dyn<1, true, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                    part[warp], wsmem[warp], lane, false);
                else
                    band_rows_pair_dyn<1, false, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                     part[warp], wsmem[warp], lane, false);
            } else if (window == cpu::kStqPairW18Window) {
                if (narrow)
                    band_rows_pair_dyn<2, true, 18>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                    part[warp], wsmem[warp], lane, false);
                else
                    band_rows_pair_dyn<2, false, 18>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                     part[warp], wsmem[warp], lane, false);
            } else {
                if (narrow)
                    band_rows_pair_dyn<2, true, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                    part[warp], wsmem[warp], lane, false);
                else
                    band_rows_pair_dyn<2, false, 16>(tiles, rate, p.mult, p.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                     part[warp], wsmem[warp], lane, false);
            }
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < 16 * nc) {
        const int c = (int) threadIdx.x >> 4, o = (int) threadIdx.x & 15;
        float v = part[0][c][o];
        for (int w = 1; w < nwarp; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    __syncthreads();
}

// Two bands of the same group in one block: the low four warps run one band's partials over part[0..3] and the high
// four the other's over part[4..7], so both bands keep the per-band warp order of the grouped kernels while eight
// warps stay busy.
__device__ __forceinline__ void dm_peer_band_entries_x2(const uint32_t* __restrict__ tiles0,
                                                        const uint32_t* __restrict__ tiles1, bool pair, int rate,
                                                        int window, const ActRef& x, size_t row0, int nc, int n_in,
                                                        float* __restrict__ out, int n_out, int band0, int band1,
                                                        float (*part)[8][16], uint32_t (*wsmem)[2][4][32], int nwarp) {
    const int tid = (int) threadIdx.x, half = tid >> 7, wn = (tid >> 5) & 3, lane = tid & 31;
    const int nb = n_in / kHad;
    if (wn < nwarp) {
        const int b0 = wn * nb / nwarp, b1 = (wn + 1) * nb / nwarp;
        const uint32_t* tiles = half ? tiles1 : tiles0;
        float (*pp)[16] = part[half * 4 + wn];
        const bool narrow = nc <= 4;
        if (!pair) {
            if (narrow) {
                switch (rate) {
                    case 2: dm_exl3_band_mul1<2, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 3: dm_exl3_band_mul1<3, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 4: dm_exl3_band_mul1<4, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 5: dm_exl3_band_mul1<5, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 6: dm_exl3_band_mul1<6, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 7: dm_exl3_band_mul1<7, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 8: dm_exl3_band_mul1<8, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 10: dm_exl3_band_mul1<10, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 12: dm_exl3_band_mul1<12, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 14: dm_exl3_band_mul1<14, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 16: dm_exl3_band_mul1<16, true>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    default: break;
                }
            } else {
                switch (rate) {
                    case 2: dm_exl3_band_mul1<2, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 3: dm_exl3_band_mul1<3, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 4: dm_exl3_band_mul1<4, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 5: dm_exl3_band_mul1<5, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 6: dm_exl3_band_mul1<6, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 7: dm_exl3_band_mul1<7, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 8: dm_exl3_band_mul1<8, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 10: dm_exl3_band_mul1<10, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 12: dm_exl3_band_mul1<12, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 14: dm_exl3_band_mul1<14, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    case 16: dm_exl3_band_mul1<16, false>(tiles, b0, b1, x, row0, nc, n_in, pp, lane); break;
                    default: break;
                }
            }
        } else {
            const PairRow pr = pair_row_dyn(rate);
            const uint32_t m1 = pair_mask1_rot3(pr);
            uint32_t (*const ws)[4][32] = wsmem[half * 4 + wn];
            if (rate <= 42) {
                if (narrow)
                    band_rows_pair_dyn<1, true, 16>(tiles, rate, pr.mult, pr.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                    pp, ws, lane, false);
                else
                    band_rows_pair_dyn<1, false, 16>(tiles, rate, pr.mult, pr.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                     pp, ws, lane, false);
            } else if (window == cpu::kStqPairW18Window) {
                if (narrow)
                    band_rows_pair_dyn<2, true, 18>(tiles, rate, pr.mult, pr.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                    pp, ws, lane, false);
                else
                    band_rows_pair_dyn<2, false, 18>(tiles, rate, pr.mult, pr.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                     pp, ws, lane, false);
            } else {
                if (narrow)
                    band_rows_pair_dyn<2, true, 16>(tiles, rate, pr.mult, pr.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                    pp, ws, lane, false);
                else
                    band_rows_pair_dyn<2, false, 16>(tiles, rate, pr.mult, pr.mask0, m1, b0, b1, x, row0, nc, n_in,
                                                     pp, ws, lane, false);
            }
        }
    }
    __syncthreads();
    const int t128 = tid & 127;
    if (t128 < 16 * nc) {
        const int c = t128 >> 4, o = t128 & 15;
        float v = part[half * 4][c][o];
        for (int w = 1; w < nwarp; ++w) v += part[half * 4 + w][c][o];
        out[(size_t) c * n_out + 16 * (half ? band1 : band0) + o] = v;
    }
    __syncthreads();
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
    const int warp = tid >> 5, lane = tid & 31;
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

    // gate/up rows: one item a (group, matrix, band of 16 outputs), its entries in chunks of 8
    {
        const int nb_in = nE / kHad;
        int nwarp = pair ? (nb_in % 4 == 0 ? 4 : (nb_in % 5 == 0 ? 5 : 8)) : (nb_in % 5 == 0 ? 5 : 8);
        // the grouped kernels' 8-warp split leaves empty warps when nb_in < 8: the active ones run in block order,
        // so a warp a block keeps the same partials and their sum order
        if (nwarp == 8 && nb_in < 8) nwarp = nb_in;
        const int kt = nE / 16, bands = nF / 16;
        const bool pack = nwarp <= 4 && bands % 2 == 0;
        const int nbnd = pack ? bands / 2 : bands;
        const int items = ng * 2 * nbnd;
        for (int it = b; it < items; it += nb) {
            const int g = it / (2 * nbnd);
            const int rem = it - g * (2 * nbnd);
            const int m = rem / nbnd, bi = rem - m * nbnd;
            const uint8_t* mat = (const uint8_t*) sm.gptr[g] + (size_t) m * L.up_off;
            const ActRef xm{xa.hi + (size_t) m * cap * nE, xa.lo + (size_t) m * cap * nE,
                            xa.inv + (size_t) m * cap * (nE / kHad)};
            float* om = gu + (size_t) m * cap * nF;
            const int e0 = sm.start[g], e1 = sm.start[g + 1];
            if (pack) {
                const int band0 = 2 * bi, band1 = band0 + 1;
                const uint32_t* t0 = (const uint32_t*) mat + dm_exl3_band_words(pair, gu_rate, band0, kt);
                const uint32_t* t1 = (const uint32_t*) mat + dm_exl3_band_words(pair, gu_rate, band1, kt);
                for (int e = e0; e < e1; e += 8)
                    dm_peer_band_entries_x2(t0, t1, pair, gu_rate, gu_window, xm, (size_t) e, min(8, e1 - e), nE,
                                            om + (size_t) e * nF, nF, band0, band1, part, wsmem, nwarp);
            } else {
                const uint32_t* tiles = (const uint32_t*) mat + dm_exl3_band_words(pair, gu_rate, bi, kt);
                for (int e = e0; e < e1; e += 8)
                    dm_peer_band_entries(tiles, pair, gu_rate, gu_window, xm, (size_t) e, min(8, e1 - e), nE,
                                         om + (size_t) e * nF, nF, bi, part, wsmem, warp, lane, nwarp);
            }
        }
    }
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

    // down rows: one item a (group, band of 16 outputs)
    {
        const int nb_in = nF / kHad;
        int nwarp = pair ? (nb_in % 4 == 0 ? 4 : (nb_in % 5 == 0 ? 5 : 8)) : (nb_in % 5 == 0 ? 5 : 8);
        if (nwarp == 8 && nb_in < 8) nwarp = nb_in;
        const int kt = nF / 16, bands = nE / 16;
        const bool pack = nwarp <= 4 && bands % 2 == 0;
        const int nbnd = pack ? bands / 2 : bands;
        const int items = ng * nbnd;
        for (int it = b; it < items; it += nb) {
            const int g = it / nbnd, bi = it - g * nbnd;
            const uint8_t* mat = (const uint8_t*) sm.gptr[g] + L.down_off;
            const int e0 = sm.start[g], e1 = sm.start[g + 1];
            if (pack) {
                const int band0 = 2 * bi, band1 = band0 + 1;
                const uint32_t* t0 = (const uint32_t*) mat + dm_exl3_band_words(pair, d_rate, band0, kt);
                const uint32_t* t1 = (const uint32_t*) mat + dm_exl3_band_words(pair, d_rate, band1, kt);
                for (int e = e0; e < e1; e += 8)
                    dm_peer_band_entries_x2(t0, t1, pair, d_rate, d_window, ha, (size_t) e, min(8, e1 - e), nF,
                                            dn + (size_t) e * nE, nE, band0, band1, part, wsmem, nwarp);
            } else {
                const uint32_t* tiles = (const uint32_t*) mat + dm_exl3_band_words(pair, d_rate, bi, kt);
                for (int e = e0; e < e1; e += 8)
                    dm_peer_band_entries(tiles, pair, d_rate, d_window, ha, (size_t) e, min(8, e1 - e), nF,
                                         dn + (size_t) e * nE, nE, bi, part, wsmem, warp, lane, nwarp);
            }
        }
    }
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
