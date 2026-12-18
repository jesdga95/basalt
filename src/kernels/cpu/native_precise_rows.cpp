// src/kernels/cpu/native_precise_rows.cpp - the pinned CPU quantizer and MXFP4 row products of the routed-expert
// decode path (native_precise_rows.hpp).  Scalar on purpose: this file is the bit-exact reference for the AVX-512
// version (native_precise_rows_avx512.cpp) and the fallback for CPUs without it, so its arithmetic is spelled out
// call by call, exactly as the card's row_dot_multi<39> runs it.
//
// THE CANONICAL ROW DOT (iq_kernels_multi.cuh / iq_kernels_formats.cuh, type 39 = MXFP4):
//   * a row of nb 32-value blocks takes 2 * nb calls; call k addresses block kbx = k / 2 and half iqs = 2 * (k % 2)
//     of the warp, i.e. lane k % 32 takes calls k, k + 32, k + 64, ... in that order;
//   * a call covers the 8 weight bytes qs[4*iqs .. +8): byte b holds code 4*iqs + b in its low nibble and code
//     16 + 4*iqs + b in its high nibble (ggml_common.h's block_mxfp4 layout), so the call's 16 products pair code c
//     with activation c, c in {4*iqs .. 4*iqs + 7} and {16 + 4*iqs .. 16 + 4*iqs + 7};
//   * the codes decode through kvalues_mxfp4 (the doubled E2M1 table) and the products sum in exact int32 - the
//     card's dp4a chain is order-free here, |sumi| <= 24384 - so this loop may sum them in any order;
//   * the float part is one rounded multiply d = mxfp4_scale(e) * fp32(d_half) and one fma into the lane:
//     s[lane] = fma_rn(d, (float) sumi, s[lane]) - the card's `s += d * sumi` contracts to that fma;
//   * warp_sum then folds the 32 lanes with the xor butterfly at offsets 16, 8, 4, 2, 1, one rounded add per step.
#include "basalt/kernels/cpu/native_precise_rows.hpp"
#include "basalt/kernels/native_precise.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <cstring>

namespace basalt::kernels::cpu {

using namespace basalt::kernels;

void quantize_q8_0_precise(const float* x, void* dst, int64_t n) {
    uint8_t* out = (uint8_t*) dst;
    for (int64_t b = 0; b < n; b += 32) {
        const float* blk = x + b;
        const precise_q8_scale sc = precise_q8_d(precise_amax(blk, 32));
        uint8_t* ob = out + (size_t) (b >> 5) * sizeof(block_q8_0);
        std::memcpy(ob, &sc.bits, sizeof(sc.bits));   // block_q8_0::d holds the fp16 bits
        int8_t* qs = (int8_t*) (ob + 2);
        for (int i = 0; i < 32; ++i) qs[i] = precise_q8_code(blk[i], sc.id);
    }
}

void native_mxfp4_rows_precise(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                               float* const* out, int r0, int r1) {
    const int nb = n / 32;       // blocks per row; the caller guarantees n % 32 == 0
    const int calls = 2 * nb;    // row_dot_multi's calls per row
    constexpr int kChunk = 8;    // the pool's MAXT; weight decode is shared by the chunk's tokens
    for (int t0 = 0; t0 < nt; t0 += kChunk) {
        const int m = (std::min)(kChunk, nt - t0);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w + (size_t) r * row_bytes;
            float s[kChunk][32] = {};   // the 32 lane accumulators of each token
            for (int k = 0; k < calls; ++k) {
                const int kbx = k >> 1, h = k & 1;   // the call's block and half (iqs = 2 * h)
                const block_mxfp4* wb = (const block_mxfp4*) row + kbx;
                int8_t lo[8], hi[8];   // the call's 16 weight codes, low then high nibbles
                for (int b = 0; b < 8; ++b) {
                    const uint8_t q = wb->qs[8 * h + b];
                    lo[b] = kvalues_mxfp4[q & 0x0f];
                    hi[b] = kvalues_mxfp4[q >> 4];
                }
                const float dw = mxfp4_scale(wb->e);
                const int lane = k & 31;
                for (int t = 0; t < m; ++t) {
                    const block_q8_0* ab = (const block_q8_0*) act[t0 + t] + kbx;
                    const float da = f32_from_f16(ab->d);
                    const int8_t* aq = ab->qs;
                    int sumi = 0;
                    for (int b = 0; b < 8; ++b) {
                        sumi += lo[b] * aq[8 * h + b];        // code 4*iqs + b with activation 4*iqs + b
                        sumi += hi[b] * aq[16 + 8 * h + b];   // code 16 + 4*iqs + b with activation 16 + 4*iqs + b
                    }
                    const float d = precise_mul(dw, da);
                    s[t][lane] = precise_fma(d, (float) sumi, s[t][lane]);
                }
            }
            for (int t = 0; t < m; ++t) {
                for (int o = 16; o > 0; o >>= 1) {   // warp_sum's xor butterfly, one rounded add per step
                    for (int i = 0; i < 32; ++i)
                        if (!(i & o)) {
                            const float v = s[t][i] + s[t][i + o];
                            s[t][i] = v;
                            s[t][i + o] = v;
                        }
                }
                out[t0 + t][r] = s[t][0];   // every lane holds the same sum after the butterfly
            }
        }
    }
}

}  // namespace basalt::kernels::cpu
