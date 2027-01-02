// include/basalt/kernels/cpu/iq_planes.hpp - an i-quant expert as bit planes: the same weights with the grid lookups
// already done.  For each 64 values two or three 64-bit masks (IQ1_S: nonzero, sign; IQ2_XXS, IQ2_XS, IQ2_S: magnitude
// at least 25, magnitude 43, sign), then the block's scales and its fp16 d.  About 1.3 to 1.55 times the bytes of the
// i-quant blocks, and lossless: every token's result is bit for bit the i-quant row's.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Whether this CPU has the kernels and the layer is one they take: uniform gate/up, the plain or clamped SwiGLU, types
/// IQ1_S, IQ2_XXS, IQ2_XS or IQ2_S.
bool iq_planes_fits(const NativeFmt& f);
/// Bytes of 256 values as planes (masks, scales, d); 0 for a type that has none.
constexpr size_t iq_plane_block(int type) {
    return type == GGML_TYPE_IQ1_S ? 64 + 8 + 2 : type == GGML_TYPE_IQ2_XXS ? 96 + 4 + 2
           : type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ? 96 + 8 + 2 : 0;
}
/// One expert as planes: the gate rows, the up rows at `up_off`, the down rows at `down_off`.
struct IqPlanesLayout {
    size_t gu_row = 0, up_off = 0, down_off = 0, down_row = 0, bytes = 0;
};
IqPlanesLayout iq_planes_layout(const NativeFmt& f);

/// As native_gu_rows and native_down_rows, from the planes.  `fill`: rows [r0, r1) are first written to the planes from
/// the i-quant blob, so an expert whose rows were all computed once with `fill` is ready.
void iq_planes_gu_rows(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* act, int nt,
                       float* const* ff, int r0, int r1);
void iq_planes_down_rows(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* hq, int nt,
                         float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
