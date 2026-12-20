// src/kernels/cuda/window_gemm_q2_0.cu - the decode window products against Q2_0 (ternary PTQ1_0) matrices.
// Q2_0: 64 elements per 18-byte block (fp16 scale + 16 code bytes), codes {0,1,2,3} -> {-1,0,+1,+2}.
// Dequantizes in-register and runs mma m16n8k16 against bf16 activations.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {

// Q2_0 block geometry: 64 elements, 18 bytes (2 bytes fp16 scale + 16 bytes codes)
constexpr int Q2_0_BLOCK_ELEMS = 64;
constexpr int Q2_0_BLOCK_BYTES = 18;

// Dequantize one Q2_0 block: read fp16 scale, unpack 64 codes (4 codes/byte, LSB-first, 2 bits each),
// map codes {0,1,2,3} -> {-1,0,+1,+2}, multiply by scale.
__device__ __forceinline__ void dequant_q2_0_block(const uint8_t* block, __nv_bfloat16* out) {
    // Read fp16 scale (first 2 bytes)
    const uint16_t h = (uint16_t)(block[0] | (block[1] << 8));
    const float d = __half2float(*reinterpret_cast<const __half*>(&h));
    
    // Unpack 64 codes from 16 bytes (4 codes/byte, LSB-first, 2 bits each)
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 64; ++j) {
        const int byte_index = j / 4;
        const int bit_offset = (j % 4) * 2;
        const int code = (qs[byte_index] >> bit_offset) & 0x03;
        // Map {0,1,2,3} -> {-1,0,+1,+2}
        const float val = (float)(code - 1) * d;
        out[j] = __float2bfloat16_rn(val);
    }
}

// Kernel instantiation for Q2_0 format
// Q2_0 uses the same kernel template as Q8/BF16, with dequant logic added in window_gemm.cuh

const Kernel& q2_0(int nt) {
    constexpr int Q = (int) Format::Q2_0;
    static const Kernel k1 = make_kernel<Q, 64, 1, 512, 4, 1, 1>(), 
                        k2 = make_kernel<Q, 64, 1, 512, 4, 2, 1>(),
                        k4 = make_kernel<Q, 64, 1, 512, 4, 4, 1, 2>(), 
                        k8 = make_kernel<Q, 64, 1, 512, 4, 8, 1, 2>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail