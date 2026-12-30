#pragma once

namespace basalt::models::qwen4exp {

// HIPRTC source for the same one-token projections and recurrence as the Vulkan fixture.
// Compile with -ffp-contract=off. Only explicit FMA operations are fused.
inline constexpr char matched_hip[] = R"hip(
__device__ float inverse_scale(float peak) {
    // The normalized numerator is 127 << (40 or 41), with 32 low zero bits.
    // Recover the exact signed remainder to correct the FP32 division estimate.
    unsigned bits = __builtin_bit_cast(unsigned, peak);
    unsigned divisor = (bits & 0x7fffffu) | 0x800000u;
    bool extra = divisor > 0xfe0000u;
    int exponent = 6 - (int(bits >> 23) - 127) - int(extra);
    unsigned q = unsigned((extra ? 279275953455104.f : 139637976727552.f) / float(divisor));
    int residual = int(0u - q * divisor);
    unsigned r = unsigned(residual < 0 ? -residual : residual) * 2u;
    int correction = int(r > divisor) + int(r > 3u * divisor)
                   + int(r > 5u * divisor) + int(r > 7u * divisor);
    q = unsigned(int(q) + (residual < 0 ? -correction : correction));
    return __builtin_bit_cast(float, (unsigned(exponent + 126) << 23) + q);
}

__device__ float activation_scale(float peak) {
    // Round the quotient to FP32 before converting to half.
    unsigned bits = __builtin_bit_cast(unsigned, peak);
    if (bits < 0x36000000u) return 0.f;
    unsigned mantissa = (bits & 0x7fffffu) | 0x800000u;
    unsigned shift = mantissa < 0xfe0000u ? 7u : 6u;
    unsigned q = ((mantissa << shift) + 63u) / 127u;
    float rounded = __builtin_bit_cast(float, (((bits >> 23) - shift - 1u) << 23) + q);
    return float(_Float16(rounded));
}

template<bool tiled>
__device__ __forceinline__ void project_q8(const float* input, const unsigned* weights, float* output,
                              unsigned cols, unsigned inner, unsigned tile) {
    __shared__ unsigned codes[512];
    __shared__ float scales[64], sums[64];
    unsigned lane = threadIdx.x;
    unsigned channel = tile * 8 + lane / 8;
    unsigned group = lane % 8;
    unsigned blocks = inner / 32;
    float sum = 0.f;
    for (unsigned start = 0; start < blocks; start += 64) {
        unsigned count = tiled || blocks - start >= 64 ? 64 : blocks - start;
        if (!tiled && lane < count) {
            const float* x = input + (start + lane) * 32;
            float peak = 0.f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) peak = __builtin_fmaxf(peak, __builtin_fabsf(x[j]));
            float scale = activation_scale(peak);
            float inv = scale == 0.f ? 0.f : inverse_scale(peak);
            scales[lane] = scale;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned packed = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int code = int(__builtin_nearbyintf(x[4 * j + i] * inv));
                    packed |= (unsigned(code) & 255u) << (8 * i);
                }
                codes[j * 64 + lane] = packed;
            }
        }
        if (!tiled) __syncthreads();
        if (channel < cols) {
            #pragma unroll 8
            for (unsigned k = 0; k < count; ++k) {
                unsigned short bits;
                unsigned w;
                if (tiled) {
                    unsigned base = tile * blocks * 68;
                    unsigned scales2 = weights[base + blocks * 64 + (start + k) * 4 + lane / 16];
                    bits = scales2 >> ((channel & 1u) * 16);
                    w = weights[base + (start + k) * 64 + lane];
                } else {
                    unsigned base = (channel * blocks + start + k) * 17;
                    bits = weights[base / 2] >> ((base & 1u) * 16);
                    unsigned offset = (base + 1) / 2 + group;
                    w = weights[offset];
                    if ((base & 1u) == 0u) w = (w >> 16) | (weights[offset + 1] << 16);
                }
                float d = float(__builtin_bit_cast(_Float16, bits));
                unsigned a;
                float scale;
                if (tiled) {
                    const auto* packed = reinterpret_cast<const unsigned*>(input);
                    a = packed[(start + k) * 8 + group];
                    unsigned short half_bits = packed[blocks * 8 + start + k];
                    scale = float(__builtin_bit_cast(_Float16, half_bits));
                } else {
                    a = codes[group * 64 + k];
                    scale = scales[k];
                }
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__)
                int dot = __builtin_amdgcn_sdot4(int(a), int(w), 0, false);
#else
                int dot = 0;
                #pragma unroll
                for (int i = 0; i < 32; i += 8)
                    dot += static_cast<signed char>(a >> i) * static_cast<signed char>(w >> i);
#endif
                sum = __builtin_fmaf(float(dot), scale * d, sum);
            }
        }
        if (!tiled) __syncthreads();
    }
    sums[lane] = sum;
    for (unsigned step = 4; step; step >>= 1) {
        __syncthreads();
        if (group < step) sums[lane] += sums[lane + step];
    }
    if (!group && channel < cols) output[channel] = sums[lane];
}

extern "C" __global__ void q8(const float* x, const unsigned* w, float* y, unsigned cols, unsigned inner) {
    project_q8<false>(x, w, y, cols, inner, blockIdx.x);
}

extern "C" __global__ void q8_tiles(const float* x, const unsigned* w, float* y, unsigned cols, unsigned inner) {
    project_q8<true>(x, w, y, cols, inner, blockIdx.x);
}

extern "C" __global__ void q8_prompt(const unsigned* x, const unsigned* w, float* y, unsigned cols, unsigned inner) {
    const unsigned tiles = cols / 8;
    const unsigned row = blockIdx.x / tiles;
    const auto* input = x + row * (inner / 32) * 9;
    project_q8<true>(reinterpret_cast<const float*>(input), w, y + row * cols, cols, inner, blockIdx.x % tiles);
}

template<bool update, bool save = false>
__device__ float project(float* column, const float* k, const float* q, float decay, float delta,
                         float* checkpoint = nullptr) {
    // Keep 32 partial sums and the same reduction order as matched::dot1.
    float sums[32] = {};
    #pragma unroll 1
    for (int start = 0; start < 128; start += 32) {
        #pragma unroll
        for (int lane = 0; lane < 32; ++lane) {
            int i = start + lane;
            float s = column[i * 4096] * decay;
            if (update) {
                s = __builtin_fmaf(k[i], delta, s);
                column[i * 4096] = s;
                if constexpr (save) checkpoint[i * 4096] = s;
            }
            sums[lane] = __builtin_fmaf(s, update ? q[i] : k[i], sums[lane]);
        }
    }
    #pragma unroll
    for (int step = 16; step >= 4; step >>= 1) {
        #pragma unroll
        for (int i = 0; i < step; ++i) sums[i] += sums[i + step];
    }
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

template<bool save>
__device__ void gdn_step(const float* x, const float* gates, float* state, float* checkpoint,
                         float* q, float* k) {
    unsigned h = blockIdx.x, j = threadIdx.x;
    unsigned i = (h % 16) * 128 + j;
    q[j] = x[i];
    k[j] = x[2048 + i];
    __syncthreads();
    unsigned col = h * 128 + j;
    float decay = gates[32 + h];
    float predicted = project<false>(state + col, k, q, decay, 0.f);
    float delta = (x[4096 + col] - predicted) * gates[h];
    float value = project<true, save>(state + col, k, q, decay, delta, save ? checkpoint + col : nullptr);
    state[524288 + col] = value * 0.0883883461356163f;
}

extern "C" __global__ void gdn(const float* x, const float* gates, float* state) {
    __shared__ float q[128], k[128];
    gdn_step<false>(x, gates, state, nullptr, q, k);
}

extern "C" __global__ void gdn_checkpoint(const float* x, const float* gates, float* state, float* checkpoint) {
    __shared__ float q[128], k[128];
    gdn_step<true>(x, gates, state, checkpoint, q, k);
}
)hip";

}  // namespace basalt::models::qwen4exp
