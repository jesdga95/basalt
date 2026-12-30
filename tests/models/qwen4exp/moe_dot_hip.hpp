#pragma once

namespace basalt::models::qwen4exp {

// Match the AVX2 lane grouping and explicit FMAs in ggml_cpu_dots.c.
// See ResidentBatch for the batched activation and weight offset layout.
inline constexpr char moe_dot_hip[] = R"hip(
__device__ float moe_half(const unsigned char* p) {
    unsigned short bits = p[0] | (p[1] << 8);
    return float(__builtin_bit_cast(_Float16, bits));
}

extern "C" __global__ void moe_dot(const unsigned* activation, const unsigned* weight,
                                    float* output, unsigned width, unsigned rows, unsigned type) {
#ifdef RESIDENT
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    int lane = threadIdx.x % 8;
#else
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
#endif
    if (row >= rows) return;
#ifdef RESIDENT
    unsigned slot = row / (width == 512 ? 2048 : 512);
    type=activation[16 + (width == 512 ? 0 : slot % 2)];
    weight+=activation[slot];
#endif
    constexpr unsigned iq3_s = 21, iq4_xs = 23, q4_k = 12;
    constexpr int levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const unsigned bytes = type == iq3_s ? 110 : type == iq4_xs ? 136 : 144;
    const unsigned blocks = width / 256;
#ifdef RESIDENT
    const unsigned* grid = activation + 1200;
    float acc = 0, mins[4] = {};
#else
    const unsigned* grid = activation + blocks * 73;
    float acc[8] = {}, mins[4] = {};
#endif
    for (unsigned b = 0; b < blocks; ++b) {
#ifdef RESIDENT
        const unsigned char* w = reinterpret_cast<const unsigned char*>(weight) + ((row % (width == 512 ? 2048 : 512)) * blocks + b) * bytes;
        const unsigned* a = activation + 32 + (width == 512 ? slot * 146 : 0) + b * 73;
#else
        const unsigned char* w = reinterpret_cast<const unsigned char*>(weight) + (row * blocks + b) * bytes;
        const unsigned* a = activation + b * 73;
#endif
        const float d = __builtin_bit_cast(float, a[0]);
        const signed char* q = reinterpret_cast<const signed char*>(a + 1);
#ifdef RESIDENT
        int dots = 0;
#else
        int dots[8] = {};
#endif
        int minimum = 0;
        for (int g = 0; g < 8; ++g) {
            const int shift = (g & 1) * 4;
            int scale;
            if (type == iq3_s) {
                scale = 1 + 2 * ((w[106 + g / 2] >> shift) & 15);
            } else if (type == iq4_xs) {
                const int hi = (w[2 + g / 4] >> (2 * (g & 3))) & 3;
                scale = ((w[4 + g / 2] >> shift) & 15) + 16 * hi - 32;
            } else {
                scale = g < 4 ? w[4 + g] & 63 : (w[8 + g] & 15) | ((w[g] >> 6) << 4);
                const int m = g < 4 ? w[8 + g] & 63 : (w[8 + g] >> 4) | ((w[4 + g] >> 6) << 4);
                const unsigned sums = a[65 + g];
                minimum += m * (short(sums) + short(sums >> 16));
                if (g & 1) {
                    mins[g / 2] = __builtin_fmaf(-d * moe_half(w + 2), float(minimum), mins[g / 2]);
                    minimum = 0;
                }
            }
#ifdef RESIDENT
            {
#else
            for (int lane = 0; lane < 8; ++lane) {
#endif
                unsigned code = 0;
                if (type == iq3_s) {
                    const unsigned index = w[2 + g * 8 + lane] | (((w[66 + g] >> lane) & 1) << 8);
                    code = grid[index];
                }
                int dot = 0;
                for (int j = 0; j < 4; ++j) {
                    const int i = lane * 4 + j;
                    int x;
                    if (type == iq3_s) {
                        x = (code >> (8 * j)) & 255;
                        if (w[74 + g * 4 + i / 8] & (1 << (i & 7))) x = -x;
                    } else if (type == iq4_xs) {
                        const int packed = w[8 + g * 16 + (i & 15)];
                        x = levels[(packed >> (i < 16 ? 0 : 4)) & 15];
                    } else {
                        x = (w[16 + g / 2 * 32 + i] >> shift) & 15;
                    }
                    // AVX2 signs the activation in eight bits, including -128.
                    const int y = q[g * 32 + i];
                    dot += x < 0 ? -x * static_cast<signed char>(-y) : x * y;
                }
#ifdef RESIDENT
                dots += dot * scale;
#else
                dots[lane] += dot * scale;
#endif
            }
        }
#ifdef RESIDENT
        acc = __builtin_fmaf(d * moe_half(w), float(dots), acc);
#else
        for (int lane = 0; lane < 8; ++lane)
            acc[lane] = __builtin_fmaf(d * moe_half(w), float(dots[lane]), acc[lane]);
#endif
    }
#ifdef RESIDENT
    acc += __shfl_xor(acc, 4);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 1);
    if (lane != 0) return;
    float result = acc;
#else
    for (int i = 0; i < 4; ++i) acc[i] += acc[i + 4];
    float result = (acc[0] + acc[2]) + (acc[1] + acc[3]);
#endif
    if (type == q4_k) result += (mins[0] + mins[2]) + (mins[1] + mins[3]);
    output[row] = result;
}
)hip";

}  // namespace basalt::models::qwen4exp
