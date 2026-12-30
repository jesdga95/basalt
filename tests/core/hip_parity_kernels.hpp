#pragma once

namespace {
constexpr char parity_source[] = R"hip(
__device__ float reduce_block(float v) {
    __shared__ float sums[128];
    const unsigned lane = threadIdx.x;
    sums[lane] = v;
    for (unsigned step = 64; step; step >>= 1) {
        __syncthreads();
        if (lane < step) sums[lane] += sums[lane + step];
    }
    __syncthreads();
    return sums[0];
}

extern "C" __global__ void reduce_rows(const float* x, const float* gamma, float* y, unsigned width, unsigned rms) {
    const unsigned row = blockIdx.x, base = row * width;
    float sum = 0;
    for (unsigned j = threadIdx.x; j < width; j += 128) {
        const float v = x[base + j];
        sum += rms ? v * v : v;
    }
    sum = reduce_block(sum);
    if (rms) {
        const float scale = 1.f / sqrtf(sum / width + 1e-5f);
        for (unsigned j = threadIdx.x; j < width; j += 128)
            y[base + j] = x[base + j] * gamma[j] * scale;
    } else if (threadIdx.x == 0) {
        y[row] = sum;
    }
}

extern "C" __global__ void activate(const float* x, const float* gate, float* y, unsigned width, unsigned gated) {
    const unsigned base = blockIdx.x * width;
    for (unsigned j = threadIdx.x; j < width; j += 128) {
        const unsigned i = base + j;
        y[i] = x[i] / (1.f + expf(-x[i])) * (gated ? gate[i] : 1.f);
    }
}

extern "C" __global__ void rope(const float* x, const float* angle, float* y, unsigned width) {
    const unsigned base = blockIdx.x * width;
    for (unsigned j = threadIdx.x; j < width / 2; j += 128) {
        const float c = angle[base + 2 * j], s = angle[base + 2 * j + 1];
        const unsigned a = base + j, b = a + width / 2;
        y[a] = x[a] * c - x[b] * s;
        y[b] = x[b] * c + x[a] * s;
    }
}

extern "C" __global__ void matmul(const float* x, const float* w, float* y, unsigned cols, unsigned inner) {
    const unsigned row = blockIdx.x / cols, col = blockIdx.x % cols;
    float sum = 0;
    for (unsigned j = threadIdx.x; j < inner; j += 128)
        sum = fmaf(x[row * inner + j], w[col * inner + j], sum);
    sum = reduce_block(sum);
    if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

// PAIR1 coefficients include half subnormals. Preserve them independently of device flush modes.
__device__ float unpack(unsigned short h) {
    if (h & 0x7c00u) return float(__builtin_bit_cast(_Float16, h));
    return float(h & 1023u) * ((h & 0x8000u) ? -0x1p-24f : 0x1p-24f);
}

__device__ float coefficient(unsigned bits) {
    const float scaled = (unpack(bits) + unpack(bits >> 16)) * 4096.f;
    // Nonzero sums are multiples of 2^-12 after scaling. Round the mantissa to nearest even.
    const unsigned u = __builtin_bit_cast(unsigned, scaled);
    return __builtin_bit_cast(float, (u + 4095u + ((u >> 13) & 1u)) & 0xffffe000u);
}

struct PairLayout {
    unsigned inner, n, window, mult, rot, mask0, mask1;
};

__device__ void pair_values(const unsigned* packed, PairLayout p, unsigned col, unsigned k, float& a, float& b) {
    const unsigned tile = (col / 32 * (p.inner / 16) + k / 16) * 2 + (col / 16) % 2;
    const unsigned* words = packed + tile * (p.n / 2);
    const unsigned pair = (col % 8) * 16 + (k & 6) * 2 + ((col & 8) >> 2) + ((k & 8) >> 3);
    const unsigned end = (pair + 1) * p.n / 8;
    const unsigned hi = (end - 1) / 32, shift = 32 * (hi + 1) - end;
    unsigned code = words[hi] >> shift;
    if (shift + p.window > 32) code |= words[hi ? hi - 1 : p.n / 2 - 1] << (32 - shift);
    const unsigned product = (code & ((1u << p.window) - 1)) * p.mult;
    const unsigned rotated = (product << p.rot) | (product >> (32 - p.rot));
    a = coefficient(product & p.mask0);
    b = coefficient(rotated & p.mask1);
}

extern "C" __global__ void decode_pairs(const unsigned* packed, float* y, PairLayout p) {
    const unsigned i = (blockIdx.x * 128 + threadIdx.x) * 2;
    pair_values(packed, p, i / p.inner, i % p.inner, y[i], y[i + 1]);
}

extern "C" __global__ void project_pairs(const float* x, const unsigned* packed, float* y,
                                          unsigned cols, PairLayout p) {
    const unsigned row = blockIdx.x / cols, col = blockIdx.x % cols;
    float sum = 0;
    for (unsigned k = threadIdx.x * 2; k < p.inner; k += 256) {
        float a, b;
        pair_values(packed, p, col, k, a, b);
        sum = fmaf(a, x[row * p.inner + k], sum);
        sum = fmaf(b, x[row * p.inner + k + 1], sum);
    }
    sum = reduce_block(sum);
    if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

extern "C" __global__ void hadamard(const void* x, const unsigned short* scales, float* y,
                                     unsigned width, unsigned output_stage, unsigned bf16) {
    __shared__ float block[128];
    const unsigned lane = threadIdx.x, i = blockIdx.x * 128 + lane;
    const float scale = unpack(scales[i % width]);
    float v = bf16 ? __builtin_bit_cast(float, unsigned(static_cast<const unsigned short*>(x)[i]) << 16)
                   : static_cast<const float*>(x)[i];
    if (!output_stage) v *= scale;
    for (unsigned step = 1; step < 128; step *= 2) {
        block[lane] = v;
        __syncthreads();
        const float other = block[lane ^ step];
        __syncthreads();
        v = (lane & step) ? other - v : v + other;
    }
    v *= 1.f / sqrtf(128.f);
    y[i] = output_stage ? v * scale : v;
}
)hip";
}  // namespace
