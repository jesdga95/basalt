#include "attention_fixture.hpp"
#include "basalt/core/hip.hpp"

#include <chrono>

namespace {
using basalt::core::HipArena;
using basalt::core::HipModule;
using Slice = HipArena::Slice;

constexpr char source[] = R"hip(
using byte = unsigned char;

// One block normalizes a single query or key head, preserving its gate or value.
extern "C" __global__ void prepare(const float* x, const float* angles, float* y, unsigned rows,
                                   unsigned rotate, float eps, float qscale) {
    __shared__ float sum[128];
    unsigned row = blockIdx.x / 34, head = blockIdx.x % 34, lane = threadIdx.x;
    bool query = head < 32;
    unsigned channel = (query ? head : head - 32) * 128 + lane;
    unsigned src = row * 8704 + (query ? 0 : 8192) + channel;
    unsigned dst = (query ? row * 8192 : rows * 8192 + row * 512) + channel;
    unsigned stride = query ? 4096 : 256;
    y[dst + stride] = x[src + stride];
    sum[lane] = x[src] * x[src];
    for (unsigned step = 64; step; step /= 2) {
        __syncthreads();
        if (lane < step) sum[lane] += sum[lane + step];
    }
    __syncthreads();
    float scale = (query ? qscale : 1.f) / sqrtf(sum[0] / 128.f + eps);
    float v = x[src] * scale;
    if (rotate) {
        unsigned pair = row * 128 + 2 * (lane % 64);
        float other = x[src ^ 64u] * scale;
        v = v * angles[pair] + (lane < 64 ? -other : other) * angles[pair + 1];
    }
    y[dst] = v;
}

// A thread owns a complete group, including its scale. Preserve the rounded
// float reciprocal before integer coding to match the host at half-way cases.
extern "C" __global__ void write_kv(const float* kv, byte* cache, unsigned start, unsigned capacity,
                                    unsigned q4, unsigned groups) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    unsigned width = q4 ? 32 : 64;
    unsigned group = i % (256 / width), plane = i / (256 / width);
    unsigned cell = (plane % 2) * capacity + (start + plane / 2) % capacity;
    const float* x = kv + i * width;
    float peak = 0;
    for (unsigned j = 0; j < width; ++j) {
        float a = fabsf(x[j]), b = fabsf(peak);
        if (a > b || (a == b && x[j] > peak)) peak = x[j];
    }
    if (q4) {
        byte* block = cache + cell * 144 + group * 18;
        float d = peak * -0.125f;
        *reinterpret_cast<_Float16*>(block) = (_Float16)d;
        float inv = d == 0 ? 0.f : float(1.0 / double(d));
        for (int j = 0; j < 16; ++j) {
            int lo = int(fmaf(x[j], inv, 8.5f)), hi = int(fmaf(x[j + 16], inv, 8.5f));
            block[j + 2] = (lo > 15 ? 15 : lo) | ((hi > 15 ? 15 : hi) << 4);
        }
    } else {
        byte* block = cache + cell * 272;
        _Float16 d = (_Float16)float(double(fabsf(peak)) / 127.0);
        reinterpret_cast<_Float16*>(block + 256)[group] = d;
        float inv = d == 0 ? 0.f : float(1.0 / double(d));
        for (int j = 0; j < 64; ++j) {
            int q = int(rintf(x[j] * inv));
            block[64 * group + j] = byte(q < -127 ? -127 : q > 127 ? 127 : q);
        }
    }
}

__device__ float read_kv(const byte* cache, unsigned cell, unsigned channel, unsigned q4) {
    if (q4) {
        const byte* block = cache + cell * 144 + (channel / 32) * 18;
        int pair = block[2 + channel % 16];
        int code = (channel & 16) ? pair >> 4 : pair & 15;
        return (code - 8) * float(*reinterpret_cast<const _Float16*>(block));
    }
    const byte* block = cache + cell * 272;
    float scale = reinterpret_cast<const _Float16*>(block + 256)[channel / 64];
    return reinterpret_cast<const signed char*>(block)[channel] * scale;
}

// Each block streams the visible prefix of one query head in 128-token tiles.
extern "C" __global__ void attend(const float* qg, const byte* cache, float* output, unsigned start,
                                  unsigned capacity, unsigned window, unsigned q4) {
    __shared__ float query[128], weight[128], scratch[128];
    unsigned row = blockIdx.x / 32, head = blockIdx.x % 32, lane = threadIdx.x;
    unsigned kv_head = (head / 16) * 128;
    unsigned end = start + row + 1;
    unsigned first = window && end > window ? end - window : 0;
    qg += row * 8192 + head * 128;
    query[lane] = qg[lane];
    __syncthreads();
    float maximum = -__builtin_inff(), numerator = 0, denominator = 0;
    for (unsigned base = first; base < end; base += 128) {
        unsigned count = end - base < 128 ? end - base : 128;
        float score = -__builtin_inff();
        if (lane < count) {
            unsigned cell = (base + lane) % capacity;
            score = 0;
            for (unsigned d = 0; d < 128; ++d)
                score = fmaf(query[d], read_kv(cache, cell, kv_head + d, q4), score);
        }
        scratch[lane] = score;
        for (unsigned step = 64; step; step /= 2) {
            __syncthreads();
            if (lane < step) scratch[lane] = fmaxf(scratch[lane], scratch[lane + step]);
        }
        __syncthreads();
        float next_max = fmaxf(maximum, scratch[0]);
        float rescale = expf(maximum - next_max);
        maximum = next_max;
        weight[lane] = expf(score - maximum);
        __syncthreads();
        float partial = 0, mass = 0;
        unsigned cell = base % capacity;
        for (unsigned j = 0; j < count; ++j) {
            float value = read_kv(cache, capacity + cell, kv_head + lane, q4);
            partial = fmaf(weight[j], value, partial);
            mass += weight[j];
            if (++cell == capacity) cell = 0;
        }
        numerator = fmaf(numerator, rescale, partial);
        denominator = fmaf(denominator, rescale, mass);
        __syncthreads();
    }
    float gate = 1.f / (1.f + expf(-qg[4096 + lane]));
    output[blockIdx.x * 128 + lane] = (numerator / denominator) * gate;
}
)hip";

struct HipAttention {
    enum class Format { Int8, Q4_0 };
    static constexpr uint32_t cell_bytes(Format f) {
        using namespace basalt::models::museglimmer;
        return f == Format::Q4_0 ? muse_fixture::K / 32 * 18 : kv_cell_bytes(KvType::I8, 2, kHeadDim);
    }

    HipModule& module;
    HipArena& arena;
    void* cache;
    uint32_t capacity, window, q4;
    uint32_t pos = 0;

    uint32_t position() const { return pos; }
    void reset() { pos = 0; }

    void validate_append(uint32_t rows) const {
        if (!rows || rows > 65535 || rows > UINT32_MAX - 128 - pos ||
            (window ? rows > capacity - window + 1 : rows > capacity - pos))
            throw std::out_of_range("attention chunk exceeds cache or context");
    }

    void* pointer(Slice s, uint32_t rows, uint32_t width) const {
        auto region = arena.slice(s, 0, uint64_t(rows) * width * sizeof(float));
        return arena.storage().pointer(region.offset());
    }

    double launch(const char* kernel, uint32_t blocks, void** args) const {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        module.launch(kernel, blocks, 128, args);
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }

    double append(Slice kv, uint32_t rows) {
        validate_append(rows);
        auto src = pointer(kv, rows, 2 * muse_fixture::K);
        uint32_t groups = rows * (q4 ? 16 : 8);
        void* args[]{&src, &cache, &pos, &capacity, &q4, &groups};
        const auto us = launch("write_kv", (groups + 127) / 128, args);
        pos += rows;
        return us;
    }

    double attend(Slice qg, Slice output, uint32_t rows) {
        if (!rows || rows > pos || (window && rows > capacity - window + 1))
            throw std::out_of_range("attention prefix unavailable");
        auto src = pointer(qg, rows, 2 * muse_fixture::Q);
        auto dst = pointer(output, rows, muse_fixture::Q);
        uint32_t start = pos - rows;
        void* args[]{&src, &cache, &dst, &start, &capacity, &window, &q4};
        return launch("attend", rows * 32, args);
    }

    void forward(Slice input, Slice angles, Slice scratch, Slice output, uint32_t rows, float eps, float scale) {
        validate_append(rows);
        using namespace muse_fixture;
        auto src = pointer(input, rows, R), cs = pointer(angles, rows, D), dst = pointer(scratch, rows, R);
        uint32_t rotate = window != 0;
        scale /= std::sqrt(float(D));
        void* args[]{&src, &cs, &dst, &rows, &rotate, &eps, &scale};
        module.launch("prepare", rows * 34, 128, args);
        const auto qbytes = uint64_t(rows) * 2 * Q * sizeof(float);
        append(arena.slice(scratch, qbytes, uint64_t(rows) * 2 * K * sizeof(float)), rows);
        try {
            attend(arena.slice(scratch, 0, qbytes), output, rows);
        } catch (...) {
            pos -= rows;
            throw;
        }
    }
};

struct HipFixture {
    using Attention = HipAttention;
    HipModule& module;
    static constexpr uint64_t alignment = 256;

    HipArena arena(uint64_t bytes) const { return HipArena(bytes); }
    Attention layer(HipArena& arena, Slice cache, uint32_t capacity, uint32_t window, Attention::Format format) const {
        if (!capacity || window > capacity) throw std::invalid_argument("invalid KV cache size");
        auto region = arena.slice(cache, 0, 2ull * capacity * Attention::cell_bytes(format));
        return {module, arena, arena.storage().pointer(region.offset()), capacity, window, format == Attention::Format::Q4_0};
    }
};
}  // namespace

void hip_attention() {
    const auto device = basalt::core::HipDevice::current();
    if (device.max_threads < 128 || device.shared_bytes < 3 * 128 * sizeof(float))
        throw std::runtime_error("insufficient HIP resources for attention");
    HipModule module(source);
    muse_fixture::run(HipFixture{module});
}
