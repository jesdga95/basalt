// tests/kernels/engram_mxfp8_parity.cpp - the device MXFP8 (ggml type 43) Engram row expander against the artifact's
// CPU dequantizer (engram_row_f32(43, 256, ...)), bitwise: random rows (fixed seed) plus rows of hand-built edge
// scales (E8M0 0, 1, 126, 127, 128, 254, 255) and edge E4M3 codes (0x00, 0x01, 0x07, 0x08, 0x38, 0x7E, 0x7F, 0x80, 0x81,
// 0xC0, 0xFF), and a row sweeping every byte code. GPU, synthetic, no model.
#include "basalt/kernels/engram_kernels.hpp"
#include "models/deepseek41/engram_rows.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        std::printf("engram_mxfp8_parity: no CUDA device\n");
        return 1;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::printf("engram_mxfp8_parity: cudaSetDevice failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const bool sup43 = basalt::kernels::engram_mxfp8_supported(43);
    const bool sup20 = basalt::kernels::engram_mxfp8_supported(20);
    if (!sup43 || sup20) {
        std::printf("engram_mxfp8_parity: engram_mxfp8_supported(43)=%d (want 1), (20)=%d (want 0)\n", (int) sup43,
                    (int) sup20);
        return 1;
    }

    constexpr int kRowValues = 256, kBlockValues = 32, kBlockBytes = 33, kRowBytes = 264;
    constexpr int kBlocksPerRow = kRowValues / kBlockValues;

    std::vector<std::vector<uint8_t>> rows;
    // random rows (fixed seed)
    {
        std::mt19937 rng(43);
        for (int r = 0; r < 64; ++r) {
            std::vector<uint8_t> row(kRowBytes);
            for (auto& x : row) x = (uint8_t) rng();
            rows.push_back(std::move(row));
        }
    }
    // hand-built edge rows: one per edge scale (all 8 blocks), the edge E4M3 codes cycled through the block
    {
        const uint8_t scales[] = {0, 1, 126, 127, 128, 254, 255};
        const uint8_t codes[] = {0x00, 0x01, 0x07, 0x08, 0x38, 0x7E, 0x7F, 0x80, 0x81, 0xC0, 0xFF};
        for (uint8_t sc : scales) {
            std::vector<uint8_t> row(kRowBytes);
            for (int b = 0; b < kBlocksPerRow; ++b) {
                uint8_t* blk = row.data() + b * kBlockBytes;
                blk[0] = sc;
                for (int j = 0; j < kBlockValues; ++j) blk[1 + j] = codes[(b * kBlockValues + j) % (int) sizeof(codes)];
            }
            rows.push_back(std::move(row));
        }
        // mixed scales within one row, edge codes in every block
        std::vector<uint8_t> row(kRowBytes);
        for (int b = 0; b < kBlocksPerRow; ++b) {
            uint8_t* blk = row.data() + b * kBlockBytes;
            blk[0] = scales[b % 7];
            for (int j = 0; j < kBlockValues; ++j) blk[1 + j] = codes[(j + b) % (int) sizeof(codes)];
        }
        rows.push_back(std::move(row));
        // every byte code swept as an E4M3 code (scale 127 = 1.0), 8 blocks of 32 = all 256 byte values
        std::vector<uint8_t> sweep(kRowBytes);
        for (int b = 0; b < kBlocksPerRow; ++b) {
            uint8_t* blk = sweep.data() + b * kBlockBytes;
            blk[0] = 127;
            for (int j = 0; j < kBlockValues; ++j) blk[1 + j] = (uint8_t) (b * kBlockValues + j);
        }
        rows.push_back(std::move(sweep));
        // every byte code swept as an E4M3 code under scale 0 and scale 255
        for (uint8_t sc : {(uint8_t) 0, (uint8_t) 255}) {
            std::vector<uint8_t> sw(kRowBytes);
            for (int b = 0; b < kBlocksPerRow; ++b) {
                uint8_t* blk = sw.data() + b * kBlockBytes;
                blk[0] = sc;
                for (int j = 0; j < kBlockValues; ++j) blk[1 + j] = (uint8_t) (b * kBlockValues + j);
            }
            rows.push_back(std::move(sw));
        }
    }

    const int64_t n_rows = (int64_t) rows.size();
    std::vector<uint8_t> raw((size_t) n_rows * kRowBytes);
    for (int64_t r = 0; r < n_rows; ++r) std::memcpy(raw.data() + (size_t) r * kRowBytes, rows[(size_t) r].data(), kRowBytes);

    uint8_t* d_raw = nullptr;
    float* d_out = nullptr;
    if (cudaMalloc(&d_raw, raw.size()) != cudaSuccess || cudaMalloc(&d_out, (size_t) n_rows * kRowValues * 4) != cudaSuccess) {
        std::printf("engram_mxfp8_parity: cudaMalloc failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    if (cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("engram_mxfp8_parity: cudaMemcpy H2D failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("engram_mxfp8_parity: cudaStreamCreate failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    basalt::kernels::engram_mxfp8_dequant_f32(d_raw, n_rows, d_out, stream);
    const cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        std::printf("engram_mxfp8_parity: kernel failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    std::vector<float> got((size_t) n_rows * kRowValues);
    if (cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("engram_mxfp8_parity: cudaMemcpy D2H failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    int64_t values = 0, bit_mismatch = 0, value_mismatch = 0;
    std::vector<float> ref(kRowValues);
    for (int64_t r = 0; r < n_rows; ++r) {
        basalt::models::deepseek41::engram_row_f32(43, kRowValues, raw.data() + (size_t) r * kRowBytes, ref.data());
        for (int v = 0; v < kRowValues; ++v) {
            const float g = got[(size_t) r * kRowValues + v];
            const float e = ref[(size_t) v];
            uint32_t gb = 0, eb = 0;
            std::memcpy(&gb, &g, 4);
            std::memcpy(&eb, &e, 4);
            ++values;
            if (gb != eb) {
                if (bit_mismatch < 8)
                    std::printf("row %lld value %d: got 0x%08x (%.9g) want 0x%08x (%.9g)\n", (long long) r, v, gb, g, eb, e);
                ++bit_mismatch;
                if (g != e) ++value_mismatch;
            }
        }
    }
    std::printf("engram_mxfp8_parity: %lld rows, %lld values, %lld bit mismatches (%lld value mismatches): %s\n",
                (long long) n_rows, (long long) values, (long long) bit_mismatch, (long long) value_mismatch,
                bit_mismatch == 0 ? "OK" : "FAILED");
    cudaFree(d_raw);
    cudaFree(d_out);
    cudaStreamDestroy(stream);
    return bit_mismatch == 0 ? 0 : 1;
}
