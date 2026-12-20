// src/models/qwen35/fold.cpp - the prism Hadamard fold's load path (see fold.hpp): the sign vector and the folded
// token embedding's unfold, both read from the pack at load.
#include "models/qwen35/fold.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/hadamard_fold.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>
#include <vector>

namespace basalt::models::qwen35 {

// The prism Hadamard fold's sign vector: the pack's raw meta holds 28672 int8 ±1 values (the core Json parser keeps
// only the first 64 array items, so the raw text is scanned).  Returns true when the pack has no fold (not an error).
bool hadamard_signs(const std::string& path, dense::HadamardFold& fold, std::string& err) {
    core::ModelFile mf;
    if (!mf.open(path, err)) return false;
    std::vector<uint8_t> raw;
    if (!mf.read("meta", raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    const std::string key = "\"prism.hadamard.sign_values\":[";
    const size_t pos = text.find(key);
    if (pos == std::string::npos) return true;   // no fold in this pack
    size_t p = pos + key.size();
    std::vector<int8_t> signs;
    signs.reserve(28672);
    while (p < text.size() && text[p] != ']') {
        while (p < text.size() && (text[p] == ' ' || text[p] == ',')) ++p;
        if (p < text.size() && text[p] == ']') break;
        int v = 0;
        bool neg = false;
        if (p < text.size() && text[p] == '-') { neg = true; ++p; }
        while (p < text.size() && text[p] >= '0' && text[p] <= '9') { v = v * 10 + (text[p] - '0'); ++p; }
        signs.push_back(neg ? (int8_t) (-v) : (int8_t) v);
    }
    if (signs.empty()) { err = "prism.hadamard.sign_values is empty"; return false; }
    void* dev = nullptr;
    if (cudaMalloc(&dev, signs.size()) != cudaSuccess) { err = "cudaMalloc for Hadamard signs failed"; return false; }
    if (cudaMemcpy(dev, signs.data(), signs.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev);
        err = "cudaMemcpy for Hadamard signs failed";
        return false;
    }
    fold.present = true;
    fold.sign = (const int8_t*) dev;
    return true;
}

// The prism pack's folded token embedding: every vocab row of H values is a Q2_0-encoded Hadamard-folded row (the
// fold D then H, applied at merge time).  Dequantize, inverse-fold (H then D -- the stored rows are the rotated ones,
// the runtime reads them as primal activations), and round to BF16 into the table (`dst`, H * vocab * 2 bytes:
// mapped host memory is written in place, a VRAM table is uploaded chunk by chunk).  The fold runs on the card
// (the validated kernel) through a small fp32 scratch; `sign` is the card's H-entry sign vector.
bool unfold_embedding(const std::string& path, uint64_t off, uint64_t raw_bytes, const int8_t* sign, int H, int blk,
                      int64_t vocab, void* dst, bool dst_host, std::string& err) {
    constexpr int64_t kRows = 2048;
    const size_t chunk = (size_t) std::min<int64_t>(kRows, vocab);
    std::vector<uint8_t> raw((size_t) raw_bytes);
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = "qwen35: cannot open the pack for the token embedding";
            return false;
        }
        f.seekg((std::streamoff) off);
        if (!f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) raw_bytes)) {
            err = "qwen35: cannot read the token embedding's payload";
            return false;
        }
    }
    void* dev = nullptr;
    uint16_t* up = nullptr;
    if (cudaMalloc(&dev, chunk * (size_t) H * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qwen35: no VRAM for the embedding's unfold scratch";
        return false;
    }
    if (!dst_host && cudaMallocHost(reinterpret_cast<void**>(&up), chunk * (size_t) H * 2) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(dev);
        err = "qwen35: cannot pin the embedding's upload chunks";
        return false;
    }
    std::vector<float> rows(chunk * (size_t) H);
    const int64_t n_blk = H / 64;
    bool ok = true;
    for (int64_t r0 = 0; r0 < vocab && ok; r0 += (int64_t) chunk) {
        const size_t n = (size_t) std::min<int64_t>(chunk, vocab - r0);
        const uint8_t* src = raw.data() + (size_t) r0 * (size_t) n_blk * 18;
        for (size_t t = 0; t < n; ++t)
            for (int64_t b = 0; b < n_blk; ++b)
                dequantize_q2_0(src + (size_t) (t * n_blk + b) * 18, rows.data() + t * (size_t) H + (size_t) b * 64);
        if (cudaMemcpy(dev, rows.data(), n * (size_t) H * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
        } else {
            kernels::hadamard_fold(static_cast<const float*>(dev), sign, H, blk, (int) n, true, static_cast<float*>(dev),
                                   nullptr);
            ok = cudaMemcpy(rows.data(), dev, n * (size_t) H * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        if (!ok) {
            err = "qwen35: the embedding's unfold failed on the card";
            break;
        }
        if (dst_host) {
            uint16_t* d = static_cast<uint16_t*>(dst) + (size_t) r0 * (size_t) H;
            for (size_t i = 0; i < n * (size_t) H; ++i) d[i] = embd_bf16(rows[i]);
        } else {
            for (size_t i = 0; i < n * (size_t) H; ++i) up[i] = embd_bf16(rows[i]);
            if (cudaMemcpyAsync(static_cast<uint8_t*>(dst) + (size_t) r0 * (size_t) H * 2, up, n * (size_t) H * 2,
                                cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
                ok = false;
                err = "qwen35: the embedding's upload failed";
                break;
            }
        }
    }
    if (ok && !dst_host) ok = cudaDeviceSynchronize() == cudaSuccess;
    cudaFree(dev);
    if (up) cudaFreeHost(up);
    if (!ok) return false;
    basalt::log::info("basalt qwen35", "token embedding unfolded: %lld rows dequantized, inverse-folded, rounded to BF16",
                      (long long) vocab);
    return true;
}

}  // namespace basalt::models::qwen35
