// tests/core/card_reads_test.cpp - CardReads from a file (Windows): batches of every size land on the card byte for byte, also those
// larger than the window, and also after the window was found moved. Linux reads the raw drives by a map and skips (77).
#include "basalt/core/card_reads.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/region_reads.hpp"
#include "core/card_reads_internal.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace core = basalt::core;
namespace platform = basalt::platform;

namespace {
constexpr uint64_t kRegion = 160ull << 20, kFile = 256ull << 20;

// One batch into the region, checked on the card behind order().
bool batch(core::CardReads& reads, const std::vector<uint8_t>& file, std::mt19937_64& rng, int n, uint64_t most, cudaStream_t stream) {
    std::vector<core::CardReads::Blob> blobs;
    uint64_t at = 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t bytes = (1 + rng() % (most / 512)) * 512, skip = rng() % 8 * 512;
        blobs.push_back({rng() % ((kFile - bytes) / 512) * 512, bytes, at + skip});
        at = (at + skip + bytes + 4095) / 4096 * 4096;
    }
    if (at > kRegion) return false;
    reads.start(blobs.data(), n);
    for (int i = 0; i < n; ++i) while (!reads.landed(i) && !reads.failed()) {}
    if (!reads.wait() || !reads.order(stream)) return false;
    std::vector<uint8_t> got(at);
    if (cudaMemcpyAsync(got.data(), reads.data(), at, cudaMemcpyDeviceToHost, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) return false;
    for (const auto& b : blobs)
        if (std::memcmp(got.data() + b.at, file.data() + b.off, b.bytes) != 0) return false;
    return true;
}
}  // namespace

int main() {
    if constexpr (!platform::kRegionReads) { std::printf("SKIP: the direct path of this platform needs a map of the drives\n"); return 77; }
    void* probe = nullptr;
    cudaStream_t stream = nullptr;
    if (cudaMalloc(&probe, 1u << 20) != cudaSuccess || cudaStreamCreate(&stream) != cudaSuccess) { std::printf("SKIP: no GPU\n"); return 77; }
    const std::string path = "card_reads_test.bin";
    std::mt19937_64 rng(11);
    std::vector<uint8_t> file(kFile);
    for (size_t i = 0; i < file.size(); i += 8) { const uint64_t v = rng(); std::memcpy(&file[i], &v, 8); }
    // a piece of the file that ends with the mark: reading it looks like a window that was moved
    constexpr uint64_t marked = 64ull << 20;
    std::memcpy(&file[marked + (1u << 20) - 8], &core::kCardMark, 8);
    std::FILE* f = platform::open_file_utf8(path, "wb");
    const bool written = f && std::fwrite(file.data(), 1, file.size(), f) == file.size();
    if (f) std::fclose(f);
    if (!written) { std::printf("cannot write %s\n", path.c_str()); return 1; }

    int bad = 0;
    std::string err;
    {
        core::CardReads reads;
        if (!reads.open("", path, -1, kRegion, err)) {
            std::remove(path.c_str());
            std::printf("SKIP: %s\n", err.c_str());
            return 77;
        }
        for (int round = 0; round < 60; ++round) bad += !batch(reads, file, rng, 1 + round % 12, 9ull << 20, stream);
        std::printf("card_reads: 60 batches of 1 to 12 blobs, %d wrong\n", bad);
        for (int round = 0; round < 10; ++round) bad += !batch(reads, file, rng, core::CardReads::kMost, 2ull << 20, stream);
        std::printf("card_reads: 10 batches of %d blobs, %d wrong so far\n", core::CardReads::kMost, bad);

        const core::CardReads::Blob b{marked, 3ull << 20, 4096};
        reads.start(&b, 1);
        std::vector<uint8_t> got(b.bytes);
        const bool ok = reads.wait() && reads.order(stream) && cudaMemcpyAsync(got.data(), reads.data() + b.at, b.bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                        cudaStreamSynchronize(stream) == cudaSuccess && std::memcmp(got.data(), file.data() + b.off, b.bytes) == 0;
        bad += !ok;
        std::printf("card_reads: a read that left its mark is made again: %s\n", ok ? "ok" : "FAILED");
        for (int round = 0; round < 20; ++round) bad += !batch(reads, file, rng, 1 + round % 12, 9ull << 20, stream);
        std::printf("card_reads: 20 batches through RAM after it, %d wrong so far\n", bad);
    }
    std::remove(path.c_str());
    cudaFree(probe);
    std::printf("card_reads_test: %d failures\n", bad);
    return bad ? 1 : 0;
}
