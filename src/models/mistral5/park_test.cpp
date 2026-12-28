// Exercise a short host branch and an immediate overwrite on a nonblocking session stream.
#include "models/mistral5/park.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
    using namespace basalt;
    namespace park = models::mistral5::park;
    constexpr size_t segment = core::ConversationBuffer::segment_bytes;
    constexpr size_t row = 256, cut = segment - row, bytes = segment + row;
    core::ConversationKv k;
    k.head_dim = row;
    k.prefix = std::make_shared<core::ConversationPrefix>();
    k.prefix->host_copy = true;
    k.prefix->storage.resize(segment, 0x12);
    k.prefix_limit = cut - 1;
    k.k.resize(bytes - k.prefix_limit, 0x34);
    if (park::usable(k, bytes, 0, {})) return std::fprintf(stderr, "accepted a split row\n"), 1;
    k.prefix_limit = cut;
    k.k.pop_back();
    if (!park::usable(k, bytes, 0, {})) return std::fprintf(stderr, "refused an intact row\n"), 1;
    if (park::restore(k, [](const uint8_t*, size_t, size_t) { return true; }, segment))
        return std::fprintf(stderr, "skipped past the cut\n"), 1;

    cudaStream_t stream;
    uint8_t* cells = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 1;
    std::vector<uint8_t> result(bytes), expected(bytes, 0x12);
    std::fill(expected.begin() + cut, expected.end(), 0x34);
    bool ok = cudaMalloc(reinterpret_cast<void**>(&cells), bytes) == cudaSuccess &&
              park::upload(k, cells, bytes, stream, 0) && cudaStreamQuery(stream) == cudaSuccess &&
              cudaMemcpy(result.data(), cells, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && result == expected;
    // Mark the skipped range, overwrite the rest, then restore the last intact row and the private suffix.
    constexpr size_t skip = cut - row;
    std::fill_n(expected.begin(), skip, 0x56);
    ok = ok && park::upload(k, cells, bytes, stream, 0) &&
         cudaMemsetAsync(cells, 0x56, bytes, stream) == cudaSuccess &&
         park::upload(k, cells, bytes, stream, skip) && cudaStreamQuery(stream) == cudaSuccess &&
         cudaMemcpy(result.data(), cells, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && result == expected;
    // Materializing a prefix must leave both neighbouring bytes untouched.
    core::ConversationPrefix saved;
    saved.storage.resize(8194, 0x78);
    saved.shared = saved.storage.size() - 1;
    ok = ok && park::preserve(saved, 1, [&](uint8_t* p, size_t n, size_t at) {
        return park::download(p, cells + at, n);
    }) && saved.shared == 1 && saved.storage.visit(0, saved.storage.size(), [&](const uint8_t* p, size_t n, size_t at) {
        for (size_t i = 0; i < n; ++i) {
            const size_t j = at + i;
            if (p[i] != (j == 0 || j + 1 == saved.storage.size() ? 0x78 : expected[j])) return false;
        }
        return true;
    });
    cudaFree(cells);
    cudaStreamDestroy(stream);
    if (!ok) std::fprintf(stderr, "parked branch transfer or overwrite failed\n");
    return ok ? 0 : 1;
}
