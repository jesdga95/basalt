// ple_dev_q4_parity [q4_1|q4_0]: the device PLE gather (ple_dev.hpp) against PleTable::gather_batch,
// bit for bit, on a synthetic 4096-row Q4_1 or Q4_0 GGUF.
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

bool write_q4_gguf(const std::string& path, int hd, uint32_t rows, uint32_t type_id, bool q4_1) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);
    put<uint64_t>(b, 0);
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, (uint64_t) hd);
    put<uint64_t>(b, (uint64_t) rows);
    put<uint32_t>(b, type_id);
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32);

    const int blocks = hd / 32;
    std::mt19937 rng(12345);
    for (uint32_t r = 0; r < rows; ++r) {
        for (int blk = 0; blk < blocks; ++blk) {
            uint16_t d = (uint16_t) (0x2000 + rng() % 0x2000);
            uint16_t m = (uint16_t) (0x2000 + rng() % 0x2000);
            if (rng() & 1) d |= 0x8000;
            if (rng() & 3) m |= 0x8000;
            if (r == 0) { d = 0x3C00; m = 0x0000; }
            if (r == 1) { d = 0x0000; m = 0xBC00; }
            put<uint16_t>(b, d);
            if (q4_1) put<uint16_t>(b, m);
            for (int j = 0; j < 16; ++j) put<uint8_t>(b, (uint8_t) (rng() & 0xFF));
        }
    }
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    const cudaError_t found = cudaGetDeviceCount(&ndev);
    if (found == cudaErrorNoDevice || found == cudaErrorInsufficientDriver || (found == cudaSuccess && ndev == 0)) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (found != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(found));
        return 1;
    }
    const std::string mode = argc > 1 ? argv[1] : "q4_1";
    const bool q4_1 = mode != "q4_0";
    const uint32_t type_id = q4_1 ? 3u : 2u;
    const char* expect_fmt = q4_1 ? "Q4_1" : "Q4_0";
    const int hd = 128;
    const uint32_t rows_n = 4096;
    const int n_win = 200;

    const std::string path = (std::filesystem::temp_directory_path() /
                              (std::string("ple_dev_") + mode + "_parity.gguf")).string();
    if (!write_q4_gguf(path, hd, rows_n, type_id, q4_1)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }

    PleConsts consts{};
    consts.eos = PLE_EOS_TOKEN_ID;
    for (int i = 0; i < NGRAM_SIZE; ++i) consts.mult[i] = 1000003ull + (uint64_t) i * 2654435761ull;
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        consts.vocab[h] = 250;
        consts.offset[h] = (uint32_t) (h * 250);
    }

    PleTable table;
    PleIoOptions io;
    io.mode = PleIo::Mmap;
    io.lock = true;
    io.consts = consts;
    std::string err;
    if (!table.open(path, err, io)) {
        std::filesystem::remove(path);
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    if (std::strcmp(table.format(), expect_fmt) != 0) {
        std::filesystem::remove(path);
        std::fprintf(stderr, "got format %s, expected %s\n", table.format(), expect_fmt);
        return 1;
    }
    std::string why;
    const PleDev* d = ple_dev_get(table, consts, why);
    if (d == nullptr) {
        std::filesystem::remove(path);
        std::fprintf(stderr, "no device gather: %s\n", why.c_str());
        return 1;
    }

    const int W = PLE_N_HEADS * hd, MT = 8;
    int32_t *tok = nullptr, *prev = nullptr;
    float* out = nullptr;
    cudaMalloc((void**) &tok, MT * 4);
    cudaMallocHost((void**) &prev, 64);
    cudaMalloc((void**) &out, (size_t) MT * W * 4);
    std::vector<float> want((size_t) MT * W), got((size_t) MT * W);
    std::vector<uint32_t> rows((size_t) MT * PLE_N_HEADS);
    std::mt19937 rng(7);
    long bad = 0;
    for (int w = 0; w < n_win; ++w) {
        const int T = 1 + (int) (rng() % MT);
        auto pick = [&]() -> int32_t {
            const uint32_t r = rng() % 100;
            return r < 3 ? -1 : r < 6 ? consts.eos : (int32_t) (rng() % 248320);
        };
        int32_t p[2] = {pick(), pick()}, t[MT];
        for (int i = 0; i < T; ++i) t[i] = pick() < 0 ? 0 : (int32_t) (rng() % 248320);
        int32_t pv[2] = {p[0], p[1]};
        for (int i = 0; i < T; ++i) {
            ngram_rows(&t[i], pv, 1, consts, rows.data() + (size_t) i * PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = t[i];
        }
        if (!table.gather_batch(rows.data(), (size_t) T, want.data(), err)) {
            std::filesystem::remove(path);
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        prev[0] = p[0];
        prev[1] = p[1];
        cudaMemcpy(tok, t, (size_t) T * 4, cudaMemcpyHostToDevice);
        ple_dev_gather(*d, tok, prev, T, out, nullptr);
        if (cudaMemcpy(got.data(), out, (size_t) T * W * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::filesystem::remove(path);
            std::fprintf(stderr, "device: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        if (std::memcmp(want.data(), got.data(), (size_t) T * W * 4) != 0) ++bad;
    }
    cudaFree(tok);
    cudaFreeHost(prev);
    cudaFree(out);
    table.close();
    std::filesystem::remove(path);
    std::printf("ple_dev_%s_parity: %d windows, %ld differ\n", mode.c_str(), n_win, bad);
    return bad == 0 ? 0 : 1;
}
