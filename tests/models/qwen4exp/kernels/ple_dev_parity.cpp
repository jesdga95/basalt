// ple_dev_parity PACK [N]: the device PLE gather (ple_dev.hpp) against PleTable::gather_batch, bit for bit, for N
// random windows of 1 to 8 tokens - predecessors absent, EOS in the history and out-of-vocabulary ids included.
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ple_dev_parity PACK [N]\n"); return 2; }
    const int n_win = argc > 2 ? std::atoi(argv[2]) : 2000;
    basalt::core::ModelFile mf;   // a pack registers its tensors and metadata as the GGUF view the loaders read
    std::string ferr;
    if (!mf.open(argv[1], ferr) || !mf.load_meta(ferr) || !mf.register_gguf_view(ferr)) { std::fprintf(stderr, "%s\n", ferr.c_str()); return 1; }
    PleConsts consts;
    const std::string perr = ple_consts_from_meta(basalt::GgufFile(argv[1]), consts);
    if (!perr.empty()) { std::fprintf(stderr, "%s\n", perr.c_str()); return 1; }
    PleTable table;
    PleIoOptions io;
    io.mode = PleIo::Mmap;
    const bool vram = argc == 4 && std::string(argv[3]) == "vram";
    io.lock = !vram;   // CPU reference reads only the sampled rows via the file mapping
    io.consts = consts;
    std::string err;
    if (!table.open(argv[1], err, io)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    std::string why;
    PleTable resident;
    if (vram) {
        io.mode = PleIo::Vram;
        if (!resident.open(argv[1], err, io)) { std::fprintf(stderr, "VRAM: %s\n", err.c_str()); return 1; }
        const auto* dev = resident.vram();
        cudaPointerAttributes attr{};
        PleHostView host{};
        if (!dev || !resident.is_open() || resident.host_view(host) || resident.ram_staged() ||
            resident.rows() != table.rows() || dev->n_rows != table.rows() || resident.cache_rows() ||
            cudaPointerGetAttributes(&attr, dev->rows) != cudaSuccess ||
            attr.type != cudaMemoryTypeDevice || attr.device != 0 || n_win < 1) {
            std::fprintf(stderr, "full table device allocation check failed\n");
            return 1;
        }
        std::printf("GPU %d, entire %s PLE table in VRAM: %llu bytes\n", attr.device, resident.format(),
                    (unsigned long long) dev->n_rows * dev->row_bytes);
    }
    const PleDev* d = vram ? resident.vram() : ple_dev_get(table, consts, why);
    if (d == nullptr) { std::fprintf(stderr, "no device gather: %s\n", why.c_str()); return 1; }
    const int hd = table.head_dim(), W = PLE_N_HEADS * hd, MT = 2048;
    int32_t *tok = nullptr, *prev = nullptr;
    float* out = nullptr;
    if (cudaMalloc((void**) &tok, (MT + 2) * 4) != cudaSuccess ||
        cudaMallocHost((void**) &prev, 64) != cudaSuccess ||
        cudaMalloc((void**) &out, (size_t) MT * W * 4) != cudaSuccess) return 1;
    std::vector<float> want((size_t) MT * W), got((size_t) MT * W);
    std::vector<uint32_t> rows((size_t) MT * PLE_N_HEADS);
    std::mt19937 rng(7);
    long bad = 0;
    for (int w = 0; w < n_win; ++w) {
        const int T = vram && w == 0 ? MT : 1 + (int) (rng() % 8);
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
        if (!table.gather_batch(rows.data(), (size_t) T, want.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        prev[0] = p[0];
        prev[1] = p[1];
        if (cudaMemcpy(tok, p, 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(tok + 2, t, (size_t) T * 4, cudaMemcpyHostToDevice) != cudaSuccess) return 1;
        if (vram && (w % 3 == 0)) {
            const int first = T > 1 ? T / 2 : T;
            ple_dev_gather(*d, tok + 2, tok, first, out, nullptr);
            if (T > first) ple_dev_gather(*d, tok + 2 + first, tok + first, T - first, out + first * W, nullptr);
        } else if (vram && (w % 3 == 1)) {
            for (int i = 0; i < T; ++i) ple_dev_gather(*d, tok + 2 + i, tok + i, 1, out + i * W, nullptr);
        } else ple_dev_gather(*d, tok + 2, prev, T, out, nullptr);
        if (cudaMemcpy(got.data(), out, (size_t) T * W * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "device: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        if (std::memcmp(want.data(), got.data(), (size_t) T * W * 4) != 0) ++bad;
    }
    std::printf("ple_dev_parity %s: %d windows, %ld differ\n", table.format(), n_win, bad);
    cudaFree(tok);
    cudaFreeHost(prev);
    cudaFree(out);
    resident.close();
    if (resident.is_open() || resident.vram()) return 1;
    return bad == 0 ? 0 : 1;
}
