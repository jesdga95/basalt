// ple_dev_parity PACK [N] [--vram]: the device PLE gather (ple_dev.hpp) against PleTable::gather_batch, bit for bit, for
// N random windows of 1 to 8 tokens - predecessors absent, EOS in the history and out-of-vocabulary ids included.
// --vram: the table's copy on the GPU (--ple-io vram) against the mapped table's host decode, both its gathers - the
// window's from tokens and the host's rows (PleTable::gather_rows), which also takes one long prompt-sized gather.
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ple_dev_parity PACK [N]\n"); return 2; }
    const int n_win = argc > 2 ? std::atoi(argv[2]) : 2000;
    const bool vram = argc > 3 && std::strcmp(argv[3], "--vram") == 0;
    basalt::core::ModelFile mf;   // a pack registers its tensors and metadata as the GGUF view the loaders read
    std::string ferr;
    if (!mf.open(argv[1], ferr) || !mf.load_meta(ferr) || !mf.register_gguf_view(ferr)) { std::fprintf(stderr, "%s\n", ferr.c_str()); return 1; }
    PleConsts consts;
    const std::string perr = ple_consts_from_meta(basalt::GgufFile(argv[1]), consts);
    if (!perr.empty()) { std::fprintf(stderr, "%s\n", perr.c_str()); return 1; }
    PleTable table;
    PleIoOptions io;
    io.mode = PleIo::Mmap;
    io.lock = !vram;   // --vram: the reference reads the mapped file (no RAM held for it)
    io.consts = consts;
    std::string err;
    if (!table.open(argv[1], err, io)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    PleTable held;   // --vram: the table under test, its copy on the GPU
    std::string why;
    if (vram) {
        PleIoOptions hio = io;
        hio.lock = false;
        if (!held.open(argv[1], err, hio)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        if (!ple_dev_hold_in_vram(held, consts, 0, why) || !held.device_held()) {
            std::fprintf(stderr, "no VRAM copy: %s\n", why.c_str());
            return 1;
        }
    }
    const PleDev* d = ple_dev_get(vram ? held : table, consts, why);
    if (d == nullptr) { std::fprintf(stderr, "no device gather: %s\n", why.c_str()); return 1; }
    const int hd = table.head_dim(), W = PLE_N_HEADS * hd, MT = 8;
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
        if (!table.gather_batch(rows.data(), (size_t) T, want.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        prev[0] = p[0];
        prev[1] = p[1];
        cudaMemcpy(tok, t, (size_t) T * 4, cudaMemcpyHostToDevice);
        ple_dev_gather(*d, tok, prev, T, out, nullptr);
        if (cudaMemcpy(got.data(), out, (size_t) T * W * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "device: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        if (std::memcmp(want.data(), got.data(), (size_t) T * W * 4) != 0) ++bad;
        if (vram) {   // the host's rows, gathered from the copy
            if (!held.gather_rows(rows.data(), (size_t) T, got.data(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            if (std::memcmp(want.data(), got.data(), (size_t) T * W * 4) != 0) ++bad;
        }
    }
    if (vram) {   // a prompt chunk's gather: several passes of the gather's buffers
        const size_t LT = 2500;
        std::vector<uint32_t> lrows(LT * PLE_N_HEADS);
        for (uint32_t& r : lrows) r = (uint32_t) (rng() % (table.rows() + 64));   // a few past the end: zeros
        std::vector<float> lw(LT * (size_t) W), lg(LT * (size_t) W);
        if (!table.gather_rows(lrows.data(), LT, lw.data(), err) || !held.gather_rows(lrows.data(), LT, lg.data(), err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        const bool same = std::memcmp(lw.data(), lg.data(), lw.size() * 4) == 0;
        std::printf("ple_dev_parity --vram: %zu-token gather %s\n", LT, same ? "identical" : "DIFFERS");
        if (!same) ++bad;
        // the same gather's time, each source warm from the pass above: the host decode of the mapped rows, then the copy's
        auto time_us = [&](PleTable& t, float* out) {
            constexpr int kReps = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) if (!t.gather_rows(lrows.data(), LT, out, err)) return -1.0;
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
        };
        const double host_us = time_us(table, lw.data()), dev_us = time_us(held, lg.data());
        if (host_us < 0 || dev_us < 0) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::printf("ple_dev_parity --vram: %zu-token gather %.0f us from the mapped table, %.0f us from the copy (%.0f / %.0f "
                    "tokens/ms)\n", LT, host_us, dev_us, LT / host_us * 1e3, LT / dev_us * 1e3);
    }
    std::printf("ple_dev_parity %s: %d windows, %ld differ\n", table.format(), n_win, bad);
    return bad == 0 ? 0 : 1;
}
