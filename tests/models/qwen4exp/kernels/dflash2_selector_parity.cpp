// The DFlash2 selector cache against direct lookups in both host codebooks, including remaps during a ring wrap.
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "dflash2_selector_parity: %s\n", cudaGetErrorString(e));
    std::exit(1);
}

template <class T>
T* alloc(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, sizeof(T) * n));
    return p;
}

bool run(int base, int vocab, int rank) {
    using Ring = basalt::core::Dflash2CtxRows;
    constexpr int rows = (int) Ring::kRows;
    const size_t words = (size_t) rank * vocab, row_bytes = (size_t) rank * sizeof(uint16_t);
    uint16_t *host = nullptr, *mapped = nullptr;
    check(cudaHostAlloc(&host, 2 * words * sizeof(uint16_t), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer((void**) &mapped, host, 0));
    std::mt19937 rng(812);
    for (size_t i = 0; i < 2 * words; ++i) host[i] = (uint16_t) rng();
    std::vector<int32_t> listed(base), map(vocab, -1), actual(vocab), stage(rows, -1), old(rows);
    std::iota(listed.begin(), listed.end(), 0);
    std::copy(listed.begin(), listed.end(), map.begin());
    Ring ring;
    ring.reset(vocab, listed.data(), base);
    auto* ids = alloc<int32_t>(rows);
    auto* slots = alloc<int32_t>(rows);
    auto* cols = alloc<int32_t>(vocab);
    auto* pred = alloc<uint16_t>((size_t) (base + rows) * rank);
    auto* succ = alloc<uint16_t>((size_t) (base + rows) * rank);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    check(cudaMemset(slots, 0xff, rows * 4));
    check(cudaMemcpy(cols, map.data(), vocab * 4, cudaMemcpyHostToDevice));
    check(cudaMemcpy(pred, host, base * row_bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(succ, host + words, base * row_bytes, cudaMemcpyHostToDevice));
    const auto launch = [&](int first, int n) {
        basalt::kernels::stage_selector(ids, slots, cols, base, first, n, rank, mapped, mapped + words, pred, succ, stream);
    };
    std::vector<uint16_t> buf((size_t) rows * rank);
    int errors = 0, wraps = 0, checks = 0;
    const auto send = [&] {
        const auto u = ring.stage(stage.data());
        if (!u.spans) return;
        ++checks;
        if (u.spans == 2) ++wraps;
        for (int k = 0; k < u.spans; ++k) {
            const int off = (int) u.first[k];
            check(cudaMemcpyAsync(ids + off, stage.data() + off, u.n[k] * 4, cudaMemcpyHostToDevice, stream));
            launch(off, (int) u.n[k]);
        }
        ring.sent(u);
        check(cudaStreamSynchronize(stream));
        ring.released();
        std::fill(map.begin() + base, map.end(), -1);
        for (int i = 0; i < rows; ++i)
            if (ring.row(i) >= 0) map[ring.row(i)] = base + i;
        check(cudaMemcpy(actual.data(), cols, vocab * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(old.data(), slots, rows * 4, cudaMemcpyDeviceToHost));
        errors += actual != map || old != stage;
        for (int j = 0; j < 2; ++j) {
            check(cudaMemcpy(buf.data(), (j ? succ : pred) + (size_t) base * rank, rows * row_bytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < rows; ++i) {
                if (ring.row(i) < 0) continue;
                const auto* src = host + j * words + (size_t) ring.row(i) * rank;
                errors += !std::equal(src, src + rank, buf.data() + (size_t) i * rank);
            }
        }
    };
    for (int i = 0; i < rows; ++i) {
        ring.note(base + i);
        if (i < 8 || i == rows - 4) send();
    }
    send();
    // Evict the whole window and reinsert its ids in reverse order in a single upload.
    for (int i = 0; i < rows; ++i) ring.note(base + rows + i);
    for (int i = rows - 1; i >= 0; --i) ring.note(base + i);
    send();
    for (int n : {1, 7, 128, 1, 1024, 5, 1823, 781, 257, 1536}) {
        std::vector<int32_t> prompt(n);
        for (int32_t& token : prompt) token = (int32_t) (rng() % vocab);
        ring.note_prompt(prompt.data(), n);
        ring.note(0);
        ring.note(prompt[0]);
        send();
    }
    errors += wraps == 0;
    std::printf("base %d, rank %d: %d updates (%d wrapped), %d map or codebook mismatches\n", base, rank, checks, wraps, errors);
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int n : {1, 32, rows}) {
        constexpr int reps = 128;
        check(cudaEventRecord(begin, stream));
        for (int j = 0; j < reps; ++j) launch(0, n);
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, begin, end));
        const double us = 1e3 * ms / reps;
        std::printf("  %d rows: %.2f us, %.2f GB/s from mapped codebooks\n", n, us, 2. * row_bytes * n / (1e3 * us));
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
    check(cudaFreeHost(host));
    check(cudaFree(ids));
    check(cudaFree(slots));
    check(cudaFree(cols));
    check(cudaFree(pred));
    check(cudaFree(succ));
    return errors == 0;
}
}  // namespace

int main() {
    return run(40282, 248320, 256) && run(19, 4096, 321) ? 0 : 1;
}
