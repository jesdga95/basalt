// src/models/deepseek41/far_shared.hpp - lab: LAB_FAR=1: with the layers split between two cards, the shared expert of each card's layers is computed by the
// other card, which has nothing to do in that half of a window.
//
// The other card holds a second copy of those weights. A window's shared experts go out to it as one graph for all layers of the half, launched beside the half's
// first layer; each layer waits there for its rows. The rows cross through page-locked memory: the card that runs the layer writes them there and then their number,
// the other card computes and writes the result and its number back. The host takes no part. The kernels are the ones the layer's own card would have run on the
// same quantized rows, so the result has the same bits.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;

class FarShared {
public:
    static constexpr int kRows = 8;   ///< tokens a window may have
    static bool wanted();
    ~FarShared() { close(); }
    /// The second copies (read from the open file `fd`), the buffers and one graph for every number of tokens. Before the expert tier takes the cards' memory.
    bool open(const DsModel& m, int fd, std::string& err);
    void close();
    /// The half of a window that `card` runs. `begin`: its layers' numbers, on the card's own `stream`, ahead of the half's first layer. `start`: the other card's graph; launching it
    /// takes the host some 0.2 ms, so it comes once the card itself has work.
    bool begin(int card, int T, void* stream);
    bool start(int card);
    /// On `card`'s streams: layer il's quantized rows for the other card (capturable), and its result into `y`, which waits for it.
    void send(int card, int il, int T, const void* xq, void* stream) const;
    void take(int card, int il, int T, float* y, void* stream) const;
    /// After a failure: nothing waits any longer for what was to come.
    void release();
    uint64_t bytes() const { return bytes_; }

private:
    struct Way {   // the layers of card `near`, computed on card `far`
        int near = 0, far = 0, lo = 0, hi = 0, near_dev = 0, far_dev = 0;
        std::vector<void*> gate, up, down;
        int gate_t = 0, down_t = 0;
        uint32_t *in = nullptr, *out = nullptr;   // mapped: the number of the last rows sent, and of the last result
        void* x = nullptr;                        // mapped: the rows, the result
        float* y = nullptr;
        uint32_t *near_from = nullptr, *far_from = nullptr;   // on the cards: the number of the half's first layer
        void *xq = nullptr, *q2 = nullptr;
        float *g = nullptr, *u = nullptr, *o = nullptr;
        cudaStream_t st = nullptr;
        cudaGraphExec_t graph[kRows + 1] = {};
        uint32_t last = 0;                        // the last number given out
        uint32_t from = 0;                        // begun and not yet started: the half's first number and its tokens
        int T = 0;
    } way_[2];
    bool capture(Way& w, int T, std::string& err);
    const DsModel* m_ = nullptr;
    int n_ = 0, nf_ = 0;
    uint64_t bytes_ = 0;
};

}  // namespace basalt::models::deepseek41
