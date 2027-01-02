// src/models/museglimmer/split_run.hpp - what a split's sessions share on the cards (split.hpp): each later card's forward
// scratch, prompt path and stream, and the hand-off between the cards. Each graph runs after the
// preceding card's event. The main card runs the head after the last card returns its rows.
// A prompt chunk or picture crosses the split by a peer copy (staged by the driver without peer access).
#pragma once

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_window.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/model.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

inline void split_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + core::cuda_error_text(status));
}

// A failed body may have left a capture open on either card.
inline void abandon_capture(cudaStream_t stream) {
    cudaStreamCaptureStatus state;
    if (cudaStreamIsCapturing(stream, &state) != cudaSuccess || state == cudaStreamCaptureStatusNone) return;
    cudaGraph_t graph = nullptr;
    cudaStreamEndCapture(stream, &graph);
    if (graph) cudaGraphDestroy(graph);
}

// Only enqueue a wait after the corresponding graph and its completion event were submitted.
template<class Launch, class Wait>
bool launch_split(int cards, Launch launch, Wait wait) {
    for (int c = 0; c < cards; ++c)
        if (!launch(c) || !wait(c, (c + 1) % cards)) return false;
    return launch(cards);   // optional head and drafter taps back on the main card
}

class MuseGlimmerModel;
struct Shared;

// A regular card has one graph. For shared attention, each global layer ends the preceding
// graph at the exchange, runs the two groups side by side, then rejoins the card's stream.
struct SplitGraph {
    struct Group {
        core::CapturedGraph send, local, remote;
    };
    std::vector<Group> groups;
    core::CapturedGraph tail;
};

struct SplitShared {
    struct Card {
        int dev = 0;
        cudaStream_t stream = nullptr;     ///< the card's windows and prompt chunks
        std::unique_ptr<Shared> sh;        ///< its forward scratch (no head) and its prompt path
        cudaEvent_t done = nullptr;        ///< the next card can read this card's rows
    };
    std::vector<Card> cards;               ///< [card]; [0] the main card's: its event only (the sessions' scratch is Shared)
    /// Mapped residual [rows][n_embd] fp32 and attention input [rows][n_embd] bf16.
    struct Hand {
        float* x = nullptr;
        float* act = nullptr;
    };
    std::vector<Hand> into;
    float* ret = nullptr;                  ///< the last card's final-normed rows [rows][n_embd] fp32, back to the main card
    /// With a drafter: tap j's rows [rows][n_embd] fp32 when its layer is on a later card (the main card runs its block after
    /// the rows come back, in j order); else null.
    std::vector<float*> tap;
    std::vector<void*> host;               ///< the page-locked allocations
    /// One graph per card plus the main card's optional final graph.
    model::GraphLru<std::vector<SplitGraph>> batch{128};

    // Double-buffered 2-card split pipeline state (enabled when cards == 2 && sessions > 1).
    struct PipeChain {
        Hand into{};
        float* ret = nullptr;
        std::array<float*, kTaps> tap{};
        int32_t* io_h = nullptr;           ///< pinned [2 * R] tokens then positions
        int32_t* cpos_h = nullptr;         ///< pinned [R * 3] drafter context positions
        int32_t* io0 = nullptr;            ///< card 0 [2 * R]
        int32_t* cpos = nullptr;           ///< card 0 [R * 3]
        float* dacc = nullptr;             ///< card 0 [R][E] drafter tap sum
        float* blog = nullptr;             ///< card 0 [R][V] batch logits
        cudaEvent_t stage0_done = nullptr; ///< card 0 stage 0 finished writing `into`
        cudaEvent_t card1_done = nullptr;  ///< card 1 finished writing `ret` and `tap`
        cudaEvent_t chain_free = nullptr;  ///< card 0 stage 1 finished reading/writing this chain
        int rows = 0;
        int head = 0;
        bool commit = false;
        bool any_head = false;
    };
    bool pipe_on = false;
    std::atomic<bool> pipe_broken{false};
    int chain_cursor = 0;
    PipeChain pipe[2];
    cudaStream_t stage0_stream = nullptr;  ///< card 0 shared stage-0 stream (thread 1)
    cudaStream_t head_stream = nullptr;    ///< card 0 dedicated stage-1 stream (thread 2)
    cudaEvent_t stage0_idle = nullptr;     ///< card 0 stage 0 done with shared scratch/ws
    float* head_xn = nullptr;              ///< isolated card 0 stage-1 scratch
    void* head_act = nullptr;
    float* head_mx_in = nullptr;
    void* head_mx_q = nullptr;
    float* head_hraw = nullptr;
    float* head_dk = nullptr;
    float* head_dv = nullptr;
    kernels::wgemm::Workspace head_ws;
    StqDecodeScratch head_stq;
    std::vector<void*> pipe_bufs;

    ~SplitShared();
    bool init(const MuseGlimmerModel& m, Shared& main_sh, int rows, std::string& err);
    /// Every card's work done.
    bool sync() const;
};

}  // namespace basalt::models::museglimmer