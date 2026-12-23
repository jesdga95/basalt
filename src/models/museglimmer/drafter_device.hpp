// src/models/museglimmer/drafter_device.hpp - the DFlash 2 drafter's device-side working set when it runs on another
// card (--drafter-gpu): its stream, its context/block scratch, its prompt-commit scratch and the pinned staging that
// crosses to and from the model's card. The drafter's weights are loaded on that card too (drafter_load.cpp); the tap
// projection's fc matrices stay with the model (drafter_tap), so only the projected tap sum, the draft rows and the
// head's logprob rows cross.
#pragma once

#include "models/museglimmer/drafter.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;

struct DrafterOffload {
    struct Stage {
        uint8_t* h = nullptr;             // pinned host staging
        size_t bytes = 0;
        // Each direction has its own pair: events belong to the device whose stream records them.
        cudaEvent_t m2d_ready = nullptr, m2d_free = nullptr;   // main -> drafter
        cudaEvent_t d2m_ready = nullptr, d2m_free = nullptr;   // drafter -> main
        cudaEvent_t last_free = nullptr;  // the event the next user of `h` waits for
        bool used = false;
    };
    struct PromptScratch {
        float* dacc = nullptr;      // [kChunk][E]
        uint16_t* dact = nullptr;   // [kChunk][E] hidden_norm rows
        float *bk = nullptr, *bv = nullptr;   // [wg::kRows][kd] context keys/values before prep
        int32_t* cpos = nullptr;    // [kChunk][3]
        kernels::wgemm::Workspace ws;   // one group of wg::kRows rows for the k/v products
        uint8_t* stage_h = nullptr; // pinned [dacc bytes | cpos bytes]
        size_t stage_bytes = 0;
        cudaEvent_t ready = nullptr, free = nullptr;
        bool stage_used = false;
    };

    int device = -1;                 // the drafter's CUDA device
    int main_device = -1;            // the model's CUDA device
    cudaStream_t stream = nullptr;   // all offloaded drafter work runs on it
    int rows = 0;                    // Rmax of `scratch` (context rows and block-pass rows)
    DraftScratch scratch;            // context commit and block passes
    kernels::wgemm::Workspace ws;    // their split-K sums
    std::vector<void*> bufs;         // every device allocation, freed on `device`
    std::vector<Stage> stages;       // main <-> drafter staging slots
    size_t stage_next = 0;
    PromptScratch prompt;            // the prompt path's commit
    std::string error;               // first failed launch/copy (draft_end reports it)

    ~DrafterOffload();
    bool init(const MuseGlimmerModel& m, std::string& err);
    // main -> drafter: queues the device-to-host copy on `main_stream`, an event on it, and on `stream` a wait, a
    // host-to-device copy into `dst_d` and the staging slot's free event. Returns false with `error` set.
    bool to_device(const void* src_main, void* dst_d, size_t bytes, cudaStream_t main_stream);
    // drafter -> main: queues the device-to-host copy on `stream`, a wait on `main_stream`, a host-to-device copy into
    // `dst_main` and the slot's free event. Returns false with `error` set.
    bool to_main(void* dst_main, const void* src_d, size_t bytes, cudaStream_t main_stream);
    // host -> drafter: copies `src_host` into a free pinned slot and queues the host-to-device copy into `dst_d` on
    // `stream`. The caller may overwrite `src_host` as soon as this returns.
    bool host_to_device(const void* src_host, void* dst_d, size_t bytes);
    bool failed() const { return !error.empty(); }
    void fail(const char* what, cudaError_t e);
};

}  // namespace basalt::models::museglimmer
