// include/basalt/core/expert_staging.hpp - a prompt's routed experts that core::ExpertTier keeps off the card, staged on
// it a layer at a time so a chunk's grouped products read every expert from the card.
#pragma once

#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Two staging buffers, each the most experts off the card any layer has: layer l's copy into buffer l % 2 goes out on a
/// copy stream once the layer that read that buffer last is done, and layer l's products wait for it.  The device table
/// [layer][n_expert] (the caller's) holds each expert's blob for the products: its card slot or its staging place.
///
/// A prompt: begin (every queued copy of the tier lands; with experts off the card the copies beside the homes give the
/// staging its room), then per chunk prime and per layer before / after its products, then end.
class ExpertStaging {
public:
    ~ExpertStaging();
    /// `slot`: a staging place's bytes (at least the largest blob); `blob_bytes`: each layer's blob size; `stage_max`: the
    /// most experts a layer may have off the card (the room the tier left the staging; 0: none).
    bool init(int n_layers, int n_expert, uint64_t slot, std::vector<uint64_t> blob_bytes, int stage_max, std::string& err);
    /// Before a prompt: the tier's copies land, the staging is sized to the layer with the most experts off the card and
    /// the tables are written to `tabs` (device [n_layers][n_expert]) on `st`, which this synchronizes.
    bool begin(ExpertTier& tier, unsigned long long* tabs, cudaStream_t st, std::string& err);
    /// After a prompt: the staging is freed and the tier takes its copies' room back.
    void end();
    /// Some expert is staged: prime, before and after do something.
    bool staging() const { return staging_ != nullptr; }
    /// At a chunk's start: the first two layers' copies.
    void prime();
    /// Layer l's table (device, n_expert blobs).
    const unsigned long long* tab(int l) const { return tabs_ + (size_t) l * n_expert_; }
    /// Before layer l's products on `st`: its copies landed.
    void before(int l, cudaStream_t st);
    /// After layer l's products on `st`: its buffer is free for layer l + 2, whose copies go out.
    void after(int l, cudaStream_t st);

private:
    void issue(int l);
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    int n_layers_ = 0, n_expert_ = 0, stage_max_ = 0;
    uint64_t slot_ = 0;
    std::vector<uint64_t> blob_bytes_;
    unsigned long long* tabs_ = nullptr;
    ExpertTier* tier_ = nullptr;
    std::vector<std::vector<Staged>> ram_;   // per layer its RAM experts: staging index, host blob, bytes
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;                        // experts a buffer holds
    bool began_ = false;                     // begin ran (end gives the copies beside the homes back)
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {};
};

}  // namespace basalt::core
