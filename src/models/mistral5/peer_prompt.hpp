// src/models/mistral5/peer_prompt.hpp - peer-side routed-expert MoE prefill for Mistral 5:
// executes peer-resident experts directly on their owning peer GPUs and returns only the
// weighted latent partial sum [rows][n_latent] to the main GPU, avoiding copying tens of GiB
// of expert weights across PCIe per chunk.
#pragma once

#include "models/mistral5/prompt.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class PeerPrompt {
public:
    explicit PeerPrompt(Mistral5Model& m);
    ~PeerPrompt();

    bool init(std::string& err);
    /// True when peer cards hold routed experts and peer-side prefill is enabled.
    bool eligible() const { return eligible_; }
    /// True after begin() succeeded for the current prompt read.
    bool active() const { return active_; }
    /// True when expert (l, e) is executed on a peer card instead of staged on the main card.
    bool owns(int l, int e) const;

    /// Allocates peer and main helper buffers for chunks up to `rows` rows.
    /// Returns false (with active() == false) if peer VRAM cannot fit even kMinSubRows.
    bool begin(int rows, int total_rows, cudaStream_t main_st);
    /// Releases all per-read device buffers and synchronizes peer streams.
    void end(cudaStream_t main_st);

    /// Launches peer-side MoE + partial weighted sum for MoE layer `l` asynchronously on its peer card.
    /// Returns the masked ids pointer for the main card (negative for peer-owned experts), or `ids`
    /// unchanged when layer `l` has no peer-owned experts.
    const int32_t* launch(int l, const void* xq_lat, const int32_t* ids, const float* rw, int rows, cudaStream_t main_st);

    /// Waits for layer `l` peer partial (if launched) and runs latent_combine(_add).
    void combine(int l, const float* ex_rows, const float* rw, int rows, const float* norm, float eps, float* latn,
                 cudaStream_t main_st);

    /// Sums the main card's own experts of layer `l` into a private buffer, so the expert rows can be reused before the
    /// peer's partial arrives. False (nothing done) when the layer has no peer launch or there was no room for the buffer.
    bool hold_main(int l, const float* ex_rows, const float* rw, int rows, cudaStream_t main_st);
    /// After hold_main: waits for the peer's partial and returns the normed latent rows. late_scratch() is free then.
    const float* merge_held(int rows, const float* norm, float eps, cudaStream_t main_st);
    uint16_t* late_scratch() const { return reinterpret_cast<uint16_t*>(local_sum_); }

private:
    static constexpr int kMaxSubRows = 4096;
    static constexpr int kMinSubRows = 512;
    static constexpr int kAsymMaxRows = 1024;
    static constexpr int kNoP2pMaxPromptTokens = 24576;
    static constexpr size_t kPeerMargin = 128ull << 20;

    struct Card {
        int device = -1;
        bool supported = false;
        bool p2p = false;
        int sm_count = 0;
        int sub_rows = 0;
        cudaStream_t st = nullptr;
        cudaEvent_t done = nullptr;
        std::vector<void*> bufs;
        const unsigned long long* up_ptrs = nullptr;
        const unsigned long long* dn_ptrs = nullptr;
        void* xq_lat = nullptr;
        void* xq_slice = nullptr;
        int32_t* ids = nullptr;
        float* rw = nullptr;
        ExpertBufs eb;
        float* ex_rows = nullptr;
        uint8_t* out_slab = nullptr;   // [partial | packed_count | packed_pos | packed_out]
        float* partial = nullptr;
        int32_t* packed_count = nullptr;
        int32_t* packed_pos = nullptr;
        float* packed_out = nullptr;
    };

    struct OutLayout {
        size_t off_cnt = 0;
        size_t off_pos = 0;
        size_t off_out = 0;
        size_t total = 0;
    };
    OutLayout out_layout(int rows, int cap) const;
    void free_read_bufs();
    uint64_t peer_bytes(int rows, int sub_rows, int cap) const;

    Mistral5Model& m_;
    int main_sms_ = 0;
    bool eligible_ = false;
    bool all_p2p_ = true;
    bool active_ = false;
    int rows_ = 0;
    int compact_cap_ = 0;
    int last_layer_ = -1;
    int last_card_ = -1;

    cudaEvent_t inputs_ready_ = nullptr;
    std::vector<Card> cards_;
    std::vector<void*> main_bufs_;
    uint8_t* is_peer_dev_ = nullptr;
    int32_t* ids_local_ = nullptr;
    int32_t* ids_peer_ = nullptr;
    uint8_t* out_slab_main_ = nullptr;
    float* partial_main_ = nullptr;
    int32_t* packed_count_main_ = nullptr;
    int32_t* packed_pos_main_ = nullptr;
    float* packed_out_main_ = nullptr;
    float* local_sum_ = nullptr;   // late_scratch BF16 workspace [rows][LT]
    float* held_ex_ = nullptr;     // hold_main's exact-order [rows * k][LT] copy
    float* held_rw_ = nullptr;     // hold_main's [rows][k] weights copy
    uint8_t* host_bounce_ = nullptr;

    std::vector<uint8_t> is_peer_host_;
    std::vector<uint8_t> layer_has_peer_;
};

}  // namespace basalt::models::mistral5
