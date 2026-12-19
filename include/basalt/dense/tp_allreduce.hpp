#pragma once
// include/basalt/dense/tp_allreduce.hpp - Two-card tensor parallel All-Reduce for the dense stack.
//
// Decode windows run a CUDA-graph-safe 128-bit coalesced FP8 All-Reduce over mapped pinned host memory.
// Prompt chunks run a 2-slot ping-pong sliced DMA All-Reduce with NVFP4 E2M1 peer transport and 4-phase
// compute/DMA overlap (mixer output <-> AR1 <-> FFN <-> AR2 <-> next layer QKV/Z).
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace basalt::kernels {

struct TpChunkBarrier;

struct TpSync {
    static constexpr int kSlots = 4;
    static constexpr int kChunkSlots = 2;      // 2-slot ping-pong avoids trailing host barrier
    static constexpr int kChunkMaxSlices = 8;
    static constexpr int kDefaultSlices = 4;
    static constexpr int kGroup = 256;

    int dev = -1;
    int peer_dev = -1;
    int rank = 0;                 ///< 0 or 1
    int max_dec_elems = 0;        ///< per-slot decode element capacity (multiple of 256)
    int max_dec_groups = 0;       ///< max_dec_elems / kGroup
    int max_chunk_elems = 0;      ///< chunk element capacity (T_max * H, multiple of 256)
    int max_chunk_groups = 0;     ///< max_chunk_elems / kGroup
    int target_slices = kDefaultSlices;

    // Shared mapped pinned host region for the decode ring (owned by rank 0)
    uint8_t* h_dec_region = nullptr;
    // Shared pinned host region for 2-slot prefill chunk exchange (owned by rank 0)
    uint8_t* h_chunk_region = nullptr;

    // Decode ring buffer and epoch/signal pointers (device-accessible)
    uint64_t* my_epoch = nullptr;        ///< local VRAM [1]
    uint64_t* my_sig = nullptr;          ///< mapped host [1] (written by peer)
    uint64_t* peer_sig = nullptr;        ///< mapped host [1] (peer's my_sig)
    uint32_t* arrive_cnt = nullptr;      ///< local VRAM [1] (multi-block)
    uint64_t* local_ready = nullptr;     ///< local VRAM [1] (multi-block)
    uint8_t* my_recv_fp8 = nullptr;      ///< mapped host [kSlots * dec_slot_stride]
    uint8_t* peer_recv_fp8 = nullptr;
    size_t dec_slot_stride = 0;          ///< bytes per decode slot (256-aligned)
    size_t dec_scale_off = 0;            ///< byte offset of scales inside each decode slot

    uint32_t* h_abort = nullptr;
    uint32_t* h_timeout = nullptr;
    uint32_t* d_abort = nullptr;
    uint32_t* d_timeout = nullptr;

    // Prefill chunk 2-slot ping-pong DMA exchange resources
    size_t chunk_slot_bytes = 0;
    uint8_t* my_chunk_in[kChunkSlots] = {};    ///< pinned host (peer D2H writes here)
    uint8_t* peer_chunk_in[kChunkSlots] = {};  ///< pinned host (this rank D2H writes here)
    uint8_t* d_chunk_out = nullptr;            ///< local VRAM: encoded local slice buffer (for D2H)
    uint8_t* d_chunk_in = nullptr;             ///< local VRAM: received peer slice buffer (from H2D)
    void* copy_d2h = nullptr;                  ///< cudaStream_t
    void* copy_h2d = nullptr;                  ///< cudaStream_t
    void* ev_quant[kChunkMaxSlices] = {};      ///< cudaEvent_t (AR1 encode done)
    void* ev_d2h[kChunkMaxSlices] = {};        ///< cudaEvent_t (AR1 D2H done)
    void* ev_h2d[kChunkMaxSlices] = {};        ///< cudaEvent_t (AR1 H2D done)
    void* ev_quant2[kChunkMaxSlices] = {};     ///< cudaEvent_t (AR2 encode done)
    void* ev_d2h2[kChunkMaxSlices] = {};       ///< cudaEvent_t (AR2 D2H done)
    void* ev_h2d2[kChunkMaxSlices] = {};       ///< cudaEvent_t (AR2 H2D done)
    void* ev_slot_done[kChunkSlots] = {};      ///< cudaEvent_t (all H2D reads from slot finished)
    mutable uint64_t chunk_epoch = 0;
    mutable bool slot_used[kChunkSlots] = {false, false};
    TpChunkBarrier* barrier = nullptr;
};

bool tp_sync_init(int dev0, int dev1, int max_dec_elems, int max_chunk_elems, TpSync& s0, TpSync& s1, std::string& err);
void tp_sync_free(TpSync& s0, TpSync& s1);
void tp_sync_reset_errors(TpSync& s0, TpSync& s1);
bool tp_sync_has_error(const TpSync& s);
int tp_sync_max_chunk_rows(const TpSync& s, int H);

/// Decode window All-Reduce (CUDA-graph-safe, 128-bit coalesced FP8 mapped-host transport). `n_elems` multiple of 256.
void tp_allreduce_add_bf16(const float* in_local_f32, uint16_t* resid_bf16, int n_elems, const TpSync& sync, void* stream);

/// Standalone prefill chunk All-Reduce (2-slot ping-pong, sliced overlapped DMA). `H` multiple of 256.
void tp_chunk_allreduce_add_bf16(const uint16_t* in_local_bf16, uint16_t* resid_bf16, int T, int H, const TpSync& sync,
                                 void* stream);

/// Fused 4-phase overlapped prefill layer tail:
///   Phase A: proj1_slice(r0, nr) -> encode -> AR1 D2H
///   Phase B: AR1 H2D -> add into resid -> ffn_proj2_slice(r0, nr) -> encode -> AR2 D2H
///   Phase C: AR2 H2D -> add into resid -> optional next_qkv_slice(r0, nr)
/// Requires T <= tp_sync_max_chunk_rows(sync, H) and H multiple of 256.
void tp_chunk_fused_pair(uint16_t* tmp_bf16, uint16_t* resid_bf16, int T, int H, const TpSync& sync, void* stream,
                         const std::function<void(int r0, int nr)>& proj1_slice,
                         const std::function<void(int r0, int nr)>& ffn_proj2_slice,
                         const std::function<void(int r0, int nr)>& next_qkv_slice = {});

}  // namespace basalt::kernels
