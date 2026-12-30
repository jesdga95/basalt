// src/models/xing41/stq_peer_prefill.hpp - parallel peer-GPU STQ/EXL3 prefill with peer-side FP32 weighted reduction.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::xing41 {

inline constexpr int kStqFusedRows = 16;
inline constexpr int kStqChunkRows = 1024;
inline constexpr uint64_t kStqPeerSlackBytes = 128ull << 20;

/// Peer-GPU executor for STQ/EXL3 prefill layers (--gpu-mode peer).
/// Runs fused `exl3_expert_grouped` for small experts (<= kStqFusedRows) and pipelined FP16 dequant + cuBLAS GEMM +
/// interleaved SwiGLU for large experts, accumulates weighted rows on the peer card into [T, E], and copies only the
/// reduced [T, E] sum back to `acc_dst` on the main card.
class StqPeerPrefill {
public:
    struct Dims {
        int main_device = 0;
        int peer_device = 0;
        int64_t n_embd = 0;
        int64_t n_ff = 0;
        int max_tokens = 0;
        int64_t max_rows = 0;
        uint64_t max_blob_bytes = 0;
        uint64_t peer_reserve_bytes = 0;
    };

    struct Expert {
        const uint8_t* blob = nullptr;
        bool on_peer = false;
        kernels::NativeExpertLayout L{};
        uint64_t ebytes = 0;
        const int32_t* tok = nullptr;
        const int32_t* pair = nullptr;
        int n = 0;
    };

    static uint64_t min_reserve_bytes(const Dims& d);

    StqPeerPrefill();
    ~StqPeerPrefill();
    StqPeerPrefill(const StqPeerPrefill&) = delete;
    StqPeerPrefill& operator=(const StqPeerPrefill&) = delete;

    bool open(const Dims& dims, std::string& err);
    void close();
    bool is_open() const;

    /// Launches one layer's peer experts asynchronously. `acc_dst` on main card receives the reduced [n_tokens, n_embd] sum.
    bool run(const float* x_main, const uint16_t* x_f16_main, const float* w_main, int64_t w_count, int n_tokens,
             const std::vector<Expert>& experts, float* acc_dst, void* main_stream, std::string& err);

    /// Orders `main_stream` behind the peer card's reduced [T, E] copy into `acc_dst`.
    bool join(void* main_stream, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace basalt::models::xing41
