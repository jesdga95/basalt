// src/core/peer_experts_internal.hpp - helpers and plan block shared by the peer experts translation units.
#pragma once

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/peer_experts.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

// The peer experts' own helpers, plan block and state: their namespace keeps these names apart from the same names in
// core's other files.
namespace peer_experts_detail {

extern int64_t g_cap;   // entries per layer: MAXT tokens x up to 16 routed experts, unless the model asks for more

size_t scratch_bytes(int64_t n_ff);

constexpr int64_t kMetaMax = 1280;      // the most entries a tier can be asked to take (set_capacity): the widest batch window's rows times the experts a row uses

// Host and device see the same packed plan. The peer can queue its copy before the routing
// decision because both sides know the window capacity (tokens x top-k), even for an empty
// share. Only the count and the live prefixes change when the host raises the word.
struct Meta {
    unsigned long long* ptr;
    int32_t *start, *dst, *tok, *count, *out_row;
    uint32_t *vec_off, *dn_off;  // STQ/EXL3 v8 only
    int32_t *gu_idx, *d_idx;
    int base_words, full_words;

    // The base has two words per pointer, four index arrays, one terminal start, and three counts (groups, entries, signal).
    static constexpr int words(int64_t cap) { return (int) (6 * cap + 4); }
    static constexpr int stq_words(int64_t cap) { return words(cap) + (int) (4 * cap); }

    Meta(void* block, int64_t cap)
        : ptr(static_cast<unsigned long long*>(block)),
          start(reinterpret_cast<int32_t*>(ptr + cap)), dst(start + cap + 1), tok(dst + cap),
          count(tok + cap), out_row(count + 3),  // group count, entry count, optional P2P signal, then compact -> dst row
          vec_off(reinterpret_cast<uint32_t*>(out_row + cap)), dn_off(vec_off + cap),
          gu_idx(reinterpret_cast<int32_t*>(dn_off + cap)), d_idx(gu_idx + cap),
          base_words(words(cap)), full_words(stq_words(cap)) {}
};
constexpr size_t kMetaBytes = Meta::stq_words(kMetaMax) * sizeof(uint32_t);

/// Switches the calling thread to `dev` and back.  The engine's own thread lives on device 0.
struct On {
    int prev = 0;
    explicit On(int dev) { cudaGetDevice(&prev); if (prev != dev) cudaSetDevice(dev); }
    ~On() { int cur = 0; cudaGetDevice(&cur); if (cur != prev) cudaSetDevice(prev); }
};

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    // The code and the device are named, not just the string: a refused stream here is often a failure deferred
    // from the host-pin phase that ran before it, and which card refused is the first fact in a multi-peer report.
    int at = -1;
    if (cudaGetDevice(&at) != cudaSuccess) at = -1;   // unknown if the query itself failed on a poisoned context
    err = std::string("peer experts: ") + what + ": " + cuda_error_text(e) + " (code " +
          std::to_string((int) e) + "), device " + std::to_string(at);
    // Drain the thread-local sticky error once it has been captured into `err` so failed peer setup does not
    // poison subsequent CUDA calls on other devices.
    (void) cudaGetLastError();
    return false;
}

}  // namespace peer_experts_detail
using namespace peer_experts_detail;

}  // namespace basalt::core
