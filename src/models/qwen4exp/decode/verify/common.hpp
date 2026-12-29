#pragma once

#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/clock.hpp"
#include <algorithm>
#include <cstring>
#include <string>

namespace basalt::core::verify_detail {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// A bias can promote a token outside the head's exact shortlist, even on a greedy row.
inline bool needs_exact_head(const basalt::kernels::SamplerParams& sp, int vocab, bool sampled) {
    using namespace basalt::kernels;
    return sp.logit_bias != nullptr || (sampled && sampler_list_len(sp.top_k, vocab) > kSamplerNarrowMax);
}

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

inline bool mapped(size_t bytes, void** h, void** d, const char* buffer = nullptr, std::string* err = nullptr,
                   bool* pin_oom = nullptr) {
    // The peer card writes its rows here, so only peer mappings need to be portable.
    const unsigned flags = cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0);
    cudaError_t status = cudaHostAlloc(h, bytes, flags);
    if (pin_oom) *pin_oom = status == cudaErrorMemoryAllocation;
    const char* api = "cudaHostAlloc";
    if (status == cudaSuccess) {
        std::memset(*h, 0, bytes);
        api = "cudaHostGetDevicePointer";
        status = cudaHostGetDevicePointer(d, *h, 0);
    }
    if (status == cudaSuccess) return true;
    if (err && buffer) {
        *err = std::string("verify: mapped staging allocation failed: ") + api + "(" + buffer + ", " +
               std::to_string(bytes) + " bytes): " + cudaGetErrorName(status) + " (" + std::to_string((int) status) +
               "): " + cudaGetErrorString(status);
    }
    return false;
}

inline basalt::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    return s;
}

inline const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

inline bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively";
        return false;
    }
    return true;
}

// A QSA projection may be a native quantized matrix or a resident BF16 one.  The latter is read through the
// same BF16 GEMV as the indexer and router; it has no native GGUF blocks.
inline bool native_or_bf16_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data != nullptr || (w->kind == WeightKind::Bf16InF32 && w->data != nullptr)) return true;
    err = "verify: " + name + " is neither served natively nor a BF16 matrix";
    return false;
}

// The commit graph is two launches, its GDN part from 32 persistent blocks so it trickles beside the draft instead of
// filling the card
constexpr int kCommitBlocks = 32;
// where every expert is resident: no expert copies or peer rows wait beside it, so twice as many
constexpr int kCommitBlocksResident = 64;
// the blocks of a window's GDN commit: few enough that the drafts beside it find SMs free
constexpr int kCommitSegBlocks = 128;
// the segment tables reach the device as int32 words (copy_i32_from_mapped): a row's words follow its struct's size
constexpr int64_t kSegRowWords = (int64_t) (sizeof(basalt::kernels::SegRow) / sizeof(int32_t));
constexpr int64_t kQsaSegWords = (int64_t) (sizeof(basalt::kernels::QsaSeg) / sizeof(int32_t));
static_assert(sizeof(basalt::kernels::SegRow) % sizeof(int32_t) == 0 && sizeof(basalt::kernels::QsaSeg) % sizeof(int32_t) == 0,
              "a segment table row is whole int32 words");
extern bool g_commit_async;
void note_fallback(const char* what, int a, int b);
/// Where layer 0's GDN state of session `s` would be: a stage's session holds its own layers' only (SegRow::gdn).
inline float* gdn_layer0(const ModelGeometry& g, const SessionState& s) {
    const uint64_t floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    return (float*) ((uintptr_t) s.gdn_state - (uintptr_t) s.gdn_ord0 * floats * sizeof(float));
}
// a batch window's GDN layers run the segmented split recurrence, where a one-row segment writes its state back in place
// and its commit is the conv history alone; Flash-Next's width keeps its own batch path
inline bool batch_gdn_in_place(int64_t n_embd) { return n_embd == 2048; }
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s);
bool dense_proj_weight(int bit, const WeightRef& w, const void* xq, const float* xf, float* y, int n_in, int n_out,
                       int n, void* s, const std::string& name, std::string& err);
double card_bandwidth(int dev);

}  // namespace basalt::core::verify_detail
