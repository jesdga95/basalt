#pragma once

#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/clock.hpp"
#include <algorithm>
#include <cstring>
#include <string>

namespace basalt::core::verify_detail {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/// Whether the penalties change any score of a row that has a history.
inline bool penalized(const basalt::kernels::SamplerParams& sp) {
    return sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
}

// A bias or a penalty can bring up a token outside the head's exact shortlist, even on a greedy row.
inline bool needs_exact_head(const basalt::kernels::SamplerParams& sp, int vocab, bool sampled) {
    using namespace basalt::kernels;
    return sp.logit_bias != nullptr || penalized(sp) || (sampled && sampler_list_len(sp.top_k, vocab) > kSamplerNarrowMax);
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

// ---- the dense STQ-Trellis projections (meta.dense_stq) of a window ----------------------------------------
// A row's dense STQ-Trellis form as the decode kernel's matrix: false when the row has none.
inline bool stq_mat_of(const WeightRef& r, basalt::kernels::StqDenseMat& m) {
    if (!r.has_stq()) return false;
    m.trellis = r.stq_trellis;
    m.suh = r.stq_suh;
    m.svh = r.stq_svh;
    m.rows = r.ne1;
    m.K = r.ne0;
    m.rate_n = r.stq_rate_n;
    m.window = r.stq_window;
    return true;
}

// A window's dense STQ projection: stq_dense_gemm in chunks of the scratch's rows (the kernel takes at most
// max_rows at a time, and every chunk's rows are the single-token kernel's arithmetic, bitwise).  The FP32 input
// rows are n wide (ne0), the output rows n_out wide (ne1).  False with `err` when the kernel refuses the call.
inline bool stq_gemm_chunked(const basalt::kernels::StqDenseMat& m, const float* x, float* y, int64_t ne0, int64_t ne1,
                             int n, const basalt::kernels::StqDecodeScratch& sc, void* stream, std::string& err) {
    if (m.trellis == nullptr || m.suh == nullptr || m.svh == nullptr) {
        err = "verify: the dense STQ form is incomplete";
        return false;
    }
    if (sc.max_rows <= 0) {
        err = "verify: the dense STQ decode scratch is not sized";
        return false;
    }
    for (int t0 = 0; t0 < n; t0 += sc.max_rows) {
        const int nt = std::min(sc.max_rows, n - t0);
        try {
            basalt::kernels::stq_dense_gemm(m, x + (size_t) t0 * ne0, false, y + (size_t) t0 * ne1, ne1, nt, sc, stream);
        } catch (const std::exception& e) {
            err = std::string("verify: dense STQ gemm: ") + e.what();
            return false;
        }
    }
    return true;
}

// A window's dense STQ MLP (fused gate + up + SwiGLU + down): stq_dense_mlp in the same chunks.  The input rows
// are gate.K wide, the output rows down.rows wide.
inline bool stq_mlp_chunked(const basalt::kernels::StqDenseMat& gate, const basalt::kernels::StqDenseMat& up,
                            const basalt::kernels::StqDenseMat& down, const float* x, float* y, int n,
                            const basalt::kernels::StqDecodeScratch& sc, void* stream, std::string& err) {
    if (gate.trellis == nullptr || up.trellis == nullptr || down.trellis == nullptr) {
        err = "verify: the dense STQ form is incomplete";
        return false;
    }
    if (sc.max_rows <= 0) {
        err = "verify: the dense STQ decode scratch is not sized";
        return false;
    }
    for (int t0 = 0; t0 < n; t0 += sc.max_rows) {
        const int nt = std::min(sc.max_rows, n - t0);
        try {
            basalt::kernels::stq_dense_mlp(gate, up, down, x + (size_t) t0 * gate.K, false, y + (size_t) t0 * down.rows,
                                           down.rows, nt, sc, stream);
        } catch (const std::exception& e) {
            err = std::string("verify: dense STQ mlp: ") + e.what();
            return false;
        }
    }
    return true;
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
double card_bandwidth(int dev);

}  // namespace basalt::core::verify_detail
