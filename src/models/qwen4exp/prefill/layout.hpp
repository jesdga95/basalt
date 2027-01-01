#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include <vector>

namespace basalt::prefill::detail {

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; return nullptr; }
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// Which layers' experts go through MMQ (both weight types covered; the Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
static_assert(STAGE >= 2 * MMQ_GROUP, "the staging ring holds two groups");
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// A group buffer's down part ends in MMQ_GROUP 16-byte slots after its zeroed tail: each NVFP4 expert's FP32 scale
// tail {s_gate, s_up, s_down, 0}, gathered with it and applied in mmq::swiglu.
constexpr size_t MMQ_SCALES = (size_t) MMQ_GROUP * 16;
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
    // MXFP8 experts at N x FF (gate, up and down): the FP8 block-scaled tensor cores at every chunk size (expert_mx8.cpp)
    bool mx8_any = false;
    std::vector<char> mx8;                     // per layer
    // STQ-PAIR1 experts at N x FF: fused on-the-fly FP16->FP16 block-MMA kernels at every chunk size (expert_stq.cpp)
    bool stq_any = false;
    std::vector<char> stq;                     // per layer
};

// A chunk shorter than this leaves most expert tiles nearly empty and the per-expert launches dominate: MMQ is faster.
constexpr int64_t FP4_MIN_TOKENS = 1024;
// Launch row cap for PeerShare's intermediate buffers on the peer card: capping per-launch rows bounds peer scratch
// VRAM even when T_max spans all routed-only chunk sizes up to kStreamAllMinPeer - 1.
constexpr int64_t kPeerLaunchRowsMax = 1024;
// Longest chunk size for which prompt-split defers to CUDA0 + PeerShare instead of splitting layers across cards
// (kept below kSplitMinChunk so layer-split prompt pipelining is unchanged).
constexpr int64_t kPeerSplitDeferMax = 2559;
constexpr size_t al256(size_t v) { return (v + 255) & ~(size_t) 255; }

struct Fp4Ptrs {
    uint8_t *a4x, *a4h;
    float *gsx, *gsh;
    int32_t *toh, *rel;
};
struct Fp4FusedPtrs {
    uint8_t *a4x, *a4h;
    float *gsx, *gsh;
    void* grp;
    int32_t *tile_off, *blk_off, *blk_gate;
};
// Where the FP4 path's tables sit in Xq (the layer's token planes) and Hq (a group's H), as moe_bufs sized them.

// The MXFP8 path's buffers (moe_bufs): the tokens' activation planes in Xq, the products' FP32 H [T * K][FF] in H, its
// activation planes then the blob table and block plan in Hq, the GPU grouping tables in GU.
struct Mx8Ptrs {
    void* xa;
    float* hf;
    void* ha;
    unsigned long long* blobs;
    int32_t* blk_off;
    void* grp;
};
Mx8Ptrs mx8_ptrs(void* xq, float* h, void* hq, void* gu, int64_t T);

// The fused STQ-PAIR1 path's buffers (moe_bufs): bounded tile-major scratch in Xq, optional FP32 H for routed adapters
// in H, and the GPU grouping tables in GU.
struct StqPtrs {
    void* scratch;
    float* hf;
    void* grp;
    int64_t cap_rows;
};
StqPtrs stq_ptrs(void* xq, float* h, void* gu, int64_t T);

const MmqPlan& mmq_plan();
float* grp_scales(uint8_t* grp_d);
/// The dense STQ-Trellis (meta.dense_stq) tensors of this card's weight table whose layer lies in [lb, le) - and,
/// at lb == 0, the ones outside every layer (a tensor outside every layer goes with CUDA0) - as their bounds
/// (StqBounds): the widest input, output rows and gate/up rows among them.  Host only, once at init.
StqBounds stq_scan(const core::WeightTable& wt, int64_t lb, int64_t le);
void take_stage(Alloc& o, const core::SessionState& ss, const basalt::kernels::QsaShapes& s,
                basalt::kernels::KvHostPools& st, bool& ok);
basalt::kernels::QsaAttnPools pools_of(const basalt::kernels::KvHostPools& h, const int32_t* table);
uint64_t gdn_set_bytes(size_t T, bool native_dense, bool gdn_lora);
// `gdn_lora`: the GDN LoRA route's staging (see `gdn_lora_staging` in layout.cpp): the products and
// the norm's rows FP32 instead of their BF16 images, plus the FP16 rows its out projection quantizes.
uint64_t hc_set_bytes(size_t T, bool hc_bf16, uint64_t moe_bytes);
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const basalt::kernels::QsaShapes& s, bool lora, bool o);
// `sh_lora`: the shared-expert LoRA route's staging (see `sh_lora_staging` in layout.cpp: the q8_1
// plane and the FP32 span of the down product's rows instead of their BF16 image).
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, bool fp4_fused = false, bool sh_lora = false);
bool fused_layout(size_t T, bool src);
bool fp4_fused_layout(size_t T, bool src);
bool fp4_pack();
size_t fp4_x_bytes(size_t tokens, int64_t ne);
size_t fp4_h_bytes(size_t rows);
bool fp4_every_layer();
size_t group_rows_cap(size_t T);
Fp4Ptrs fp4_ptrs(void* xq, void* hq, int64_t T, int64_t n_expert);
Fp4FusedPtrs fp4_fused_ptrs(void* xq, void* hq, void* gu, int64_t T, int64_t n_expert);

}  // namespace basalt::prefill::detail
