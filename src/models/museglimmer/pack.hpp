// src/models/museglimmer/pack.hpp - the Muse Glimmer .basalt pack as the loader sees it: geometry from the meta's gguf_kv
// and the tensor table (tools/convert/checkpoint_museglimmer.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// The DFlash 2 drafter's shape (meta.gguf_kv museglimmer.dflash.*, checkpoint_museglimmer_drafter.py); layers 0: the pack
/// has none.
struct DraftGeometry {
    int layers = 0, block = 0, mask_id = 0, n_head = 0, n_kv = 0, hd = 0, n_ff = 0, window = 0;
    int conv_kernel = 0, conv_group = 0, rank = 0, top_k = 0;
    float eps = 1e-5f, rope_base = 0.f;
    std::vector<int> targets;   ///< the target layers whose outputs it reads, in its fc's order
};

/// Rows of a prompt chunk (prompt.hpp) at most, and of one where the larger chunk's buffers would push KV off the card.
constexpr int kChunk = 4096, kSmallChunk = 2048, kMinChunk = 1024;

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 0, n_kv = 0, hd = 0, window = 0;
    float rms_eps = 1e-5f, post_eps = 1e-8f, q_scale = 1.f, rope_base = 5e5f, out_mult = 1.f, softcap = 0.f;
    int image_token = -1;
    int64_t context_length = 0;
    std::vector<bool> swa;                        ///< per layer: a sliding-window layer (else global, no rotary positions)
    DraftGeometry draft;                          ///< the pack's drafter (draft.layers 0: none)
    int chunk = kChunk;                           ///< a start's prompt chunk (kMinChunk to kChunk): its rings hold the window and one
    int adapter_rank = 0;                         ///< the highest rank of a start's adapters (at least 1); 0: it has none

    /// Layer l's attention shape: a window layer rotates every pair, a global layer none.
    LayerShape shape(int l) const {
        LayerShape s;
        const bool w = swa[(size_t) l];
        s.n_head = n_head;
        s.n_kv = n_kv;
        s.hd = hd;
        s.rot = w ? hd / 2 : 0;
        s.window = w ? window : 0;
        return s;
    }
    /// The vocabulary's rows as the embedding and head hold them (whole 128-row tiles: an 8-bit pack pads alike).
    int64_t vocab_rows() const { return ((int64_t) n_vocab + 127) / 128 * 128; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
    std::string section = "gguf";    ///< the pack section holding the tensor
    int rate_n = 0;                  ///< STQ_PAIR1 rate n (24..64 even), 0 for other types
};

/// Which of a text model's matrices are MXFP8, for sizing the scratch its two kinds of products take. From a bool: all of
/// them or none.
struct Mx8Use {
    bool any = false, all = false;   ///< some, or every one, of the text matrices is MXFP8
    bool fp4_dynamic = false;        ///< an NVFP4 MLP without static input scales (Pack::fp4_dynamic)
    constexpr Mx8Use(bool every = false) : any(every), all(every) {}
};

/// A dense STQ-Trellis (PAIR1) matrix as the loader sees it: one blob in the `stq` section,
/// trellis pair-major [rows/32][K/16][2][rate_n] uint16 followed by suh[K] and svh[rows] fp16.
struct StqMat {
    const uint8_t* blob = nullptr;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;   ///< codeword width: 16 (any rate) or 18 (W18, rates 44..64)
    uint64_t bytes = 0;
    const uint8_t* trellis() const { return blob; }
    const uint16_t* suh() const { return (const uint16_t*) (blob + (uint64_t) rows * K * rate_n / 128); }
    const uint16_t* svh() const { return (const uint16_t*) (blob + (uint64_t) rows * K * rate_n / 128 + 2 * (uint64_t) K); }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    bool has_stq = false;            ///< at least one STQ_PAIR1 tensor in the `stq` section
    bool has_stq_trunk = false;      ///< at least one STQ_PAIR1 tensor outside `dflash.*`
    bool has_stq_drafter = false;    ///< at least one STQ_PAIR1 tensor under `dflash.*`
    bool drafter_blas = true;        ///< whether any drafter prompt context projection (fc, k, v) needs NVFP4/cuBLAS
    // the text matrices' formats (text_table)
    bool mx8 = false;                ///< an 8-bit pack: the embedding, the head and every layer are MXFP8
    bool has_mx8 = false;            ///< at least one text matrix is MXFP8 (with `mx8` false: a mixed pack)
    bool has_nvfp4 = false;          ///< at least one text matrix is NVFP4
    bool embd_mx8 = false, head_mx8 = false;
    std::vector<bool> layer_mx8;     ///< per layer: its four matrices are MXFP8 (from attn_qgkv's type)
    bool fp4_dynamic = false;        ///< an NVFP4 layer has no static input scales: its prompt MLP scales every token's row

    /// Whether the text trunk holds STQ_PAIR1 tensors (also true when a synthetic pack sets `has_stq` directly).
    bool stq_trunk() const { return has_stq_trunk || (has_stq && !has_stq_drafter); }
    bool stq_drafter() const { return has_stq_drafter; }

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    /// Whether layer `l`'s matrices are MXFP8 (also true when a synthetic pack sets `mx8` directly).
    bool layer_is_mx8(int l) const { return mx8 || (l >= 0 && (size_t) l < layer_mx8.size() && layer_mx8[(size_t) l]); }
    Mx8Use mx8_use() const {
        Mx8Use u(mx8);
        u.any = mx8 || has_mx8;
        u.fp4_dynamic = fp4_dynamic;
        return u;
    }
};

/// Whether `type_id` is an STQ-PAIR1 dense type — 192..212 (W16, n 24..64) or 217..227 (W18, n 44..64) — and its
/// rate n (0 otherwise). The dense kernels' rates start at 24, so the W16 n16..22 ids (213..216) are not dense types.
inline bool stq_pair_type(int type_id, int& n) {
    if (type_id >= 192 && type_id <= 212) {
        n = 24 + 2 * (type_id - 192);
        return true;
    }
    if (type_id >= 217 && type_id <= 227) {
        n = 44 + 2 * (type_id - 217);
        return true;
    }
    return false;
}
/// Bytes of an STQ-PAIR1 blob: pair-major trellis plus suh[K] and svh[rows] fp16.
inline uint64_t stq_pair_blob_bytes(int64_t rows, int64_t K, int n) {
    return (uint64_t) rows * (uint64_t) K * (uint64_t) n / 128 + 2 * ((uint64_t) K + (uint64_t) rows);
}

/// The numbers of the tensor types a pack stores.
constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeNvfp4Planes = 45, kTypeMxfp8 = 46;
/// Bytes of an MXFP8 matrix [rows][K] (K a multiple of 128): per 128 values 4 UE8M0 scales, then 128 E4M3 codes.
inline uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

/// The text model's weight formats from the tensor table (`p.geo` and `p.tensors` read): the embedding, the head and each
/// layer are MXFP8 or not, each on its own. An MXFP8 one must hold its matrices as MXFP8 of the geometry's shape (a layer's
/// gate and up projections stacked as ffn_gate_up) and none of an NVFP4 one's tensor scales, input scales, separate gate or
/// up, or STQ tensors; another layer holds no MXFP8 matrix: false with the first offender in `err`. The other formats'
/// shapes are left to the loader.
bool text_table(Pack& p, std::string& err);

/// The text matrices' formats as the load log names them.
std::string text_format(const Pack& p);

/// Opens the pack and fills `p`. False with `err` when it is not a Muse Glimmer pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::museglimmer
