// src/models/museglimmer/pack.hpp - the Muse Glimmer .basalt pack as the loader sees it: geometry from the meta's gguf_kv
// and the tensor table (tools/convert/checkpoint_museglimmer.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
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
    int k2 = 0;                      ///< dense EXL3 (mul1) half-bit-rate k2, 0 for other types
    int n_parts = 1;                 ///< dense EXL3 suh parts: 4 for attn_qgkv (q, attn-gate, k, v), else 1
};

/// A dense STQ-Trellis matrix as the loader sees it: PAIR1 (k2 == 0) in the `stq` section, trellis pair-major
/// [rows/32][K/16][2][rate_n] u16; or dense EXL3 mul1 (k2 > 0) in the `exl3` section, trellis pair-major
/// [rows/32][K/16][2][4 k2] u32 (two output tiles per (pb, kt) entry, NOT flat [rows/16][K/16] order); both
/// followed by n_parts suh[K] fp16 vectors (1, or 4 for attn_qgkv) and svh[rows] fp16.
struct StqMat {
    const uint8_t* blob = nullptr;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;   ///< PAIR1 codeword width: 16 (any rate) or 18 (W18, rates 44..64); 16 for dense EXL3
    int k2 = 0;
    int n_parts = 1;                 ///< dense EXL3 suh parts: 1, or 4 for attn_qgkv (q, attn-gate, k, v); PAIR1 is 1
    int part_end[4] = {};            ///< cumulative row end per part (n_parts == 1: {rows} unset here)
    uint64_t bytes = 0;
    const uint8_t* trellis() const { return blob; }
    uint64_t trellis_bytes() const { return k2 ? (uint64_t) rows * K * k2 / 16 : (uint64_t) rows * K * rate_n / 128; }
    const uint16_t* suh() const { return (const uint16_t*) (blob + trellis_bytes()); }
    /// Part `i`'s suh vector: suh() + i*K fp16, parts in order q, attn-gate, k, v (i < n_parts).
    const uint16_t* suh_part(int i) const { return suh() + (size_t) i * (size_t) K; }
    const uint16_t* svh() const { return (const uint16_t*) (blob + trellis_bytes() + 2 * (uint64_t) n_parts * (uint64_t) K); }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    bool has_stq = false;            ///< dense trellis present: a PAIR1 tensor in `stq`, or a dense EXL3 tensor in `exl3`
    bool has_stq_trunk = false;      ///< at least one STQ_PAIR1 tensor outside `dflash.*`
    bool has_stq_drafter = false;    ///< at least one STQ_PAIR1 tensor under `dflash.*`
    bool drafter_blas = true;        ///< whether any drafter prompt context projection (fc, k, v) needs NVFP4/cuBLAS
    bool mx8 = false;                ///< an 8-bit pack: the text matrices are MXFP8 (text_table, from the embedding's type)

    /// Whether the text trunk holds STQ_PAIR1 tensors (also true when a synthetic pack sets `has_stq` directly).
    bool stq_trunk() const { return has_stq_trunk || (has_stq && !has_stq_drafter); }
    bool stq_drafter() const { return has_stq_drafter; }

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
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
/// k2 (> 0) when the pack's lm head is a dense EXL3 tensor (output.weight type 224+k2), else 0.
inline int dense_exl3_head_k2(const Pack& p) {
    const TensorRef* t = p.find("output.weight");
    return t ? basalt::kernels::cpu::dense_exl3_k2(t->type) : 0;
}
/// Whether the pack holds any dense EXL3 (mul1) tensor.
inline bool has_dense_exl3(const Pack& p) {
    for (const auto& [name, t] : p.tensors)
        if (basalt::kernels::cpu::dense_exl3_k2(t.type) > 0) return true;
    return false;
}
/// Whether the pack's lm head (output.weight) is a dense trellis matrix: dense EXL3 (type 224+k2) or STQ_PAIR1.
inline bool dense_head(const Pack& p) {
    const TensorRef* t = p.find("output.weight");
    if (!t) return false;
    int n = 0;
    return basalt::kernels::cpu::dense_exl3_k2(t->type) > 0 || stq_pair_type(t->type, n);
}
/// The pack's weight-format label for the load log (dense EXL3 + NVFP4, STQ_PAIR1 + NVFP4, MXFP8, or NVFP4).
inline const char* pack_fmt_name(const Pack& p) {
    if (p.mx8) return "MXFP8";
    if (has_dense_exl3(p)) return "EXL3 dense mul1 + NVFP4";
    return p.has_stq ? "STQ_PAIR1 + NVFP4" : "NVFP4";
}
/// Bytes of a dense EXL3 (mul1) blob: pair-major trellis [rows/32][K/16][2][4 k2] u32, suh parts (n_parts x K fp16),
/// then svh[rows] fp16.
inline uint64_t dense_exl3_blob_bytes(int64_t rows, int64_t K, int k2, int n_parts = 1) {
    return (uint64_t) rows * (uint64_t) K * (uint64_t) k2 / 16 +
           2 * ((uint64_t) n_parts * (uint64_t) K + (uint64_t) rows);
}

/// Whether a dense EXL3 tensor is the stacked attention q/gate/k/v projection (`blk.<l>.attn_qgkv.weight`).
inline bool dense_exl3_is_qgkv(const std::string& name) {
    static const char kSuffix[] = ".attn_qgkv.weight";
    const size_t n = sizeof(kSuffix) - 1;
    return name.size() > n && name.compare(name.size() - n, n, kSuffix) == 0;
}
/// Whether the pack holds a dense EXL3 `attn_qgkv` with n_parts == 4: the only matrix that needs four prompt
/// activation slots (q, attn-gate, k, v). False for PAIR1 packs and for dense EXL3 trunks without it.
inline bool dense_attn4(const Pack& p) {
    for (const auto& [name, t] : p.tensors)
        if (basalt::kernels::cpu::dense_exl3_k2(t.type) > 0 && dense_exl3_is_qgkv(name) && t.n_parts == 4) return true;
    return false;
}
/// Dense EXL3 part boundaries must be multiples of 256 rows: the MXFP8 prompt path's TMA tile is 256 rows and picks one
/// activation slot per tile from its first row (mx_slot_of), so a part boundary at 128 mod 256 could not be served by a
/// 256-row tile. qd and kd are multiples of 128 (head dim), so this excludes odd n_head / n_kv geometries for attn_qgkv.
inline constexpr int kDenseExl3PartAlign = 256;
/// Dense EXL3 per-part rule: n_parts in {1, 4}; an attn_qgkv tensor must be n_parts == 4 with rows == 2*qd + 2*kd,
/// K == E and qd, kd multiples of kDenseExl3PartAlign; every other dense EXL3 tensor must be n_parts == 1. Returns ""
/// when valid, else the reason.
inline std::string dense_exl3_parts_error(const std::string& name, int n_parts, int64_t rows, int64_t K, int64_t E,
                                          int64_t qd, int64_t kd) {
    if (n_parts != 1 && n_parts != 4) return name + ": dense EXL3 n_parts must be 1 or 4";
    if (dense_exl3_is_qgkv(name)) {
        if (n_parts != 4) return name + ": attn_qgkv requires n_parts == 4";
        if (rows != 2 * qd + 2 * kd) return name + ": attn_qgkv rows " + std::to_string(rows) + " != 2*qd+2*kd";
        if (K != E) return name + ": attn_qgkv K " + std::to_string(K) + " != n_embd";
        if (qd % kDenseExl3PartAlign != 0 || kd % kDenseExl3PartAlign != 0)
            return name + ": attn_qgkv part boundaries qd " + std::to_string(qd) + " / kd " + std::to_string(kd) +
                   " are not multiples of " + std::to_string(kDenseExl3PartAlign) + " rows";
    } else if (n_parts != 1) {
        return name + ": only attn_qgkv may carry n_parts == 4";
    }
    return {};
}
/// Expected cumulative part row ends of a dense EXL3 matrix with `n_parts` parts and `rows` rows.
inline void dense_exl3_part_ends(const std::string& name, int n_parts, int64_t rows, int64_t qd, int64_t kd,
                                 int part_end[4]) {
    for (int i = 0; i < 4; ++i) part_end[i] = 0;
    if (n_parts > 1 && dense_exl3_is_qgkv(name)) {
        part_end[0] = (int) qd;
        part_end[1] = (int) (2 * qd);
        part_end[2] = (int) (2 * qd + kd);
        part_end[3] = (int) (2 * qd + 2 * kd);
    } else {
        part_end[0] = (int) rows;
    }
}
/// Checks a dense EXL3 tensor (`t`, k2 > 0) of shape [rows][K] against the geometry, the part rule and a `dst_cap`-byte
/// destination; the reason when malformed, else "".
std::string dense_exl3_tensor_error(const Geometry& g, const std::string& name, const TensorRef* t, int k2, int64_t rows,
                                    int64_t K, uint64_t dst_cap);
/// Adds a placeholder dense lm-head tensor to `p` so scratch sizing covers vocab_rows for a dense head (EXL3 or PAIR1).
void add_dense_head(Pack& p);
/// Fills a StqMat's dense EXL3 fields for a blob staged at `dev` (suh parts in order q, attn-gate, k, v).
void dense_exl3_stq_mat(const Geometry& g, const std::string& name, const TensorRef* t, int k2, int64_t rows, int64_t K,
                        const void* dev, StqMat& stq);
/// Bytes of an MXFP8 matrix [rows][K] (K a multiple of 128): per 128 values 4 UE8M0 scales, then 128 E4M3 codes.
inline uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

/// The text model's weight format from the tensor table (`p.geo` and `p.tensors` read): `p.mx8` when the embedding is
/// MXFP8. An 8-bit pack must then hold every text matrix as MXFP8 of the geometry's shape (the gate and up projections
/// stacked as ffn_gate_up) and none of an NVFP4 pack's tensor scales, input scales, separate gate or up, or STQ
/// tensors: false with the first offender in `err`. Any other pack is left to the loader.
bool text_table(Pack& p, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Muse Glimmer pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::museglimmer
