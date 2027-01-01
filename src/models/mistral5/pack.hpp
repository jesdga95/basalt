// src/models/mistral5/pack.hpp - the Mistral 5 .basalt pack as the loader sees it: geometry from the meta's gguf_kv, the
// tensor table and the experts layout (tools/convert/checkpoint_mistral5.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <new>

namespace basalt::models::mistral5 {

/// The numbers of the tensor types a pack stores.
constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeMxfp4 = 39, kTypeMxfp8 = 46;
/// Bytes of an MXFP8 matrix [rows][K] (K a multiple of 128): per 128 values 4 UE8M0 scales, then 128 E4M3 codes.
inline uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

/// A sublayer's mixer, by the pattern's letter: M a DeltaProduct, * a sparse attention, - a dense MLP.
enum class Kind : int { Gdp, Sdsa, Mlp };

/// One block of the forward: a mixer (with its shortcut MoE when the pattern follows it with E) or a dense MLP. `layer` is
/// the sublayer index the pack names its tensors by (blk.<layer>.*).
struct Block {
    int layer = 0;
    int mixer = 0;  ///< the number of its mixer, or of the one before an MLP
    Kind kind = Kind::Gdp;
    int moe = -1;   ///< the MoE layer's index among the experts' layers (-1: none)
};

struct Geometry {
    std::string pattern;
    std::vector<Block> blocks;
    int n_embd = 0, n_ff = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    // SDSA
    int n_head = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, top_k = 2048;
    float idx_eps = 1e-6f;
    // GDP
    GdpShape gdp;
    // the wide residual
    float max_forget = 0.1f;
    // MoE
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_latent = 0, n_moe = 0;
    float routed_scale = 1.f, clamp = 16.f;
    // MTP
    int mtp_layers = 0, mtp_depth = 0;
    // vision
    bool vision = false;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 0, v_image = 0, v_merge = 0;
    float v_theta = 10000.f;
    int img_token = 10, img_break = 12, img_end = 13;
    int adapter_rank = 0;   ///< the highest rank an adapter has at a place; 0: the start has none

    int sdsa_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Sdsa;
        return n;
    }
    int gdp_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Gdp;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per MoE layer, the MTP block's last when it has one
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Bytes of host staging for tensors read whole and then split between tensor-parallel cards.
inline uint64_t ksplit_staging_bytes(const Pack& pack, bool mtp) {
    uint64_t bytes = 0;
    const auto add = [&](const std::string& name) {
        if (const TensorRef* t = pack.find(name)) bytes += t->bytes;
    };
    for (const Block& b : pack.geo.blocks) {
        const std::string p = "blk." + std::to_string(b.layer) + ".";
        if (b.kind == Kind::Mlp) {
            add(p + "ffn_down");
            continue;
        }
        add(p + (b.kind == Kind::Gdp ? "gdp_out" : "attn_out"));
        if (b.moe >= 0) {
            add(p + "moe_lat_up");
            add(p + "shexp_down");
        }
    }
    if (mtp) {
        add("mtp.attn_out");
        add("mtp.moe_lat_up");
        add("mtp.shexp_down");
    }
    return bytes;
}

/// Append to a host staging buffer, reporting allocation failure instead of throwing out of model planning.
inline bool append_kshard_stage(std::vector<uint8_t>& buffer, uint64_t bytes, std::string& err) {
    if (bytes > buffer.max_size() - buffer.size()) {
        err = "tensor-mode K-split staging buffer is too large";
        return false;
    }
    try {
        buffer.resize(buffer.size() + (size_t) bytes);
    } catch (const std::bad_alloc&) {
        err = "cannot allocate tensor-mode K-split staging buffer";
        return false;
    }
    return true;
}


/// The blocks of a layer pattern (M, *, - and E letters); false with `err` on a letter or order this engine does not run.
bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Mistral 5 pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

// Expert cache admission policy and per-layer slot weights (28 routed layers, then the MTP block) shared by one-card
// ExpertTier and tensor-mode TpExpertStore.
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
constexpr float kLayerSlotWeights[29] = {1.412f, 1.412f, 1.412f, 1.265f, 1.353f, 1.294f, 1.0f,   0.971f, 1.088f, 0.824f,
                                         0.882f, 0.824f, 0.912f, 0.853f, 1.0f,   0.735f, 0.971f, 0.794f, 1.059f, 1.0f,
                                         0.941f, 0.735f, 0.794f, 0.794f, 0.824f, 0.824f, 0.971f, 1.059f, 1.9f};

}  // namespace basalt::models::mistral5
