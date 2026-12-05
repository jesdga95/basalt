#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
class LoadPlan;
class ModelFile;

/// Opt-in native output projection. Uploads unchanged GGUF blocks once at startup and owns its
/// activation scratch. The normal canonical head remains available for numerical A/B comparisons.
/// Any type the native MMVQ takes (Q5_K in the Q2_0 / IQ3_XXS files, IQ4_XS in IQ2_XS).
/// `load` takes the model's shards (basalt::gguf_split_paths): the architecture is checked on the first, the
/// tensor is read from the shard that holds it.
class NativeHead {
public:
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    /// Allocates the head and queues its rows' read in `reads` (the caller's pass places them).
    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err);
    /// The pack's head_i8 section (int8 rows rounded once from the BF16 head) into the W8A8 plane; after `load`. A pack
    /// without the section leaves i8() null.
    bool load_i8(const ModelFile& mf, LoadPlan& reads, std::string& err);
    /// Once the rows have landed: the forms some kernels read are made from them (a Q8_0 head's bit planes, a Q6_K
    /// head's 2-bit copy).
    bool finish(std::string& err);
    /// The bytes `load` uploads for `output.weight`, from the GGUF headers only.
    static bool plan_bytes(const std::vector<std::string>& shards, uint64_t& out, std::string& err);
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr; }
    /// The GGUF blocks, for the verify window's multi-column head.
    const void* weights() const { return weights_; }
    int type() const { return type_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }
    /// A Q6_K head's 2-bit copy for the verify window's two-stage head (q6k_vhead); null for other types or when it
    /// did not fit.
    const void* vproxy() const { return vproxy_; }
    /// A Q8_0 head held as bit planes (q80_vhead.hpp): weights() is in that layout for every reader.
    bool planes() const { return planes_; }
    /// The pack's row-scaled int8 head for the W8A8 verify head (prefill/i8_gemm.hpp's plane): codes [n_out][n_in]
    /// then FP32 row scales; null without the pack's head_i8 section.
    const void* i8() const { return i8_; }

    /// A matrix of the pack's fp8 section (ninfer's row-scaled FP8: E4M3FN codes [out][in], BF16 scale words [out]).
    struct Fp8Mat {
        const uint8_t* codes = nullptr;
        const uint16_t* scales = nullptr;
        int out = 0, in = 0;
    };
    /// The pack's fp8 section on the device (the output head `lm_head`; per layer `shexp_gate_up.L`, gate and up
    /// stacked, and `shexp_down.L`); a pack without it loads nothing.
    bool load_fp8(const ModelFile& mf, LoadPlan& reads, std::string& err);
    /// `name`'s matrix, or null (no fp8 section, or no such entry).
    const Fp8Mat* fp8(const std::string& name) const;

private:
    void* weights_ = nullptr;
    void* vproxy_ = nullptr;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    bool planes_ = false;
    void* i8_ = nullptr;
    void* fp8_ = nullptr;
    std::vector<std::pair<std::string, Fp8Mat>> fp8_mats_;
};

/// `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token.  The rows of the lowest ids (the byte-level BPE gives the most frequent tokens the
/// lowest ids) also have a VRAM copy, `kHotRows` of them, which the gathers read instead: it is allocated before the
/// expert cache is sized, so it comes out of that cache.  `embed_row`, the verify window and the MTP drafter use it
/// instead of the canonical table when it is set (`set_native_embed`).
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    /// The table in pinned host memory (or VRAM) and its hot rows' copy, read in the caller's pass (`reads`).
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err);
    /// Rows for device token ids.
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
    /// One row for a host token id.
    void gather_one(int64_t token, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// Rows with a VRAM copy (0: none), and its bytes.
    int64_t hot_rows() const { return n_hot_; }
    uint64_t hot_bytes() const { return (uint64_t) n_hot_ * row_; }
    static constexpr int64_t kHotRows = 8192;

private:
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    void* hot_ = nullptr;
    int hot_device_ = -1;   ///< the device that holds hot_; the other devices read every row from the mapped table
    int64_t n_hot_ = 0;
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace basalt::core
