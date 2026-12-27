// src/models/hy4flash/dfly_internal.hpp - the DFly tensor layout, device weights and block runner (dfly.hpp).
#pragma once

#include "models/hy4flash/dfly.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/hy4flash/kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::hy4flash {

constexpr int kDflyBlock = 6;       ///< rows of a full block: the anchor and five masks
constexpr int kDflyDrafts = kDflyBlock - 1;
constexpr int kDflyMaxDrafts = 7;   ///< DFly2.1 predicts from the anchor and six mask rows
constexpr int kDflyMaxWindow = kMaxWindow;   ///< prompt lookup may exceed kDflyBlock
constexpr int kDflyTapRows = 16;    ///< rows of a window the tap keeps (the draft policy's widest window)
constexpr int kDflyMaxLayers = 8;

/// The drafter's shape: from the pack's meta.dfly2 (the checkpoint's `dfly_*` settings) and the tensors' shapes.
struct DflyDims {
    int layers = 0, E = 0, q_lora = 0, heads = 0, ffn = 0, hc_ffn = 0;
    int vocab = 0, mask_id = 0;
    bool gguf_q8 = false;   ///< native Q8_0 projections with separate K and V per head
    int gate_mlp_type() const { return gguf_q8 ? GGML_TYPE_Q8_0 : 2; }   ///< GGUF Q8_0 or Q4_0 from BF16
    int lc_rank = 0;   ///< zero for DFly2 hidden correction
    int max_drafts() const { return lc_rank ? kDflyMaxDrafts : kDflyDrafts; }
    int draft_count(int requested, int64_t pos, int64_t ctx) const {
        // Verification needs one row for the anchor, even when DFly2.1 predicts from that row.
        if (requested <= 0 || pos < 0 || pos >= ctx) return 0;
        return (int) std::min<int64_t>(std::min(requested, max_drafts()), ctx - pos - 1);
    }
    int query_rows(int n) const { return lc_rank ? n : n + 1; }
    int fusion_rows() const { return lc_rank ? 3 : 1; }
    int mask_rows() const { return query_rows(max_drafts()) - fusion_rows(); }
    std::string correction_prefix() const { return lc_rank ? "logit_correction." : "hidden_correction."; }
    int topk = 2048;                  ///< the target's selection width (dfly_target_index_topk)
    float rms_eps = 1e-5f, rope_base = 1e7f;
    std::vector<int> kv_layers;       ///< the target layer whose cache each draft layer reads
    std::vector<int> idx_layers;      ///< the target layer whose selection each draft layer reads
};

struct DflyTensor {
    uint64_t offset = 0, bytes = 0;   ///< absolute in the file
    std::vector<uint64_t> shape;      ///< outermost first
    bool q8 = false;                 ///< Q8_0 in the GGUF section, F32 otherwise
};

struct DflyPack {
    bool present = false;
    DflyDims dims;
    std::map<std::string, DflyTensor> tensors;   ///< by name without `model.dfly_layers.`
};

/// Reads meta.dfly2 (null or absent: present stays false) of a pack whose `dfly` section starts at `section_offset`;
/// offsets in the record are relative to it. False with `err` when the record is malformed.
bool parse_dfly_meta(const core::Json& dfly2, uint64_t section_offset, uint64_t section_bytes, DflyPack& out, std::string& err);

/// One device tensor. The GGUF section already has the device representation.
struct DflySpec {
    std::string name;
    std::vector<uint64_t> shape;
    bool f32 = false;   ///< an FP32 vector
    bool q8 = false;    ///< a Q8_0 projection
    bool q4 = false;    ///< a projection rounded to Q4_0 as it loads: the attention's gate and output and the MLP
    bool whole_rows() const { return !(q8 || q4) || (shape.size() >= 2 && shape.back() % 32 == 0); }
    core::Conv conversion(bool gguf_q8) const;
    uint64_t elems() const;
    uint64_t bytes() const { return q4 ? elems() / 32 * 18 : q8 ? elems() / 32 * 34 : elems() * (f32 ? 4 : 2); }   ///< on the card
};
/// Every tensor of a drafter of these dims.
std::vector<DflySpec> dfly_specs(const DflyDims& d);
/// Fills the dims the shapes carry (E, q_lora, heads, ffn, hc_ffn) from `tensors`, and checks every spec against them.
bool dfly_check_shapes(const std::map<std::string, DflyTensor>& tensors, DflyDims& d, std::string& err);

struct DflyLayer {
    const void *q_a, *q_b, *kv_a;                        // Q8_0
    const void *gate, *o, *mlp_gate, *mlp_up, *mlp_down;  // Q4_0 from BF16 or native Q8_0
    const void *k_b, *v_b;                               // split Q8_0 in GGUF
    const uint16_t* kv_b;                                // combined BF16 in safetensors
    const float *in_ln, *q_a_ln, *kv_a_ln, *post_proj_ln, *post_attn_ln, *sink;
};

/// Device weights on the head card. Only DFly2 screens drafts with a 2-bit copy of the head.
class DflyWeights {
public:
    ~DflyWeights();
    /// Device memory for every tensor of `dims` and the head's copy on the current device; `slot` then says where each goes.
    bool allocate(const DflyDims& dims, std::string& err);
    void* slot(const std::string& name) const;   ///< null for an unknown name
    uint64_t bytes() const { return bytes_; }
    /// Packs the screening copy once the target head is on the card.
    bool pack_screen(void* stream, std::string& err);

    DflyDims dims;
    std::vector<DflyLayer> layer;
    const void *eh_proj = nullptr, *hc_gate = nullptr, *hc_up = nullptr, *hc_down = nullptr;   // Q8_0
    const void* lc_out = nullptr;
    const float *slot_scale = nullptr, *gate1 = nullptr, *gate2 = nullptr;
    const float *enorm = nullptr, *hnorm = nullptr, *fuse_gate = nullptr, *hc_hidden_norm = nullptr, *hc_embed_norm = nullptr,
                *final_norm = nullptr, *conf_w = nullptr, *conf_b = nullptr;
    const void* head = nullptr;      ///< the shared target head, in its actual on-device format
    int head_type = GGML_TYPE_Q8_0;  ///< DFly2.1 can also share an IQ4_XS head
    void* head_screen = nullptr;     ///< its 2-bit copy (kernels/q80_screen.hpp)

private:
    std::map<std::string, void*> slots_;
    uint64_t bytes_ = 0;
    int device_ = -1;
};

/// The pack's drafter queued onto `reads` (file `file`, device `device`) when `pack` has one: `out` is null otherwise.
/// An error when it has one that does not fit the target (`geometry`).
model::Result dfly_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DflyWeights>& out);

/// The layer split places these target layers on the drafter's card. A pack without a drafter yields empty lists.
bool dfly_target_layers(const Pack& pack, std::vector<int>& kv, std::vector<int>& idx, std::string& err);

/// The window row whose output chose the token at `pos`: row pos - 1 - pos0 of a window that began at `pos0`, when its hidden
/// state (bit r of `hid_ok`) and every one of the `layers` selections (bits of sel_ok[r]) were kept; else -1.
inline int dfly_source_row(int64_t pos0, unsigned hid_ok, const unsigned* sel_ok, int layers, int64_t pos) {
    const int64_t r = pos - 1 - pos0;
    if (pos0 < 0 || r < 0 || r >= kDflyTapRows || !(hid_ok & (1u << r)) || sel_ok[r] != (1u << layers) - 1u) return -1;
    return (int) r;
}

/// What the target leaves of the rows of its last decode window: each row's last-layer hidden state (after the output
/// norm) and, per draft layer, the cells that row's attention selected in the layer that layer reads. The drafter after a
/// window reads the row of the last accepted token. Rows are valid only for the positions of that one window.
class DflyTap {
public:
    static std::unique_ptr<DflyTap> create(const DflyDims& d, int sel_cap, std::string& err);
    ~DflyTap();
    void begin_window(int64_t pos0);   ///< a window starts at `pos0`: the earlier rows are dropped
    void invalidate();                 ///< the state moved on by another path (a prompt chunk): no row is valid
    void hidden(int row, const float* fin, void* stream);
    /// Target layer `layer` selected `n` cells (device) for row `row`; n < 0: every position up to the row.
    void selection(int layer, int row, const int32_t* cells, int n, void* stream);
    /// The row whose output chose the token at position `pos` (the row at pos - 1), or -1 when it was not kept whole.
    int source_row(int64_t pos) const;
    const float* hidden_row(int row) const { return hid_ + (size_t) row * E_; }
    const int32_t* cells(int slot, int row) const { return sel_ + ((size_t) slot * kDflyTapRows + row) * cap_; }
    int count(int slot, int row) const { return n_[row][slot]; }

private:
    DflyTap() = default;
    int E_ = 0, cap_ = 0, layers_ = 0, device_ = -1;
    std::vector<int> idx_layers_;
    float* hid_ = nullptr;
    int32_t* sel_ = nullptr;
    int64_t pos0_ = -1;
    unsigned hid_ok_ = 0;
    unsigned sel_ok_[kDflyTapRows] = {};
    int n_[kDflyTapRows][kDflyMaxLayers] = {};
};

/// The block pass and the sequential heads, with their own scratch (one per session).
class DflyRunner {
public:
    struct Env {
        const DflyWeights* w = nullptr;
        int device = -1;
        std::function<bool(int32_t, float*)> embed;              ///< a token's embedding row (E floats, host)
        int sel_cap = 2056;                                      ///< cells of a selection
        KvRow row = KvRow::Fp16;                                ///< target sparse cache storage
    };
    static std::unique_ptr<DflyRunner> create(const Env& env, std::string& err);
    ~DflyRunner();

    /// Enqueues `n` drafts (up to 5 for DFly2 or 7 for DFly2.1) after `anchor` at `pos`: the target's caches `cache[i]` (draft
    /// layer i's: fp16 rows of 576, or packed rows) and the tap's row `row`. Nothing is read from the host but the
    /// embeddings. With packed caches the block's own rows are rounded as the target's would be. `rope_pos`: the
    /// rotary position of cell `pos` (< 0: `pos`); after a picture the text runs behind the cells (vision.hpp).
    bool begin(int32_t anchor, int64_t pos, int n, const DflyTap& tap, int row, const void* const* cache, void* stream,
               std::string& err, int64_t rope_pos = -1);
    /// Runs the heads over the block begin() made, in order, each with the token before it: the `made` drafts (the
    /// block's n, or fewer with `need`) and each one's estimated chance of acceptance. `on_row(j, token)`, when set, is
    /// called in head step j >= 1 once the step is queued on the card, with window row j's token (draft j - 1): host work
    /// there runs while the card computes the step. It precedes `need(conf, j)`, which can stop before picking token j.
    /// DFly2.1 computes all base logits together once the first slot passes this check.
    bool finish(int32_t* ids, float* conf, int& made, void* stream, std::string& err,
                const std::function<void(int, int32_t)>& on_row = nullptr,
                const std::function<bool(const float*, int)>& need = nullptr, bool sampled_chance = false);
    /// The block's outputs after the final norm, `rows` rows of E floats, to the host (for the tests against a reference).
    void copy_block(float* host, int rows, void* stream) const;

private:
    DflyRunner() = default;
    struct Impl;
    std::unique_ptr<Impl> p_;
};

/// Estimate sampled acceptance from the confidence head and the top token's probability. Affects window size only.
float dfly_sampled_chance(float confidence, float top_prob);

/// The drafts of a block in order, `step(j, previous)` giving draft j after the token before it (the anchor first), or
/// ending the block before it (`go` false): `made` drafts. The loop DflyRunner::finish runs, apart from the device, so a
/// test can run it over fake logits. False when a step fails.
bool dfly_draft_loop(int n, int32_t anchor,
                     const std::function<bool(int j, int32_t previous, int32_t& token, float& conf, bool& go)>& step,
                     int32_t* ids, float* conf, int& made);

}  // namespace basalt::models::hy4flash
