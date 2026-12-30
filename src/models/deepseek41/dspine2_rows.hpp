// src/models/deepseek41/dspine2_rows.hpp - which of a pack's drafters a start runs, and the rows a session keeps and
// hands over for the DSpine2 one. No CUDA here: ds41_dspine2_rows_test runs it on the CPU.
#pragma once

#include "basalt/models/deepseek41/attn_index.hpp"   // kMaxT, kTopK
#include "models/deepseek41/dspine2.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::deepseek41 {

constexpr int kDspine2Taps = 4;        ///< aux streams: the inputs of layers 21, 37, 38, 39
constexpr int kDspine2TailRows = 128;  ///< rows a commit holds at most: the drafter's window
constexpr int kDspine2MinDrafts = 5;   ///< drafts a block makes at least
constexpr int kDspine2IndexLayers[2] = {32, 36};
constexpr int kDspine2WindowLayers[3] = {37, 38, 39};
constexpr int kDspine2GlobalLayer = 20;

/// The ggml types of the target's matrices the drafter reads: the token table in any type DsModel::embedding_row decodes
/// (BF16, Q8_0, Q6_K, Q5_K), the output matrix BF16 or Q6_K.
inline bool dspine2_reads_table(int type) { return type == 30 || type == 8 || type == 14 || type == 13; }
inline bool dspine2_reads_head(int type) { return type == 30 || type == 14; }

struct DrafterChoice {
    std::string name;             ///< --drafter: dspine2, dspark, or empty for the pack's own order
    bool dspine2 = false;         ///< the pack has the section
    bool dspark = false;
    // what the DSpine2 drafter needs: the target's FP8/FP4 caches and token matrices it reads, on the main card
    bool fp8 = true, split = false, main_card = true, matrices = true;
};
/// The section a start drafts with, empty for none. `note` says why it is not the DSpine2 one a pack carries, or, with
/// `refused` set, why the drafter --drafter names cannot run.
inline std::string drafter_section(const DrafterChoice& c, std::string& note, bool& refused) {
    refused = false;
    note.clear();
    const char* other = c.dspark ? "dspark/gguf" : "";
    if (c.name == "dspark") {
        refused = !c.dspark;
        if (refused) note = "--drafter dspark: the pack has no dspark/gguf section";
        return other;
    }
    const char* why = !c.dspine2     ? "the pack has no dspine2/gguf section"
                      : !c.fp8       ? "it reads --kv fp8 caches"
                      : c.split      ? "it does not run with --gpu-mode split"
                      : !c.main_card ? "it runs on the main card (--diag-drafter-gpu)"
                      : !c.matrices  ? "it needs a BF16, Q8_0, Q6_K or Q5_K token_embd.weight and a BF16 or Q6_K output.weight"
                                     : nullptr;
    if (!why) return "dspine2/gguf";
    refused = c.name == "dspine2";
    if (refused) note = std::string("--drafter dspine2: ") + why;
    else if (c.dspine2) note = std::string("the DSpine2 drafter is off (") + why + (c.dspark ? "): DSpark drafts" : ")");
    return refused ? "" : other;
}

/// The temperature a sampled block is drawn at. A sharper proposal than the target is accepted more often, and the
/// verification uses the stored proposal, so the output keeps the target's distribution.
inline float dspine2_draft_temp(float target) { return 0.8f * target; }

/// The drafts to make when the session asks for `requested`: at least kDspine2MinDrafts, so the window policy sees their
/// confidences at once, and never more than `cap` (>= 1).
inline int dspine2_n_out(int requested, int cap) { return std::clamp(std::max(requested, kDspine2MinDrafts), 1, cap); }

/// A session's rows for the drafter: [128][4][n_embd] aux, [128][n_embd] h_l40, and the ids [kMaxT][kTopK] of layers 32
/// and 36.
inline uint64_t dspine2_session_bytes(int n_embd) {
    return (uint64_t) kDspine2TailRows * (kDspine2Taps + 1) * (uint64_t) n_embd * sizeof(float) +
           2ull * kMaxT * kTopK * sizeof(int32_t);
}

/// The commit of `n` pending rows from `pos0`, of which those below `upto` were accepted: false when none were.
/// `idx32`/`idx36` hold kTopK ids a slot; slot 0 is pending row `idx_row` (a decode window keeps every row's, from row 0;
/// a prompt chunk its last row's). Null in `in` when the last accepted row's ids were not kept.
inline bool dspine2_take(Dspine2StepInput& in, int window, int64_t pos0, int n, int64_t upto, int idx_row, const float* aux,
                         const float* hl40, const int32_t* idx32, const int32_t* idx36, void* stream) {
    const int q = (int) std::clamp<int64_t>(upto - pos0, 0, n);
    if (!q) return false;
    const int slot = q - 1 - idx_row;
    const bool kept = slot >= 0 && slot < kMaxT;
    in.window = window;
    in.pos0 = pos0;
    in.n_rows = q;
    in.d_aux = aux;
    in.d_hl40 = hl40;
    in.d_idx32 = kept ? idx32 + (size_t) slot * kTopK : nullptr;
    in.d_idx36 = kept ? idx36 + (size_t) slot * kTopK : nullptr;
    in.ready_stream = stream;
    return true;
}

}  // namespace basalt::models::deepseek41
