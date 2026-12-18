// src/models/qwen4exp/decode/verify/gdn_fold.hpp - the verifier's GDN fold (Verifier::fold_rule): its books (fold_book.hpp),
// each slot's pending rows (P), the fold table staged beside the segment table, and check mode's shadow.
//
// Check mode (--exp gdn_fold_check=1) keeps up to kShadow sampled slots' GDN states a second time and advances them the
// unfused way only.  Inside each window graph, right after a layer's fold recurrence, today's recurrence runs on the
// shadow from the same layer's inputs (its rows' h, gates, betas and raw qkv go to the shadow's own rows), and the live
// state, o and yq are compared with the shadow's.  At each keep the shadow commits its own rows with the unchanged
// commit.  At each settle (a state boundary) the settled live state is compared with the shadow's.
#pragma once

#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/decode/fold_book.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <map>
#include <string>
#include <vector>

namespace basalt::core {

inline constexpr int kFoldShadow = 2;   // the slots check mode samples

struct Verifier::GdnFold {
    int mode = 0;    // 1 on, 2 checked against the shadow
    int fault = 0;   // --exp gdn_fold_fault: a planted fault (gdn_fold.cpp)
    FoldBook book;
    int n_gdn = 0;
    size_t gdn_floats = 0, p_layer = 0, p_slot = 0, vd = 0, yq_row = 0;
    void* dev = nullptr;   // one device allocation for P, the device tables and the shadow
    float* P = nullptr;    // [slot][GDN layer][p_layer]
    basalt::kernels::GdnFoldSeg *h_tab = nullptr, *m_tab = nullptr, *d_tab = nullptr;   // [segf_cap_], beside segf_
    basalt::kernels::GdnFoldSettle *h_set = nullptr, *m_set = nullptr;                 // [slots]
    int seg_len[FoldBook::kMaxSeg] = {};   // the staged window's segment lengths (1 each without a length table)
    std::vector<int> last_k;   // the rows the slot's last keep stashed
    bool commit_open = false;  // a commit graph launched and not yet confirmed
    bool fail_stage = false;   // the next staging fails after its ticket died (fold_fail_next_stage)
    uint64_t windows = 0, folded = 0, stashed = 0, settles = 0, settled = 0;
    std::map<std::string, uint64_t> settle_why;
    // check mode
    static constexpr int kShadow = kFoldShadow;
    int sample[kShadow] = {-1, -1};
    bool sh_valid[kShadow] = {};
    bool sh_active[kShadow] = {};   // in the last staged window
    float* sh_state[kShadow] = {};  // the sampled slot's GDN states, every layer, laid out as the slot's
    float *sh_qkv = nullptr, *sh_h = nullptr, *sh_g = nullptr, *sh_b = nullptr;   // [GDN layer][kShadow][kVerifySegMaxT][C | h_v]
    float* sh_o = nullptr;      // [max_t][vd]
    uint8_t* sh_yq = nullptr;   // [max_t][yq_row]
    basalt::kernels::SegRow *h_shw = nullptr, *m_shw = nullptr, *d_shw = nullptr;   // the shadow's window table
    basalt::kernels::SegRow *h_shl = nullptr, *m_shl = nullptr, *d_shl = nullptr;   // the same segments' live entries
    basalt::kernels::SegDst* d_shdst = nullptr;                                     // the shadow rows' destinations
    basalt::kernels::SegRow *h_shc = nullptr, *m_shc = nullptr;                     // the shadow's commit table
    basalt::kernels::SegRow *h_bnd = nullptr, *m_bnd = nullptr;                     // a boundary's pair: live, shadow
    unsigned int* d_cnt = nullptr;   // [kShadow][4], device: window comparisons, mismatches; boundary comparisons, mismatches
    unsigned int cnt_seen[kShadow][4] = {};   // the device counters at the last read (they wrap; the totals do not)
    uint64_t cnt[kShadow][4] = {};            // the totals, each sampled slot's
    uint64_t win_checked[kShadow] = {};   // confirmed windows whose every layer each sampled slot compared
    uint64_t fault_staged = 0;            // the staged window's planted changes (fault_hits once it is launched)
    uint64_t fault_hits = 0;              // the times the planted fault changed what ran
    std::string mismatch;    // the first difference found: fatal unless a fault is planted
    std::string check_err;   // a check that could not run or be read: always fatal
};

}  // namespace basalt::core
