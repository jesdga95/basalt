// src/models/qwen4exp/decode/verify/gdn_fold.hpp - the verifier's GDN fold (--exp gdn_fold): its books (fold_book.hpp),
// each slot's pending rows (P), the fold table staged beside the segment table, and check mode's shadow.
//
// Check mode (--exp gdn_fold=2) keeps up to kShadow sampled slots' GDN states a second time and advances them the
// unfused way only.  Inside each window graph, right after a layer's fold recurrence, today's recurrence runs on the
// shadow from the same layer's inputs (its rows' h, gates, betas and raw qkv go to the shadow's own rows), and the live
// state, o and yq are compared with the shadow's.  At each keep the shadow commits its own rows with the unchanged
// commit.  At each settle (a state boundary) the settled live state is compared with the shadow's.
#pragma once

#include "basalt/core/lazy_wait.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/decode/fold_book.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <array>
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
    // the host's wait for a window, slept through for most of what the last ones took (core/gpu_wait.hpp): by its
    // tokens (a solo window) and by its rows (a batch window, the last entry for every wider one); kept while parked
    std::array<LazyWait, 65> lazy_solo{}, lazy_batch{};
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

// The Verifier's fold entry points (decode/verify.hpp declares them):
//
//   A batch commit leaves each multi-row segment's kept rows pending in its slot's rows of P instead of replaying them
//   into the state; the slot's next fold window replays them in its recurrence's prologue (the same bits), or a settle
//   does before anything else reads or writes the state.
//   mode 1 on, 2 checked against a shadow.  After init_slots and before any batch graph is captured; one card and
//   every layer, a width whose batch GDN runs dec_gdn_rec_seg_split, no GDN head split.
//   bool fold_init(int mode, std::string& err);
//   bool fold_on() const { return fold_ != nullptr; }
//   The fold is parked: off for a picture, its memory, books and check counts kept (fold_suspend / fold_resume).
//   bool fold_parked() const { return fold_parked_ != nullptr; }
//   Park the fold (its pending rows settle, the batch graphs that captured it go) and bring it back (the graphs
//   captured without it go, the generations and the tickets' ids go on).  Both do nothing in the wrong state.
//   bool fold_suspend(std::string& err);
//   bool fold_resume(std::string& err);
//   The last batch window's ticket (0: none) and a slot's generation: a keep names both.
//   uint64_t fold_ticket() const;
//   uint32_t fold_gen(int slot) const;
//   Slots' GDN states current: an open commit confirmed, pending rows replayed (one launch for the slots, then a
//   sync).  Refuses a slot whose state is indeterminate or being restored.  `writes`: the caller writes the state
//   next (check mode re-reads it before the slot's next fold window).  No slots (n = 0): every slot.
//   bool fold_settle(const int* slots, int n, const char* why, bool writes, std::string& err);
//   A restore writes the slot's state: settled, then nothing uses it until fold_restored.
//   bool fold_restore_begin(int slot, std::string& err);
//   bool fold_restored(int slot, std::string& err);
//   The slot's state memory goes back with its cells: in check mode its outgoing state is compared first; then nothing
//   uses it until a zero or a restore.  False when that check failed (the slot is released either way).
//   bool fold_release(int slot, std::string& err);
//   The slot was zeroed (ok: the zero's own sync succeeded) - a new owner.
//   void fold_zeroed(int slot, bool ok);
//   Check mode, before a zero: the outgoing owner's state settled and compared with the shadow (a state boundary).
//   bool fold_zero_check(int slot, std::string& err);
//   The last window, confirmed here, failed in its caller (its experts' pool): its keep is refused and its slots are
//   indeterminate until a zero or a restore.
//   void fold_revoke_window();
//   The teardown line's part: windows, rows folded, stashed and settled, settles by reason, check counts and verdict.
//   std::string fold_summary();
//   bool fold_check_failed() const;   ///< check mode's verdict is not a pass (fold_summary reads the counts first)
//   The slot's pending rows (0 when its state is current), for the fold self-test.
//   int fold_pending(int slot) const;
//   The slot's state is current: no pending rows, nothing released or indeterminate (true with the fold off).
//   bool fold_current(int slot) const;
//   Check mode, the fold self-test: hashes of a sampled slot's live GDN state, its shadow and its rows of P (the
//   device idle).
//   bool fold_digest(int slot, uint64_t d[3], std::string& err);
//   The next batch window's staging fails right after its outstanding ticket died (the fold self-test).
//   void fold_fail_next_stage();
//   Check mode's counts for a sampled slot (slot -1: both): window comparisons, differing words; boundary
//   comparisons, differing words.  False when the slot is not sampled or the counts cannot be read.
//   bool fold_counts(int slot, uint64_t c[4], std::string& err);
//
// With the fold, a window's wait is slept through for most of its foretold length (GdnFold::lazy_solo / lazy_batch);
// without the fold the same sleep was measured to gain nothing, so it comes with the fold.
namespace basalt::core {
/// The estimate a window's wait sleeps with: by `n` tokens or rows in `t`, of the fold `f` (live or parked); nullptr
/// without a fold (a plain wait).
template <class Fold>   // Verifier::GdnFold, private: deduced, never named here
inline LazyWait* fold_lazy(Fold* f, std::array<LazyWait, 65> Fold::*t, int n) {
    return f == nullptr ? nullptr : &(f->*t)[(size_t) (n < 0 ? 0 : n > 64 ? 64 : n)];
}
}  // namespace basalt::core
