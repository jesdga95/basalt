// src/models/qwen4exp/decode/verify/gdn_fold.cpp - the GDN fold on the verifier (--exp gdn_fold, gdn_fold.hpp): a batch
// commit leaves each multi-row segment's kept rows in its slot's rows of P, and the slot's next fold window replays them
// in its recurrence's prologue, or a settle does first.
//
// --exp gdn_fold_fault (check mode only) plants a fault on the first sampled slot, for check mode to catch:
//   1 the prologue skipped, 2 a settle skipped, 3 one pending row dropped, 4 the last stashed rows replayed again by a
//   window after a settle or an abandoned window, 5 the fold table indexed per row instead of per segment.
//
// Check mode stops at the first difference (the window that shows it fails, every later staging, keep and settle is
// refused); with a planted fault it counts on.  A check that cannot run or be read always stops it.  Each window a
// sampled slot takes part in must compare every layer, and each of its boundaries once (a shortfall is a check
// error).  The teardown verdict passes only on evidence: each sampled slot compared in some window, nothing different;
// with a fault, the fault in a launched graph (or a skipped settle) and a difference found.
#include "common.hpp"
#include "gdn_fold.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>

namespace basalt::core {
using namespace verify_detail;

namespace {

struct FoldGeom {
    int n_gdn = 0, C = 0, HK = 0, HV = 0;
    size_t gdn_floats = 0, p_layer = 0, vd = 0, yq_row = 0;
    explicit FoldGeom(const ModelGeometry& g) {
        for (int64_t l = 0; l < g.n_layers; ++l) n_gdn += is_qsa_layer(g, l) ? 0 : 1;
        C = (int) g.ssm_conv_channels;
        HK = (int) g.ssm_k_heads;
        HV = (int) g.ssm_v_heads;
        gdn_floats = (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size + (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
        p_layer = basalt::kernels::gdn_fold_layer_floats(HK, HV);
        vd = (size_t) g.ssm_state_size * g.ssm_v_heads;
        yq_row = vd / 32 * 36;   // q8_1 blocks of 32 values
    }
};

struct FoldPut {
    float* P = nullptr;
    basalt::kernels::GdnFoldSeg* tab = nullptr;
    float* st[kFoldShadow] = {};
    float *qkv = nullptr, *h = nullptr, *g = nullptr, *b = nullptr, *o = nullptr;
    uint8_t* yq = nullptr;
    basalt::kernels::SegRow *shw = nullptr, *shl = nullptr;
    basalt::kernels::SegDst* dst = nullptr;
    unsigned int* cnt = nullptr;
};

// The fold's device parts in one allocation (Bump without a base sizes it).
void fold_layout(Bump& b, const FoldGeom& q, int slots, int max_t, int cap, int mode, FoldPut& put) {
    using namespace basalt::kernels;
    constexpr int K = kFoldShadow, T = kVerifySegMaxT;
    put.P = b.take<float>((uint64_t) slots * q.n_gdn * q.p_layer);
    put.tab = b.take<GdnFoldSeg>((uint64_t) cap);
    if (mode < 2) return;
    for (int i = 0; i < K; ++i) put.st[i] = b.take<float>((uint64_t) q.n_gdn * q.gdn_floats);
    put.qkv = b.take<float>((uint64_t) q.n_gdn * K * T * q.C);
    put.h = b.take<float>((uint64_t) q.n_gdn * K * T * q.C);
    put.g = b.take<float>((uint64_t) q.n_gdn * K * T * q.HV);
    put.b = b.take<float>((uint64_t) q.n_gdn * K * T * q.HV);
    put.o = b.take<float>((uint64_t) max_t * q.vd);
    put.yq = b.take<uint8_t>((uint64_t) max_t * q.yq_row);
    put.shw = b.take<SegRow>(K);
    put.shl = b.take<SegRow>(K);
    put.dst = b.take<SegDst>(K);
    put.cnt = b.take<unsigned int>(4 * K);
}

}  // namespace

uint64_t Verifier::fold_bytes(const ModelGeometry& g, int slots, int max_t, int mode) {
    if (mode < 1 || slots < 1) return 0;
    Bump b;
    FoldPut put;
    fold_layout(b, FoldGeom(g), slots, max_t, std::min(max_t, slots), mode, put);
    return b.used;
}

bool Verifier::fold_init(int mode, std::string& err) {
    if (mode < 1) return true;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    const bool built = std::any_of(exec_bm_.begin(), exec_bm_.end(), [](const auto& e) { return e.second != nullptr; }) ||
                       std::any_of(commit_bm_.begin(), commit_bm_.end(), [](const auto& e) { return e.second != nullptr; });
    if (slots_.empty() || next_ != nullptr || lb_ != 0 || le_ != g.n_layers || !batch_gdn_in_place(g.n_embd) ||
        ss_->gdn_ord0 != 0 || !gs_layers_.empty() || fold_ != nullptr || built) {
        err = "gdn fold: batch windows on one card with every layer, at a width whose batch GDN runs in place, no head "
              "split, set before any batch graph";
        return false;
    }
    const FoldGeom q(g);
    const int n = (int) slots_.size();
    auto* f = new GdnFold();
    fold_ = f;
    const auto fail = [&](const char* what) {
        fold_free();
        err = std::string("gdn fold: ") + what;
        return false;
    };
    f->mode = mode;
    f->fault = (int) exp_flag("gdn_fold_fault", 0);
    if (f->fault != 0 && (mode < 2 || f->fault < 1 || f->fault > 5)) return fail("gdn_fold_fault takes 1 to 5, in check mode (gdn_fold=2)");
    f->book = FoldBook(n);
    f->n_gdn = q.n_gdn;
    f->gdn_floats = q.gdn_floats;
    f->p_layer = q.p_layer;
    f->p_slot = (size_t) q.n_gdn * q.p_layer;
    f->vd = q.vd;
    f->yq_row = q.yq_row;
    f->last_k.assign((size_t) n, 0);
    Bump b;
    FoldPut put;
    fold_layout(b, q, n, max_t_, segf_cap_, mode, put);
    if (cudaMalloc(&f->dev, b.used) != cudaSuccess || cudaMemset(f->dev, 0, b.used) != cudaSuccess)
        return fail("its pending rows do not fit");
    b = Bump{(uint8_t*) f->dev, 0};
    fold_layout(b, q, n, max_t_, segf_cap_, mode, put);
    f->P = put.P;
    f->d_tab = put.tab;
    using namespace basalt::kernels;
    if (!mapped((size_t) segf_cap_ * sizeof(GdnFoldSeg), (void**) &f->h_tab, (void**) &f->m_tab) ||
        !mapped((size_t) n * sizeof(GdnFoldSettle), (void**) &f->h_set, (void**) &f->m_set))
        return fail("the table staging failed");
    if (mode >= 2) {
        constexpr int K = GdnFold::kShadow, T = kVerifySegMaxT;
        f->sample[0] = 0;
        f->sample[1] = n > 1 ? n - 1 : -1;
        for (int i = 0; i < K; ++i) f->sh_state[i] = put.st[i];
        f->sh_qkv = put.qkv; f->sh_h = put.h; f->sh_g = put.g; f->sh_b = put.b;
        f->sh_o = put.o; f->sh_yq = put.yq;
        f->d_shw = put.shw; f->d_shl = put.shl; f->d_shdst = put.dst; f->d_cnt = put.cnt;
        if (!mapped(K * sizeof(SegRow), (void**) &f->h_shw, (void**) &f->m_shw) ||
            !mapped(K * sizeof(SegRow), (void**) &f->h_shl, (void**) &f->m_shl) ||
            !mapped(K * sizeof(SegRow), (void**) &f->h_shc, (void**) &f->m_shc) ||
            !mapped(2 * sizeof(SegRow), (void**) &f->h_bnd, (void**) &f->m_bnd))
            return fail("the check tables failed");
        SegDst dst[K];
        for (int i = 0; i < K; ++i) {
            dst[i].qkv = f->sh_qkv + (size_t) i * T * q.C;
            dst[i].h = f->sh_h + (size_t) i * T * q.C;
            dst[i].gate = f->sh_g + (size_t) i * T * q.HV;
            dst[i].beta = f->sh_b + (size_t) i * T * q.HV;
            f->h_shw[i].j = 1;
            f->h_shl[i].j = 1;
            f->h_shc[i].j = 1;
        }
        if (cudaMemcpy(f->d_shdst, dst, sizeof dst, cudaMemcpyHostToDevice) != cudaSuccess) return fail("the check tables failed");
    }
    basalt::log::info("basalt verify", "gdn fold: %s, %.1f MiB for %d slots' pending rows%s", mode >= 2 ? "checked" : "on",
                      (double) b.used / 1048576.0, n, f->fault != 0 ? (", fault " + std::to_string(f->fault)).c_str() : "");
    return true;
}

void Verifier::fold_free() {
    if (fold_ == nullptr) return;
    GdnFold* f = fold_;
    fold_ = nullptr;
    if (f->dev) cudaFree(f->dev);
    for (void* h : {(void*) f->h_tab, (void*) f->h_set, (void*) f->h_shw, (void*) f->h_shl, (void*) f->h_shc, (void*) f->h_bnd})
        if (h) cudaFreeHost(h);
    delete f;
}

// The fold off for an image (--vision): the pending rows go into their states, the graphs that captured the fold
// go, and the fold is set aside with its memory, books and check counts.  With fold_ null everything runs unfolded.
bool Verifier::fold_suspend(std::string& err) {
    if (fold_ == nullptr) return true;
    const OnDevice on_device(device_);
    if (!fold_confirm_commit(err)) return false;
    std::vector<int> list;
    fold_->book.settle_slots(list);   // (an empty list would settle every slot, released ones too)
    if (!list.empty() && !fold_settle(list.data(), (int) list.size(), "image", true, err)) return false;
    std::string why;
    if (!fold_->book.suspendable(why)) { err = "gdn fold: " + why; return false; }
    if (!drop_batch_graphs(err)) return false;
    fold_parked_ = fold_;
    fold_ = nullptr;
    basalt::log::info("basalt verify", "gdn fold: off for an image: pending rows settled, batch graphs dropped");
    return true;
}

// The fold back on: the graphs captured without it go (they cannot take the fold's rows), and the parked fold
// takes its place with its generations, its books and its check counts.  The shadow starts from the live states
// again at the next staged window.
bool Verifier::fold_resume(std::string& err) {
    if (fold_parked_ == nullptr) return true;
    if (!drop_batch_graphs(err)) return false;   // the ones captured without the fold
    fold_ = fold_parked_;
    fold_parked_ = nullptr;
    GdnFold& f = *fold_;
    f.book.resume_current();
    for (int i = 0; i < GdnFold::kShadow; ++i) f.sh_valid[i] = f.sh_active[i] = false;
    std::fill(f.last_k.begin(), f.last_k.end(), 0);
    f.commit_open = false;
    f.fail_stage = false;
    f.fault_staged = 0;
    return true;
}

// A slot's GDN state of layer 0, as the segment tables address it (layer l's at + l * gdn_floats).
float* Verifier::fold_gdn_base(int slot) const {
    const SessionState& sx = *slots_[(size_t) slot];
    return (float*) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * fold_->gdn_floats * sizeof(float));
}

uint64_t Verifier::fold_ticket() const { return fold_ ? fold_->book.ticket().id : 0; }
int Verifier::fold_pending(int slot) const {
    return fold_ && slot >= 0 && slot < fold_->book.n_slots() ? fold_->book.fold_k(slot) : 0;
}
bool Verifier::fold_current(int slot) const {
    return fold_ == nullptr || slot < 0 || slot >= fold_->book.n_slots() || fold_->book.owner(slot).pend == FoldBook::Pend::None;
}
bool Verifier::fold_digest(int slot, uint64_t d[3], std::string& err) {
    if (fold_ == nullptr || fold_->mode < 2) { err = "gdn fold: not in check mode"; return false; }
    GdnFold& f = *fold_;
    int i = 0;
    while (i < GdnFold::kShadow && f.sample[i] != slot) ++i;
    if (slot < 0 || i == GdnFold::kShadow) { err = "gdn fold: slot " + std::to_string(slot) + " is not sampled"; return false; }
    if (const FoldBook::Pend p = f.book.owner(slot).pend; p == FoldBook::Pend::Released) {   // its memory may be gone
        err = "gdn fold: slot " + std::to_string(slot) + "'s GDN state is " + FoldBook::name(p);
        return false;
    }
    const OnDevice on_device(device_);
    const size_t words[3] = {(size_t) f.n_gdn * f.gdn_floats, (size_t) f.n_gdn * f.gdn_floats, f.p_slot};
    const float* src[3] = {fold_gdn_base(slot), f.sh_state[i], f.P + (size_t) slot * f.p_slot};
    std::vector<uint32_t> h;
    for (int j = 0; j < 3; ++j) {
        h.resize(words[j]);
        if (const cudaError_t ce = cudaMemcpy(h.data(), src[j], words[j] * 4, cudaMemcpyDeviceToHost); ce != cudaSuccess) {
            err = std::string("gdn fold: a digest copy: ") + cudaGetErrorString(ce);
            return false;
        }
        uint64_t x = 1469598103934665603ull;   // FNV-1a over the words
        for (const uint32_t w : h) x = (x ^ w) * 1099511628211ull;
        d[j] = x;
    }
    return true;
}

uint32_t Verifier::fold_gen(int slot) const {
    const GdnFold* f = fold_ != nullptr ? fold_ : fold_parked_;   // the park keeps the generations: a session's view stays valid
    return f && slot >= 0 && slot < f->book.n_slots() ? f->book.owner(slot).gen : 0;
}
void Verifier::fold_fail_next_stage() { if (fold_) fold_->fail_stage = true; }

// the device counters' growth since the last read into the totals (one read covers far less than a wrap)
bool Verifier::fold_poll(std::string& err) {
    GdnFold& f = *fold_;
    if (f.d_cnt == nullptr) return true;
    unsigned int h[GdnFold::kShadow][4] = {};
    const OnDevice on_device(device_);
    if (const cudaError_t ce = cudaMemcpy(h, f.d_cnt, sizeof h, cudaMemcpyDeviceToHost); ce != cudaSuccess) {
        err = std::string("gdn fold check: its counts could not be read: ") + cudaGetErrorString(ce);
        if (f.check_err.empty()) f.check_err = err;
        return false;
    }
    for (int i = 0; i < GdnFold::kShadow; ++i)
        for (int j = 0; j < 4; ++j) {
            f.cnt[i][j] += (uint64_t) (unsigned int) (h[i][j] - f.cnt_seen[i][j]);
            f.cnt_seen[i][j] = h[i][j];
        }
    return true;
}

bool Verifier::fold_counts(int slot, uint64_t c[4], std::string& err) {
    for (int j = 0; j < 4; ++j) c[j] = 0;
    if (fold_ == nullptr || fold_->mode < 2) { err = "gdn fold: not in check mode"; return false; }
    if (!fold_poll(err)) return false;
    bool any = false;
    for (int i = 0; i < GdnFold::kShadow; ++i) {
        if (fold_->sample[i] < 0 || (slot >= 0 && fold_->sample[i] != slot)) continue;
        any = true;
        for (int j = 0; j < 4; ++j) c[j] += fold_->cnt[i][j];
    }
    if (!any) { err = "gdn fold: slot " + std::to_string(slot) + " is not sampled"; return false; }
    return true;
}

// a check failure stops check mode: any failure to run or read a check, a difference unless a fault is planted
bool Verifier::fold_check_ok(std::string& err) const {
    const GdnFold& f = *fold_;
    if (f.mode < 2) return true;
    if (!f.check_err.empty()) { err = "gdn fold check failed: " + f.check_err; return false; }
    if (!f.mismatch.empty() && f.fault == 0) { err = "gdn fold check failed: " + f.mismatch; return false; }
    return true;
}

// the sampled slot's mismatches grew since `before` (its totals at the last read): the first one is the run's failure
void Verifier::fold_note(int i, const uint64_t before[4], int at, const char* where) {
    GdnFold& f = *fold_;
    if (f.cnt[i][at] == before[at]) return;
    const std::string m = "slot " + std::to_string(f.sample[i]) + ": " + where + " differ from the shadow's (" +
                          std::to_string(f.cnt[i][at] - before[at]) + " words)";
    basalt::log::error("basalt verify", "gdn fold check: %s", m.c_str());
    if (f.mismatch.empty()) f.mismatch = m;
}

bool Verifier::fold_check_failed() const {
    return fold_ != nullptr && fold_->mode >= 2 && !fold_verdict().empty();
}

void Verifier::fold_revoke_window() {
    if (fold_ == nullptr) return;
    GdnFold& f = *fold_;
    const FoldBook::Ticket& tk = f.book.ticket();
    if (tk.st != FoldBook::Tk::Launched && tk.st != FoldBook::Tk::Confirmed) return;
    for (int i = 0; i < GdnFold::kShadow; ++i)
        for (int sg = 0; sg < tk.nseg; ++sg)
            if (tk.slot[sg] == f.sample[i]) f.sh_valid[i] = false;
    f.book.window_failed();
}

// ---- the commit ----

void Verifier::fold_commit_end(bool ok) {
    GdnFold& f = *fold_;
    if (!f.commit_open) return;
    f.commit_open = false;
    if (ok) {
        f.book.commit_confirmed();
        return;
    }
    f.book.commit_failed();
    for (int i = 0; i < GdnFold::kShadow; ++i) f.sh_valid[i] = false;
}

bool Verifier::fold_confirm_commit(std::string& err) {
    if (!fold_->commit_open) return true;
    order_after_commit(true);   // the GDN commit and its stash run on the commit stream
    const cudaError_t se = cudaStreamSynchronize(cs_);
    fold_commit_end(se == cudaSuccess);
    if (se != cudaSuccess) { err = std::string("gdn fold: the batch commit: ") + cudaGetErrorString(se); return false; }
    return true;
}

bool Verifier::fold_keep(const int* n_keep, const FoldKeep* keep, std::string& err) {
    if (keep == nullptr) { err = "gdn fold: a keep without its window's ticket"; return false; }
    if (!fold_check_ok(err)) return false;
    int nk[FoldBook::kMaxSeg];
    for (int sg = 0; sg < last_nseg_ && sg < FoldBook::kMaxSeg; ++sg) nk[sg] = n_keep != nullptr ? n_keep[sg] : last_seg_len_[sg];
    std::string why;
    if (!fold_->book.keep_ok(keep->ticket, keep->slots, keep->gens, keep->n, nk, why)) {
        err = "gdn fold: " + why;
        return false;
    }
    return true;
}

void Verifier::fold_commit_launched(const int* n_keep, bool ok) {
    using namespace basalt::kernels;
    GdnFold& f = *fold_;
    if (!ok) {
        f.book.commit_failed();
        for (int i = 0; i < GdnFold::kShadow; ++i) f.sh_valid[i] = false;
        return;
    }
    const FoldBook::Ticket& tk = f.book.ticket();
    int nk[FoldBook::kMaxSeg];
    for (int sg = 0; sg < tk.nseg; ++sg) nk[sg] = n_keep != nullptr ? n_keep[sg] : tk.len[sg];
    f.book.commit_launched(nk);
    f.commit_open = true;
    for (int sg = 0; sg < tk.nseg; ++sg)
        if (tk.len[sg] > 1) {
            f.last_k[(size_t) tk.slot[sg]] = std::min(nk[sg], kFoldMaxK);
            f.stashed += (uint64_t) std::min(nk[sg], kFoldMaxK);
        }
    if (f.mode < 2) return;
    // the shadow commits its own rows with the unchanged commit, on the same stream after the commit graph
    bool any = false;
    for (int i = 0; i < GdnFold::kShadow; ++i) {
        f.h_shc[i] = SegRow{};
        f.h_shc[i].j = 1;
        if (!f.sh_active[i] || !f.sh_valid[i]) continue;
        for (int sg = 0; sg < tk.nseg; ++sg)
            if (tk.slot[sg] == f.sample[i]) {
                f.h_shc[i] = SegRow{f.sh_state[i], i * kVerifySegMaxT, 0, tk.len[sg], nk[sg], f.sample[i], 0, nullptr};
                any = true;
            }
    }
    if (!any) return;
    const ModelGeometry& g = *g_;
    const FoldGeom q(g);
    GdnCommitSeg sc;
    sc.rows = f.m_shc; sc.state_off = 0; sc.state_stride = f.gdn_floats;
    sc.h = f.sh_h; sc.qkv = f.sh_qkv; sc.gate = f.sh_g; sc.beta = f.sh_b;
    sc.h_stride = (size_t) GdnFold::kShadow * kVerifySegMaxT * q.C;
    sc.gb_stride = (size_t) GdnFold::kShadow * kVerifySegMaxT * q.HV;
    sc.C = q.C; sc.h_k = q.HK; sc.h_v = q.HV; sc.n_layers = f.n_gdn; sc.n_rows = GdnFold::kShadow;
    sc.single_in_place = 1;
    gdn_commit_layers_seg(sc, cs_, kCommitBlocks);
}

// ---- a window ----

bool Verifier::fold_stage(const int* slots, const int* lens, int S, std::string& err) {
    using namespace basalt::kernels;
    GdnFold& f = *fold_;
    if (!fold_confirm_commit(err)) return false;
    f.book.stage_begin();
    if (f.fail_stage) {
        f.fail_stage = false;
        err = "gdn fold: the staging failed (planted)";
        return false;
    }
    if (!fold_check_ok(err)) return false;
    std::string why;
    if (!f.book.usable(slots, S, why)) { err = "gdn fold: " + why; return false; }
    // the fold's recurrence and the shadow's rows take a segment of kFoldMaxK rows at most
    for (int sg = 0; sg < S; ++sg) {
        f.seg_len[sg] = lens != nullptr ? lens[sg] : 1;
        if (f.seg_len[sg] < 1 || f.seg_len[sg] > kFoldMaxK) {
            err = "gdn fold: a segment of " + std::to_string(f.seg_len[sg]) + " rows (at most " + std::to_string(kFoldMaxK) + ")";
            return false;
        }
    }
    lens = f.seg_len;
    f.fault_staged = 0;
    for (int i = 0; i < segf_cap_; ++i) f.h_tab[i] = GdnFoldSeg{};
    for (int sg = 0, r0 = 0; sg < S; r0 += lens[sg], ++sg) {
        const int slot = slots[sg];
        int k = f.book.fold_k(slot);
        if (slot == f.sample[0]) {
            const int k0 = k;
            if (f.fault == 1) k = 0;
            else if (f.fault == 3 && k > 0) k -= 1;
            else if (f.fault == 4 && k == 0) k = f.last_k[(size_t) slot];
            f.fault_staged += k != k0 ? 1 : 0;
        }
        const int at = f.fault == 5 ? r0 : sg;
        f.fault_staged += at != sg ? 1 : 0;
        if (at < segf_cap_) f.h_tab[at] = GdnFoldSeg{f.P + (size_t) slot * f.p_slot, k, 0};
    }
    if (f.mode < 2) return true;
    for (int i = 0; i < GdnFold::kShadow; ++i) {
        f.h_shw[i] = SegRow{};
        f.h_shw[i].j = 1;
        f.h_shl[i] = f.h_shw[i];
        f.sh_active[i] = false;
        if (f.sample[i] < 0) continue;
        for (int sg = 0, r0 = 0; sg < S; r0 += lens[sg], ++sg) {
            if (slots[sg] != f.sample[i]) continue;
            const int slot = slots[sg];
            if (!f.sh_valid[i] && f.book.owner(slot).pend == FoldBook::Pend::None) {   // the shadow starts from the live state
                if (cudaMemcpyAsync(f.sh_state[i], fold_gdn_base(slot), (size_t) f.n_gdn * f.gdn_floats * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                    err = "gdn fold: the shadow's copy failed";
                    return false;
                }
                f.sh_valid[i] = true;
            }
            if (!f.sh_valid[i]) continue;
            f.h_shl[i] = SegRow{fold_gdn_base(slot), r0, 0, lens[sg], lens[sg], slot, 0, nullptr};
            f.h_shw[i] = f.h_shl[i];
            f.h_shw[i].gdn = f.sh_state[i];
            f.sh_active[i] = true;
        }
    }
    return true;
}

void Verifier::fold_launched(const int* slots, int S) {
    GdnFold& f = *fold_;
    for (int sg = 0; sg < S; ++sg) f.folded += (uint64_t) f.book.fold_k(slots[sg]);
    f.book.launched(slots, f.seg_len, S);
    ++f.windows;
    f.fault_hits += f.fault_staged;   // a fault counts once it is in a launched graph
    f.fault_staged = 0;
}

// check mode: the window's comparisons read and any difference noted
bool Verifier::fold_window_read(std::string& err) {
    GdnFold& f = *fold_;
    uint64_t before[GdnFold::kShadow][4];
    std::copy(&f.cnt[0][0], &f.cnt[0][0] + GdnFold::kShadow * 4, &before[0][0]);
    if (!fold_poll(err)) return false;
    for (int i = 0; i < GdnFold::kShadow; ++i) fold_note(i, before[i], 1, "a window's GDN state or outputs");
    return true;
}

// check mode, the window finished: each active sample compared every layer in it (a shortfall is a check error); a
// difference fails the window unless a fault is planted
bool Verifier::fold_window_check(std::string& err) {
    GdnFold& f = *fold_;
    if (f.mode < 2) return true;
    uint64_t before[GdnFold::kShadow];
    for (int i = 0; i < GdnFold::kShadow; ++i) before[i] = f.cnt[i][0];
    if (!fold_window_read(err)) return false;
    for (int i = 0; i < GdnFold::kShadow; ++i) {
        if (!f.sh_active[i]) continue;
        if (const uint64_t ran = f.cnt[i][0] - before[i]; ran != (uint64_t) f.n_gdn) {
            if (f.check_err.empty())
                f.check_err = "slot " + std::to_string(f.sample[i]) + ": a window compared " + std::to_string(ran) + " of " +
                              std::to_string(f.n_gdn) + " layers";
            continue;
        }
        ++f.win_checked[i];
    }
    return fold_check_ok(err);
}

void Verifier::fold_window_end(bool ok) {
    GdnFold& f = *fold_;
    if (!ok) {
        std::string e;
        if (f.mode >= 2 && !fold_window_read(e)) basalt::log::error("basalt verify", "%s", e.c_str());   // what it compared counts
        const FoldBook::Ticket& tk = f.book.ticket();
        f.book.window_failed();
        for (int i = 0; i < GdnFold::kShadow; ++i)
            for (int sg = 0; sg < tk.nseg; ++sg)
                if (tk.slot[sg] == f.sample[i]) f.sh_valid[i] = false;
        return;
    }
    f.book.confirmed();
}

// ---- the graphs ----

void Verifier::fold_record_inputs(int T, cudaStream_t cs) {
    using namespace basalt::kernels;
    GdnFold& f = *fold_;
    copy_i32_from_mapped((int32_t*) f.d_tab, (const int32_t*) f.m_tab,
                         (int64_t) std::min(T, segf_cap_) * (int64_t) (sizeof(GdnFoldSeg) / sizeof(int32_t)), cs);
    if (f.mode < 2) return;
    copy_i32_from_mapped((int32_t*) f.d_shw, (const int32_t*) f.m_shw, GdnFold::kShadow * kSegRowWords, cs);
    copy_i32_from_mapped((int32_t*) f.d_shl, (const int32_t*) f.m_shl, GdnFold::kShadow * kSegRowWords, cs);
}

void Verifier::fold_record_layer(int64_t gi, const basalt::kernels::DecRecArgs& ra, int n, cudaStream_t cs) {
    using namespace basalt::kernels;
    GdnFold& f = *fold_;
    const int max_n = std::min(n, kVerifySegMaxT);
    dec_gdn_rec_seg_split_fold(ra, segf_, (size_t) gi * f.gdn_floats, std::min(n, segf_cap_), max_n, n, cs, gab_, f.d_tab,
                               (size_t) gi * f.p_layer);
    if (f.mode < 2) return;
    // the shadow: today's recurrence on the sampled slots' rows of this layer, its outputs to its own buffers
    constexpr int K = GdnFold::kShadow, T = kVerifySegMaxT;
    DecRecArgs sa = ra;
    sa.o = f.sh_o;
    sa.yq = f.sh_yq;
    dec_gdn_rec_seg_split(sa, f.d_shw, (size_t) gi * f.gdn_floats, K, max_n, n, cs, f.d_shdst, (size_t) gi * K * T * ra.C,
                          (size_t) gi * K * T * ra.h_v, gab_);
    for (int i = 0; i < K; ++i) {
        GdnFoldCheck c;
        c.a = f.d_shl; c.b = f.d_shw; c.idx = i;
        c.state_off = (size_t) gi * f.gdn_floats; c.state_words = f.gdn_floats;
        c.a_o = ra.o; c.b_o = f.sh_o; c.o_words = f.vd;
        c.a_yq = static_cast<const uint8_t*>(ra.yq); c.b_yq = f.sh_yq; c.yq_bytes = f.yq_row;
        c.counters = f.d_cnt + 4 * i;
        gdn_fold_check(c, cs);
    }
}

void Verifier::fold_record_commit(int R, cudaStream_t cs) {
    using namespace basalt::kernels;
    GdnFold& f = *fold_;
    const ModelGeometry& g = *g_;
    const FoldGeom q(g);
    const int64_t MT = max_t_;
    GdnFoldStash a;
    a.rows = segf_; a.n_rows = std::min(R, segf_cap_);
    a.h = h_L_; a.gate = gate_L_; a.beta = beta_L_;
    a.h_stride = (size_t) MT * q.C; a.gb_stride = (size_t) MT * q.HV;
    a.C = q.C; a.h_k = q.HK; a.h_v = q.HV; a.n_layers = f.n_gdn;
    a.p = f.P; a.p_slot = f.p_slot; a.p_layer = f.p_layer;
    gdn_fold_stash(a, cs);
}

// ---- settle, restore, zero ----

bool Verifier::fold_boundary_check(int slot, std::string& err) {
    using namespace basalt::kernels;
    GdnFold& f = *fold_;
    for (int i = 0; i < GdnFold::kShadow; ++i) {
        if (f.sample[i] != slot || !f.sh_valid[i]) continue;
        f.h_bnd[0] = SegRow{fold_gdn_base(slot), 0, 0, 0, 0, slot, 0, nullptr};
        f.h_bnd[1] = SegRow{f.sh_state[i], 0, 0, 0, 0, slot, 0, nullptr};
        GdnFoldCheck c;
        c.a = f.m_bnd; c.b = f.m_bnd + 1;
        c.state_words = (size_t) f.n_gdn * f.gdn_floats;
        c.counters = f.d_cnt + 4 * i + 2;
        gdn_fold_check(c, cs_);
        if (const cudaError_t se = cudaStreamSynchronize(cs_); se != cudaSuccess) {
            err = "gdn fold check: slot " + std::to_string(slot) + "'s boundary compare: " + cudaGetErrorString(se);
            if (f.check_err.empty()) f.check_err = err;
            return false;
        }
        uint64_t before[4];
        std::copy(f.cnt[i], f.cnt[i] + 4, before);
        if (!fold_poll(err)) return false;
        if (f.cnt[i][2] != before[2] + 1) {   // the boundary's one comparison did not run
            err = "gdn fold check: slot " + std::to_string(slot) + "'s boundary was not compared";
            if (f.check_err.empty()) f.check_err = err;
            return false;
        }
        fold_note(i, before, 3, "the settled GDN state");
    }
    return true;
}

bool Verifier::fold_settle(const int* slots, int n, const char* why, bool writes, std::string& err) {
    using namespace basalt::kernels;
    if (fold_ == nullptr) return true;
    const OnDevice on_device(device_);
    GdnFold& f = *fold_;
    if (!fold_confirm_commit(err)) return false;
    const int ns = f.book.n_slots();
    std::vector<int> list;
    if (n == 0) for (int b = 0; b < ns; ++b) list.push_back(b);
    else list.assign(slots, slots + n);
    int items = 0;
    for (int b : list) {
        if (b < 0 || b >= ns) { err = "gdn fold: settle of slot " + std::to_string(b) + " out of range"; return false; }
        const FoldBook::Pend p = f.book.owner(b).pend;
        if (p == FoldBook::Pend::Indet || p == FoldBook::Pend::Restoring || p == FoldBook::Pend::Released) {
            err = std::string("gdn fold: slot ") + std::to_string(b) + "'s GDN state is " + FoldBook::name(p) + " (" + why + ")";
            return false;
        }
        if (!f.book.needs_settle(b)) continue;
        if (f.fault == 2 && b == f.sample[0]) { ++f.fault_hits; continue; }
        f.h_set[items++] = GdnFoldSettle{fold_gdn_base(b), f.P + (size_t) b * f.p_slot, f.book.owner(b).k, 0};
    }
    if (items > 0) {
        const FoldGeom q(*g_);
        gdn_fold_settle(f.m_set, items, f.n_gdn, f.gdn_floats, f.p_layer, q.HK, q.HV, cs_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) {
            for (int b : list) if (f.book.needs_settle(b)) f.book.settle_failed(b);
            err = std::string("gdn fold: a settle failed: ") + cudaGetErrorString(se);
            if (f.mode >= 2 && f.check_err.empty()) f.check_err = err;   // its boundaries go uncompared
            return false;
        }
        ++f.settles;
        f.settle_why[why] += 1;
    }
    for (int b : list) {
        if (f.book.needs_settle(b)) f.settled += (uint64_t) f.book.owner(b).k;
        f.book.settled(b);
        if (f.mode < 2) continue;
        if (!fold_boundary_check(b, err)) return false;
        if (writes)
            for (int i = 0; i < GdnFold::kShadow; ++i)
                if (f.sample[i] == b) f.sh_valid[i] = false;
    }
    return fold_check_ok(err);
}

bool Verifier::fold_restore_begin(int slot, std::string& err) {
    if (fold_ == nullptr) return true;
    GdnFold& f = *fold_;
    if (!fold_confirm_commit(err)) return false;
    if (slot < 0 || slot >= f.book.n_slots()) { err = "gdn fold: restore of a slot out of range"; return false; }
    if (f.book.needs_settle(slot) && !fold_settle(&slot, 1, "restore", true, err)) return false;
    std::string why;
    if (!f.book.restore_begin(slot, why)) { err = "gdn fold: " + why; return false; }
    for (int i = 0; i < GdnFold::kShadow; ++i)
        if (f.sample[i] == slot) f.sh_valid[i] = false;
    return true;
}

bool Verifier::fold_restored(int slot, std::string& err) {
    if (fold_ == nullptr) return true;
    if (slot < 0 || slot >= fold_->book.n_slots()) { err = "gdn fold: restore of a slot out of range"; return false; }
    std::string why;
    if (!fold_->book.restored(slot, why)) { err = "gdn fold: " + why; return false; }
    return true;
}

void Verifier::fold_zeroed(int slot, bool ok) {
    if (fold_ == nullptr || slot < 0 || slot >= fold_->book.n_slots()) return;
    GdnFold& f = *fold_;
    if (ok) f.book.zeroed(slot);
    else f.book.zero_failed(slot);
    f.last_k[(size_t) slot] = 0;
    for (int i = 0; i < GdnFold::kShadow; ++i)
        if (f.sample[i] == slot) f.sh_valid[i] = false;
}

bool Verifier::fold_zero_check(int slot, std::string& err) {
    if (fold_ == nullptr || fold_->mode < 2 || slot < 0 || slot >= fold_->book.n_slots()) return true;
    GdnFold& f = *fold_;
    const FoldBook::Pend p = f.book.owner(slot).pend;
    if (p != FoldBook::Pend::None && p != FoldBook::Pend::Pending) return true;   // nothing current to compare
    if (fold_settle(&slot, 1, "zero", true, err)) return true;
    if (f.check_err.empty() && (f.mismatch.empty() || f.fault != 0))   // (not check mode's own stop)
        f.check_err = "slot " + std::to_string(slot) + "'s outgoing state: " + err;
    return false;
}

bool Verifier::fold_release(int slot, std::string& err) {
    if (fold_ == nullptr) return true;
    GdnFold& f = *fold_;
    if (slot < 0 || slot >= f.book.n_slots()) { err = "gdn fold: release of a slot out of range"; return false; }
    bool ok = fold_confirm_commit(err);
    ok = ok && fold_zero_check(slot, err);   // check mode: the outgoing state compared while it is still there
    f.book.released(slot);                   // released whatever the check found: the memory goes back regardless
    f.last_k[(size_t) slot] = 0;
    for (int i = 0; i < GdnFold::kShadow; ++i)
        if (f.sample[i] == slot) f.sh_valid[i] = false;
    return ok;
}

// the check's verdict on the totals as last read: empty when it passed
std::string Verifier::fold_verdict() const {
    const GdnFold& f = *fold_;
    if (!f.check_err.empty()) return f.check_err;
    uint64_t differ = 0;
    for (int i = 0; i < GdnFold::kShadow; ++i) differ += f.sample[i] < 0 ? 0 : f.cnt[i][1] + f.cnt[i][3];
    if (f.fault != 0) {
        const std::string pl = "fault " + std::to_string(f.fault) + " planted " + std::to_string(f.fault_hits) + " times";
        if (f.fault_hits == 0) return "fault " + std::to_string(f.fault) + " not exercised";
        if (differ == 0) return pl + ", no difference found";
        return (f.mismatch.empty() ? std::to_string(differ) + " words differ" : f.mismatch) + " (" + pl + ")";
    }
    if (!f.mismatch.empty()) return f.mismatch;
    if (differ > 0) return std::to_string(differ) + " words differ";
    for (int i = 0; i < GdnFold::kShadow; ++i) {
        if (f.sample[i] < 0) continue;
        const std::string sl = "slot " + std::to_string(f.sample[i]) + ": ";
        if (f.win_checked[i] == 0) return sl + "no window compared";   // (a short window or boundary is a check error)
    }
    return {};
}

std::string Verifier::fold_summary() {
    if (fold_ == nullptr) return {};
    const GdnFold& f = *fold_;
    std::string pe;
    if (f.mode >= 2) (void) fold_poll(pe);   // a failed read is the check's failure below
    std::string s = std::to_string(f.windows) + " windows, " + std::to_string(f.folded) + " rows folded, " +
                    std::to_string(f.stashed) + " stashed, " + std::to_string(f.settled) + " settled in " +
                    std::to_string(f.settles) + " settles";
    std::string w;
    for (const auto& [why, c] : f.settle_why) w += (w.empty() ? "" : ", ") + why + " " + std::to_string(c);
    if (!w.empty()) s += " (" + w + ")";
    if (f.mode >= 2) {
        uint64_t c[4] = {};
        std::string per;
        for (int i = 0; i < GdnFold::kShadow; ++i) {
            if (f.sample[i] < 0) continue;
            for (int j = 0; j < 4; ++j) c[j] += f.cnt[i][j];
            per += std::string(per.empty() ? "" : ", ") + "slot " + std::to_string(f.sample[i]) + " " +
                   std::to_string(f.cnt[i][0]) + "/" + std::to_string(f.cnt[i][1]) + "/" + std::to_string(f.cnt[i][2]) + "/" +
                   std::to_string(f.cnt[i][3]);
        }
        s += "; check: " + std::to_string(c[0]) + " window comparisons, " + std::to_string(c[1]) + " words differ; " +
             std::to_string(c[2]) + " boundary comparisons, " + std::to_string(c[3]) + " words differ (" + per + ")";
        const std::string bad = fold_verdict();
        s += bad.empty() ? "; check passed" : "; check FAILED: " + bad;
    }
    return s;
}

}  // namespace basalt::core
