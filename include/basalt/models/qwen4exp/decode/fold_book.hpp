// include/basalt/models/qwen4exp/decode/fold_book.hpp - the GDN fold's books (--exp gdn_fold): per physical slot, the
// pending rows its recurrence state lacks and where they are in their life, and the verifier's one outstanding batch
// window as a ticket a keep must name.  Host state only, no device calls: the verifier calls it at each step of a
// window, a commit, a settle, a restore and a zero, and refuses what it refuses.
//
// A slot's pending rows: a commit's kept rows of a multi-row segment go to the slot's rows in P (STAGED while the
// commit graph runs, PENDING once it is confirmed) instead of into its state; the slot's next fold window replays them
// first (INFLIGHT, NONE once confirmed), or a settle does.  A failure that may have left some layers replayed and others
// not is INDET; a restore's destination is RESTORING until the restore completes; a slot whose state memory went back
// with its cells is RELEASED until a zero or a restore.  None of them is ever replayed or exposed.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class FoldBook {
public:
    static constexpr int kMaxSeg = 64;   // segments a window (kMaxBatchSlots)
    static constexpr int kMaxK = 8;      // pending rows a slot (kFoldMaxK)
    enum class Pend : uint8_t { None, Staged, Pending, Inflight, Restoring, Indet, Released };
    enum class Tk : uint8_t { None, Launched, Confirmed, Consumed, Dead };
    struct Owner {
        uint32_t gen = 0;    // bumped by a completed zero or restore: a keep or view of an older one is refused
        Pend pend = Pend::None;
        int k = 0;           // pending rows (STAGED, PENDING, INFLIGHT)
    };
    struct Ticket {
        uint64_t id = 0;
        int nseg = 0;
        Tk st = Tk::None;
        int slot[kMaxSeg] = {};
        uint32_t gen[kMaxSeg] = {};
        int len[kMaxSeg] = {};
    };

    explicit FoldBook(int n_slots = 0) : own_((size_t) std::max(n_slots, 0)) {}
    int n_slots() const { return (int) own_.size(); }
    const Owner& owner(int slot) const { return own_[(size_t) slot]; }
    const Ticket& ticket() const { return tk_; }
    static const char* name(Pend p) {
        switch (p) {
        case Pend::None: return "none";
        case Pend::Staged: return "staged";
        case Pend::Pending: return "pending";
        case Pend::Inflight: return "in flight";
        case Pend::Restoring: return "restoring";
        case Pend::Indet: return "indeterminate";
        case Pend::Released: return "released";
        }
        return "?";
    }

    // ---- a window ----
    /// Staging begins: the outstanding window can no longer be kept (an unkept one is abandoned).  Before any table is
    /// recycled.
    void stage_begin() {
        if (tk_.st == Tk::Launched || tk_.st == Tk::Confirmed) tk_.st = Tk::Dead;
    }
    /// Every slot of the window can take part: its state is current or its pending rows are confirmed.
    bool usable(const int* slots, int S, std::string& why) const {
        if (S < 1 || S > kMaxSeg) { why = "a fold window of " + std::to_string(S) + " segments"; return false; }
        for (int i = 0; i < S; ++i) {
            if (!valid(slots[i])) { why = "slot " + std::to_string(slots[i]) + " out of range"; return false; }
            const Pend p = own_[(size_t) slots[i]].pend;
            if (p != Pend::None && p != Pend::Pending) {
                why = "slot " + std::to_string(slots[i]) + "'s GDN state is " + name(p);
                return false;
            }
        }
        return true;
    }
    /// The rows the slot's fold entry replays.
    int fold_k(int slot) const { return own_[(size_t) slot].pend == Pend::Pending ? own_[(size_t) slot].k : 0; }
    /// The window's graph was launched: its ticket is published and the slots' pending rows are in flight.
    uint64_t launched(const int* slots, const int* lens, int S) {
        tk_ = Ticket{};
        tk_.id = ++ctr_;
        tk_.nseg = S;
        tk_.st = Tk::Launched;
        for (int i = 0; i < S; ++i) {
            Owner& o = own_[(size_t) slots[i]];
            tk_.slot[i] = slots[i];
            tk_.gen[i] = o.gen;
            tk_.len[i] = lens[i];
            if (o.pend == Pend::Pending) o.pend = Pend::Inflight;
        }
        return tk_.id;
    }
    /// The window finished and every check passed: its pending rows are in the states.
    void confirmed() {
        if (tk_.st != Tk::Launched) return;
        tk_.st = Tk::Confirmed;
        for (int i = 0; i < tk_.nseg; ++i) {
            Owner& o = own_[(size_t) tk_.slot[i]];
            if (o.pend == Pend::Inflight) { o.pend = Pend::None; o.k = 0; }
        }
    }
    /// The window failed after its launch, or after its confirmation outside the verifier: any of its slots may hold some
    /// layers' replay and not others'.
    void window_failed() {
        if (tk_.st != Tk::Launched && tk_.st != Tk::Confirmed) return;
        tk_.st = Tk::Dead;
        for (int i = 0; i < tk_.nseg; ++i) indet(tk_.slot[i]);
    }

    // ---- the keep ----
    /// A keep of window `id` by slots[] (in the window's order) as their sessions know them (gens[]).
    bool keep_ok(uint64_t id, const int* slots, const uint32_t* gens, int n, const int* n_keep, std::string& why) const {
        if (tk_.st == Tk::Consumed && tk_.id == id) { why = "a second commit of one window"; return false; }
        if (tk_.st != Tk::Confirmed || tk_.id != id) { why = "the window to keep is not the last confirmed one"; return false; }
        if (n != tk_.nseg) { why = "the kept rows do not match the window's segments"; return false; }
        for (int i = 0; i < n; ++i) {
            if (slots[i] != tk_.slot[i]) { why = "the kept slots are not the window's, in its order"; return false; }
            if (gens[i] != tk_.gen[i] || own_[(size_t) slots[i]].gen != tk_.gen[i]) {
                why = "slot " + std::to_string(slots[i]) + " changed hands since its window";
                return false;
            }
            if (const Pend p = own_[(size_t) slots[i]].pend; p != Pend::None) {
                why = "slot " + std::to_string(slots[i]) + "'s GDN state is " + name(p);
                return false;
            }
            if (n_keep[i] < 1 || n_keep[i] > tk_.len[i]) { why = "a kept row count out of range"; return false; }
        }
        return true;
    }
    /// The commit graph was launched: a multi-row segment's kept rows are staged into its slot's pending rows.
    void commit_launched(const int* n_keep) {
        tk_.st = Tk::Consumed;
        for (int i = 0; i < tk_.nseg; ++i) {
            Owner& o = own_[(size_t) tk_.slot[i]];
            if (tk_.len[i] > 1) { o.pend = Pend::Staged; o.k = std::min(n_keep[i], kMaxK); }
        }
    }
    /// The commit graph could not be launched, or its end failed: its slots' conv history may be partly advanced.
    void commit_failed() {
        tk_.st = Tk::Consumed;
        for (int i = 0; i < tk_.nseg; ++i) indet(tk_.slot[i]);
    }
    /// The commit graph finished: its staged rows are pending.
    void commit_confirmed() {
        if (tk_.st != Tk::Consumed) return;
        for (int i = 0; i < tk_.nseg; ++i) {
            Owner& o = own_[(size_t) tk_.slot[i]];
            if (o.pend == Pend::Staged) o.pend = Pend::Pending;
        }
    }

    // ---- settle, restore, zero ----
    bool needs_settle(int slot) const { return own_[(size_t) slot].pend == Pend::Pending && own_[(size_t) slot].k > 0; }
    void settled(int slot) {
        Owner& o = own_[(size_t) slot];
        if (o.pend == Pend::Pending) { o.pend = Pend::None; o.k = 0; }
    }
    void settle_failed(int slot) { indet(slot); }
    /// The state may be read or written by another path: it must be current (a pending slot settles first).
    bool exposable(int slot, std::string& why) const {
        const Pend p = own_[(size_t) slot].pend;
        if (p == Pend::None) return true;
        why = std::string("slot ") + std::to_string(slot) + "'s GDN state is " + name(p);
        return false;
    }
    /// A restore is about to write the slot's state (pending rows settled first): nothing may use it until restored().
    bool restore_begin(int slot, std::string& why) {
        Owner& o = own_[(size_t) slot];
        if (o.pend == Pend::Staged || o.pend == Pend::Inflight || o.pend == Pend::Pending) {
            why = std::string("slot ") + std::to_string(slot) + "'s GDN state is " + name(o.pend) + " at a restore";
            return false;
        }
        o.pend = Pend::Restoring;
        o.k = 0;
        kill_ticket(slot);
        return true;
    }
    bool restored(int slot, std::string& why) {
        Owner& o = own_[(size_t) slot];
        if (o.pend != Pend::Restoring) {
            why = std::string("slot ") + std::to_string(slot) + " restored without running_restore_begin";
            return false;
        }
        o.pend = Pend::None;
        ++o.gen;
        return true;
    }
    /// The slot's state was zeroed (the zero's own sync succeeded): a new sequence's.
    void zeroed(int slot) {
        Owner& o = own_[(size_t) slot];
        o.pend = Pend::None;
        o.k = 0;
        ++o.gen;
        kill_ticket(slot);
    }
    /// The slot's state memory goes back with its cells (its conversation left): no state until a zero or a restore.
    void released(int slot) {
        Owner& o = own_[(size_t) slot];
        o.pend = Pend::Released;
        o.k = 0;
        kill_ticket(slot);
    }
    /// The zero failed: the state is neither the old sequence's nor a new one's, and the window that named it is dead.
    void zero_failed(int slot) {
        indet(slot);
        kill_ticket(slot);
    }

    // ---- the fold off for an image and back (Verifier::fold_suspend / fold_resume) ----
    /// The slots whose pending rows must settle before the fold goes off.
    void settle_slots(std::vector<int>& out) const {
        out.clear();
        for (int s = 0; s < n_slots(); ++s)
            if (needs_settle(s)) out.push_back(s);
    }
    /// After the settles: no slot is between two states (a released slot holds none).
    bool suspendable(std::string& why) const {
        for (int s = 0; s < n_slots(); ++s) {
            const Pend p = own_[(size_t) s].pend;
            if (p == Pend::None || p == Pend::Pending || p == Pend::Released) continue;
            why = "slot " + std::to_string(s) + "'s GDN state is " + name(p);
            return false;
        }
        return true;
    }
    /// The fold comes back: the windows without it wrote every state in place.  Generations and ticket ids go
    /// on, so the sessions' views stay valid; a window launched before cannot be kept.  A released slot's memory
    /// is still gone: it stays released until a zero or a restore takes it back.
    void resume_current() {
        for (Owner& o : own_) {
            if (o.pend == Pend::Released) continue;
            o.pend = Pend::None;
            o.k = 0;
        }
        if (tk_.st == Tk::Launched || tk_.st == Tk::Confirmed) tk_.st = Tk::Dead;
    }

private:
    std::vector<Owner> own_;
    Ticket tk_;
    uint64_t ctr_ = 0;
    bool valid(int slot) const { return slot >= 0 && slot < (int) own_.size(); }
    void indet(int slot) {
        Owner& o = own_[(size_t) slot];
        if (o.pend != Pend::Restoring) o.pend = Pend::Indet;
        o.k = 0;
    }
    void kill_ticket(int slot) {
        if (tk_.st != Tk::Launched && tk_.st != Tk::Confirmed) return;
        for (int i = 0; i < tk_.nseg; ++i)
            if (tk_.slot[i] == slot) tk_.st = Tk::Dead;
    }
};

}  // namespace basalt::core
