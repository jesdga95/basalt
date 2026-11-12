// include/basalt/spec/draft_agree.hpp - how many leading tokens a lookup proposal must share with the drafter
// before the policy is asked about it at all.
//
// The suffix drafter (basalt/spec/suffix_drafter.hpp) proposes what followed an earlier repeat of the sequence's
// current suffix. Taken whenever it proposed more than the MTP, it lost 2-8% on ordinary text, because a short
// repeat in new text is usually a coincidence: measured on the InferArena prompt sets, a copy's first token is
// right about half the time on short chat, where the MTP's first draft is right about nine times in ten. So a
// proposal is only consulted when it and the drafter agree on the leading tokens; the call sites in the models'
// decode paths have required one shared token since before 0.3.0, and the policy then decides whether the
// window pays (basalt/spec/draft_policy.hpp).
//
// `need` makes that depth configurable. 1 is the behaviour every release has had, so the default changes
// nothing. A larger `need` demands a longer shared prefix before a copy is considered: alphallama's prompt-lookup
// drafting defaults to 3 for the same reason (its own note: "on chat a weak match would otherwise displace
// better MTP drafts"). Raising it costs copy rounds on genuinely copy-heavy work and buys them back on new
// text, which is exactly the trade the flag is for.
//
// A proposal shorter than `need` is only ever asked to match its own length, so a large `need` never rejects a
// short proposal outright - it cannot demand tokens nobody proposed.
#pragma once

#include <cstdint>

namespace basalt::spec {

/// Leading tokens the lookup proposal and the drafter's drafts share, at most `need`.
/// `k` is how many tokens the lookup proposed (0 = no match of at least min_match).
inline int draft_agree(const int32_t* lookup, const int32_t* drafter, int k, int need) {
    if (need <= 0 || k <= 0) return 0;
    const int lim = (k < need) ? k : need;
    int i = 0;
    while (i < lim && lookup[i] == drafter[i]) ++i;
    return i;
}

/// The proposal is usable when it exists and shares the whole prefix it can be asked about:
/// min(need, k) leading tokens. With need = 1 this is exactly `lookup[0] == drafter[0]`.
inline bool draft_agree_ok(const int32_t* lookup, const int32_t* drafter, int k, int need) {
    if (k <= 0) return false;
    const int lim = (k < need) ? k : need;
    return draft_agree(lookup, drafter, k, need) >= lim;
}

}  // namespace basalt::spec
