#pragma once

#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core::verify_detail {

enum class TablePuts { Skipped, Published, Failed };

// A mirror entry no host table holds: the device's entry is unknown, so the next sync writes it.
inline constexpr int32_t kMirrorUnknown = INT32_MIN;

// Marks every entry of a mirror unknown after a failed upload: a launch may have written part of the tables, and
// the next sync then copies both tables whole whatever the host table holds by then.
inline void mirror_unknown(std::vector<int32_t>& mirror) { std::fill(mirror.begin(), mirror.end(), kMirrorUnknown); }

// Publishes a few changed residency entries as table puts: `want` (the host table, n entries, n even) against
// `mirror` (what the device tables hold).  `rp.tab` is the residency table, written as the aligned int32 pairs that
// hold each change; `tp.tab`, when set, is the blob-address table, addr(slot) per changed entry.  Both are built
// from `want`; the mirror takes the changes once every launch has been accepted, and after a failed launch it is
// all unknown (mirror_unknown).  Skipped: no change, or more than one put carries (the caller copies the span).
template <class Addr, class Launch>
TablePuts publish_table_puts(const int32_t* want, std::vector<int32_t>& mirror, Addr addr,
                             basalt::kernels::DmTablePut& rp, basalt::kernels::DmTablePut& tp,
                             std::vector<uint32_t>& ch, Launch launch) {
    constexpr size_t kMax = (size_t) basalt::kernels::kDmTablePutMax;
    const size_t n = mirror.size();
    ch.clear();
    if (n % 2 != 0) return TablePuts::Skipped;
    for (size_t i = 0; i < n; ++i)
        if (want[i] != mirror[i]) {
            ch.push_back((uint32_t) i);
            if (ch.size() > kMax) return TablePuts::Skipped;
        }
    if (ch.empty()) return TablePuts::Skipped;
    rp.n = 0;
    tp.n = 0;
    for (const uint32_t i : ch) {
        const uint32_t w = i / 2;
        if (rp.n == 0 || rp.idx[rp.n - 1] != w) {
            rp.idx[rp.n] = w;
            rp.val[rp.n] = (unsigned long long) (uint32_t) want[2 * (size_t) w] |
                           ((unsigned long long) (uint32_t) want[2 * (size_t) w + 1] << 32);
            ++rp.n;
        }
        if (tp.tab != nullptr) {
            tp.idx[tp.n] = i;
            tp.val[tp.n] = addr(want[i]);
            ++tp.n;
        }
    }
    if (!launch(rp) || (tp.tab != nullptr && !launch(tp))) {
        mirror_unknown(mirror);
        return TablePuts::Failed;
    }
    for (const uint32_t i : ch) mirror[i] = want[i];
    return TablePuts::Published;
}

// Peer addresses ride in kernel arguments to pass the refill copies on the copy engine. The mirror already
// includes the residency update, so a failed address put must force a refresh of both tables on the next sync.
template <class Addr, class Launch>
bool publish_peer_puts(std::vector<int32_t>& mirror, const std::vector<uint32_t>& ch, unsigned long long* tab,
                       Addr addr, Launch launch) {
    constexpr size_t kMax = (size_t) basalt::kernels::kDmTablePutMax;
    basalt::kernels::DmTablePut tp;
    tp.tab = tab;
    for (size_t k = 0; k < ch.size(); k += kMax) {
        tp.n = (int) std::min(ch.size() - k, kMax);
        for (int j = 0; j < tp.n; ++j) {
            tp.idx[j] = ch[k + (size_t) j];
            tp.val[j] = addr(tp.idx[j]);
        }
        if (!launch(tp)) {
            mirror_unknown(mirror);
            return false;
        }
    }
    return true;
}

// Per-layer flag: 1 when at least one expert in the layer is not resident on the main GPU or any peer GPU.
// Unknown mirror sentinels (kMirrorUnknown < 0) are treated conservatively as uncovered.
inline void refresh_cpu_warm_layers(const int32_t* res0, const int32_t* res1,
                                    const std::vector<const int32_t*>& xres,
                                    int n_layers, int n_expert, std::vector<uint8_t>& has_cpu) {
    has_cpu.assign(n_layers > 0 ? (size_t) n_layers : 0, 0);
    if (res0 == nullptr || n_layers <= 0 || n_expert <= 0) return;
    for (int l = 0; l < n_layers; ++l) {
        const size_t base = (size_t) l * (size_t) n_expert;
        for (int e = 0; e < n_expert; ++e) {
            const size_t idx = base + (size_t) e;
            if (res0[idx] >= 0) continue;
            if (res1 != nullptr && res1[idx] >= 0) continue;
            bool on_xpeer = false;
            for (const int32_t* xr : xres)
                if (xr != nullptr && xr[idx] >= 0) {
                    on_xpeer = true;
                    break;
                }
            if (!on_xpeer) {
                has_cpu[(size_t) l] = 1;
                break;
            }
        }
    }
}

}  // namespace basalt::core::verify_detail
