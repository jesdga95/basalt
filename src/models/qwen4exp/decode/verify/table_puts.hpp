#pragma once

#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core::verify_detail {

enum class TablePuts { Skipped, Published, Failed };

// Publishes a few changed residency entries as table puts: `want` (the host table, n entries, n even) against
// `mirror` (what the device tables hold).  `rp.tab` is the residency table, written as the aligned int32 pairs that
// hold each change; `tp.tab`, when set, is the blob-address table, addr(slot) per changed entry.  Both are built
// from `want`, and the mirror takes the changes only once every launch has been accepted: a failed launch leaves
// it as it was, so the next call publishes the same changes again.  Skipped: no change, or more than one put
// carries (the caller copies the span instead).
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
    if (!launch(rp) || (tp.tab != nullptr && !launch(tp))) return TablePuts::Failed;
    for (const uint32_t i : ch) mirror[i] = want[i];
    return TablePuts::Published;
}

}  // namespace basalt::core::verify_detail
