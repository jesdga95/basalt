#include "models/qwen4exp/decode/verify/table_puts.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using basalt::core::verify_detail::kMirrorUnknown;
using basalt::core::verify_detail::TablePuts;
using basalt::core::verify_detail::publish_table_puts;
using basalt::core::verify_detail::publish_peer_puts;
using basalt::kernels::DmTablePut;

constexpr size_t kEntries = 40 * 256;   // Qwen4-35B-A3B: layers x experts

unsigned long long addr(int32_t slot) { return slot >= 0 ? 0x10000ull + (unsigned long long) slot * 64 : 0ull; }

// A device's residency table (64-bit words, each an aligned pair of int32 entries) and blob-address table in host
// memory; a launch applies a put the way the kernel does, and fails on the calls the test names.
struct Device {
    std::vector<unsigned long long> res;
    std::vector<unsigned long long> ptab;
    int calls = 0, fail_at = -1;

    explicit Device(const std::vector<int32_t>& want) : res((want.size() + 1) / 2), ptab(want.size()) {
        std::memcpy(res.data(), want.data(), want.size() * 4);
        for (size_t i = 0; i < want.size(); ++i) ptab[i] = addr(want[i]);
    }
    bool launch(const DmTablePut& p) {
        if (calls++ == fail_at) return false;
        for (int i = 0; i < p.n; ++i) p.tab[p.idx[i]] = p.val[i];
        return true;
    }
    std::vector<int32_t> entries(size_t n) const {
        std::vector<int32_t> e(n);
        std::memcpy(e.data(), res.data(), n * 4);
        return e;
    }
    bool holds(const std::vector<int32_t>& want) const {
        if (entries(want.size()) != want) return false;
        for (size_t i = 0; i < want.size(); ++i)
            if (ptab[i] != addr(want[i])) return false;
        return true;
    }
    // what the caller's span copies do once the puts are skipped: both tables whole from the host table
    void copy_all(const std::vector<int32_t>& want, std::vector<int32_t>& mirror) {
        std::memcpy(res.data(), want.data(), want.size() * 4);
        for (size_t i = 0; i < want.size(); ++i) ptab[i] = addr(want[i]);
        mirror = want;
    }
};

struct Case {
    std::vector<int32_t> mirror, want;
    Device dev;
    DmTablePut rp, tp;
    std::vector<uint32_t> ch;

    Case(const std::vector<int32_t>& start, bool with_ptab = true) : mirror(start), want(start), dev(start) {
        rp.tab = dev.res.data();
        tp.tab = with_ptab ? dev.ptab.data() : nullptr;
    }
    TablePuts publish() {
        return publish_table_puts(want.data(), mirror, addr, rp, tp, ch,
                                  [&](const DmTablePut& p) { return dev.launch(p); });
    }
};

std::vector<int32_t> start_table() {
    std::vector<int32_t> t(kEntries);
    for (size_t i = 0; i < kEntries; ++i) t[i] = i % 3 == 0 ? (int32_t) (i / 3) : -1;
    return t;
}

void change(std::vector<int32_t>& t, size_t n, std::mt19937& rng) {
    for (size_t k = 0; k < n; ++k) {
        const size_t i = rng() % t.size();
        t[i] = t[i] < 0 ? (int32_t) (100000 + k) : -1;
    }
}

bool expect(bool ok, const char* what) {
    if (!ok) std::printf("verify table puts: %s\n", what);
    return ok;
}
}  // namespace

int main() {
    std::mt19937 rng(0x7ab1e);
    const std::vector<int32_t> start = start_table();
    {   // a swap round's changes reach both tables, and the mirror takes them
        Case c(start);
        change(c.want, 41, rng);
        if (!expect(c.publish() == TablePuts::Published, "a round's changes were not published") ||
            !expect(c.dev.holds(c.want), "the device tables do not hold the published changes") ||
            !expect(c.mirror == c.want, "the mirror did not take the published changes"))
            return 1;
    }
    // A failed first or second launch: the mirror is all unknown, so the next sync skips the puts and the span copies
    // write both tables whole, whatever the host table holds by then: the same changes, or an entry the host reverted
    // to its old value after the residency put landed (a slot evicted then back: the device would keep the eviction).
    for (int fail_at : {0, 1})
        for (bool revert : {false, true}) {
            Case c(start);
            change(c.want, 41, rng);
            size_t k = 0;
            while (c.want[k] == start[k]) ++k;   // the first changed entry
            c.dev.fail_at = fail_at;
            if (!expect(c.publish() == TablePuts::Failed, "a failed launch was not reported") ||
                !expect(std::all_of(c.mirror.begin(), c.mirror.end(), [](int32_t v) { return v == kMirrorUnknown; }),
                        "a failed launch left a mirror entry known"))
                return 1;
            if (revert) c.want[k] = start[k];
            c.dev.fail_at = -1;
            const int calls = c.dev.calls;
            if (!expect(c.publish() == TablePuts::Skipped && c.dev.calls == calls,
                        "the sync after a failed launch took the puts"))
                return 1;
            c.dev.copy_all(c.want, c.mirror);
            if (!expect(c.dev.holds(c.want), "the full copy after a failed launch left a table stale") ||
                !expect(c.publish() == TablePuts::Skipped && c.dev.calls == calls, "the synced tables launched again"))
                return 1;
        }
    // Two peer address puts after the residency upload. Either launch can fail, leaving the two tables out of sync.
    for (int fail_at : {-1, 0, 1}) {
        Case c(start);
        for (uint32_t i = 0; i <= (uint32_t) basalt::kernels::kDmTablePutMax; ++i) {
            c.ch.push_back(i * 3);
            c.want[i * 3] = i % 2 == 0 ? (int32_t) (100000 + i) : -1;
        }
        c.mirror = c.want;
        std::memcpy(c.dev.res.data(), c.want.data(), c.want.size() * 4);
        c.dev.fail_at = fail_at;
        const bool ok = publish_peer_puts(c.mirror, c.ch, c.dev.ptab.data(), [&](size_t i) { return addr(c.mirror[i]); },
                                          [&](const DmTablePut& p) { return c.dev.launch(p); });
        if (!expect(ok == (fail_at < 0) && c.dev.holds(c.want) == ok, "peer address puts") ||
            !expect(c.dev.calls == (fail_at < 0 ? 2 : fail_at + 1), "peer address put count") ||
            !expect(ok ? c.mirror == c.want
                       : std::all_of(c.mirror.begin(), c.mirror.end(), [](int32_t v) { return v == kMirrorUnknown; }),
                    "peer mirror after the address puts"))
            return 1;
    }
    {   // one half of a residency pair: the other half is written back unchanged
        Case c(start);
        c.want[7] = 4242;
        if (!expect(c.publish() == TablePuts::Published && c.rp.n == 1 && c.tp.n == 1, "a lone odd half") ||
            !expect(c.dev.holds(c.want), "a lone odd half changed its neighbour"))
            return 1;
    }
    {   // the residency table alone, when there is no address table
        Case c(start, false);
        change(c.want, 9, rng);
        if (!expect(c.publish() == TablePuts::Published && c.dev.calls == 1, "the residency-only put") ||
            !expect(c.dev.entries(kEntries) == c.want, "the residency-only put's table"))
            return 1;
    }
    {   // no change, one put's worth and one entry more
        Case none(start);
        if (!expect(none.publish() == TablePuts::Skipped && none.dev.calls == 0, "an unchanged table launched"))
            return 1;
        for (size_t n : {(size_t) basalt::kernels::kDmTablePutMax, (size_t) basalt::kernels::kDmTablePutMax + 1}) {
            Case c(start);
            for (size_t k = 0; k < n; ++k) c.want[k * 3 + 1] = (int32_t) (200000 + k);
            const bool fits = n <= (size_t) basalt::kernels::kDmTablePutMax;
            const TablePuts r = c.publish();
            if (!expect(r == (fits ? TablePuts::Published : TablePuts::Skipped), "the put capacity boundary") ||
                !expect(fits ? c.dev.holds(c.want) : (c.dev.calls == 0 && c.mirror == start), "the boundary's tables"))
                return 1;
        }
    }
    {   // an odd table length goes to the span copies
        std::vector<int32_t> odd(start.begin(), start.end() - 1);
        Case c(odd);
        c.want[0] = 99;
        if (!expect(c.publish() == TablePuts::Skipped && c.dev.calls == 0, "an odd table length took the puts"))
            return 1;
    }
    {   // refresh_cpu_warm_layers: skip layers covered across main + primary peer + further peers
        using basalt::core::verify_detail::refresh_cpu_warm_layers;
        constexpr int L = 4, NE = 8;
        std::vector<int32_t> r0(L * NE, -1), r1(L * NE, -1), rx(L * NE, -1);
        // Layer 0: all on main; Layer 1: split main + peer1; Layer 2: split main + peer1 + xpeer;
        // Layer 3: one expert uncovered (-1 across all GPUs).
        for (int e = 0; e < NE; ++e) r0[e] = e;
        for (int e = 0; e < NE; ++e) (e < 4 ? r0 : r1)[NE + e] = e;
        for (int e = 0; e < NE; ++e) (e < 2 ? r0 : (e < 5 ? r1 : rx))[2 * NE + e] = e;
        for (int e = 0; e < NE - 1; ++e) (e < 4 ? r0 : r1)[3 * NE + e] = e;
        std::vector<uint8_t> has_cpu;
        refresh_cpu_warm_layers(r0.data(), r1.data(), {rx.data()}, L, NE, has_cpu);
        if (!expect(has_cpu == std::vector<uint8_t>({0, 0, 0, 1}), "multi-GPU coverage")) return 1;
        // Without xpeer, layer 2 has uncovered experts.
        refresh_cpu_warm_layers(r0.data(), r1.data(), {}, L, NE, has_cpu);
        if (!expect(has_cpu == std::vector<uint8_t>({0, 0, 1, 1}), "two-GPU coverage")) return 1;
        // Dynamic eviction on layer 1 flips 0 -> 1; restoring flips 1 -> 0.
        r0[NE + 0] = -1;
        refresh_cpu_warm_layers(r0.data(), r1.data(), {rx.data()}, L, NE, has_cpu);
        if (!expect(has_cpu == std::vector<uint8_t>({0, 1, 0, 1}), "dynamic eviction")) return 1;
        r0[NE + 0] = 0;
        refresh_cpu_warm_layers(r0.data(), r1.data(), {rx.data()}, L, NE, has_cpu);
        if (!expect(has_cpu == std::vector<uint8_t>({0, 0, 0, 1}), "restored coverage")) return 1;
        // Unknown sentinel kMirrorUnknown (< 0) is conservatively treated as uncovered.
        r0[0] = kMirrorUnknown;
        refresh_cpu_warm_layers(r0.data(), nullptr, {}, L, NE, has_cpu);
        if (!expect(has_cpu == std::vector<uint8_t>({1, 1, 1, 1}), "unknown sentinel conservative")) return 1;
    }
    std::printf("verify table puts: ok\n");
    return 0;
}
