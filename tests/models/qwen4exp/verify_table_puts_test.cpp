#include "models/qwen4exp/decode/verify/table_puts.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using basalt::core::verify_detail::TablePuts;
using basalt::core::verify_detail::publish_table_puts;
using basalt::kernels::DmTablePut;

constexpr size_t kEntries = 40 * 256;   // Qwen4-35B-A3B: layers x experts

unsigned long long addr(int32_t slot) { return slot >= 0 ? 0x10000ull + (unsigned long long) slot * 64 : 0ull; }

// A device's residency table (aligned int32 pairs) and blob-address table in host memory; a launch applies a put the
// way the kernel does, and fails on the call the test names.
struct Device {
    std::vector<int32_t> res;
    std::vector<unsigned long long> ptab;
    int calls = 0, fail_at = -1;

    explicit Device(const std::vector<int32_t>& want) : res(want), ptab(want.size()) {
        for (size_t i = 0; i < want.size(); ++i) ptab[i] = addr(want[i]);
    }
    bool launch(const DmTablePut& p) {
        if (calls++ == fail_at) return false;
        for (int i = 0; i < p.n; ++i) p.tab[p.idx[i]] = p.val[i];
        return true;
    }
    bool holds(const std::vector<int32_t>& want) const {
        if (std::memcmp(res.data(), want.data(), want.size() * 4) != 0) return false;
        for (size_t i = 0; i < want.size(); ++i)
            if (ptab[i] != addr(want[i])) return false;
        return true;
    }
};

struct Case {
    std::vector<int32_t> mirror, want;
    Device dev;
    DmTablePut rp, tp;
    std::vector<uint32_t> ch;

    Case(const std::vector<int32_t>& start, bool with_ptab = true) : mirror(start), want(start), dev(start) {
        rp.tab = reinterpret_cast<unsigned long long*>(dev.res.data());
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
    for (int fail_at : {0, 1}) {   // a failed launch leaves the mirror, and the retry with the same host table completes
        Case c(start);
        change(c.want, 41, rng);
        c.dev.fail_at = fail_at;
        if (!expect(c.publish() == TablePuts::Failed, "a failed launch was not reported") ||
            !expect(c.mirror == start, "a failed launch advanced the mirror") ||
            !expect(!c.dev.holds(c.want), "the failed publication already holds"))
            return 1;
        const std::vector<uint32_t> first = c.ch;
        c.dev.fail_at = -1;
        if (!expect(c.publish() == TablePuts::Published, "the retry was not published") ||
            !expect(c.ch == first, "the retry carried other entries") ||
            !expect(c.dev.holds(c.want), "the retry left a device table stale") ||
            !expect(c.mirror == c.want, "the retry did not advance the mirror"))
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
            !expect(std::memcmp(c.dev.res.data(), c.want.data(), kEntries * 4) == 0, "the residency-only put's table"))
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
    std::printf("verify table puts: ok\n");
    return 0;
}
