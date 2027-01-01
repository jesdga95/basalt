#include "basalt/core/expert_batch.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

float output(int expert, int token, int channel) {
    return (expert % 17 - 8) * 0.25f + (token + 1) * 0.03125f + (channel % 31) * 0.001953125f;
}
}  // namespace

int main() {
    using Batch = basalt::core::ExpertBatch<8, 8>;
    Batch batch;
    std::string err;
    {
        const int32_t ids[] = {5, 2, 7, 2, 1, 5, 7, 5, 2};
        const int32_t experts[] = {5, 2, 7, 1};
        const int rows[] = {0, 1, 2, 1, 3, 0, 2, 0, 1};
        check(batch.group(ids, 3, 3, 8, err), "a routing matrix groups");
        check(batch.n_unique == 4, "each distinct expert has one group");
        check(std::equal(std::begin(experts), std::end(experts), batch.experts.begin()), "first-use order");
        check(std::equal(std::begin(rows), std::end(rows), batch.row_expert.begin()), "original output-row mapping");
    }
    // At full width, every routed row must be returned once and reduced in its original pick order.
    uint64_t rng = 19;
    for (int trial = 0; trial < 16; ++trial) {
        constexpr int tokens = 8, picks = 8, width = 4096, count = 288;
        std::array<int32_t, tokens * picks> ids;
        for (int t = 0; t < tokens; ++t) {
            std::set<int32_t> seen;
            for (int k = 0; k < picks;) {
                rng = rng * 6364136223846793005ull + 1;
                const int32_t e = (int32_t) ((rng >> 32) % count);
                if (seen.insert(e).second) ids[(size_t) t * picks + k++] = e;
            }
        }
        check(batch.group(ids.data(), tokens, picks, count, err), "full routing batch groups");
        const std::set<int32_t> distinct(ids.begin(), ids.end());
        check(batch.n_unique == (int) distinct.size(), "no missing or duplicate groups");
        std::array<int, tokens * picks> covered{};
        std::vector<float> rows((size_t) tokens * picks * width);
        int previous = -1;
        for (int u = 0; u < batch.n_unique; ++u) {
            const int e = batch.experts[(size_t) u];
            const int first = (int) (std::find(ids.begin(), ids.end(), e) - ids.begin());
            check(first > previous, "group order follows first routed use");
            previous = first;
            const auto& use = batch.uses[(size_t) u];
            check(use.nt == (int) std::count(ids.begin(), ids.end(), e), "all uses of the expert are grouped");
            for (int j = 0; j < use.nt; ++j) {
                const int r = use.row[j], t = use.tok[j];
                check(r >= 0 && r < tokens * picks && t == r / picks, "token and row agree");
                check(ids[(size_t) r] == e && batch.row_expert[(size_t) r] == u, "mapping is reversible");
                ++covered[(size_t) r];
                for (int c = 0; c < width; ++c) rows[(size_t) r * width + c] = output(e, t, c);
            }
        }
        check(std::all_of(covered.begin(), covered.end(), [](int n) { return n == 1; }), "every output row is owned once");
        bool equal = true;
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < width; ++c) {
                double reference = 0, grouped = 0;
                for (int k = 0; k < picks; ++k) {
                    const int r = t * picks + k;
                    const double weight = (r % 11 - 5) * 0.0625;
                    reference += weight * output(ids[(size_t) r], t, c);
                    grouped += weight * rows[(size_t) r * width + c];
                }
                equal = equal && reference == grouped;
            }
        }
        check(equal, "grouped expert rows preserve the token's weighted result");
    }
    {
        std::array<int32_t, 64> ids;
        for (int r = 0; r < 64; ++r) ids[(size_t) r] = r % 8;
        check(batch.group(ids.data(), 8, 8, 8, err), "an expert may be used by every token");
        check(batch.n_unique == 8, "full reuse keeps one group per expert");
        for (int u = 0; u < 8; ++u) {
            const auto& use = batch.uses[(size_t) u];
            check(use.nt == 8, "per-expert use capacity includes the last token");
            for (int t = 0; t < 8; ++t)
                check(use.tok[t] == t && use.row[t] == t * 8 + u, "full reuse preserves each output row");
        }
    }
    const int32_t valid[] = {0, 1};
    const int32_t duplicate[] = {0, 0}, outside[] = {0, 8}, negative[] = {0, -1};
    auto refused = [&](const int32_t* ids, int tokens, int picks, int count) {
        check(!batch.group(ids, tokens, picks, count, err), "malformed batch is refused");
        check(batch.n_unique == 0 && !err.empty(), "failure publishes no partial batch");
    };
    refused(nullptr, 1, 2, 8);
    refused(valid, 0, 2, 8);
    refused(valid, 9, 2, 8);
    refused(valid, 1, 0, 8);
    refused(valid, 1, 9, 16);
    refused(valid, 1, 2, 1);
    refused(duplicate, 1, 2, 8);
    refused(outside, 1, 2, 8);
    refused(negative, 1, 2, 8);
    check(batch.group(valid, 1, 2, 8, err) && batch.n_unique == 2 && err.empty(), "reuse after failure resets the batch");
    std::puts(failures ? "EXPERT BATCH: failed" : "EXPERT BATCH: ok");
    return failures ? 1 : 0;
}
