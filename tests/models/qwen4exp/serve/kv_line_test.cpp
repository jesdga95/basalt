// tests/models/qwen4exp/serve/kv_line_test.cpp - the elastic KV line's text: the one-card line, then a part per later card (host only).
#include "basalt/models/qwen4exp/serve/kv_line.hpp"
#include "basalt/models/qwen4exp/serve/usage_counts.hpp"

#include <cstdio>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using basalt::models::qwen4exp::serve::KvLineStage;
    using basalt::models::qwen4exp::serve::kv_line_text;
    const std::vector<KvLineStage> none;
    check(kv_line_text(4096, 1, 16, 32, none) == "elastic KV: slot 1 backs 4096 cells, the expert cache 16 of 32 slots",
          "no stages: the one-card line");
    check(kv_line_text(0, 0, 0, 0, none) == "elastic KV: slot 0 backs 0 cells, the expert cache 0 of 0 slots",
          "no stages, an empty cache: the same line");
    const std::vector<KvLineStage> one{{0, 8, 16}};
    check(kv_line_text(4096, 1, 16, 32, one) ==
              "elastic KV: slot 1 backs 4096 cells, the expert cache 16 of 32 slots, CUDA0 8 of 16",
          "one later card: its part appended");
    const std::vector<KvLineStage> two{{0, 8, 16}, {1, 4, 12}};
    check(kv_line_text(4096, 1, 16, 32, two) ==
              "elastic KV: slot 1 backs 4096 cells, the expert cache 16 of 32 slots, CUDA0 8 of 16, CUDA1 4 of 12",
          "two stages: two parts appended in order");
    using basalt::models::qwen4exp::serve::usage_counts_wanted;
    check(usage_counts_wanted(1, 1, true, 64), "one card, all experts resident, elastic KV: usage counted (the shrink's retention guard reads it)");
    check(!usage_counts_wanted(1, 1, true, 0), "one card, all experts resident, no elastic KV: no usage counts");
    check(usage_counts_wanted(1, 1, false, 0), "one card, experts not all resident: usage counted (upstream)");
    check(!usage_counts_wanted(1, 0, true, 64), "elastic KV, no adaptive swaps: no usage counts");
    check(!usage_counts_wanted(0, 1, false, 64), "no adaptation rounds: no usage counts");
    using basalt::models::qwen4exp::serve::surprise_weight;
    check(surprise_weight(1.0) == 1.0f, "full acceptance: neutral weight");
    check(surprise_weight(0.0) == 2.0f, "no acceptance: clamped at the ceiling");
    check(surprise_weight(0.5) == 1.5f, "half acceptance: 1.5x");
    check(surprise_weight(-1.0) == 2.0f && surprise_weight(2.0) == 0.5f, "out-of-range acceptance: clamped both ways");
    return failures ? 1 : 0;
}
