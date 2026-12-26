// src/models/mistral5/proposal_test.cpp - sampled draft support, stopping and counter ownership.
#include "models/mistral5/proposal.hpp"

#include <cstdio>
#include <limits>

using namespace basalt::models::mistral5::proposal;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "%s\n", what);
            ++failures;
        }
    };
    basalt::kernels::SamplerParams p;
    p.top_k = 0;
    p.top_p = 1.f;
    p.min_p = .005f;
    p.seed = 0x1122334455667788ull;
    p.counter = 0x100000003ull;
    basalt::kernels::MxScreenRows rows[kDepth]{};
    const int32_t primary[kDepth] = {11, 12, 13};
    for (int j = 0; j < kDepth; ++j) {
        rows[j].n = 2;
        rows[j].id[0] = 40 + j;
        rows[j].id[1] = primary[j];
    }
    Table q{};
    const auto draw = [&] { return plan(rows, primary, kDepth, p, q); };
    check(draw() == 0, "requests without permission to draw proposals keep their original chain");
    p.draw_drafts = true;
    // 24-bit bins from the sampler's draft stream. The next window starts at a new counter
    // even if the target rejects the first proposal and advances only one position.
    check(ticket(p.seed, kDepth * p.counter) == 4953269 && ticket(p.seed, kDepth * p.counter + 1) == 15429675,
          "draft tickets include the high halves of the seed and counter");
    check(draw() == 2 && q.draft[0] == 11 && q.draft[1] == 41, "stop after the first changed draft");
    check(q.ids[0][0] == 11 && q.prob[0][0] == .5f && q.prob[0][1] == .5f &&
          q.ids[0][2] == -1 && q.prob[0][2] == 0.f, "primary wins ties and padding has no mass");
    ++p.counter;
    check(draw() == 1 && q.draft[0] == 40, "the next window does not reuse the rejected suffix");
    p.counter -= 2;
    check(draw() == kDepth && q.draft[2] == 13, "an unchanged chain retains every row");
    auto& tail = rows[kDepth - 1];
    tail.n = 5;
    tail.id[2] = 51;
    tail.id[3] = 52;
    tail.id[4] = 53;
    tail.logit[2] = -3.f;
    tail.logit[3] = -2.f;
    tail.logit[4] = -1.f;
    check(draw() == kDepth && q.ids[2][2] == 53 && q.ids[2][3] == 52, "retain the top four exact scores");
    double total = 0;
    for (float v : q.prob[2]) total += v;
    check(total == 1., "rounded proposal masses sum to one");
    tail.logit[2] = tail.logit[3] = tail.logit[4] = 0.f;
    std::swap(tail.id[2], tail.id[4]);
    check(draw() == kDepth && q.ids[2][0] == primary[2] && q.ids[2][1] == 42 &&
          q.ids[2][2] == 51 && q.ids[2][3] == 52, "equal scores ignore insertion order");
    tail.logit[2] = std::numeric_limits<float>::quiet_NaN();
    check(draw() == 0, "decline the entire chain on a nonfinite score");
    tail.n = 2;
    tail.id[0] = primary[2];
    check(draw() == 0, "decline duplicate support");
    tail.id[0] = 2;
    check(draw() == 0, "exclude the end token");
    tail.id[0] = 42;
    // Scale proposals with temperature. Filtering still belongs to the target.
    rows[0].logit[1] = 1.f;
    p.temperature = .5f;
    p.top_p = .85f;
    p.min_p = .02f;
    const float first = float(std::round(kBins / (1. + std::exp(-2.)))) / kBins;
    for (int k : {0, 8, 32, 33, 64}) {
        p.top_k = k;
        check(draw() > 0 && q.prob[0][0] == first && q.prob[0][1] == 1.f - first,
              "temperature-adjusted proposals retain exact bin masses");
    }
    for (int k : {-1, 1, 7, 65}) {
        p.top_k = k;
        check(!draw(), "unsupported top-k declines correction");
    }
    p.top_k = 0;
    p.min_p = 0.f;
    check(draw() > 0, "uncapped nucleus without a floor");
    p.top_p = 1.f;
    check(!draw(), "unfiltered requests keep the original chain");
    p.min_p = .005f;
    p.temperature = .75f;
    check(draw() > 0, "temperature-adjusted floor");
    auto reject = [&](auto field, auto value) {
        auto other = p;
        other.*field = value;
        check(!eligible(other), "unsupported sampling options decline correction");
    };
    using basalt::kernels::SamplerParams;
    reject(&SamplerParams::temperature, .49f);
    reject(&SamplerParams::temperature, 1.01f);
    reject(&SamplerParams::top_p, .84f);
    reject(&SamplerParams::min_p, .03f);
    reject(&SamplerParams::min_keep, 2);
    reject(&SamplerParams::penalty_last_n, 1);
    reject(&SamplerParams::greedy, true);
    reject(&SamplerParams::draw_drafts, false);
    p.counter = UINT64_MAX;
    check(draw() == 0, "counter overflow disables proposals");
    return failures != 0;
}
