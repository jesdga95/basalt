// The looped adapter's schedule (basalt/model/loop/schedule.hpp): visit order and flags, stage cuts, visit counts,
// gate slots and the host fold.  Host only.
#include "basalt/model/loop/schedule.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace lp = basalt::model::loop;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

lp::Config config(int passes) {
    lp::Config c;
    c.passes = passes;
    c.max_trained = 3;
    c.n_layers = 40;
    c.core_lb = 12;
    c.core_le = 28;
    c.coda = 8;
    c.n_slots = 7;
    c.max_slot = 1;
    c.mixer_layers = {15, 19, 23, 27};
    return c;
}

void test_full_schedule() {
    const lp::Config c = config(3);
    const std::vector<lp::Visit> v = lp::schedule(c, 0, 40);
    check(v.size() == 12 + 16 * 3 + 12, "T=3 visits 72 layers");
    int anchors = 0, entries = 0, mprev = 0, mixers = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        const lp::Visit& s = v[i];
        anchors += s.save_anchor;
        entries += s.entry;
        mprev += s.save_mprev;
        mixers += s.mixer >= 0;
        if (s.save_anchor) check(s.layer == 12 && s.pass == 0, "the anchor is R entering core_lb on pass 0");
        if (s.entry) check(s.layer == 12 && s.pass >= 1 && s.core == 0, "the entry runs before each extra pass's first visit");
        if (s.save_mprev) check(s.layer == 27 && s.pass < 2, "M is kept after the core of every pass but the last");
        if (s.mixer >= 0) check(c.has_mixer(s.layer) && s.pass >= 1 && s.mixer == s.lora, "mixers on the listed layers of extra passes");
        if (s.pass >= 1) check(s.lora == (s.pass - 1) * 16 + s.core, "pass p's LoRA set is (p-1) CL + i");
        if (s.layer >= 28 && s.layer < 36) check(s.lora == 2 * 16 + (int) (s.layer - 28), "the coda's LoRA sets follow the core's");
        if (s.layer >= 36 || s.layer < 12) check(s.lora < 0, "no LoRA outside the core and coda");
        check(s.final == !(c.in_core(s.layer) && s.pass < 2), "a core layer's last visit is its final one");
        const bool next_reads_whole = i + 1 < v.size() && (v[i + 1].entry || v[i + 1].mixer >= 0);
        if (s.save_mprev || next_reads_whole) check(s.materialize, "R is written whole before the entry, a mixer and M");
    }
    check(anchors == 1 && entries == 2 && mprev == 2 && mixers == 8, "anchor, entries, M saves and mixers counted");
    check(v[11].layer == 11 && v[11].materialize, "R entering core_lb is written whole for the anchor");

    const std::vector<int> counts = c.visit_counts();
    int total = 0;
    for (int n : counts) total += n;
    check(total == 72 && counts[12] == 3 && counts[27] == 3 && counts[11] == 1 && counts[28] == 1, "visit counts weight the core");
    check(lp::extra_visits(c, 0, 40, 20) == 2 && lp::extra_visits(c, 0, 40, 30) == 0, "extra visits of a core layer");
}

void test_one_pass() {
    const lp::Config c = config(1);
    const std::vector<lp::Visit> v = lp::schedule(c, 0, 40);
    bool plain = v.size() == 40;
    for (size_t i = 0; i < v.size() && plain; ++i)
        plain = v[i].layer == (int64_t) i && v[i].pass == 0 && v[i].final && !v[i].save_anchor && !v[i].entry && v[i].mixer < 0 &&
                v[i].lora < 0 && !v[i].save_mprev && !v[i].materialize;
    check(plain, "one pass is the base model's layers, nothing added");
    check(c.visit_counts() == std::vector<int>(40, 1), "one pass visits each layer once");
}

void test_stages() {
    const lp::Config c = config(3);
    std::string err;
    check(lp::check_stage(c, 0, 12, err) && lp::check_stage(c, 0, 28, err) && lp::check_stage(c, 28, 40, err), "a cut outside the core");
    check(!lp::check_stage(c, 0, 20, err) && err.find("[12, 28)") != std::string::npos, "a cut inside the core is refused, named");
    err.clear();
    check(!lp::check_stage(c, 20, 40, err) && !err.empty(), "the stage after a cut inside the core too");
    check(lp::runs(c, 0, 28) && !lp::runs(c, 28, 40) && !lp::runs(c, 0, 12), "only the stage holding the core runs it");
    check(lp::runs(c, 4, 30), "the core need not reach the last layer");
    // a split's cuts: every cut at or before the core's first layer or at or after its end runs; one inside is named
    for (int cut = 1; cut < 40; ++cut) {
        err.clear();
        const bool outside = cut <= 12 || cut >= 28;
        const bool ok = lp::check_cuts(c, {0, cut}, 40, err);
        check(ok == outside, ("two stages cut at layer " + std::to_string(cut)).c_str());
        if (!outside)
            check(err.find("cut at layer " + std::to_string(cut) + " ") != std::string::npos,
                  ("the refusal names cut " + std::to_string(cut)).c_str());
    }
    err.clear();
    check(lp::check_cuts(c, {0, 6, 12, 28, 34}, 40, err), "five stages, the core whole in one");
    check(!lp::check_cuts(c, {0, 6, 20, 30}, 40, err) && err.find("cut at layer 20 ") != std::string::npos,
          "of several cuts, the one inside the core is named");
    check(lp::check_cuts(config(1), {0, 20}, 40, err), "one pass: any cut");
    // the stage that runs the core (its card holds the adapter's tables and every loop buffer)
    check(lp::core_stage(c, {0}, 40) == 0, "one stage runs the core");
    check(lp::core_stage(c, {0, 8}, 40) == 1, "a cut before the core: the second stage");
    check(lp::core_stage(c, {0, 12}, 40) == 1, "a cut at the core's first layer: the second stage");
    check(lp::core_stage(c, {0, 28}, 40) == 0, "a cut at the core's end: the first stage");
    check(lp::core_stage(c, {0, 33}, 40) == 0, "a cut after the core: the first stage");
    check(lp::core_stage(c, {0, 4, 8}, 40) == 2 && lp::core_stage(c, {0, 6, 30}, 40) == 1 &&
          lp::core_stage(c, {0, 12, 28}, 40) == 1 && lp::core_stage(c, {0, 28, 34}, 40) == 0,
          "three stages: the one holding the whole core");
    check(lp::core_stage(c, {0, 20}, 40) == -1 && lp::core_stage(config(1), {0, 8}, 40) == -1,
          "none with a cut inside the core or the adapter off");

    const std::vector<lp::Visit> tail = lp::schedule(c, 28, 40);
    bool ok = tail.size() == 12;
    for (const lp::Visit& s : tail) ok = ok && s.pass == 0 && (s.layer < 36 ? s.lora == 32 + (int) (s.layer - 28) : s.lora < 0);
    check(ok, "a stage without the core still carries the coda's LoRAs");
    check(lp::schedule(c, 0, 28).size() == 28 + 32, "the stage holding the core runs its passes");
    check(lp::extra_visits(c, 28, 40, 20) == 0, "no extra visits in a stage without the core");
}

void test_slots_and_fold() {
    lp::Config c = config(3);
    check(c.slot(-1) == 0 && c.slot(0) == 0 && c.slot(1) == 1 && c.slot(5) == 1, "slots clamp to max_slot");
    c.max_slot = -1;
    check(c.slot(5) == 5 && c.slot(9) == 6, "slots clamp to the table without a cap");

    const float b[6] = {1, -2, 0.5f, 3, 0, 4};   // out 3, rank 2
    const float pd[2] = {0.25f, -0.5f}, rd[2] = {0.125f, 0};
    const std::vector<float> f = lp::fold_lora_b(b, 3, 2, pd, rd, 8.0);
    const double g0 = (1 + 0.25 + 0.125) * 4, g1 = (1 - 0.5) * 4;
    check(f[0] == (float) (1 * g0) && f[1] == (float) (-2 * g1) && f[4] == 0.0f && f[5] == (float) (4 * g1), "LoRA fold");
    const std::vector<float> plain = lp::fold_lora_b(b, 3, 2, nullptr, nullptr, 2.0);
    check(plain[3] == 3.0f, "a fold without conditioning only scales");

    const float base[2] = {0.5f, -1}, pr[2] = {0.25f, 0}, rr[2] = {0, 2};
    const std::vector<float> g = lp::fold_gate(base, pr, rr, 2, true);
    check(g[0] == (float) std::tanh(0.75) && g[1] == (float) std::tanh(1.0), "gate fold");
    check(lp::fold_gate(base, nullptr, nullptr, 2, false)[1] == -1.0f, "an unconditioned gate is its base");
}

void test_adaptive_decision() {
    lp::Config c = config(3);
    check(c.decide_pass(2.4f, 3.0f) == 1, "syn1 <= tau1: one pass");
    check(c.decide_pass(c.tau_p1, 3.0f) == 1, "syn1 == tau1: one pass");
    check(c.decide_pass(2.6f, 2.5f) == 2, "syn1 > tau1 and syn2 <= tau2: two passes");
    check(c.decide_pass(2.6f, c.tau_p2) == 2, "syn2 == tau2: two passes");
    check(c.decide_pass(3.0f, 3.0f) == 3, "both above: the full depth");
    c.passes = 2;
    check(c.decide_pass(3.0f, 0.0f) == 2, "two passes never exit on the second syndrome");
    lp::Config d;
    check(!d.adaptive && !d.cache_1x && d.tau_p1 == 2.536153f && d.tau_p2 == 2.607781f,
          "the adaptive settings default off with the reference thresholds");
}

}  // namespace

int main() {
    test_full_schedule();
    test_one_pass();
    test_stages();
    test_slots_and_fold();
    test_adaptive_decision();
    if (failures) return 1;
    std::printf("loop schedule: ok\n");
    return 0;
}
