// tests/models/qwen4exp/phase_sampler_test.cpp - phase transitions and the verifier's sampling policy (host only).
#include "basalt/models/qwen4exp/decode/phase_sampler.hpp"
#include "basalt/models/qwen4exp/decode/slot_draws.hpp"
#include "models/qwen4exp/decode/verify/common.hpp"

#include <cstdio>
#include <vector>

using basalt::models::qwen4exp::PhaseSampler;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    PhaseSampler p;
    check(!p.enabled, "a fresh sampler is disabled");
    check(!p.active(), "a disabled sampler is not in the thinking phase");
    check(p.effective(0.6f) == 0.6f, "a disabled sampler returns the answer temperature");
    const int32_t none[] = {1, 2, 3};
    check(!p.observe(none, 3), "a disabled sampler never switches");

    p.reset(-1.0f, 5);
    check(!p.enabled, "a negative thinking temperature disables the phase");
    p.reset(0.9f, -1);
    check(!p.enabled, "a negative closing id disables the phase");

    p.reset(0.9f, 7);
    check(p.enabled, "a non-negative pair enables the phase");
    check(p.active(), "the thinking phase is active after reset");
    check(p.effective(0.6f) == 0.9f, "inside the thinking block the thinking temperature applies");
    const int32_t think[] = {1, 2, 3, 4};
    check(!p.observe(think, 4), "a window without the closing token keeps the thinking phase");
    check(p.active(), "still thinking after a window without the closing token");
    const int32_t close[] = {1, 7, 8};
    check(p.observe(close, 3), "the window with the closing token ends the phase");
    check(!p.active(), "the answer phase is active after the closing token");
    check(p.effective(0.6f) == 0.6f, "after the closing token the answer temperature applies");
    check(!p.observe(close, 3), "a later window does not switch again");

    p.reset(0.95f, 9);
    check(p.enabled && p.active(), "reset starts a new reply in the thinking phase");
    check(p.effective(0.5f) == 0.95f, "the new reply samples at its own thinking temperature");
    const int32_t late[] = {3, 4, 9};
    check(p.observe(late, 3), "the closing token in a later window ends the phase");

    // the tag spelled as ordinary tokens: a match may span a window boundary
    const int32_t tag[] = {510, 26003, 29};
    p.reset(0.8f, -1, tag, 3);
    check(p.enabled && p.active(), "a spelled tag alone enables the phase");
    const int32_t part1[] = {5, 510, 26003};
    check(!p.observe(part1, 3), "a window ending inside the tag keeps thinking");
    const int32_t part2[] = {29};
    check(p.observe(part2, 1), "the next window's last piece ends the phase");
    check(p.effective(0.4f) == 0.4f, "the answer temperature applies after a spelled tag");
    p.reset(0.8f, -1, tag, 3);
    const int32_t wrong[] = {510, 7, 29};
    check(!p.observe(wrong, 3), "a broken spelling does not close the block");
    check(p.observe(tag, 3), "the next whole spelling closes it");
    check(!p.active(), "the answer phase is active after the spelled tag");
    p.reset(0.8f, 7, tag, 3);   // both spellings known: either closes the block
    const int32_t id_only[] = {7};
    check(p.observe(id_only, 1), "the single-token spelling closes it too");

    // a batch window's slots: one request's thinking temperature stays its own
    using basalt::kernels::SamplerParams;
    using basalt::models::qwen4exp::set_slot_params;
    SamplerParams greedy, thinking;
    greedy.greedy = true;
    greedy.temperature = 0.0f;
    thinking.temperature = 0.4f;
    thinking.think_temperature = 1.0f;
    thinking.think_close_id = 7;
    const auto is_greedy = [](const SamplerParams& p_) { return p_.greedy || p_.temperature <= 0.0f; };
    for (int g = 0; g < 2; ++g) {   // the greedy slot set first, then last
        std::vector<SamplerParams> slots(2);
        for (int i = 0; i < 2; ++i) set_slot_params(slots, i, i == g ? greedy : thinking);
        check(is_greedy(slots[(size_t) g]), "a greedy slot stays greedy beside one that thinks");
        check(slots[(size_t) (1 - g)].temperature == 1.0f, "the thinking slot draws at its thinking temperature");
        thinking.think_temperature = -1.0f;   // the closing tag ended the pass; the next one carries none
        set_slot_params(slots, 1 - g, thinking);
        check(slots[(size_t) (1 - g)].temperature == 0.4f, "after the block the slot draws at its answer temperature");
        thinking.think_temperature = 0.0f;
        set_slot_params(slots, 1 - g, thinking);
        check(slots[(size_t) (1 - g)].greedy, "a thinking temperature of 0 is greedy");
        thinking.think_temperature = 1.0f;
        set_slot_params(slots, 2, thinking);
        set_slot_params(slots, -1, thinking);
        check(is_greedy(slots[(size_t) g]), "a slot outside the window changes nothing");
    }

    // A Q6_K head's shortlist is chosen before penalties. Even a greedy pick can move outside it.
    using basalt::core::verify_detail::needs_exact_head;
    for (const bool sampled : {false, true}) {
        SamplerParams row;
        row.greedy = !sampled;
        row.top_k = 64;
        row.penalty_last_n = 32;
        check(!needs_exact_head(row, 128, sampled), "a history alone leaves the shortlist usable");
        row.penalty_repeat = 1.1f;
        check(needs_exact_head(row, 128, sampled), "a repetition penalty needs exact scores");
        row.penalty_repeat = 1.0f;
        row.penalty_freq = 0.5f;
        check(needs_exact_head(row, 128, sampled), "a frequency penalty needs exact scores");
        row.penalty_freq = 0.0f;
        row.penalty_present = -0.5f;
        check(needs_exact_head(row, 128, sampled), "a presence bonus needs exact scores");
        row.penalty_last_n = 0;
        check(!needs_exact_head(row, 128, sampled), "disabling the history disables the penalty");
    }

    if (failures) {
        std::printf("phase_sampler_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("phase_sampler_test: ok\n");
    return 0;
}
