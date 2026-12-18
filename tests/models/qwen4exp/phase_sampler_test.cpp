// tests/models/qwen4exp/phase_sampler_test.cpp - the per-phase sampler's state machine (host only, no GPU).
#include "basalt/models/qwen4exp/decode/phase_sampler.hpp"

#include <cstdio>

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

    if (failures) {
        std::printf("phase_sampler_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("phase_sampler_test: ok\n");
    return 0;
}
