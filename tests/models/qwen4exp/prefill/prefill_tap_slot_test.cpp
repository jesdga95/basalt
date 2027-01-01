// prefill_tap_slot_test - which layer taps the drafter at the model's end (#2082), host only.
//
// The tap runs the final norm's hc matrices (output_hc_*) over the chunk's last rows. It belongs to the model's last layer:
// a prompt split's first stage ends at layer LE < n_layers, and with the drafter's target layers {19, 23, 27, 31, 35} the
// stage-end test `df_layer + 1 == LE` fired at layer 19 of a split at 20, on packs whose output_hc has no bf16 scratch
// (null operands into the thin product). The tap is chosen against the layer count only.
#include "models/qwen4exp/prefill/tap.hpp"

#include <cstdio>
#include <vector>

using basalt::prefill::detail::last_layer_tap_slot;
using basalt::prefill::detail::output_hc_bf16_scratch;

static int bad = 0;
#define CHECK(c)                                                  \
    do {                                                          \
        if (!(c)) {                                               \
            std::printf("FAIL line %d: %s\n", __LINE__, #c);      \
            ++bad;                                                \
        }                                                         \
    } while (0)

int main() {
    const std::vector<int> df = {19, 23, 27, 31, 35};   // the shipped drafter: none is the last layer (39)
    for (int64_t l = 0; l < 40; ++l) CHECK(last_layer_tap_slot(l, 40, df) == -1);
    // the first stage of a split at 20: layer 19 is its last, and df_layers[0] + 1 == 20 == LE, but it is not the model's end
    CHECK(last_layer_tap_slot(19, 40, df) == -1);
    CHECK(last_layer_tap_slot(34, 40, df) == -1);
    // a drafter that does tap the last layer: only that layer, and its slot
    const std::vector<int> last = {19, 39};
    for (int64_t l = 0; l < 40; ++l) CHECK(last_layer_tap_slot(l, 40, last) == (l == 39 ? 1 : -1));
    CHECK(last_layer_tap_slot(39, 40, {}) == -1);
    // the bf16 scratch: all three or none
    int a = 0;
    CHECK(!output_hc_bf16_scratch(nullptr, nullptr, nullptr));
    CHECK(!output_hc_bf16_scratch(&a, &a, nullptr));
    CHECK(!output_hc_bf16_scratch(nullptr, &a, &a));
    CHECK(output_hc_bf16_scratch(&a, &a, &a));
    using basalt::prefill::detail::hc_l2_slice;
    constexpr int64_t mib = 1024 * 1024;
    CHECK(hc_l2_slice(16384, -1, 10240, 320, true) == 3072);
    CHECK(hc_l2_slice(16384, 0, 8192, 256, false) == 3072);
    // The two BF16 projections take 12.5 MiB. Even 256 rows exceed the remaining share of a 24 MiB L2.
    CHECK(hc_l2_slice(16384, 24 * mib, 10240, 320, true) == 16384);
    CHECK(hc_l2_slice(257, 24 * mib, 10240, 320, true) == 257);
    CHECK(hc_l2_slice(32, 24 * mib, 10240, 320, true) == 32);
    CHECK(hc_l2_slice(16384, 32 * mib, 10240, 320, true) == 256);
    CHECK(hc_l2_slice(16384, 96 * mib, 10240, 320, true) == 1664);
    CHECK(hc_l2_slice(16384, 192 * mib, 10240, 320, true) == 3072);
    CHECK(hc_l2_slice(16384, 24 * mib, 8192, 256, true) == 256);
    CHECK(hc_l2_slice(16384, 24 * mib, 8192, 256, false) == 640);
    CHECK(hc_l2_slice(16384, 24 * mib, 10240, 320, false) == 384);
    // A3B, 4096 rows and eight routes. The first 256 lo16 rows overlap Dm slot 24456,
    // which can belong to the last token because the slots are grouped by expert.
    using basalt::prefill::detail::hc_read_step;
    constexpr int64_t rows = 4096, slice = 256;
    CHECK(hc_read_step(rows, slice, true, true) == rows);
    CHECK(hc_read_step(rows, slice, true, false) == slice);
    CHECK(hc_read_step(rows, slice, false, true) == slice);
    CHECK(hc_read_step(rows, slice, false, true, 256, 256) == slice);
    CHECK(hc_read_step(640, 640, false, true, 320, 512) == 640);
    CHECK(hc_read_step(1024, 640, false, true, 256, 64) == 1024);
    CHECK(hc_read_step(rows, slice, false, false) == slice);

    using basalt::prefill::detail::last_layer_tail_dead;
    // Only the model's final layer with no downstream consumer of R skips its dead tail.
    CHECK(!last_layer_tail_dead(38, 40, false, false, false, false, false, false, false, df));
    CHECK(last_layer_tail_dead(39, 40, false, false, false, false, false, false, false, {}));
    CHECK(last_layer_tail_dead(39, 40, false, false, false, false, false, true, false, df));
    CHECK(last_layer_tail_dead(39, 40, false, false, false, false, false, true, true, df));
    CHECK(!last_layer_tail_dead(39, 40, true, false, false, false, false, false, false, {}));
    CHECK(!last_layer_tail_dead(39, 40, false, true, false, false, false, false, false, {}));
    CHECK(!last_layer_tail_dead(39, 40, false, false, true, false, false, false, false, {}));
    CHECK(!last_layer_tail_dead(39, 40, false, false, false, true, false, false, false, {}));
    CHECK(!last_layer_tail_dead(39, 40, false, false, false, false, true, false, false, {}));
    CHECK(!last_layer_tail_dead(39, 40, false, false, false, false, false, true, false, last));
    CHECK(!last_layer_tail_dead(39, 40, false, false, false, false, false, true, true, last));
    // A drafter tapping layer 38 via block_input reads layer 39's hc_attn output (before QSA), not its dead tail.
    const std::vector<int> tap38 = {19, 38};
    CHECK(last_layer_tail_dead(39, 40, false, false, false, false, false, true, false, tap38));
    if (bad) return 1;
    std::printf("prefill_tap_slot_test: ok\n");
    return 0;
}
