// tests/model/batch_rows_test.cpp - every model that batches sizes its batch windows from the slots a start runs
// (--max-running) through model::batch_window_rows, so a start of fewer slots holds fewer rows and reserves less.
#include "basalt/model/batch_rows.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "models/hy4flash/model.hpp"
#include "models/inkling2/plan_charge.hpp"

#include <cstdio>
#include <functional>
#include <string>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// rows(slots) for slots 1..64: the shared rule's at every count, never fewer for more slots, one slot's own window at 1 and
// the model's widest window at 64
void model_rows(const char* name, const std::function<int(int)>& rows, int window, int cap) {
    bool same = true, grows = true;
    for (int n = 1; n <= 64; ++n) {
        same = same && rows(n) == basalt::model::batch_window_rows(n, window, cap);
        grows = grows && (n == 1 || rows(n) >= rows(n - 1));
    }
    check(same, std::string(name) + ": rows from model::batch_window_rows");
    check(grows, std::string(name) + ": rows never fall as --max-running rises");
    check(rows(1) == (window < cap ? window : cap) && rows(64) == cap, std::string(name) + ": one slot's window at 1, the cap at 64");
}

}  // namespace

int main() {
    using basalt::model::batch_window_rows;
    check(batch_window_rows(1, 8, 256) == 8 && batch_window_rows(8, 8, 256) == 64 && batch_window_rows(64, 8, 256) == 256,
          "the rule: slots x window, at most the cap");
    check(batch_window_rows(0, 8, 256) == 8, "no slots count as one");

    namespace q = basalt::kernels;
    // a batch of two or more slots runs each slot's window (spec rows, capped at a segment for the segmented kernels);
    // one slot is the window it serves (spec rows, as on main)
    bool batch_ok = true, grow_ok = true;
    for (int n = 2; n <= 64; ++n) {
        batch_ok = batch_ok && q::verify_window_rows(n, 5) ==
                                 basalt::model::batch_window_rows(n, std::min(5, q::kSegMaxT), q::kVerifyMaxT);
        grow_ok = grow_ok && q::verify_window_rows(n, 5) >= q::verify_window_rows(n - 1, 5);
    }
    check(batch_ok && grow_ok, "qwen4exp: two or more slots use each slot's spec rows capped at a segment");
    check(q::verify_window_rows(2, 8) == 16 && q::verify_window_rows(8, 8) == 64,
          "qwen4exp: default spec 8 batch rows are slots x 8, as on main");
    check(q::verify_window_rows(8, 16) == 128, "qwen4exp: wide spec 16 batch rows cap a slot at kSegMaxT");
    check(q::verify_window_rows(1, 5) == 5 && q::verify_window_rows(0, 5) == 5,
      "qwen4exp: one slot (and a solo verifier) keeps --spec, not a segment");
    namespace ds = basalt::models::deepseek41;
    model_rows("deepseek41", [](int n) { return ds::window_rows(n); }, ds::kMaxT, ds::kMaxRows);
    namespace hy = basalt::models::hy4flash;
    model_rows("hy4flash", [](int n) { return hy::window_rows(n); }, hy::kMaxWindow, hy::kBatchRows);
    namespace g4 = basalt::models::gemma4;
    model_rows("gemma4", [](int n) { return g4::window_rows(n, true); }, g4::kRows, g4::kBatchRows);
    model_rows("gemma4 (experts off the card)", [](int n) { return g4::window_rows(n, false); }, g4::kRows, g4::kRows);
    for (int n : {1, 2, 4}) {
        const int rows = g4::window_rows(n, true);
        check(g4::packed_act_bytes(rows, 2816) == (size_t) rows * 2816 * sizeof(uint16_t),
              "gemma4: the split's packed hand-off has room for every batch row");
    }
    namespace ik = basalt::models::inkling2;
    model_rows("inkling2", [](int n) { return ik::plan_batch_rows(n); }, ik::kPlanSlotRows, ik::kPlanBatchRows);
    check(ik::shared_batch_slab(1) < ik::shared_batch_slab(8) && ik::shared_batch_slab(8) < ik::shared_batch_slab(64),
          "inkling2: the start's batch-width charge grows with --max-running");
    // dense: the shared rule's rows in whole window-product groups
    namespace dn = basalt::dense;
    bool dense_ok = true;
    for (int n = 1; n <= 64; ++n) {
        const int r = batch_window_rows(n, dn::kWindow, dn::kBatch);
        dense_ok = dense_ok && dn::window_rows(n) >= r && dn::window_rows(n) - r < q::wgemm::kRows &&
                   dn::window_rows(n) % q::wgemm::kRows == 0;
    }
    check(dense_ok, "dense: rows from model::batch_window_rows, in whole window-product groups");
    check(dn::window_rows(1) < dn::window_rows(64) && dn::window_rows(64) == dn::kBatch, "dense: one slot holds fewer rows than 64");

    if (failures) std::fprintf(stderr, "batch_rows_test: %d failed\n", failures);
    else std::puts("batch_rows_test: passed");
    return failures ? 1 : 0;
}
