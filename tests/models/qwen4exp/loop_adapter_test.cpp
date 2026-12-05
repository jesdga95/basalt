// Host-only checks for the qwen4exp recurrent loop adapter's default (unloaded) contract, error handling,
// and built-in LoopCD-Hidden schedule.
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace basalt::kernels;

    const LoopAdapter& la = loop_adapter();
    check(!la.loaded(), "default loop adapter is unloaded");
    check(la.num_passes == 1, "default num_passes is 1");
    check(la.extra_passes() == 0, "default extra_passes is 0");
    check(loop_extra_gdn_slots(0, 48, 4) == 0, "no extra GDN slots when unloaded");
    check(loop_extra_qsa_slots(0, 48, 4) == 0, "no extra QSA slots when unloaded");

    const auto sched = build_loop_schedule(48, 4, 0, 48);
    check(sched.size() == 48, "unloaded schedule has 48 steps");
    int64_t gdn = 0, qsa = 0;
    for (int64_t l = 0; l < 48; ++l) {
        const LoopStep& s = sched[(size_t) l];
        check(s.layer == l && s.pass == 0, "unloaded step matches physical layer at pass 0");
        check(!s.run_workspace_entry && !s.run_cross_pass_mixer, "no loop hooks when unloaded");
        check(!s.save_anchor_before && !s.save_anchor_after && !s.save_mprev_after, "no anchor/mprev copies when unloaded");
        check(s.pending_before == (l > 0), "unloaded pending_before matches stock");
        check(s.materialize_after == (l == 47), "unloaded materialize_after only on final layer");
        check(loop_tap_pass(s, la), "loop_tap_pass is always true when unloaded");
        if ((l % 4) == 3) {
            check(s.qsa_slot == qsa++ && s.gdn_slot == -1, "QSA ordinal matches stock");
        } else {
            check(s.gdn_slot == gdn++ && s.qsa_slot == -1, "GDN ordinal matches stock");
        }
    }
    check(gdn == 36 && qsa == 12, "36 GDN and 12 QSA slots");

    std::string summary, err;
    const bool ok = loop_adapter_load("/nonexistent/loop_adapter.safetensors", 2, 0.0f, 48, 2560, 4, summary, err);
    check(!ok && !err.empty(), "missing checkpoint returns false with error message");
    check(!loop_adapter().loaded(), "failed load leaves adapter unloaded");

    // Host checks for built-in LoopCD-Hidden decay (6000..14000 -> 0.0) and post-</think> shutoff.
    {
        LoopAdapter d;
        d.is_loaded = true;
        d.num_passes = 2;
        d.cd_omega = 0.0f;
        check(!d.cd_active(), "cd_active false when cd_omega == 0");
        check(d.effective_cd_omega(0, false) == 0.0f, "omega 0 stays 0");

        d.cd_omega = 0.20f;
        check(d.cd_active(), "cd_active true when loaded and cd_omega != 0");
        check(std::fabs(d.effective_cd_omega(0, false) - 0.20f) < 1e-6f, "omega holds at gen 0");
        check(std::fabs(d.effective_cd_omega(LoopAdapter::kDefaultCdDecayStart, false) - 0.20f) < 1e-6f,
              "omega holds at decay start");
        const int64_t mid = (LoopAdapter::kDefaultCdDecayStart + LoopAdapter::kDefaultCdDecayEnd) / 2;
        check(std::fabs(d.effective_cd_omega(mid, false) - 0.10f) < 1e-6f, "omega linearly decays at midpoint");
        check(std::fabs(d.effective_cd_omega(LoopAdapter::kDefaultCdDecayEnd, false)) < 1e-6f,
              "omega reaches 0 at decay end");
        check(std::fabs(d.effective_cd_omega(LoopAdapter::kDefaultCdDecayEnd + 5000, false)) < 1e-6f,
              "omega stays 0 after decay end");
        check(std::fabs(d.effective_cd_omega(100, true)) < 1e-6f, "omega zeroes immediately after </think>");
    }

    if (g_fail > 0) return 1;
    std::printf("qwen4exp_loop_adapter_test: ok\n");
    return 0;
}
