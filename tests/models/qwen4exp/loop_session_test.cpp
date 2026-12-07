// tests/models/qwen4exp/loop_session_test.cpp - the looped adapter's state slots in the session's sizing and in the
// conversation snapshot's carve check (basalt/models/qwen4exp/loop_hooks.hpp).  Host only: no session is allocated and
// the adapter holds its configuration alone.
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/loop_hooks.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}
}  // namespace

int main() {
    using namespace basalt::core;
    const ModelGeometry g;
    const int64_t cells = 65536, K = 10;
    const uint64_t gdn_row = ((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                              (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)) * 4;
    const uint64_t qsa_row = qsa_state_bytes(g, cells, false);
    const uint64_t off = session_bytes(g, cells, K, 0, g.n_layers), off_half = session_bytes(g, cells, K, 0, 24);
    const uint64_t off_slot = slot_state_bytes(g, cells, 0, g.n_layers);
    const uint64_t off_prompt = prompt_session_bytes(g, cells, 0, g.n_layers);
    ConversationStateSizes z0;
    std::string err;
    for (int T = 2; T <= 8; ++T) {
        const std::string at = " (T=" + std::to_string(T) + ")";
        basalt::model::loop::Checkpoint ck;
        basalt::model::loop::Config& c = ck.cfg;
        c.passes = T; c.n_layers = g.n_layers; c.core_lb = 16; c.core_le = 32; c.coda = 8; c.n_slots = 7;
        ck.gs.assign((size_t) T - 1, {});
        ck.gm.assign((size_t) T - 1, {});
        LoopAdapter a;
        check(a.upload(ck, err), "the configuration-only adapter" + at + ": " + err);
        const LoopAdapter* lp = &a;
        // the extra slots, and nothing else; the total is rounded up to 256 bytes
        const uint64_t extra = (uint64_t) (T - 1) * 12 * gdn_row + (uint64_t) (T - 1) * 4 * qsa_row;
        const uint64_t on = session_bytes(g, cells, K, 0, g.n_layers, lp);
        check(on >= off + extra && on < off + extra + 256, "session_bytes grows by the extra rows" + at);
        const uint64_t slot = slot_state_bytes(g, cells, 0, g.n_layers, lp);
        check(slot >= off_slot + extra && slot < off_slot + extra + 256, "batch slot grows by the extra rows" + at);
        const uint64_t prompt_qsa_row = (qsa_prompt_state_bytes(g, cells) + 255) & ~uint64_t{255};
        const uint64_t prompt_extra = (uint64_t) (T - 1) * (12 * gdn_row + 4 * prompt_qsa_row);
        check(prompt_session_bytes(g, cells, 0, g.n_layers, lp) == off_prompt + prompt_extra,
              "background prompt session holds every visit" + at);
        check(session_bytes(g, cells, K, 0, 24, lp) == off_half, "a stage without the core is unchanged" + at);
        // a whole-model session's carve with the extras passes the snapshot's check, one beyond them does not
        SessionState ss;
        ss.layer_lo = 0; ss.layer_hi = g.n_layers; ss.qsa_ord0 = 0; ss.loop = lp;
        ss.gdn_alloc = g.n_gdn_layers() + loop_extra_gdn(g, lp, 0, g.n_layers);
        ss.qsa_alloc = g.n_qsa_layers() + loop_extra_qsa(g, lp, 0, g.n_layers);
        ConversationStateSizes z;
        check(conversation_session_sizes(g, ss, z, err), "the snapshot accepts the enlarged carve" + at + ": " + err);
        ConversationStateSizes zb;
        check(conversation_state_sizes(g, zb, err) && z.gdn == zb.gdn / (size_t) g.n_gdn_layers() * (size_t) ss.gdn_alloc,
              "the snapshot's GDN bytes cover every slot" + at);
        ss.gdn_alloc += 1;
        check(!conversation_session_sizes(g, ss, z, err), "one GDN row beyond the extras is refused" + at);
        ss.gdn_alloc -= 1;
        ss.qsa_alloc += 1;
        check(!conversation_session_sizes(g, ss, z, err), "one QSA state beyond the extras is refused" + at);
        // the extra slots follow the stage's own: on the whole model from n_gdn and n_qsa; under a layer split the stage
        // that holds the core carves its range's slots then its extras, and its visits use every slot of that carve once
        int64_t g_first = INT64_MAX, q_first = INT64_MAX;
        for (const LoopStep& st : loop_steps(g, lp, 0, g.n_layers))
            if (st.pass > 0) {
                if (st.gdn_slot >= 0) g_first = std::min(g_first, st.gdn_slot);
                if (st.qsa_slot >= 0) q_first = std::min(q_first, st.qsa_slot);
            }
        check(g_first == g.n_gdn_layers() && q_first == g.n_qsa_layers(), "the whole model's extra slots follow its own" + at);
        const int64_t I = g.qsa_interval;
        int stages = 0;
        for (int64_t cut = 1; cut < g.n_layers; ++cut)
            for (const auto& [lb, le] : {std::pair<int64_t, int64_t>{0, cut}, std::pair<int64_t, int64_t>{cut, g.n_layers}}) {
                if (!loop_runs(lp, lb, le)) continue;
                ++stages;
                // the carve session_init makes of [lb, le)
                const int64_t g0 = lb - lb / I, gn = (le - lb) - (le / I - lb / I) + loop_extra_gdn(g, lp, lb, le);
                const int64_t q0 = lb / I, qn = std::max<int64_t>(le / I - lb / I, 1) + loop_extra_qsa(g, lp, lb, le);
                std::vector<int> gu((size_t) gn, 0), qu((size_t) qn, 0);
                bool inside = true;
                for (const LoopStep& st : loop_steps(g, lp, lb, le)) {
                    if (st.gdn_slot >= 0) {
                        if (st.gdn_slot < g0 || st.gdn_slot >= g0 + gn) inside = false;
                        else ++gu[(size_t) (st.gdn_slot - g0)];
                    }
                    if (st.qsa_slot >= 0) {
                        if (st.qsa_slot < q0 || st.qsa_slot >= q0 + qn) inside = false;
                        else ++qu[(size_t) (st.qsa_slot - q0)];
                    }
                }
                const bool once = std::all_of(gu.begin(), gu.end(), [](int u) { return u == 1; }) &&
                                  std::all_of(qu.begin(), qu.end(), [](int u) { return u == 1; });
                check(inside && once, "stage [" + std::to_string((long long) lb) + ", " + std::to_string((long long) le) +
                                          ") uses its own carve's slots, each once" + at);
            }
        check(stages == (int) (g.n_layers - c.core_le) + (int) c.core_lb, "every split stage that holds the core was checked" + at);
        // the adapter's card under a split (later stages from `split_at` on `split_devs`; -1 the first stage's, the current
        // card): the card of the one stage that runs the core, where its session, verifier and prompt path carve the
        // loop's buffers (loop_runs)
        struct Plan { std::vector<int64_t> at; std::vector<int> devs; int want; const char* what; };
        const Plan plans[] = {
            {{}, {}, -1, "one card"},
            {{8}, {1}, 1, "a cut before the core"},
            {{16}, {1}, 1, "a cut at the core's first layer"},
            {{32}, {1}, -1, "a cut at the core's end"},
            {{40}, {1}, -1, "a cut after the core"},
            {{4, 8}, {1, 2}, 2, "three stages, the core on the third"},
            {{6, 36}, {1, 2}, 1, "three stages, the core on the second"},
            {{16, 32}, {1, 2}, 1, "three stages, the core the second whole"},
            {{32, 40}, {1, 2}, -1, "three stages, the core on the first"},
        };
        for (const Plan& p : plans) {
            const int dev = loop_device(c, p.at, p.devs, g.n_layers);
            int runs_on = -2, running = 0;
            for (size_t i = 0; i <= p.at.size(); ++i) {
                const int64_t lb = i == 0 ? 0 : p.at[i - 1], le = i < p.at.size() ? p.at[i] : g.n_layers;
                if (loop_runs(lp, lb, le)) { runs_on = i == 0 ? -1 : p.devs[i - 1]; ++running; }
            }
            check(dev == p.want && running == 1 && runs_on == dev, std::string("the adapter's card: ") + p.what + at);
        }
    }
    // without an adapter the enlarged carve is refused
    SessionState ss;
    ss.layer_lo = 0; ss.layer_hi = g.n_layers; ss.qsa_ord0 = 0;
    ss.gdn_alloc = g.n_gdn_layers() + 12;
    ss.qsa_alloc = g.n_qsa_layers();
    check(!conversation_session_sizes(g, ss, z0, err), "no adapter: extra rows are refused");
    check(session_bytes(g, cells, K, 0, g.n_layers) == off, "no adapter: session_bytes back to the stock size");
    std::printf("%s\n", failures == 0 ? "loop_session_test: ok" : "loop_session_test: FAILED");
    return failures == 0 ? 0 : 1;
}
