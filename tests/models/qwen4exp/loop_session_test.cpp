// tests/models/qwen4exp/loop_session_test.cpp - the looped adapter's state slots in the session's sizing and in the
// conversation snapshot's carve check (basalt/models/qwen4exp/loop_hooks.hpp).  Host only: no session is allocated and
// the adapter holds its configuration alone.
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/loop_hooks.hpp"

#include <cstdio>
#include <string>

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
