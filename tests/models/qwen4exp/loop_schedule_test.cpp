// tests/models/qwen4exp/loop_schedule_test.cpp - the looped adapter's schedule, state slots, per-pass slot indices and
// host fold (include/basalt/models/qwen4exp/loop.hpp).  Host only.
#include "basalt/models/qwen4exp/loop.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

using basalt::core::LoopConfig;
using basalt::core::LoopStep;

LoopConfig config(int T, int max_slot = -1) {
    LoopConfig c;
    c.passes = T;
    c.core_lb = 16;
    c.core_le = 32;
    c.coda = 8;
    c.n_slots = 7;
    c.max_slot = max_slot;
    return c;
}

void schedule(const basalt::core::ModelGeometry& g, int T) {
    const std::string at = " (T=" + std::to_string(T) + ")";
    basalt::core::loop_configure(config(T));
    const std::vector<LoopStep> s = basalt::core::loop_schedule(g, 0, g.n_layers);
    check((int64_t) s.size() == 48 + 16 * (T - 1), "step count" + at);
    std::set<int64_t> gs, qs;
    int entries = 0, mixers = 0;
    for (size_t k = 0; k < s.size(); ++k) {
        const LoopStep& st = s[k];
        // the expected (pass, layer) of step k
        int pass = 0;
        int64_t layer = (int64_t) k;
        if (k >= 32 && k < (size_t) (32 + 16 * (T - 1))) {
            pass = 1 + (int) ((k - 32) / 16);
            layer = 16 + (int64_t) ((k - 32) % 16);
        } else if (k >= 32) {
            layer = 32 + (int64_t) (k - 32 - 16 * (T - 1));
        }
        const std::string sk = " step " + std::to_string(k) + at;
        check(st.pass == pass && st.layer == layer, "pass and layer" + sk);
        check(st.core == (layer >= 16 && layer < 32 ? (int) (layer - 16) : -1), "core index" + sk);
        const bool qsa = basalt::core::is_qsa_layer(g, layer);
        check(qsa ? (st.qsa_slot >= 0 && st.gdn_slot < 0) : (st.gdn_slot >= 0 && st.qsa_slot < 0), "slot kind" + sk);
        if (pass == 0) check(qsa ? st.qsa_slot == layer / 4 : st.gdn_slot == layer - layer / 4, "base slot" + sk);
        if (qsa) check(qs.insert(st.qsa_slot).second, "QSA slot unique" + sk);
        else check(gs.insert(st.gdn_slot).second, "GDN slot unique" + sk);
        check(st.entry == (pass >= 1 && layer == 16), "entry only before core step 0 of an extra pass" + sk);
        check((st.mixer >= 0) == (pass >= 1), "mixer on every extra step" + sk);
        if (pass >= 1) check(st.mixer == (pass - 1) * 16 + (int) (layer - 16) && st.lora == st.mixer, "mixer and LoRA set" + sk);
        else if (layer >= 32 && layer < 40) check(st.lora == (T - 1) * 16 + (int) (layer - 32), "coda LoRA set" + sk);
        else check(st.lora < 0, "no LoRA" + sk);
        check(st.save_anchor == (layer == 15), "anchor after 15" + sk);
        check(st.save_mprev == (layer == 31 && pass + 1 < T), "M after 31 of every pass but the last" + sk);
        check(st.materialize == (layer == 15 || (pass >= 1 && (layer < 31 || pass + 1 < T)) ||
                                (layer == 31 && pass == 0)), "materialize" + sk);
        // the step after a materialize has no pending write; every step with an entry or mixer follows one
        if ((st.entry || st.mixer >= 0) && k > 0) check(s[k - 1].materialize, "R is whole before the mixer" + sk);
        entries += st.entry;
        mixers += st.mixer >= 0;
    }
    check(entries == T - 1 && mixers == 16 * (T - 1), "entry and mixer counts" + at);
    // base slots, then the extras contiguous after them
    check((int64_t) gs.size() == 36 + 12 * (T - 1) && *gs.begin() == 0 && *gs.rbegin() == (int64_t) gs.size() - 1, "GDN slots contiguous" + at);
    check((int64_t) qs.size() == 12 + 4 * (T - 1) && *qs.begin() == 0 && *qs.rbegin() == (int64_t) qs.size() - 1, "QSA slots contiguous" + at);
    check(basalt::core::loop_extra_gdn(g, 0, 48) == 12 * (T - 1) && basalt::core::loop_extra_qsa(g, 0, 48) == 4 * (T - 1), "extra slot counts" + at);
    // a stage without the whole core and the last layer runs no loop
    check(basalt::core::loop_extra_gdn(g, 0, 24) == 0 && basalt::core::loop_extra_qsa(g, 20, 48) == 0, "a partial stage carries no extras" + at);
    check(basalt::core::loop_schedule(g, 0, 24).size() == 24, "a partial stage runs its layers once" + at);
}

// the plugin's _clamp_slot / _effective_max_slot, written again
int ref_slot(int idx, int n_slots, int t_max) {
    int cap = n_slots - 1;
    if (t_max >= 2) cap = std::min(cap, std::max(0, t_max - 2));
    return std::max(0, std::min(idx, cap));
}

void slots() {
    for (int T = 2; T <= 8; ++T)
        for (int t_max : {-1, 3, 5}) {
            const LoopConfig c = config(T, t_max >= 2 ? t_max - 2 : -1);
            for (int p = 1; p < T; ++p) {
                const int pi = basalt::core::loop_slot(p - 1, c), ri = basalt::core::loop_slot(T - 1 - p, c);
                check(pi == ref_slot(p - 1, 7, t_max) && ri == ref_slot(T - 1 - p, 7, t_max),
                      "slot of pass " + std::to_string(p) + " T=" + std::to_string(T) + " t_max=" + std::to_string(t_max));
            }
        }
    // T=3 by hand: pass 1 reads pass row 0 and rem row 1, pass 2 pass row 1 and rem row 0
    const LoopConfig c3 = config(3);
    check(basalt::core::loop_slot(0, c3) == 0 && basalt::core::loop_slot(1, c3) == 1, "T=3 pass 1 rows (0, 1)");
    check(basalt::core::loop_slot(1, c3) == 1 && basalt::core::loop_slot(0, c3) == 0, "T=3 pass 2 rows (1, 0)");
    // no clamp with t_max null: T=8's last rem row is 6; t_max 3 caps every index at 1
    check(basalt::core::loop_slot(6, config(8)) == 6, "no clamp without t_max");
    check(basalt::core::loop_slot(2, config(4, 1)) == 1, "t_max 3 caps at 1");
}

void a3b_schedule() {
    basalt::core::ModelGeometry g;
    g.n_layers = 40;
    for (int T : {1, 2, 3}) {
        LoopConfig c;
        c.passes = T; c.core_lb = 12; c.core_le = 28; c.coda = 8; c.n_slots = 7; c.max_slot = 1;
        c.mixer_layers = {15, 19, 23, 27};
        basalt::core::loop_configure(c);
        const auto s = basalt::core::loop_schedule(g, 0, g.n_layers);
        check(s.size() == (size_t) (40 + 16 * (T - 1)), "A3B visit count T=" + std::to_string(T));
        std::set<int64_t> gs, qs;
        int entries = 0, mixers = 0;
        for (size_t k = 0; k < s.size(); ++k) {
            const auto& st = s[k];
            if (st.gdn_slot >= 0) check(gs.insert(st.gdn_slot).second, "A3B unique GDN state");
            if (st.qsa_slot >= 0) check(qs.insert(st.qsa_slot).second, "A3B unique QSA state");
            entries += st.entry;
            mixers += st.mixer >= 0;
            if (st.entry || st.mixer >= 0)
                check(k > 0 && s[k - 1].materialize, "A3B bridge sees the complete residual");
            if (st.pass > 0) {
                const bool mixer = st.layer % 4 == 3;
                check((st.mixer >= 0) == mixer, "A3B only four trained mixers per extra pass");
                if (st.mixer >= 0)
                    check(st.mixer == (st.pass - 1) * 16 + st.layer - 12, "A3B sparse weight index");
            }
            if (T == 1)
                check(st.pass == 0 && st.layer == (int64_t) k && !st.entry && st.mixer < 0 &&
                      st.lora < 0 && !st.materialize && !st.save_anchor && !st.save_mprev,
                      "A3B T1 is the original fast path");
        }
        check(entries == T - 1 && mixers == 4 * (T - 1), "A3B bridge count");
        check(gs.size() == (size_t) (30 + 12 * (T - 1)) && qs.size() == (size_t) (10 + 4 * (T - 1)),
              "A3B growing state count");
        check(g.n_layers == 40, "A3B physical geometry stays unchanged");
    }
}

void fold() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    const int out = 640, r = 16;
    std::vector<float> b((size_t) out * r), pd(7 * r), rd(7 * r);
    for (float& v : b) v = nd(rng);
    for (float& v : pd) v = nd(rng);
    for (float& v : rd) v = nd(rng);
    double worst = 0;
    for (int T = 2; T <= 8; ++T)
        for (int p = 1; p < T; ++p) {
            const LoopConfig c = config(T);
            const float* prow = pd.data() + basalt::core::loop_slot(p - 1, c) * r;
            const float* rrow = rd.data() + basalt::core::loop_slot(T - 1 - p, c) * r;
            const std::vector<float> got = basalt::core::loop_fold_lora_b(b.data(), out, r, prow, rrow, 32.0);
            // fold_lora_pair: b * (gate * scale), gate = 1 + pass_delta[pi] + rem_delta[ri], scale = alpha / rank
            for (int o = 0; o < out; ++o)
                for (int k = 0; k < r; ++k) {
                    const double want = (double) b[(size_t) o * r + k] * ((1.0 + prow[k] + rrow[k]) * (32.0 / 16.0));
                    worst = std::max(worst, std::fabs(got[(size_t) o * r + k] - want) / std::max(1e-30, std::fabs(want)));
                }
        }
    check(worst < 1e-6, "LoRA fold matches fold_lora_pair");
    const std::vector<float> coda = basalt::core::loop_fold_lora_b(b.data(), out, r, nullptr, nullptr, 32.0);
    check(coda[5] == (float) (b[5] * 2.0), "the coda's gate is 1");
    std::vector<float> base(64), pr(64), rr(64);
    for (int i = 0; i < 64; ++i) base[i] = nd(rng), pr[i] = nd(rng), rr[i] = nd(rng);
    const std::vector<float> gs = basalt::core::loop_fold_gate(base.data(), pr.data(), rr.data(), 64, true);
    const std::vector<float> gm = basalt::core::loop_fold_gate(base.data(), pr.data(), rr.data(), 64, false);
    double wg = 0;
    for (int i = 0; i < 64; ++i) {
        const double s = (double) base[i] + pr[i] + rr[i];
        wg = std::max({wg, std::fabs(gs[i] - std::tanh(s)), std::fabs(gm[i] - s)});
    }
    check(wg < 1e-6, "entry and mixer gates fold (tanh on the state gate only)");
    std::printf("fold: max rel error %.3g, gates max abs error %.3g\n", worst, wg);
}

}  // namespace

int main() {
    const basalt::core::ModelGeometry g;
    basalt::core::loop_configure(LoopConfig{});
    const std::vector<LoopStep> off = basalt::core::loop_schedule(g, 0, g.n_layers);
    bool plain = off.size() == 48;
    for (size_t k = 0; k < off.size(); ++k)
        plain = plain && off[k].layer == (int64_t) k && off[k].pass == 0 && !off[k].entry && off[k].mixer < 0 &&
                off[k].lora < 0 && !off[k].materialize && off[k].core < 0;
    check(plain, "no adapter: the layers once, nothing added");
    check(basalt::core::loop_extra_gdn(g, 0, 48) == 0 && basalt::core::loop_extra_qsa(g, 0, 48) == 0, "no adapter: no extra slots");
    for (int T = 2; T <= 8; ++T) schedule(g, T);
    slots();
    a3b_schedule();
    fold();
    basalt::core::loop_configure(LoopConfig{});
    std::printf("%s\n", failures == 0 ? "loop_schedule_test: ok" : "loop_schedule_test: FAILED");
    return failures == 0 ? 0 : 1;
}
