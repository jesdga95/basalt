// tests/models/deepseek41/places_test.cpp - the places an adapter may change in a DeepSeek 4.1 model: each at the index the engine
// looks it up by, under the names files use; and what a prompt without one takes. No device.
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/places.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>

using namespace basalt::models::deepseek41;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    Geometry g;
    g.n_layers = 3, g.n_embd = 5120, g.n_ff_exp = 2304, g.n_shared = 1, g.n_expert = 384, g.n_used = 6;
    const basalt::adapter::Places p = adapter_places(g, {1}, 6144);
    check((int) p.list.size() == place_of(3, At::Kv), "every layer has its places");
    std::multiset<std::string> names;
    for (const auto& q : p.list)
        for (const auto* from : {&q.gguf, &q.peft})
            for (const auto& s : *from) names.insert(s.name);
    check(std::adjacent_find(names.begin(), names.end()) == names.end(), "no name stands for two places");
    const auto at = [&](int l, At a) -> const basalt::adapter::Place& { return p.list[(size_t) place_of(l, a)]; };
    const auto is = [&](int l, At a, int in, int out, const std::string& gguf, const std::string& peft) {
        const auto& q = at(l, a);
        return q.layer == l && q.in == in && q.out == out && q.gguf.size() == 1 && q.gguf[0].name == "blk." + std::to_string(l) + "." + gguf &&
               (peft.empty() ? q.peft.empty() : q.peft.at(0).name == "layers." + std::to_string(l) + "." + peft);
    };
    check(is(0, At::Kv, 5120, 512, "attn_kv.weight", "attn.wkv") && is(1, At::Qa, 5120, 1280, "attn_q_a.weight", "attn.wq_a") &&
              is(2, At::Qb, 1280, 32768, "attn_q_b.weight", "attn.wq_b") && is(2, At::Out, 8192, 5120, "attn_output_b.weight", "attn.wo_b"),
          "the attention's four products");
    check(is(0, At::Gate, 5120, 2304, "ffn_gate_shexp.weight", "ffn.shared_experts.w1") && is(0, At::Up, 5120, 2304, "ffn_up_shexp.weight", "ffn.shared_experts.w3") &&
              is(1, At::Down, 2304, 5120, "ffn_down_shexp.weight", "ffn.shared_experts.w2"), "the shared expert, gate w1, up w3, down w2");
    check(is(1, At::Engram, 6144, 25600, "engram_kv.weight", "engram.wkv") && at(0, At::Engram).gguf.empty(), "the Engram projection, on its layers only");
    check(is(2, At::OutAfter, 5120, 5120, "attn_output_b.output", "") && is(2, At::DownAfter, 5120, 5120, "ffn_down_shexp.output", ""), "the steps on outputs");
    check(at(1, At::Stream).kind == basalt::adapter::Place::Kind::Residual && at(1, At::Stream).in == 5120, "the residual streams");
    check(names.count("blk.0.ffn_down_exps.weight") == 0, "no routed expert");
    check(attn_batch_fixed_bytes(CacheFormat::Fp8, 16) > attn_batch_fixed_bytes(CacheFormat::Fp8, 0), "only an adapter adds to a prompt's scratch");
    {
        // Zero-copy PeerShare ordering interleaves RAM and home experts from group 0 regardless of expanded
        // stage_capacity(), filling every prepared staging buffer to ram_per without creating RAM-only launches.
        bool zc_ok = true;
        for (int n_ram : {0, 1, 2, 3, 4, 6, 12, 24, 25, 36, 48}) {
            for (int n_home : {0, 1, 8, 35, 120}) {
                std::vector<int> ram, home;
                for (int i = 0; i < n_ram; ++i) ram.push_back(1000 + i);
                for (int i = 0; i < n_home; ++i) home.push_back(i);
                const auto ord6 = prefillp::order_peer_experts(ram, home, 6, true, 16, 3);
                const auto ord24 = prefillp::order_peer_experts(ram, home, 24, true, 16, 3);
                if (ord6 != ord24 || (int) ord24.size() != n_ram + n_home) { zc_ok = false; break; }
                // Simulate PeerShare::cut_groups(per=16, ram_per=3, zero_copy=true).
                int grp_sz = 0, grp_ram = 0, grp_idx = 0, ram_rem = n_ram;
                int ram_only_grps = 0;
                auto close_grp = [&]() {
                    if (grp_sz == 0) return;
                    const int expect_ram = std::min(3, ram_rem);
                    if (grp_ram != expect_ram) zc_ok = false;
                    if (grp_ram > 0 && grp_ram == grp_sz && n_home >= (n_ram + 2) / 3) ++ram_only_grps;
                    ram_rem -= grp_ram;
                    ++grp_idx;
                    grp_sz = grp_ram = 0;
                };
                for (int e : ord24) {
                    const int is_ram = e >= 1000 ? 1 : 0;
                    if (grp_sz > 0 && (grp_sz == 16 || grp_ram + is_ram > 3)) close_grp();
                    ++grp_sz;
                    grp_ram += is_ram;
                }
                close_grp();
                if (ram_rem != 0 || ram_only_grps != 0) zc_ok = false;
            }
        }
        check(zc_ok, "zero-copy peer_order fills every staging group and avoids RAM-only launches");
        // Without zero-copy, home experts also consume staging slots so pre_stage RAM experts still lead.
        std::vector<int> ram(10), home(10);
        for (int i = 0; i < 10; ++i) ram[(size_t) i] = 1000 + i, home[(size_t) i] = i;
        const auto no_zc = prefillp::order_peer_experts(ram, home, 6, false, 16, 3);
        bool lead_ok = no_zc.size() == 20;
        for (int i = 0; i < 6 && lead_ok; ++i) lead_ok = no_zc[(size_t) i] == 1000 + i;
        check(lead_ok, "non-zero-copy peer_order keeps pre_stage RAM experts leading");
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
