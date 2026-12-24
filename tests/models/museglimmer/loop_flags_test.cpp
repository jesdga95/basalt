// tests/models/museglimmer/loop_flags_test.cpp - --loop-adapter / --loop-passes on the Muse Glimmer engine (design §8
// step 9): the flag table accepts them on museglimmer and qwen4exp and not on models without loop hooks, the shared
// flag parsing refuses --loop-passes without --loop-adapter and bad values, and the conversation store's extra slot
// list follows the adapter's pass count (design §8 step 8).  Host only (CUDA_VISIBLE_DEVICES=-1).
#include "basalt/models/museglimmer/loop_hooks.hpp"

#include "basalt/model/flag_table.hpp"
#include "basalt/model/loop/flags.hpp"
#include "basalt/model/loop/schedule.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// Muse Glimmer 1.5 30B (design §2): 52 layers, globals at l % 4 == 3.
basalt::models::museglimmer::Geometry geometry() {
    basalt::models::museglimmer::Geometry g;
    g.n_layers = 52;
    g.n_embd = 6656;
    g.n_ff = 19968;
    g.n_head = 32;
    g.n_kv = 2;
    g.hd = 128;
    g.window = 2048;
    g.n_vocab = 202048;
    g.swa.assign((size_t) g.n_layers, true);
    for (int l = 0; l < g.n_layers; ++l) g.swa[(size_t) l] = l % 4 != 3;
    return g;
}

bool config_only(int passes, basalt::models::museglimmer::LoopAdapter& a, std::string& err) {
    basalt::model::loop::Checkpoint ck;
    basalt::model::loop::Config& c = ck.cfg;
    c.passes = passes;
    c.max_trained = passes;
    c.n_layers = 52;
    c.core_lb = 18;
    c.core_le = 34;
    c.coda = 0;
    c.n_slots = 3;
    ck.gs.assign((size_t) std::max(passes - 1, 0), {});
    ck.gm.assign((size_t) std::max(passes - 1, 0), {});
    return a.upload(ck, err);
}

}  // namespace

int main() {
    using namespace basalt;
    using namespace basalt::model;

    // ---- the flag table: both flags are taken by the two models with loop hooks and by no other
    for (const char* flag : {"--loop-adapter", "--loop-passes"}) {
        const FlagRow* m = find_flag(flag, "museglimmer");
        const FlagRow* q = find_flag(flag, "qwen4exp");
        check(m != nullptr && q != nullptr, std::string(flag) + " is known to museglimmer and qwen4exp");
        check(m != nullptr && m->kind == FlagKind::Custom && m->id == (std::strcmp(flag, "--loop-adapter") == 0 ? Flag::loop_adapter : Flag::loop_passes),
              std::string(flag) + " is a Custom row on museglimmer");
        check(find_flag(flag, "gemma4") == nullptr && find_flag(flag, "deepseek41") == nullptr && find_flag(flag, "qwen35") == nullptr,
              std::string(flag) + " is unknown to models without loop hooks (the parser's 'has no loop hooks' refusal)");
        check(find_flag(flag, nullptr) == nullptr, std::string(flag) + " is not a common flag");
    }

    // ---- --loop-passes without --loop-adapter is refused; with it, and at the default, accepted
    {
        std::string err;
        check(loop::check_loop_flags({}, err) && err.empty(), "no loop flags: accepted");
        check(loop::check_loop_flags({"/tmp/a.safetensors", 0}, err), "--loop-adapter alone: accepted");
        check(loop::check_loop_flags({"/tmp/a.safetensors", 2}, err), "--loop-adapter with 2 passes: accepted");
        check(!loop::check_loop_flags({"", 2}, err) && err == "--loop-passes needs --loop-adapter",
              "--loop-passes without --loop-adapter is refused");
    }

    // ---- parsing: values, the optional pass count, and bad values answered with code 2
    {
        loop::LoopFlags f;
        int code = 0;
        {
            char a0[] = "basalt", a1[] = "--loop-adapter", a2[] = "/tmp/a.safetensors";
            char* argv[] = {a0, a1, a2};
            int i = 1;
            FlagArgs args(3, argv, i);
            check(loop::parse_loop_flag("--loop-adapter", args, f, code) && f.adapter == "/tmp/a.safetensors" && code == 0,
                  "--loop-adapter PATH");
        }
        {
            char a0[] = "basalt", a1[] = "--loop-passes", a2[] = "3";
            char* argv[] = {a0, a1, a2};
            int i = 1;
            FlagArgs args(3, argv, i);
            f = {};
            check(loop::parse_loop_flag("--loop-passes", args, f, code) && f.passes == 3 && code == 0, "--loop-passes 3");
            check(!f.given() && f.adapter.empty(), "passes alone leave the adapter empty for check_loop_flags");
        }
        for (const char* bad : {"0", "65", "1x"}) {
            char a0[] = "basalt", a1[] = "--loop-passes";
            std::string b = bad;
            char* argv[] = {a0, a1, b.data()};
            int i = 1;
            FlagArgs args(3, argv, i);
            f = {};
            code = 0;
            check(loop::parse_loop_flag("--loop-passes", args, f, code) && code == 2 && f.passes == 0,
                  std::string("--loop-passes ") + bad + " is refused with code 2");
        }
        {
            char a0[] = "basalt", a1[] = "--max-new", a2[] = "4";
            char* argv[] = {a0, a1, a2};
            int i = 1;
            FlagArgs args(3, argv, i);
            f = {};
            code = 0;
            check(!loop::parse_loop_flag("--max-new", args, f, code), "another flag is not parsed here");
        }
        {
            // read_loop_flag: the table's --loop-passes value is optional; a non-number leaves passes at 0
            char a0[] = "basalt", a1[] = "--loop-passes", a2[] = "--max-new";
            char* argv[] = {a0, a1, a2};
            int i = 1;
            FlagArgs args(3, argv, i);
            f = {};
            code = 0;
            loop::read_loop_flag(Flag::loop_passes, args, f, code);
            check(code == 0 && f.passes == 0, "a bare --loop-passes keeps the checkpoint's num_passes");
        }
        {
            char a0[] = "basalt", a1[] = "--loop-passes", a2[] = "2";
            char* argv[] = {a0, a1, a2};
            int i = 1;
            FlagArgs args(3, argv, i);
            f = {};
            code = 0;
            loop::read_loop_flag(Flag::loop_passes, args, f, code);
            check(code == 0 && f.passes == 2, "read_loop_flag takes the optional pass count");
        }
        {
            char a0[] = "basalt", a1[] = "--loop-adapter", a2[] = "/tmp/b.safetensors";
            char* argv[] = {a0, a1, a2};
            int i = 1;
            FlagArgs args(3, argv, i);
            f = {};
            code = 0;
            loop::read_loop_flag(Flag::loop_adapter, args, f, code);
            check(code == 0 && f.adapter == "/tmp/b.safetensors", "read_loop_flag takes the adapter path");
        }
    }

    // ---- the conversation store's extra slots: global core layers, pass-major, one set per extra pass; none without
    // an adapter or at one pass
    {
        using basalt::models::museglimmer::loop_slot;
        using basalt::models::museglimmer::loop_store_slots;
        using basalt::models::museglimmer::Geometry;
        using basalt::models::museglimmer::LoopAdapter;
        const Geometry g = geometry();
        check(loop_store_slots(g, nullptr).empty(), "no adapter: no store slots");
        LoopAdapter one;
        std::string err;
        check(config_only(1, one, err), "the one-pass adapter: " + err);
        check(loop_store_slots(g, &one).empty(), "one pass is the base path: no store slots");
        for (const int T : {2, 3}) {
            const std::string at = " (T=" + std::to_string(T) + ")";
            LoopAdapter a;
            check(config_only(T, a, err), "the configuration-only adapter" + at + ": " + err);
            const std::vector<int64_t> slots = loop_store_slots(g, &a);
            // the core [18, 34) has global layers at l % 4 == 3: 19, 23, 27, 31 (4 per extra pass)
            check(slots.size() == (size_t) (4 * (T - 1)), "one global store slot per core global layer per extra pass" + at);
            bool ordered = true;
            for (const int64_t s : slots) ordered = ordered && s >= g.n_layers && s < g.n_layers + 16 * (T - 1);
            check(ordered, "every extra store slot is one of the adapter's extra slots past the base layers" + at);
            size_t i = 0;
            bool pass_major = true;
            for (int p = 1; p < T; ++p)
                for (int l = 18; l < 34; ++l)
                    if (!g.swa[(size_t) l]) pass_major = pass_major && i < slots.size() && slots[i++] == loop_slot(g, a.config(), l, p);
            check(pass_major && i == slots.size(), "store slots are in save order: pass, then core layer" + at);
            std::vector<int64_t> sorted = slots;
            std::sort(sorted.begin(), sorted.end());
            check(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "store slots are distinct" + at);
            check(loop_store_slots(g, &a).size() == slots.size(), "the same list on every read" + at);
        }
    }

    std::printf("%s (%d checks)\n", failures == 0 ? "ok" : "FAILED", checks);
    return failures == 0 ? 0 : 1;
}
