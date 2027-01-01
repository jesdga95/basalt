#include "serving_session_fixture.hpp"

#include <algorithm>

using namespace serving_session_test;

void serving_session_lifetime() {
    {   // A continuation outgrows the RAM tier after the original checkpoint leaves the chain.
        Fixture fixture(false, 16 << 20, 2);
        auto& cache = fixture.runtime->conversations;
        for (auto* session : fixture.sessions) session->reuse_cells = true;
        const std::vector<int32_t> original(4000, 17);
        auto saved = fixture.image(original);
        auto root = fixture.image(std::vector<int32_t>(1000, 17)).live;
        root.source = ConvCheckpoint::kRoot;
        saved.checkpoints.insert(saved.checkpoints.begin(), std::move(root));
        cache.emplace(saved.bytes(), 8);
        check(cache->put(std::move(saved)), "the original image fits exactly");
        auto talk = original;
        for (int turn = 0; turn < 12; ++turn) {
            talk.insert(talk.end(), 512, 40 + turn);
            check(fixture.admit(0, fixture.hold(talk)) >= 4000, "each turn extends the restored conversation");
            fixture.finish();
            talk = fixture.runtime->bs[0].ids;
        }
        check(std::none_of(fixture.runtime->bs[0].checks.begin(), fixture.runtime->bs[0].checks.end(),
                           [&](const auto& c) { return c.ids == original; }), "the old checkpoint has rotated out");
        fixture.admit(0, fixture.hold(std::vector<int32_t>(3000, 23)));
        fixture.finish();
        check(cache->best(talk, {}, 0).tokens == 4000, "a refused oversized park preserves the older checkpoint");
    }
    const std::vector<int32_t> prompt(8193, 17);
    for (const bool evicted : {false, true}) {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        fixture.admit(1, fixture.hold(std::vector<int32_t>(8193, 23)));
        fixture.finish();
        auto& source = fixture.runtime->bs[0].checks;
        check(!source.empty(), "a source checkpoint survives the first turn");
        source.reserve(source.size() + 1);
        bool changed = false;
        fixture.sessions[1]->on_save = [&] {
            changed = true;
            if (evicted) source.clear();
            else {
                auto unrelated = source.front();
                unrelated.ids[0] = 31;
                source.insert(source.begin(), std::move(unrelated));
            }
        };
        const int reads = fixture.counts.full_reads;
        const int64_t reused = fixture.admit(1, handle);
        fixture.sessions[1]->on_save = {};
        check(changed, "parking the displaced conversation changes the selected source chain");
        check(reused == (evicted ? 0 : 8192), "a moved checkpoint is re-found and an evicted checkpoint safely misses");
        check(fixture.counts.full_reads == reads + (evicted ? 1 : 0),
              "source-chain changes never mount another checkpoint at the stale extent");
        fixture.finish();
    }
    // Two conversations take turns in slot 0: a park and a restore hand over the running states, never their bytes.
    for (const int slots : {1, 2}) {
        Fixture fixture(false, 16 << 20, slots);
        auto& rt = *fixture.runtime;
        std::vector<std::vector<int32_t>> talk{std::vector<int32_t>(4000, 17), std::vector<int32_t>(4000, 23)};
        const auto states = [](const std::vector<ConvCheckpoint>& chain) {
            std::vector<const uint8_t*> at;
            for (const ConvCheckpoint& c : chain) at.push_back(c.state_a.data());
            return at;
        };
        const auto turn = [&](size_t now) {
            const int64_t from = fixture.admit(0, fixture.hold(talk[now]));
            fixture.finish();
            talk[now] = rt.bs[0].ids;
            talk[now].insert(talk[now].end(), 100, 40);
            return from;
        };
        turn(0);
        const auto first = states(rt.bs[0].checks);
        check(!first.empty(), "the first conversation has checkpoints");
        turn(1);
        std::vector<const uint8_t*> parked;
        for (size_t i = 0; i < rt.conversations->size(); ++i) {
            auto image = rt.conversations->take(i);
            if (image.live.ids[0] == 17) parked = states(image.checkpoints);
            check(rt.conversations->put(std::move(image)), "the image goes back");
        }
        check(parked == first, "the parked image holds the slot's own states");
        check(turn(0) > 4000, "the first conversation goes on from its image");
        const auto resumed = states(rt.bs[0].checks);
        const auto kept = std::count_if(resumed.begin(), resumed.end(), [&](const uint8_t* p) {
            return std::find(first.begin(), first.end(), p) != first.end();
        });
        check(kept > 0, "the slot goes on with the states of the image");
        // The parks go while the slot holds their states, which stay good to resume from.
        rt.conversations->clear();
        auto rewritten = std::vector<int32_t>(rt.bs[0].checks.back().ids);
        rewritten.insert(rewritten.end(), 50, 91);
        const int reads = fixture.counts.full_reads;
        check(fixture.admit(0, fixture.hold(rewritten)) > 0 && fixture.counts.full_reads == reads,
              "a checkpoint shared with a dropped park still mounts");
        fixture.finish();
    }
    {
        Fixture fixture(false);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        std::vector<int32_t> longer(prompt.begin(), prompt.end() - 1);
        longer.insert(longer.end(), 8192, 29);
        auto saved = fixture.image(longer);
        const auto& chain = fixture.runtime->bs[0].checks;
        const auto at = std::find_if(chain.begin(), chain.end(), [](const ConvCheckpoint& c) { return c.ids.size() == 8192; });
        check(at != chain.end(), "the live source exposes the shared checkpoint");
        saved.checkpoints.push_back(*at);
        const size_t budget = saved.bytes();
        fixture.runtime->conversations.emplace(budget, 8);
        check(fixture.runtime->conversations->put(std::move(saved)), "a longer host image fits the RAM tier");
        const int captured = fixture.counts.captured;
        for (int slot = 1; slot < 6; ++slot) {
            fixture.sessions[(size_t) slot]->max_restore_positions = 8192;
            check(fixture.admit(slot, handle, slot < 5) == 8192,
                  "a shorter receiver restores only its admitted checkpoint extent");
            check(fixture.counts.captured == captured + 1, "one exact prefix image serves every shorter receiver");
            check(fixture.runtime->conversations->bytes() <= budget, "canonical prefix captures stay within the original budget");
        }
        fixture.finish();
        check(fixture.counts.full_reads == 1, "a longer parked tail cannot force a redundant full read");
    }
    {   // Two slots restored from one image go on in their own ways: neither park takes cells the other one wrote.
        Fixture fixture(false, 16 << 20, 2);
        auto& rt = *fixture.runtime;
        for (auto* session : fixture.sessions) session->reuse_cells = true;
        const std::vector<int32_t> start(4000, 17);
        check(rt.conversations->put(fixture.image(start)), "one parked conversation");
        std::vector<std::vector<int32_t>> branch(2, start);
        for (int slot = 0; slot < 2; ++slot) {
            branch[(size_t) slot].insert(branch[(size_t) slot].end(), 200, 30 + slot);
            check(fixture.admit(slot, fixture.hold(branch[(size_t) slot])) == 4000, "both slots go on from the image");
        }
        fixture.finish();
        for (int slot = 0; slot < 2; ++slot) {
            fixture.counts.reused_cells = -1;
            fixture.admit(slot, fixture.hold(std::vector<int32_t>(3000, 23 + slot)));
            check(fixture.counts.reused_cells == (slot == 0 ? 4000 : 0), "the first park takes the image, the second copies");
            fixture.finish();
        }
        for (int slot = 0; slot < 2; ++slot) {
            branch[(size_t) slot].push_back(99);
            check(fixture.admit(slot, fixture.hold(branch[(size_t) slot])) >= 4199, "each branch comes back whole");
            fixture.finish();
        }
    }
    // Two conversations take turns in slot 0: each park copies only what the turn added, whatever the slot count.
    for (const int slots : {1, 2}) {
        Fixture fixture(false, 16 << 20, slots);
        auto& rt = *fixture.runtime;
        for (auto* session : fixture.sessions) session->reuse_cells = true;
        std::vector<std::vector<int32_t>> talk{std::vector<int32_t>(4000, 17), std::vector<int32_t>(4000, 23)};
        std::vector<int64_t> resumed(2, 0), ended(2, 0);
        for (int turn = 0; turn < 8; ++turn) {
            const size_t now = turn % 2, before = 1 - now;
            resumed[now] = fixture.admit(0, fixture.hold(talk[now]));
            check(resumed[now] == ended[now], "a turn goes on from the end of its conversation");
            check(fixture.counts.captured == turn && fixture.counts.reused_cells == resumed[before],
                  "the park keeps the cells its conversation was restored from");
            fixture.finish();
            talk[now] = rt.bs[0].ids;
            ended[now] = (int64_t) talk[now].size();
            talk[now].insert(talk[now].end(), 100, 40 + turn);
        }
        check(fixture.counts.full_reads == 2, "neither conversation is read again");
        auto go_on = [&](size_t which, int32_t token) {
            const int64_t from = fixture.admit(0, fixture.hold(talk[which]));
            fixture.finish();
            talk[which] = rt.bs[0].ids;
            talk[which].insert(talk[which].end(), 100, token);
            return from;
        };
        // The client rewrites the last reply: the slot's cells leave the parked image where the new turn starts.
        const size_t prompt = talk[0].size();
        fixture.admit(0, fixture.hold(talk[0]));
        fixture.finish();
        auto parked = rt.bs[0].ids;
        fixture.admit(0, fixture.hold(talk[1]));   // parks it, reply included
        fixture.finish();
        parked.push_back(90);
        fixture.admit(0, fixture.hold(parked));    // restored whole, then rewound to the end of its prompt
        fixture.finish();
        auto rewritten = talk[0];
        rewritten.insert(rewritten.end(), 50, 91);
        const int64_t kept = fixture.admit(0, fixture.hold(rewritten));
        check(kept > 0 && kept <= (int64_t) prompt, "the rewritten turn starts inside the parked image");
        fixture.finish();
        go_on(1, 59);
        check(fixture.counts.reused_cells == kept, "the park keeps no cell past the rewrite");
        go_on(0, 60);
        // Many turns in a row: the image's checkpoints rotate out of the chain, its cells are still the session's.
        const int64_t restored = go_on(1, 60);   // from the end of the parked image
        for (int turn = 0; turn < 12; ++turn) check(go_on(1, 61 + turn) > restored, "the conversation stays in the slot");
        go_on(0, 80);
        check(fixture.counts.reused_cells == (slots == 1 ? restored : 0),
              "a shared park keeps the older checkpoint available once it rotates out");
        if (slots == 1) continue;   // a sole slot holds the image it was restored from while it runs
        // Without RAM for the capture beside the retained buffers, they are given back.
        rt.o.conversation_cache_min_free_mib = 1LL << 30;
        size_t held = SIZE_MAX;
        fixture.sessions[0]->on_restore = [&] { held = rt.conversations->retained_bytes(); };
        go_on(1, 81);
        check(held == 0, "a park short of RAM does not hold on to the old image");
    }
}

void serving_session_greedy_lookup() {
    // Models that do not override max_greedy_lookup_window() inherit max_lookup_window().
    struct DefaultCeiling final : basalt::model::ModelSession {
        Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
        Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
        Result set_logit_bias(const float*) override { return {}; }
        int max_window() const override { return 3; }
        int max_lookup_window() const override { return 5; }
    };
    const DefaultCeiling default_session;
    check(default_session.max_greedy_lookup_window() == 5,
          "default max_greedy_lookup_window() inherits max_lookup_window()");

    // Tokens 1..11 form a compact ASCII/JSON vocabulary: 1="\"", 2..9="a".."h" (repeating 8-token series),
    // 10="\""-free prompt token, 11=CJK token (for ScriptVocab), 0=EOS.
    const std::string vocab_json =
        R"({"":0,"\"":1,"a":2,"b":3,"c":4,"d":5,"e":6,"f":7,"g":8,"h":9,"x":10,"中":11})";
    const std::string vocab_types = "[3,1,1,1,1,1,1,1,1,1,1,1]";
    std::vector<std::string> gram_bytes = {"", "\"", "a", "b", "c", "d", "e", "f", "g", "h", "x", "\xE4\xB8\xAD"};
    const std::vector<int32_t> gram_ends = {0};

    auto setup = [&](bool batch_mode, int64_t limit_from = -1) {
        auto fixture = std::make_unique<Fixture>(false, 16 << 20, 1);
        fixture->options.batch = batch_mode ? 1 : 0;
        fixture->options.suffix_draft = 3;
        fixture->options.grammar = true;
        auto& rt = *fixture->runtime;
        std::string terr;
        check(rt.text_tokenizer.load(vocab_json, "", vocab_types, terr), "greedy lookup fixture loads tokenizer");
        basalt::program::grammar::PackVocab pv;
        pv.vocab = std::make_shared<const basalt::program::grammar::Vocab>(gram_bytes, gram_ends);
        rt.grammar_vocab = std::move(pv);
        auto sv = std::make_shared<basalt::program::ScriptVocab>();
        sv->build(*rt.grammar_vocab->vocab);
        rt.script_vocab = std::move(sv);

        auto* s = fixture->sessions[0];
        s->max_win = 3;
        s->max_lookup = 3;
        s->max_greedy_lookup = 16;
        s->copy_drafts_on = true;
        s->limit_from = limit_from;
        // Emit '"' at the first generated position (valid JSON string opener), then cycle tokens 2..9 ("a".."h").
        s->next_token = [](int64_t pos) -> int32_t {
            if (pos == 1) return 1;
            return 2 + (int32_t) ((pos - 2) % 8);
        };
        rt.policy.emplace(3);
        rt.bpolicy.emplace(3);
        rt.sfx.emplace(3, 64, 4096, 8);
        return fixture;
    };

    auto run_case = [&](bool batch_mode, const std::string& extra_args, int64_t limit_from = -1) {
        auto fixture = setup(batch_mode, limit_from);
        auto& rt = *fixture->runtime;
        const std::string prefix = batch_mode ? "BGEN 0 48 " : "GEN 48 ";
        {
            std::lock_guard<std::mutex> lock(rt.in_mu);
            rt.in_lines.push_back(prefix + extra_args + (extra_args.empty() ? "" : " ") + "10,10");
        }
        check(rt.dispatch() == Flow::next, "greedy lookup request dispatches cleanly");
        if (batch_mode) {
            int rounds = 0;
            while (rt.batch_running() && ++rounds <= 64)
                check(rt.next_batch_window(), "batch lookup rounds complete");
            check(!rt.batch_running(), "batch lookup slot finishes within bounded rounds");
        }
        check(fixture->sessions[0]->cells.size() >= 49, "greedy lookup request generated the full reply");
        return fixture->sessions[0]->max_seen_window;
    };

    for (const bool batch_mode : {false, true}) {
        check(run_case(batch_mode, "temperature=0") == 16,
              "greedy unconstrained lookup reaches max_greedy_lookup_window()");
        const int sampled_w = run_case(batch_mode, "temperature=0.6");
        check(sampled_w >= 2 && sampled_w <= 3,
              "sampled lookup stays within max_lookup_window()");
        const int script_w = run_case(batch_mode, "temperature=0 script_filter=ban-cjk");
        check(script_w >= 2 && script_w <= 3,
              "script-filtered lookup stays within max_lookup_window()");
        const int grammar_w = run_case(batch_mode, R"(temperature=0 grammar={"kind":"json_schema","schema":{"type":"string"}})");
        check(grammar_w >= 2 && grammar_w <= 3,
              "grammar-constrained lookup stays within max_lookup_window()");
        const int limited_w = run_case(batch_mode, "temperature=0", /*limit_from=*/1);
        check(limited_w >= 2 && limited_w <= 3,
              "window_limit() clamps wide greedy lookup back to max_window()");
    }
}
