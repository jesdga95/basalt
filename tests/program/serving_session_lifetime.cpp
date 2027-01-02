#include "serving_session_fixture.hpp"
#include "basalt/core/mongrelkv.hpp"

#include <algorithm>

using namespace serving_session_test;

namespace {

std::string b64_encode_bytes(const std::vector<uint8_t>& in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = ((uint32_t) in[i]) << 16;
        if (i + 1 < in.size()) v |= ((uint32_t) in[i + 1]) << 8;
        if (i + 2 < in.size()) v |= (uint32_t) in[i + 2];
        out.push_back(kTab[(v >> 18) & 0x3F]);
        out.push_back(kTab[(v >> 12) & 0x3F]);
        out.push_back(i + 1 < in.size() ? kTab[(v >> 6) & 0x3F] : '=');
        out.push_back(i + 2 < in.size() ? kTab[v & 0x3F] : '=');
    }
    return out;
}

std::string tiny_mkkv_b64(uint32_t n_tokens) {
    basalt::core::StagedMkkvPage mp;
    mp.scope = MK_SCOPE_FA_5_11_17_23;
    mp.n_tokens = n_tokens;
    mp.n_kv_heads = 1;
    for (uint16_t lid : {uint16_t{5}, uint16_t{11}, uint16_t{17}, uint16_t{23}}) {
        basalt::core::StagedMkkvLayer l;
        l.layer_id = lid;
        l.head_dim = 32;
        l.is_global = true;
        l.quant = MK_MKKV_QUANT_BF16;
        l.k_f32.assign((size_t) n_tokens * 32u, 0.25f);
        l.v_f32.assign((size_t) n_tokens * 32u, -0.25f);
        mp.layers.push_back(std::move(l));
    }
    std::vector<uint8_t> raw;
    std::string err;
    check(basalt::core::mongrelkv_encode_mkkv_page(mp, true, MK_MKKV_QUANT_BF16, false, raw, err),
          "encode tiny MKKV page for serving_session_test");
    return b64_encode_bytes(raw);
}

void serving_session_mongrelkv_isolation() {
    // 1. Bug 5a: drop_superseded must isolate by cache_salt (salted park must not drop unsalted/other-salt entries).
    {
        Fixture fixture(false);
        const std::vector<int32_t> prefix(128, 7);
        auto unsalted = fixture.image(prefix);
        unsalted.cache_salt = "";
        auto tenant_b = fixture.image(prefix);
        tenant_b.cache_salt = "tenant-b";
        auto tenant_a = fixture.image(prefix);
        tenant_a.cache_salt = "tenant-a";
        const ConvCheckpoint prefix_ck = tenant_a.checkpoints.front();
        check(fixture.runtime->conversations->put(std::move(unsalted)), "put unsalted entry");
        check(fixture.runtime->conversations->put(std::move(tenant_b)), "put tenant-b entry");
        check(fixture.runtime->conversations->put(std::move(tenant_a)), "put tenant-a entry");
        std::vector<int32_t> longer = prefix;
        longer.push_back(9);
        const std::vector<ImgKey> no_imgs;
        const std::vector<ConvCheckpoint> cks{prefix_ck};
        check(fixture.runtime->conversations->drop_superseded(longer, no_imgs, cks, 0, 0, false, "tenant-a") == 1,
              "drop_superseded drops superseded tenant-a entry");
        check(fixture.runtime->conversations->best(longer, no_imgs, 0, "").tokens == 128,
              "salted drop_superseded MUST NOT evict unsalted conversation");
        check(fixture.runtime->conversations->best(longer, no_imgs, 0, "tenant-b").tokens == 128,
              "salted drop_superseded MUST NOT evict other-salt conversation");
        check(fixture.runtime->conversations->best(longer, no_imgs, 0, "tenant-a").tokens == 0,
              "salted drop_superseded removes matching-salt superseded entry");
    }

    // 2. Bug 5b: Cross-slot salted copy must inherit source cache_salt/adapter so copied checkpoints are NOT wiped.
    {
        Fixture fixture(true);
        std::vector<int32_t> p_a(8193, 17);
        std::vector<int32_t> p_b(8193, 23);
        const auto h_a = fixture.hold(p_a);
        const auto h_b = fixture.hold(p_b);
        check(fixture.admit(0, h_a, false, 4, "", "cache_salt=tenant-a") == 0, "slot 0 cold read for tenant-a");
        check(fixture.admit(1, h_b, false, 4, "", "cache_salt=tenant-b") == 0, "slot 1 cold read for tenant-b");
        fixture.finish();
        check(!fixture.runtime->bs[0].checks.empty(), "slot 0 retains tenant-a checkpoint");
        // Now slot 1 (previously holding tenant-b) runs a tenant-a prompt matching slot 0's checkpoint!
        std::vector<int32_t> p_a2(p_a.begin(), p_a.begin() + 8192);
        p_a2.push_back(42);
        const auto h_a2 = fixture.hold(p_a2);
        const int reads_before = fixture.counts.full_reads;
        const int64_t reused = fixture.admit(1, h_a2, false, 4, "", "cache_salt=tenant-a");
        fixture.finish();
        check(reused == 8192, "cross-slot salted copy preserves copied checkpoints and resumes at checkpoint extent");
        check(fixture.counts.full_reads == reads_before, "cross-slot salted reuse avoids redundant full prompt read");
    }

    // 3. Bug 5c: pool_park / park_idle_slot clears cache_salt, swa_sparse, and calls clear_mongrel_kv_state() on trim.
    {
        Fixture fixture(true);
        const std::vector<int32_t> p(256, 7);
        const auto h = fixture.hold(p);
        check(fixture.admit(0, h, false, 4, "", "cache_salt=tenant-c") == 0, "cold salted request");
        fixture.finish();
        fixture.runtime->bs[0].swa_sparse = true;
        fixture.runtime->bs[0].cached = true;
        const int clears_before = fixture.sessions[0]->clear_mk_calls;
        check(fixture.runtime->pool_park(0, false), "pool_park trims sparse salted idle slot");
        check(fixture.runtime->bs[0].cache_salt.empty(), "pool_park clears slot cache_salt");
        check(!fixture.runtime->bs[0].swa_sparse, "pool_park clears slot swa_sparse");
        check(fixture.sessions[0]->clear_mk_calls > clears_before, "pool_park invokes clear_mongrel_kv_state()");
    }

    // 4. Bug 5d: swa_sparse suffix prefill takes zero checkpoints and cancelled sparse prefill never sets live_ok=true.
    {
        Fixture fixture(true);
        fixture.options.mongrel_kv.allow_inline = true;
        fixture.options.turn_token = 99;
        fixture.sessions[0]->inject_sparse = true;
        std::vector<int32_t> prompt(9000, 7);
        prompt[200] = 99;   // turn boundary inside suffix past injected [0..4)
        prompt[8500] = 99;
        const auto h = fixture.hold(prompt);
        const std::string mk_arg = "mk_inline_b64=" + tiny_mkkv_b64(4);
        int read_calls = 0;
        fixture.sessions[0]->on_read = [&] {
            if (++read_calls == 2) fixture.runtime->stop_req.store(true);
        };
        fixture.admit(0, h, false, 4, "", mk_arg);
        fixture.sessions[0]->on_read = {};
        fixture.runtime->stop_req.store(false);
        check(!fixture.runtime->live_ok, "cancelled swa_sparse prefill MUST NOT set runtime_.live_ok");
        check(!fixture.runtime->bs[0].cached, "cancelled swa_sparse prefill MUST NOT mark slot cached");
        check(fixture.runtime->checks.empty() && fixture.runtime->bs[0].checks.empty(),
              "swa_sparse suffix prefill MUST NOT capture checkpoints");
    }

    // 5. reclaim_loan isolates by cache_salt, and pos_offset==0 MKKV injection clears prior retained KV reuse.
    {
        Fixture fixture(false, 16 << 20, 2);
        auto& cache = *fixture.runtime->conversations;
        for (auto* s : fixture.sessions) s->reuse_cells = true;
        const std::vector<int32_t> base(128, 7);
        auto salted = fixture.image(base);
        salted.cache_salt = "tenant-a";
        const ConvCheckpoint base_ck = salted.checkpoints.front();
        cache.lend(salted, fixture.sessions[0]);
        check(cache.put(std::move(salted)), "park lent tenant-a conversation");
        std::vector<int32_t> longer = base;
        longer.push_back(11);
        check(!cache.reclaim_loan(fixture.sessions[0], longer, {}, {base_ck}, 0, ""),
              "reclaim_loan refuses cross-salt reclaim with empty salt");
        check(cache.best(longer, {}, 0, "tenant-a").tokens == 128,
              "refused cross-salt reclaim leaves tenant-a entry intact");
        auto salted2 = fixture.image(base);
        salted2.cache_salt = "tenant-a";
        cache.lend(salted2, fixture.sessions[1]);
        check(cache.put(std::move(salted2)), "re-park lent tenant-a conversation");
        check(cache.reclaim_loan(fixture.sessions[1], longer, {}, {base_ck}, 0, "tenant-a"),
              "reclaim_loan reclaims matching-salt superseded loan");
        // Verify pos_offset==0 MongrelKV injection drops prior retained KV on session 0.
        fixture.options.mongrel_kv.allow_inline = true;
        auto retained_img = fixture.image(base);
        cache.retain(std::move(retained_img.kv), (int64_t) base.size(), {}, fixture.sessions[0]);
        check(cache.peek_reuse(fixture.sessions[0]) != nullptr, "session 0 holds retained KV before MKKV injection");
        const std::vector<int32_t> mk_prompt(32, 7);
        const std::string mk_arg = "mk_inline_b64=" + tiny_mkkv_b64(4);
        fixture.admit(0, fixture.hold(mk_prompt), false, 2, "", mk_arg);
        fixture.finish();
        check(cache.peek_reuse(fixture.sessions[0]) == nullptr,
              "pos_offset==0 MKKV injection invalidates prior retained KV reuse");
    }
}

}  // namespace

void serving_session_lifetime() {
    serving_session_mongrelkv_isolation();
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
    // Retained optional buffers are dropped on host_pressure before refusing kv_back.
    {
        Fixture fixture(false, 16 << 20, 1);
        auto& rt = *fixture.runtime;
        auto* s = fixture.sessions[0];
        s->reuse_cells = true;
        std::vector<basalt::core::ConversationKv> retained;
        std::vector<int32_t> toks(128, 7);
        check(s->feed(toks.data(), (int) toks.size(), 0).ok(), "seed slot before retain");
        check(s->save_cells(retained, 128).ok(), "save retained cells");
        rt.conversations->retain(std::move(retained), 128, {}, s);
        check(rt.conversations->retained_bytes() > 0, "retained buffers held before host pressure");
        s->host_pressure_pred = [&] { return rt.conversations->retained_bytes() > 0; };
        const auto r = rt.pool_back(0, 256, false, false, 0);
        check(r.ok(), "pool_back succeeds after dropping retained buffers on host pressure");
        check(rt.conversations->retained_bytes() == 0, "retained buffers released on host pressure");
    }
    // Retained optional buffers survive park_current when they fit, and fall back to fresh capture without evicting peers when tight.
    {
        Fixture fixture(false, 16 << 20, 1);
        auto& rt = *fixture.runtime;
        auto* s = fixture.sessions[0];
        s->reuse_cells = true;
        std::vector<int32_t> live_toks(64, 13);
        check(s->feed(live_toks.data(), (int) live_toks.size(), 0).ok(), "seed live slot for reuse survival");
        std::vector<basalt::core::ConversationKv> retained;
        check(s->save_cells(retained, 64).ok(), "capture retained buffer for reuse survival");
        rt.conversations->retain(std::move(retained), 64, {}, s);
        rt.live = live_toks;
        rt.live_ok = true;
        check(rt.park_current(0, 0), "park_current keeps reuse when headroom is ample");
        check(s->reuse_saves == 1, "save_reusing_cells received the retained buffer when it fit");
    }
    {
        Fixture fixture(false, 16 << 20, 1);
        auto& rt = *fixture.runtime;
        auto* s = fixture.sessions[0];
        s->reuse_cells = true;
        std::vector<int32_t> peer_toks(64, 11);
        auto peer = fixture.image(peer_toks);
        const size_t peer_b = peer.bytes();
        std::vector<int32_t> live_toks(64, 13);
        check(s->feed(live_toks.data(), (int) live_toks.size(), 0).ok(), "seed live slot");
        auto fresh_img = fixture.image(live_toks);
        const size_t fresh_b = fresh_img.bytes();
        // Tight budget fits peer + fresh live capture, but NOT peer + inflated retained peak.
        const size_t tight_budget = peer_b + fresh_b + 512;
        rt.conversations.emplace(tight_budget, 8);
        check(rt.conversations->put(std::move(peer)), "park unrelated peer conversation");
        std::vector<basalt::core::ConversationKv> retained;
        check(s->save_cells(retained, 64).ok(), "capture retained buffer");
        rt.conversations->retain(std::move(retained), 64, {}, s);
        s->reuse_peak_extra = tight_budget;   // forces retained peak past budget
        rt.live = live_toks;
        rt.live_ok = true;
        check(rt.park_current(0, 0), "park_current falls back to fresh capture when retained peak exceeds budget");
        check(s->reuse_saves == 0, "oversized retained buffer was not passed to save_reusing_cells");
        check(rt.conversations->size() == 2 && rt.conversations->evictions() == 0,
              "fresh fallback parks without evicting the unrelated peer conversation");
        check(rt.conversations->retained_bytes() == 0, "oversized retained buffers were dropped");
    }
    {   // Multi-slot reclaimed loan whose retained peak exceeds the budget drops reuse and still parks fresh.
        Fixture fixture(false, 16 << 20, 2);
        auto& rt = *fixture.runtime;
        for (auto* session : fixture.sessions) session->reuse_cells = true;
        std::vector<int32_t> base_toks(128, 19);
        auto base_img = fixture.image(base_toks);
        std::vector<int32_t> next_toks = base_toks;
        next_toks.insert(next_toks.end(), 16, 29);
        auto fresh_next = fixture.image(next_toks);
        const size_t tight_budget = std::max(base_img.bytes(), fresh_next.bytes()) + 4096;
        rt.conversations.emplace(tight_budget, 8);
        check(rt.conversations->put(std::move(base_img)), "park initial multi-slot image");
        check(fixture.admit(0, fixture.hold(next_toks)) == 128, "slot 0 restores from parked image with a loan");
        fixture.finish();
        fixture.sessions[0]->reuse_peak_extra = tight_budget;   // retained peak would exceed budget after reclaim_loan
        fixture.counts.reused_cells = -1;
        fixture.admit(0, fixture.hold(std::vector<int32_t>(64, 31)));
        fixture.finish();
        check(fixture.counts.reused_cells == 0, "oversized multi-slot reclaimed reuse falls back to fresh capture");
        check(rt.conversations->size() == 1 && rt.conversations->retained_bytes() == 0,
              "fresh fallback still parks the continuation after reclaim_loan");
    }
    {   // A stopped/rewound conversation shorter than its retained unchanged_tokens clamps reuse before admission & save.
        Fixture fixture(false, 16 << 20, 1);
        auto& rt = *fixture.runtime;
        auto* s = fixture.sessions[0];
        s->reuse_cells = true;
        std::vector<int32_t> long_toks(128, 17);
        check(s->feed(long_toks.data(), 64, 0).ok(), "seed prefix before checkpoint");
        basalt::core::RunningState ck;
        check(s->running_state(64, true, ck).ok(), "save 64-token checkpoint state");
        check(s->feed(long_toks.data() + 64, 64, 64).ok(), "seed tail to 128 tokens");
        std::vector<basalt::core::ConversationKv> retained;
        check(s->save_cells(retained, 128).ok(), "save 128-token retained buffer");
        rt.conversations->retain(std::move(retained), 128, {}, s);
        check(s->running_restored(64, ck.head.data()).ok(), "rewind session state to 64-token checkpoint");
        rt.live.assign(long_toks.begin(), long_toks.begin() + 64);
        rt.live_ok = true;
        check(rt.park_current(0, 0), "park_current clamps retained unchanged_tokens to saved positions");
        check(fixture.counts.reused_cells == 64 && s->reuse_saves == 1,
              "rewound park reuses clamped 64-token prefix without unchanged_tokens > positions");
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
