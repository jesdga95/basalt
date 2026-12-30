// The fork of test_parked_branch_longer_than_prompt, in a pool that holds the prompt beside another slot's 60k but not the whole parked branch.
void test_parked_branch_past_the_pool() {
    enum Case { waits, idle_leaves, idle_short, idle_no_ram, nothing_runs, short_match };
    struct Run { Case mode; int slot; bool cached; };   // the request's slot, and whether it holds another conversation
    for (const Run run : {Run{waits, 3, false}, Run{waits, 3, true}, Run{waits, 0, false}, Run{waits, 0, true},
                          Run{idle_leaves, 3, false}, Run{idle_leaves, 0, false}, Run{idle_short, 3, false}, Run{idle_no_ram, 3, false},
                          Run{nothing_runs, 3, false}, Run{short_match, 3, false}}) {
        const Case mode = run.mode;
        const int before = g_fail;
        // idle_short is below the minimum either tier keeps, idle_no_ram over the RAM tier's budget
        Harness h(4, (mode == idle_no_ram ? 1ull : 64ull) << 20, mode == idle_short ? 1000 : 1);
        h.sh->copies = true;
        auto& src = *h.sessions[2];
        auto& dst = *h.sessions[(size_t) run.slot];
        dst.needs_backing = true;
        const int fork = mode == short_match ? 10000 : 30000;
        std::vector<int32_t> prompt(60000, 23);
        basalt::core::SavedConversation image;
        auto capture = [&](ConvCheckpoint& c, int start, int end) {
            CHECK(src.feed(prompt.data() + start, end - start, start).ok());
            c.ids = src.cells;
            basalt::core::RunningState state;
            CHECK(src.running_state(src.state.position, true, state).ok());
            c.state_a.resize(state.head.size());
            std::memcpy(c.state_a.data(), state.head.data(), state.head.size());
        };
        capture(image.checkpoints.emplace_back(), 0, fork);
        capture(image.live, fork, 60000);
        CHECK(src.save_cells(image.kv, 60000).ok());
        h.rt->conversations->put_slot(std::move(image), 4);

        const uint64_t K = 1000 * h.sh->bytes_per_token;
        Runtime::BSlot& other = h.rt->bs[1];
        h.sh->refuse_above_kv = (mode == nothing_runs ? 50 : 110) * K;
        if (mode != nothing_runs) h.make_idle(1, 99.0, 60 * K, mode == idle_no_ram ? 400000 : 64);
        if (mode == waits || mode == short_match) {
            other.active = true;
            other.cached = false;
        }
        if (run.cached) h.make_idle(run.slot, 99.0, K);

        prompt.resize(40000);
        prompt[(size_t) fork] = 25;
        const auto read = [&](int tokens) {
            const std::string e = "prefill:" + std::to_string(run.slot) + ":" + std::to_string(tokens);
            return std::find(h.sh->events.begin(), h.sh->events.end(), e) != h.sh->events.end();
        };
        const auto ask = [&] {
            auto handle = h.rt->hold_prompt({prompt, false});
            h.rt->in_lines.push_back("BGEN " + std::to_string(run.slot) + " 2 #" + std::to_string(handle));
            CHECK(h.rt->dispatch() == Flow::next);
        };
        ask();
        if (mode == waits) {   // the other slot runs on; the branch and what the request's slot held are parked, its KV is back
            CHECK(dst.mounts == 0);
            CHECK(!read(39999));
            CHECK(!h.rt->bs[(size_t) run.slot].active);
            CHECK(h.sh->slot_kv_bytes[(size_t) run.slot] == 0);
            CHECK(other.active && !other.swapped);
            CHECK(h.sh->slot_kv_bytes[1] == 60 * K);
            CHECK(h.rt->conversations->size() == (run.cached ? 2u : 1u));
            other.active = false;
            h.sh->slot_kv_bytes[1] = 0;
            ask();
        }
        const bool mounted = mode == waits || mode == idle_leaves;
        CHECK(dst.mounts == (mounted ? 1 : 0));
        CHECK(read(mounted ? 9999 : 39999));
        CHECK(!read(mounted ? 39999 : 9999));
        if (mode == idle_leaves) {   // to RAM, beside the branch
            CHECK(!other.cached && h.sh->slot_kv_bytes[1] == 0);
            CHECK(h.rt->conversations->size() == 2);
        }
        if (mode == idle_short || mode == idle_no_ram) CHECK(other.cached && h.sh->slot_kv_bytes[1] == 60 * K);
        if (mode == short_match) CHECK(other.active && !other.swapped);
        if (!mounted) {   // the refused mount gave the slot's KV back: the prompt's room is backed again before it is read
            const auto& ev = h.sh->events;
            const std::string b = std::to_string(run.slot);
            const auto refused = std::find(ev.begin(), ev.end(), "refused:" + b);
            const auto prefill = std::find(refused, ev.end(), "prefill:" + b + ":39999");
            CHECK(refused != ev.end() && prefill != ev.end());
            CHECK(std::find_if(refused, prefill, [&](const std::string& e) { return e.rfind("kv_back:" + b + ":", 0) == 0; }) != prefill);
        }
        // BGEN leaves the final prompt token for decode, but for slot 0 its first window has run
        const size_t fed = prompt.size() - (run.slot == 0 ? 0 : 1);
        uint64_t hash = 0;
        for (size_t i = 0; i < fed; ++i) hash = PreemptSession::step(hash, prompt[i]);
        CHECK(dst.state.position == (int64_t) fed);
        CHECK(dst.state.hash == hash);
        if (g_fail != before) std::printf("  in case %d, slot %d, cached %d\n", (int) mode, run.slot, (int) run.cached);
    }
}
