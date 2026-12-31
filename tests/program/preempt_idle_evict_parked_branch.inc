// The `BWAIT <slot>` lines on stdout, which goes to a file while the parked branch is tested.
int waits_answered(int slot) {
    std::fflush(stdout);
    std::fseek(stdout, 0, SEEK_SET);
    const std::string want = "BWAIT " + std::to_string(slot) + "\n";
    int found = 0;
    for (char line[4096]; std::fgets(line, sizeof line, stdout);) found += want == line;
    std::fseek(stdout, 0, SEEK_END);
    return found;
}

// The fork of test_parked_branch_longer_than_prompt, in a pool that holds the prompt beside another slot's 60k but not the whole parked branch.
void test_parked_branch_past_the_pool() {
    enum Case { waits, idle_waits, idle_leaves, idle_second, idle_short, idle_no_ram, idle_not_beside, idle_expires,
                idle_short_expires, idle_not_beside_own, idle_then_error, nothing_runs, short_match };
    // the request's slot, whether it holds another conversation, and whether a refused mount leaves it its KV
    struct Run { Case mode; int slot; bool cached = false, keeps_kv = false; };
    const Run runs[] = {{waits, 3}, {waits, 3, true}, {waits, 0}, {waits, 0, true}, {waits, 3, false, true}, {waits, 0, true, true},
                        {idle_waits, 3}, {idle_leaves, 3}, {idle_leaves, 0}, {idle_second, 3}, {idle_short, 3}, {idle_no_ram, 3},
                        {idle_not_beside, 3}, {idle_not_beside, 0}, {idle_expires, 3}, {idle_short_expires, 3},
                        {idle_not_beside_own, 3, true}, {idle_not_beside_own, 0, true}, {idle_then_error, 3}, {nothing_runs, 3},
                        {short_match, 3}};
    for (const Run& run : runs) {
        const Case mode = run.mode;
        const int before = g_fail;
        // idle_short is below the minimum either tier keeps, idle_no_ram over the RAM tier's budget, idle_not_beside over
        // it together with the parked branch; idle_second has a smaller idle conversation that fits, idle_waits one that does
        // not, beside a running slot. idle_not_beside_own fits beside the branch, but not beside what the request's slot held too;
        // in idle_then_error the mount that follows a refusal fails for another reason
        const bool two = mode == idle_second || mode == idle_waits, waiting = mode == waits || mode == idle_waits;
        const bool own = mode == idle_not_beside_own, expires = mode == idle_expires || mode == idle_short_expires;
        const bool stays = mode == idle_short || mode == idle_no_ram || mode == idle_not_beside || own || mode == idle_second;
        const bool small = mode == idle_no_ram || mode == idle_not_beside || mode == idle_expires || own || two;
        Harness h(4, (small ? 1ull : 64ull) << 20, mode == idle_short || mode == idle_short_expires ? 1000 : 1);
        h.sh->copies = true;
        h.sh->gives_back = !run.keeps_kv;
        h.sh->errs_after_refusal = mode == idle_then_error;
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
        h.sh->refuse_above_kv = (mode == nothing_runs ? 50 : two ? 135 : 110) * K;
        if (mode != nothing_runs) h.make_idle(1, 99.0, 60 * K, mode == idle_no_ram ? 400000 : own ? 40000 : small ? 60000 : 64);
        if (two) h.make_idle(2, 99.0, 30 * K, mode == idle_waits ? 60000 : 64);
        if (expires) {
            h.rt->o.conversation_idle_seconds = 1;
            other.idle_wall = Clock::now() - std::chrono::seconds(5);
        }
        if (waiting || mode == short_match) other.active = true, other.cached = false;
        if (run.cached) h.make_idle(run.slot, 99.0, K, own ? 30000 : 64);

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
        const int answered = waits_answered(run.slot);
        ask();
        CHECK(waits_answered(run.slot) == answered + (waiting ? 1 : 0));
        if (waiting) {   // asked again too early, it waits again
            ask();
            CHECK(waits_answered(run.slot) == answered + 2);
            // the other slot runs on; the branch and what the request's slot held are parked, its KV is back
            CHECK(dst.mounts == 0 && !read(39999));
            CHECK(!h.rt->bs[(size_t) run.slot].active && h.sh->slot_kv_bytes[(size_t) run.slot] == 0);
            CHECK(other.active && !other.swapped);
            CHECK(h.sh->slot_kv_bytes[1] == 60 * K);
            CHECK(h.rt->conversations->size() == (run.cached ? 2u : 1u));
            other.active = false;
            h.sh->slot_kv_bytes[1] = 0;
            ask();
            CHECK(waits_answered(run.slot) == answered + 2);
        }
        const bool mounted = waiting || mode == idle_leaves || mode == idle_second || expires;
        CHECK(dst.mounts == (mounted ? 1 : 0));
        CHECK(read(mounted ? 9999 : 39999) && !read(mounted ? 39999 : 9999));
        if (mode == idle_leaves || expires) CHECK(!other.cached && h.sh->slot_kv_bytes[1] == 0);
        if (two) CHECK(h.rt->bs[2].cached == (mode == idle_waits) && h.sh->slot_kv_bytes[2] == (mode == idle_waits ? 30 * K : 0));
        // in RAM beside the branch: the idle conversation that left, or what the request's slot held
        if (mode == idle_leaves || mode == idle_second || own) CHECK(h.rt->conversations->size() == 2);
        if (stays) CHECK(other.cached && h.sh->slot_kv_bytes[1] == 60 * K && !h.rt->park_refused(1));   // and can be parked later
        if (mode == short_match) CHECK(other.active && !other.swapped);
        // a refused mount gave the slot's KV back: what is read has to be backed again first
        const auto seen = [&](const char* what) {
            return std::count(h.sh->events.begin(), h.sh->events.end(), what + std::to_string(run.slot));
        };
        CHECK(seen("refused:") > 0 && seen("unbacked:") == 0);
        // BGEN leaves the final prompt token for decode, but for slot 0 its first window has run
        const size_t fed = prompt.size() - (run.slot == 0 ? 0 : 1);
        uint64_t hash = 0;
        for (size_t i = 0; i < fed; ++i) hash = PreemptSession::step(hash, prompt[i]);
        CHECK(dst.state.position == (int64_t) fed);
        CHECK(dst.state.hash == hash);
        if (g_fail != before)
            std::fprintf(stderr, "  in case %d, slot %d, cached %d, keeps_kv %d\n", (int) mode, run.slot, (int) run.cached, (int) run.keeps_kv);
    }
}
