// The outgoing conversation's park with the RAM tier off: the writer's queue cap alone decides, and
// in auto mode a streamable model must reach the disk by streaming - the queue would drop its image.  A positive
// cap below the image's size refuses it exactly as a zero cap does.
void test_park_queue_refuses_streams(const std::string& dir, bool can_stream, int64_t queue_mib) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.disk_mib = 64;
        cfg.mode = ParkMode::Auto;
        cfg.queue_mib = queue_mib;
        cfg.can_stream = can_stream;
        EngineInstance e(cfg);
        e.run_gen(32, make_tokens(1024, 11));
        e.rt->bs.resize(1);
        CHECK(e.rt->park_current(0, 0));
        e.rt->disk.flush();
        const auto st = e.rt->disk.stats();
        if (can_stream) {
            CHECK(st.written == 1u && st.streamed == 1u);
            CHECK(e.sess->save_cells_calls == 0 && e.sess->cells_source_calls == 1);
        } else {
            CHECK(st.written == 0u && st.streamed == 0u);   // a copy-cells model's lever stays the queue cap
            CHECK(e.sess->save_cells_calls == 0 && e.sess->cells_source_calls == 0);
        }
    }
    remove_dir(dir);
}

// The same park with a RAM tier that admits the whole image: the queue cap - zero or merely smaller than the image -
// is not this park's route, so the RAM hit stands: nothing is captured for the queue and nothing is written from
// the session.
void test_park_ram_admits_keeps_ram(const std::string& dir, int64_t queue_mib) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.disk_mib = 64;
        cfg.mode = ParkMode::Auto;
        cfg.queue_mib = queue_mib;
        cfg.can_stream = true;
        EngineInstance e(cfg);
        e.run_gen(32, make_tokens(1024, 11));
        e.rt->bs.resize(1);
        e.rt->conversations.emplace(64u << 20, 4);
        e.rt->conversations->set_spill(true);
        CHECK(e.rt->park_current(0, 0));
        e.rt->disk.flush();
        const auto st = e.rt->disk.stats();
        CHECK(st.written == 0u && st.streamed == 0u);
        CHECK(e.rt->conversations->size() == 1u);
        CHECK(e.sess->save_cells_calls == 1 && e.sess->cells_source_calls == 0);
    }
    remove_dir(dir);
}

// A conversation leaving the slot for another one, at a queue cap below its size: the park goes to the RAM tier,
// and the RAM tier is what must hold it. Checked before the conversation is asked for again - the last one a slot
// ran can survive on its own, so a good ending alone would not show a park that never happened.
void test_second_conversation_parks_in_ram(const std::string& dir, int64_t queue_mib) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.disk_mib = 64;
        cfg.mode = ParkMode::Auto;
        cfg.queue_mib = queue_mib;
        cfg.can_stream = true;
        EngineInstance e(cfg);
        e.rt->conversations.emplace(64u << 20, 4);
        e.rt->conversations->set_spill(true);
        e.rt->bs.resize(1);
        const auto a = make_tokens(1024, 11);
        const auto reply_a = e.run_gen(32, a);
        const int64_t parked = (int64_t) e.rt->live.size();
        auto back = a;
        back.insert(back.end(), reply_a.begin(), reply_a.end());
        const auto extra = make_tokens(128, 7);
        back.insert(back.end(), extra.begin(), extra.end());
        e.run_gen(32, make_tokens(1024, 703));   // another prefix takes the slot: A's park is decided here
        CHECK(parked == 1055);
        CHECK(e.rt->conversations->size() == 1u);
        CHECK(e.rt->conversations->best(back, {}, 0).tokens == parked);   // the whole conversation, reply included
        CHECK(e.rt->disk.stats().written == 0u);
        CHECK(e.sess->cells_source_calls == 0);
        e.run_gen(32, back);
        CHECK(e.sess->restore_calls == 1);
        CHECK(e.sess->last_restored_pos == parked);   // the whole parked conversation, the reply included
        CHECK(e.rt->disk.stats().written == 0u);
    }
    remove_dir(dir);
}
