// Two stores open on one directory, as two processes are: each finds what the other wrote, and neither's clean-up
// removes a file the other refers to; a file neither refers to goes while both are open.
void shared_by_stores(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> xi, yi(9001);
    const SavedConversation x = shaped(kShapes[0], xi);
    for (size_t i = 0; i < yi.size(); ++i) yi[i] = (int32_t) (i * 11 + 5);
    const SavedConversation y = image(yi, {1000});
    const std::vector<int32_t> px = prompt_at(xi, xi.size()), py = prompt_at(yi, yi.size());
    const auto look_again = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1100)); };
    std::string orphan;
    {
        Store b;
        CHECK(b.open(dir, id, 1ull << 30, err));
        {
            Store a;
            CHECK(a.open(dir, id, 1ull << 30, err));
            CHECK(a.write(source(x), err));
            look_again();   // a store looks at what the others stored at most once a second
            const auto m = b.best(px.data(), px.size(), {}, 0);
            SavedConversation got;
            CHECK(m.tokens == (int64_t) xi.size() && b.load(m, got, err) && same_kv(got.kv, x.kv));
            // b's write runs its clean-up: a's files stay, and both conversations read back from either store
            CHECK(b.write(source(y), err));
            CHECK(files_of(dir, 0).size() == 2 && files_of(dir, 'b').size() == 4);
            look_again();
            for (Store* s : {&a, &b}) {
                const auto mx = s->best(px.data(), px.size(), {}, 0);
                const auto my = s->best(py.data(), py.size(), {}, 0);
                SavedConversation gx, gy;
                CHECK(mx.tokens == (int64_t) xi.size() && s->load(mx, gx, err) && same_kv(gx.kv, x.kv));
                CHECK(my.tokens == (int64_t) yi.size() && s->load(my, gy, err) && same_kv(gy.kv, y.kv));
            }
            // a block file nothing refers to, as a write cut short leaves it, and no write in progress: it goes
            const std::vector<std::string> blocks = files_of(dir, 'b');
            CHECK(!blocks.empty());
            if (blocks.empty()) return;
            orphan = blocks[0].substr(0, 18) + "00000000000000ab.bcs";
            std::FILE* f = basalt::platform::open_file_utf8(dir + "/" + orphan, "wb");
            CHECK(f != nullptr);
            if (f) { std::fputc(1, f); std::fclose(f); }
            std::vector<int32_t> small(300, 3);
            CHECK(b.write(source(image(small, {})), err));
            uint64_t sz = 0;
            CHECK(!basalt::platform::file_size(dir + "/" + orphan, sz));
        }
        // a has gone: every conversation is still whole after b's next clean-up
        std::vector<int32_t> other(300, 4);
        CHECK(b.write(source(image(other, {})), err));
        look_again();
        const auto mx = b.best(px.data(), px.size(), {}, 0);
        SavedConversation gx;
        CHECK(mx.tokens == (int64_t) xi.size() && b.load(mx, gx, err) && same_kv(gx.kv, x.kv));
    }
    remove_dir(dir);
}

// A conversation and its start as an earlier turn stored it, sharing the K/V blocks under the start (cut out by a load).
void conversation_and_start(const std::string& dir, uint64_t id, int32_t seed, SavedConversation& whole, SavedConversation& start) {
    std::vector<int32_t> ids(21001);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + (size_t) seed);
    whole = image(ids, {1000, 9001});
    std::string err;
    {
        Store c;
        CHECK(c.open(dir, id, 1ull << 30, err) && c.write(source(whole), err));
        const std::vector<int32_t> p = prompt_at(ids, 9001);
        const auto m = c.best(p.data(), p.size(), {}, 0);
        CHECK(m.tokens == 9001 && c.load(m, start, err));
    }
    remove_dir(dir);
}

bool loads_whole(Store& st, const SavedConversation& c) {
    const std::vector<int32_t> p = prompt_at(c.live.ids, c.live.ids.size());
    const auto m = st.best(p.data(), p.size(), {}, 0);
    SavedConversation got;
    std::string err;
    return m.tokens == (int64_t) c.live.ids.size() && st.load(m, got, err) && same_kv(got.kv, c.kv);
}

// Two stores on one directory, the second with only a conversation's start in its index when the first continues it: what
// the second removes leaves the continued one whole.
void continued_by_another_store(const std::string& dir, uint64_t id) {
    std::string err;
    SavedConversation whole, start;
    conversation_and_start(dir + "-cut", id, 3, whole, start);
    {
        Store a, b;
        CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(start), err));
        CHECK(b.open(dir, id, 1ull << 30, err));
        CHECK(a.write(source(whole), err));
        CHECK(b.write(source(image(std::vector<int32_t>(300, 3), {})), err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));   // a store looks at the directory once a second
        CHECK(loads_whole(a, whole) && loads_whole(b, whole));
    }
    remove_dir(dir);
}

// A full directory whose conversations another open store wrote: a write evicts the least recently used ones and their
// files, keeps the newer ones, and is itself kept.
void full_of_another_stores(const std::string& dir, uint64_t id) {
    std::string err;
    const auto convo = [](int32_t seed) {
        std::vector<int32_t> ids(9001);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 5 + (size_t) seed);
        return image(ids, {1000});
    };
    const SavedConversation one = convo(1), two = convo(2), three = convo(3), four = convo(4);
    {
        Store a, b;
        CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(one), err));
        const uint64_t each = dir_bytes(dir);
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));   // apart in the files' times
        CHECK(a.write(source(two), err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(a.write(source(three), err));
        const uint64_t budget = each * 3 + each / 2;
        CHECK(b.open(dir, id, budget, err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(b.write(source(four), err));
        CHECK(b.stats().evicted == 1);
        CHECK(dir_bytes(dir) <= budget);
        CHECK(loads_whole(b, four) && loads_whole(b, three) && loads_whole(b, two) && !loads_whole(b, one));
    }
    remove_dir(dir);
}

// While another store writes, a store under its budget's pressure removes no file the write may be about to refer to, and
// evicts no more than it would otherwise.
void full_while_another_writes(const std::string& dir, uint64_t id) {
    std::string err;
    SavedConversation whole, start;
    conversation_and_start(dir + "-cut", id, 11, whole, start);
    std::vector<int32_t> later(9001, 5);
    const SavedConversation kept = image(later, {1000});
    {
        Store a, b;
        CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(start), err));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(a.write(source(kept), err));
        const uint64_t full = dir_bytes(dir);
        std::atomic<bool> writing{false}, go{false};
        ConversationSource src = source(whole);
        for (auto& layer : src.kv)
            for (auto& part : layer.parts)
                if (part.read)
                    part.read = [read = part.read, &writing, &go](uint64_t o, uint8_t* d, uint64_t n) {
                        writing = true;
                        while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        return read(o, d, n);
                    };
        bool ok = false;
        std::string werr;
        std::thread w([&] { ok = a.write(src, werr); });
        // the source is read before the write takes the lock when its blocks are hashed first: let the first pass through
        while (!writing) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(b.open(dir, id, full - 1, err));   // over its budget at once: evicts the start's conversation
        CHECK(b.stats().evicted == 1 && loads_whole(b, kept));
        go = true;
        w.join();
        CHECK(ok);
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(loads_whole(a, whole));
    }
    remove_dir(dir);
}

// A failed picture-key allocation must leave the live reply ready to trim again.
void retry_after_picture_trim_failure(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    SavedConversation original = shaped({307, {204}, 0}, ids);
    original.live.imgs = {{10, 1}, {260, 2}};
    original.checkpoints.front().imgs = {{10, 1}};
    const auto& checkpoint = original.checkpoints.front();
    auto retry = original;
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        bool failed = false;
        {
            auto held = ConversationStoreFixture::hold_writer(st);
            picture_allocations_until_failure = 2;   // validation filters the same keys before the trim does
            try {
                st.put(std::move(retry), 1ull << 30);
            } catch (const std::bad_alloc&) {
                failed = true;
            }
            CHECK(failed && picture_allocations_until_failure == 0);
            picture_allocations_until_failure = 0;
            CHECK(st.queued_bytes() == 0 && st.stats().files == 0);
            CHECK(retry.live.ids == ids && retry.live.imgs == original.live.imgs &&
                  same_state(retry.live, original.live) && same_kv(retry.kv, original.kv));
            CHECK(retry.checkpoints.size() == 1 && retry.checkpoints.front().ids == checkpoint.ids &&
                  retry.checkpoints.front().imgs == checkpoint.imgs && same_state(retry.checkpoints.front(), checkpoint));
        }
        CHECK(st.put(std::move(retry), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1 && st.holds(checkpoint.ids, checkpoint.imgs, original.adapter));
    }
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        const auto p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), original.live.imgs, original.adapter);
        CHECK(st.holds(checkpoint.ids, checkpoint.imgs, original.adapter));
        SavedConversation got;
        CHECK(m.tokens == 204 && st.load(m, got, err));
        CHECK(got.live.ids == checkpoint.ids && got.live.imgs == checkpoint.imgs && same_state(got.live, checkpoint));
        CHECK(got.kv.size() == original.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < original.kv.size(); ++i) {
            CHECK(prefix_of(got.kv[i].k, original.kv[i].k) && prefix_of(got.kv[i].v, original.kv[i].v));
        }
    }
    remove_dir(dir);
}
