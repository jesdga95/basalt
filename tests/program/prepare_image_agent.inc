    // 15. An agent keeps its last three screenshots: with every new one a text takes the place of the oldest, and the prompt
    // parts from the one before in that screenshot's message, far in front of the last picture. The read goes on there, less
    // than --prompt-cache-root tokens before the change, not behind the system prompt. A chat that keeps its pictures has no
    // stop of this kind.
    for (const auto& [keep, text] : {std::pair{3, 200}, {3, 30}, {99, 200}}) {
        const auto file = dir / "agent.sve";
        Harness h(/*mixed=*/false, -1, /*prompt_cache=*/6);
        h.opts.max_context = 4096;
        h.opts.batch = 1;
        h.opts.prompt_cache_root = 100;
        h.opts.turn_token = 3;
        h.opts.reply_role_token = 4;
        h.rt->bs.resize(1);
        h.rt->check_pool = 12;
        h.rt->check_bytes = 1;
        h.sess->lag = 1;
        for (int step = 1; step <= 12; ++step) {
            std::vector<int64_t> ids(122, 1), at;              // the system prompt; where each screenshot's message begins
            ids.front() = 3;
            std::vector<Media> media;
            for (int i = 1; i <= step; ++i) {
                at.push_back((int64_t) ids.size());
                const bool kept = i > step - keep;
                if (kept) media.push_back({(uint64_t) (0xA0 + i), 1, 50, (float) i, false});
                ids.insert(ids.end(), {3, 5});
                ids.insert(ids.end(), kept ? 50 : 1, kept ? kImagePad : 8);
                ids.insert(ids.end(), {3, 4});
                if (i < step) ids.insert(ids.end(), (size_t) text, 9);   // the reply
            }
            write_media(file, media);
            h.sess->restored.clear();
            CHECK(h.run_geni(file, ids) == Flow::next);
            const auto strides = std::count_if(h.rt->checks.begin(), h.rt->checks.end(),
                                               [](const auto& c) { return c.source == basalt::core::ConversationCheckpoint::kPeriodic; });
            if (step <= keep) {
                CHECK(h.sess->restored.empty() && strides == 0);
                continue;
            }
            const int64_t changed = at[(size_t) (step - keep - 1)];
            CHECK(h.sess->restored.size() == 1 && h.sess->restored[0] <= changed && changed - h.sess->restored[0] < 100);
            CHECK(strides <= 4);
        }
    }
