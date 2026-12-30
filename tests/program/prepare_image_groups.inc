static void test_grouped_images(const std::filesystem::path& dir) {
    // Declining a triple consumes no rows. The serial first picture leaves a pair, which may itself be
    // accepted or declined. Check each offer separately from the embeddings actually consumed.
    enum class Accept { Triple, Pair, Neither };
    for (auto accept : {Accept::Triple, Accept::Pair, Accept::Neither}) {
        const auto file = dir / "adjacent_group.sve";
        write_sve(file, {{4, 41.0f}, {4, 42.0f}, {4, 43.0f}});
        std::vector<int64_t> ids(12, kImagePad);
        ids.push_back(4);
        Harness h;
        h.sess->image_groups = true;
        h.sess->decline_triple = accept == Accept::Pair;
        if (accept == Accept::Neither) h.sess->group_status = basalt::model::Status::NotImplemented;
        CHECK(h.run_geni(file, ids) == Flow::next);
        CHECK(h.sess->group_calls == (accept == Accept::Triple ? 1 : 2));
        CHECK(h.sess->grouped_text.empty() && h.sess->grouped_text_pos == -1 && !h.sess->grouped_stop_before);
        const auto& offers = h.sess->group_offers;
        CHECK(offers.size() == (accept == Accept::Triple ? 1u : 2u));
        for (size_t j = 0; j < offers.size(); ++j) {
            CHECK(offers[j].size() + j == 3);
            for (size_t i = 0; i < offers[j].size(); ++i) {
                const auto& e = offers[j][i];
                CHECK(e.pos == 4 * (int64_t) (i + j) && e.n_rows == 4 && e.first == 41.0f + (float) (i + j));
            }
        }
        const auto& serial = h.sess->embeds;
        const auto& order = h.sess->read_order;
        if (accept == Accept::Triple) {
            CHECK(order == std::vector<std::string>{"group"} && serial.empty());
        } else if (accept == Accept::Pair) {
            CHECK(order == std::vector<std::string>({"group", "image", "group"}) && serial.size() == 1);
        } else {
            CHECK(order == std::vector<std::string>({"group", "image", "group", "image", "image"}) && serial.size() == 3);
        }
        for (size_t i = 0; i < serial.size(); ++i)
            CHECK(serial[i].pos == 4 * (int64_t) i && serial[i].n_rows == 4 && serial[i].first == 41.0f + (float) i);
        CHECK(h.sess->decode_calls == 1);
    }

    // The serving layer offers a complete image, text, image span to the model. A model decline preserves the
    // canonical serial calls. An error consumes nothing and cannot leave a reusable live prompt.
    {
        const auto file = dir / "interleaved.sve";
        write_sve(file, {{400, 11.0f}, {400, 22.0f}});
        std::vector<int64_t> ids = {1};
        ids.insert(ids.end(), 400, kImagePad);
        ids.insert(ids.end(), 400, 7);
        ids.insert(ids.end(), 400, kImagePad);
        ids.push_back(4);
        for (const basalt::model::Status status : {basalt::model::Status::Ok,
                                                    basalt::model::Status::NotImplemented,
                                                    basalt::model::Status::Error,
                                                    basalt::model::Status::Refused}) {
            Harness h;
            h.opts.max_context = 2048;
            h.sess->image_groups = true;
            h.sess->group_status = status;
            const Flow result = h.run_geni(file, ids);
            CHECK(result == (status == basalt::model::Status::Error ? Flow::error : Flow::next));
            CHECK(h.sess->group_calls == 1 && h.sess->grouped_images.size() == 2);
            if (h.sess->grouped_images.size() == 2) {
                CHECK(h.sess->grouped_images[0].pos == 1 && h.sess->grouped_images[0].n_rows == 400 &&
                      h.sess->grouped_images[0].first == 11.0f);
                CHECK(h.sess->grouped_images[1].pos == 801 && h.sess->grouped_images[1].n_rows == 400 &&
                      h.sess->grouped_images[1].first == 22.0f);
            }
            CHECK(h.sess->grouped_text.size() == 400 &&
                  std::all_of(h.sess->grouped_text.begin(), h.sess->grouped_text.end(), [](int32_t v) { return v == 7; }));
            CHECK(h.sess->grouped_text_pos == 401);
            CHECK(!h.sess->grouped_stop_before);
            if (status == basalt::model::Status::Ok) {
                CHECK(h.sess->read_order == std::vector<std::string>({"text", "group"}));
                CHECK(h.sess->text_parts == std::vector<int>{1} && h.sess->decode_calls == 1);
            } else if (status == basalt::model::Status::NotImplemented) {
                CHECK(h.sess->read_order == std::vector<std::string>({"text", "group", "image", "text", "image"}));
                CHECK(h.sess->embeds.size() == 2 && h.sess->text_parts == std::vector<int>({1, 400}) &&
                      h.sess->decode_calls == 1);
                if (h.sess->embeds.size() == 2)
                    CHECK(h.sess->embeds[0].pos == 1 && h.sess->embeds[1].pos == 801);
            } else {
                CHECK(h.sess->read_order == std::vector<std::string>({"text", "group"}));
                CHECK(h.sess->text_parts == std::vector<int>{1} && h.sess->decode_calls == 0 && !h.rt->live_ok);
            }
        }
        // A model implementing only the original adjacent-picture method never gets non-adjacent rows.
        Harness adjacent;
        adjacent.opts.max_context = 2048;
        adjacent.sess->image_groups = true;
        adjacent.sess->adjacent_only = true;
        CHECK(adjacent.run_geni(file, ids) == Flow::next);
        CHECK(adjacent.sess->group_calls == 0 && adjacent.sess->embeds.size() == 2);
        CHECK(adjacent.sess->read_order == std::vector<std::string>({"text", "image", "text", "image"}));
        CHECK(adjacent.sess->text_parts == std::vector<int>({1, 400}) && adjacent.sess->decode_calls == 1);

        Harness cancelled;
        cancelled.opts.max_context = 2048;
        cancelled.sess->image_groups = true;
        cancelled.sess->halt_group = &cancelled.rt->stop_req;
        CHECK(cancelled.run_geni(file, ids) == Flow::next);
        CHECK(cancelled.sess->read_order == std::vector<std::string>({"text", "group"}));
        CHECK(!cancelled.sess->decode_calls && !cancelled.rt->live_ok);
    }

    // The shared serving loop offers even a short complete span. The model owns its width admission.
    {
        const auto file = dir / "interleaved_short.sve";
        write_sve(file, {{400, 21.0f}, {400, 23.0f}});
        std::vector<int64_t> ids;
        ids.insert(ids.end(), 400, kImagePad);
        ids.push_back(9);
        ids.insert(ids.end(), 400, kImagePad);
        ids.push_back(4);
        Harness h;
        h.opts.max_context = 1024;
        h.sess->image_groups = true;
        CHECK(h.run_geni(file, ids) == Flow::next);
        CHECK(h.sess->group_calls == 1 && h.sess->grouped_text == std::vector<int32_t>{9});
        CHECK(h.sess->grouped_text_pos == 400);
        CHECK(h.sess->grouped_images.size() == 2 && h.sess->grouped_images[0].pos == 0 &&
              h.sess->grouped_images[1].pos == 401);
        CHECK(h.sess->read_order == std::vector<std::string>{"group"} && h.sess->decode_calls == 1);
    }

    // A picture at the next checkpoint remains owned by the next interval and is fed exactly once there.
    {
        const auto file = dir / "interleaved_checkpoint.sve";
        write_sve(file, {{400, 31.0f}, {400, 32.0f}});
        std::vector<int64_t> ids;
        ids.insert(ids.end(), 400, kImagePad);
        ids.insert(ids.end(), 400, 8);
        ids.insert(ids.end(), 400, kImagePad);
        ids.push_back(4);
        Harness h(false, -1, 4);
        h.opts.max_context = 2048;
        h.opts.batch = 1;
        h.rt->bs.resize(1);
        h.rt->check_pool = 7;
        h.rt->check_bytes = 1;
        h.rt->conversations.emplace(0, 0);
        h.sess->interval = 800;
        h.sess->image_groups = true;
        CHECK(h.run_geni(file, ids) == Flow::next);
        CHECK(h.sess->group_calls == 1 && h.sess->grouped_stop_before);
        CHECK(h.sess->grouped_images.size() == 2 && h.sess->grouped_images[0].pos == 0 &&
              h.sess->grouped_images[1].pos == 800);
        CHECK(h.sess->grouped_text.size() == 400 &&
              std::all_of(h.sess->grouped_text.begin(), h.sess->grouped_text.end(), [](int32_t v) { return v == 8; }));
        CHECK(h.sess->grouped_text_pos == 400);
        CHECK(h.sess->read_order == std::vector<std::string>({"group", "image"}));
        CHECK(h.sess->embeds.size() == 1 && h.sess->embeds[0].pos == 800 &&
              h.sess->embeds[0].n_rows == 400 && h.sess->embeds[0].first == 32.0f);
        CHECK(h.sess->decode_calls == 1);
    }
}
