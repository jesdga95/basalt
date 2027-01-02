// EYIELD ends an encode after the picture or group under way; the rest is asked for again.
static void test_encode_yields(const std::filesystem::path& dir) {
    const auto image = dir / "yield.bin";
    std::ofstream(image, std::ios::binary).put('x');
    const auto out = [&](int i) { return dir / ("yield" + std::to_string(i) + ".sve"); };
    Harness h;
    std::ostringstream command;
    command << "ENC";
    for (int i = 0; i < 3; ++i) command << ' ' << image << ' ' << out(i);
    h.rt->in_lines = {"EYIELD"};
    CHECK(h.rt->enc_command(command.str()));
    CHECK(h.sess->image_encodes == 1 && h.rt->in_lines.empty());
    CHECK(std::filesystem::exists(out(0)) && !std::filesystem::exists(out(1)));
    CHECK(h.rt->enc_command(command.str()));
    CHECK(h.sess->image_encodes == 4 && std::filesystem::exists(out(2)));

    h.sess->video_groups = 3;
    std::ostringstream video;
    video << "ENCV " << image << ' ' << out(3);
    const uintmax_t record = 5 * sizeof(int32_t) + kEmbd * sizeof(float);
    h.rt->in_lines = {"EYIELD"};
    CHECK(h.rt->enc_command(video.str()));
    CHECK(std::filesystem::file_size(out(3)) == record);
    CHECK(h.rt->enc_command(video.str() + " from=1"));
    CHECK(std::filesystem::file_size(out(3)) == 3 * record);
    CHECK(h.sess->video_from == std::vector<int>({0, 1}));

    // A resume needs the exact prefix of completed groups. Never publish only the suffix.
    std::ostringstream missing;
    missing << "ENCV " << image << ' ' << out(4) << " from=1";
    CHECK(h.rt->enc_command(missing.str()));
    CHECK(!std::filesystem::exists(out(4)));
    std::filesystem::resize_file(out(3), record - 1);
    CHECK(h.rt->enc_command(video.str() + " from=1"));
    CHECK(std::filesystem::file_size(out(3)) == record - 1);
    CHECK(h.rt->enc_command(video.str()));
    CHECK(std::filesystem::file_size(out(3)) == 3 * record);
    CHECK(h.rt->enc_command(video.str() + " from=1"));
    CHECK(std::filesystem::file_size(out(3)) == 3 * record);
}
