// tests/program/prepare_image_test_harness.hpp - fake session, model, and harness for prepare_image_test.cpp
#pragma once

#include "session_runtime.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int32_t kEos = 2;
constexpr int32_t kImagePad = 10;
constexpr int32_t kVideoPad = 11;
constexpr int32_t kEmbd = 4;

struct RecordedEmbed {
    int64_t pos = 0;
    int n_rows = 0;
    float first = 0.0f;
    int total_tokens = 0;
};

struct ImageError {};

struct FakeSession final : basalt::model::ModelSession {
    int fold = 1;
    int prompt_fold_window() const override { return fold; }
    bool prompt_fold_with_company() const override { return fold > 1; }
    bool mixed = false, as_text = false;
    std::vector<RecordedEmbed> embeds;
    std::vector<RecordedEmbed> mixed_spans;
    int prefill_calls = 0;
    int decode_calls = 0;
    std::vector<int> text_parts;
    int pass_callbacks = 0;
    int image_begins = 0, image_dones = 0, image_encodes = 0;
    bool throw_image = false, throw_image_begin = false;
    bool image_groups = false;
    bool adjacent_only = false;
    std::atomic<bool>* halt_group = nullptr;
    basalt::model::Status group_status = basalt::model::Status::Ok;
    int group_calls = 0;
    std::vector<RecordedEmbed> grouped_images;
    std::vector<std::vector<RecordedEmbed>> group_offers;
    bool decline_triple = false;
    std::vector<int32_t> grouped_text;
    std::vector<std::string> read_order;
    int64_t grouped_text_pos = -1;
    bool grouped_stop_before = false;

    int grid = 0;
    int64_t media_cut = -1;
    std::optional<int64_t> fixed_prompt_prefix_cut(int64_t from, int64_t before) const override {
        if (media_cut <= from || media_cut > before) return std::nullopt;
        return media_cut;
    }
    int64_t lag = 0, interval = 0;
    std::vector<int64_t> saved, restored;

    bool document_checkpoints() const override { return lag == 0; }
    int prefill_window_rows() const override { return grid; }
    int64_t checkpoint_lag_rows() const override { return lag; }
    int64_t prompt_checkpoint_rows() const override { return interval; }
    size_t running_bytes() const override { return lag > 0 ? 1 : 0; }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& state) override {
        if (save) saved.push_back(pos);
        state.head = {1};
        return {};
    }

    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override {
        // running_state also handles size probes. Only this callback confirms a mount.
        restored.push_back(pos);
        if (pos == 8192) CHECK(head && head[0] == 1);
        return {};
    }

    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override { return {}; }
    bool prefill_mixed_images() const override { return mixed; }
    bool prefill_pictures_as_text() const override { return as_text; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }

    basalt::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos,
                                             basalt::model::ImageGrid, const basalt::model::PrefillCallbacks& cb) override {
        ++prefill_calls;
        read_order.push_back("image");
        embeds.push_back({pos, n_rows, rows && n_rows > 0 ? rows[0] : 0.0f, cb.total_tokens});
        return {};
    }

    bool prefill_image_groups() const override { return image_groups; }
    basalt::model::Result prefill_image_group(const basalt::model::PrefillImageSpan* images, int n_images,
                                              const basalt::model::PrefillCallbacks& callbacks) override {
        return record_group(images, n_images, callbacks, nullptr);
    }
    basalt::model::Result prefill_image_text_pair(const basalt::model::PrefillImageSpan* images,
                                                  const basalt::model::PrefillTextSpan& text,
                                                  const basalt::model::PrefillCallbacks& callbacks) override {
        if (adjacent_only) return ModelSession::prefill_image_text_pair(images, text, callbacks);
        return record_group(images, 2, callbacks, &text);
    }
    basalt::model::Result record_group(const basalt::model::PrefillImageSpan* images, int n_images,
                                       const basalt::model::PrefillCallbacks& callbacks,
                                       const basalt::model::PrefillTextSpan* text) {
        ++group_calls;
        read_order.push_back("group");
        grouped_images.clear();
        for (int i = 0; i < n_images; ++i)
            grouped_images.push_back({images[i].pos, images[i].n_rows,
                                      images[i].rows && images[i].n_rows ? images[i].rows[0] : 0.0f});
        group_offers.push_back(grouped_images);
        grouped_text.clear();
        grouped_text_pos = text ? text->pos : -1;
        grouped_stop_before = text && text->stop_before_next_image;
        if (text) grouped_text.assign(text->tokens, text->tokens + text->n_tokens);
        if (halt_group) {
            *halt_group = true;
            CHECK(callbacks.stop && callbacks.stop());
        }
        if (decline_triple && n_images == 3) return {basalt::model::Status::NotImplemented, "declined triple"};
        return {group_status, group_status == basalt::model::Status::Ok ? "" : "test result"};
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& req) override {
        ++prefill_calls;
        read_order.push_back("text");
        text_parts.push_back(req.n_tokens);
        if (req.checkpoint) {
            CHECK(req.pos == 0 && req.n_tokens == 40960);
            ++pass_callbacks;
        }
        for (int i = 0; i < req.n_images; ++i) {
            const auto& sp = req.images[i];
            mixed_spans.push_back({sp.pos, sp.n_rows, sp.rows && sp.n_rows > 0 ? sp.rows[0] : 0.0f});
        }
        return {};
    }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& req) override {
        ++decode_calls;
        if (req.next_token) *req.next_token = kEos;
        return {};
    }

    void images_begin(const std::vector<ImageKvHold>&) override {
        ++image_begins;
        if (throw_image_begin) throw ImageError{};
    }
    void images_done() override { ++image_dones; }
    basalt::model::Result encode_image(const uint8_t*, size_t, std::vector<float>& rows, int& n_rows,
                                       basalt::model::ImageGrid& grid) override {
        ++image_encodes;
        if (throw_image) throw ImageError{};
        rows.assign(kEmbd, 3.0f);
        n_rows = 1;
        grid = {1, 1};
        return {};
    }

    int video_groups = 0;
    std::vector<int> video_from;   // each encode_video call's first group
    bool reads_video() const override { return video_groups > 0; }
    basalt::model::Result encode_video(const std::string&, double, int, int from,
                                       const std::function<VideoNext(const std::vector<float>&, int)>& group, int& groups,
                                       basalt::model::ImageGrid& grid, std::vector<double>& times) override {
        video_from.push_back(from);
        for (int g = from; g < video_groups; ++g)
            if (group(std::vector<float>(kEmbd, (float) g), 1) != VideoNext::Go && g + 1 < video_groups)
                return {basalt::model::Status::Error, "stopped"};
        groups = video_groups;
        grid = {1, 1};
        times.assign((size_t) groups, 0.0);
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.n_vocab = 64;
        d.n_embd = kEmbd;
    }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    FakeSession* sess = nullptr;
    std::unique_ptr<SessionRuntime> rt;

    explicit Harness(bool mixed = false, int64_t video_pad = -1, int prompt_cache = 0) {
        opts.max_context = 256;
        opts.prompt_cache = prompt_cache;
        opts.vision = true;
        opts.image_pad_id = kImagePad;
        opts.video_pad_id = video_pad;
        opts.eos_ids = {kEos};
        started.model = std::make_unique<FakeModel>();
        auto s = std::make_unique<FakeSession>();
        s->mixed = mixed;
        sess = s.get();
        started.sessions.push_back(std::move(s));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->policy.emplace(1, 0.03, false, false);
        rt->conversations = basalt::core::ConversationCache(1 << 20, 4);
        rt->solo_slot = rt->admit_slot = -1;   // as dispatch() leaves them for a request in no slot
    }

    Flow run_geni(const std::filesystem::path& path, const std::vector<int64_t>& ids) {
        std::string line = "GENI 1 " + path.string() + " ";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) line.push_back(',');
            line += std::to_string(ids[i]);
        }
        rt->line = std::move(line);
        SessionRequest req(*rt);
        return req.execute();
    }
};

}  // namespace
