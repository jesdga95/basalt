// tests/program/prepare_image_test.cpp - SessionRequest::prepare_image and prompt read over contiguous image pads
// (CPU only): adjacent images without a separator token succeed in both legacy .sve and SVM1 manifest formats and
// across mixed-image prefill, while pad-count mismatches, extra records, mixed pad types, and trailing pads fail; a
// picture sent by its name alone is read from the conversation that holds it, and asked for where none does.
#include "session_runtime.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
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

void write_sve(const std::filesystem::path& path, const std::vector<std::pair<int32_t, float>>& records) {
    std::ofstream out(path, std::ios::binary);
    for (const auto& [n_rows, val] : records) {
        const int32_t hdr[5] = {kEmbeddingsMagic, n_rows, 0, 0, kEmbd};
        out.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
        std::vector<float> rows((size_t) n_rows * (size_t) kEmbd, val);
        out.write(reinterpret_cast<const char*>(rows.data()), (std::streamsize) (rows.size() * sizeof(float)));
    }
}

/// A picture or video as the server sends it: its head, then its records, or (`named`) the head alone.
struct Media {
    uint64_t id;
    int32_t parts, rows;
    float val;
    bool named;
};

void write_media(const std::filesystem::path& path, const std::vector<Media>& media) {
    std::ofstream out(path, std::ios::binary);
    for (const Media& m : media) {
        MediaHead head;
        head.magic = kMediaMagic;
        head.parts = m.parts;
        head.rows = m.named ? m.rows : 0;
        head.id = m.id;
        out.write(reinterpret_cast<const char*>(&head), sizeof head);
        for (int32_t part = 0; !m.named && part < m.parts; ++part) {
            const int32_t hdr[5] = {kEmbeddingsMagic, m.rows, 0, 0, kEmbd};
            out.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
            const std::vector<float> rows((size_t) m.rows * (size_t) kEmbd, m.val + (float) part);
            out.write(reinterpret_cast<const char*>(rows.data()), (std::streamsize) (rows.size() * sizeof(float)));
        }
    }
}

void write_manifest(const std::filesystem::path& path, const std::vector<std::string>& handles) {
    std::ofstream out(path, std::ios::binary);
    out << "SVM1\n";
    for (const std::string& h : handles) out << h << "\n";
}

std::string put_block(SessionRuntime& rt, int n_rows, float val, uint64_t hash) {
    Block b;
    b.n_rows = n_rows;
    b.hash = hash;
    b.rows = std::make_shared<std::vector<float>>((size_t) n_rows * (size_t) kEmbd, val);
    return rt.media_cache.put(std::move(b));
}

#include "prepare_image_groups.inc"

}  // namespace

#include "prepare_image_yield.inc"

int main() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "basalt_prepare_image_test";
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{dir};

    // The shared reader asks the model for a complete text cut before the first picture. An explicit interval,
    // no spare checkpoint, a model that declines or multiple slots leave the original partition alone.
    for (int mode = 0; mode < 5; ++mode) {
        Harness h(false, -1, 4);
        h.opts.max_context = 32768;
        h.opts.batch = mode == 4 ? 2 : 1;
        h.opts.prompt_cache_every = mode == 1 ? 16384 : 0;
        h.rt->bs.resize(1);
        h.rt->check_pool = mode == 2 ? 4 : 7;
        h.rt->check_bytes = 1;
        h.rt->conversations.emplace(0, 0);
        h.sess->lag = 1;
        h.sess->media_cut = mode == 3 ? -1 : 8192;
        const auto file = dir / "text_cut.sve";
        write_media(file, {{0xA1, 1, 3, 1.0f, false}});
        std::vector<int64_t> ids(9251, 1);
        ids.insert(ids.end(), {kImagePad, kImagePad, kImagePad, 4, 5});
        CHECK(h.run_geni(file, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1 && h.sess->embeds.size() == 1);
        CHECK(std::count(h.sess->saved.begin(), h.sess->saved.end(), 8192) == (mode == 0 ? 1 : 0));
        int cuts = 0;
        for (const auto& c : h.rt->checks) {
            if (c.ids.size() != 8192) continue;
            ++cuts;
            CHECK(c.imgs.empty() && c.source == basalt::core::ConversationCheckpoint::kPeriodic);
        }
        CHECK(cuts == (mode == 0 ? 1 : 0));
    }

    // The reply before a changed first image comes back with "ab" in one piece. Save an actual media-free cut,
    // park the old image behind it, then restore the cut when the new image's rows arrive.
    {
        const auto file = dir / "changed_first.sve";
        Harness original(false, -1, 4);
        original.opts.max_context = 32768;
        original.opts.batch = 1;
        original.rt->bs.resize(1);
        original.rt->check_pool = 7;
        original.rt->check_bytes = 1;
        original.rt->conversations.emplace(0, 0);
        original.sess->lag = 1;
        original.sess->media_cut = 8192;
        std::vector<int64_t> ids(8189, 8);
        ids[0] = 7;
        ids.insert(ids.end(), {1, 2, 5, kImagePad, kImagePad, 8, 6});
        write_media(file, {{0xA1, 1, 2, 1.0f, false}});
        CHECK(original.run_geni(file, ids) == Flow::next);
        CHECK(original.sess->decode_calls == 1 && original.rt->req_imgs.size() == 1);
        basalt::core::SavedConversation s;
        s.live.ids.assign(ids.begin(), ids.end());
        s.live.imgs = original.rt->req_imgs;
        s.live.state_a.resize(1, 0x55);
        basalt::core::ConversationCheckpoint root;
        root.source = basalt::core::ConversationCheckpoint::kRoot;
        root.ids = {7};
        root.state_a.resize(1, 0x77);
        s.checkpoints.push_back(root);
        for (const auto& c : original.rt->checks) {
            if (c.ids.size() == 8192 && c.imgs.empty() && c.source == basalt::core::ConversationCheckpoint::kPeriodic)
                s.checkpoints.push_back(c);
        }
        CHECK(s.checkpoints.size() == 2);

        Harness h(false, -1, 4);
        h.opts.max_context = 32768;
        h.opts.batch = 1;
        h.sess->lag = 1;
        h.rt->check_pool = 7;
        h.rt->check_bytes = 1;
        std::string terr;
        CHECK(h.rt->text_tokenizer.load(R"({"a":1,"b":2,"ab":3,"\n":5,"c":6,"<sys>":7,"hi":8})", "", "[1,1,1,1,1,1,1,1,1]", terr));
        CHECK(h.rt->conversations->put(std::move(s)));
        ids.erase(ids.begin() + 8189);
        ids[8189] = 3;
        write_media(file, {{0xC3, 1, 2, 0.0f, true}});
        CHECK(h.run_geni(file, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0 && h.sess->decode_calls == 0 && h.sess->restored.empty());
        CHECK(h.rt->req_imgs.size() == 1 && h.rt->req_imgs[0].start == 8191);
        const auto fresh = h.rt->req_imgs;
        CHECK(h.rt->conversations->best(std::vector<int32_t>(ids.begin(), ids.end()), fresh, 0).tokens == 1);
        write_media(file, {{0xC3, 1, 2, 2.0f, false}});
        CHECK(h.run_geni(file, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1 && h.sess->embeds.size() == 1);
        CHECK(std::count(h.sess->restored.begin(), h.sess->restored.end(), 8192) == 1);
        CHECK(h.rt->req_imgs.size() == 1 && h.rt->req_imgs[0].start == 8192);
        CHECK(fresh.size() == 1 && h.rt->req_imgs.size() == 1 && original.rt->req_imgs.size() == 1 &&
              h.rt->req_imgs[0].hash == fresh[0].hash && fresh[0].hash != original.rt->req_imgs[0].hash);
        CHECK(h.sess->embeds.size() == 1 && h.sess->embeds[0].pos == 8192 &&
              h.sess->embeds[0].n_rows == 2 && h.sess->embeds[0].first == 2.0f);
    }

    // A text document keeps the same cuts with either setting. Without a callback, a model cannot
    // hand off an intermediate state for transfer. The final question never receives the callback.
    for (bool enabled : {false, true}) {
        Harness h(false, -1, 4);
        CHECK(!h.opts.late_edit_checkpoint);
        h.opts.late_edit_checkpoint = enabled;
        h.opts.max_context = 65536;
        h.opts.batch = 1;
        h.opts.prompt_cache_root = 256;
        h.opts.turn_token = 3;
        h.rt->bs.resize(1);
        h.rt->check_pool = 5;
        h.rt->conversations.emplace(0, 0);
        CHECK(h.rt->text_tokenizer.load(R"({"a":1,"?":5,"\n":6})", "", "[1,1,1,1,1,1,1]", h.err));
        h.rt->line = "GEN 1 temperature=0 1,3";
        for (int i = 2; i < 40959; ++i) h.rt->line += ",1";
        h.rt->line += ",6,1,1,1,5,4";
        SessionRequest req(*h.rt);
        CHECK(req.execute() == Flow::next);
        CHECK(h.sess->text_parts == std::vector<int>({40960, 4}));
        CHECK(h.sess->pass_callbacks == (enabled ? 1 : 0));
    }

    // A retained window can save behind a completed read. Both settings preserve the turn checkpoint
    // and the prefill calls. Explicit intervals have their own cuts and take precedence.
    enum class Mode { Off, On, Periodic, NoRoom, Tier, Device, Auto, Split, Reproducible, LowRam };
    for (Mode mode : {Mode::Off, Mode::On, Mode::Periodic, Mode::NoRoom, Mode::Tier, Mode::Device, Mode::Auto,
                      Mode::Split, Mode::Reproducible, Mode::LowRam}) {
        Harness h(false, -1, 4);
        h.opts.late_edit_checkpoint = mode != Mode::Off;
        h.opts.max_context = 32768;
        h.opts.batch = 1;
        h.opts.turn_token = 3;
        h.opts.reply_role_token = 4;
        h.opts.kv_host_vmm = mode != Mode::Device;
        h.opts.kv_host_vmm_auto = mode == Mode::Auto;
        h.opts.prompt_cache_every = mode == Mode::Periodic ? 2048 : 0;
        h.opts.reproducible = mode == Mode::Reproducible;
        h.opts.conversation_cache_min_free_mib = mode == Mode::LowRam ? INT32_MAX : 0;
        h.rt->bs.resize(1);
        h.rt->check_pool = mode == Mode::NoRoom ? 4 : 7;
        h.rt->check_bytes = 1;
        if (mode != Mode::Tier) h.rt->conversations.emplace(0, 0);
        h.sess->lag = 2048;
        h.sess->grid = mode == Mode::Split ? 0 : 2048;
        h.sess->interval = h.opts.prompt_cache_every;
        h.rt->line = "GEN 1 temperature=0 1,3";
        for (int i = 2; i < 9214; ++i) h.rt->line += ",1";
        h.rt->line += ",3,4";
        SessionRequest req(*h.rt);
        CHECK(req.execute() == Flow::next);
        if (mode == Mode::Periodic) {
            CHECK(h.sess->text_parts == std::vector<int>({2048, 2048, 2048, 3071}));
            CHECK(h.sess->saved == std::vector<int64_t>({2048, 4096, 6144, 9214}));
        } else {
            CHECK(h.sess->text_parts == std::vector<int>({9215}));
            const bool admitted = mode == Mode::On &&
                h.rt->capture_admit(1 + 2 * 8192 * sizeof(int32_t), h.rt->untiered_park_floor());
            CHECK(h.sess->saved == (admitted ? std::vector<int64_t>{8192, 9214} : std::vector<int64_t>{9214}));
        }
    }

    // Pictures inside the text's chunks: their checkpoints cut the read, unless the model may save behind its end.
    for (int64_t lag : {(int64_t) 1, (int64_t) 64}) {
        const auto sve = dir / "late.sve";
        write_sve(sve, {{4, 1.0f}, {6, 2.0f}});
        Harness h(false, -1, 4);
        h.opts.turn_token = 3;
        h.opts.reply_role_token = 4;
        h.rt->bs.resize(1);
        h.rt->check_pool = 7;
        h.sess->as_text = true;
        h.sess->lag = lag;
        const std::vector<int64_t> ids = {1, 3, 10, 10, 10, 10, 5, 10, 10, 10, 10, 10, 10, 6, 7, 3, 4};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->text_parts == (lag == 64 ? std::vector<int>{16} : std::vector<int>({7, 6, 3})));
        CHECK(h.sess->saved == std::vector<int64_t>({7, 13, 15}));
    }

    test_grouped_images(dir);

    // 1. Legacy .sve: two adjacent images with no separator token between them.
    {
        const auto sve = dir / "adj.sve";
        write_sve(sve, {{4, 1.0f}, {6, 2.0f}});
        Harness h;
        const std::vector<int64_t> ids = {1, 3, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 4, 5};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1);
        CHECK(h.rt->req_imgs.size() == 2);
        if (h.rt->req_imgs.size() == 2) {
            CHECK(h.rt->req_imgs[0].start == 2);
            CHECK(h.rt->req_imgs[1].start == 6);
            CHECK(h.rt->req_imgs[0].hash != h.rt->req_imgs[1].hash);
        }
        CHECK(h.sess->embeds.size() == 2);
        if (h.sess->embeds.size() == 2) {
            CHECK(h.sess->embeds[0].pos == 2 && h.sess->embeds[0].n_rows == 4 && h.sess->embeds[0].first == 1.0f);
            CHECK(h.sess->embeds[1].pos == 6 && h.sess->embeds[1].n_rows == 6 && h.sess->embeds[1].first == 2.0f);
        }
    }

    // 2. SVM1 manifest: two adjacent images resolved through MediaCache.
    {
        const auto man = dir / "adj.svm";
        Harness h;
        const std::string h1 = put_block(*h.rt, 4, 3.0f, 0x1111);
        const std::string h2 = put_block(*h.rt, 6, 4.0f, 0x2222);
        write_manifest(man, {h1, h2});
        const std::vector<int64_t> ids = {1, 3, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 4, 5};
        CHECK(h.run_geni(man, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1);
        CHECK(h.rt->req_imgs.size() == 2);
        if (h.rt->req_imgs.size() == 2) {
            CHECK(h.rt->req_imgs[0].start == 2 && h.rt->req_imgs[0].hash == 0x1111);
            CHECK(h.rt->req_imgs[1].start == 6 && h.rt->req_imgs[1].hash == 0x2222);
        }
        CHECK(h.sess->embeds.size() == 2);
        if (h.sess->embeds.size() == 2) {
            CHECK(h.sess->embeds[0].pos == 2 && h.sess->embeds[0].n_rows == 4 && h.sess->embeds[0].first == 3.0f);
            CHECK(h.sess->embeds[1].pos == 6 && h.sess->embeds[1].n_rows == 6 && h.sess->embeds[1].first == 4.0f);
        }
    }

    // 3. Mixed-image prefill path with two adjacent images.
    {
        const auto sve = dir / "adj_mixed.sve";
        write_sve(sve, {{4, 5.0f}, {6, 6.0f}});
        Harness h(/*mixed=*/true);
        const std::vector<int64_t> ids = {1, 3, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 4, 5};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1);
        CHECK(h.sess->mixed_spans.size() == 2);
        if (h.sess->mixed_spans.size() == 2) {
            CHECK(h.sess->mixed_spans[0].pos == 2 && h.sess->mixed_spans[0].n_rows == 4 && h.sess->mixed_spans[0].first == 5.0f);
            CHECK(h.sess->mixed_spans[1].pos == 6 && h.sess->mixed_spans[1].n_rows == 6 && h.sess->mixed_spans[1].first == 6.0f);
        }
    }

    // A model that reads pictures as text gets them in its chunks, from the row a read starts at when that is inside a
    // picture; a picture named without its rows is asked for when the read still needs one of them.
    {
        const std::vector<int64_t> ids = {1, 10, 10, 10, 10, 4, 10, 10, 5, 6};
        const auto file = dir / "as_text.sve";
        write_media(file, {{0xA1, 1, 4, 1.0f, false}, {0xC3, 1, 2, 2.0f, false}});
        const auto spans = [](const Harness& h, const std::vector<RecordedEmbed>& want) {
            return std::equal(h.sess->mixed_spans.begin(), h.sess->mixed_spans.end(), want.begin(), want.end(),
                              [](const RecordedEmbed& a, const RecordedEmbed& b) {
                                  return a.pos == b.pos && a.n_rows == b.n_rows && a.first == b.first;
                              });
        };
        Harness whole;
        whole.sess->as_text = true;
        CHECK(whole.run_geni(file, ids) == Flow::next);
        CHECK(whole.sess->embeds.empty() && whole.sess->prefill_calls == 1 && whole.sess->decode_calls == 1);
        CHECK(spans(whole, {{1, 4, 1.0f}, {6, 2, 2.0f}}));
        for (const bool named : {false, true}) {
            Harness h(false, -1, 4);
            h.sess->as_text = true;
            h.rt->live = {1, 10, 10, 10};   // read up to the first picture's last row
            h.rt->live_imgs = {whole.rt->req_imgs[0]};
            h.rt->live_ok = true;
            write_media(file, {{0xA1, 1, 4, 1.0f, named}, {0xC3, 1, 2, 2.0f, false}});
            CHECK(h.run_geni(file, ids) == Flow::next);
            CHECK(h.sess->embeds.empty() && h.sess->decode_calls == (named ? 0 : 1));
            CHECK(spans(h, named ? std::vector<RecordedEmbed>{} : std::vector<RecordedEmbed>{{4, 1, 1.0f}, {6, 2, 2.0f}}));
        }
    }

    // 4. Legacy .sve: extra pads in prompt beyond the records are rejected before prefill.
    {
        const auto sve = dir / "one.sve";
        write_sve(sve, {{4, 1.0f}});
        Harness h;
        const std::vector<int64_t> ids = {1, 10, 10, 10, 10, 10, 4};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0);
        CHECK(h.sess->decode_calls == 0);
    }

    // 5. SVM1 manifest: extra pads in prompt beyond the manifest records are rejected before prefill.
    {
        const auto man = dir / "one.svm";
        Harness h;
        const std::string h1 = put_block(*h.rt, 4, 1.0f, 0x3333);
        write_manifest(man, {h1});
        const std::vector<int64_t> ids = {1, 10, 10, 10, 10, 10, 4};
        CHECK(h.run_geni(man, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0);
        CHECK(h.sess->decode_calls == 0);
    }

    // 6. Fewer pads than the second record expects (4 + 5 pads for 4 + 6 rows) is rejected.
    {
        const auto sve = dir / "short_second.sve";
        write_sve(sve, {{4, 1.0f}, {6, 2.0f}});
        Harness h;
        const std::vector<int64_t> ids = {1, 10, 10, 10, 10, 10, 10, 10, 10, 10, 4};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0);
        CHECK(h.sess->decode_calls == 0);
    }

    // 7. Extra record in manifest or legacy .sve after all prompt pads is rejected.
    {
        const auto man = dir / "extra.svm";
        Harness h;
        const std::string h1 = put_block(*h.rt, 4, 1.0f, 0x4444);
        const std::string h2 = put_block(*h.rt, 6, 2.0f, 0x5555);
        write_manifest(man, {h1, h2});
        const std::vector<int64_t> ids = {1, 10, 10, 10, 10, 4};
        CHECK(h.run_geni(man, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0);
        CHECK(h.sess->decode_calls == 0);
    }
    {
        const auto sve = dir / "extra.sve";
        write_sve(sve, {{4, 1.0f}, {6, 2.0f}});
        Harness h;
        const std::vector<int64_t> ids = {1, 10, 10, 10, 10, 4};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0);
        CHECK(h.sess->decode_calls == 0);
    }

    // 8. Prompt ending with pad is still rejected.
    {
        const auto sve = dir / "trailing.sve";
        write_sve(sve, {{4, 1.0f}});
        Harness h;
        const std::vector<int64_t> ids = {1, 10, 10, 10, 10};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0);
        CHECK(h.sess->decode_calls == 0);
    }

    // 9. Adjacent image pad and video pad: a single block cannot span across pad types,
    // while separate image and video blocks at exact boundaries succeed.
    {
        const auto sve = dir / "img_vid_bad.sve";
        write_sve(sve, {{4, 1.0f}});
        Harness h(/*mixed=*/false, kVideoPad);
        const std::vector<int64_t> ids = {1, kImagePad, kImagePad, kImagePad, kVideoPad, 4};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->prefill_calls == 0);
        CHECK(h.sess->decode_calls == 0);
    }
    {
        const auto sve = dir / "img_vid_ok.sve";
        write_sve(sve, {{3, 1.0f}, {2, 2.0f}});
        Harness h(/*mixed=*/false, kVideoPad);
        const std::vector<int64_t> ids = {1, kImagePad, kImagePad, kImagePad, kVideoPad, kVideoPad, 4};
        CHECK(h.run_geni(sve, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1);
        CHECK(h.sess->embeds.size() == 2);
        if (h.sess->embeds.size() == 2) {
            CHECK(h.sess->embeds[0].pos == 1 && h.sess->embeds[0].n_rows == 3);
            CHECK(h.sess->embeds[1].pos == 4 && h.sess->embeds[1].n_rows == 2);
        }
    }

    // 10. A picture's head gives its identity: the key is the same whatever the rows, and each part of a video has its own.
    {
        const auto file = dir / "heads.sve";
        const std::vector<int64_t> ids = {1, kImagePad, kImagePad, kImagePad, 3, kVideoPad, kVideoPad, 3, kVideoPad, kVideoPad, 4};
        std::vector<basalt::core::ConversationImageKey> keys[2];
        for (int run = 0; run < 2; ++run) {
            write_media(file, {{0xA1, 1, 3, 1.0f + (float) run, false}, {0xB2, 2, 2, 5.0f, false}});
            Harness h(/*mixed=*/false, kVideoPad);
            CHECK(h.run_geni(file, ids) == Flow::next);
            CHECK(h.sess->decode_calls == 1);
            CHECK(h.sess->embeds.size() == 3);
            if (h.sess->embeds.size() == 3) {
                CHECK(h.sess->embeds[0].pos == 1 && h.sess->embeds[0].n_rows == 3 && h.sess->embeds[0].first == 1.0f + (float) run);
                CHECK(h.sess->embeds[1].pos == 5 && h.sess->embeds[1].n_rows == 2 && h.sess->embeds[1].first == 5.0f);
                CHECK(h.sess->embeds[2].pos == 8 && h.sess->embeds[2].n_rows == 2 && h.sess->embeds[2].first == 6.0f);
            }
            keys[run] = h.rt->req_imgs;
        }
        CHECK(keys[0].size() == 3 && keys[0] == keys[1]);
        if (keys[0].size() == 3) CHECK(keys[0][0].hash != keys[0][1].hash && keys[0][1].hash != keys[0][2].hash);
    }

    // 11. The next turn names the pictures the conversation has read: only the new one is read. A name no conversation
    // holds is refused before anything is read or moved, and the conversation is still there for the next request.
    {
        const auto file = dir / "named.sve";
        const std::vector<int64_t> first = {1, 3, kImagePad, kImagePad, kImagePad, 4, 5};
        std::vector<int64_t> second = first;
        second.insert(second.end(), {6, kImagePad, kImagePad, 7, 8});
        Harness h(/*mixed=*/false, -1, /*prompt_cache=*/4);
        write_media(file, {{0xA1, 1, 3, 1.0f, false}});
        CHECK(h.run_geni(file, first) == Flow::next);
        CHECK(h.sess->embeds.size() == 1 && h.sess->decode_calls == 1);

        write_media(file, {{0xA1, 1, 3, 0.0f, true}, {0xC3, 1, 2, 0.0f, true}});   // the second picture is new to the engine
        CHECK(h.run_geni(file, second) == Flow::next);
        CHECK(h.sess->embeds.size() == 1 && h.sess->decode_calls == 1);
        CHECK(h.rt->live_ok);

        write_media(file, {{0xA1, 1, 3, 0.0f, true}, {0xC3, 1, 2, 2.0f, false}});
        CHECK(h.run_geni(file, second) == Flow::next);
        CHECK(h.sess->embeds.size() == 2 && h.sess->decode_calls == 2);
        if (h.sess->embeds.size() == 2) CHECK(h.sess->embeds[1].pos == 8 && h.sess->embeds[1].first == 2.0f);

        write_media(file, {{0xD4, 1, 3, 0.0f, true}, {0xC3, 1, 2, 0.0f, true}});   // another picture in the first one's place
        CHECK(h.run_geni(file, second) == Flow::next);
        CHECK(h.sess->embeds.size() == 2 && h.sess->decode_calls == 2);
    }

    // 12. The reply after a picture comes back in the tokenizer's pieces: the conversation still holds the picture, so its
    // name is enough, and only the new picture is read, where the held ids put it. The same from a parked conversation's
    // checkpoint, whose live end the prompt leaves.
    enum class HeldIn { Live, Ram, Disk };
    for (const HeldIn where : {HeldIn::Live, HeldIn::Ram, HeldIn::Disk}) {
        const auto file = dir / "respelled.sve";
        Harness h(/*mixed=*/false, -1, /*prompt_cache=*/4);
        std::string terr;
        CHECK(h.rt->text_tokenizer.load(R"({"a":1,"b":2,"ab":3,"\n":5,"c":6,"<sys>":7,"hi":8})", "", "[1,1,1,1,1,1,1,1,1]", terr));
        h.rt->live = {7, kImagePad, kImagePad, kImagePad, 1, 2, 5};
        h.rt->live_ok = true;
        const std::vector<int64_t> ids = {7, kImagePad, kImagePad, kImagePad, 3, 5, kImagePad, kImagePad, 8, 6};
        write_media(file, {{0xA1, 1, 3, 1.0f, false}});
        {   // the key the engine gives that picture
            Harness first;
            CHECK(first.run_geni(file, {7, kImagePad, kImagePad, kImagePad, 6}) == Flow::next);
            h.rt->live_imgs = first.rt->req_imgs;
        }
        if (where != HeldIn::Live) {
            basalt::core::SavedConversation s;
            s.live.ids = h.rt->live;
            s.live.imgs = h.rt->live_imgs;
            s.live.state_a.resize(1, 1);
            basalt::core::ConversationCheckpoint root = s.live;
            root.source = basalt::core::ConversationCheckpoint::kRoot;
            root.ids = {7};
            root.imgs.clear();
            s.checkpoints = {root, s.live};
            if (where == HeldIn::Disk) {
                const auto utf8 = (dir / "respell-cache").u8string();
                constexpr uint64_t budget = 8u << 20;
                CHECK(h.rt->disk.open(std::string(utf8.begin(), utf8.end()), 1, budget, h.err));
                s.live.ids.insert(s.live.ids.end(), 4097, 8);  // Keep a live end past the checkpoint.
                CHECK(h.rt->disk.put(std::move(s), budget));
                h.rt->disk.flush();
                CHECK(h.rt->disk.stats().written == 1);
            } else {
                s.live.ids.insert(s.live.ids.end(), {8, 8, 8});
                h.rt->conversations->put(std::move(s));
            }
            h.rt->live.clear();
            h.rt->live_imgs.clear();
            h.rt->live_ok = false;
        }
        write_media(file, {{0xA1, 1, 3, 0.0f, true}, {0xC3, 1, 2, 2.0f, false}});
        CHECK(h.run_geni(file, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1 && h.sess->embeds.size() == 1);
        if (h.sess->embeds.size() == 1)
            CHECK(h.sess->embeds[0].pos == 7 && h.sess->embeds[0].n_rows == 2 && h.sess->embeds[0].first == 2.0f);
        CHECK(h.rt->req_imgs.size() == 2 && h.rt->req_imgs[0].start == 1 && h.rt->req_imgs[1].start == 7);
        if (where == HeldIn::Disk) CHECK(h.rt->disk.stats().restored == 1);
    }

    // The live conversation and a parked checkpoint both meet the prompt, and only the checkpoint read the picture: its
    // rows are asked for only where the live one stands for the prompt's start (the longest held, the live one of equals).
    {
        struct Case { std::vector<int32_t> live, parked; std::vector<int64_t> ids; int64_t at; bool asks; };
        for (const Case& c : {Case{{7, 3, 5}, {7, 3, 5, kImagePad}, {7, 1, 2, 5, kImagePad, 8, 6}, 3, false},
                              Case{{7, 1, 2, 1, 2}, {7, 1, 2, 3, kImagePad}, {7, 3, 1, 2, kImagePad, 8, 6}, 4, true},
                              Case{{7, 1, 2, 1, 2}, {7, 3, 1, 2, kImagePad}, {7, 3, 1, 2, kImagePad, 8, 6}, 4, true}}) {
            const auto file = dir / "either.sve";
            Harness h(/*mixed=*/false, -1, /*prompt_cache=*/4);
            std::string terr;
            CHECK(h.rt->text_tokenizer.load(R"({"a":1,"b":2,"ab":3,"\n":5,"c":6,"<sys>":7,"hi":8})", "", "[1,1,1,1,1,1,1,1,1]", terr));
            write_media(file, {{0xA1, 1, 1, 1.0f, false}});
            basalt::core::SavedConversation s;
            {   // the key the engine gives that picture
                Harness first;
                CHECK(first.run_geni(file, {7, kImagePad, 6}) == Flow::next);
                s.live.imgs = first.rt->req_imgs;
            }
            s.live.imgs[0].start = c.at;
            s.live.ids = c.parked;
            s.live.state_a.resize(1, 1);
            basalt::core::ConversationCheckpoint root = s.live;
            root.source = basalt::core::ConversationCheckpoint::kRoot;
            root.ids = {7};
            root.imgs.clear();
            s.checkpoints = {root, s.live};
            s.live.ids.insert(s.live.ids.end(), {6, 6});
            h.rt->conversations->put(std::move(s));
            h.rt->live = c.live;
            h.rt->live_ok = true;
            write_media(file, {{0xA1, 1, 1, 0.0f, true}});
            CHECK(h.run_geni(file, c.ids) == Flow::next);
            CHECK(h.sess->decode_calls == (c.asks ? 0 : 1) && h.sess->embeds.empty());
            CHECK((h.rt->live == c.live) == c.asks);
            if (c.asks) CHECK(h.rt->req_imgs[0].start == 4);   // asked for before the prompt is respelled
        }
    }

    // 13. A head that does not fit its records or the prompt is refused.
    for (const std::vector<Media>& media : {std::vector<Media>{{0xA1, 2, 3, 1.0f, false}}, std::vector<Media>{{0xA1, 1, 4, 1.0f, true}},
                                            std::vector<Media>{{0xA1, 1, 3, 1.0f, false}, {0xB2, 1, 3, 1.0f, true}}}) {
        const auto file = dir / "bad_head.sve";
        write_media(file, media);
        Harness h;
        CHECK(h.run_geni(file, {1, kImagePad, kImagePad, kImagePad, 4}) == Flow::next);
        CHECK(h.sess->prefill_calls == 0 && h.sess->decode_calls == 0);
    }

    // 14. Respell growth and shrink before the first image shift SessionRequest blocks_.at and req_imgs consistently,
    // preserving media hashes.
    {
        const auto man = dir / "respell_grow.svm";
        Harness h(/*mixed=*/false, kVideoPad);
        h.opts.prompt_cache = 2;
        h.rt->bs.resize(1);
        h.rt->admit_slot = -1;
        h.rt->solo_slot = 0;
        h.opts.batch = 1;
        const std::string vocab_json =
            "{\"a\":1,\"b\":2,\"ab\":3,\"<end>\":4,\"\\n\":5,\"c\":6,\"<|image_pad|>\":10,\"<|video_pad|>\":11,\"<sys>\":12,\"hi\":13}";
        const std::string types = "[1,1,1,1,1,1,1,1,1,1,3,3,1,1]";
        std::string terr;
        CHECK(h.rt->text_tokenizer.load(vocab_json, "", types, terr));
        const std::string h1 = put_block(*h.rt, 2, 9.0f, 0xABCD);
        write_manifest(man, {h1});
        h.rt->bs[0].ids = {12, 13, 1, 2};
        h.rt->bs[0].cached = true;
        const std::vector<int64_t> ids = {12, 13, 3, kImagePad, kImagePad, 5, 6};
        CHECK(h.run_geni(man, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1);
        CHECK(h.rt->req_imgs.size() == 1);
        if (h.rt->req_imgs.size() == 1)
            CHECK(h.rt->req_imgs[0].start == 4 && h.rt->req_imgs[0].hash == 0xABCD);
        CHECK(h.sess->embeds.size() == 1);
        if (h.sess->embeds.size() == 1)
            CHECK(h.sess->embeds[0].pos == 4 && h.sess->embeds[0].n_rows == 2 && h.sess->embeds[0].first == 9.0f);
    }
    {
        const auto man = dir / "respell_shrink.svm";
        Harness h(/*mixed=*/false, kVideoPad);
        h.opts.prompt_cache = 2;
        h.rt->bs.resize(1);
        h.rt->admit_slot = -1;
        h.rt->solo_slot = -1;
        const std::string vocab_json =
            "{\"a\":1,\"b\":2,\"ab\":3,\"<end>\":4,\"\\n\":5,\"c\":6,\"<|image_pad|>\":10,\"<|video_pad|>\":11,\"<sys>\":12,\"hi\":13}";
        const std::string types = "[1,1,1,1,1,1,1,1,1,1,3,3,1,1]";
        std::string terr;
        CHECK(h.rt->text_tokenizer.load(vocab_json, "", types, terr));
        const std::string h1 = put_block(*h.rt, 2, 7.0f, 0xBEEF);
        write_manifest(man, {h1});
        h.rt->live = {12, 13, 3};
        h.rt->live_ok = true;
        const std::vector<int64_t> ids = {12, 13, 1, 2, kImagePad, kImagePad, 5, 6};
        CHECK(h.run_geni(man, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1);
        CHECK(h.rt->req_imgs.size() == 1);
        if (h.rt->req_imgs.size() == 1)
            CHECK(h.rt->req_imgs[0].start == 3 && h.rt->req_imgs[0].hash == 0xBEEF);
        CHECK(h.sess->embeds.size() == 1);
        if (h.sess->embeds.size() == 1)
            CHECK(h.sess->embeds[0].pos == 3 && h.sess->embeds[0].n_rows == 2 && h.sess->embeds[0].first == 7.0f);
    }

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

    // Embedded handles keep an image's canonical hash beside a multi-group video.
    {
        const auto mixed = dir / "handle_video.sve";
        const auto video = dir / "video_records.sve";
        Harness h(false, kVideoPad);
        const std::string handle = put_block(*h.rt, 2, 7.0f, 0xBEEF);
        write_media(video, {{0xCAFE, 2, 3, 5.0f, false}});
        std::ofstream out(mixed, std::ios::binary);
        const uint32_t header[2] = {(uint32_t) kMediaHandle, (uint32_t) handle.size()};
        out.write(reinterpret_cast<const char*>(header), sizeof header);
        out.write(handle.data(), (std::streamsize) handle.size());
        std::ifstream records(video, std::ios::binary);
        out << records.rdbuf();
        out.close();
        const std::vector<int64_t> ids = {1, 10, 10, 4, 11, 11, 11, 3, 11, 11, 11, 4};
        CHECK(h.run_geni(mixed, ids) == Flow::next);
        CHECK(h.sess->decode_calls == 1);
        CHECK(h.rt->req_imgs.size() == 3);
        if (h.rt->req_imgs.size() == 3) CHECK(h.rt->req_imgs[0].hash == 0xBEEF);
        CHECK(h.sess->embeds.size() == 3);
    }

    // Missing, truncated and oversized embedded handles fail before reading any prompt rows.
    for (const int which : {0, 1, 2, 3, 4}) {
        const auto path = dir / ("bad_handle_" + std::to_string(which));
        Harness h;
        h.rt->live = {1, 3, 4};
        h.rt->live_ok = true;
        const auto before = h.rt->live;
        const std::string stale = "stale-handle";
        const uint32_t length = which == 0 ? 0u : which == 1 ? 257u : (uint32_t) stale.size();
        const uint32_t header[2] = {(uint32_t) kMediaHandle, length};
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(header), which == 4 ? 4 : sizeof header);
        if (which == 3) out.write(stale.data(), (std::streamsize) stale.size());
        out.close();
        CHECK(h.run_geni(path, {1, 10, 10, 4}) == Flow::next);
        CHECK(h.sess->prefill_calls == 0 && h.sess->decode_calls == 0);
        CHECK(h.rt->live == before && h.rt->live_ok);
    }

    // A cached handle's row count must still match its prompt's pad run.
    {
        const auto path = dir / "handle_rows.sve";
        Harness h;
        const std::string handle = put_block(*h.rt, 3, 7.0f, 0xBEEF);
        std::ofstream out(path, std::ios::binary);
        const uint32_t header[2] = {(uint32_t) kMediaHandle, (uint32_t) handle.size()};
        out.write(reinterpret_cast<const char*>(header), sizeof header);
        out.write(handle.data(), (std::streamsize) handle.size());
        out.close();
        CHECK(h.run_geni(path, {1, 10, 10, 4}) == Flow::next);
        CHECK(h.sess->prefill_calls == 0 && h.sess->decode_calls == 0);
    }

    // Every encoder command closes its model-owned memory scope, including malformed input and an escaping exception.
    {
        const auto image = dir / "scope image.bin";
        const auto output = dir / "scope output.sve";
        std::ofstream(image, std::ios::binary).put('x');
        Harness h;
        std::ostringstream command;
        command << "ENC " << image << ' ' << output;
        h.rt->enc_command(command.str());
        CHECK(h.sess->image_begins == 1 && h.sess->image_dones == 1 && h.sess->image_encodes == 1);
        h.rt->enc_command("ENC");
        CHECK(h.sess->image_begins == 2 && h.sess->image_dones == 2 && h.sess->image_encodes == 1);
        h.sess->throw_image = true;
        bool threw = false;
        try { h.rt->enc_command(command.str()); }
        catch (const ImageError&) { threw = true; }
        CHECK(threw && h.sess->image_begins == 3 && h.sess->image_dones == 3 && h.sess->image_encodes == 2);
        h.sess->throw_image = false;
        h.sess->throw_image_begin = true;
        threw = false;
        try { h.rt->enc_command("ENC"); }
        catch (const ImageError&) { threw = true; }
        CHECK(threw && h.sess->image_begins == 4 && h.sess->image_dones == 4 && h.sess->image_encodes == 2);
    }

    test_encode_yields(dir);

    // prefill_embeddings receives the remaining prompt length (image + trailing text), so models size chunk buffers once (#5520).
    {
        const auto file = dir / "img_total_tokens.sve";
        write_media(file, {{0xD1, 1, 2, 1.0f, false}});
        std::vector<int64_t> ids = {1, 2, 3, kImagePad, kImagePad};
        ids.insert(ids.end(), 2050, 7);   // 2,049 text prefill rows + 1 final decode token
        // Live resume right before the 2-row image -> image is read first with total_tokens = 2 + 2049 = 2051.
        Harness live(false, -1, 4);
        live.opts.max_context = 8192;
        live.rt->live = {1, 2, 3};
        live.rt->live_ok = true;
        CHECK(live.run_geni(file, ids) == Flow::next);
        CHECK(live.sess->read_order == (std::vector<std::string>{"image", "text"}));
        CHECK(live.sess->embeds.size() == 1 && live.sess->embeds[0].pos == 3 && live.sess->embeds[0].total_tokens == 2051);
        // RAM checkpoint resume right before the image -> same image-first read with total_tokens = 2051.
        Harness ram(false, -1, 4);
        ram.opts.max_context = 8192;
        ram.sess->lag = 1;
        basalt::core::SavedConversation saved;
        saved.live.ids = {1, 2, 3, 9};
        saved.live.state_a.assign(1, 1);
        basalt::core::ConversationCheckpoint cp;
        cp.source = basalt::core::ConversationCheckpoint::kPeriodic;
        cp.ids = {1, 2, 3};
        cp.state_a.assign(1, 1);
        saved.checkpoints.push_back(cp);
        CHECK(ram.rt->conversations->put(std::move(saved)));
        CHECK(ram.run_geni(file, ids) == Flow::next);
        CHECK(ram.sess->read_order == (std::vector<std::string>{"image", "text"}));
        CHECK(ram.sess->embeds.size() == 1 && ram.sess->embeds[0].pos == 3 && ram.sess->embeds[0].total_tokens == 2051);
        // Two consecutive media blocks (3 rows + 2 rows + 1 decode token) -> 5 then 2.
        const auto two = dir / "img_two_blocks.sve";
        write_media(two, {{0xD2, 1, 3, 1.0f, false}, {0xD3, 1, 2, 2.0f, false}});
        Harness consec;
        consec.opts.max_context = 8192;
        CHECK(consec.run_geni(two, {kImagePad, kImagePad, kImagePad, kImagePad, kImagePad, 4}) == Flow::next);
        CHECK(consec.sess->embeds.size() == 2 && consec.sess->embeds[0].total_tokens == 5 &&
              consec.sess->embeds[1].total_tokens == 2);
    }

    if (g_fail) {
        std::printf("%d failures\n", g_fail);
        return 1;
    }
    std::printf("prepare_image_test: ok\n");
    return 0;
}
