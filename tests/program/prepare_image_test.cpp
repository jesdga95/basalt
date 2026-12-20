// tests/program/prepare_image_test.cpp - SessionRequest::prepare_image and prompt read over contiguous image pads
// (CPU only): adjacent images without a separator token succeed in both legacy .sve and SVM1 manifest formats and
// across mixed-image prefill, while pad-count mismatches, extra records, mixed pad types, and trailing pads fail.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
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
};

struct FakeSession final : basalt::model::ModelSession {
    bool mixed = false;
    std::vector<RecordedEmbed> embeds;
    std::vector<RecordedEmbed> mixed_spans;
    int prefill_calls = 0;
    int decode_calls = 0;

    bool prefill_mixed_images() const override { return mixed; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }

    basalt::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos,
                                             basalt::model::ImageGrid, const basalt::model::PrefillCallbacks&) override {
        ++prefill_calls;
        embeds.push_back({pos, n_rows, rows && n_rows > 0 ? rows[0] : 0.0f});
        return {};
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& req) override {
        ++prefill_calls;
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

    explicit Harness(bool mixed = false, int64_t video_pad = -1) {
        opts.max_context = 256;
        opts.prompt_cache = 0;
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

}  // namespace

int main() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "basalt_prepare_image_test";
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{dir};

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

    // 10. Respell growth and shrink before the first image shift SessionRequest blocks_.at and req_imgs consistently,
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
        h.rt->bs[0].cvec = true;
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
        h.rt->cvec_cached = true;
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

    if (g_fail) {
        std::printf("%d failures\n", g_fail);
        return 1;
    }
    std::printf("prepare_image_test: ok\n");
    return 0;
}
