// tests/models/mistral5/cells_stream_test.cpp - Mistral 5 Nano's streamed conversation-cache route: cells_source hands
// out exactly what save_cells captures (and stamps the same fields), restore_cells_read lands a disk read's pieces
// where save_cells reads them back - with the bytes deliberately altered so a misplaced write shows - positions that
// were never run and a read that fails mid-delivery are refused with the range left unserveable, and the two KV
// formats give the disk tier different identities. Needs a Mistral 5 Nano pack (argument or BASALT_MISTRAL5_PACK)
// and two GPUs for the peer runs; exits 77 without them. BASALT_MISTRAL5_HOST_VMM_TEST additionally runs the supported
// single-card host-VMM layout when host NUMA VMM is available.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/conversation_stream.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/system.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace bm = basalt::model;
namespace bc = basalt::core;
namespace m5 = basalt::models::mistral5;

namespace basalt::models::mistral5 {  // the model's own factory (declared as tp2_parity.cpp does)
std::unique_ptr<basalt::model::ModelAdapter> make_adapter();
}

// Tag zero is a live hit for position zero. Plant it explicitly so a restore cannot pass merely
// because this particular prefill left the host-VMM cache cold.
struct HostKvCopyTestAccess {
    static bool tags(bm::ModelSession& session, bool seed) {
        auto& s = dynamic_cast<m5::Session&>(session);
        if (s.caches_.empty() || cudaStreamSynchronize(s.stream_) != cudaSuccess) return false;
        std::vector<int32_t> values(m5::kKvTailTagInts);
        const auto one = [&](int32_t* tags) {
            if (!tags) return false;
            const size_t bytes = values.size() * sizeof(int32_t);
            if (seed) return cudaMemsetAsync(tags, 0, bytes, s.stream_) == cudaSuccess;
            return cudaMemcpy(values.data(), tags, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                   std::all_of(values.begin(), values.end(), [](int32_t tag) { return tag == -1; });
        };
        for (const auto& c : s.caches_)
            if (!one(c.tail_tags)) return false;
        return !s.mtp_cache_.tail_tags || one(s.mtp_cache_.tail_tags);
    }
    static bool stale(bm::ModelSession& session) { return dynamic_cast<m5::Session&>(session).stale_; }
};

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}
void need(const bm::Result& r, const char* what) {
    if (!r.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, r.message.c_str());
        std::exit(1);
    }
}

using ImageBytes = std::vector<std::vector<uint8_t>>;

// The whole-image capture: each cell layer's bytes as the store would hold them. Mistral's cell format has one
// payload part per layer; the other four parts stay empty.
ImageBytes image_bytes(const std::vector<bc::ConversationKv>& img) {
    ImageBytes out;
    for (const auto& layer : img) {
        std::vector<uint8_t> one;
        const_cast<bc::ConversationBuffer&>(layer.k).visit(0, layer.k.size(),
                                                           [&](uint8_t* p, size_t n, size_t) {
                                                               one.insert(one.end(), p, p + n);
                                                               return true;
                                                           });
        out.push_back(std::move(one));
    }
    return out;
}

// A disk read left the K/V in its files: shapes-only, bytes() carries the sizes, read() hands each layer over in pieces.
class Chunked final : public bc::ConversationKvRead {
public:
    ImageBytes data;
    uint64_t chunk = 100003;
    long long fail_after = -1;
    size_t layers() const override { return data.size(); }
    uint64_t bytes(size_t layer, int part) const override { return part == 0 ? data[layer].size() : 0; }
    bool read(const bc::ConversationKvSink& sink, std::string& error) override {
        long long pieces = 0;
        for (size_t layer = 0; layer < data.size(); ++layer) {
            const auto& bytes = data[layer];
            for (uint64_t at = 0; at < bytes.size(); at += chunk) {
                if (fail_after >= 0 && pieces++ >= fail_after) { error = "injected mid-delivery failure"; return false; }
                const uint64_t n = std::min<uint64_t>(chunk, bytes.size() - at);
                if (!sink(layer, 0, at, bytes.data() + at, n)) return false;
            }
        }
        return true;
    }
};

std::vector<bc::ConversationKv> shape_of(const std::vector<bc::ConversationKv>& img, int64_t cells) {
    std::vector<bc::ConversationKv> sh(img.size());
    for (size_t layer = 0; layer < img.size(); ++layer) {
        sh[layer].format = img[layer].format;
        sh[layer].cells = cells;
        sh[layer].head_dim = img[layer].head_dim;
        sh[layer].page_size = img[layer].page_size;
    }
    return sh;  // buffers empty: where a disk read left them
}

void run(const std::string& pack, const char* kv, std::string& identity, bool host_vmm = false) {
    constexpr int kContext = 8192, kPrompt = 2048;
    const std::unique_ptr<bm::ModelAdapter> a = m5::make_adapter();
    bm::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    req.kv_host_vmm = host_vmm;
    // Peer mode puts experts on a second card with a 30 GiB RAM tier behind them. Host VMM uses Mistral5's supported
    // single-card mode; the same resident tier keeps the expert homes off the card.
    req.gpus.mode = host_vmm ? basalt::program::GpuMode::One : basalt::program::GpuMode::Peer;
    const int cards = host_vmm ? 1 : 2;
    for (int c = 0; c < cards; ++c) {
        bm::GpuCards::Card card;
        card.device = c;
        card.index = c;
        card.label = "GPU" + std::to_string(c);
        card.free = 16ull << 30;
        req.gpus.cards.push_back(card);
    }
    req.resident_budget = 30ull << 30;
    req.expert_cache = -1;
    bm::Started started;
    need(a->start(req, started), "start");
    bm::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    need(s.kv_back(kContext), "kv_back");
    const int vocab = (int) started.model->desc().n_vocab;
    std::vector<int32_t> prompt((size_t) kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = 1000 + (int32_t) ((i * 7919) % std::max(1000, vocab - 2000));
    bm::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = kPrompt - 1;
    p.total_tokens = kPrompt - 1;
    need(s.prefill_chunk(p), "prefill");
    const int64_t n = kPrompt - 1;
    const std::string at_kv = std::string(" (--kv ") + kv + (host_vmm ? " --kv-resident host)" : ")");

    std::string id;
    check(s.disk_identity_extra(id) && !id.empty(), "the disk identity carries words" + at_kv);
    identity = id;

    // the whole image, then the same thing a streamed write would hand the store
    std::vector<bc::ConversationKv> img;
    need(s.save_cells(img, n), "save_cells");
    const ImageBytes a_bytes = image_bytes(img);
    check(!a_bytes.empty() && std::any_of(a_bytes.begin(), a_bytes.end(), [](const auto& bytes) { return !bytes.empty(); }),
          "the whole image is not empty");
    if (img.empty()) return;
    std::vector<bc::ConversationKvSource> src;
    need(s.cells_source(src, n), "cells_source");
    check(src.size() == img.size(), "one source per cell layer" + at_kv);
    if (host_vmm) check(src.size() > 1, "host VMM exposes per-layer and indexer sources" + at_kv);
    if (src.size() == img.size()) {
        for (size_t layer = 0; layer < src.size(); ++layer) {
            const bc::ConversationKvSource& source = src[layer];
            const bc::ConversationKv& image = img[layer];
            check(source.format == image.format && source.cells == image.cells && source.head_dim == image.head_dim &&
                      source.page_size == image.page_size && source.heads == image.heads &&
                      source.pooled_rows == image.pooled_rows && source.idx_dim == image.idx_dim &&
                      source.held_from == image.held_from,
                  "the source stamps the whole image's fields" + at_kv);
            check(!source.shared, "the session's range is not shared");
            check(source.parts[0].size == a_bytes[layer].size() && source.parts[1].size == 0 &&
                      source.parts[2].size == 0 && source.parts[3].size == 0 && source.parts[4].size == 0,
                  "one part per layer, the whole range, nothing else" + at_kv);
            std::vector<uint8_t> s_bytes;
            bool read_ok = true;
            for (uint64_t off = 0; off < source.parts[0].size && read_ok; off += 1u << 20) {
                const uint64_t len = std::min<uint64_t>(1u << 20, source.parts[0].size - off);
                const size_t base = s_bytes.size();
                s_bytes.resize(base + (size_t) len);
                read_ok = source.parts[0].read(off, s_bytes.data() + base, len);
            }
            check(read_ok && s_bytes == a_bytes[layer],
                  "source layer " + std::to_string(layer) + " matches the whole image" + at_kv);
        }
    }
    // A second card makes a wrong-device leak observable after an intentionally invalid source read.
    int devices = 0;
    if (!src.empty() && cudaGetDeviceCount(&devices) == cudaSuccess && devices > 1) {
        int original = 0;
        if (cudaGetDevice(&original) == cudaSuccess) {
            for (int previous = 0; previous < devices; ++previous) {
                if (cudaSetDevice(previous) != cudaSuccess) continue;
                for (const auto& source : src) {
                    const bool invalid_ok = source.parts[0].read(0, nullptr, 1);
                    int after = -1;
                    check(!invalid_ok, "an invalid source read reports failure" + at_kv);
                    check(cudaGetDevice(&after) == cudaSuccess && after == previous,
                          "a failed source read restores the caller device" + at_kv);
                    (void) cudaGetLastError();
                }
            }
            (void) cudaSetDevice(original);
        }
    }
    check(!s.cells_source(src, n + 1).ok(), "positions past the run are refused");

    // restore altered bytes so a misplaced write cannot agree with what was there
    ImageBytes m = a_bytes;
    for (auto& layer : m)
        for (size_t i = 0; i < layer.size(); ++i) layer[i] = (uint8_t) (layer[i] ^ 0x5A);
    {
        Chunked fake;
        fake.data = m;
        fake.fail_after = 3;  // the fourth piece never arrives
        if (host_vmm) check(HostKvCopyTestAccess::tags(s, true), "seed host cache before failed restore");
        check(!s.restore_cells_read(shape_of(img, n), fake, n).ok(), "a mid-delivery failure is refused" + at_kv);
        if (host_vmm) {
            check(HostKvCopyTestAccess::tags(s, false), "failed restore clears stale host cache tags");
            check(HostKvCopyTestAccess::stale(s), "failed host restore poisons the session");
        }
        check(!s.cells_source(src, n).ok(), "the half-restored range serves nothing");
        std::vector<bc::ConversationKv> invalid;
        check(!s.save_cells(invalid, n).ok(), "whole-image save refuses a half-restored range" + at_kv);
    }
    {
        Chunked fake;
        fake.data = m;
        if (host_vmm) check(HostKvCopyTestAccess::tags(s, true), "seed host cache before successful restore");
        need(s.restore_cells_read(shape_of(img, n), fake, n), "streamed restore");
        if (host_vmm) {
            check(HostKvCopyTestAccess::tags(s, false), "successful restore clears stale host cache tags");
            // The running state stayed in place during the injected failure. Finish the restore at its original position.
            need(s.running_restored(n, nullptr), "finish host recovery after streamed restore");
        }
    }
    std::vector<bc::ConversationKv> unrun;
    check(!s.save_cells(unrun, n + 1).ok(), "whole-image save refuses backed but unrun positions" + at_kv);
    std::vector<bc::ConversationKv> after;
    need(s.save_cells(after, n), "save_cells after restore");
    check(image_bytes(after) == m, "every altered byte landed where save_cells reads it" + at_kv);
    need(s.cells_source(src, n), "cells_source after a good restore");
    // restored-image identity: a streamed restore must not leave a whole-image restore's identity behind,
    // or a later save would reuse a prefix from the wrong image.
    {
        auto imgA = img;  // restore stamps this vector's data() address as the restored image
        need(s.restore_cells(imgA, n), "whole-image restore A for identity check");
        bc::ConversationKvReuse reuseA{std::move(imgA), n, n, {}};
        Chunked fakeB;
        fakeB.data = m;
        need(s.restore_cells_read(shape_of(img, n), fakeB, n), "streamed restore B for identity check");
        size_t reused = SIZE_MAX;
        std::vector<bc::ConversationKv> out;
        need(s.save_reusing_cells(out, n, reuseA, &reused), "save after streamed restore B");
        check(reused == 0, "streamed restore drops the whole-image restore's reuse identity" + at_kv);
        check(image_bytes(out) == m, "save after streamed restore B copies live B bytes in full" + at_kv);
        // a failed streamed restore leaves the range unserveable; a good whole-image restore re-arms reuse
        Chunked fakeFail;
        fakeFail.data = m;
        fakeFail.fail_after = 3;
        check(!s.restore_cells_read(shape_of(img, n), fakeFail, n).ok(), "failed streamed restore is refused" + at_kv);
        std::vector<bc::ConversationKv> invalid;
        check(!s.save_cells(invalid, n).ok(), "failed streamed restore leaves the range unserveable" + at_kv);
        auto imgA2 = img;
        need(s.restore_cells(imgA2, n), "whole-image restore A again");
        if (host_vmm) need(s.running_restored(n, nullptr), "finish host recovery after whole-image restore");
        bc::ConversationKvReuse reuseA2{std::move(imgA2), n, n, {}};
        size_t reused2 = SIZE_MAX;
        std::vector<bc::ConversationKv> out2;
        need(s.save_reusing_cells(out2, n, reuseA2, &reused2), "save after re-restore A");
        check(reused2 == s.cells_bytes(n - 16), "reuse re-armed by a good whole-image restore" + at_kv);
    }
    {
        auto extra = img;
        extra.back().k.resize(extra.back().k.size() + 1);
        check(!s.restore_cells(extra, n).ok(), "whole-image restore rejects an oversized cell buffer" + at_kv);
    }

    // exact-shape rule: each field the serializer stamps is checked before a byte is written, and a
    // refused shape leaves the last good range serving
    {
        Chunked fake;
        fake.data = m;
        const auto bad = [&](size_t layer, const char* what, void (*mut)(bc::ConversationKv&)) {
            auto sh = shape_of(img, n);
            mut(sh[layer]);
            check(!s.restore_cells_read(sh, fake, n).ok(), std::string("a shape with ") + what + " is refused" + at_kv);
            check(s.cells_source(src, n).ok(), "the last good range still serves after a refused shape" + at_kv);
        };
        bad(0, "page_size 2", [](bc::ConversationKv& k) { k.page_size = 2; });
        bad(0, "heads 1", [](bc::ConversationKv& k) { k.heads = 1; });
        bad(0, "pooled_rows 1", [](bc::ConversationKv& k) { k.pooled_rows = 1; });
        bad(0, "idx_dim 1", [](bc::ConversationKv& k) { k.idx_dim = 1; });
        bad(0, "held_from 0", [](bc::ConversationKv& k) { k.held_from = 0; });
        bad(0, "another format", [](bc::ConversationKv& k) { k.format += 1; });
        bad(0, "another cell count", [](bc::ConversationKv& k) { k.cells -= 1; });
        bad(0, "nonempty k buffer", [](bc::ConversationKv& k) { k.k.resize(1); });
        bad(0, "nonempty v buffer", [](bc::ConversationKv& k) { k.v.resize(1); });
        bad(0, "nonempty k-scale buffer", [](bc::ConversationKv& k) { k.k_scale.resize(1); });
        bad(0, "nonempty v-scale buffer", [](bc::ConversationKv& k) { k.v_scale.resize(1); });
        bad(0, "nonempty pooled buffer", [](bc::ConversationKv& k) { k.pooled.resize(1); });
        if (img.size() > 1)
            bad(img.size() - 1, "last layer cell count", [](bc::ConversationKv& k) { k.cells -= 1; });
    }

    // a cut-at-prefix conversation: shorter cells, shorter bytes
    const int64_t cut = n / 3;
    ImageBytes m1;
    for (size_t layer = 0; layer < a_bytes.size(); ++layer) {
        m1.emplace_back((size_t) cut * (size_t) img[layer].head_dim);
        for (size_t i = 0; i < m1[layer].size(); ++i) m1[layer][i] = (uint8_t) (a_bytes[layer][i] ^ 0x3C);
    }
    {
        Chunked fake;
        fake.data = m1;
        need(s.restore_cells_read(shape_of(img, cut), fake, cut), "streamed restore of a prefix");
    }
    std::vector<bc::ConversationKv> cut_after;
    need(s.save_cells(cut_after, cut), "save_cells of the prefix");
    check(image_bytes(cut_after) == m1, "the prefix's bytes landed" + at_kv);

    // End to end through the real disk tier: cells_source -> ConversationStore::write -> load with a
    // file-backed ConversationKvRead -> restore_cells_read. This is the path a restore takes when
    // capture_admit refuses the whole image (incoming_kv set); the fakes above only proved the
    // session side of it. No serve runtime, no RAM admission: the read is taken from the files
    // directly, twice, because a streamed restore is not retained in any tier.
    // The prefix restore above left cells_valid_ at cut, so put the full range back first.
    {
        Chunked full;
        full.data = a_bytes;
        check(s.restore_cells_read(shape_of(img, n), full, n).ok(), "full range restored before the store write" + at_kv);
        std::vector<bc::ConversationKv> restored;
        check(s.save_cells(restored, n).ok(), "save_cells of the restored full range" + at_kv);
        check(image_bytes(restored) == a_bytes, "full range is back before the store write" + at_kv);
    }
    {
        std::vector<int32_t> ids(prompt.begin(), prompt.begin() + (size_t) n);
        std::vector<bc::ConversationImageKey> imgs;
        bc::SavedConversation head;
        head.adapter = 0;
        bc::RunningState rs;
        check(s.running_state(n, true, rs).ok(), "running state for the store write" + at_kv);
        head.live.state_a.resize(rs.bytes());
        std::memcpy(head.live.state_a.edit(), rs.head.data(), rs.head.size());
        std::string rse;
        check(bc::running_copy_out(rs, head.live.state_a.edit(), rse), "running state lands on the host" + at_kv);
        bc::ConversationSource src = bc::conversation_image_source(head);
        src.ids = &ids;
        src.imgs = &imgs;
        check(s.cells_source(src.kv, n).ok(), "cells_source for the store write" + at_kv);
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("basalt-cells-store-" + std::to_string((long long) basalt::platform::process_id())))
                                    .string();
        bc::ConversationStore store;
        std::string serr;
        check(store.open(dir, 0x5207ULL, 256ull << 20, serr), "open the test store" + at_kv);
        check(store.write(src, serr), "write the streamed park to disk" + at_kv);
        check(store.stats().streamed == 1, "the park went through the streamed write path" + at_kv);
        // best() caps a match at prompt length - 1: it is called with a prompt that extends the
        // park, so query with one extra token past the parked prefix, as a resume does.
        std::vector<int32_t> query = ids;
        query.push_back(12345);
        const auto match = store.best(query.data(), query.size(), {}, 0);
        check(match.tokens == n,
              "the store matches the parked prefix (got " + std::to_string(match.tokens) + ")" + at_kv);
        for (int attempt = 0; attempt < 2; ++attempt) {
            bc::SavedConversation image;
            std::unique_ptr<bc::ConversationKvRead> reader;
            check(store.load(match, image, serr, &reader) && reader,
                  "load leaves the K/V in its files" + at_kv + (reader ? "" : ": " + serr));
            check(image.live.ids.size() == (size_t) n, "loaded image carries the parked ids" + at_kv);
            bool shapes_only = image.kv.size() == img.size();
            for (size_t layer = 0; shapes_only && layer < image.kv.size(); ++layer)
                shapes_only = image.kv[layer].k.size() == 0 && image.kv[layer].v.size() == 0 &&
                              image.kv[layer].k_scale.size() == 0 && image.kv[layer].v_scale.size() == 0 &&
                              image.kv[layer].pooled.size() == 0 && image.kv[layer].cells == n;
            check(shapes_only, "loaded image is shapes only, payload still in the files" + at_kv);
            // Overwrite the live cells with the XOR-modified bytes first: without this the
            // final comparison would pass even if the file-backed restore copied nothing,
            // since the live range still holds the parked bytes from the pre-write restore.
            {
                Chunked changed;
                changed.data = m;
                check(s.restore_cells_read(shape_of(img, n), changed, n).ok(),
                      "overwrite live cells before the file-backed restore" + at_kv);
                std::vector<bc::ConversationKv> live;
                check(s.save_cells(live, n).ok(), "save_cells of the overwritten range" + at_kv);
                check(image_bytes(live) != a_bytes, "live cells differ from the parked image" + at_kv);
            }
            check(s.restore_cells_read(image.kv, *reader, n).ok(), "restore from the file-backed read" + at_kv);
            std::vector<bc::ConversationKv> back;
            check(s.save_cells(back, n).ok(), "save_cells after file-backed restore" + at_kv);
            check(image_bytes(back) == a_bytes,
                  "file-backed streamed restore reproduces the parked bytes" + at_kv);
            reader.reset();
        }
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MISTRAL5_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    const bool host_test = std::getenv("BASALT_MISTRAL5_HOST_VMM_TEST") != nullptr;
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || (devices < 2 && !host_test)) {
        std::printf("skip: no Mistral 5 Nano pack (argument or BASALT_MISTRAL5_PACK), no GPU, or fewer than two GPUs\n");
        return 77;
    }
    bool ran = false;
    std::string id_fp8, id_int8;
    if (devices >= 2) {
        run(pack, "fp8", id_fp8);
        run(pack, "int8", id_int8);
        check(id_fp8 != id_int8, "the two KV formats are different disk identities: \"" + id_fp8 + "\" vs \"" + id_int8 +
                                     "\"");
        ran = true;
    }
    if (host_test) {
        if (basalt::core::vmm::host_granularity() == 0) {
            std::printf("skip: host NUMA VMM is unavailable\n");
        } else {
            std::string id_host;
            run(pack, "fp8", id_host, true);
            ran = true;
        }
    }
    if (!ran) {
        std::printf("skip: no peer pair or usable host-VMM configuration\n");
        return 77;
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
