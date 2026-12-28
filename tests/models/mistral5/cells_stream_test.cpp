// tests/models/mistral5/cells_stream_test.cpp - Mistral 5 Nano's streamed conversation-cache route: cells_source hands
// out exactly what save_cells captures (and stamps the same fields), restore_cells_read lands a disk read's pieces
// where save_cells reads them back - with the bytes deliberately altered so a misplaced write shows - positions that
// were never run and a read that fails mid-delivery are refused with the range left unserveable, and the two KV
// formats give the disk tier different identities. Needs a Mistral 5 Nano pack (argument or BASALT_MISTRAL5_PACK)
// and a GPU; exits 77 without either.
#include "basalt/core/conversation_stream.hpp"
#include "basalt/model/adapter.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace bm = basalt::model;
namespace bc = basalt::core;
namespace m5 = basalt::models::mistral5;

namespace basalt::models::mistral5 {  // the model's own factory (declared as tp2_parity.cpp does)
std::unique_ptr<basalt::model::ModelAdapter> make_adapter();
}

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

// The whole-image capture: the one layer's bytes as the store would hold them.
std::vector<uint8_t> image_bytes(const std::vector<bc::ConversationKv>& img) {
    std::vector<uint8_t> out;
    const_cast<bc::ConversationBuffer&>(img[0].k).visit(0, img[0].k.size(),
                                                        [&](uint8_t* p, size_t n, size_t) {
                                                            out.insert(out.end(), p, p + n);
                                                            return true;
                                                        });
    return out;
}

// A disk read left the K/V in its files: shapes-only, bytes() carries the sizes, read() hands them over in pieces.
class Chunked final : public bc::ConversationKvRead {
public:
    std::vector<uint8_t> data;
    uint64_t chunk = 100003;
    long long fail_after = -1;
    size_t layers() const override { return 1; }
    uint64_t bytes(size_t, int part) const override { return part == 0 ? data.size() : 0; }
    bool read(const bc::ConversationKvSink& sink, std::string& error) override {
        long long pieces = 0;
        for (uint64_t at = 0; at < data.size(); at += chunk) {
            if (fail_after >= 0 && pieces++ >= fail_after) { error = "injected mid-delivery failure"; return false; }
            const uint64_t n = std::min<uint64_t>(chunk, data.size() - at);
            if (!sink(0, 0, at, data.data() + at, n)) return false;
        }
        return true;
    }
};

std::vector<bc::ConversationKv> shape_of(const std::vector<bc::ConversationKv>& img, int64_t cells) {
    std::vector<bc::ConversationKv> sh(1);
    sh[0].format = img[0].format;
    sh[0].cells = cells;
    sh[0].head_dim = img[0].head_dim;
    sh[0].page_size = img[0].page_size;
    return sh;  // buffers empty: where a disk read left them
}

void run(const std::string& pack, const char* kv, std::string& identity) {
    constexpr int kContext = 8192, kPrompt = 2048;
    const std::unique_ptr<bm::ModelAdapter> a = m5::make_adapter();
    bm::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    // The production shape: a peer card holds experts, 30 GiB of RAM tier behind them. A bare single-card start
    // tries to place the expert homes on one 16 GiB card and runs out of device memory mid-load.
    req.gpus.mode = basalt::program::GpuMode::Peer;
    for (int c = 0; c < 2; ++c) {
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
    const std::string at_kv = std::string(" (--kv ") + kv + ")";

    std::string id;
    check(s.disk_identity_extra(id) && !id.empty(), "the disk identity carries words" + at_kv);
    identity = id;

    // the whole image, then the same thing a streamed write would hand the store
    std::vector<bc::ConversationKv> img;
    need(s.save_cells(img, n), "save_cells");
    const std::vector<uint8_t> a_bytes = image_bytes(img);
    check(!a_bytes.empty(), "the whole image is not empty");
    std::vector<bc::ConversationKvSource> src;
    need(s.cells_source(src, n), "cells_source");
    check(src.size() == 1, "one cell layer");
    const bc::ConversationKvSource& k0 = src[0];
    check(k0.format == img[0].format && k0.cells == img[0].cells && k0.head_dim == img[0].head_dim &&
              k0.page_size == img[0].page_size && k0.heads == img[0].heads && k0.pooled_rows == img[0].pooled_rows &&
              k0.idx_dim == img[0].idx_dim && k0.held_from == img[0].held_from,
          "the source stamps the whole image's fields" + at_kv);
    check(!k0.shared, "the session's range is not shared");
    check(k0.parts[0].size == a_bytes.size() && k0.parts[1].size == 0 && k0.parts[2].size == 0 &&
              k0.parts[3].size == 0 && k0.parts[4].size == 0,
          "one part, the whole range, nothing else");
    std::vector<uint8_t> s_bytes;
    bool read_ok = true;
    for (uint64_t off = 0; off < k0.parts[0].size && read_ok; off += 1u << 20) {
        const uint64_t len = std::min<uint64_t>(1u << 20, k0.parts[0].size - off);
        const size_t base = s_bytes.size();
        s_bytes.resize(base + (size_t) len);
        read_ok = k0.parts[0].read(off, s_bytes.data() + base, len);
    }
    check(read_ok && s_bytes == a_bytes, "the source's bytes match the whole image exactly" + at_kv);
    // A second card makes a wrong-device leak observable after an intentionally invalid source read.
    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 1) {
        int original = 0;
        if (cudaGetDevice(&original) == cudaSuccess) {
            for (int previous = 0; previous < devices; ++previous) {
                if (cudaSetDevice(previous) != cudaSuccess) continue;
                const bool read_ok = k0.parts[0].read(0, nullptr, 1);
                int after = -1;
                check(!read_ok, "an invalid source read reports failure" + at_kv);
                check(cudaGetDevice(&after) == cudaSuccess && after == previous,
                      "a failed source read restores the caller device" + at_kv);
                (void) cudaGetLastError();
            }
            (void) cudaSetDevice(original);
        }
    }
    check(!s.cells_source(src, n + 1).ok(), "positions past the run are refused");

    // restore altered bytes so a misplaced write cannot agree with what was there
    std::vector<uint8_t> m(a_bytes.size());
    for (size_t i = 0; i < m.size(); ++i) m[i] = (uint8_t) (a_bytes[i] ^ 0x5A);
    {
        Chunked fake;
        fake.data = m;
        fake.fail_after = 3;  // the fourth piece never arrives
        check(!s.restore_cells_read(shape_of(img, n), fake, n).ok(), "a mid-delivery failure is refused" + at_kv);
        check(!s.cells_source(src, n).ok(), "the half-restored range serves nothing");
        std::vector<bc::ConversationKv> invalid;
        check(!s.save_cells(invalid, n).ok(), "whole-image save refuses a half-restored range" + at_kv);
    }
    {
        Chunked fake;
        fake.data = m;
        need(s.restore_cells_read(shape_of(img, n), fake, n), "streamed restore");
    }
    std::vector<bc::ConversationKv> unrun;
    check(!s.save_cells(unrun, n + 1).ok(), "whole-image save refuses backed but unrun positions" + at_kv);
    std::vector<bc::ConversationKv> after;
    need(s.save_cells(after, n), "save_cells after restore");
    check(image_bytes(after) == m, "every altered byte landed where save_cells reads it" + at_kv);
    need(s.cells_source(src, n), "cells_source after a good restore");
    {
        auto extra = img;
        extra[0].k.resize(extra[0].k.size() + 1);
        check(!s.restore_cells(extra, n).ok(), "whole-image restore rejects an oversized cell buffer" + at_kv);
    }

    // exact-shape rule: each field the serializer stamps is checked before a byte is written, and a
    // refused shape leaves the last good range serving
    {
        Chunked fake;
        fake.data = m;
        const auto bad = [&](const char* what, void (*mut)(bc::ConversationKv&)) {
            auto sh = shape_of(img, n);
            mut(sh[0]);
            check(!s.restore_cells_read(sh, fake, n).ok(), std::string("a shape with ") + what + " is refused" + at_kv);
            check(s.cells_source(src, n).ok(), "the last good range still serves after a refused shape" + at_kv);
        };
        bad("page_size 2", [](bc::ConversationKv& k) { k.page_size = 2; });
        bad("heads 1", [](bc::ConversationKv& k) { k.heads = 1; });
        bad("pooled_rows 1", [](bc::ConversationKv& k) { k.pooled_rows = 1; });
        bad("idx_dim 1", [](bc::ConversationKv& k) { k.idx_dim = 1; });
        bad("held_from 0", [](bc::ConversationKv& k) { k.held_from = 0; });
        bad("another format", [](bc::ConversationKv& k) { k.format += 1; });
        bad("another cell count", [](bc::ConversationKv& k) { k.cells -= 1; });
        bad("nonempty k buffer", [](bc::ConversationKv& k) { k.k.resize(1); });
        bad("nonempty v buffer", [](bc::ConversationKv& k) { k.v.resize(1); });
        bad("nonempty k-scale buffer", [](bc::ConversationKv& k) { k.k_scale.resize(1); });
        bad("nonempty v-scale buffer", [](bc::ConversationKv& k) { k.v_scale.resize(1); });
        bad("nonempty pooled buffer", [](bc::ConversationKv& k) { k.pooled.resize(1); });
    }

    // a cut-at-prefix conversation: shorter cells, shorter bytes
    const int64_t cut = n / 3;
    std::vector<uint8_t> m1((size_t) cut * img[0].head_dim);
    for (size_t i = 0; i < m1.size(); ++i) m1[i] = (uint8_t) (a_bytes[i] ^ 0x3C);
    {
        Chunked fake;
        fake.data = m1;
        need(s.restore_cells_read(shape_of(img, cut), fake, cut), "streamed restore of a prefix");
    }
    std::vector<bc::ConversationKv> cut_after;
    need(s.save_cells(cut_after, cut), "save_cells of the prefix");
    check(image_bytes(cut_after) == m1, "the prefix's bytes landed" + at_kv);
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MISTRAL5_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Mistral 5 Nano pack (argument or BASALT_MISTRAL5_PACK) or no GPU\n");
        return 77;
    }
    std::string id_fp8, id_int8;
    run(pack, "fp8", id_fp8);
    run(pack, "int8", id_int8);
    check(id_fp8 != id_int8, "the two KV formats are different disk identities: \"" + id_fp8 + "\" vs \"" + id_int8 +
                                 "\"");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
