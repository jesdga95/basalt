// tests/models/museglimmer/skip_resume_test.cpp - a read stopped right after a prompt chunk that passed the drafter by
// (note_skip), then resumed by a read that stops sooner than the first one would have, against one session that reads the
// same final prompt whole. Both then decode greedily with their own drafter (path windows on a split, a tree on one
// card) and must give the same token ids; their draft acceptance may differ. The stop is asked for after chunk 0; a split
// that reads a chunk ahead (split_ahead) finishes the one its first card has begun, so the read ends after chunk 1 there.
// The resumed read's stop is put at the ring boundary of the last chunk read and one row either side: that chunk (its end
// at E) passes the drafter by when E plus the rings' cells is at most the read's stop (draft_reaches), so at the boundary
// B = E + cells the whole read skips it too, one row before B the whole read drafts it while the resumed one cannot, and
// one row after B both skip it.
// Needs a Muse Glimmer pack with its drafter (argument or BASALT_MUSEGLIMMER_PACK) and a GPU (two for the split); a
// token file (comma-separated ids, data/bench/museglimmer/prefill.ids) as the second argument gives the prompt real text,
// else it is pseudo-random. Exits 77 without a pack or GPU.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"

#include "basalt/model/multi_gpu.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

constexpr int kChunk = models::museglimmer::kChunk;
constexpr int kDrafts = 15;

struct Decoded {
    std::vector<int32_t> ids;
    long offered = 0, accepted = 0;
};

// Greedy tokens after a read that ended before position `pos`, its token `first`: a decode window of that token, then
// windows of the anchor and the drafter's drafts, kept while they match the picks (a verified tree reports its own count).
Decoded spec_greedy(model::ModelSession& s, int32_t first, int64_t pos, int want) {
    Decoded d;
    int32_t anchor = first, next = -1;
    model::DecodeRequest r;
    r.tokens = &anchor, r.n_tokens = 1, r.pos = pos, r.next_token = &next;
    need(s.decode_window(r), "decode");
    d.ids.push_back(next);
    anchor = next;
    ++pos;
    while ((int) d.ids.size() < want) {
        int32_t ids[kDrafts] = {};
        float conf[kDrafts] = {};
        int n = 0;
        need(s.draft_begin(anchor, pos, kDrafts), "draft_begin");
        need(s.draft_end(ids, conf, kDrafts, n, {}), "draft_end");
        int32_t win[kDrafts + 1] = {anchor};
        for (int i = 0; i < n; ++i) win[i + 1] = ids[i];
        int32_t row[kDrafts + 1] = {};
        int tree = -1;
        model::DecodeRequest w;
        w.tokens = win, w.n_tokens = n + 1, w.pos = pos, w.row_tokens = row, w.tree_accepted = &tree;
        need(s.decode_window(w), "window");
        int k = 0;
        if (tree >= 0) k = tree;
        else
            while (k < n && ids[k] == row[k]) ++k;
        for (int i = 0; i <= k; ++i) d.ids.push_back(row[i]);
        d.offered += n;
        d.accepted += k;
        pos += k + 1;
        anchor = row[k];
    }
    d.ids.resize((size_t) want);
    return d;
}

model::Result read(model::ModelSession& s, const std::vector<int32_t>& p, int64_t from, int64_t to,
                   const std::function<bool()>& stop = nullptr, int* reached = nullptr) {
    model::PrefillRequest r;
    r.tokens = p.data() + from;
    r.n_tokens = (int) (to - from);
    r.pos = from;
    r.total_tokens = r.n_tokens;
    r.rows_after = 0;
    if (reached) r.progress = [reached, from](int k) { *reached = (int) from + k; };
    if (stop) r.stop = stop;
    return s.prefill_chunk(r);
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    int64_t cells = 0;
    int read_end = kChunk;   // where the stopped read ends
    constexpr int kCut = 36;   // the benchmark's cut (main card first): layers 0-35, then 36-51
    {
        models::museglimmer::Pack pk;
        std::string perr;
        if (!models::museglimmer::open_pack(pack, pk, perr)) {
            std::fprintf(stderr, "%s\n", perr.c_str());
            return 1;
        }
        cells = models::museglimmer::draft_ring_cells(pk.geo.draft);
        models::museglimmer::CardCut cut;
        cut.n_layers = pk.geo.n_layers;
        cut.first = {0, kCut};
        cut.devices = {0, 1};
        if (devices >= 2 && models::museglimmer::split_ahead(pk, cut, true)) read_end = 2 * kChunk;
    }
    {
        program::CommonOptions o;
        o.model = pack;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    const int64_t B = read_end + cells;        // the ring boundary of the last chunk read for the read's stop
    const int64_t first_stop = 3 * kChunk + cells;   // the stopped read's own stop: chunks 0, 1 and 2 pass the drafter by
    const int tokens = 256;
    const int stops[3] = {(int) B - 1, (int) B, (int) B + 1};

    std::vector<int32_t> p;
    if (argc > 2) {
        std::ifstream f(argv[2]);
        std::string tok;
        while (std::getline(f, tok, ',')) p.push_back((int32_t) std::stol(tok));
    }
    const bool text = (int64_t) p.size() > first_stop + 1;
    if (!text) {
        p.assign((size_t) first_stop + 1, 0);
        uint32_t x = 12345;
        for (auto& t : p) {
            x = x * 1664525u + 1013904223u;
            t = 1000 + (int32_t) ((x >> 8) % 30000);
        }
    }
    std::printf("drafter ring: %lld cells; the stopped read ends at %d; ring boundary B = %lld; first read's stop %lld; prompt %s\n",
                (long long) cells, read_end, (long long) B, (long long) first_stop, text ? argv[2] : "pseudo-random");

    for (int c = 0; c < 3; ++c) {
        const int64_t stop = stops[c];
        // a fresh start a case: two sessions of a 30B split leave the main card little room for more
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = first_stop + tokens + 2 * kDrafts + 64;
        req.sessions = 2;
        req.draft = true;
        req.spec = 16;
        req.kv = "nvfp4";
        if (devices >= 2) {
            req.gpus.mode = program::GpuMode::Split;
            req.gpus.diag_cut = kCut;
            for (int dv = 0; dv < 2; ++dv) {
                model::GpuCards::Card k;
                k.device = dv;
                k.index = dv;
                k.label = "GPU " + std::to_string(dv);
                size_t free_b = 0, total_b = 0;
                cudaSetDevice(dv);
                cudaMemGetInfo(&free_b, &total_b);
                k.free = free_b;
                req.gpus.cards.push_back(k);
            }
        }
        cudaSetDevice(0);
        model::Started started;
        need(a->start(req, started), "start");
        check(started.sessions.size() == 2, "two sessions start");
        std::printf("cards: %s\n", devices >= 2 ? "two, split at layer 36" : "one");
        model::ModelSession& resumed = *started.sessions[0];
        model::ModelSession& whole = *started.sessions[1];
        need(resumed.prepare(), "prepare");
        need(whole.prepare(), "prepare");
        // the first read, stopped after its first progress report: its chunks passed the drafter by
        int reached = 0;
        need(read(resumed, p, 0, first_stop, [&] { return reached > 0; }, &reached), "stopped read");
        const char* edge = stop < B ? "B - 1" : stop == B ? "B" : "B + 1";
        std::printf("--- stop %lld (%s): the first read stopped at %d of %lld; its last chunk in the whole read: %s\n", (long long) stop,
                    edge, reached, (long long) first_stop, stop < B ? "drafted (its end + cells > stop)" : "skipped");
        check(reached == read_end, "the first read stopped at " + std::to_string(read_end) + " (" + std::to_string(reached) + ")");
        // resumed: the rest up to the new, sooner stop; whole: the same final prompt in one read
        need(read(resumed, p, reached, stop), "resumed read");
        need(read(whole, p, 0, stop), "whole read");
        const Decoded dr = spec_greedy(resumed, p[(size_t) stop], stop, tokens);
        const Decoded dw = spec_greedy(whole, p[(size_t) stop], stop, tokens);
        int same = 0;
        while (same < tokens && dr.ids[(size_t) same] == dw.ids[(size_t) same]) ++same;
        std::printf("    resumed: drafts accepted %ld of %ld | whole: %ld of %ld | first ids %d %d %d %d | identical prefix %d of %d\n",
                    dr.accepted, dr.offered, dw.accepted, dw.offered, dr.ids[0], dr.ids[1], dr.ids[2], dr.ids[3], same, tokens);
        check(dr.ids == dw.ids, "stop " + std::to_string(stop) + " (" + edge + "): the resumed read's " + std::to_string(tokens) +
                                    " greedy ids are the whole read's");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
