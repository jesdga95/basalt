// tests/models/museglimmer/skip_resume_test.cpp - a read stopped right after prompt chunks that passed the drafter by
// (note_skip), then resumed by a read that stops sooner than the first one would have, against one session that reads the
// same final prompt whole, then one chunk a call, which passes nothing by. All three then decode greedily with their own
// drafter and must give the same token ids and the same drafts: the first block after the stop reads only rows above the
// last chunk the stopped read took. That read ends after chunk 0, or after chunk 1 on a split whose main card had started
// that chunk already (split_ahead: chunk 0 leaves no taps to hold). The resumed read's stop is put at the ring boundary
// of its last chunk and one row either side: a chunk passes the drafter by when its end plus the rings' cells is at
// most the read's stop
// (draft_reaches), so at the boundary B = that end + cells the whole read skips it too, one row before B the whole read
// drafts it while the resumed one cannot, and one row after B both skip it.
// Needs a Muse Glimmer pack with its drafter (argument or BASALT_MUSEGLIMMER_PACK) and a GPU (two for the split); a
// token file (comma-separated ids, data/bench/museglimmer/prefill.ids) as the second argument gives the prompt real text,
// else it is pseudo-random. The third argument is the KV type (nvfp4), the fourth the split's first layer on the second
// card (36). Exits 77 without a pack or GPU.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/pack.hpp"

#include "basalt/model/multi_gpu.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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

constexpr int kDrafts = 15;

struct Decoded {
    std::vector<int32_t> ids, drafts;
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
        d.drafts.insert(d.drafts.end(), ids, ids + n);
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
    const std::string kv = argc > 3 ? argv[3] : "nvfp4";
    const int cut = argc > 4 ? std::atoi(argv[4]) : 36;
    int64_t cells = 0;
    int chunk = 0;
    {
        models::museglimmer::Pack pk;
        std::string perr;
        if (!models::museglimmer::open_pack(pack, pk, perr)) {
            std::fprintf(stderr, "%s\n", perr.c_str());
            return 1;
        }
        cells = models::museglimmer::draft_ring_cells(pk.geo.draft);
        models::museglimmer::CardCut two;
        two.n_layers = pk.geo.n_layers;
        if (devices >= 2) two.devices = {0, 1}, two.first = {0, cut};
        chunk = models::museglimmer::prompt_grid(pk, two, 0);
    }
    {
        program::CommonOptions o;
        o.model = pack;
        o.kv = kv;
        if (const auto code = a->finish_flags(o)) return *code;
        if (cut < 1) {
            std::fprintf(stderr, "the split's cut is a layer from 1 up\n");
            return 2;
        }
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    const int64_t first_stop = 3 * chunk + cells;   // the stopped read's own stop: chunks 0, 1 and 2 pass the drafter by
    const int tokens = 256;

    std::vector<int32_t> p;
    if (argc > 2) {
        std::ifstream f(argv[2]);
        std::stringstream all;
        all << f.rdbuf();
        std::string ids = all.str();
        std::replace(ids.begin(), ids.end(), ',', ' ');
        std::istringstream in(ids);
        for (int32_t t; in >> t;) p.push_back(t);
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
    std::printf("drafter ring: %lld cells; chunks of %d; first read's stop %lld; kv %s; prompt %s\n", (long long) cells, chunk,
                (long long) first_stop, kv.c_str(), text ? argv[2] : "pseudo-random");

    for (int c = 0; c < 3; ++c) {
        // a fresh start a case: two sessions of a 30B split leave the main card little room for more
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = first_stop + tokens + 2 * kDrafts + 64;
        req.sessions = 2;
        req.draft = true;
        req.spec = 16;
        req.kv = kv;
        if (devices >= 2) {
            req.gpus.mode = program::GpuMode::Split;
            req.gpus.diag_cut = cut;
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
        if (devices >= 2) std::printf("cards: two, split at layer %d\n", cut);
        else std::printf("cards: one\n");
        model::ModelSession& resumed = *started.sessions[0];
        model::ModelSession& whole = *started.sessions[1];
        need(resumed.prepare(), "prepare");
        need(whole.prepare(), "prepare");
        // the first read, stopped after its first progress report: the chunks read by then passed the drafter by
        int reached = 0;
        need(read(resumed, p, 0, first_stop, [&] { return reached > 0; }, &reached), "stopped read");
        const auto& m = static_cast<const models::museglimmer::MuseGlimmerModel&>(*started.model);
        const bool ended = reached == (models::museglimmer::split_ahead(m.pack(), m.cut(), false) ? 2 : 1) * chunk;
        check(ended, "the first read stopped after the chunks it had started (" + std::to_string(reached) + ")");
        if (!ended) continue;
        const int64_t B = reached + cells;   // the ring boundary of the last chunk read for the read's stop
        const int64_t stop = B - 1 + c;
        const char* edge = c == 0 ? "B - 1" : c == 1 ? "B" : "B + 1";
        std::printf("--- stop %lld (%s): the first read stopped at %d of %lld; its last chunk in the whole read: %s\n", (long long) stop,
                    edge, reached, (long long) first_stop, c == 0 ? "drafted" : "skipped");
        // resumed: the rest up to the new, sooner stop; whole: the same final prompt in one read
        need(read(resumed, p, reached, stop), "resumed read");
        need(read(whole, p, 0, stop), "whole read");
        const Decoded dr = spec_greedy(resumed, p[(size_t) stop], stop, tokens);
        const Decoded dw = spec_greedy(whole, p[(size_t) stop], stop, tokens);
        for (int64_t at = 0; at < stop; at += chunk) need(read(whole, p, at, std::min<int64_t>(at + chunk, stop)), "chunk read");
        const Decoded dc = spec_greedy(whole, p[(size_t) stop], stop, tokens);   // no chunk passed the drafter by
        const std::string where = "stop " + std::to_string(stop) + " (" + edge + "): ";
        std::printf("    drafts accepted: resumed %ld of %ld, whole %ld of %ld, chunk by chunk %ld of %ld | first ids %d %d %d %d\n",
                    dr.accepted, dr.offered, dw.accepted, dw.offered, dc.accepted, dc.offered, dr.ids[0], dr.ids[1], dr.ids[2], dr.ids[3]);
        check(dr.ids == dc.ids && dw.ids == dc.ids, where + std::to_string(tokens) + " greedy ids, the same in all three");
        check(dr.drafts == dc.drafts, where + "the resumed read's drafts are the chunk by chunk read's");
        check(dw.drafts == dc.drafts, where + "the whole read's drafts are the chunk by chunk read's");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
