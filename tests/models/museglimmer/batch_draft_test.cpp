// tests/models/museglimmer/batch_draft_test.cpp - the drafter in batch rounds on a pack: four slots decode a window
// together (the drafter's context of every segment committed in one pass) and four others the same windows alone; then
// the first four draft in one shared pass (draft_batch) and their twins in two passes of two. The batch's next tokens,
// and every slot's draft ids and confidences, must be its twin's bit for bit: the rings the batch wrote are the ones each
// slot's own commit writes, and a block's path does not depend on the blocks beside it in its pass. A twin's block drafted
// alone (draft_begin) offers the solo window's tree: its nodes marked by the chance 2, the first the path's first draft.
// Needs a Muse Glimmer pack with its drafter (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either.
#include "models/museglimmer/adapter.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

constexpr int kSlots = 4, kDrafts = 15, kWindow = 3;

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
    {
        program::CommonOptions o;
        o.model = pack;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2 * kSlots;
    req.draft = true;
    req.spec = 16;
    model::Started started;
    need(a->start(req, started), "start");
    check((int) started.sessions.size() == 2 * kSlots, "eight slots start");
    // slot i and its twin kSlots + i hold the same prompt; the prompts differ in length and in tokens
    const std::vector<std::vector<int32_t>> prompts = {
        {954, 7963, 323, 11698, 373}, {954, 7963, 323, 6996, 373, 310}, {26, 589, 3168, 373}, {702, 1574, 954, 6996, 323, 290, 6996}};
    std::vector<model::ModelSession*> s;
    for (auto& p : started.sessions) s.push_back(p.get());
    int32_t next[2 * kSlots] = {};
    int64_t pos[2 * kSlots] = {};
    for (int i = 0; i < 2 * kSlots; ++i) {
        const std::vector<int32_t>& p = prompts[(size_t) (i % kSlots)];
        need(s[(size_t) i]->prepare(), "prepare");
        check(!s[(size_t) i]->draft_on_admission(), "the batch defers drafting to the shared rounds");
        need(s[(size_t) i]->kv_back(256), "kv_back");
        model::DecodeRequest r;
        r.tokens = p.data(), r.n_tokens = (int) p.size(), r.pos = 0, r.next_token = &next[i];
        need(s[(size_t) i]->decode_window(r), "prompt");
        pos[i] = (int64_t) p.size();
    }
    // a window of three rows each: the pick and two fixed tokens; the first four together, their twins alone
    int32_t win[2 * kSlots][kWindow];
    model::DecodeRequest w[2 * kSlots];
    for (int i = 0; i < 2 * kSlots; ++i) {
        win[i][0] = next[i], win[i][1] = 323, win[i][2] = 290;
        w[i].tokens = win[i], w[i].n_tokens = kWindow, w[i].pos = pos[i], w[i].next_token = &next[i];
    }
    need(s[0]->decode_batch(s.data(), w, kSlots), "decode_batch");
    for (int i = kSlots; i < 2 * kSlots; ++i) need(s[(size_t) i]->decode_window(w[i]), "decode_window");
    bool same_next = true;
    for (int i = 0; i < kSlots; ++i) same_next = same_next && next[i] == next[kSlots + i];
    check(same_next, "the batch window's picks are the lone windows'");
    for (int i = 0; i < 2 * kSlots; ++i) pos[i] += kWindow;
    // the first four draft in one pass, their twins in two passes of two
    int n_want[2 * kSlots];
    for (int i = 0; i < 2 * kSlots; ++i) n_want[i] = kDrafts;
    int32_t ids[2 * kSlots][16] = {};
    float conf[2 * kSlots][16] = {};
    int n[2 * kSlots] = {};
    need(s[0]->draft_batch(s.data(), next, pos, n_want, kSlots), "draft_batch");
    for (int i = 0; i < kSlots; ++i) need(s[(size_t) i]->draft_end(ids[i], conf[i], kDrafts, n[i], {}), "draft_end");
    for (int i = kSlots; i < 2 * kSlots; i += 2) {
        need(s[(size_t) i]->draft_batch(s.data() + i, next + i, pos + i, n_want + i, 2), "draft_batch");
        for (int k = i; k < i + 2; ++k) need(s[(size_t) k]->draft_end(ids[k], conf[k], kDrafts, n[k], {}), "draft_end");
    }
    for (int i = 0; i < kSlots; ++i) {
        const int t = kSlots + i;
        std::printf("  slot %d: %d drafts, first %d %.4f (twin: %d drafts, first %d %.4f)\n", i, n[i], ids[i][0], conf[i][0], n[t],
                    ids[t][0], conf[t][0]);
        check(n[i] == kDrafts && n[t] == kDrafts && std::memcmp(ids[i], ids[t], sizeof ids[i]) == 0 &&
                  std::memcmp(conf[i], conf[t], sizeof conf[i]) == 0,
              "slot " + std::to_string(i) + "'s drafts in the pass of four are its twin's in a pass of two, bit for bit");
    }
    // Two passes with unequal prefixes. Compare one full head window and one row over its capacity
    // with the same blocks scored a pass at a time.
    for (int extra : {0, 1}) {
        int want[] = {1, 9, 7, 15, 3, 12, 5, 12 + extra};
        for (int i = 0; i < 2 * kSlots; i += kSlots) {
            need(s[i]->draft_batch(s.data() + i, next + i, pos + i, want + i, kSlots), "reference pass");
            for (int j = i; j < i + kSlots; ++j)
                need(s[j]->draft_end(ids[j], conf[j], kDrafts, n[j], {}), "reference drafts");
        }
        need(s[0]->draft_batch(s.data(), next, pos, want, 2 * kSlots), "two draft passes");
        for (int i = 0; i < 2 * kSlots; ++i) {
            int32_t got[16] = {};
            float prob[16] = {};
            int len = 0;
            need(s[i]->draft_end(got, prob, kDrafts, len, {}), "two-pass drafts");
            check(len == want[i] && n[i] == len && std::memcmp(got, ids[i], len * sizeof(*got)) == 0 &&
                      std::memcmp(prob, conf[i], len * sizeof(*prob)) == 0,
                  "two-pass draft ids and confidences match for slot " + std::to_string(i));
        }
    }
    // each twin alone: the solo window's tree
    for (int i = kSlots; i < 2 * kSlots; ++i) {
        int32_t tids[16] = {};
        float tconf[16] = {};
        int tn = 0;
        need(s[(size_t) i]->draft_begin(next[i], pos[i], kDrafts), "draft_begin");
        need(s[(size_t) i]->draft_end(tids, tconf, kDrafts, tn, {}), "draft_end");
        bool marked = tn == kDrafts;
        for (int k = 0; k < tn; ++k) marked = marked && tconf[k] == 2.0f;
        check(marked && tids[0] == ids[i][0],
              "slot " + std::to_string(i) + " alone offers a tree of " + std::to_string(kDrafts) + " marked nodes led by its path's first draft");
    }
    // Fill all 64 rows, then vary the offsets and mix in a sampled request. Even with one greedy draw over
    // the whole head each slot must retain its own last row for a logprob query and a later redraw.
    kernels::SamplerParams sampled;
    sampled.temperature = 0.6f;
    sampled.seed = 37;
    for (int pass = 0; pass < 3; ++pass) {
        int32_t rows[2 * kSlots][16] = {};
        for (int i = 0; i < 2 * kSlots; ++i) {
            w[i] = {};
            ids[i][15] = 323;
            w[i].tokens = ids[i];
            w[i].n_tokens = pass == 0 ? 16 : 1 + i % kSlots;
            w[i].pos = pos[i];
            w[i].row_tokens = rows[i];
            if (pass == 2 && i % kSlots == 1) w[i].sampling = &sampled;
            pos[i] += w[i].n_tokens;
        }
        need(s[0]->decode_batch(s.data(), w, kSlots), "draw batch");
        for (int i = 0; i < kSlots; ++i) {
            const int j = kSlots + i;
            need(s[(size_t) j]->decode_window(w[j]), "draw alone");
            const int last = w[i].n_tokens - 1;
            check(std::memcmp(rows[i], rows[j], (size_t) w[i].n_tokens * sizeof(int32_t)) == 0,
                  "slot " + std::to_string(i) + " has the same picks in the batch and alone");
            float lp[2][kernels::kLogprobStride] = {};
            for (int k = 0; k < 2; ++k) {
                const int t = k == 0 ? i : j;
                need(s[(size_t) t]->row_logprobs(last, 1, rows[t] + last, 0, lp[k]), "last logprob");
            }
            check(lp[0][0] == lp[1][0], "slot keeps the last pick's logprob");
            int32_t redraw = -1;
            need(s[(size_t) i]->resample_row(last, nullptr, nullptr, redraw), "redraw");
            check(redraw == rows[i][last], "slot redraws the same last pick");
        }
    }
    // Reject per-session row_tokens requests exceeding verify_rows() (16) before batch_take can overflow logits_.
    {
        int32_t over_tok[17];
        int32_t over_out[17] = {};
        for (int k = 0; k < 17; ++k) over_tok[k] = 323;
        model::DecodeRequest over[2] = {};
        over[0].tokens = over_tok;
        over[0].n_tokens = 17;
        over[0].pos = pos[0];
        over[0].row_tokens = over_out;
        over[1].tokens = over_tok;
        over[1].n_tokens = 1;
        over[1].pos = pos[1];
        over[1].next_token = &next[1];
        const model::Result r_over = s[0]->decode_batch(s.data(), over, 2);
        check(!r_over.ok() && r_over.status == model::Status::Refused,
              "batch_reserve refuses a per-session row_tokens window larger than verify_rows()");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
