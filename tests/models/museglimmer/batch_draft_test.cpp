// tests/models/museglimmer/batch_draft_test.cpp - the drafter in batch rounds on a pack: four slots decode a window
// together (the drafter's context of every segment committed in one pass) and four others the same windows alone; then
// the first four draft in one shared pass (draft_batch) and their twins in two passes of two. The batch's next tokens,
// and every slot's draft ids and confidences, must be its twin's bit for bit: the rings the batch wrote are the ones each
// slot's own commit writes, and a block's path does not depend on the blocks beside it in its pass. A twin's block drafted
// alone (draft_begin) offers the solo window's tree: its nodes marked by the chance 2, the first the path's first draft.
// Last come rounds as a server runs them, short and long asks side by side: each slot writes what its twin writes alone and
// without drafts, and the slot that stays when the others end drafts and writes as its twin does, on the rings the rounds left.
// Needs a Muse Glimmer pack with its drafter (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. Pass --split
// after the pack to run it on two cards.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/core/start_refusal.hpp"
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
    const bool split = argc > 2 && std::string(argv[2]) == "--split";
    if (split && devices < 2) return 77;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2 * kSlots;
    req.draft = true;
    req.spec = 16;
    if (split) {
        req.gpus.mode = program::GpuMode::Split;
        req.gpus.given = {0.5, 0.5};
        for (int i = 0; i < 2; ++i) {
            model::GpuCards::Card c;
            c.device = c.index = i;
            c.label = "GPU " + std::to_string(i);
            size_t free = 0, total = 0;
            if (cudaSetDevice(i) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) return 1;
            c.free = free;
            req.gpus.cards.push_back(c);
        }
        if (cudaSetDevice(0) != cudaSuccess) return 1;
    }
    model::Started started;
    need(a->start(req, started), "start");
    check((int) started.sessions.size() == 2 * kSlots, "eight slots start");
    if (g_failures) return 1;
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
        if (i >= kSlots && !split) {
            // The twin reads all but the last token on the side scratch. Its taps must reach the same draft ring.
            model::PrefillRequest prefix;
            prefix.tokens = p.data(), prefix.n_tokens = prefix.total_tokens = r.n_tokens - 1, prefix.pos = 0, prefix.beside = true;
            need(s[(size_t) i]->prefill_chunk(prefix), "side prefill");
            r.tokens = p.data() + prefix.n_tokens, r.pos = prefix.n_tokens, r.n_tokens = 1;
        }
        need(s[(size_t) i]->decode_window(r), "prompt");
        if (i >= kSlots) check(next[i] == next[i - kSlots], "the twins pick the same token after the prompt");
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
    // Eight blocks against the same ones in two calls of four. A call's longest ask sets its blocks' rows, so both fours have the
    // same one: two passes with unequal prefixes, one full head window and one row over its capacity, then short blocks in one pass.
    for (const std::vector<int>& want : {std::vector<int>{1, 9, 7, 15, 3, 9, 5, 15}, {1, 9, 7, 15, 3, 10, 5, 15}, {4, 2, 3, 1, 1, 4, 2, 3}}) {
        int32_t ref[2 * kSlots][16] = {};
        float ref_conf[2 * kSlots][16] = {};
        int len[2 * kSlots] = {};
        for (int i = 0; i < 2 * kSlots; i += kSlots) {
            need(s[i]->draft_batch(s.data() + i, next + i, pos + i, want.data() + i, kSlots), "four blocks");
            for (int j = i; j < i + kSlots; ++j) need(s[j]->draft_end(ref[j], ref_conf[j], kDrafts, len[j], {}), "four blocks' drafts");
        }
        need(s[0]->draft_batch(s.data(), next, pos, want.data(), 2 * kSlots), "eight blocks");
        for (int i = 0; i < 2 * kSlots; ++i) {
            int32_t got[16] = {};
            float prob[16] = {};
            int k = 0;
            need(s[i]->draft_end(got, prob, kDrafts, k, {}), "eight blocks' drafts");
            check(k == want[(size_t) i] && len[i] == k && std::memcmp(got, ref[i], sizeof got) == 0 && std::memcmp(prob, ref_conf[i], sizeof prob) == 0,
                  "slot " + std::to_string(i) + "'s " + std::to_string(k) + " drafts beside seven blocks are those beside three, bit for bit");
        }
    }
    // each twin alone: the solo window's tree on one card or a split
    for (int i = kSlots; i < 2 * kSlots; ++i) {
        int32_t tids[16] = {};
        float tconf[16] = {};
        int tn = 0;
        need(s[(size_t) i]->draft_begin(next[i], pos[i], kDrafts), "draft_begin");
        need(s[(size_t) i]->draft_end(tids, tconf, kDrafts, tn, {}), "draft_end");
        bool marked = tn == kDrafts;
        for (int k = 0; k < tn; ++k) marked = marked && tconf[k] == 2.0f;
        check(marked && tids[0] == ids[i][0], "slot " + std::to_string(i) + " alone offers " + std::to_string(kDrafts) +
                                              " marked nodes of a tree led by its path's first draft");
    }
    // Fill all 64 rows, then vary the offsets, mix in a sampled request, run an all-sampled mixed top_k (20/64)
    // batch through sample_rows_sorted, and transition back to greedy. Every slot must match its lone twin bit-for-bit.
    kernels::SamplerParams sampled;
    sampled.temperature = 0.6f;
    sampled.seed = 37;
    kernels::SamplerParams sampled_k[2];
    sampled_k[0].temperature = 0.8f; sampled_k[0].top_k = 64; sampled_k[0].top_p = 0.95f; sampled_k[0].seed = 101;
    sampled_k[1].temperature = 0.7f; sampled_k[1].top_k = 20; sampled_k[1].top_p = 0.95f; sampled_k[1].seed = 202;
    for (int pass = 0; pass < 5; ++pass) {
        int32_t rows[2 * kSlots][16] = {};
        for (int i = 0; i < 2 * kSlots; ++i) {
            w[i] = {};
            ids[i][15] = 323;
            w[i].tokens = ids[i];
            w[i].n_tokens = pass == 0 ? 16 : 1 + i % kSlots;
            w[i].pos = pos[i];
            w[i].row_tokens = rows[i];
            if (pass == 2 && i % kSlots == 1) w[i].sampling = &sampled;
            if (pass == 3) w[i].sampling = &sampled_k[i % 2];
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
            next[i] = rows[i][last], next[j] = rows[j][last];
        }
    }
    // Single-GPU graph reuse: keep total rows (24, spanning row 16) and group widths (rg_win=4, rg_glob=4) fixed
    // across 8 stages (> kStage=4, wrapping the pinned staging ring twice) while shifting both slot membership/order
    // and the segment boundary across row 16 on the same captured graph.
    if (!split) {
        struct Stage { int slots[3]; int lens[3]; };
        const Stage stages[8] = {
            // Each first chunk needs five groups, keeping both group-count buckets at eight.
            {{0, 1, 2}, {10, 10, 4}}, {{1, 2, 3}, {11, 6, 7}},
            {{2, 3, 0}, {9, 8, 7}},   {{3, 0, 1}, {11, 8, 5}},
            {{0, 2, 3}, {9, 10, 5}},  {{3, 1, 0}, {6, 12, 6}},
            {{1, 3, 2}, {10, 9, 5}},  {{2, 0, 1}, {7, 11, 6}},
        };
        bool all_match = true;
        for (int st = 0; st < 8; ++st) {
            model::ModelSession* sub[3] = {};
            model::DecodeRequest req_b[3] = {}, req_t[3] = {};
            int32_t tok[3][16] = {}, out_b[3][16] = {}, out_t[3][16] = {};
            for (int k = 0; k < 3; ++k) {
                const int sl = stages[st].slots[k], len = stages[st].lens[k];
                sub[k] = s[(size_t) sl];
                tok[k][0] = next[sl];
                for (int r = 1; r < len; ++r) tok[k][r] = (r & 1) ? 323 : 290;
                req_b[k].tokens = tok[k], req_b[k].n_tokens = len, req_b[k].pos = pos[sl], req_b[k].row_tokens = out_b[k];
                req_t[k].tokens = tok[k], req_t[k].n_tokens = len, req_t[k].pos = pos[kSlots + sl], req_t[k].row_tokens = out_t[k];
            }
            need(sub[0]->decode_batch(sub, req_b, 3), "reused-graph row-16 stage");
            for (int k = 0; k < 3; ++k) {
                const int sl = stages[st].slots[k], tw = kSlots + sl, len = stages[st].lens[k], last = len - 1;
                need(s[(size_t) tw]->decode_window(req_t[k]), "reused-graph twin");
                all_match = all_match && std::memcmp(out_b[k], out_t[k], (size_t) len * sizeof(int32_t)) == 0;
                float lp_b[kernels::kLogprobStride] = {}, lp_t[kernels::kLogprobStride] = {};
                need(s[(size_t) sl]->row_logprobs(last, 1, out_b[k] + last, 0, lp_b), "reused-graph logprob");
                need(s[(size_t) tw]->row_logprobs(last, 1, out_t[k] + last, 0, lp_t), "reused-graph twin logprob");
                all_match = all_match && lp_b[0] == lp_t[0];
                next[sl] = out_b[k][last], next[tw] = out_t[k][last];
                pos[sl] += len, pos[tw] += len;
            }
        }
        check(all_match, "reused 24-row graph matches solo twins across 8 ring-wrapping stages with shifting slots and row-16 boundaries");
    }
    // Borrowed single-GPU batch logits lifetime: A+B lets A read copy_logits immediately, then staging B+C on the
    // same shared storage advances blog_gen so A's stale reads fail cleanly while B's stay exact.
    if (!split) {
        const int vocab = started.model->desc().n_vocab;
        std::vector<float> got_a((size_t) vocab), ref_a((size_t) vocab), got_b((size_t) vocab), ref_b((size_t) vocab);
        model::ModelSession* ab[2] = {s[0], s[1]};
        int32_t tok_ab[2] = {next[0], next[1]}, pick_ab[2] = {}, pick_t[2] = {};
        model::DecodeRequest req_ab[2] = {}, req_t[2] = {};
        for (int k = 0; k < 2; ++k) {
            req_ab[k].tokens = &tok_ab[k], req_ab[k].n_tokens = 1, req_ab[k].pos = pos[k], req_ab[k].next_token = &pick_ab[k];
            req_t[k].tokens = &tok_ab[k], req_t[k].n_tokens = 1, req_t[k].pos = pos[kSlots + k], req_t[k].next_token = &pick_t[k];
        }
        need(s[0]->decode_batch(ab, req_ab, 2), "lifetime batch A+B");
        for (int k = 0; k < 2; ++k) need(s[(size_t) (kSlots + k)]->decode_window(req_t[k]), "lifetime twin A+B");
        need(s[0]->copy_logits(0, got_a.data()), "A copy_logits after A+B");
        need(s[(size_t) kSlots]->copy_logits(0, ref_a.data()), "twin A copy_logits after A+B");
        check(std::memcmp(got_a.data(), ref_a.data(), got_a.size() * sizeof(float)) == 0,
              "A's borrowed batch logits match its solo twin before the next batch stages");
        for (int k = 0; k < 2; ++k) {
            next[k] = pick_ab[k], next[kSlots + k] = pick_t[k];
            ++pos[k], ++pos[kSlots + k];
        }
        model::ModelSession* bc[2] = {s[1], s[2]};
        int32_t tok_bc[2] = {next[1], next[2]}, pick_bc[2] = {}, pick_tbc[2] = {};
        model::DecodeRequest req_bc[2] = {}, req_tbc[2] = {};
        for (int k = 0; k < 2; ++k) {
            const int sl = k + 1;
            req_bc[k].tokens = &tok_bc[k], req_bc[k].n_tokens = 1, req_bc[k].pos = pos[sl], req_bc[k].next_token = &pick_bc[k];
            req_tbc[k].tokens = &tok_bc[k], req_tbc[k].n_tokens = 1, req_tbc[k].pos = pos[kSlots + sl], req_tbc[k].next_token = &pick_tbc[k];
        }
        need(s[1]->decode_batch(bc, req_bc, 2), "lifetime batch B+C");
        for (int k = 0; k < 2; ++k) need(s[(size_t) (kSlots + k + 1)]->decode_window(req_tbc[k]), "lifetime twin B+C");
        float lp_a[kernels::kLogprobStride] = {};
        int32_t redraw_a = -1;
        check(!s[0]->copy_logits(0, got_a.data()).ok() && !s[0]->row_logprobs(0, 1, &next[0], 0, lp_a).ok() &&
                  !s[0]->resample_row(0, nullptr, nullptr, redraw_a).ok(),
              "staging B+C on shared storage invalidates A's borrowed logits cleanly");
        need(s[1]->copy_logits(0, got_b.data()), "B copy_logits after B+C");
        need(s[(size_t) (kSlots + 1)]->copy_logits(0, ref_b.data()), "twin B copy_logits after B+C");
        check(std::memcmp(got_b.data(), ref_b.data(), got_b.size() * sizeof(float)) == 0,
              "B's borrowed batch logits match its solo twin after B+C");
        for (int k = 0; k < 2; ++k) {
            const int sl = k + 1;
            next[sl] = pick_bc[k], next[kSlots + sl] = pick_tbc[k];
            ++pos[sl], ++pos[kSlots + sl];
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
    // Rounds: every slot verifies as many drafts as it asked for and keeps the ones its picks confirm. The longest ask sets the
    // rows of all blocks, so that length changes from round to round. A twin writes the same number of tokens, one a window.
    std::vector<int32_t> said[2 * kSlots];
    for (const std::vector<int>& want : {std::vector<int>{1, 15, 3, 9}, {2, 4, 1, 3}, {15, 1, 1, 1}, {5, 6, 5, 2}, {1, 1, 1, 1}, {12, 3, 15, 7}}) {
        need(s[0]->draft_batch(s.data(), next, pos, want.data(), kSlots), "a round's drafts");
        int32_t seg[kSlots][16] = {}, picks[kSlots][16] = {};
        for (int i = 0; i < kSlots; ++i) {
            float chance[16] = {};
            int k = 0;
            seg[i][0] = next[i];
            need(s[(size_t) i]->draft_end(seg[i] + 1, chance, kDrafts, k, {}), "a slot's drafts");
            check(k == want[(size_t) i], "slot " + std::to_string(i) + " has the " + std::to_string(k) + " drafts it asked for");
            w[i] = {};
            w[i].tokens = seg[i], w[i].n_tokens = k + 1, w[i].pos = pos[i], w[i].row_tokens = picks[i];
        }
        need(s[0]->decode_batch(s.data(), w, kSlots), "a round's windows");
        for (int i = 0; i < kSlots; ++i) {
            int kept = 1;
            while (kept < w[i].n_tokens && picks[i][kept - 1] == seg[i][kept]) ++kept;
            said[i].insert(said[i].end(), picks[i], picks[i] + kept);
            next[i] = picks[i][kept - 1], pos[i] += kept;
        }
    }
    const auto step = [&](int t) {   // one token alone, without a draft
        int32_t pick = -1;
        w[t] = {};
        w[t].tokens = &next[t], w[t].n_tokens = 1, w[t].pos = pos[t], w[t].row_tokens = &pick;
        need(s[(size_t) t]->decode_window(w[t]), "a token alone");
        said[t].push_back(pick);
        next[t] = pick, ++pos[t];
    };
    for (int i = 0; i < kSlots; ++i) {
        const int t = kSlots + i;
        while (said[t].size() < said[i].size()) step(t);
        check(said[t] == said[i], "slot " + std::to_string(i) + " wrote " + std::to_string(said[i].size()) +
                                      " tokens in six rounds, the ones its twin writes alone");
    }
    // the other slots have ended: the first one drafts for a window of its own again
    for (int r = 0; r < 4; ++r) {
        int32_t alone[2][16] = {};
        float chance[2][16] = {};
        int len[2] = {};
        for (int k = 0; k < 2; ++k) {
            const int t = k * kSlots;
            need(s[(size_t) t]->draft_begin(next[t], pos[t], kDrafts), "draft_begin after the rounds");
            need(s[(size_t) t]->draft_end(alone[k], chance[k], kDrafts, len[k], {}), "draft_end after the rounds");
        }
        check(len[0] == kDrafts && len[1] == kDrafts && std::memcmp(alone[0], alone[1], sizeof alone[0]) == 0 &&
                  std::memcmp(chance[0], chance[1], sizeof chance[0]) == 0,
              "alone again at token " + std::to_string(pos[0]) + " the first slot's drafts are its twin's, bit for bit");
        step(0), step(kSlots);
        check(next[0] == next[kSlots], "and so is its next token");
    }
    // Test a partial trim even on a card without space for the larger batch.
    int32_t offer[16] = {323}, picks[16] = {};
    int offered = 0;
    auto make_offer = [&] {
        model::DecodeRequest prefix;
        prefix.tokens = prompts[0].data(), prefix.n_tokens = (int) prompts[0].size();
        need(s[1]->decode_window(prefix), "prefix before a solo offer");
        need(s[1]->draft_begin(offer[0], prefix.n_tokens, kDrafts), "solo offer");
        need(s[1]->draft_end(offer + 1, conf[1], kDrafts, offered, {}), "take the solo offer");
        check(offered == kDrafts, "the solo offer fills a window");
    };
    auto no_tree = [&](int64_t at, const char* label) {
        int accepted = -1;
        model::DecodeRequest old;
        old.tokens = offer, old.n_tokens = offered + 1, old.pos = at;
        old.tree_accepted = &accepted, old.row_tokens = picks;
        need(s[1]->decode_window(old), "reuse the previously offered tokens");
        check(accepted == -1, label);
    };
    {
        const int64_t cut = (int64_t) prompts[0].size() - 1;
        make_offer();
        s[1]->kv_trim(cut);
        no_tree(cut, "a partial trim invalidates a later tree");
        make_offer();
        model::PrefillRequest q;
        q.tokens = prompts[0].data(), q.n_tokens = q.total_tokens = (int) prompts[0].size();
        q.stop = [] { return true; };
        need(s[1]->prefill_chunk(q), "interrupt a replacement prompt before its first row");
        no_tree(0, "an interrupted replacement invalidates the previous tree");
    }

    // Keep the additional one-row test on one card, separate from the eight-slot split's memory budget.
    if (split) return g_failures ? 1 : 0;
    const auto& loaded = static_cast<const models::museglimmer::MuseGlimmerModel&>(*started.model);
    const bool trees = !loaded.pack().mx8 && !loaded.pack().stq_trunk() && loaded.geo().draft.block == 16 &&
                       !loaded.kv_host_vmm() && loaded.kv_type() == models::museglimmer::KvType::F16;
    const bool crowded = trees && s[0]->full_draft_windows(16);
    auto verify_trees = [&] {
        for (int slots : {2, 3, 4}) check(s[0]->packed_draft_rows(slots) == 32 / slots, "packed tree budget");
        std::vector<int32_t> generated[kSlots];
        kernels::SamplerParams sample[kSlots];
        for (int i = 0; i < kSlots; ++i) {
            sample[i].seed = 42 + i;
            sample[i].temperature = 0.7f;
            sample[i].top_k = 32;
            model::DecodeRequest init;
            init.tokens = prompts[i].data();
            init.n_tokens = (int) prompts[i].size();
            init.next_token = next + i;
            need(s[i]->decode_window(init), "tree prefix");
            pos[i] = init.n_tokens;
            generated[i].push_back(next[i]);
        }
        std::vector<float> final_logits((size_t) started.model->desc().n_vocab), copied(final_logits.size());
        auto continue_turn = [&](model::ModelSession& session, int64_t at, int32_t token, float* logits, bool pending) {
            model::PrefillRequest q;
            q.tokens = &token, q.n_tokens = 1, q.pos = at, q.total_tokens = (int) at + 1;
            if (pending) {
                q.beside = true;
                const auto result = session.prefill_chunk(q);
                check(result.status == model::Status::Error &&
                          result.message == "museglimmer: unsettled tree window before beside prefill",
                      "beside prefill rejects an unsettled tree");
                q.beside = false;
            }
            need(session.prefill_chunk(q), "continue the turn");
            int32_t follow = 323;
            model::DecodeRequest r;
            r.tokens = &follow, r.n_tokens = 1, r.pos = at + 1, r.logits = logits;
            need(session.decode_window(r), "decode after continuation");
        };
        size_t sampled_from[kSlots] = {};
        for (int round = 0; round < 10; ++round) {
            const int slots = round < 4 ? 2 : round < 6 ? 3 : 4;
            const int budget = 32 / slots;
            const bool sampled = round >= 7;
            int ask[kSlots], accepted[kSlots], kept[kSlots];
            int32_t nodes[kSlots][16] = {}, draws[kSlots][16] = {};
            const int count = slots == 2 ? 4 : slots;
            for (int i = 0; i < count; ++i) {
                ask[i] = budget - 1;
                accepted[i] = -1;
                s[i]->set_draft_tree(round != 6 || i % 2 == 0);
                if (round == 7) sampled_from[i] = generated[i].size();
                sample[i].counter = generated[i].size();
            }
            // Prepare both offers first. Verify disjoint pairs back to back with alternating leaders.
            for (int j = 0; j < count; j += slots) {
                need(s[j]->draft_batch(s.data() + j, next + j, pos + j, ask + j, slots), "tree drafts");
                for (int i = j; i < j + slots; ++i) {
                    int len = 0;
                    nodes[i][0] = next[i];
                    need(s[i]->draft_end(nodes[i] + 1, conf[i], ask[i], len, {}), "tree draft_end");
                    check(len == budget - 1, "full tree budget at " + std::to_string(slots) + " slots");
                    w[i] = {};
                    w[i].tokens = nodes[i], w[i].n_tokens = len + 1, w[i].pos = pos[i];
                    w[i].row_tokens = draws[i], w[i].tree_accepted = accepted + i;
                    if (sampled) w[i].sampling = sample + i;
                }
            }
            for (int j = 0; j < count; j += slots) {
                const int start = slots == 2 && round % 2 ? 2 - j : j;
                w[start].logits = final_logits.data();
                need(s[start]->decode_batch(s.data() + start, w + start, slots), "tree verify");
                for (int i = start; i < start + slots; ++i) {
                    check((accepted[i] >= 0) == (round != 6 || i % 2 == 0), "tree and linear selection");
                    int len = accepted[i] + 1;
                    if (!len) {
                        len = 1;
                        while (len < budget && nodes[i][len] == draws[i][len - 1]) ++len;
                    }
                    kept[i] = len;
                    generated[i].insert(generated[i].end(), draws[i], draws[i] + len);
                    next[i] = draws[i][len - 1];
                    pos[i] += len;
                }
                auto& lead = *s[start];
                need(lead.copy_logits(kept[start] - 1, copied.data()), "tree copy_logits");
                check(final_logits == copied, "tree final logits use the selected path");
                float logp[16 * kernels::kLogprobStride] = {};
                need(lead.row_logprobs(0, kept[start], draws[start], 0, logp), "tree row_logprobs");
                check(!lead.row_logprobs(INT32_MAX, 2, draws[start], 0, logp).ok(), "reject overflowing row range");
                for (int k = 0; k < kept[start]; ++k) {
                    int32_t redraw = -1;
                    need(lead.resample_row(k, nullptr, nullptr, redraw), "tree resample");
                    check(redraw == draws[start][k], "redraw follows the path");
                }
                if (round == 0) {
                    model::ModelSession* dup[] = {&lead, &lead};
                    check(!lead.decode_kept(dup, kept + start, 2).ok(), "duplicate rejected before commit");
                }
                if (round == 2 && !j) continue;   // the other pair must settle this group before staging
                if (round == 9) {
                    // Omit decode_kept. The continuation must compact the selected path itself.
                    continue_turn(lead, pos[start], next[start], final_logits.data(), true);
                    continue;
                }
                if (round == 5) lead.kv_trim(pos[start]);
                else need(lead.decode_kept(s.data() + start, kept + start, slots), "commit paths");
            }
        }
        s[0]->kv_trim(0);
        check(!s[0]->copy_logits(0, copied.data()).ok(), "trim drops borrowed logits");
        s.clear();
        started.sessions.clear();
        started.model.reset();
        auto plain = req;
        plain.draft = false;
        plain.spec = 0;
        plain.sessions = 1;
        model::Started twin;
        need(a->start(plain, twin), "spec 0 twin");
        auto& session = *twin.sessions[0];
        need(session.prepare(), "prepare twin");
        for (int i = 0; i < kSlots; ++i) {
            model::DecodeRequest r;
            int32_t id = 0;
            r.tokens = prompts[i].data();
            r.n_tokens = (int) prompts[i].size();
            for (size_t j = 0; j < generated[i].size(); ++j) {
                sample[i].counter = j;
                if (j >= sampled_from[i]) r.sampling = sample + i;
                r.next_token = &id;
                need(session.decode_window(r), "spec 0 step");
                check(id == generated[i][j], "tree matches spec 0");
                r.pos += r.n_tokens;
                r.tokens = &id;
                r.n_tokens = 1;
            }
            if (i == 0) {
                continue_turn(session, r.pos, id, copied.data(), false);
                check(std::memcmp(final_logits.data(), copied.data(), copied.size() * sizeof(float)) == 0,
                      "continuation after an unsettled tree matches spec 0 bit for bit");
            }
        }
    };
    if (trees) {
        verify_trees();
        req.kv = "int8";
        need(a->start(req, started), "start INT8 KV");
        for (auto& session : started.sessions) {
            need(session->prepare(), "prepare INT8");
            s.push_back(session.get());
        }
        verify_trees();
        req.kv.clear();
    } else {
        s.clear();
        started.sessions.clear();
        started.model.reset();
    }
    req.sessions = crowded ? 25 : 16;
    const auto large = a->start(req, started);
    if (!large.ok() && (large.status == model::Status::Refused || core::settings_refused().load())) {
        std::printf("skip: one-row round refused: %s\n", large.message.c_str());
        return g_failures ? 1 : 0;
    }
    need(large, "start for the one-row round");
    for (auto& session : started.sessions) s.push_back(session.get());
    bool enough = (int) s.size() == req.sessions;
    for (int i = 0; enough && i < req.sessions; ++i) {
        const auto result = s[i]->kv_back(32);
        if (result.status == model::Status::Refused) enough = false;
        else need(result, "back the other anchors");
    }
    if (!enough) {
        std::printf("skip: insufficient KV space for the one-row round\n");
        return g_failures ? 1 : 0;
    }
    for (int slots = 1; slots <= req.sessions; ++slots) {
        const bool blocks = crowded && slots >= 16 && slots <= 24;
        const int rows = slots < 16 ? 64 : blocks ? (slots == 16 ? 4 : 2) * slots : slots;
        check(s[0]->round_rows(slots) == rows && s[0]->full_draft_windows(slots) == (slots == 2 || slots == 3 || blocks),
              "round width and draft policy at " + std::to_string(slots) + " slots");
    }
    std::vector<model::DecodeRequest> anchors((size_t) req.sessions);
    for (auto& r : anchors) r.tokens = prompts[1].data(), r.n_tokens = 1;
    // New slots start with only anchors. Each must still have the context for its first block.
    if (crowded) {
        for (int slots : {16, 17, 24}) {
            need(s[0]->decode_batch(s.data(), anchors.data(), slots), "one anchor per slot");
            const int drafts = slots == 16 ? 3 : 1;
            std::vector<int32_t> token(slots, 323);
            std::vector<int64_t> at(slots, 1);
            std::vector<int> ask(slots, drafts);
            need(s[0]->draft_batch(s.data(), token.data(), at.data(), ask.data(), slots), "draft after the anchors");
            bool full = true;
            for (int i = 0; i < slots; ++i) {
                int got = 0;
                need(s[i]->draft_end(ids[0], conf[0], kDrafts, got, {}), "finish the first block");
                full &= got == drafts;
            }
            check(full, "every slot drafts after the first anchor at " + std::to_string(slots) + " slots");
        }
    }
    // A round with no draft context replaces rows without projecting them.
    model::DecodeRequest text;
    text.tokens = prompts[0].data(), text.n_tokens = (int) prompts[0].size();
    need(s[0]->decode_window(text), "seed the ring before the skipped row");
    make_offer();
    need(s[0]->decode_batch(s.data(), anchors.data(), req.sessions), "rewind with one anchor per slot");
    int after = -1;
    need(s[0]->draft_begin(323, 1, kDrafts), "draft after a skipped row");
    need(s[0]->draft_end(ids[0], conf[0], kDrafts, after, {}), "finish after a skipped row");
    check(after == 0, "a skipped row invalidates the previous ring");
    no_tree(1, "a skipped row invalidates the previous tree");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
