// tests/models/museglimmer/draft_test.cpp - the DFlash 2 drafter on a pack against a float32 reference of the same
// weights, after "The capital of France is" and its pick (Paris). A block drafted in a shared pass (draft_batch, two
// sessions on the same prompt) offers the path through its candidates: the reference's 15 draft ids exactly, their
// confidences within 0.018, and the same block for both sessions bit for bit. A block drafted alone (draft_begin) offers
// the candidates' best-first tree for a solo window instead: 15 nodes marked by the chance 2, the first the path's first
// draft, and the same tree when drafted again. Needs a Muse Glimmer pack with its drafter (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The oracle follows PierpaoloPernici's community port (its
// reference's first draft after this anchor).
#include "models/museglimmer/adapter.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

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
    req.sessions = 2;
    req.draft = true;
    req.spec = 16;
    model::Started started;
    need(a->start(req, started), "start");
    check(started.sessions.size() == 2, "two sessions start");
    model::ModelSession* ss[2] = {started.sessions[0].get(), started.sessions[1].get()};
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    int32_t next[2] = {-1, -1};
    for (int k = 0; k < 2; ++k) {
        need(ss[k]->prepare(), "prepare");
        need(ss[k]->kv_back(256), "kv_back");
        model::DecodeRequest r;
        r.tokens = prompt, r.n_tokens = 5, r.pos = 0, r.next_token = &next[k];
        need(ss[k]->decode_window(r), "decode");
    }
    check(next[0] == 13796 && next[1] == 13796, "the prompt's last row picks 13796 (Paris)");
    const int32_t want_ids[15] = {26, 589, 3168, 373, 702, 1574, 954, 6996, 323, 290, 6996, 373, 310, 290, 3721};
    const float want_conf[15] = {0.359553f, 0.236964f, 0.736939f, 0.376204f, 0.388987f, 0.524322f, 0.934370f, 0.925524f,
                                 0.533260f, 0.912279f, 0.541244f, 0.341303f, 0.300127f, 0.447202f, 0.380739f};
    // the path: both sessions' blocks in one shared pass
    int32_t ids[2][16] = {};
    float conf[2][16] = {};
    int n[2] = {};
    const int64_t pos[2] = {5, 5};
    const int want_n[2] = {15, 15};
    need(ss[0]->draft_batch(ss, next, pos, want_n, 2), "draft_batch");
    for (int k = 0; k < 2; ++k) need(ss[k]->draft_end(ids[k], conf[k], 15, n[k], {}), "draft_end");
    check(n[0] == 15, "the shared pass offers 15 drafts");
    bool ids_ok = n[0] == 15;
    double max_d = 0;
    for (int i = 0; i < n[0]; ++i) {
        ids_ok = ids_ok && ids[0][i] == want_ids[i];
        max_d = std::max(max_d, (double) std::fabs(conf[0][i] - want_conf[i]));
        std::printf("  %2d: %6d %.4f  (reference %6d %.4f)\n", i, ids[0][i], conf[0][i], want_ids[i], want_conf[i]);
    }
    check(ids_ok, "the path's draft ids are the reference's");
    std::printf("confidences: max abs difference %.4g\n", max_d);
    check(max_d < 0.018, "the path's confidences are within 0.018 of the reference's");
    check(n[1] == n[0] && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 && std::memcmp(conf[0], conf[1], sizeof conf[0]) == 0,
          "both sessions' paths are the same bit for bit");
    // the tree: one session's block alone, twice
    int32_t tids[2][16] = {};
    float tconf[2][16] = {};
    int tn[2] = {};
    for (int k = 0; k < 2; ++k) {
        need(ss[0]->draft_begin(next[0], 5, 15), "draft_begin");
        need(ss[0]->draft_end(tids[k], tconf[k], 15, tn[k], {}), "draft_end");
    }
    bool marked = tn[0] == 15;
    for (int i = 0; i < tn[0]; ++i) marked = marked && tconf[0][i] == 2.0f;
    std::printf("  tree: %d nodes after the root, first %d\n", tn[0], tids[0][0]);
    check(marked, "a lone block offers 15 tree nodes, each marked by the chance 2");
    check(tn[0] > 0 && tids[0][0] == want_ids[0], "the tree's first node is the path's first draft");
    check(tn[1] == tn[0] && std::memcmp(tids[0], tids[1], sizeof tids[0]) == 0, "the same anchor drafts the same tree bit for bit");
    // wide 64-row lookup window: bitwise identical to 1-by-1 decode, plus 64-row row_logprobs and resample_row
    check(ss[0]->max_lookup_window() == 64, "wide lookup window advertises 64 rows");
    const int64_t nv = started.model->desc().n_vocab;
    int32_t seq[64] = {};
    for (int i = 0; i < 64; ++i) seq[i] = i == 0 ? next[0] : want_ids[(i - 1) % 15];
    int32_t ref_picks[64] = {}, wide_picks[64] = {};
    std::vector<float> ref_logits((size_t) nv), wide_logits((size_t) nv);
    for (int i = 0; i < 64; ++i) {
        model::DecodeRequest r;
        r.tokens = &seq[i], r.n_tokens = 1, r.pos = 5 + i, r.next_token = &ref_picks[i];
        if (i == 63) r.logits = ref_logits.data();
        need(ss[1]->decode_window(r), "ref 1-by-1 decode");
    }
    {
        model::DecodeRequest r;
        r.tokens = seq, r.n_tokens = 64, r.pos = 5, r.row_tokens = wide_picks;
        need(ss[0]->decode_window(r), "wide 64-row decode");
    }
    check(std::memcmp(ref_picks, wide_picks, sizeof ref_picks) == 0, "64-row wide decode matches 1-by-1 picks bit for bit");
    need(ss[0]->copy_logits(63, wide_logits.data()), "copy_logits(63) on wide window");
    check(std::memcmp(ref_logits.data(), wide_logits.data(), ref_logits.size() * sizeof(float)) == 0,
          "64-row wide decode row-63 logits match 1-by-1 bit for bit");
    std::vector<float> lp((size_t) 64 * basalt::kernels::kLogprobStride, 0.0f);
    need(ss[0]->row_logprobs(0, 64, wide_picks, 0, lp.data()), "row_logprobs(0, 64) on wide window");
    bool lp_ok = true;
    for (int i = 0; i < 64; ++i) {
        const float v = lp[(size_t) i * basalt::kernels::kLogprobStride];
        lp_ok = lp_ok && std::isfinite(v) && v <= 0.0f;
    }
    check(lp_ok, "64-row row_logprobs returns 64 finite non-positive logprobs");
    int32_t resampled = -1;
    need(ss[0]->resample_row(63, nullptr, nullptr, resampled), "resample_row(63) on wide window");
    check(resampled == wide_picks[63], "resample_row(63) reproduces row-63 greedy pick");
    // multi-slot batch safety after wide lookup: normal 2-slot batch succeeds and >kRows row_tokens is rejected
    {
        model::ModelSession* peers[2] = {ss[0], ss[1]};
        int32_t bt0[2] = {wide_picks[63], want_ids[0]}, bt1[2] = {ref_picks[63], want_ids[0]};
        int32_t bo0[2] = {}, bo1[2] = {};
        model::DecodeRequest br[2]{};
        br[0].tokens = bt0, br[0].n_tokens = 2, br[0].pos = 69, br[0].row_tokens = bo0;
        br[1].tokens = bt1, br[1].n_tokens = 2, br[1].pos = 69, br[1].row_tokens = bo1;
        need(ss[0]->decode_batch(peers, br, 2), "2-slot decode_batch after wide decode");
        check(bo0[0] == bo1[0] && bo0[1] == bo1[1], "2-slot decode_batch matches across identical sessions after wide decode");
        check(!ss[0]->window_cold() && !ss[1]->window_cold(), "decode_batch clears window_cold on leader and non-leader sessions");
        int32_t big_out[20] = {};
        model::DecodeRequest bad[2]{};
        bad[0].tokens = seq, bad[0].n_tokens = 20, bad[0].pos = 71, bad[0].row_tokens = big_out;
        bad[1].tokens = seq, bad[1].n_tokens = 2, bad[1].pos = 71, bad[1].row_tokens = bo1;
        const model::Result br_bad = ss[0]->decode_batch(peers, bad, 2);
        check(!br_bad.ok(), "decode_batch rejects segment with row_tokens > kRows");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
