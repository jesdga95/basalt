// tests/models/museglimmer/draft_test.cpp - the DFlash 2 drafter on a pack against a float32 reference of the same
// weights, after "The capital of France is" and its pick (Paris). A block drafted in a shared pass (draft_batch, two
// sessions on the same prompt) offers the path through its candidates: the reference's 15 draft ids exactly, their
// confidences within 0.018, and the same block for both sessions bit for bit. A block drafted alone (draft_begin) offers
// the candidates' best-first tree for a solo window instead: 15 nodes marked by the chance 2, the first the path's first
// draft, and the same tree when drafted again. Needs a Muse Glimmer pack with its drafter (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The oracle follows PierpaoloPernici's community port (its
// reference's first draft after this anchor).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/pack.hpp"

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

// With the same causal prefix each row must have exactly the same logits in either width, across the attention groups.
void check_lookup(model::ModelAdapter& adapter, model::LoadRequest req) {
    req.sessions = 1;
    req.kv = "int8";
    model::Started solo;
    need(adapter.start(req, solo), "start solo");
    model::ModelSession& s = *solo.sessions.front();
    need(s.prepare(), "prepare solo");
    for (int pos = 0; pos < 256; pos += 16) {
        const int limit = s.window_limit(pos);
        need(s.kv_back(pos + 16), "back one neural block");
        check(s.window_limit(pos) == limit, "backing a neural block leaves the lookup decision unchanged");
    }
    check(s.draft_on_admission(), "the solo session can seed its first slot window");
    check(s.max_lookup_window() == 64 && s.max_window() == 16, "solo lookup leaves the neural block unchanged");
    check(!s.skip_draft_for_series(16) && !s.skip_draft_for_series(31) && s.skip_draft_for_series(32) &&
          !s.skip_draft_for_series(63) && s.skip_draft_for_series(64),
          "only a full wide series can replace a draft pass");
    const int vocab = solo.model->desc().n_vocab;
    std::vector<float> ref((size_t) vocab * 64), row(vocab);
    int32_t tokens[64], picks[64];
    for (int i = 0; i < 64; ++i) tokens[i] = 1 + (i * 3967) % vocab;
    const auto read = [&](int pos, int n) {
        model::DecodeRequest r;
        r.tokens = tokens + pos, r.n_tokens = n, r.pos = pos, r.row_tokens = picks + pos;
        need(s.decode_window(r), "verify lookup");
    };
    for (int pos = 0; pos < 64; pos += 16) {
        read(pos, 16);
        for (int i = 0; i < 16; ++i) need(s.copy_logits(i, ref.data() + (size_t) (pos + i) * vocab), "copy block logits");
    }
    for (int n : {17, 31, 32, 33, 48, 63, 64, 64}) {
        read(0, n);
        bool exact = true;
        for (int i = 0; i < n; ++i) {
            need(s.copy_logits(i, row.data()), "copy lookup logits");
            exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
        }
        check(exact, "every logit matches the regular blocks at lookup width " + std::to_string(n));
    }
}

// Multi-slot starts reuse Shared::blog for lone-slot wide windows, cap concurrent rounds to 16 rows per slot, and keep
// wide logprobs/redraws and interleaved batch rounds bit-exact.
void check_multi_slot_lookup(model::ModelAdapter& adapter, model::LoadRequest req) {
    req.sessions = 2;
    req.kv = "int8";
    model::Started multi;
    need(adapter.start(req, multi), "start multi");
    model::ModelSession* ss[2] = {multi.sessions[0].get(), multi.sessions[1].get()};
    for (int k = 0; k < 2; ++k) {
        need(ss[k]->prepare(), "prepare multi");
        need(ss[k]->kv_back(256), "kv_back multi");
    }
    check(ss[0]->max_lookup_window() == 64 && ss[0]->max_window() == 16, "multi-slot keeps 16-row neural block and 64-row lookup");
    need(ss[0]->round_begin(2), "round_begin(2)");
    check(ss[0]->window_limit(0) == 16 && ss[1]->window_limit(0) == 16, "concurrent round caps lookup width to 16");
    need(ss[0]->round_begin(1), "round_begin(1)");
    check(ss[0]->window_limit(0) == 0, "lone active slot restores wide lookup limit");
    const int vocab = (int) multi.model->desc().n_vocab;
    std::vector<float> ref((size_t) vocab * 64), row(vocab), last_logits(vocab);
    std::vector<float> ref_lp((size_t) 64 * kernels::kLogprobStride), wide_lp((size_t) 64 * kernels::kLogprobStride);
    int32_t tokens[64], ref_picks[64], picks[64];
    for (int i = 0; i < 64; ++i) tokens[i] = 1 + (i * 3967) % vocab;
    const auto read = [&](model::ModelSession& s, int pos, int n, int32_t* out_picks, float* out_last = nullptr) {
        model::DecodeRequest r;
        r.tokens = tokens + pos, r.n_tokens = n, r.pos = pos, r.row_tokens = out_picks, r.logits = out_last;
        need(s.decode_window(r), "multi verify lookup");
    };
    for (int pos = 0; pos < 64; pos += 16) {
        read(*ss[0], pos, 16, ref_picks + pos);
        for (int i = 0; i < 16; ++i) need(ss[0]->copy_logits(i, ref.data() + (size_t) (pos + i) * vocab), "copy multi ref logits");
        need(ss[0]->row_logprobs(0, 16, ref_picks + pos, 0, ref_lp.data() + (size_t) pos * kernels::kLogprobStride), "multi ref logprobs");
    }
    for (int n : {32, 64, 64}) {
        read(*ss[0], 0, n, picks, n == 64 ? last_logits.data() : nullptr);
        bool exact = std::memcmp(picks, ref_picks, (size_t) n * sizeof(int32_t)) == 0;
        if (n == 64) exact &= std::memcmp(last_logits.data(), ref.data() + (size_t) 63 * vocab, last_logits.size() * sizeof(float)) == 0;
        for (int i = 0; i < n; ++i) {
            need(ss[0]->copy_logits(i, row.data()), "copy multi wide logits");
            exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
        }
        check(exact, "multi-slot lone wide window matches regular blocks at width " + std::to_string(n));
    }
    need(ss[0]->row_logprobs(0, 64, picks, 0, wide_lp.data()), "multi wide row_logprobs");
    check(std::memcmp(wide_lp.data(), ref_lp.data(), ref_lp.size() * sizeof(float)) == 0,
          "multi-slot wide row_logprobs match 16-row logprobs bit for bit");
    int32_t redraw = -1;
    need(ss[0]->resample_row(63, nullptr, nullptr, redraw), "multi wide resample_row");
    check(redraw == ref_picks[63], "multi-slot wide resample_row matches greedy pick");
    // Another session overwriting Shared::blog invalidates ss[0]'s stale wide logits (fail closed).
    read(*ss[1], 0, 32, picks);
    check(std::memcmp(picks, ref_picks, 32 * sizeof(int32_t)) == 0, "second slot lone wide window matches regular blocks");
    check(!ss[0]->copy_logits(0, row.data()).ok() && !ss[0]->row_logprobs(0, 64, picks, 0, wide_lp.data()).ok() &&
              !ss[0]->resample_row(63, nullptr, nullptr, redraw).ok(),
          "overwriting Shared::blog invalidates another session's stale wide logits");
    // Concurrent round: wide segments are rejected by decode_batch, while 16-row batch segments (including sampled batch_draw) match.
    need(ss[0]->round_begin(2), "round_begin(2) batch");
    int32_t b_picks[2][64] = {};
    model::DecodeRequest bad[2] = {};
    bad[0].tokens = tokens, bad[0].n_tokens = 32, bad[0].pos = 0, bad[0].row_tokens = b_picks[0];
    bad[1].tokens = tokens, bad[1].n_tokens = 16, bad[1].pos = 0, bad[1].row_tokens = b_picks[1];
    check(!ss[0]->decode_batch(ss, bad, 2).ok(), "decode_batch rejects a >16-row multi-slot segment");
    kernels::SamplerParams sampled;
    sampled.temperature = 0.6f, sampled.seed = 19;
    model::DecodeRequest ok_req[2] = {};
    for (int k = 0; k < 2; ++k) ok_req[k].tokens = tokens, ok_req[k].n_tokens = 16, ok_req[k].pos = 0, ok_req[k].row_tokens = b_picks[k];
    ok_req[1].sampling = &sampled;
    need(ss[0]->decode_batch(ss, ok_req, 2), "decode_batch 16+16 mixed");
    bool batch_exact = std::memcmp(b_picks[0], ref_picks, 16 * sizeof(int32_t)) == 0;
    for (int i = 0; i < 16; ++i) {
        need(ss[0]->copy_logits(i, row.data()), "copy batch logits");
        batch_exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
    }
    check(batch_exact, "interleaved 16-row decode_batch matches regular block logits bit for bit");
    ss[0]->kv_trim(0);
    need(ss[0]->kv_back(256), "kv_back after trim");
    need(ss[0]->round_begin(1), "round_begin(1) resume");
    read(*ss[0], 0, 64, picks);
    bool resume_exact = std::memcmp(picks, ref_picks, 64 * sizeof(int32_t)) == 0;
    for (int i = 0; i < 64; ++i) {
        need(ss[0]->copy_logits(i, row.data()), "copy resumed wide logits");
        resume_exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
    }
    check(resume_exact, "lone wide lookup after decode_batch and kv_trim matches regular blocks bit for bit");
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    bool tensor = false;   // --tensor: the lookup windows alone, on two cards in tensor mode
    std::string pack;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tensor") == 0) tensor = true;
        else pack = argv[i];
    }
    if (pack.empty() && env) pack = env;
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    bool own_rounding = false;   // an STQ or 8-bit pack: its own rounding, not the reference drafts' NVFP4
    {
        models::museglimmer::Pack pk;
        std::string perr;
        if (models::museglimmer::open_pack(pack, pk, perr)) own_rounding = pk.has_stq || pk.mx8;
    }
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
    if (tensor) {
        if (devices < 2 || own_rounding) {
            std::printf("skip: --tensor needs two CUDA devices and an NVFP4 pack\n");
            return 77;
        }
        req.gpus.mode = program::GpuMode::Tensor;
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
    if (!own_rounding) {
        check_lookup(*a, req);
        check_multi_slot_lookup(*a, req);
    }
    if (tensor) {
        std::printf("%s\n", g_failures ? "FAILED" : "all ok");
        return g_failures ? 1 : 0;
    }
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
    if (!own_rounding) {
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
    } else {
        bool valid_stq = n[0] == 15;
        for (int i = 0; i < n[0]; ++i)
            valid_stq = valid_stq && ids[0][i] >= 0 && std::isfinite(conf[0][i]) && conf[0][i] >= 0.f && conf[0][i] <= 1.f;
        check(valid_stq, "an STQ or 8-bit pack's drafter offers 15 valid draft ids and finite confidences");
    }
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
    check(tn[0] > 0 && tids[0][0] == (own_rounding ? ids[0][0] : want_ids[0]), "the tree's first node is the path's first draft");
    check(tn[1] == tn[0] && std::memcmp(tids[0], tids[1], sizeof tids[0]) == 0, "the same anchor drafts the same tree bit for bit");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
