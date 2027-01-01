// tests/models/museglimmer/offload_test.cpp - the drafter on another card against the same run with it on the main card:
// the target's picks and last-row logits must be the same bit for bit (the drafter only drafts), the prompt-chunk commit,
// the solo and batch context commits, the shared block pass and the solo tree pass must all deliver valid drafts, and a
// batch and a solo run on the drafter's card must agree on the tree's first node. Needs a Muse Glimmer pack with its
// drafter and at least two GPUs (one of them with room for the drafter); exits 77 without them.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"

#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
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

uint64_t hash_floats(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Run {
    int32_t prompt_next[2] = {};
    uint64_t prompt_hash[2] = {};
    int32_t row[2][3] = {};
    uint64_t row_hash[2] = {};
    int32_t solo[3] = {};
    uint64_t solo_hash = 0;
    std::vector<int32_t> ids[2], tree_ids, ids2[2];
    std::vector<float> conf[2], tree_conf, conf2[2];
};

Run scenario(model::ModelAdapter& adapter, const std::string& pack, int drafter_gpu, int sessions, int T, bool prefill = false) {
    Run out;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 2048;
    req.sessions = sessions;
    req.draft = true;
    req.spec = 16;
    req.kv = "int8";
    req.drafter_gpu = drafter_gpu;
    model::Started started;
    need(adapter.start(req, started), "start");
    check((int) started.sessions.size() == sessions, "all slots start with the drafter on GPU " + std::to_string(drafter_gpu >= 0 ? drafter_gpu : 0));
    if ((int) started.sessions.size() != sessions) return out;
    std::vector<model::ModelSession*> ss;
    for (auto& s : started.sessions) ss.push_back(s.get());
    const int vocab = started.model->desc().n_vocab;
    std::vector<int32_t> prompt((size_t) T);
    const int32_t base[5] = {954, 7963, 323, 11698, 373};
    for (int i = 0; i < T; ++i) prompt[(size_t) i] = i < 5 ? base[i] : (int32_t) ((i * 7919 + 1237) % (vocab - 16) + 8);
    std::vector<float> logits((size_t) vocab);
    for (int i = 0; i < sessions; ++i) {
        need(ss[(size_t) i]->prepare(), "prepare");
        need(ss[(size_t) i]->kv_back(512), "kv_back");
        if (prefill) {
            model::PrefillRequest pr;
            pr.tokens = prompt.data(), pr.n_tokens = T, pr.pos = 0, pr.total_tokens = T;
            need(ss[(size_t) i]->prefill_chunk(pr), "prefill chunk");
            int32_t extra = 42;
            model::DecodeRequest r;
            r.tokens = &extra, r.n_tokens = 1, r.pos = T, r.next_token = &out.prompt_next[i];
            need(ss[(size_t) i]->decode_window(r), "decode after prefill");
            need(ss[(size_t) i]->copy_logits(0, logits.data()), "logits after prefill");
        } else {
            model::DecodeRequest r;
            r.tokens = prompt.data(), r.n_tokens = T, r.pos = 0, r.next_token = &out.prompt_next[i];
            need(ss[(size_t) i]->decode_window(r), "prompt decode");
            need(ss[(size_t) i]->copy_logits(0, logits.data()), "prompt logits");
        }
        out.prompt_hash[i] = hash_floats(logits);
    }
    const int64_t P = prefill ? T + 1 : T;
    // the shared block pass and the solo tree pass on the same anchor
    int nwant[2] = {15, 15};
    const int64_t dpos[2] = {P, P};
    const int32_t anchors[2] = {out.prompt_next[0], out.prompt_next[1]};
    need(ss[0]->draft_batch(ss.data(), anchors, dpos, nwant, 2), "draft_batch");
    for (int i = 0; i < 2; ++i) {
        out.ids[i].resize(16);
        out.conf[i].resize(16);
        int n = 0;
        need(ss[(size_t) i]->draft_end(out.ids[i].data(), out.conf[i].data(), 15, n, {}), "draft_end");
        out.ids[i].resize((size_t) n);
        out.conf[i].resize((size_t) n);
    }
    out.tree_ids.resize(16);
    out.tree_conf.resize(16);
    int tn = 0;
    need(ss[0]->draft_begin(anchors[0], P, 15), "draft_begin");
    need(ss[0]->draft_end(out.tree_ids.data(), out.tree_conf.data(), 15, tn, {}), "tree draft_end");
    out.tree_ids.resize((size_t) tn);
    out.tree_conf.resize((size_t) tn);
    // a batch window over both slots: the batch context commit on the drafter's card
    int32_t win[2][3];
    model::DecodeRequest w[2];
    for (int i = 0; i < 2; ++i) {
        win[i][0] = out.prompt_next[i], win[i][1] = (int32_t) (323 + i * 17), win[i][2] = (int32_t) (290 + i * 23);
        w[i].tokens = win[i], w[i].n_tokens = 3, w[i].pos = P, w[i].row_tokens = out.row[i];
    }
    need(ss[0]->decode_batch(ss.data(), w, 2), "decode_batch");
    for (int i = 0; i < 2; ++i) {
        need(ss[(size_t) i]->copy_logits(2, logits.data()), "batch logits");
        out.row_hash[i] = hash_floats(logits);
    }
    // another draft pass over the rings the batch window committed
    int nwant2[2] = {15, 15};
    const int64_t dpos2[2] = {P + 3, P + 3};
    const int32_t anchors2[2] = {out.row[0][2], out.row[1][2]};
    need(ss[0]->draft_batch(ss.data(), anchors2, dpos2, nwant2, 2), "draft_batch after batch commit");
    for (int i = 0; i < 2; ++i) {
        out.ids2[i].resize(16);
        out.conf2[i].resize(16);
        int n = 0;
        need(ss[(size_t) i]->draft_end(out.ids2[i].data(), out.conf2[i].data(), 15, n, {}), "draft_end 2");
        out.ids2[i].resize((size_t) n);
        out.conf2[i].resize((size_t) n);
    }
    // a solo window after the batch window
    int32_t solo[3] = {out.row[0][2], 300, 400};
    model::DecodeRequest r0;
    r0.tokens = solo, r0.n_tokens = 3, r0.pos = P + 3, r0.row_tokens = out.solo;
    need(ss[0]->decode_window(r0), "solo window");
    need(ss[0]->copy_logits(2, logits.data()), "solo logits");
    out.solo_hash = hash_floats(logits);
    return out;
}

bool drafts_valid(const Run& r) {
    for (int i = 0; i < 2; ++i) {
        if (r.ids[i].size() != 15 || r.ids2[i].size() != 15) return false;
        for (float c : r.conf[i]) if (!std::isfinite(c) || c < 0.f || c > 1.f) return false;
        for (float c : r.conf2[i]) if (!std::isfinite(c) || c < 0.f || c > 1.f) return false;
    }
    if (r.tree_ids.size() != 15) return false;
    for (float c : r.tree_conf) if (c != 2.0f) return false;
    return !r.tree_ids.empty() && !r.ids[0].empty() && r.tree_ids[0] == r.ids[0][0];
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack_path = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack_path.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or fewer than two GPUs\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    {
        program::CommonOptions o;
        o.model = pack_path;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack_path.c_str());
            return 77;
        }
    }
    models::museglimmer::Pack pack;
    std::string err;
    if (!models::museglimmer::open_pack(pack_path, pack, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    // pick another GPU with room for the drafter (its weights, scratch, prompt commit and its slots' rings)
    const int sessions = 2;
    const uint64_t need_bytes = models::museglimmer::drafter_offload_device_bytes(pack, sessions, 64);
    int other = -1;
    for (int d = 1; d < devices; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) continue;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need_bytes + (512ull << 20)) {
            other = d;
            break;
        }
    }
    if (other < 0) {
        std::printf("skip: no second GPU has %llu MiB free for the drafter\n", (unsigned long long) (need_bytes >> 20));
        return 77;
    }
    cudaSetDevice(0);
    auto target_same = [](const Run& m, const Run& o) {
        return std::memcmp(m.prompt_next, o.prompt_next, sizeof m.prompt_next) == 0 && m.prompt_hash[0] == o.prompt_hash[0] &&
               m.prompt_hash[1] == o.prompt_hash[1] && std::memcmp(m.row, o.row, sizeof m.row) == 0 && m.row_hash[0] == o.row_hash[0] &&
               m.row_hash[1] == o.row_hash[1] && std::memcmp(m.solo, o.solo, sizeof m.solo) == 0 && m.solo_hash == o.solo_hash;
    };
    auto agreement = [](const Run& m, const Run& o, const char* label) {
        int same = 0, total = 0, same_tree = 0, tree_total = 0;
        double max_conf = 0;
        for (int i = 0; i < 2; ++i) {
            for (size_t k = 0; k < m.ids[i].size() && k < o.ids[i].size(); ++k, ++total) {
                same += m.ids[i][k] == o.ids[i][k];
                if (k < m.conf[i].size() && k < o.conf[i].size()) max_conf = std::max(max_conf, (double) std::fabs(m.conf[i][k] - o.conf[i][k]));
            }
            for (size_t k = 0; k < m.ids2[i].size() && k < o.ids2[i].size(); ++k, ++total) {
                same += m.ids2[i][k] == o.ids2[i][k];
                if (k < m.conf2[i].size() && k < o.conf2[i].size()) max_conf = std::max(max_conf, (double) std::fabs(m.conf2[i][k] - o.conf2[i][k]));
            }
        }
        for (size_t k = 0; k < m.tree_ids.size() && k < o.tree_ids.size(); ++k, ++tree_total) same_tree += m.tree_ids[k] == o.tree_ids[k];
        std::printf("  %s: path ids agree %d/%d, tree nodes agree %d/%d, max confidence diff %.5g\n", label, same, total, same_tree,
                    tree_total, max_conf);
        return std::make_pair(same, total);
    };
    // Each scenario runs on the main card and with the drafter on the other card: the target's picks and logits must
    // match bit for bit, and every draft path, confidence and tree node must match too. Short = one decode commit; two
    // windows = a second commit at pos 16 (and catches a pinned position buffer reused before its copy ran); long = five
    // decode windows; prefill = the PromptPath chunk commit over 80 rows.
    auto compare_case = [&](const char* label, int T, bool prefill) {
        Run m, o;
        {
            m = scenario(*a, pack_path, -1, sessions, T, prefill);
        }
        {
            o = scenario(*a, pack_path, other, sessions, T, prefill);
        }
        const std::string tag = std::string(label) + " (GPU " + std::to_string(other) + ")";
        check(target_same(m, o), tag + ": picks and last-row logits are the main-card run's bit for bit");
        check(drafts_valid(o), tag + ": the offloaded drafter returns valid paths, batches and a marked tree");
        const auto ag = agreement(m, o, label);
        check(ag.second > 0 && ag.first == ag.second, tag + ": every path id and tree node matches the main-card run");
        bool twins = o.ids[0] == o.ids[1] && o.conf[0].size() == o.conf[1].size();
        for (size_t k = 0; twins && k < o.conf[0].size(); ++k) twins = o.conf[0][k] == o.conf[1][k];
        check(twins, tag + ": both sessions' shared-pass paths and confidences are bit for bit the same");
    };
    compare_case("short prompt", 5, false);
    compare_case("two windows", 17, false);
    compare_case("long prompt", 80, false);
    compare_case("prompt path", 80, true);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
