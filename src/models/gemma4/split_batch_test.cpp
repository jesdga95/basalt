// src/models/gemma4/split_batch_test.cpp - the two-card split's late-failure handling: a decode that backs its KV
// and a batch window whose second card reports an expert failure only after the forward. The batch must return an
// error and leave every participant stale, so neither session can reuse the failed window. Needs a Gemma 4 pack
// (argument or BASALT_GEMMA4_PACK), two GPUs, and a BASALT_TEST_INJECTION build; exits 77 without them.
// The first decode also covers Session::kv_back advancing past a backed card instead of retrying it forever:
// pre-fix, that call never returned.
#include "basalt/model/adapter.hpp"
#include "models/gemma4/experts.hpp"
#include "models/gemma4/model.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace basalt::models::gemma4 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& r, const char* what) {
    if (r.ok()) return;
    std::fprintf(stderr, "%s: %s\n", what, r.message.c_str());
    std::exit(1);
}

model::LoadRequest split_request(const std::string& pack) {
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2;
    req.kv = "fp8";
    req.spec = 0;
    req.gpus.mode = program::GpuMode::Split;
    req.gpus.given = {0.5, 0.5};
    for (int i = 0; i < 2; ++i) {
        model::GpuCards::Card c;
        c.device = c.index = i;
        c.label = "GPU " + std::to_string(i);
        size_t free = 0, total = 0;
        if (cudaSetDevice(i) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) std::exit(1);
        c.free = free;
        req.gpus.cards.push_back(c);
    }
    if (cudaSetDevice(0) != cudaSuccess) std::exit(1);
    return req;
}

model::Result one_window(model::ModelSession& s, const int32_t* tokens, int n, int64_t pos) {
    int32_t next = 0;
    model::DecodeRequest r;
    r.tokens = tokens, r.n_tokens = n, r.pos = pos, r.next_token = &next;
    return s.decode_window(r);
}

}  // namespace

int main(int argc, char** argv) {
#ifndef BASALT_TEST_INJECTION
    std::printf("skip: needs a BASALT_TEST_INJECTION build\n");
    return 77;
#endif
    const char* env = std::getenv("BASALT_GEMMA4_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::printf("skip: no Gemma 4 pack (argument or BASALT_GEMMA4_PACK) or fewer than two GPUs\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::gemma4::make_adapter();
    model::Started started;
    need(a->start(split_request(pack), started), "start (split)");
    check(started.sessions.size() == 2, "two sessions start in split mode");
    const auto& gm = static_cast<const models::gemma4::Gemma4Model&>(*started.model);
    check(gm.split(), "the model runs split");
    model::ModelSession* s0 = started.sessions[0].get();
    model::ModelSession* s1 = started.sessions[1].get();
    need(s0->prepare(), "prepare session 0");
    need(s1->prepare(), "prepare session 1");

    // Backing KV and decoding on both cards: kv_back must return after backing card 0 (it once retried it forever).
    const int32_t prompt[] = {2, 1000, 2000, 3000, 4000};
    need(one_window(*s0, prompt, 5, 0), "decode_window backs and decodes on both cards");
    need(one_window(*s1, prompt, 5, 0), "decode_window primes session 1 for the batch");
    check(true, "decode_window returns (kv_back advanced past card 0)");

    models::gemma4::TierExperts* card1 = gm.experts(1);
    if (!card1) {
        std::printf("skip: card 1 holds no TierExperts for this pack; the batch late-failure half needs an MoE pack\n");
        return g_failures ? 1 : 77;
    }

    // A good two-session batch window, then one whose card-1 expert failure lands in end_window, after the forward.
    const int32_t more[] = {5000, 6000};
    auto run_batch = [&]() {
        model::ModelSession* peers[] = {s0, s1};
        model::DecodeRequest reqs[2];
        int32_t next[2] = {};
        for (int i = 0; i < 2; ++i) {
            reqs[i].tokens = more, reqs[i].n_tokens = 2, reqs[i].pos = 5, reqs[i].next_token = &next[i];
        }
        return s0->decode_batch(peers, reqs, 2);
    };
    need(run_batch(), "first batch window succeeds");
#ifdef BASALT_TEST_INJECTION
    card1->arm_end_window_failure_for_test();
#endif
    const model::Result bad = run_batch();
    check(!bad.ok(), "batch window with a late card-1 expert failure returns an error");

    // Neither session may reuse the failed window: the position past it is not valid, and the window's own
    // start is stale rather than valid.
    const int32_t one[] = {7000};
    check(!one_window(*s0, one, 1, 7).ok(), "session 0 cannot decode past the failed window");
    check(!one_window(*s1, one, 1, 7).ok(), "session 1 cannot decode past the failed window");
    check(!one_window(*s0, one, 1, 5).ok(), "session 0 cannot reuse the failed window's start");
    check(!one_window(*s1, one, 1, 5).ok(), "session 1 cannot reuse the failed window's start");
    return g_failures ? 1 : 0;
}
