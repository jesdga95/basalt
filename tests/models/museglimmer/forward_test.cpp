// tests/models/museglimmer/forward_test.cpp - the text model end to end on a pack: the greedy tokens of a short prompt
// as Meta's weights in float pick them, and the same logits bits when the window is run again. Needs a Muse Glimmer pack
// (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. Cases follow PierpaoloPernici's community
// port.
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/model/memory_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    {
        model::MemoryAsk ask;
        ask.req = req;
        ask.req.draft = true;
        ask.kv = "int8";
        ask.context = 256000;
        ask.cards.resize(1);
        ask.cards[0].free = 15239ull << 20;
        ask.cards[0].total = 16ull << 30;
        ask.host_available = 64ull << 30;
        model::MemoryPlan direct, ram, short_ram;
        a->plan_memory(ask, direct);
        check(!direct.why.empty(), "the full GPU load exceeds the card");
        ask.req.ple_io = "ram";
        a->plan_memory(ask, ram);
        check(ram.reason.empty() && ram.why.empty() && ram.streams_layers && ram.host.pinned > 0 &&
              ram.cards.size() == 1 && ram.cards[0].weights + ram.cards[0].workspace + ram.cards[0].reserve +
              ram.cards[0].kv_full <= ask.cards[0].free, "streamed placement leaves room for the full context");
        ask.req.vision = true;
        ask.req.sessions = 3;
        ask.context = 262144;
        model::MemoryPlan vision;
        a->plan_memory(ask, vision);
        check(vision.reason.empty() && vision.why.empty() && vision.streams_layers &&
              vision.host.pinned > ram.host.pinned, "the vision start budgets pinned weights and concurrent staging");
        ask.host_available = 1;
        a->plan_memory(ask, short_ram);
        check(!short_ram.why.empty(), "the RAM plan refuses insufficient host memory");

        ask.req.vision = false;
        ask.req.sessions = 1;
        ask.context = 256000;
        ask.host_available = 64ull << 30;
        ask.cards[0].total = ask.cards[0].free = 32ull << 30;
        model::MemoryPlan full, mapped;
        a->plan_memory(ask, full);
        check(full.why.empty() && !full.streams_layers && !full.host.pinned, "a fitting load stays on the GPU");
        if (full.cards.empty()) return 1;
        ask.req.vision = true;
        model::MemoryPlan encoder;
        a->plan_memory(ask, encoder);
        check(encoder.why.empty() && !encoder.streams_layers && encoder.host.pinned > 0,
              "the vision encoder alone counts against pinned RAM");
        ask.req.vision = false;
        const auto& c = full.cards[0];
        ask.cards[0].free = c.weights + c.workspace + c.reserve + c.kv_full - 1;
        a->plan_memory(ask, mapped);
        check(mapped.why.empty() && !mapped.streams_layers && mapped.host.pinned && mapped.cards.size() == 1 &&
              mapped.cards[0].workspace == c.workspace, "mapping only the embedding needs no layer staging");
    }
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        return 1;
    }
    const int64_t nv = started.model->desc().n_vocab;
    // "The capital of France is": the float reference picks " Paris", then ".", " The", " capital"
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    const auto window = [&](const int32_t* tokens, int n, int64_t pos, int32_t& next, std::vector<float>* logits) {
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = n, r.pos = pos, r.next_token = &next;
        if (logits) logits->resize((size_t) nv), r.logits = logits->data();
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    int32_t next = -1;
    std::vector<float> first, again;
    window(prompt, 5, 0, next, &first);
    check(next == 13796, "the prompt's last row picks 13796 (Paris)");
    const int32_t want[3] = {26, 589, 7963};
    int32_t tok = next;
    for (int i = 0; i < 3; ++i) {
        int32_t n2 = -1;
        window(&tok, 1, 5 + i, n2, nullptr);
        check(n2 == want[i], "token " + std::to_string(i + 2) + " is " + std::to_string(want[i]));
        tok = n2;
    }
    int32_t n3 = -1;
    window(prompt, 5, 0, n3, &again);
    check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
          "the window again from position 0: the same logits bits");
    // Limit the room for weights and scratch to force the same window through the RAM path.
    started.sessions.clear();
    started.model.reset();
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return 1;
    req.ple_io = "ram";
    req.vram_reserve_given = true;
    req.vram_reserve_mib = std::max(1024, (int) (free >> 20) - 14 * 1024);
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "RAM start: %s\n", e.message.c_str());
        return 1;
    }
    model::DecodeRequest r;
    r.tokens = prompt, r.n_tokens = 5, r.pos = 0, r.next_token = &n3, r.logits = again.data();
    auto& streamed = *started.sessions.front();
    const std::string info = streamed.info_words();
    check(info.find("host_weight_bytes=") != std::string::npos && info.find("host_weight_bytes=0 ") == std::string::npos,
          "the constrained load placed weights in RAM");
    check(info.find("host_embedding_bytes=") != std::string::npos && info.find("host_embedding_bytes=0 ") == std::string::npos,
          "the constrained load mapped the embedding");
    check(streamed.prepare().ok() && streamed.decode_window(r).ok() && n3 == next &&
          std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0, "RAM layers preserve every logit bit");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
