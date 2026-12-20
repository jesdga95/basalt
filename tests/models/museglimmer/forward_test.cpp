// tests/models/museglimmer/forward_test.cpp - the text model end to end on a pack: the greedy tokens of a short prompt
// as Meta's weights in float pick them, and the same logits bits when the window is run again or the prompt is read in
// two calls cut inside a chunk. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77
// without either. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/model_file.hpp"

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
    // a prompt read in one call, or cut inside a chunk with a call for the rest (the server's turn checkpoint): the
    // same logits bits for the window after it
    std::vector<int32_t> text(40);
    for (size_t i = 0; i < text.size(); ++i) text[i] = prompt[i % 5];
    const auto read = [&](int64_t pos, int n) {
        model::PrefillRequest r;
        r.tokens = text.data() + pos, r.n_tokens = n, r.pos = pos;
        if (const model::Result e = s.prefill_chunk(r); !e.ok()) {
            std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    std::vector<float> whole, cut;
    read(0, 39);
    window(text.data() + 39, 1, 39, n3, &whole);
    read(0, 38);
    read(38, 1);
    window(text.data() + 39, 1, 39, n3, &cut);
    check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
          "a prompt cut one row before its end: the same logits bits as in one call");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
