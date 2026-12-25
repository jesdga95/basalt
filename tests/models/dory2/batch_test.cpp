// tests/models/dory2/batch_test.cpp - several chats in one pass through the model's own sessions (GPU, run by hand):
//   dory2_batch_test PACK LOOPS [fp32|bf16]
// Every logit of a chat in company must have the bits of the same chat alone: chats at different positions, the first one up
// to the last cell of the context, a chat leaving, windows of several rows of which some are kept. A call that one chat's
// request refuses must leave the others able to go on.
#include "models/dory2/adapter.hpp"
#include "models/dory2/model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

constexpr int kChats = 5, kContext = 512, kSteps = 8;

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
void need(const model::Result& r, const std::string& what) {
    if (r.ok()) return;
    std::printf("FAIL %s: %s\n", what.c_str(), r.message.c_str());
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::printf("usage: %s PACK LOOPS [fp32|bf16]\n", argv[0]);
        return 2;
    }
    models::dory2::loops_flag() = std::atoi(argv[2]);
    models::dory2::gdp_bf16_flag() = argc == 4 && std::string(argv[3]) == "bf16";
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = kContext;
    req.sessions = kChats;
    model::Started started;
    need(models::dory2::make_adapter()->start(req, started), "start");
    const int vocab = started.model->desc().n_vocab;
    std::vector<model::ModelSession*> ss;
    for (const auto& s : started.sessions) ss.push_back(s.get());

    // chat 0 writes the context's last cell in the last step
    const int start[kChats] = {kContext - kSteps, 3, 200, 33, 64};
    const auto token = [&](int c, int64_t pos) { return (int32_t) ((pos * 7 + c * 13 + 5) % vocab); };
    const auto prompt = [&](int c) {
        std::vector<int32_t> t;
        for (int i = 0; i < start[c]; ++i) t.push_back(token(c, i));
        model::PrefillRequest r;
        r.tokens = t.data(), r.n_tokens = start[c], r.pos = 0;
        need(ss[(size_t) c]->prefill_chunk(r), "prompt of chat " + std::to_string(c));
    };
    struct Row {
        std::vector<int32_t> tokens;
        std::vector<float> logits;
        model::DecodeRequest r;
    };
    // chat c's window of `rows` rows at start + at
    const auto window = [&](int c, int at, int rows) {
        auto w = std::make_unique<Row>();
        for (int i = 0; i < rows; ++i) w->tokens.push_back(token(c, start[c] + at + i));
        w->logits.resize((size_t) vocab);
        w->r.tokens = w->tokens.data(), w->r.n_tokens = rows, w->r.pos = start[c] + at, w->r.logits = w->logits.data();
        return w;
    };
    const auto together = [&](std::vector<std::unique_ptr<Row>>& ws, const std::vector<int>& chats) {
        std::vector<model::ModelSession*> s;
        std::vector<model::DecodeRequest> r;
        for (size_t i = 0; i < chats.size(); ++i) s.push_back(ss[(size_t) chats[i]]), r.push_back(ws[i]->r);
        return s[0]->decode_batch(s.data(), r.data(), (int) s.size());
    };
    const auto equal = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };

    std::vector<std::vector<std::vector<float>>> alone((size_t) kChats);
    for (int c = 0; c < kChats; ++c) {
        prompt(c);
        for (int t = 0; t < kSteps; ++t) {
            auto w = window(c, t, 1);
            need(ss[(size_t) c]->decode_window(w->r), "chat " + std::to_string(c) + " alone");
            alone[(size_t) c].push_back(w->logits);
        }
    }

    // one row a chat; the last chat leaves before the last two steps, so the last passes are a new composition
    for (int c = 0; c < kChats; ++c) prompt(c);
    bool same = true;
    for (int t = 0; t < kSteps; ++t) {
        std::vector<int> chats;
        for (int c = 0; c < kChats - (t >= kSteps - 2); ++c) chats.push_back(c);
        std::vector<std::unique_ptr<Row>> ws;
        for (const int c : chats) ws.push_back(window(c, t, 1));
        const model::Result r = together(ws, chats);
        if (!r.ok()) {
            check(false, "step " + std::to_string(t) + ", the first chat at " + std::to_string(start[0] + t) + ": " + r.message);
            return 1;
        }
        for (size_t i = 0; i < chats.size(); ++i) same = same && equal(ws[i]->logits, alone[(size_t) chats[i]][(size_t) t]);
    }
    check(same, "one row a chat, the first chat up to the last cell: the bits of each chat alone");

    // windows of 3 rows, 2 kept, beside chats of one row
    for (int c = 0; c < kChats; ++c) prompt(c);
    same = true;
    for (int t = 0; t + 3 <= kSteps; t += 2) {
        std::vector<int> chats;
        std::vector<std::unique_ptr<Row>> ws;
        for (int c = 0; c < kChats; ++c) chats.push_back(c), ws.push_back(window(c, c % 2 ? t / 2 : t, c % 2 ? 1 : 3));
        need(together(ws, chats), "mixed windows");
        std::vector<model::ModelSession*> s;
        std::vector<int> kept;
        for (int c = 0; c < kChats; ++c) {
            same = same && equal(ws[(size_t) c]->logits, alone[(size_t) c][(size_t) (c % 2 ? t / 2 : t + 2)]);
            if (c % 2 == 0) s.push_back(ss[(size_t) c]), kept.push_back(2);
        }
        need(s[0]->decode_kept(s.data(), kept.data(), (int) s.size()), "decode_kept");
    }
    check(same, "windows of 3 rows with 2 kept beside one-row chats: the bits of each chat alone");

    // logged state updates (every chat one row): each count of passes, then a chat alone, all but one, and longer windows
    same = true;
    for (int k = 1; k <= 4; ++k) {
        for (int c = 0; c < kChats; ++c) prompt(c);
        std::vector<int> all;
        for (int c = 0; c < kChats; ++c) all.push_back(c);
        for (int t = 0; t < k; ++t) {
            std::vector<std::unique_ptr<Row>> ws;
            for (const int c : all) ws.push_back(window(c, t, 1));
            need(together(ws, all), "one row a chat");
        }
        auto solo = window(1, k, 1);
        need(ss[1]->decode_window(solo->r), "one chat alone");
        same = same && equal(solo->logits, alone[1][(size_t) k]);
        const std::vector<int> rest = {0, 2, 3, 4};
        std::vector<std::unique_ptr<Row>> ws;
        for (const int c : rest) ws.push_back(window(c, k, 1));
        need(together(ws, rest), "the others");
        for (size_t i = 0; i < rest.size(); ++i) same = same && equal(ws[i]->logits, alone[(size_t) rest[i]][(size_t) k]);
        ws.clear();
        for (const int c : all) ws.push_back(window(c, k + 1, c % 2 ? 1 : 2));
        need(together(ws, all), "windows after logged updates");
        for (int c = 0; c < kChats; ++c) same = same && equal(ws[(size_t) c]->logits, alone[(size_t) c][(size_t) (k + (c % 2 ? 1 : 2))]);
    }
    check(same, "passes of one row a chat, then a chat alone, the others, windows: the bits of each chat alone");

    // a checkpoint taken while an update is logged holds the current state
    for (int c = 0; c < kChats; ++c) prompt(c);
    {
        std::vector<int> all = {0, 1, 2, 3, 4};
        std::vector<std::unique_ptr<Row>> ws;
        for (const int c : all) ws.push_back(window(c, 0, 1));
        need(together(ws, all), "one row a chat");
        const auto state = [&](int c, int64_t pos) {
            core::RunningState r;
            need(ss[(size_t) c]->running_state(pos, true, r), "running_state");
            std::vector<uint8_t> x(r.regions[0].bytes);
            if (cudaStreamSynchronize((cudaStream_t) r.stream) != cudaSuccess ||
                cudaMemcpy(x.data(), r.regions[0].dev, x.size(), cudaMemcpyDeviceToHost) != cudaSuccess) x.clear();
            return x;
        };
        same = true;
        for (const int c : all) {
            const std::vector<uint8_t> got = state(c, start[c] + 1);
            prompt(c);
            auto w = window(c, 0, 1);
            need(ss[(size_t) c]->decode_window(w->r), "chat alone");
            same = same && !got.empty() && got == state(c, start[c] + 1);
        }
        check(same, "a checkpoint after a pass has the state of each chat alone");
    }

    // the last chat asks for a position its state is not at: refused, and the others go on
    for (int c = 0; c < kChats; ++c) prompt(c);
    {
        std::vector<int> chats;
        std::vector<std::unique_ptr<Row>> ws;
        for (int c = 0; c < kChats; ++c) chats.push_back(c), ws.push_back(window(c, c == kChats - 1 ? 1 : 0, 1));
        check(!together(ws, chats).ok(), "a request at a wrong position is refused");
        chats.pop_back();
        ws.clear();
        for (const int c : chats) ws.push_back(window(c, 0, 1));
        const model::Result r = together(ws, chats);
        same = r.ok();
        for (size_t i = 0; same && i < chats.size(); ++i) same = equal(ws[i]->logits, alone[(size_t) chats[i]][0]);
        check(same, "the other chats go on after a refused call" + (r.ok() ? std::string() : ": " + r.message));
    }
    std::printf("%s\n", failures ? "FAILED" : "dory2_batch_test: ok");
    return failures ? 1 : 0;
}
