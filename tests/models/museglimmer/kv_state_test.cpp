// tests/models/museglimmer/kv_state_test.cpp - a session's KV through a conversation checkpoint after the prompt has
// wrapped the window layers' rings, at --kv int8, fp16 and nvfp4, and in two-card tensor mode at int8, fp16, fp8 and
// nvfp4: the drafter still offers its block on the wrapped cache, the saved state is running_bytes() long, restored it
// saves to the same bytes and decodes the same greedy tokens; filled to within 12 positions of the context end, fewer
// than a drafter block, the drafter offers nothing and the last positions still decode. Needs a Muse Glimmer pack
// (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either, and leaves the tensor cases out with fewer
// than two GPUs; `--tensor` runs only the two-card tensor cases and exits 77 without two GPUs; the drafter's checks need
// a pack that carries it. The cases follow PierpaoloPernici's community port (its kv_state_test).
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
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

std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos + i, r.next_token = &next;
        need(s.decode_window(r), "decode");
        out.push_back(next);
        tok = next;
    }
    return out;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

int32_t token_at(int64_t i) { return 1000 + (int32_t) ((i * 7919) % 100000); }

void run(const std::string& pack, const char* kv, bool drafter, bool tensor) {
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    constexpr int kContext = 8192, kPrompt = 6600;   // past a window layer's ring of 4128 cells: the prompt wraps it
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    req.draft = drafter;
    req.spec = drafter ? 16 : 0;
    if (tensor) {
        req.gpus.mode = program::GpuMode::Tensor;
        for (int d = 0; d < 2; ++d) {
            model::GpuCards::Card card;
            card.device = d;
            card.index = d;
            card.label = "GPU " + std::to_string(d);
            req.gpus.cards.push_back(card);
        }
    }
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    need(s.kv_back(kContext), "kv_back");
    const std::string at_kv = std::string(" (") + (tensor ? "tensor, --kv " : "--kv ") + kv + ")";
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = kPrompt - 1;
    p.total_tokens = kPrompt - 1;
    need(s.prefill_chunk(p), "prefill");
    const std::vector<int32_t> lead = greedy(s, prompt.back(), kPrompt - 1, 8);
    const int64_t at = kPrompt - 1 + 8;
    int32_t ids[32] = {};
    float conf[32] = {};
    int nd = 0;
    if (drafter) {
        need(s.draft_begin(lead.back(), at, 15), "draft_begin");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end");
        check(nd == 15, "the drafter offers 15 drafts past the ring wrap" + at_kv);
    }
    const std::vector<uint8_t> state = save(s, at);
    check(state.size() == s.running_bytes(), "the saved state of the wrapped rings is running_bytes() long" + at_kv);
    const std::vector<int32_t> first = greedy(s, lead.back(), at, 24);
    check(restore(s, state, at), "the wrapped state goes back" + at_kv);
    check(save(s, at) == state, "saved again it has the same bytes" + at_kv);
    check(greedy(s, lead.back(), at, 24) == first, "the same greedy tokens after restoring the wrapped rings" + at_kv);
    // the 13 global layers' cells parked and put back: their bytes are the format's cells, and the tokens do not change
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, at), "save_cells");
    const std::string name = kv;
    const size_t cell = name == "nvfp4" ? 144 : name == "int8" ? 272 : name == "fp8" ? 256 : 512;
    check(cells.size() == 13 && cells[0].k.size() == (size_t) at * cell && cells[0].v.size() == (size_t) at * cell,
          "a parked conversation holds " + std::to_string(cell) + " bytes a position and layer" + at_kv);
    need(s.restore_cells(cells, at), "restore_cells");
    std::vector<core::ConversationKv> again;
    need(s.save_cells(again, at), "save_cells after restore");
    bool same = again.size() == cells.size();
    for (size_t i = 0; same && i < cells.size(); ++i)
        same = again[i].k == cells[i].k && again[i].v == cells[i].v;
    check(same, "the parked cells save to the same bytes after a restore" + at_kv);
    check(restore(s, state, at) && greedy(s, lead.back(), at, 24) == first,
          "the same greedy tokens after parking and restoring the global cells" + at_kv);
    // within 12 positions of the context end: fewer than a drafter block remain
    const int64_t next = at + 24, end = kContext - 12;
    std::vector<int32_t> more((size_t) (end - next));
    for (size_t i = 0; i < more.size(); ++i) more[i] = token_at(next + (int64_t) i);
    model::PrefillRequest q;
    q.tokens = more.data();
    q.n_tokens = (int) more.size();
    q.pos = next;
    q.total_tokens = (int) more.size();
    need(s.prefill_chunk(q), "prefill to the end");
    if (drafter) {
        nd = -1;
        need(s.draft_begin(prompt[0], end, 15), "draft_begin near the end");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end near the end");
        check(nd == 0, "12 positions from the context end the drafter offers nothing" + at_kv);
    }
    const std::vector<int32_t> last = greedy(s, prompt[0], end, 4);
    check(last.size() == 4 && last[0] >= 0, "the last positions still decode" + at_kv);
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    std::string pack;
    bool tensor_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tensor") == 0) tensor_only = true;
        else if (pack.empty()) pack = argv[i];
    }
    if (pack.empty() && env) pack = env;
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    if (tensor_only && devices < 2) {
        std::printf("skip: --tensor needs two CUDA devices (found %d)\n", devices);
        return 77;
    }
    if (tensor_only) std::printf("note: --tensor runs only the two-card tensor cases\n");
    program::CommonOptions o;
    o.model = pack;
    const bool drafter = models::museglimmer::make_adapter()->planned_spec(o) > 0;
    if (!drafter) std::printf("note: %s carries no drafter; its checks are left out\n", pack.c_str());
    if (tensor_only) {
        for (const char* kv : {"int8", "fp16", "fp8", "nvfp4"}) run(pack, kv, drafter, true);
    } else {
        for (const char* kv : {"int8", "fp16", "nvfp4"}) run(pack, kv, drafter, false);
        if (devices < 2) {
            std::printf("skip: tensor cases need two CUDA devices (found %d)\n", devices);
        } else {
            for (const char* kv : {"int8", "fp16", "fp8", "nvfp4"}) run(pack, kv, drafter, true);
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
