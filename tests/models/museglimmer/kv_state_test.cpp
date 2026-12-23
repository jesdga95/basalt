// tests/models/museglimmer/kv_state_test.cpp - a session's KV through a conversation checkpoint after the prompt has
// wrapped the window layers' rings, at --kv int8, fp16 and nvfp4: the drafter still offers its block on the wrapped cache, the
// saved state is running_bytes() long, restored it saves to the same bytes and decodes the same greedy tokens; filled to
// within 12 positions of the context end, fewer than a drafter block, the drafter offers nothing and the last positions
// still decode. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either;
// pass --split after the pack for the two-card hand-off, stop/resume and fp8 checks. The drafter checks need a pack
// that carries it. The cases follow PierpaoloPernici's community port (its kv_state_test).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/options.hpp"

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

// Compare one pipelined read to the same grid one piece at a time. Stopping between chunks drains the hand-off.
void split_read(model::ModelSession& s, const model::PrefillRequest& p, const models::museglimmer::MuseGlimmerModel& m) {
    using models::museglimmer::kChunk;
    const bool drafter = m.has_drafter();
    const bool ahead = models::museglimmer::split_ahead(m.pack(), m.cut(), drafter);
    const auto rings = save(s, p.n_tokens);
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, p.n_tokens), "save split cells");
    const auto draft = [&] {
        std::vector<int32_t> ids(15);
        if (drafter) {
            float conf[15]{};
            int n = 0;
            need(s.draft_begin(1000, p.n_tokens, 15), "split draft_begin");
            need(s.draft_end(ids.data(), conf, 15, n, {}), "split draft_end");
            check(n == 15, "full split draft block");
        }
        return ids;
    };
    const auto expected = draft();
    const auto compare = [&] {
        check(save(s, p.n_tokens) == rings, "identical split window rings");
        std::vector<core::ConversationKv> got;
        need(s.save_cells(got, p.n_tokens), "read split cells");
        check(cells.size() == got.size() && std::equal(cells.begin(), cells.end(), got.begin(), [](const auto& a, const auto& b) {
            return a.k == b.k && a.v == b.v;
        }), "identical split global cells");
        if (drafter) check(draft() == expected, "identical split drafts");
    };
    model::PrefillRequest q = p;
    for (int i = 0; i < p.n_tokens; i += q.n_tokens) {
        q.pos = i, q.tokens = p.tokens + i, q.n_tokens = std::min(kChunk, p.n_tokens - i);
        need(s.prefill_chunk(q), "one chunk at a time");
    }
    compare();
    // A session can resume inside a grid chunk. The first and last pieces are then both short.
    q = p;
    q.n_tokens = 219;
    need(s.prefill_chunk(q), "partial first chunk");
    q.pos = q.n_tokens, q.tokens += q.n_tokens, q.n_tokens = p.n_tokens - q.n_tokens;
    need(s.prefill_chunk(q), "resume inside the grid");
    compare();
    q = p;
    int reached = 0;
    q.progress = [&](int n) { reached = n; };
    q.stop = [&] { return reached > 0; };
    need(s.prefill_chunk(q), "stop a split read");
    check(reached == (ahead ? 2 : 1) * kChunk, "only the in-flight chunk drains after a stop");
    q = p;
    q.pos = reached, q.tokens += reached, q.n_tokens -= reached;
    need(s.prefill_chunk(q), "resume a split read");
    compare();
}

void run(const std::string& pack, const char* kv, bool drafter, bool split) {
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    constexpr int kContext = 8192, kPrompt = 6600;   // past a window layer's ring of 4128 cells: the prompt wraps it
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    req.draft = drafter;
    req.spec = drafter ? 16 : 0;
    if (split) {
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
    }
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    need(s.kv_back(kContext), "kv_back");
    const std::string at_kv = std::string(" (--kv ") + kv + ")";
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = kPrompt - 1;
    p.total_tokens = kPrompt - 1;
    need(s.prefill_chunk(p), "prefill");
    if (split) split_read(s, p, static_cast<const models::museglimmer::MuseGlimmerModel&>(*started.model));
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
    // the same number of bytes in another order over another cut: the disk tier tells the files apart by these words
    std::string layout;
    check(s.disk_identity_extra(layout) && layout.starts_with("rings cut") && (layout == "rings cut") == !split,
          "the disk tier's words name how the cards hold the rings: \"" + layout + "\"" + at_kv);
    const std::vector<int32_t> first = greedy(s, lead.back(), at, 24);
    if (split && drafter) {
        // Verify split tree verification produces identical greedy tokens and compacted KV state past the ring wrap.
        check(s.draft_on_admission(), "split solo session enables draft_on_admission" + at_kv);
        check(restore(s, state, at), "restore before split tree verify" + at_kv);
        std::vector<int32_t> tree_out;
        int32_t cur = lead.back();
        int64_t pos = at;
        int tree_steps = 0, iters = 0;
        while ((int) tree_out.size() < 24 && iters < 32) {
            ++iters;
            int32_t t_ids[32] = {};
            float t_conf[32] = {};
            int tn = 0;
            need(s.draft_begin(cur, pos, 15), "split tree draft_begin");
            need(s.draft_end(t_ids, t_conf, 15, tn, {}), "split tree draft_end");
            std::vector<int32_t> win(1 + (size_t) tn);
            win[0] = cur;
            for (int i = 0; i < tn; ++i) win[1 + (size_t) i] = t_ids[i];
            std::vector<int32_t> row_tok(win.size(), -1);
            int accepted = -1;
            int32_t next_tok = -1;
            model::DecodeRequest dr;
            dr.tokens = win.data();
            dr.n_tokens = (int) win.size();
            dr.pos = pos;
            dr.row_tokens = row_tok.data();
            dr.tree_accepted = &accepted;
            dr.next_token = &next_tok;
            need(s.decode_window(dr), "split tree decode_window");
            if (accepted >= 0) ++tree_steps;
            int emit = accepted >= 0 ? accepted + 1 : 1;
            if (accepted < 0) {
                for (int i = 0; i + 1 < dr.n_tokens && row_tok[(size_t) i] == win[1 + (size_t) i]; ++i) ++emit;
            }
            for (int i = 0; i < emit; ++i) tree_out.push_back(row_tok[(size_t) i]);
            cur = row_tok[(size_t) (emit - 1)];
            pos += emit;
        }
        const std::vector<uint8_t> tree_rings = save(s, pos);
        std::vector<core::ConversationKv> tree_cells;
        need(s.save_cells(tree_cells, pos), "save split tree global cells");
        check(restore(s, state, at), "restore before plain match" + at_kv);
        const std::vector<int32_t> plain_exact = greedy(s, lead.back(), at, (int) tree_out.size());
        const std::vector<uint8_t> plain_rings = save(s, pos);
        std::vector<core::ConversationKv> plain_cells;
        need(s.save_cells(plain_cells, pos), "save plain global cells");
        const bool cells_ok = tree_cells.size() == plain_cells.size() &&
            std::equal(tree_cells.begin(), tree_cells.end(), plain_cells.begin(),
                       [](const auto& a, const auto& b) { return a.k == b.k && a.v == b.v; });
        check(tree_out == plain_exact && tree_steps > 0, "split tree verification matches plain greedy tokens" + at_kv);
        check(tree_rings == plain_rings && cells_ok, "split tree verification leaves identical compacted KV state" + at_kv);
    }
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
    // Capture a one-row window at the start of the context, then replay it after the ring wraps.
    // Dropping the slot's backing clears its graphs, so the second read has a fresh window at the same position.
    const auto tail = [&] {
        need(s.prefill_chunk(p), "prefill for graph replay");
        std::vector<float> logits((size_t) started.model->desc().n_vocab);
        model::DecodeRequest r;
        r.tokens = &prompt.back(), r.n_tokens = 1, r.pos = kPrompt - 1, r.logits = logits.data();
        need(s.decode_window(r), "graph replay");
        return logits;
    };
    s.kv_trim(0);
    greedy(s, prompt[0], 0, 3);
    const auto replay = tail();
    s.kv_trim(0);
    const auto fresh = tail();
    check(std::memcmp(replay.data(), fresh.data(), fresh.size() * sizeof(float)) == 0,
          "a short-context graph gives the same logits after the ring wraps as a fresh window" + at_kv);
    if (split && drafter) {
        // Natural-text prompt exercises non-contiguous accepted tree branches so per-card tree_compact is proven non-vacuously.
        const int32_t nat[5] = {954, 7963, 323, 11698, 373};
        auto seed_nat = [&] {
            s.kv_trim(0);
            need(s.kv_back(512), "kv_back natural split tree");
            model::PrefillRequest np;
            np.tokens = nat;
            np.n_tokens = 4;
            np.total_tokens = 4;
            need(s.prefill_chunk(np), "prefill natural split tree");
        };
        seed_nat();
        std::vector<int32_t> nat_out;
        int32_t cur = nat[4];
        int64_t pos = 4;
        int nat_tree = 0, noncontig = 0, iters = 0;
        while (((int) nat_out.size() < 24 || noncontig == 0) && iters < 48 && pos + 32 < 512) {
            ++iters;
            int32_t t_ids[32] = {};
            float t_conf[32] = {};
            int tn = 0;
            need(s.draft_begin(cur, pos, 15), "natural split tree draft_begin");
            need(s.draft_end(t_ids, t_conf, 15, tn, {}), "natural split tree draft_end");
            std::vector<int32_t> win(1 + (size_t) tn);
            win[0] = cur;
            for (int i = 0; i < tn; ++i) win[1 + (size_t) i] = t_ids[i];
            std::vector<int32_t> row_tok(win.size(), -1);
            int accepted = -1;
            int32_t next_tok = -1;
            model::DecodeRequest dr;
            dr.tokens = win.data();
            dr.n_tokens = (int) win.size();
            dr.pos = pos;
            dr.row_tokens = row_tok.data();
            dr.tree_accepted = &accepted;
            dr.next_token = &next_tok;
            need(s.decode_window(dr), "natural split tree decode_window");
            if (accepted >= 0) {
                ++nat_tree;
                bool nc = false;
                for (int i = 0; i < accepted; ++i)
                    if (row_tok[(size_t) i] != win[1 + (size_t) i]) nc = true;
                if (nc) ++noncontig;
            }
            int emit = accepted >= 0 ? accepted + 1 : 1;
            if (accepted < 0) {
                for (int i = 0; i + 1 < dr.n_tokens && row_tok[(size_t) i] == win[1 + (size_t) i]; ++i) ++emit;
            }
            for (int i = 0; i < emit; ++i) nat_out.push_back(row_tok[(size_t) i]);
            cur = row_tok[(size_t) (emit - 1)];
            pos += emit;
        }
        const std::vector<uint8_t> nat_rings = save(s, pos);
        std::vector<core::ConversationKv> nat_cells;
        need(s.save_cells(nat_cells, pos), "save natural split tree global cells");
        seed_nat();
        const std::vector<int32_t> nat_plain = greedy(s, nat[4], 4, (int) nat_out.size());
        const std::vector<uint8_t> nat_plain_rings = save(s, pos);
        std::vector<core::ConversationKv> nat_plain_cells;
        need(s.save_cells(nat_plain_cells, pos), "save natural plain global cells");
        const bool nat_cells_ok = nat_cells.size() == nat_plain_cells.size() &&
            std::equal(nat_cells.begin(), nat_cells.end(), nat_plain_cells.begin(),
                       [](const auto& a, const auto& b) { return a.k == b.k && a.v == b.v; });
        check(nat_out == nat_plain && nat_tree > 0 && noncontig > 0,
              "split tree non-contiguous compaction matches plain greedy (" + std::to_string(noncontig) +
                  " non-contiguous steps)" + at_kv);
        check(nat_rings == nat_plain_rings && nat_cells_ok,
              "split tree non-contiguous compaction leaves identical KV state" + at_kv);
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
    program::CommonOptions o;
    o.model = pack;
    const bool drafter = models::museglimmer::make_adapter()->planned_spec(o) > 0;
    if (!drafter) std::printf("note: %s carries no drafter; its checks are left out\n", pack.c_str());
    const bool split = argc > 2 && std::string(argv[2]) == "--split";
    if (split && devices < 2) return 77;
    for (const char* kv : {"int8", "fp16", "nvfp4"}) run(pack, kv, drafter, split);
    if (split) run(pack, "fp8", drafter, true);
    if (split && drafter) run(pack, "int8", false, true);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
