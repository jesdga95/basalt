// tests/models/qwen35/checkpoint_round_trip.cpp - the dense session's running state through the shared checkpoint
// transfer: saved after a prompt and a few decoded tokens, changed by decoding on, written back, the same greedy tokens
// again and the same bytes when saved a second time. Needs a 27B pack (argument or BASALT_QWEN35_PACK) and its GPU;
// exits 77 without either. Runs once with the pack's drafter on (its waiting row or block context in the state) and once
// plain.  BASALT_QWEN35_CARDS=N splits the layers over CUDA 0..N-1, so every card's part of the state goes through too.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35/adapter.hpp"
#include "../../common/session_copy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// greedy tokens one window of one row at a time from `tok` at `pos`
std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = pos + i;
        r.next_token = &next;
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
        out.push_back(next);
        tok = next;
    }
    return out;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    if (const model::Result e = s.running_state(pos, true, rs); !e.ok()) {
        std::fprintf(stderr, "running_state: %s\n", e.message.c_str());
        std::exit(1);
    }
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

void image_tail_copy(model::ModelSession& s, model::ModelSession& copy, const model::ModelDesc& desc, const std::string& tag) {
    std::vector<int32_t> prompt(31, 2011);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = p.total_tokens = (int) prompt.size();
    check(s.prefill_chunk(p).ok(), "a fresh image prefix reads" + tag);
    std::vector<float> image((size_t) desc.n_embd * 6);
    for (size_t i = 0; i < image.size(); ++i) image[i] = (float) ((int) (i % 23) - 11) * 0.03125f;
    check(s.prefill_embeddings(image.data(), 6, 31, {3, 2}).ok(), "a rectangular image grid reads" + tag);
    const int64_t at = 37;
    const std::vector<uint8_t> state = save(s, at);
    const model::Result copied = copy.copy_cells_from(s, at);
    check(copied.ok(), "image cells copy to another session: " + copied.message + tag);
    if (!copied.ok()) return;
    check(restore(copy, state, at), "the image checkpoint restores" + tag);
    check(save(copy, at) == state, "image tail coordinates survive a copied checkpoint" + tag);
    std::string err;
    const bool drafts = test::same_drafts(s, copy, 2027, at, err);
    check(drafts, "image-tail draft IDs and confidence bits match: " + err + tag);
    check(restore(s, state, at) && restore(copy, state, at), "image checkpoints restore after draft probes" + tag);
    err.clear();
    const bool continuation = model::same_continuation(s, copy, 2027, at, 8, desc.n_vocab, err);
    check(continuation, "image continuation tokens, logits and log probabilities match: " + err + tag);
}

void round_trip(const model::ModelAdapter& a, const std::string& pack, bool draft, int cards) {
    const std::string tag = std::string(draft ? " (drafter on" : " (plain") + (cards > 1 ? ", " + std::to_string(cards) + " cards)" : ")");
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 4096;
    req.sessions = 2;
    req.draft = draft;
    req.spec = draft ? 16 : 0;
    if (cards > 1) {
        req.gpus.mode = program::GpuMode::Split;
        for (int d = 0; d < cards; ++d) {
            model::GpuCards::Card k;
            k.device = d;
            k.index = d;
            k.label = "GPU " + std::to_string(d);
            req.gpus.cards.push_back(k);
        }
    }
    model::Started started;
    if (const model::Result e = a.start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        std::exit(1);
    }
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (const model::Result e = s->prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        std::exit(1);
    }
    // a prompt of ordinary token ids, all but its last read as a prompt
    const int n = 777;
    std::vector<int32_t> prompt(n);
    for (int i = 0; i < n; ++i) prompt[(size_t) i] = 1000 + (int32_t) ((i * 7919) % 30000);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = n - 1;
    p.total_tokens = n - 1;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) {
        std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
        std::exit(1);
    }
    // a few decoded tokens first, so the save settles a pending window
    const std::vector<int32_t> lead = greedy(*s, prompt.back(), n - 1, 8);
    const int64_t at = n - 1 + 8;
    const std::vector<uint8_t> state = save(*s, at);
    check(state.size() == s->running_bytes(), "the saved state is running_bytes() long" + tag);
    std::string words;
    check(s->disk_identity_extra(words) && words.empty() == !draft, "with a drafter the disk tier's words name the cut" + tag);
    model::ModelSession& copy = *started.sessions[1];
    check(copy.prepare().ok(), "the second session prepares" + tag);
    std::vector<int32_t> other(31, 4321);
    model::PrefillRequest q;
    q.tokens = other.data();
    q.n_tokens = q.total_tokens = (int) other.size();
    check(copy.prefill_chunk(q).ok(), "the destination holds another conversation" + tag);
    check(copy.copies_cells() && !copy.can_copy_cells_from(copy, at), "cell copy rejects its own session" + tag);
    check(!copy.can_copy_cells_from(*s, -1) && !copy.can_copy_cells_from(*s, req.max_context + 1),
          "cell copy rejects out-of-range positions" + tag);
    check(!copy.can_copy_cells_from(*s, at + 1), "cell copy rejects backed but uncomputed positions" + tag);
    check(copy.can_copy_cells_from(*s, at), "the checkpoint's cells can be copied" + tag);
    const model::Result copied = copy.copy_cells_from(*s, at);
    check(copied.ok(), "positional cells copy to the other session: " + copied.message + tag);
    if (copied.ok()) {
        check(restore(copy, state, at), "the copied session restores running state" + tag);
        check(save(copy, at) == state, "the copied checkpoint's bytes are identical" + tag);
        std::vector<core::ConversationKv> source_cells, copied_cells;
        check(s->save_cells(source_cells, at).ok() && copy.save_cells(copied_cells, at).ok() &&
              test::same_cells(source_cells, copied_cells), "copied positional cells are byte-identical" + tag);
        std::string err;
        check(test::same_drafts(*s, copy, lead.back(), at, err), "copied drafts and confidences are bit-identical: " + err + tag);
        check(restore(*s, state, at) && restore(copy, state, at), "both checkpoints restore after draft probes" + tag);
        err.clear();
        check(model::same_continuation(*s, copy, lead.back(), at, 24, started.model->desc().n_vocab, err),
              "copied continuation tokens, logits and log probabilities are bit-identical: " + err + tag);
        check(restore(*s, state, at), "the original checkpoint restores after copy comparison" + tag);
        check(!copy.can_copy_cells_from(*s, at + 1), "rewinding invalidates later positional cells" + tag);
    }
    const std::vector<int32_t> first = greedy(*s, lead.back(), at, 24);
    check(restore(*s, state, at), "the state goes back" + tag);
    check(save(*s, at) == state, "saved again it has the same bytes" + tag);
    const std::vector<int32_t> again = greedy(*s, lead.back(), at, 24);
    check(again == first, "the same greedy tokens after the restore" + tag);
    image_tail_copy(*s, copy, started.model->desc(), tag);
    copy.kv_trim(0);
    check(!s->can_copy_cells_from(copy, 1), "trimming clears the source's valid cell extent" + tag);
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_QWEN35_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no 27B pack (argument or BASALT_QWEN35_PACK) or no GPU\n");
        return 77;
    }
    // the pack's GGUF view, as the program opens it
    core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "%s: %s\n", pack.c_str(), err.c_str());
        return 1;
    }
    const char* want = std::getenv("BASALT_QWEN35_CARDS");
    const int cards = std::clamp(want ? std::atoi(want) : 1, 1, devices);
    const std::unique_ptr<model::ModelAdapter> a = models::qwen35::make_adapter();
    round_trip(*a, pack, false, cards);
    round_trip(*a, pack, true, cards);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
