// tests/models/mistral5/split_gpu_test.cpp - gpu-mode split on a tiny Mistral 5 pack: the cards divide the blocks, each
// holding its own weights, KV cells, DeltaProduct state and expert tier.  One-card output is the reference: the prompt's
// canonical running state, greedy picks and logits through windows of 1 to 4 rows (with the MTP block on and off), the
// drafter's picks and probabilities, a running-state checkpoint saved and restored, two sessions in one batch window,
// --diag-gpu-same, a three-card split when three sm_120 devices are present, and a picture through the vision tower.
// Needs the pack (argument or BASALT_MISTRAL5_PACK), or generates it with tools/convert/mistral5_tiny_pack.py, and two
// sm_120 GPUs; exits 77 without them.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

using namespace basalt;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}
[[noreturn]] void die(const char* what, const std::string& msg) {
    std::fprintf(stderr, "%s: %s\n", what, msg.c_str());
    std::exit(1);
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

bool file_nonempty(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fclose(f);
    return n > 0;
}

std::vector<int> sm120_devices() {
    std::vector<int> out;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return out;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major != 12) continue;
        cudaSetDevice(d);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (2ull << 30)) out.push_back(d);
    }
    cudaSetDevice(prev);
    return out;
}

std::string resolve_pack(int argc, char** argv) {
    if (argc > 1 && file_nonempty(argv[1])) return argv[1];
    if (const char* e = std::getenv("BASALT_MISTRAL5_PACK"); e && *e && file_nonempty(e)) return e;
#ifdef MISTRAL5_SRC_DIR
    const std::string out = "/tmp/mistral5_tiny.basalt";
    const std::vector<std::string> pythons = {
        "python3",
        std::string(MISTRAL5_SRC_DIR) + "/.venv/bin/python",
        "python",
    };
    const std::string script = std::string(MISTRAL5_SRC_DIR) + "/tools/convert/mistral5_tiny_pack.py";
    for (const std::string& py : pythons) {
        const std::string cmd = "'" + py + "' '" + script + "' '" + out + "' >/dev/null 2>&1";
        if (std::system(cmd.c_str()) == 0 && file_nonempty(out)) return out;
    }
#endif
    return "";
}

std::vector<int32_t> make_prompt(int n) {
    std::vector<int32_t> out((size_t) n);
    uint32_t x = 12345;
    for (int32_t& t : out) {
        x = x * 1664525u + 1013904223u;
        t = 1000 + (int32_t) ((x >> 8) % 256);
    }
    return out;
}

struct Saved {
    core::RunningState rs;
    std::vector<uint8_t> bytes;
};

Saved save_state(model::ModelSession& s, int64_t pos) {
    Saved sv;
    if (const model::Result e = s.running_state(pos, true, sv.rs); !e.ok()) die("running_state", e.message);
    sv.bytes.resize(sv.rs.bytes());
    std::memcpy(sv.bytes.data(), sv.rs.head.data(), sv.rs.head.size());
    std::string err;
    if (!core::running_copy_out(sv.rs, sv.bytes.data(), err)) die("running_copy_out", err);
    return sv;
}

void restore_state(model::ModelSession& s, int64_t pos, const Saved& sv) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok()) die("running_state", "restore description failed");
    if (rs.bytes() != sv.bytes.size())
        die("restore_state", "state bytes differ: " + std::to_string(rs.bytes()) + " vs " + std::to_string(sv.bytes.size()));
    std::string err;
    if (!core::running_copy_in(rs, sv.bytes.data(), err)) die("running_copy_in", err);
    if (const model::Result e = s.running_restored(pos, sv.bytes.data()); !e.ok()) die("running_restored", e.message);
}

// The running state in global layer order: head, every card's DeltaProduct states in card order, every card's convolution
// histories in card order, then card 0's last hidden state (MTP on).  One card and any split agree bit for bit.
std::vector<uint8_t> canonical(const Saved& sv) {
    const core::RunningState& rs = sv.rs;
    const std::vector<uint8_t>& bytes = sv.bytes;
    std::vector<const std::vector<core::DeviceRegion>*> cards;
    cards.push_back(&rs.regions);
    if (!rs.peer_regions.empty()) cards.push_back(&rs.peer_regions);
    for (const core::RunningState::LaterCard& c : rs.further)
        if (!c.regions.empty()) cards.push_back(&c.regions);
    std::vector<std::vector<std::pair<size_t, size_t>>> spans(cards.size());
    size_t at = rs.head.size();
    for (size_t c = 0; c < cards.size(); ++c)
        for (const core::DeviceRegion& r : *cards[c]) {
            spans[c].push_back({at, r.bytes});
            at += r.bytes;
        }
    std::vector<uint8_t> out(bytes.begin(), bytes.begin() + (long) rs.head.size());
    const auto append = [&](size_t c, size_t r) {
        if (c >= spans.size() || r >= spans[c].size()) return;
        const auto [off, n] = spans[c][r];
        out.insert(out.end(), bytes.begin() + (long) off, bytes.begin() + (long) (off + n));
    };
    for (size_t c = 0; c < cards.size(); ++c) append(c, 0);   // gs
    for (size_t c = 0; c < cards.size(); ++c) append(c, 1);   // gconv
    if (!cards.empty()) append(0, 2);                         // h_last (MTP)
    return out;
}

std::vector<uint8_t> canonical_state(model::ModelSession& s, int64_t pos) {
    const Saved sv = save_state(s, pos);
    return canonical(sv);
}

int32_t window(model::ModelSession& s, const int32_t* tok, int T, int64_t pos, int V, std::vector<int32_t>& picks,
               std::vector<uint64_t>& logits) {
    std::vector<int32_t> rows((size_t) T, -1);
    std::vector<float> lg((size_t) V, 0.f);
    model::DecodeRequest r;
    r.tokens = tok;
    r.n_tokens = T;
    r.pos = pos;
    r.row_tokens = rows.data();
    r.logits = lg.data();
    if (const model::Result e = s.decode_window(r); !e.ok()) die("decode", e.message);
    picks.insert(picks.end(), rows.begin(), rows.end());
    logits.push_back(fnv(lg.data(), (size_t) V * sizeof(float)));
    return rows.back();
}

void capture_drafts(model::ModelSession& s, int32_t anchor, int64_t pos, std::vector<int32_t>& ids_out,
                    std::vector<uint32_t>& conf_bits) {
    constexpr int kCap = 8;
    if (const model::Result e = s.draft_begin(anchor, pos, 3); !e.ok()) die("draft_begin", e.message);
    int32_t ids[kCap] = {};
    float conf[kCap] = {};
    int n = 0;
    if (const model::Result e = s.draft_end(ids, conf, 3, n, {}); !e.ok()) die("draft_end", e.message);
    if (n < 1) die("draft_end", "the drafter returned no tokens");
    ids_out.insert(ids_out.end(), ids, ids + n);
    for (int i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &conf[i], 4);
        conf_bits.push_back(bits);
    }
}

struct Setup {
    int cards = 1;
    int cut = 0;          // --diag-gpu-cut for a two-card split
    bool given = false;   // gpu-share set instead of a cut
    std::vector<double> shares;
    bool same = false;    // --diag-gpu-same
    bool mtp = true;      // the MTP block loaded (--spec 4) or off (--spec 0)
    bool int8 = false;
    int slots = 2;
    int prompt = 352;   // longer than chunk_from() so the prompt runs the chunked split prompt path
};

struct Out {
    std::vector<uint8_t> state;        // canonical running state after the prompt
    size_t running = 0;                // running_bytes()
    std::vector<int32_t> picks;        // every window's rows' greedy picks
    std::vector<uint64_t> logits;      // each window's last-row logits hash
    std::vector<int32_t> drafts;
    std::vector<uint32_t> draft_conf;
    std::vector<uint8_t> mid_state;    // canonical state at the saved checkpoint
    std::vector<int32_t> again;        // window after the checkpoint is restored
    std::vector<uint64_t> again_logits;
    std::vector<uint64_t> batch;       // two sessions in one batch window: row picks and logits hashes
};

model::GpuCards cards_of(const Setup& su, const std::vector<int>& devs, program::GpuMode mode) {
    model::GpuCards c;
    c.mode = mode;
    for (int i = 0; i < su.cards; ++i) {
        model::GpuCards::Card k;
        k.device = devs[(size_t) i];
        k.index = devs[(size_t) i];
        k.label = "GPU " + std::to_string(devs[(size_t) i]);
        c.cards.push_back(k);
    }
    if (mode == program::GpuMode::Split) {
        if (su.same) c.diag_same = true;
        if (su.cut > 0) c.diag_cut = su.cut;
        if (su.given) {
            c.given = su.shares;
            if ((int) c.given.size() != su.cards) die("cards", "shares do not match the cards");
        }
    }
    return c;
}

Out run(const model::ModelAdapter& a, const std::string& pack, const Setup& su, const std::vector<int>& devs) {
    cudaSetDevice(devs[0]);
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = su.slots;
    req.draft = su.mtp;
    req.spec = su.mtp ? 4 : 0;
    if (su.int8) req.kv = "int8";
    if (su.cards > 1) req.gpus = cards_of(su, devs, program::GpuMode::Split);
    model::Started started;
    if (const model::Result e = a.start(req, started); !e.ok()) die("start", e.message);
    if ((int) started.sessions.size() < su.slots) die("start", "fewer sessions than asked");
    std::unique_ptr<model::ModelSession>& s = started.sessions[0];
    std::unique_ptr<model::ModelSession>& s2 = started.sessions[1];
    if (const model::Result e = s->prepare(); !e.ok()) die("prepare", e.message);
    if (const model::Result e = s2->prepare(); !e.ok()) die("prepare", e.message);
    const int V = (int) started.model->desc().n_vocab;
    std::vector<int32_t> prompt = make_prompt(su.prompt);
    const int n = su.prompt - 1;
    for (model::ModelSession* ss : {s.get(), s2.get()}) {
        model::PrefillRequest p;
        p.tokens = prompt.data();
        p.n_tokens = n;
        p.total_tokens = n;
        if (const model::Result e = ss->prefill_chunk(p); !e.ok()) die("prefill", e.message);
    }
    Out o;
    o.state = canonical_state(*s, n);
    o.running = s->running_bytes();
    if (su.mtp) capture_drafts(*s, prompt.back(), n, o.drafts, o.draft_conf);
    int32_t tok = prompt.back();
    int64_t pos = n;
    for (int i = 0; i < 3; ++i) tok = window(*s, &tok, 1, pos++, V, o.picks, o.logits);
    if (su.mtp) capture_drafts(*s, tok, pos, o.drafts, o.draft_conf);
    // Multi-row windows with partial and whole keeps (the rows a drafted verification keeps).
    const int widths[] = {4, 3, 2, 4, 1, 4};
    const int keeps[] = {2, 3, 1, 4, 1, 3};
    uint32_t x = 777;
    Saved mid;
    int64_t mid_pos = 0;
    int32_t mid_tok = 0;
    for (size_t wi = 0; wi < sizeof widths / sizeof *widths; ++wi) {
        const int T = widths[wi];
        std::vector<int32_t> ft((size_t) T);
        ft[0] = tok;
        for (int i = 1; i < T; ++i) {
            x = x * 1664525u + 1013904223u;
            ft[(size_t) i] = 1000 + (int32_t) ((x >> 8) % 256);
        }
        const int32_t last_pick = window(*s, ft.data(), T, pos, V, o.picks, o.logits);
        const int keep = std::min(keeps[wi], T);
        pos += keep;
        tok = keep < T ? ft[(size_t) keep] : last_pick;
        if (wi == 0) {
            mid = save_state(*s, pos);
            o.mid_state = canonical(mid);
            mid_pos = pos;
            mid_tok = tok;
        }
    }
    restore_state(*s, mid_pos, mid);
    std::vector<int32_t> again_picks;
    std::vector<uint64_t> again_logits;
    const int32_t again_pick = window(*s, &mid_tok, 1, mid_pos, V, again_picks, again_logits);
    o.again = again_picks;
    o.again_logits = again_logits;
    // Two sessions in one batch window: session 0 restored one step on, session 1 right after its prompt.
    {
        std::vector<int32_t> t0 = {again_pick}, t1 = {prompt.back()};
        for (int i = 0; i < 3; ++i) {
            x = x * 1664525u + 1013904223u;
            t0.push_back(1000 + (int32_t) ((x >> 8) % 256));
        }
        x = x * 1664525u + 1013904223u;
        t1.push_back(1000 + (int32_t) ((x >> 8) % 256));
        std::vector<int32_t> rows0(t0.size(), -1), rows1(t1.size(), -1);
        std::vector<float> l0((size_t) V, 0.f), l1((size_t) V, 0.f);
        model::DecodeRequest r[2];
        r[0].tokens = t0.data();
        r[0].n_tokens = (int) t0.size();
        r[0].pos = mid_pos + 1;
        r[0].row_tokens = rows0.data();
        r[0].logits = l0.data();
        r[1].tokens = t1.data();
        r[1].n_tokens = (int) t1.size();
        r[1].pos = n;
        r[1].row_tokens = rows1.data();
        r[1].logits = l1.data();
        model::ModelSession* peers[2] = {s.get(), s2.get()};
        if (const model::Result e = s->decode_batch(peers, r, 2); !e.ok()) die("decode_batch", e.message);
        o.batch = {fnv(rows0.data(), rows0.size() * 4), fnv(rows1.data(), rows1.size() * 4),
                   fnv(l0.data(), (size_t) V * 4),        fnv(l1.data(), (size_t) V * 4)};
    }
    return o;
}

void compare(const Out& ref, const Out& got, const std::string& tag) {
    check(ref.running == got.running, "running_bytes matches (" + tag + ")");
    check(ref.state == got.state, "the running state after the prompt matches bit for bit (" + tag + ")");
    check(ref.picks == got.picks && ref.logits == got.logits,
          "greedy picks and logits match across one-row and multi-row windows (" + tag + ")");
    check(ref.drafts == got.drafts && ref.draft_conf == got.draft_conf,
          "the MTP drafter's picks and probabilities match (" + tag + ")");
    check(ref.mid_state == got.mid_state, "the checkpoint's running state matches (" + tag + ")");
    check(ref.again == got.again && ref.again_logits == got.again_logits,
          "the window after the checkpoint is restored matches (" + tag + ")");
    check(ref.batch == got.batch, "two sessions in one batch window match (" + tag + ")");
}

std::vector<uint8_t> make_bmp(int w, int h) {
    const size_t row = ((size_t) w * 3 + 3) & ~(size_t) 3;
    const size_t bytes = 54 + row * (size_t) h;
    std::vector<uint8_t> b(bytes, 0);
    auto put16 = [&](size_t at, uint16_t v) { b[at] = (uint8_t) v; b[at + 1] = (uint8_t) (v >> 8); };
    auto put32 = [&](size_t at, uint32_t v) {
        for (int i = 0; i < 4; ++i) b[at + (size_t) i] = (uint8_t) (v >> (8 * i));
    };
    b[0] = 'B';
    b[1] = 'M';
    put32(2, (uint32_t) bytes);
    put32(10, 54);
    put32(14, 40);
    put32(18, (uint32_t) w);
    put32(22, (uint32_t) h);
    put16(26, 1);
    put16(28, 24);
    put32(34, (uint32_t) (row * (size_t) h));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = b.data() + 54 + (size_t) y * row + (size_t) x * 3;
            p[0] = (uint8_t) ((x * 7 + y * 3) % 256);
            p[1] = (uint8_t) ((x * x + 5 * y) % 256);
            p[2] = (uint8_t) (((x ^ y) * 11) % 256);
        }
    return b;
}

struct VisionOut {
    int rows = 0;
    uint64_t rows_hash = 0;
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
};

VisionOut vision_run(const model::ModelAdapter& a, const std::string& pack, const Setup& su, const std::vector<int>& devs) {
    cudaSetDevice(devs[0]);
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    req.draft = su.mtp;
    req.spec = su.mtp ? 4 : 0;
    req.vision = true;
    if (su.cards > 1) req.gpus = cards_of(su, devs, program::GpuMode::Split);
    model::Started started;
    if (const model::Result e = a.start(req, started); !e.ok()) die("vision start", e.message);
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (const model::Result e = s->prepare(); !e.ok()) die("vision prepare", e.message);
    const int V = (int) started.model->desc().n_vocab;
    std::vector<int32_t> text(8);
    for (size_t i = 0; i < text.size(); ++i) text[i] = 1000 + (int32_t) ((i * 37) % 256);
    model::PrefillRequest p;
    p.tokens = text.data();
    p.n_tokens = (int) text.size();
    p.total_tokens = p.n_tokens;
    if (const model::Result e = s->prefill_chunk(p); !e.ok()) die("vision prefill", e.message);
    const std::vector<uint8_t> bmp = make_bmp(28, 28);
    std::vector<float> rows;
    int n_rows = 0;
    model::ImageGrid grid;
    if (const model::Result e = s->encode_image(bmp.data(), bmp.size(), rows, n_rows, grid); !e.ok())
        die("encode_image", e.message);
    if (const model::Result e = s->prefill_embeddings(rows.data(), n_rows, p.n_tokens, grid); !e.ok())
        die("prefill_embeddings", e.message);
    s->images_done();
    VisionOut o;
    o.rows = n_rows;
    o.rows_hash = fnv(rows.data(), rows.size() * sizeof(float));
    int32_t tok = 1000;
    for (int i = 0; i < 4; ++i) tok = window(*s, &tok, 1, p.n_tokens + n_rows + i, V, o.picks, o.logits);
    return o;
}

void try_peer(const model::ModelAdapter& a, const std::string& pack, const std::vector<int>& devs) {
    if (devs.size() < 2) return;
    cudaSetDevice(devs[0]);
    Setup su;
    su.cards = 2;
    su.slots = 1;
    su.prompt = 32;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    req.draft = true;
    req.spec = 4;
    req.gpus = cards_of(su, devs, program::GpuMode::Peer);
    model::Started started;
    const model::Result e = a.start(req, started);
    if (!e.ok()) {
        std::printf("skip peer mode: the tiny pack's start was refused (%s)\n", e.message.c_str());
        return;
    }
    check(true, "peer mode still starts on the tiny pack");
    std::unique_ptr<model::ModelSession>& s = started.sessions.front();
    if (!s->prepare().ok()) {
        check(false, "peer mode session prepares");
        return;
    }
    const int V = (int) started.model->desc().n_vocab;
    const std::vector<int32_t> prompt = make_prompt(su.prompt);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = su.prompt - 1;
    p.total_tokens = p.n_tokens;
    if (const model::Result r = s->prefill_chunk(p); !r.ok()) die("peer prefill", r.message);
    std::vector<int32_t> picks;
    std::vector<uint64_t> logits;
    int32_t tok = prompt.back();
    int64_t pos = su.prompt - 1;
    for (int i = 0; i < 2; ++i) tok = window(*s, &tok, 1, pos++, V, picks, logits);
    check(tok >= 0 && tok < V, "peer mode decodes a token in the vocabulary");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string pack = resolve_pack(argc, argv);
    const std::vector<int> devs = sm120_devices();
    if (pack.empty() || devs.size() < 2) {
        std::printf("skip: no Mistral 5 tiny pack (argument, BASALT_MISTRAL5_PACK or tools/convert/mistral5_tiny_pack.py) "
                    "or fewer than two sm_120 GPUs\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::mistral5::make_adapter();
    Setup ref_su;
    ref_su.mtp = true;
    const Out ref = run(*a, pack, ref_su, devs);
    {
        Setup su = ref_su;
        su.cards = 2;
        su.cut = 2;
        compare(ref, run(*a, pack, su, devs), "2 cards, cut 2, MTP on");
    }
    {
        Setup su = ref_su;
        su.cards = 2;
        su.cut = 1;
        compare(ref, run(*a, pack, su, devs), "2 cards, cut 1, MTP on");
    }
    {
        Setup su = ref_su;
        su.cards = 2;
        su.same = true;
        su.cut = 2;
        compare(ref, run(*a, pack, su, devs), "--diag-gpu-same, cut 2, MTP on");
    }
    {
        // The tiny pack's fixed bytes dominate its layers, so the shares are set to land the cut on block 2.
        Setup su = ref_su;
        su.cards = 2;
        su.given = true;
        su.shares = {0.505643004832, 0.494356995168};
        compare(ref, run(*a, pack, su, devs), "2 cards from gpu-share, MTP on");
    }
    if (devs.size() >= 3) {
        // The tiny pack's fixed bytes dominate its layers, so the shares are set to land the cuts on blocks 1 and 2.
        Setup su = ref_su;
        su.cards = 3;
        su.given = true;
        su.shares = {0.337164809103, 0.331447361487, 0.331387829410};
        compare(ref, run(*a, pack, su, devs), "3 cards from shares, MTP on");
    } else {
        std::printf("skip: three-card split needs three sm_120 GPUs with room for the tiny model (%d available)\n",
                    (int) devs.size());
    }
    {
        Setup plain = ref_su;
        plain.mtp = false;
        const Out ref_plain = run(*a, pack, plain, devs);
        Setup su = plain;
        su.cards = 2;
        su.cut = 2;
        compare(ref_plain, run(*a, pack, su, devs), "2 cards, cut 2, MTP off");
    }
    {
        Setup su = ref_su;
        const VisionOut refv = vision_run(*a, pack, su, devs);
        Setup sv = su;
        sv.cards = 2;
        sv.cut = 2;
        const VisionOut gotv = vision_run(*a, pack, sv, devs);
        check(refv.rows == gotv.rows && refv.rows_hash == gotv.rows_hash,
              "the vision encoder's rows match (" + std::to_string(refv.rows) + " rows)");
        check(refv.picks == gotv.picks && refv.logits == gotv.logits,
              "a picture and the windows after it match on 2 cards");
    }
    try_peer(*a, pack, devs);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
