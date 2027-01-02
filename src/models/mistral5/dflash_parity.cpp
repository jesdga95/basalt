// src/models/mistral5/dflash_parity.cpp - the block drafter (dflash.hpp) on a case of tools/dflash2_reference.py: a pack's
// `dflash2` section over a random target (the case's embedding rows and MXFP8 head), the case's tap rows committed in the
// pieces they come in and its blocks drafted. Writes every block's drafts and chances, which tests/models/mistral5/
// dflash_parity_test.py holds against the reference's.
//     mistral5_dflash_parity PACK.basalt CASE.bin OUT.bin
// The pack needs its `meta` (meta.dflash2; of gguf_kv the target's mistral5.embedding_length, vocab_size and layer_pattern)
// and the section, nothing else. A case: int32 magic, version, E, readouts, target rows, steps; the embedding BF16 [rows][E];
// the head MXFP8 [rows][E] (row r is token r); per step int32 kind (1 commit, 2 draft), n, anchor, 0 and int64 pos, a
// commit's taps BF16 [n][readouts][E] after it. OUT: int32 magic, then per draft int32 n, int32 ids[n], float chances[n].
#include "models/mistral5/dflash.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

constexpr int32_t kMagic = 0x43324644, kVersion = 1, kCommit = 1, kDraft = 2;

struct Step {
    int32_t kind, n, anchor, pad;
    int64_t pos;
};
static_assert(sizeof(Step) == 24);

struct Case {
    std::vector<uint8_t> raw;
    int32_t E = 0, readouts = 0, rows = 0, steps = 0;
    size_t emb = 0, head = 0, first = 0;   ///< where the embedding, the head and the first step lie in raw
};

struct Target {
    uint16_t* emb = nullptr;
    uint8_t* head = nullptr;
    int32_t* map = nullptr;
    Mx8 mx;
};

bool dev(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool read_case(const std::string& path, Case& c, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    c.raw.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    int32_t h[6] = {};
    if (c.raw.size() >= sizeof(h)) std::memcpy(h, c.raw.data(), sizeof(h));
    if (h[0] != kMagic || h[1] != kVersion || h[2] < 128 || h[2] % 128 || h[3] < 1 || h[4] < 1 || h[5] < 0) {
        err = path + ": not a drafter case";
        return false;
    }
    c.E = h[2], c.readouts = h[3], c.rows = h[4], c.steps = h[5];
    c.emb = sizeof(h);
    c.head = c.emb + (size_t) c.rows * c.E * 2;
    c.first = c.head + mx8_bytes(c.rows, c.E);
    if (c.first > c.raw.size()) err = path + ": shorter than its target";
    return c.first <= c.raw.size();
}

/// What Dflash::parse and load read of the target, from the pack's own meta.
bool target_geometry(const basalt::core::Json& meta, Geometry& g, std::string& err) {
    const basalt::core::Json* kv = meta.get("gguf_kv");
    const basalt::core::Json* e = kv ? kv->get("mistral5.embedding_length") : nullptr;
    const basalt::core::Json* v = kv ? kv->get("mistral5.vocab_size") : nullptr;
    const basalt::core::Json* p = kv ? kv->get("mistral5.layer_pattern") : nullptr;
    if (!e || !v || !p || !e->is_number() || !v->is_number() || !p->is_string()) {
        err = "meta.gguf_kv lacks the target's width, vocabulary or layer pattern";
        return false;
    }
    g.n_embd = (int) e->num();
    g.n_vocab = (int) v->num();
    g.pattern = p->s;
    return parse_pattern(g.pattern, g.blocks, g.n_moe, err);
}

/// The case's target on the card: the embedding of every token (the case's rows, zeros after them) and its head, with the
/// rows' tokens when the head is not the whole vocabulary's.
bool upload_target(const Case& c, const Geometry& g, Target& t, std::string& err) {
    const size_t emb_bytes = (size_t) g.n_vocab * g.n_embd * 2, case_bytes = (size_t) c.rows * c.E * 2;
    const size_t head_bytes = mx8_bytes(c.rows, c.E), map_bytes = (size_t) c.rows * sizeof(int32_t);
    if (!dev(cudaMalloc(&t.emb, emb_bytes), "the embedding", err) || !dev(cudaMemset(t.emb, 0, emb_bytes), "the embedding", err) ||
        !dev(cudaMemcpy(t.emb, c.raw.data() + c.emb, case_bytes, cudaMemcpyHostToDevice), "the embedding", err) ||
        !dev(cudaMalloc(&t.head, head_bytes), "the head", err) ||
        !dev(cudaMemcpy(t.head, c.raw.data() + c.head, head_bytes, cudaMemcpyHostToDevice), "the head", err))
        return false;
    t.mx = Mx8{t.head, c.rows, c.E, false};
    if (c.rows == g.n_vocab) return true;
    std::vector<int32_t> ids((size_t) c.rows);
    std::iota(ids.begin(), ids.end(), 0);
    return dev(cudaMalloc(&t.map, map_bytes), "the head's tokens", err) &&
           dev(cudaMemcpy(t.map, ids.data(), map_bytes, cudaMemcpyHostToDevice), "the head's tokens", err);
}

/// One piece of context, through the prompt's tap rows as a session hands them over.
bool commit(Dflash& df, DflashState& st, const Step& sp, const uint8_t* taps, cudaStream_t s, std::string& err) {
    if (sp.n < 1 || sp.n > df.prompt_rows()) {
        err = "a commit of " + std::to_string(sp.n) + " rows, the prompt's taps hold " + std::to_string(df.prompt_rows());
        return false;
    }
    const size_t bytes = (size_t) sp.n * (size_t) df.tap_ld() * 2;
    return dev(cudaMemcpyAsync(df.prompt_taps(), taps, bytes, cudaMemcpyHostToDevice, s), "the taps", err) &&
           df.commit(st, df.prompt_taps(), sp.n, sp.pos, s, err);
}

bool draft(Dflash& df, DflashState& st, const Step& sp, cudaStream_t s, std::ofstream& out, std::string& err) {
    if (!df.draft(st, sp.anchor, sp.pos, sp.n, s, err) || !dev(cudaStreamSynchronize(s), "the draft", err)) return false;
    std::vector<int32_t> ids((size_t) df.drafts());
    std::vector<float> conf((size_t) df.drafts());
    int n = 0;
    df.take(st, ids.data(), conf.data(), df.drafts(), n);
    const int32_t n32 = n;
    out.write((const char*) &n32, sizeof(n32));
    out.write((const char*) ids.data(), (std::streamsize) (n * sizeof(int32_t)));
    out.write((const char*) conf.data(), (std::streamsize) (n * sizeof(float)));
    std::printf("draft at %lld after %d: %d of %d\n", (long long) sp.pos, sp.anchor, n, sp.n);
    return true;
}

bool run_steps(Dflash& df, DflashState& st, const Case& c, cudaStream_t s, std::ofstream& out, std::string& err) {
    size_t at = c.first;
    for (int i = 0; i < c.steps; ++i) {
        Step sp{};
        if (at + sizeof(sp) <= c.raw.size()) std::memcpy(&sp, c.raw.data() + at, sizeof(sp));
        at += sizeof(sp);
        const size_t taps = sp.kind == kCommit ? (size_t) sp.n * (size_t) df.tap_ld() * 2 : 0;
        if ((sp.kind != kCommit && sp.kind != kDraft) || sp.n < 0 || at + taps > c.raw.size()) {
            err = "step " + std::to_string(i) + " of the case does not read";
            return false;
        }
        if (!(sp.kind == kCommit ? commit(df, st, sp, c.raw.data() + at, s, err) : draft(df, st, sp, s, out, err))) return false;
        at += taps;
    }
    return dev(cudaStreamSynchronize(s), "the steps", err);
}

bool run_case(const std::string& pack_path, const std::string& case_path, const std::string& out_path, std::string& err) {
    Pack pack;
    Case c;
    DflashGeometry d;
    if (!pack.file.open(pack_path, err, true) || !pack.file.load_meta(err) || !target_geometry(pack.file.meta(), pack.geo, err) ||
        !read_case(case_path, c, err) ||
        !Dflash::parse(pack.file.meta(), pack.geo, pack.file.range("dflash2").size(), d, err))
        return false;
    if (c.E != pack.geo.n_embd || c.readouts != (int) d.readouts.size() || c.rows > pack.geo.n_vocab || d.mask_id >= c.rows) {
        err = "the case is not this drafter's (its width, its taps or its target's rows)";
        return false;
    }
    Dflash df;
    Target t;
    DflashState st;
    cudaStream_t s = nullptr;
    if (!df.load(pack, err) || !upload_target(c, pack.geo, t, err)) return false;
    const DflashTarget target{t.emb, &t.mx, t.map, pack.geo.n_vocab};
    if (!df.init(target, pack.geo, d.block, 1, err) || !df.open(st, err) || !dev(cudaStreamCreate(&s), "a stream", err)) return false;
    st.reset(0);
    std::ofstream out(out_path, std::ios::binary);
    out.write((const char*) &kMagic, sizeof(kMagic));
    if (!run_steps(df, st, c, s, out, err)) return false;
    out.close();
    if (!out) err = out_path + ": cannot be written";
    return (bool) out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::printf("usage: mistral5_dflash_parity PACK.basalt CASE.bin OUT.bin\n");
        return 2;
    }
    std::string err;
    if (!run_case(argv[1], argv[2], argv[3], err)) {
        std::printf("dflash parity: %s\n", err.c_str());
        return 1;
    }
    std::printf("dflash parity: done\n");
    return 0;
}
