// src/models/inkling2/dflash2.cpp - Inkling 2's embedded DFlash 2 block-diffusion drafter (see dflash2.hpp).
#include "models/inkling2/dflash2.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/models/inkling2/dflash2_kernels.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;
namespace bp = basalt::prefill;

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;
constexpr int kE = kWidth;
constexpr int kSlice = 8;
constexpr int kSoloCommitMax = 16;
constexpr int kRingExtra = 64;
constexpr int kFp4Mats = 7;   // q, k, v, o, gate, up, down

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

int64_t ring_cells(const Dflash2Geometry& d) { return (int64_t) d.window + kRingExtra; }

void ws_need(const Dflash2Geometry& d, size_t& partial, size_t& tickets) {
    namespace wg = bk::wgemm;
    partial = tickets = 0;
    const auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    need(wg::Format::Q8, kDf2Targets * kE, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kDf2KV, kDf2KV}, wg::Epilogue::Store);
    need(wg::Format::Q8, kE, {kDf2Dyn}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {kDf2Q, kDf2KV, kDf2KV}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kDf2Q, {kE}, wg::Epilogue::Store);
    need(wg::Format::Nvfp4, kE, {d.n_ff, d.n_ff}, wg::Epilogue::SwiGLU);
    need(wg::Format::Nvfp4, d.n_ff, {kE}, wg::Epilogue::Store);
    need(wg::Format::Bf16, kE, {kDf2Rank}, wg::Epilogue::Store);
}

void window_range(const Dflash2Geometry& d, int64_t pos, int64_t lo, int64_t& win, bool& block_win) {
    if (lo <= 0 || pos - lo >= (int64_t) d.window - 1) {
        win = d.window;
        block_win = false;
    } else {
        win = std::max<int64_t>(1, pos - lo + 1);
        block_win = true;
    }
}

}  // namespace

// ---- weights ----------------------------------------------------------------------------------------------------------

Dflash2Weights::~Dflash2Weights() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : host_allocs_) cudaFreeHost(p);
}

void* Dflash2Weights::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

namespace {

// The drafter's token shortlist: --draft-vocab FILE, else the engine's data/draft-vocab/inkling2-dflash2.txt when it ships
// one; "none" or no file scores the whole vocabulary. A file holds token ids most used first (whitespace-separated; `#`
// lines are comments, `# n_vocab=N` names the vocabulary it was made for). The ids are dealt over top16's chunks in turn,
// so each chunk holds an equal share of the most used tokens. `ids` gets them in column order, empty for none.
model::Result read_draft_vocab(int n_vocab, std::vector<int32_t>& ids) {
    ids.clear();
    std::string path = dflash2_vocab_file();
    const bool given = !path.empty();
    if (path == "none") return {};
    if (!given) path = basalt::platform::install_root() + "/data/draft-vocab/inkling2-dflash2.txt";
    auto fail = [&](const std::string& e) {
        return model::Result{model::Status::Error, "inkling2: dflash2 drafter: --draft-vocab " + path + ": " + e};
    };
    FILE* f = basalt::platform::open_file_utf8(path, "rb");
    if (!f) return given ? fail("cannot open") : model::Result{};
    std::string text;
    char buf[1 << 16];
    for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, got);
    const bool read_ok = std::ferror(f) == 0;
    std::fclose(f);
    if (!read_ok) return fail("read error");
    // a word is a token id when it is a whole decimal span: digits only, at most 9 of them
    auto decimal = [](const std::string& w, long& v) {
        if (w.empty() || w.size() > 9) return false;
        v = 0;
        for (const char ch : w) {
            if (ch < '0' || ch > '9') return false;
            v = v * 10 + (ch - '0');
        }
        return true;
    };
    std::vector<std::string> lines;
    for (size_t at = 0; at < text.size();) {
        const size_t eol = std::min(text.find('\n', at), text.size());
        lines.push_back(text.substr(at, eol - at));
        at = eol + 1;
    }
    long made_for = -1;   // the vocabulary the list names (# n_vocab=N), read before any id is judged against this pack
    for (const std::string& line : lines) {
        if (line.empty() || line[0] != '#') continue;
        const size_t p = line.find("n_vocab=");
        if (p == std::string::npos) continue;
        size_t q = p + 8;
        while (q < line.size() && line[q] >= '0' && line[q] <= '9') ++q;
        long v = -1;
        if (!decimal(line.substr(p + 8, q - p - 8), v) || (made_for >= 0 && v != made_for))
            return fail("its n_vocab header is not one whole number");
        made_for = v;
    }
    if (made_for >= 0 && made_for != n_vocab) {
        if (!given) {   // the shipped list is for another vocabulary: this pack drafts over the whole one
            basalt::log::info("basalt inkling2", "drafter head: whole vocabulary (%s is for %ld tokens, the pack has %d)",
                              path.c_str(), made_for, n_vocab);
            return {};
        }
        return fail("made for a vocabulary of " + std::to_string(made_for) + " tokens, this pack has " + std::to_string(n_vocab));
    }
    std::vector<int32_t> rank;
    std::vector<char> seen((size_t) n_vocab, 0);
    for (const std::string& line : lines) {
        if (!line.empty() && line[0] == '#') continue;
        for (size_t i = 0; i < line.size();) {
            if (std::isspace((unsigned char) line[i])) {
                ++i;
                continue;
            }
            size_t j = i;
            while (j < line.size() && !std::isspace((unsigned char) line[j])) ++j;
            const std::string word = line.substr(i, j - i);
            i = j;
            long id = -1;
            if (!decimal(word, id)) return fail("'" + word + "' is not a token id");
            if (id >= n_vocab || seen[(size_t) id]) return fail("token " + word + " is out of range or repeated");
            seen[(size_t) id] = 1;
            rank.push_back((int32_t) id);
        }
    }
    if (rank.size() < (size_t) kDf2Rescore) return fail("fewer than " + std::to_string(kDf2Rescore) + " tokens");
    const int K = (int) rank.size(), chunks = (K + kDf2TopChunk - 1) / kDf2TopChunk;
    const auto cap = [&](int k) { return k + 1 < chunks ? kDf2TopChunk : K - kDf2TopChunk * (chunks - 1); };
    std::vector<int> fill((size_t) chunks, 0);
    ids.assign((size_t) K, 0);
    int c = 0;
    for (int i = 0; i < K; ++i) {
        while (fill[(size_t) c] >= cap(c)) c = (c + 1) % chunks;
        ids[(size_t) c * kDf2TopChunk + (size_t) fill[(size_t) c]++] = rank[(size_t) i];
        c = (c + 1) % chunks;
    }
    basalt::log::info("basalt inkling2", "drafter head: %d of %d tokens (%s)", K, n_vocab, path.c_str());
    return {};
}

}  // namespace

std::string& dflash2_vocab_file() {
    static std::string path;
    return path;
}

model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dflash2Weights>& out) {
    out.reset();
    const Dflash2Geometry& d = pack.dflash2;
    if (!d.present) return {};
    const Geometry& g = pack.geo;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: dflash2 drafter: " + e}; };

    if (d.n_layers < 1 || d.n_layers > kDf2MaxLayers || d.block != kDf2Block || d.n_head != kDf2Heads ||
        d.n_head_kv != kDf2KvHeads || d.head_dim != kDf2HeadDim || d.conv_kernel != 2 || d.conv_group != kDf2ConvGroup ||
        d.selector_rank != kDf2Rank || d.selector_top_k != kDf2TopK || d.n_ff <= 0 || d.n_ff % 256 || d.window <= 0 ||
        d.mask_id < 0 || d.mask_id >= g.n_vocab || (int) d.targets.size() != kDf2Targets || g.n_embd != kE) {
        return fail("a DFlash 2 layout this engine does not run (width 2304, 1..8 layers of 32 query and 8 KV heads of 128, "
                    "block 8, 2-tap group-16 convs, rank-256 top-16 selector, 4 target features)");
    }
    for (int k = 0; k + 1 < kDf2Targets; ++k)
        if (d.targets[(size_t) k] < 0 || d.targets[(size_t) k] >= (int) g.visits.size() ||
            (k > 0 && d.targets[(size_t) k] <= d.targets[(size_t) k - 1]))
            return fail("its target visits are not in order within the target's visits");
    if (d.targets.back() != (int) g.visits.size())
        return fail("its last target is not the target's final normed state");

    auto w = std::make_unique<Dflash2Weights>();
    w->geo = d;
    w->n_vocab = g.n_vocab;
    w->target_eps = g.rms_eps;
    bool ok = true;
    std::string err;

    auto load = [&](const std::string& name, int type, uint64_t want_bytes) -> void* {
        if (!ok) return nullptr;
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != want_bytes) {
            err = name + (t ? " has another type or size" : " is missing");
            ok = false;
            return nullptr;
        }
        void* p = w->dev(want_bytes, ok);
        if (!ok) {
            err = "out of device memory for " + name;
            return nullptr;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = device;
        it.conv = core::Conv::Copy;
        reads.add(it);
        return p;
    };
    auto f32 = [&](const std::string& name, uint64_t n) { return (float*) load(name, kTypeF32, n * 4); };
    auto bf16 = [&](const std::string& name, uint64_t n) { return (uint16_t*) load(name, kTypeBF16, n * 2); };
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t n_in) {
        return load(name, kTypeQ8_0, q8_bytes(rows, n_in));
    };

    w->fc_q8 = q8("dflash2.fc.weight", kE, (uint64_t) kDf2Targets * kE);
    w->fc_p = w->dev(q8_bytes(kE, (uint64_t) kDf2Targets * kE), ok);
    w->hidden_norm = f32("dflash2.hidden_norm.weight", kE);
    w->norm = f32("dflash2.norm.weight", kE);
    w->sel_h = bf16("dflash2.selector.hidden.weight", (uint64_t) kDf2Rank * kE);
    w->mask = (float*) w->dev((size_t) kE * 4, ok);

    w->layer.assign((size_t) d.n_layers, Dflash2Layer{});
    for (int l = 0; l < d.n_layers; ++l) {
        Dflash2Layer& L = w->layer[(size_t) l];
        const std::string b = "dflash2.blk." + std::to_string(l) + ".";
        L.wq = q8(b + "attn_q.weight", kDf2Q, kE);
        L.wk_q8 = q8(b + "attn_k.weight", kDf2KV, kE);
        L.wv_q8 = q8(b + "attn_v.weight", kDf2KV, kE);
        L.wk = w->dev(bk::nvfp4p::bytes(kDf2KV, kE), ok);
        L.wv = w->dev(bk::nvfp4p::bytes(kDf2KV, kE), ok);
        L.wo = q8(b + "attn_output.weight", kE, kDf2Q);
        L.gate = q8(b + "ffn_gate.weight", (uint64_t) d.n_ff, kE);
        L.up = q8(b + "ffn_up.weight", (uint64_t) d.n_ff, kE);
        L.down = q8(b + "ffn_down.weight", kE, (uint64_t) d.n_ff);
        L.conv_a = q8(b + "attn_conv.weight", kDf2Dyn, kE);
        L.conv_f = q8(b + "ffn_conv.weight", kDf2Dyn, kE);
        L.base_a = f32(b + "attn_conv.base", 4 * kE);
        L.base_f = f32(b + "ffn_conv.base", 4 * kE);
        L.attn_norm = f32(b + "attn_norm.weight", kE);
        L.post_norm = f32(b + "post_attention_norm.weight", kE);
        L.q_norm = f32(b + "attn_q_norm.weight", kDf2HeadDim);
        L.k_norm = f32(b + "attn_k_norm.weight", kDf2HeadDim);
        L.fp4_scale = (float*) w->dev(kFp4Mats * 4, ok);
    }

    if (model::Result r = read_draft_vocab(g.n_vocab, w->head_ids); !r.ok()) return r;
    w->head_cols = w->head_ids.empty() ? g.n_vocab : (int) w->head_ids.size();
    w->head_rows = ((int64_t) w->head_cols + 127) / 128 * 128;
    w->head_fp4 = w->dev(bk::nvfp4p::bytes(w->head_rows, kE), ok);
    w->head_fp4_scale = (float*) w->dev(4, ok);
    if (!w->head_ids.empty()) w->head_map = (int32_t*) w->dev(w->head_ids.size() * 4, ok);
    if (w->head_ids.empty()) {
        w->pred = bf16("dflash2.selector.pred", (uint64_t) g.n_vocab * kDf2Rank);
        w->succ = bf16("dflash2.selector.succ", (uint64_t) g.n_vocab * kDf2Rank);
    } else {   // the card holds the shortlist's selector rows (gathered at finish); the whole tables load to mapped host memory
        auto host_table = [&](const std::string& name, uint16_t*& host, const uint16_t*& dev_view) {
            const uint64_t want = (uint64_t) g.n_vocab * kDf2Rank * 2;
            const TensorRef* t = pack.find(name);
            if (!ok) return;
            if (!t || t->type != kTypeBF16 || t->bytes != want) {
                err = name + (t ? " has another type or size" : " is missing");
                ok = false;
                return;
            }
            void* h = nullptr;
            if (cudaHostAlloc(&h, want, cudaHostAllocMapped) != cudaSuccess) {
                err = "out of pinned host memory for " + name;
                ok = false;
                return;
            }
            w->host_allocs_.push_back(h);
            void* view = nullptr;
            if (cudaHostGetDevicePointer(&view, h, 0) != cudaSuccess || !view) {
                err = "cannot map " + name + " for the card";
                ok = false;
                return;
            }
            host = static_cast<uint16_t*>(h);
            dev_view = static_cast<const uint16_t*>(view);
            core::LoadItem it;
            it.file = file;
            it.off = t->offset;
            it.bytes = t->bytes;
            it.host = static_cast<uint8_t*>(h);
            it.conv = core::Conv::Copy;
            reads.add(it);
        };
        host_table("dflash2.selector.pred", w->pred_host_, w->pred_all);
        host_table("dflash2.selector.succ", w->succ_host_, w->succ_all);
        w->pred = (uint16_t*) w->dev(w->head_ids.size() * kDf2Rank * 2, ok);
        w->succ = (uint16_t*) w->dev(w->head_ids.size() * kDf2Rank * 2, ok);
        w->col_of = (int32_t*) w->dev((size_t) g.n_vocab * 4, ok);
    }
    if (!ok) return fail(err.empty() ? "out of device memory" : err);

    basalt::log::info("basalt inkling2",
                      "drafter: DFlash 2, %d non-causal sliding-window layers (window %d) reading target visits %d, %d, %d, "
                      "%.2f GiB on the GPU (NVFP4 block/head/KV planes, Q8 convs & fc, rank-%d selector)",
                      d.n_layers, d.window, d.targets[0], d.targets[1], d.targets[2],
                      (double) w->bytes() / (double) (1ull << 30), d.selector_rank);
    out = std::move(w);
    return {};
}

model::Result Dflash2Weights::finish(const void* head_q8, const uint16_t* emb, const float* en, float teps, void* stream) {
    head = head_q8;
    embedding = emb;
    embed_norm = en;
    target_eps = teps;
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    try {
        dflash2_make_mask(emb, geo.mask_id, en, target_eps, mask, s);
        const uint64_t ff = (uint64_t) geo.n_ff;
        const size_t tmp_bytes = std::max<size_t>({q8_bytes(kE, (uint64_t) kDf2Targets * kE),
                                                   q8_bytes(ff, kE),
                                                   q8_bytes(kDf2Q, kE)});
        auto check = [](cudaError_t e, const char* what) {
            if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
        };
        struct Scratch {   // the conversions' scratch, freed once the stream has finished with it, however finish() ends
            void* p = nullptr;
            cudaStream_t st = nullptr;
            ~Scratch() {
                if (!p) return;
                (void) cudaStreamSynchronize(st);
                cudaFree(p);
            }
        } scratch{nullptr, s};
        check(cudaMalloc(&scratch.p, tmp_bytes), "out of device memory converting DFlash 2 planes");
        void* const tmp = scratch.p;

        // fc_p gets Q8 planes [2304][9216] for Tensor Core wgemm; fc_q8 becomes 4 [2304][2304] Q8_0 slices for prompt MMQ.
        bk::wgemm::q8_planes(fc_q8, kE, (int64_t) kDf2Targets * kE, fc_p, s);
        check(cudaMemcpyAsync(tmp, fc_q8, q8_bytes(kE, (uint64_t) kDf2Targets * kE), cudaMemcpyDeviceToDevice, s),
              "converting DFlash 2 planes");
        dflash2_split_fc_q8(tmp, fc_q8, s);

        {   // the head's planes from a copy padded with zero rows to whole tiles, in mapped host memory (read once); with a
            // shortlist, its rows gathered from a copy of the whole head
            struct Pinned {   // a pinned host buffer freed once the stream has finished with it, however finish() ends
                void* p = nullptr;
                cudaStream_t st = nullptr;
                ~Pinned() {
                    if (!p) return;
                    (void) cudaStreamSynchronize(st);
                    cudaFreeHost(p);
                }
            };
            const size_t rb = q8_bytes(1, kE);
            Pinned padded{nullptr, s};
            check(cudaHostAlloc(&padded.p, rb * (size_t) head_rows, cudaHostAllocMapped), "pinning the DFlash 2 head copy");
            std::memset(static_cast<uint8_t*>(padded.p) + rb * (size_t) head_cols, 0, rb * (size_t) (head_rows - head_cols));
            if (head_ids.empty()) {
                check(cudaMemcpyAsync(padded.p, head_q8, rb * (size_t) n_vocab, cudaMemcpyDeviceToHost, s),
                      "copying the DFlash 2 head");
            } else {
                Pinned whole{nullptr, s};
                check(cudaMallocHost(&whole.p, rb * (size_t) n_vocab), "pinning the DFlash 2 head for the shortlist");
                check(cudaMemcpyAsync(whole.p, head_q8, rb * (size_t) n_vocab, cudaMemcpyDeviceToHost, s),
                      "copying the DFlash 2 head");
                check(cudaStreamSynchronize(s), "copying the DFlash 2 head");
                for (size_t c = 0; c < head_ids.size(); ++c)
                    std::memcpy(static_cast<uint8_t*>(padded.p) + c * rb,
                                static_cast<const uint8_t*>(whole.p) + (size_t) head_ids[c] * rb, rb);
                check(cudaMemcpy(head_map, head_ids.data(), head_ids.size() * 4, cudaMemcpyHostToDevice),
                      "copying the DFlash 2 head map");
                // the selector's shortlisted rows from the whole tables in host memory, and each token's row (-1: host)
                const size_t sb = (size_t) kDf2Rank * 2;
                std::vector<uint16_t> rows(head_ids.size() * kDf2Rank);
                std::vector<int32_t> col((size_t) n_vocab, -1);
                for (size_t c = 0; c < head_ids.size(); ++c) col[(size_t) head_ids[c]] = (int32_t) c;
                for (const auto& [dst, src] : {std::pair<uint16_t*, const uint16_t*>{pred, pred_host_}, {succ, succ_host_}}) {
                    for (size_t c = 0; c < head_ids.size(); ++c)
                        std::memcpy(&rows[c * kDf2Rank], src + (size_t) head_ids[c] * kDf2Rank, sb);
                    check(cudaMemcpy(dst, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice),
                          "copying the DFlash 2 selector shortlist");
                }
                check(cudaMemcpy(col_of, col.data(), col.size() * 4, cudaMemcpyHostToDevice), "copying the DFlash 2 selector map");
            }
            void* dpad = nullptr;
            check(cudaHostGetDevicePointer(&dpad, padded.p, 0), "mapping the DFlash 2 head copy");
            bk::nvfp4p::from_q8(dpad, head_rows, kE, head_fp4, head_fp4_scale, s);
            check(cudaStreamSynchronize(s), "converting the DFlash 2 head");
        }

        for (Dflash2Layer& L : layer) {
            bk::nvfp4p::from_q8(L.wk_q8, kDf2KV, kE, L.wk, L.fp4_scale + 1, s);
            bk::nvfp4p::from_q8(L.wv_q8, kDf2KV, kE, L.wv, L.fp4_scale + 2, s);

            check(cudaMemcpyAsync(tmp, L.conv_a, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
            bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_a, s);
            check(cudaMemcpyAsync(tmp, L.conv_f, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
            bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_f, s);

            const struct {
                void* w;
                uint64_t rows, K;
                int sc_idx;
            } fp4[5] = {{L.wq, kDf2Q, kE, 0}, {L.wo, kE, kDf2Q, 3}, {L.gate, ff, kE, 4}, {L.up, ff, kE, 5}, {L.down, kE, ff, 6}};
            for (const auto& m : fp4) {
                check(cudaMemcpyAsync(tmp, m.w, q8_bytes(m.rows, m.K), cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
                bk::nvfp4p::from_q8(tmp, (int64_t) m.rows, (int64_t) m.K, m.w, L.fp4_scale + m.sc_idx, s);
            }
        }
        check(cudaStreamSynchronize(s), "converting DFlash 2 planes");
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }
    finished_ = true;
    return {};
}

uint64_t dflash2_session_bytes(const Pack& pack) { return pack.dflash2.present ? 4096 : 0; }

uint64_t dflash2_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran) {
    const Dflash2Geometry& d = pack.dflash2;
    if (!d.present) return 0;
    const uint64_t b = (uint64_t) std::min<int64_t>(ring_cells(d), positions + kDf2Block) * kDf2KV * 2;
    return (uint64_t) d.n_layers * 2ull * ((b + gran - 1) / gran * gran);
}

const Dflash2Weights::SharedScratch* Dflash2Weights::ensure_shared_scratch(std::string& err) const {
    auto* self = const_cast<Dflash2Weights*>(this);
    SharedScratch& s = self->shared_scr_;
    if (s.x != nullptr) return &s;
    const int64_t cells = ring_cells(geo);
    const size_t E = kE, ff = (size_t) geo.n_ff, R = kDf2Block, D = kDf2Drafts;
    const size_t CR_solo = std::max<size_t>(R, kSoloCommitMax);
    bool ok = true;
    auto alloc_z = [&](size_t bytes) -> void* {
        void* p = self->dev(bytes, ok);
        if (p) cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        return p;
    };
    auto f = [&](size_t n) { return (float*) alloc_z(n * 4); };

    s.att_cells = cells;
    s.tap_bf16 = alloc_z(bk::wgemm::act_bytes((int64_t) kDf2Targets * kE));
    s.c_raw = f(CR_solo * E);
    s.kb = f(CR_solo * kDf2KV);
    s.vb = f(CR_solo * kDf2KV);
    s.ring_bounds = (int32_t*) alloc_z(2 * 4);
    if (ok) {
        const int32_t rb[2] = {0, (int32_t) cells};
        if (basalt::core::device_copy(s.ring_bounds, rb, sizeof(rb), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }

    s.x = f(R * E);
    s.xn = f(R * E);
    s.z = f(R * E);
    s.dyn = f(R * kDf2Dyn);
    s.q = f(R * kDf2Q);
    s.qr = f(R * kDf2Q);
    s.attn = f(R * kDf2Q);
    s.act_a = alloc_z(bk::wgemm::act_bytes(kE));
    s.act_q = alloc_z(bk::wgemm::act_bytes(kDf2Q));
    s.act_h = alloc_z(bk::wgemm::act_bytes((int64_t) ff));
    {
        size_t pf = 0, tk = 0;
        ws_need(geo, pf, tk);
        s.ws.partial = f(std::max<size_t>(pf, 1));
        s.ws.tickets = (int32_t*) alloc_z(std::max<size_t>(tk, 1) * 4);
        s.ws.partial_floats = pf;
        s.ws.tickets_n = tk;
    }
    s.att_scr = f(bk::gqa_decode_scratch_floats(cells, kDf2Block, kDf2Heads, kDf2HeadDim));
    s.logits = f(D * (size_t) head_rows);
    s.g = f(D * kDf2Rank);
    s.tail_lse = f(D * 2);
    s.hq = alloc_z(bk::native_q8_1_bytes(kE, (int) D));
    s.top_scr = alloc_z(dflash2_top16_scratch_bytes((int) D, head_cols));
    s.cand = (int32_t*) alloc_z(D * 2 * kDf2TopK * 4);
    s.hd = f(D * E);   // the head's screen: the draft rows as NVFP4 against the NVFP4 head
    s.head_gs = f(D);
    s.head_act = alloc_z(bp::fp4_dense::act_bytes((int) D, kE));

    if (!ok) {
        err = "out of device memory for the shared DFlash 2 scratch";
        return nullptr;
    }
    return &s;
}

// ---- the session's hook -----------------------------------------------------------------------------------------------

Dflash2Hook::~Dflash2Hook() {
    for (cudaGraphExec_t g : g_stage_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_head_)
        if (g) cudaGraphExecDestroy(g);
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Dflash2Hook::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Dflash2Hook::init(const Dflash2Weights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, std::string& err) {
    if (!w) return true;
    const Dflash2Geometry& d = w->geo;
    if (!w->ensure_shared_scratch(err)) return false;
    bool ok = true;
    tap_rows_ = std::max(tap_rows, kSlice);
    context_ = context;
    tap_ = tap;
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDf2Targets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;

    // the rings: each reserves its whole range and backs it from the KV pool as the conversation grows (the session's
    // first grow takes a granule of each from the pool, and a trim keeps it)
    const int64_t cap = ring_cells(d);
    ring_ = cap;
    const size_t ring_b = (size_t) cap * kDf2KV * 2;
    cache_.assign((size_t) d.n_layers, Cache{});
    for (int l = 0; ok && l < d.n_layers; ++l) {
        Cache& c = cache_[(size_t) l];
        c.cap = cap;
        for (int j = 0; j < 2; ++j) {
            auto a = std::make_unique<core::ElasticArray>();
            if (!a->open(ring_b, err, 1)) ok = false;
            (j ? c.v : c.k) = reinterpret_cast<uint16_t*>(a->data());
            rings_.push_back(std::move(a));
        }
    }

    meta_d_ = (int32_t*) dev(2 * 4, ok);
    ids_d_ = (int32_t*) dev(kDf2Block * 4, ok);
    conf_d_ = (float*) dev(kDf2Block * 4, ok);
    if (ok && cudaMallocHost((void**) &meta_h_, 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, kDf2Block * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, kDf2Block * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);

    if (!ok) {
        err = "out of device memory for the DFlash 2 session";
        return false;
    }
    w_ = w;
    return true;
}

int Dflash2Hook::slot_of_visit(int visit) const {
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

void Dflash2Hook::commit(const int32_t* pos_d, int rows, void* stream, int row0) {
    if (!w_ || rows <= 0) return;
    namespace wg = bk::wgemm;
    bk::PdlScope pdl(true);
    const Dflash2Geometry& d = w_->geo;
    const auto& s = w_->shared_scr_;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };

    for (int r0 = 0; r0 < rows; r0 += kSoloCommitMax) {
        const int n = std::min(kSoloCommitMax, rows - r0);
        dflash2_pack_tap_bf16(tap_ + (size_t) (row0 + r0) * kE, (int64_t) tap_rows_ * kE, n, s.tap_bf16, stream);
        wg::Call fc;
        fc.fmt = wg::Format::Q8;
        fc.K = kDf2Targets * kE;
        fc.m[0] = mat(w_->fc_p, kE, nullptr, s.c_raw, kE);
        wg::gemm(fc, s.tap_bf16, n, s.ws, stream);
        wg::norm_pack(s.c_raw, w_->hidden_norm, d.rms_eps, kE, n, s.act_a, nullptr, stream);

        for (int l = 0; l < d.n_layers; ++l) {
            const Dflash2Layer& L = w_->layer[(size_t) l];
            const Cache& c = cache_[(size_t) l];
            wg::Call kv;
            kv.fmt = wg::Format::Nvfp4;
            kv.K = kE;
            kv.n = 2;
            kv.m[0] = mat(L.wk, kDf2KV, L.fp4_scale + 1, s.kb, kDf2KV);
            kv.m[1] = mat(L.wv, kDf2KV, L.fp4_scale + 2, s.vb, kDf2KV);
            wg::gemm(kv, s.act_a, n, s.ws, stream);

            DsCommitSegs segs;
            segs.k[0] = c.k;
            segs.v[0] = c.v;
            dspark_kv_commit_batch(s.kb, s.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, n, segs, c.cap, stream);
        }
    }
}

void Dflash2Hook::commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq,
                                const DsparkHook::PromptScratch& ps, void* stream) {
    if (!w_ || rows <= 0) return;
    if (rows <= kSoloCommitMax) {
        commit(pos_d, rows, stream);
        return;
    }
    namespace pm = basalt::prefill::mmq;
    const Dflash2Geometry& d = w_->geo;
    const auto& scr = w_->shared_scr_;
    const int64_t cap = cache_[0].cap;
    const int keep = (int) std::min<int64_t>(rows, cap);
    const int r0 = rows - keep;
    const int32_t* bounds = keep == rows ? ps.bounds : scr.ring_bounds;

    float* acc = ps.mix;
    float* tmp = ps.mix + (size_t) keep * kE;
    const size_t fc_slice_b = q8_bytes(kE, kE);
    for (int k = 0; k < kDf2Targets; ++k) {
        pm::quantize(tap(k) + (size_t) r0 * kE, nullptr, ps.xq, 8, kE, kE, keep, stream);
        pm::Product p;
        p.type = 8;
        p.w_rows = kE;
        p.w_cols = kE;
        p.expert_bytes = pm::matrix_bytes(8, kE, kE);
        p.n = 1;
        p.xq = ps.xq;
        p.bounds = bounds;
        p.ids = ps.ident;
        p.total_rows = keep;
        p.max_rows = keep;
        p.ld_dst = kE;
        p.w = static_cast<const uint8_t*>(w_->fc_q8) + (size_t) k * fc_slice_b;
        p.dst = k == 0 ? acc : tmp;
        mmq.run(p, stream);
        if (k > 0) bk::add_scaled(acc, tmp, nullptr, (int64_t) keep * kE, stream);
    }
    bk::rms_norm_rows(acc, w_->hidden_norm, keep, kE, d.rms_eps, tmp, stream);
    pm::quantize(tmp, nullptr, ps.xq, 8, kE, kE, keep, stream);

    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w_->layer[(size_t) l];
        const Cache& c = cache_[(size_t) l];
        pm::Product p;
        p.type = 8;
        p.w_rows = kDf2KV;
        p.w_cols = kE;
        p.expert_bytes = pm::matrix_bytes(8, kDf2KV, kE);
        p.n = 1;
        p.xq = ps.xq;
        p.bounds = bounds;
        p.ids = ps.ident;
        p.total_rows = keep;
        p.max_rows = keep;
        p.ld_dst = kDf2KV;
        p.w = static_cast<const uint8_t*>(L.wk_q8);
        p.dst = ps.kb;
        mmq.run(p, stream);
        p.w = static_cast<const uint8_t*>(L.wv_q8);
        p.dst = ps.vb;
        mmq.run(p, stream);
        DsCommitSegs segs;
        segs.k[0] = c.k;
        segs.v[0] = c.v;
        dspark_kv_commit_batch(ps.kb, ps.vb, L.k_norm, d.rms_eps, d.rope_base, pos_d + r0, keep, segs, c.cap, stream);
    }
}

void Dflash2Hook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    const int64_t cap = cache_[0].cap;
    const int64_t end = pos0 + rows;
    const int64_t start = rows > cap ? end - cap : pos0;
    if (pos0 == 0 || start > hi_ || end < lo_) lo_ = start;
    else lo_ = std::max(std::min(lo_, start), end - cap);
    hi_ = end;
}

void Dflash2Hook::stage(int k, int n, void* stream) {
    bk::PdlScope pdl(true);
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const auto& s = w.shared_scr_;
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };

    if (k == 0) {
        dflash2_block_inputs_batch(w.embedding, meta_d_, w.embed_norm, w.target_eps, w.mask, kDf2Block, 1, s.x, stream);
        wg::norm_pack(s.x, w.layer[0].attn_norm, d.rms_eps, kE, kDf2Block, s.act_a, s.xn, stream);
    }
    if (k > 0) {
        const Dflash2Layer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        wg::pack(s.attn, kDf2Q, kDf2Q, kDf2Block, s.act_q, stream);
        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = kDf2Q;
        o.m[0] = mat(L.wo, kE, sc + 3, s.z, kE);
        wg::gemm(o, s.act_q, kDf2Block, s.ws, stream);
        dflash2_conv2_add_norm_pack(s.z, s.dyn, kDf2Dyn, L.base_a, kDf2Block, 1, s.x, L.post_norm, d.rms_eps, s.act_a,
                                    s.xn, stream);

        wg::Call cf;
        cf.fmt = wg::Format::Q8;
        cf.K = kE;
        cf.m[0] = mat(L.conv_f, kDf2Dyn, nullptr, s.dyn, kDf2Dyn);
        wg::gemm(cf, s.act_a, kDf2Block, s.ws, stream);
        dflash2_conv2_pack(s.xn, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.act_a, nullptr, stream);

        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
        gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        gu.act_out = s.act_h;
        wg::gemm(gu, s.act_a, kDf2Block, s.ws, stream);

        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = d.n_ff;
        dn.m[0] = mat(L.down, kE, sc + 6, s.z, kE);
        wg::gemm(dn, s.act_h, kDf2Block, s.ws, stream);
        if (k < d.n_layers) {
            dflash2_conv2_add_norm_pack(s.z, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.x,
                                        w.layer[(size_t) k].attn_norm, d.rms_eps, s.act_a, s.xn, stream);
        } else {
            dflash2_conv2_add(s.z, s.dyn, kDf2Dyn, L.base_f, kDf2Block, 1, s.x, stream);
        }
    }
    if (k < d.n_layers) {
        const Dflash2Layer& L = w.layer[(size_t) k];
        const Cache& c = cache_[(size_t) k];
        const float* sc = L.fp4_scale;
        wg::Call ca;
        ca.fmt = wg::Format::Q8;
        ca.K = kE;
        ca.m[0] = mat(L.conv_a, kDf2Dyn, nullptr, s.dyn, kDf2Dyn);
        wg::gemm(ca, s.act_a, kDf2Block, s.ws, stream);
        dflash2_conv2_pack(s.xn, s.dyn, kDf2Dyn, L.base_a, kDf2Block, 1, s.act_a, nullptr, stream);

        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kDf2Q, sc + 0, s.q, kDf2Q);
        qkv.m[1] = mat(L.wk, kDf2KV, sc + 1, s.kb, kDf2KV);
        qkv.m[2] = mat(L.wv, kDf2KV, sc + 2, s.vb, kDf2KV);
        wg::gemm(qkv, s.act_a, kDf2Block, s.ws, stream);

        DsBatchKv kv;
        kv.k[0] = c.k;
        kv.v[0] = c.v;
        dflash2_block_qk_prep_batch(s.q, s.kb, s.vb, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_, kDf2Block, 1,
                                    s.qr, kv, c.cap, stream);
        return;
    }

    // the head's rows (the draft vocabulary's, else every token's) screened on the FP4 tensor cores, as the batched
    // drafter screens them; dflash2_top16 rescores the best on the Q8 head
    dflash2_norm_draft_pack(s.x, w.norm, d.rms_eps, kDf2Block, 1, n, s.act_a, s.hq, s.hd, stream);
    bp::fp4_dense::quantize(s.hd, n, kE, kE, s.head_act, s.head_gs, stream);
    bp::fp4_dense::product(w.head_fp4, w.head_fp4_scale, w.head_rows, kE, s.head_act, s.head_gs, n, s.logits, w.head_rows,
                           false, stream);

    wg::Call sc_call;
    sc_call.fmt = wg::Format::Bf16;
    sc_call.K = kE;
    sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, s.g, kDf2Rank);
    wg::gemm(sc_call, s.act_a, n, s.ws, stream);

    dflash2_top16(s.logits, w.head, true, s.hq, n, w.n_vocab, w.head_rows, d.logit_softcap, s.top_scr, s.cand, s.tail_lse,
                  stream, w.head_map, w.head_cols);
    dflash2_select(meta_d_, 2, s.cand, s.tail_lse, s.g, w.pred, w.succ, 1, n, d.logit_softcap, ids_d_, kDf2Block,
                   conf_d_, kDf2Block, stream, w.col_of, w.pred_all, w.succ_all);
    cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

bool Dflash2Hook::stage_graph(int k, int n, void* stream) {
    cudaGraphExec_t& g = k < w_->geo.n_layers ? g_stage_[k] : g_head_[n];
    const cudaStream_t st = (cudaStream_t) stream;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        stage(k, n, stream);
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            basalt::log::warn("basalt inkling2", "dflash2: block graph failed (%s); running without graphs",
                              cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, st) == cudaSuccess;
}

model::Result Dflash2Hook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    n = std::min(n, kDf2Drafts);
    if (n < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < lo_ || pos + kDf2Block > backed_cells()) return {};

    const Dflash2Geometry& d = w_->geo;
    const auto& s = w_->shared_scr_;
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    cudaMemcpyAsync(meta_d_, meta_h_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (!stream) graphs_ = false;
    try {
        for (int k = 0; k <= d.n_layers; ++k) {
            if (k > 0) {
                const Cache& c = cache_[(size_t) k - 1];
                int64_t win = d.window;
                bool block_win = false;
                window_range(d, pos, lo_, win, block_win);
                // the ring's cells set the splits, so a block rounds alike at any depth and in any batch
                const bk::GqaWindowSeg seg = {c.k, c.v, pos, kDf2Block, pos + kDf2Block, win, c.cap, block_win};
                bk::gqa_window_attn_segs(s.qr, kDf2Heads, kDf2KvHeads, kDf2HeadDim, &seg, 1, s.att_scr, s.att_cells,
                                         s.attn, stream, true);
            }
            if (!graphs_ || !stage_graph(k, n, stream)) {
                graphs_ = false;
                stage(k, n, stream);
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }
    pending_ = n;
    return {};
}

model::Result Dflash2Hook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream) {
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (pending_ == 0) return {};
    if (batch_owner_ != nullptr) {
        Dflash2Batch* owner = batch_owner_;
        const int slot = batch_slot_, pend = pending_;
        batch_owner_ = nullptr;
        batch_slot_ = -1;
        pending_ = 0;
        return owner->take(slot, pend, ids, conf, max_n, n);
    }
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
    const int lim = std::min(pending_, max_n);
    // the drafts end at the first id that is no token
    for (int i = 0; i < lim && ids_h_[i] >= 0 && ids_h_[i] < w_->n_vocab; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
        ++n;
    }
    pending_ = 0;
    return {};
}

void Dflash2Hook::count_cells() {
    cells_ = ring_;
    for (const auto& a : rings_) cells_ = std::min<int64_t>(cells_, (int64_t) (a->backed() / (kDf2KV * 2)));
}

uint64_t Dflash2Hook::grow_bytes(int64_t positions) const {
    uint64_t n = 0;
    for (const auto& a : rings_) n += a->growth((uint64_t) ring_cells_for(positions) * kDf2KV * 2);
    return n;
}

bool Dflash2Hook::ensure(int64_t positions, std::string& err) {
    if (ring_cells_for(positions) <= cells_) return true;
    const uint64_t bytes = (uint64_t) ring_cells_for(positions) * kDf2KV * 2;
    for (const auto& a : rings_)
        if (!a->ensure(bytes, 0, err)) {
            err = "the drafter's rings cannot grow to " + std::to_string(positions) + " positions: " + err;
            count_cells();
            return false;
        }
    count_cells();
    return true;
}

void Dflash2Hook::trim(int64_t positions) {
    const uint64_t keep = (uint64_t) ring_cells_for(std::max<int64_t>(positions, 1)) * kDf2KV * 2;
    for (const auto& a : rings_) a->trim(keep);
    count_cells();
}

uint64_t Dflash2Hook::backing_bytes() const {
    uint64_t n = 0;
    for (const auto& a : rings_) n += a->backed();
    return n;
}

bool Dflash2Hook::out_of_memory() const {
    for (const auto& a : rings_)
        if (a->out_of_memory()) return true;
    return false;
}

bool Dflash2Hook::usable() const {
    for (const auto& a : rings_)
        if (!a->usable()) return false;
    return true;
}

size_t Dflash2Hook::running_bytes() const {
    if (!w_) return 0;
    size_t n = kRunHeadBytes;
    for (const Cache& c : cache_) n += 2 * (size_t) c.cap * kDf2KV * 2;
    return n;
}

// All 5 DFlash 2 layers are sliding-window rings (cell p at p % cap) with intra-block 2-tap convolutions, so
// RunningState carries both the GPU KV rings and the valid context span below `pos` (as dense::Session does).
void Dflash2Hook::running_state(int64_t pos, bool save, core::RunningState& st) const {
    if (!w_) return;
    if (save) {
        const int64_t W = std::min<int64_t>(w_->geo.window, cache_[0].cap);
        const int64_t valid = (pos >= lo_ && pos <= hi_)
                                  ? std::clamp<int64_t>(pos - lo_, 0, std::min<int64_t>(W, pos))
                                  : 0;
        const int64_t h[2] = {pos, valid};
        st.head.insert(st.head.end(), reinterpret_cast<const uint8_t*>(h),
                       reinterpret_cast<const uint8_t*>(h) + sizeof(h));
    } else {
        st.head.insert(st.head.end(), kRunHeadBytes, 0);
    }
    // the cells positions up to pos + a block sit in (the ring's first ones until it wraps): backed while the session
    // holds pos
    const size_t cells = (size_t) ring_cells_for(pos);
    for (const Cache& c : cache_) {
        st.regions.push_back({c.k, cells * kDf2KV * 2});
        st.regions.push_back({c.v, cells * kDf2KV * 2});
    }
}

bool Dflash2Hook::running_restored(int64_t pos, const uint8_t* head) {
    if (!w_) return true;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    if (!head) {
        lo_ = hi_ = pos;
        return false;
    }
    int64_t h[2] = {};
    std::memcpy(h, head, sizeof(h));
    const int64_t W = std::min<int64_t>(w_->geo.window, cache_[0].cap);
    if (h[0] != pos || h[1] < 0 || h[1] > W || h[1] > pos) {
        lo_ = hi_ = pos;
        return false;
    }
    lo_ = pos - h[1];
    hi_ = pos;
    return true;
}

// DFlash 2 has no full-attention layers: its 5 sliding-window rings travel in RunningState (`state_a`).
bool Dflash2Hook::save_cells(int64_t positions, void* stream) const {
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells()) return false;
    return !stream || cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}

bool Dflash2Hook::restore_cells(size_t kv_size, size_t at, int64_t positions, void* stream) {
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells() || at != kv_size) return false;
    if (stream && cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) return false;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    lo_ = hi_ = positions;   // empty until running_restored mounts the matching ring window
    return true;
}

// ---- multi-session batched DFlash 2 commit & draft -------------------------------------------------------------------

Dflash2Batch::~Dflash2Batch() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Dflash2Batch::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool Dflash2Batch::init(const Dflash2Weights* w, int max_sessions, int max_rows, int tap_rows, float* tap, std::string& err) {
    if (!w || max_sessions <= 1) return true;
    namespace wg = bk::wgemm;
    const Dflash2Geometry& d = w->geo;
    const size_t E = kE, ff = (size_t) d.n_ff;
    const int S_all = std::min(max_sessions, (int) bk::kWindowSegsMax);
    const int CR = S_all * kDf2Block;      // block rows of a pass
    const int CD = S_all * kHeadDrafts;    // draft rows of a head pass
    const int CG = (std::max(CR, max_rows) + wg::kRows - 1) / wg::kRows;   // row groups of the widest product
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };

    max_sessions_ = S_all;
    max_rows_ = max_rows;
    tap_rows_ = std::max(tap_rows, kSlice);
    tap_ = tap;

    const int CM = std::max(max_rows, wg::kRows);   // commit rows
    c_tap_bf16_ = dev((size_t) CM * kDf2Targets * E * sizeof(uint16_t), ok);
    c_raw_ = f((size_t) CM * E);
    c_act_ = dev((size_t) CM * E * sizeof(uint16_t), ok);
    c_kb_ = f((size_t) max_rows * kDf2KV);
    c_vb_ = f((size_t) max_rows * kDf2KV);

    x_ = f((size_t) CR * E);
    xn_ = f((size_t) CR * E);
    z_ = f((size_t) CR * E);
    dyn_ = f((size_t) CR * kDf2Dyn);
    q_ = f((size_t) CR * kDf2Q);
    kb_ = f((size_t) CR * kDf2KV);
    vb_ = f((size_t) CR * kDf2KV);
    qr_ = f((size_t) CR * kDf2Q);
    attn_ = f((size_t) CR * kDf2Q);
    act_a_ = dev((size_t) CR * E * sizeof(uint16_t), ok);
    act_h_ = dev((size_t) CR * ff * sizeof(uint16_t), ok);
    a4_ = dev(bp::fp4_dense::act_bytes(CR, (int64_t) std::max<size_t>({E, (size_t) kDf2Q, ff})), ok);
    gs4_ = f((size_t) CR);
    amax4_ = f((size_t) CR);
    {
        size_t pf = 0, tk = 0;
        ws_need(d, pf, tk);
        pf *= (size_t) CG;
        tk *= (size_t) CG;
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    att_cells_ = ring_cells(d);
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, CR, kDf2Heads, kDf2HeadDim));

    logits_ = f((size_t) CD * (size_t) w->head_rows);
    hd_ = f((size_t) CD * E);
    head_gs_ = f((size_t) CD);
    head_act_ = dev(bp::fp4_dense::act_bytes(CD, kE), ok);
    g_ = f((size_t) CD * kDf2Rank);
    tail_lse_ = f((size_t) CD * 2);
    hq_ = dev(bk::native_q8_1_bytes(kE, CD), ok);
    top_scr_ = dev(dflash2_top16_scratch_bytes(CD, w->head_cols), ok);
    cand_ = (int32_t*) dev((size_t) CD * 2 * kDf2TopK * 4, ok);

    meta_d_ = (int32_t*) dev((size_t) S_all * 2 * 4, ok);
    ids_d_ = (int32_t*) dev((size_t) S_all * kDf2Block * 4, ok);
    conf_d_ = f((size_t) S_all * kDf2Block);
    if (ok && cudaMallocHost((void**) &meta_h_, (size_t) S_all * 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, (size_t) S_all * kDf2Block * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, (size_t) S_all * kDf2Block * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);

    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the batched DFlash 2 drafter";
        return false;
    }
    w_ = w;
    return true;
}

void Dflash2Batch::commit(Dflash2Hook* const* hooks, int n_seg, const bk::WindowSegs* at_d, const int32_t* pos_d,
                          int rows, void* stream) {
    if (!w_ || rows <= 0 || n_seg <= 0) return;
    namespace wg = bk::wgemm;
    bk::PdlScope pdl(true);
    const Dflash2Geometry& d = w_->geo;
    const auto mat = [](const void* p, int64_t r, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, r, scale, y, ld_y};
    };

    dflash2_pack_tap_bf16(tap_, (int64_t) tap_rows_ * kE, rows, c_tap_bf16_, stream);
    wg::Call fc;
    fc.fmt = wg::Format::Q8;
    fc.K = kDf2Targets * kE;
    fc.m[0] = mat(w_->fc_p, kE, nullptr, c_raw_, kE);
    wg::gemm(fc, c_tap_bf16_, rows, ws_, stream);
    wg::norm_pack(c_raw_, w_->hidden_norm, d.rms_eps, kE, rows, c_act_, nullptr, stream);

    DsCommitSegs segs;
    segs.at_d = at_d;
    const int64_t cap = hooks[0]->cache_[0].cap;
    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w_->layer[(size_t) l];
        for (int i = 0; i < n_seg; ++i) {
            segs.k[i] = hooks[i]->cache_[(size_t) l].k;
            segs.v[i] = hooks[i]->cache_[(size_t) l].v;
        }
        wg::Call kv;
        kv.fmt = wg::Format::Nvfp4;
        kv.K = kE;
        kv.n = 2;
        kv.m[0] = mat(L.wk, kDf2KV, L.fp4_scale + 1, c_kb_, kDf2KV);
        kv.m[1] = mat(L.wv, kDf2KV, L.fp4_scale + 2, c_vb_, kDf2KV);
        wg::gemm(kv, c_act_, rows, ws_, stream);
        dspark_kv_commit_batch(c_kb_, c_vb_, L.k_norm, d.rms_eps, d.rope_base, pos_d, rows, segs, cap, stream);
    }
}

model::Result Dflash2Batch::draft(Dflash2Hook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n,
                                  int count, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (count <= 0) return {};
    if (count > max_sessions_) {
        for (int i = 0; i < count; ++i)
            if (model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
        return {};
    }

    Dflash2Hook* act[bk::kWindowSegsMax] = {};
    int act_n[bk::kWindowSegsMax] = {};
    int64_t act_pos[bk::kWindowSegsMax] = {};
    int B = 0;
    for (int i = 0; i < count; ++i) {
        Dflash2Hook& hk = *hooks[i];
        hk.pending_ = 0;
        hk.batch_owner_ = nullptr;
        hk.batch_slot_ = -1;
        const int ni = std::min(n[i], kDf2Drafts);
        const int64_t pi = pos[i];
        if (ni < 1 || pi < 1 || pi - 1 >= hk.hi_ || pi - 1 < hk.lo_ || pi + kDf2Block > hk.backed_cells()) continue;
        meta_h_[2 * B] = anchors[i];
        meta_h_[2 * B + 1] = (int32_t) pi;
        act[B] = &hk;
        act_n[B] = ni;
        act_pos[B] = pi;
        ++B;
    }
    if (B == 0) return {};
    if (B == 1) return act[0]->draft_begin(meta_h_[0], act_pos[0], act_n[0], stream);

    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const cudaStream_t st = (cudaStream_t) stream;
    cudaMemcpyAsync(meta_d_, meta_h_, (size_t) B * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };

    try {
        bk::PdlScope pdl(true);
        // a block of the anchor and as many masks as drafts are wanted: its attention sees only these rows (the drafts then
        // differ from a whole block's); every slot's block runs in one pass, each product one launch over all its rows
        int n_max = 1;
        for (int b = 0; b < B; ++b) n_max = std::max(n_max, act_n[b]);
        const int blk = n_max + 1;
        const int R = B * blk;
        dflash2_block_inputs_batch(w.embedding, meta_d_, w.embed_norm, w.target_eps, w.mask, blk, B, x_, st);
        wg::norm_pack(x_, w.layer[0].attn_norm, d.rms_eps, kE, R, act_a_, xn_, st);
        for (int l = 0; l < d.n_layers; ++l) {
            const Dflash2Layer& L = w.layer[(size_t) l];
            const float* sc = L.fp4_scale;
            wg::Call ca;
            ca.fmt = wg::Format::Q8;
            ca.K = kE;
            ca.m[0] = mat(L.conv_a, kDf2Dyn, nullptr, dyn_, kDf2Dyn);
            wg::gemm(ca, act_a_, R, ws_, st);
            dflash2_conv2_pack(xn_, dyn_, kDf2Dyn, L.base_a, blk, B, act_a_, z_, st);

            // the window's products on the FP4 block-scaled tensor cores (W4A4: the drafts only)
            bp::fp4_dense::quantize(z_, R, kE, kE, a4_, gs4_, st);
            bp::fp4_dense::product(L.wq, sc + 0, kDf2Q, kE, a4_, gs4_, R, q_, kDf2Q, false, st);
            bp::fp4_dense::product(L.wk, sc + 1, kDf2KV, kE, a4_, gs4_, R, kb_, kDf2KV, false, st);
            bp::fp4_dense::product(L.wv, sc + 2, kDf2KV, kE, a4_, gs4_, R, vb_, kDf2KV, false, st);

            DsBatchKv kv;
            const int64_t cap = act[0]->cache_[(size_t) l].cap;
            for (int c = 0; c < B; ++c) {
                kv.k[c] = act[c]->cache_[(size_t) l].k;
                kv.v[c] = act[c]->cache_[(size_t) l].v;
            }
            dflash2_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_, blk, B, qr_, kv,
                                        cap, st);
            {   // every slot's block in one launch, split by the ring's cells as a solo block is
                bk::GqaWindowSeg gsegs[bk::kWindowSegsMax] = {};
                for (int c = 0; c < B; ++c) {
                    const Dflash2Hook::Cache& cc = act[c]->cache_[(size_t) l];
                    const int64_t p0 = act_pos[c];
                    int64_t win = d.window;
                    bool block_win = false;
                    window_range(d, p0, act[c]->lo_, win, block_win);
                    gsegs[c] = {cc.k, cc.v, p0, blk, p0 + blk, win, cc.cap, block_win};
                }
                bk::gqa_window_attn_segs(qr_, kDf2Heads, kDf2KvHeads, kDf2HeadDim, gsegs, B, att_scr_, att_cells_, attn_, st, true);
            }

            bp::fp4_dense::quantize(attn_, R, kDf2Q, kDf2Q, a4_, gs4_, st);
            bp::fp4_dense::product(L.wo, sc + 3, kE, kDf2Q, a4_, gs4_, R, z_, kE, false, st);
            dflash2_conv2_add_norm_pack(z_, dyn_, kDf2Dyn, L.base_a, blk, B, x_, L.post_norm, d.rms_eps, act_a_, xn_, st);

            wg::Call cf;
            cf.fmt = wg::Format::Q8;
            cf.K = kE;
            cf.m[0] = mat(L.conv_f, kDf2Dyn, nullptr, dyn_, kDf2Dyn);
            wg::gemm(cf, act_a_, R, ws_, st);
            dflash2_conv2_pack(xn_, dyn_, kDf2Dyn, L.base_f, blk, B, act_a_, z_, st);

            bp::fp4_dense::quantize(z_, R, kE, kE, a4_, gs4_, st);
            bp::fp4_dense::swiglu(L.gate, L.up, sc + 4, sc + 5, d.n_ff, kE, a4_, gs4_, R, (uint16_t*) act_h_, d.n_ff, st, amax4_);
            bp::fp4_dense::quantize_amax((const uint16_t*) act_h_, amax4_, R, d.n_ff, d.n_ff, a4_, gs4_, st);
            bp::fp4_dense::product(L.down, sc + 6, kE, d.n_ff, a4_, gs4_, R, z_, kE, false, st);
            if (l + 1 < d.n_layers) {
                dflash2_conv2_add_norm_pack(z_, dyn_, kDf2Dyn, L.base_f, blk, B, x_, w.layer[(size_t) l + 1].attn_norm,
                                            d.rms_eps, act_a_, xn_, st);
            } else {
                dflash2_conv2_add(z_, dyn_, kDf2Dyn, L.base_f, blk, B, x_, st);
            }
        }

        // the head over the draft rows, as many slots a pass as its kHeadDrafts rows a slot hold
        const int head_slots = max_sessions_ * kHeadDrafts / n_max;
        for (int s0 = 0; s0 < B; s0 += head_slots) {
            const int cn = std::min(head_slots, B - s0);
            const int D_rows = cn * n_max;
            dflash2_norm_draft_pack(x_ + (size_t) s0 * blk * kE, w.norm, d.rms_eps, blk, cn, n_max, act_a_, hq_, hd_, st);
            // the head's rows (the draft vocabulary's, else every token's) screened on the FP4 block-scaled tensor cores
            // (the rows as NVFP4 with a scale a row); the top candidates are rescored on the Q8 head by dflash2_top16
            bp::fp4_dense::quantize(hd_, D_rows, kE, kE, head_act_, head_gs_, st);
            bp::fp4_dense::product(w.head_fp4, w.head_fp4_scale, w.head_rows, kE, head_act_, head_gs_, D_rows, logits_,
                                   w.head_rows, false, st);

            wg::Call sc_call;
            sc_call.fmt = wg::Format::Bf16;
            sc_call.K = kE;
            sc_call.m[0] = mat(w.sel_h, kDf2Rank, nullptr, g_, kDf2Rank);
            wg::gemm(sc_call, act_a_, D_rows, ws_, st);

            dflash2_top16(logits_, w.head, true, hq_, D_rows, w.n_vocab, w.head_rows, d.logit_softcap, top_scr_, cand_,
                          tail_lse_, st, w.head_map, w.head_cols);
            dflash2_select(meta_d_ + 2 * s0, 2, cand_, tail_lse_, g_, w.pred, w.succ, cn, n_max, d.logit_softcap,
                           ids_d_ + (size_t) s0 * kDf2Block, kDf2Block, conf_d_ + (size_t) s0 * kDf2Block, kDf2Block, st,
                           w.col_of, w.pred_all, w.succ_all);
        }
        cudaMemcpyAsync(ids_h_, ids_d_, (size_t) B * kDf2Block * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(conf_h_, conf_d_, (size_t) B * kDf2Block * 4, cudaMemcpyDeviceToHost, st);
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }

    sync_stream_ = stream;
    synced_ = false;
    for (int b = 0; b < B; ++b) {
        act[b]->pending_ = act_n[b];
        act[b]->batch_owner_ = this;
        act[b]->batch_slot_ = b;
    }
    return {};
}

model::Result Dflash2Batch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!synced_) {
        if (cudaStreamSynchronize((cudaStream_t) sync_stream_) != cudaSuccess)
            return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + cudaGetErrorString(cudaGetLastError())};
        synced_ = true;
    }
    const int lim = std::min(pending, max_n);
    const int32_t* si = ids_h_ + (size_t) slot * kDf2Block;
    const float* sc = conf_h_ + (size_t) slot * kDf2Block;
    // the drafts end at the first id that is no token
    for (int i = 0; i < lim && si[i] >= 0 && si[i] < w_->n_vocab; ++i) {
        ids[i] = si[i];
        conf[i] = sc[i];
        ++n;
    }
    return {};
}

}  // namespace basalt::models::inkling2
