// src/models/inkling2/dflash2.cpp - Inkling 2's embedded DFlash 2 block-diffusion drafter (see dflash2.hpp).
#include "models/inkling2/dflash2.hpp"
#include "models/inkling2/dflash2_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/device_take.hpp"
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
#include "basalt/spec/draft_vocab.hpp"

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
constexpr int kFp4Mats = 7;   // q, k, v, o, gate, up, down

}  // namespace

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

// ---- weights ----------------------------------------------------------------------------------------------------------

Dflash2Weights::~Dflash2Weights() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : host_allocs_) cudaFreeHost(p);
}

void* Dflash2Weights::dev(size_t bytes, bool& ok) {
    void* const p = core::device_take(allocs_, bytes, ok);
    if (p) bytes_ += bytes;
    return p;
}

namespace {

// The drafter's token shortlist: --draft-vocab FILE, else the engine's data/draft-vocab/inkling2-dflash2.txt when it ships
// one (a shipped list for another vocabulary is skipped); "none" or no file scores the whole vocabulary.
model::Result load_draft_vocab(int n_vocab, std::vector<int32_t>& ids) {
    ids.clear();
    std::string path = dflash2_vocab_file();
    const bool given = !path.empty();
    if (path == "none") return {};
    if (!given) path = basalt::platform::install_root() + "/data/draft-vocab/inkling2-dflash2.txt";
    std::string note;
    const std::string err = basalt::spec::read_draft_vocab(path, given, n_vocab, kDf2TopChunk, kDf2Rescore, ids, note);
    if (!err.empty()) return {model::Status::Error, "inkling2: dflash2 drafter: --draft-vocab " + path + ": " + err};
    if (!note.empty())
        basalt::log::info("basalt inkling2", "drafter head: whole vocabulary (%s is %s)", path.c_str(), note.c_str());
    else if (!ids.empty())
        basalt::log::info("basalt inkling2", "drafter head: %d of %d tokens (%s)", (int) ids.size(), n_vocab, path.c_str());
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

    if (model::Result r = load_draft_vocab(g.n_vocab, w->head_ids); !r.ok()) return r;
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
                std::vector<uint8_t> whole(rb * (size_t) n_vocab);
                check(cudaStreamSynchronize(s), "copying the DFlash 2 head");
                check(cudaMemcpy(whole.data(), head_q8, whole.size(), cudaMemcpyDeviceToHost),
                      "copying the DFlash 2 head");
                for (size_t c = 0; c < head_ids.size(); ++c)
                    std::memcpy(static_cast<uint8_t*>(padded.p) + c * rb,
                                whole.data() + (size_t) head_ids[c] * rb, rb);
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

        // the block products' NVFP4 planes in allocations of their own size, one at a time; each one's loaded Q8_0 is freed
        // once its conversion has finished
        uint64_t freed = 0;
        for (Dflash2Layer& L : layer) {
            bk::nvfp4p::from_q8(L.wk_q8, kDf2KV, kE, L.wk, L.fp4_scale + 1, s);
            bk::nvfp4p::from_q8(L.wv_q8, kDf2KV, kE, L.wv, L.fp4_scale + 2, s);

            check(cudaMemcpyAsync(tmp, L.conv_a, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
            bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_a, s);
            check(cudaMemcpyAsync(tmp, L.conv_f, q8_bytes(kDf2Dyn, kE), cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
            bk::wgemm::q8_planes(tmp, kDf2Dyn, kE, L.conv_f, s);

            const struct {
                void** w;
                uint64_t rows, K;
                int sc_idx;
            } fp4[5] = {{&L.wq, kDf2Q, kE, 0}, {&L.wo, kE, kDf2Q, 3}, {&L.gate, ff, kE, 4}, {&L.up, ff, kE, 5}, {&L.down, kE, ff, 6}};
            for (const auto& m : fp4) {
                const size_t q8_b = q8_bytes(m.rows, m.K), fp4_b = bk::nvfp4p::bytes((int64_t) m.rows, (int64_t) m.K);
                bool ok = true;
                void* planes = dev(fp4_b, ok);
                if (!ok) throw std::runtime_error("out of device memory converting DFlash 2 planes");
                check(cudaMemcpyAsync(tmp, *m.w, q8_b, cudaMemcpyDeviceToDevice, s), "converting DFlash 2 planes");
                bk::nvfp4p::from_q8(tmp, (int64_t) m.rows, (int64_t) m.K, planes, L.fp4_scale + m.sc_idx, s);
                check(cudaStreamSynchronize(s), "converting DFlash 2 planes failed");
                allocs_.erase(std::find(allocs_.begin(), allocs_.end(), *m.w));
                cudaFree(*m.w);
                bytes_ -= q8_b;
                *m.w = planes;
                freed += q8_b - fp4_b;
            }
        }
        check(cudaStreamSynchronize(s), "converting DFlash 2 planes failed");
        basalt::log::info("basalt inkling2", "drafter: DFlash 2 block products in NVFP4 planes, %.1f MiB freed",
                          (double) freed / (double) (1ull << 20));
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: dflash2 drafter: ") + e.what()};
    }
    finished_ = true;
    return {};
}

uint64_t Dflash2Weights::fold_reclaim_bytes() const {
    if (finished_ || layer.empty()) return 0;
    const uint64_t ff = (uint64_t) geo.n_ff;
    const struct {
        uint64_t rows, K;
    } fp4[5] = {{kDf2Q, kE}, {kE, kDf2Q}, {ff, kE}, {ff, kE}, {kE, ff}};
    uint64_t per_layer = 0;
    for (const auto& m : fp4) {
        const size_t q8_b = q8_bytes(m.rows, m.K), fp4_b = bk::nvfp4p::bytes((int64_t) m.rows, (int64_t) m.K);
        if (q8_b > fp4_b) per_layer += q8_b - fp4_b;
    }
    return per_layer * (uint64_t) layer.size();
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

}  // namespace basalt::models::inkling2
