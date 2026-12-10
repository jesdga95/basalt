// src/models/deepseek41/dspark.cpp - the DSpark drafter (see dspark.hpp). The forward reuses the DeepSeek decode
// kernels (mHC, router, norms, query path, sparse MQA, grouped output, Q8_0 MMVQ) at the drafter's geometry; the MXFP4
// experts, the latent rotation and the Markov and confidence heads are in dspark_kernels.cu.
//
// The stage structure follows llama.cpp's DeepSeek-V4.1 DSpark graph (MIT, Copyright (c) 2023-2026 The ggml authors).
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "models/deepseek41/dspark.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kT = kDsparkBlock;
constexpr int kN = 5120;
constexpr int kStages = kDsparkStages;
constexpr int kExperts = kDsparkExperts;
constexpr int kUsed = 3;
constexpr int kFF = 2304;
constexpr int kMarkovR = 256;
constexpr int kInjectRows = 8;       // rows of one inject launch, and of a staged verify window
constexpr float kEps = 1e-20f;
constexpr int kMxfp4 = 39;
constexpr int kMetaUpload = 4 * kT + kT * kT + 2;   // pos, start, n, lim, sel, the rows the head reads, the anchor
constexpr int kMetaInts = kMetaUpload + kT;          // and the argmax of each row

// What a DSpark GGUF must be for this build, whatever else the file holds.
std::string gguf_problem(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->s != "dflash") return "not a DSpark GGUF (architecture is not dflash)";
    const auto u = [&](const char* k) -> uint64_t {
        const MetaValue* v = g.get(k);
        return v ? v->u : 0;
    };
    if (u("dflash.block_count") != kStages || u("dflash.embedding_length") != kN || u("dflash.expert_count") != kExperts ||
        u("dflash.expert_used_count") != kUsed || u("dflash.block_size") != kDsparkBlock || !u("dflash.hyper_connection.single_pass"))
        return "the GGUF geometry is not the 3-stage, 128-expert, block-5 DSpark this build runs";
    if (!g.get("dflash.target_layers")) return "no dflash.target_layers";
    if (!g.get("tokenizer.ggml.mask_token_id")) return "no mask token id";
    for (const char* name : {"fc.weight", "blk.0.attn_kv.weight", "blk.0.attn_q_a.weight", "blk.0.attn_q_b.weight", "blk.0.attn_output_a.weight",
                             "blk.0.attn_output_b.weight", "blk.0.ffn_gate_shexp.weight"}) {
        const TensorInfo* t = g.find(name);
        if (!t) return std::string("no tensor ") + name;
        if (!kernels::native_mmvq_supported((int) t->type)) return std::string(name) + " has a type no decode kernel reads";
    }
    return {};
}

struct W {
    void* p = nullptr;
    int type = 0;
};

struct Stage {
    W wq_a, wq_b, wkv, wo_a, wo_b, sh_gate, sh_up, sh_down, gate_exps, up_exps, down_exps;
    float *q_norm = nullptr, *kv_norm = nullptr, *sinks = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_attn_fn = nullptr, *hc_attn_scale = nullptr, *hc_attn_base = nullptr;
    float *hc_ffn_fn = nullptr, *hc_ffn_scale = nullptr, *hc_ffn_base = nullptr;
    float *router = nullptr, *router_bias = nullptr;
    uint16_t* ring = nullptr;   ///< [kWindowSlots][512] fp16
    int n_exp = kExperts;       ///< routed experts kept, the router's choices
};

}  // namespace

struct DsparkDrafter::Impl {
    const DsModel& main;
    int device = 0;
    cudaStream_t st = nullptr, br_st = nullptr;
    cudaEvent_t ev0 = nullptr, ev_body = nullptr, ev1 = nullptr, ev_br[2] = {};
    // a verify window's latents, made beside the window at low priority from its features on the card: staged rows,
    // their window and positions, their stream and its end, and the drafter stream's last work the staging waits for
    cudaStream_t stage_st = nullptr;
    cudaEvent_t ev_staged = nullptr, ev_free = nullptr, ev_inject = nullptr;
    uint16_t* staged = nullptr;   // [kStages][kInjectRows][kLatent] fp16, row p at p % kInjectRows
    int32_t* s_pos = nullptr;
    int staged_w = -1, staged_n = 0;
    int64_t staged_pos0 = -1;
    bool staging_used = false;   // ev_staged has been recorded
    std::vector<void*> allocs;
    std::vector<int> target_layers;
    int32_t mask_id = 0;
    Stage stage[kStages];
    W fc, head;
    float *enc_norm = nullptr, *out_norm = nullptr, *conf_w = nullptr;
    uint16_t *w1 = nullptr, *w2 = nullptr;
    float* freq = nullptr;
    RopeTable rope;
    std::vector<float> mask_emb;

    int batch_cap = 1;           // max slots per batched pass (1 when solo: zero extra VRAM)
    int mws_rows = kT;           // sparse_mqa_batch tile height

    // scratch (sized for batch_cap * kT rows)
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_o = nullptr, *ffn_sum = nullptr,
          *sh_out = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr, *rlogits = nullptr,
          *rw = nullptr, *kvraw = nullptr, *blockkv = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr,
          *oa = nullptr, *mws = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr,
          *moe_d = nullptr, *logits = nullptr, *col = nullptr, *w1p = nullptr, *dconf = nullptr, *hcout = nullptr,
          *feat = nullptr, *mainx = nullptr, *mainxn = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *sh_q1 = nullptr, *sh_q2 = nullptr, *moe_hq = nullptr, *am_ws = nullptr,
         *am_ws_batch = nullptr, *sample_ws = nullptr, *vhead_scratch = nullptr, *own_vproxy = nullptr;
    bool own_vproxy_packed = false;
    int32_t *ids = nullptr, *dmeta = nullptr, *dpos = nullptr, *dstart = nullptr, *dn = nullptr, *dlim = nullptr,
            *dsel = nullptr, *dlive = nullptr, *dtok = nullptr, *dpos1 = nullptr, *d_q_ids = nullptr;
    int32_t *dmeta_b = nullptr, *dpos_b = nullptr, *dsel_b = nullptr, *dlive_b = nullptr, *dtok_b = nullptr;
    float *d_q_p = nullptr;
    DsparkDrawMeta* d_draw_meta = nullptr;
    float* x_mask = nullptr;   // the mask rows of the block's input, four streams each

    // solo graphs: the stages, then the head for the rows a window can use (greedy or stochastic draw)
    cudaGraphExec_t g_body = nullptr;
    cudaGraphExec_t g_head[kT + 1] = {};
    cudaGraphExec_t g_head_draw[kT + 1] = {};
    // batched graphs (indexed by S in 2..kDsparkMaxBatchSlots): 4 segments around the 3 sparse_mqa_batch calls, plus head
    cudaGraphExec_t g_body_b[kDsparkMaxBatchSlots + 1][kStages + 1] = {};
    cudaGraphExec_t g_head_b[kDsparkMaxBatchSlots + 1][kT + 1] = {};
    cudaGraphExec_t g_head_draw_b[kDsparkMaxBatchSlots + 1][kT + 1] = {};

    // pinned host staging
    float* h_feat = nullptr;     // [kInjectRows][feature floats]
    int32_t* h_pos = nullptr;    // [kInjectRows]
    float* h_emb = nullptr;      // the anchor's row (mapped: the block's first kernel reads it)
    int32_t* h_meta = nullptr;   // pos[5], start[5], n[5], lim[5], sel[25], live rows, tok0 (mapped)
    const float* h_emb_dev = nullptr;
    const int32_t* h_meta_dev = nullptr;
    int32_t* h_out = nullptr;    // tok[5]
    float* h_conf = nullptr;
    DsparkDrawMeta* h_draw_meta = nullptr;
    int32_t* h_q_ids = nullptr;  // [kT][kDsparkQMax]
    float* h_q_p = nullptr;      // [kT][kDsparkQMax]
    // batched pinned host staging (allocated only when batch_cap > 1)
    float* h_emb_b = nullptr;
    int32_t* h_meta_b = nullptr;
    const float* h_emb_b_dev = nullptr;
    const int32_t* h_meta_b_dev = nullptr;
    int32_t* h_out_b = nullptr;
    float* h_conf_b = nullptr;
    DsparkDrawMeta* h_draw_b = nullptr;
    int32_t* h_q_ids_b = nullptr;
    float* h_q_p_b = nullptr;

    // per window: which position each ring slot holds; the window the stages' rings hold, and the windows handed out
    std::vector<std::vector<int64_t>> ring_pos;
    int live = 0, opened = 0;
    // with more than one window, each one's rings while another's are live: [window][stage][kWindowSlots * kLatent]
    uint16_t* store = nullptr;
    bool block_live = false;
    bool block_drawn = false;
    int64_t block_pos = -1;
    int32_t block_anchor = -1;
    int n_out = kT;   // the rows the live block drafts
    std::string kept_note;
    uint64_t bytes_taken = 0;
    int64_t blocks = 0;
    double ms_body = 0, ms_head = 0;

    explicit Impl(const DsModel& m) : main(m) {}
    ~Impl() {
        core::OnDevice g(device);
        if (stage_st) cudaStreamSynchronize(stage_st);
        if (br_st) cudaStreamSynchronize(br_st);
        if (st) cudaStreamSynchronize(st);
        for (void* p : allocs) cudaFree(p);
        if (h_feat) cudaFreeHost(h_feat);
        if (h_pos) cudaFreeHost(h_pos);
        if (ev_staged) cudaEventDestroy(ev_staged);
        if (ev_free) cudaEventDestroy(ev_free);
        if (ev_inject) cudaEventDestroy(ev_inject);
        if (stage_st) cudaStreamDestroy(stage_st);
        if (h_emb) cudaFreeHost(h_emb);
        if (h_meta) cudaFreeHost(h_meta);
        if (h_out) cudaFreeHost(h_out);
        if (h_conf) cudaFreeHost(h_conf);
        if (h_draw_meta) cudaFreeHost(h_draw_meta);
        if (h_q_ids) cudaFreeHost(h_q_ids);
        if (h_q_p) cudaFreeHost(h_q_p);
        if (h_emb_b) cudaFreeHost(h_emb_b);
        if (h_meta_b) cudaFreeHost(h_meta_b);
        if (h_out_b) cudaFreeHost(h_out_b);
        if (h_conf_b) cudaFreeHost(h_conf_b);
        if (h_draw_b) cudaFreeHost(h_draw_b);
        if (h_q_ids_b) cudaFreeHost(h_q_ids_b);
        if (h_q_p_b) cudaFreeHost(h_q_p_b);
        if (ev0) cudaEventDestroy(ev0);
        if (ev_body) cudaEventDestroy(ev_body);
        if (ev1) cudaEventDestroy(ev1);
        for (cudaEvent_t e : ev_br)
            if (e) cudaEventDestroy(e);
        if (g_body) cudaGraphExecDestroy(g_body);
        for (cudaGraphExec_t e : g_head)
            if (e) cudaGraphExecDestroy(e);
        for (cudaGraphExec_t e : g_head_draw)
            if (e) cudaGraphExecDestroy(e);
        for (int s = 0; s <= kDsparkMaxBatchSlots; ++s) {
            for (cudaGraphExec_t e : g_body_b[s])
                if (e) cudaGraphExecDestroy(e);
            for (cudaGraphExec_t e : g_head_b[s])
                if (e) cudaGraphExecDestroy(e);
            for (cudaGraphExec_t e : g_head_draw_b[s])
                if (e) cudaGraphExecDestroy(e);
        }
        if (br_st) cudaStreamDestroy(br_st);
        if (st) cudaStreamDestroy(st);
    }

    bool alloc(void** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        allocs.push_back(v);
        *p = v;
        return true;
    }
    template <class T>
    bool buf(T*& p, size_t count) {
        return alloc((void**) &p, count * sizeof(T));
    }

    bool upload(const void* src, size_t bytes, void** dst, size_t pad = 0) {
        if (bytes == 0 || !alloc(dst, bytes + pad)) return false;
        return basalt::core::device_copy(*dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool load(const core::FileRange& section, const std::string& ranking, int keep, std::string& err) {
        size_t free0 = 0, free1 = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free0, &total_b);
        const bool ok = read(section, ranking, keep, err);
        basalt::core::gpu_mem_info(&free1, &total_b);
        bytes_taken = free0 > free1 ? (uint64_t) (free0 - free1) : 0;
        return ok;
    }

    // The experts each stage keeps: the ranking's most routed, every one without a ranking that reads.
    std::vector<std::vector<int>> kept_experts(const std::string& ranking, int asked) {
        std::vector<std::pair<int32_t, int32_t>> ranked;
        int64_t slots = 0;
        uint64_t bytes = 0;
        std::string why;
        if (asked > 0 && asked < kExperts) {
            if (ranking.empty() || !platform::file_size(ranking, bytes) || bytes == 0) why = "no ranking at " + ranking;
            else core::read_expert_profile(core::FileRange{ranking, 0, bytes}, kStages, kExperts, ranked, slots, why);
        }
        const int keep = why.empty() && asked > 0 && asked < kExperts ? asked : kExperts;
        kept_note = std::to_string(keep) + " of " + std::to_string(kExperts) + " experts per stage" + (why.empty() ? "" : " (" + why + ")");
        return dspark_kept_experts(ranked, kStages, kExperts, keep);
    }

    bool read(const core::FileRange& section, const std::string& ranking, int keep_asked, std::string& err) {
        std::unique_ptr<GgufFile> g;
        try {
            g = std::make_unique<GgufFile>(section.path, section.offset, section.bytes);
        } catch (const std::exception& e) {
            err = std::string("dspark: ") + e.what();
            return false;
        }
        if (const std::string why = gguf_problem(*g); !why.empty()) {
            err = "dspark: " + why;
            return false;
        }
        // the weights are read in the start's one pass: each upload is an allocation and a queued read of its file range
        core::LoadPlan* reads = main.planning();
        if (reads == nullptr) {
            err = "dspark: the drafter loads only while the model starts";
            return false;
        }
        const int file = reads->file(section.path);
        int dev = 0;
        cudaGetDevice(&dev);
        const auto queue = [&](uint64_t at, size_t bytes, void* dst) {   // file bytes `at` of the section's data to `dst`
            core::LoadItem it;
            it.file = file;
            it.off = section.offset + g->data_start() + at;
            it.bytes = bytes;
            it.dev = dst;
            it.device = dev;
            reads->add(it);
        };
        const auto upload_t = [&](const TensorInfo& t, size_t bytes, void** dst, size_t pad = 0) {
            if (bytes == 0 || !alloc(dst, bytes + pad)) return false;
            queue(t.offset, bytes, *dst);
            return true;
        };
        for (const MetaValue& v : g->get("dflash.target_layers")->items) target_layers.push_back((int) v.u);
        mask_id = (int32_t) g->get("tokenizer.ggml.mask_token_id")->u;

        auto find = [&](const std::string& n) -> const TensorInfo* {
            const TensorInfo* t = g->find(n);
            if (!t) err = "dspark: missing tensor " + n;
            return t;
        };
        // the shared reader has no MXFP4 geometry: 32 elements in 17 bytes
        auto bytes_of = [&](const TensorInfo& t) {
            return t.type == kMxfp4 ? (size_t) (t.elements() / kMxfp4BlockElems) * kMxfp4BlockBytes : (size_t) tensor_payload_bytes(t);
        };
        auto wt = [&](const std::string& n, W& w) {
            const TensorInfo* t = find(n);
            if (!t) return false;
            w.type = (int) t->type;
            return upload_t(*t, bytes_of(*t), &w.p, t->type == kMxfp4 ? kMxfp4Pad : 0);
        };
        auto ft = [&](const std::string& n, float*& p, size_t expect) {
            const TensorInfo* t = find(n);
            if (!t) return false;
            if (t->type != 0 || t->elements() != expect) {
                err = "dspark: " + n + " is not the expected fp32 tensor";
                return false;
            }
            return upload_t(*t, bytes_of(*t), (void**) &p);
        };
        // a stage's kept experts, and their router rows and biases, in ascending order
        const std::vector<std::vector<int>> keep = kept_experts(ranking, keep_asked);
        auto experts_of = [&](const std::string& n, W& w, const std::vector<int>& k) {
            const TensorInfo* t = find(n);
            if (!t) return false;
            w.type = (int) t->type;
            const size_t one = bytes_of(*t) / kExperts;
            if (k.empty() || !alloc(&w.p, one * k.size() + kMxfp4Pad)) return false;
            for (size_t i = 0; i < k.size(); ++i) queue(t->offset + (uint64_t) k[i] * one, one, (uint8_t*) w.p + i * one);
            return true;
        };
        auto rows_of = [&](const std::string& n, float*& p, size_t row_floats, const std::vector<int>& k) {
            const TensorInfo* t = find(n);
            if (!t) return false;
            if (t->type != 0 || t->elements() != row_floats * kExperts) {
                err = "dspark: " + n + " is not the expected fp32 tensor";
                return false;
            }
            const size_t row = row_floats * 4;
            if (k.empty() || !alloc((void**) &p, row * k.size())) return false;
            for (size_t i = 0; i < k.size(); ++i) queue(t->offset + (uint64_t) k[i] * row, row, (uint8_t*) p + i * row);
            return true;
        };
        for (int l = 0; l < kStages; ++l) {
            Stage& s = stage[l];
            const std::string b = "blk." + std::to_string(l) + ".";
            const std::vector<int>& kp = keep[(size_t) l];
            s.n_exp = (int) kp.size();
            bool ok = wt(b + "attn_q_a.weight", s.wq_a) && wt(b + "attn_q_b.weight", s.wq_b) &&
                      wt(b + "attn_kv.weight", s.wkv) && wt(b + "attn_output_a.weight", s.wo_a) &&
                      wt(b + "attn_output_b.weight", s.wo_b) && wt(b + "ffn_gate_shexp.weight", s.sh_gate) &&
                      wt(b + "ffn_up_shexp.weight", s.sh_up) && wt(b + "ffn_down_shexp.weight", s.sh_down) &&
                      experts_of(b + "ffn_gate_exps.weight", s.gate_exps, kp) && experts_of(b + "ffn_up_exps.weight", s.up_exps, kp) &&
                      experts_of(b + "ffn_down_exps.weight", s.down_exps, kp);
            ok = ok && ft(b + "attn_q_a_norm.weight", s.q_norm, 1280) && ft(b + "attn_kv_a_norm.weight", s.kv_norm, 512) &&
                 ft(b + "attn_sinks.weight", s.sinks, 64) && ft(b + "attn_norm.weight", s.attn_norm, kN) &&
                 ft(b + "ffn_norm.weight", s.ffn_norm, kN) && ft(b + "hc_attn_fn.weight", s.hc_attn_fn, 20480 * 24) &&
                 ft(b + "hc_attn_scale.weight", s.hc_attn_scale, 3) && ft(b + "hc_attn_base.weight", s.hc_attn_base, 24) &&
                 ft(b + "hc_ffn_fn.weight", s.hc_ffn_fn, 20480 * 24) && ft(b + "hc_ffn_scale.weight", s.hc_ffn_scale, 3) &&
                 ft(b + "hc_ffn_base.weight", s.hc_ffn_base, 24) && rows_of(b + "ffn_gate_inp.weight", s.router, (size_t) kN, kp) &&
                 rows_of(b + "exp_probs_b.bias", s.router_bias, 1, kp);
            if (!ok) {
                if (err.empty()) err = "dspark: cannot upload stage " + std::to_string(l);
                return false;
            }
            if (s.gate_exps.type != kMxfp4 || s.up_exps.type != kMxfp4 || s.down_exps.type != kMxfp4) {
                err = "dspark: the routed experts are not MXFP4";
                return false;
            }
            if (!buf(s.ring, (size_t) kWindowSlots * kLatent)) {
                err = "dspark: out of device memory";
                return false;
            }
        }
        if (!wt("fc.weight", fc) || !ft("enc.output_norm.weight", enc_norm, kN) || !ft("output_norm.weight", out_norm, kN) ||
            !ft("conf_proj.weight", conf_w, kN + kMarkovR)) {
            if (err.empty()) err = "dspark: cannot upload the heads";
            return false;
        }
        const TensorInfo *t1 = find("markov_w1.weight"), *t2 = find("markov_w2.weight");
        if (!t1 || !t2) return false;
        if (t1->type != 30 || t2->type != 30 || t1->shape[0] != kMarkovR) {
            err = "dspark: the Markov tables are not bf16 rank-256";
            return false;
        }
        if (!upload_t(*t1, bytes_of(*t1), (void**) &w1) || !upload_t(*t2, bytes_of(*t2), (void**) &w2)) {
            err = "dspark: out of device memory (Markov tables)";
            return false;
        }

        // the main model's output matrix (the drafter has none of its own): read in place on the card that runs the
        // head, else copied from that card
        const DevTensor* h = main.tensor("output.weight");
        if (!h) {
            err = "dspark: the main model has no output matrix";
            return false;
        }
        const int head_dev = main.card_device(main.head_card());
        head.type = h->type;
        if (device == head_dev) {
            head.p = h->ptr;
        } else {
            if (!alloc(&head.p, h->bytes)) {
                err = "dspark: out of device memory (output matrix)";
                return false;
            }
            core::LoadItem it;   // copied from the head card once the pass has placed it there
            it.from = (const uint8_t*) h->ptr;
            it.from_device = head_dev;
            it.bytes = h->bytes;
            it.dev = head.p;
            it.device = dev;
            it.count = 0;
            reads->add(it);
        }
        mask_emb.resize(kN);
        if (!main.embedding_row(mask_id, mask_emb.data(), err)) return false;

        // scratch
        const size_t V = (size_t) main.geo().n_vocab;
        // --draft-head exact: no proxy here, so run_head takes the exact native_mmvq (as before 0.7.2's shared q6k_vhead)
        if (!main.tiers().draft_head_exact && device != head_dev && head.type == 14 && kernels::q6k_vhead_supported(kN, (int) V, 1)) {
            const size_t pb = kernels::q6k_vproxy_bytes(kN, (int64_t) V);
            if (pb > 0 && !alloc(&own_vproxy, pb)) {
                own_vproxy = nullptr;
                cudaGetLastError();
            }
        }
        basalt::log::info("basalt deepseek41", "drafter head: %s",
                          main.tiers().draft_head_exact ? "exact (--draft-head exact)"
                          : device == head_dev           ? "proxy q6k_vhead (the head card's)"
                          : own_vproxy                   ? "proxy q6k_vhead (its own copy)"
                                                         : "exact (no room for a proxy copy)");
        float tab[kRopePairs];
        rope_freq_table(RopeParams{}, tab);
        if (!upload(tab, sizeof(tab), (void**) &freq)) return false;
        rope = rope_table_window();
        for (std::vector<int64_t>& rp : ring_pos) rp.assign((size_t) kWindowSlots, -1);
        if (ring_pos.size() > 1 && !buf(store, ring_pos.size() * kStages * (size_t) kWindowSlots * kLatent)) {
            err = "dspark: out of device memory (window stores)";
            return false;
        }
        const int cap_rows = batch_cap * kT;
        const size_t Tn = (size_t) cap_rows * kN;
        const size_t ff = (size_t) kN * target_layers.size();
        const size_t Rows = std::max<size_t>((size_t) cap_rows, kInjectRows);
        bool ok = buf(x, 4 * Tn) && buf(x2, 4 * Tn) && buf(cur, Tn) && buf(normed, Tn) && buf(attn_o, Tn) &&
                  buf(ffn_sum, Tn) && buf(sh_out, Tn) && buf(coef_a, (size_t) cap_rows * kHcCoef) &&
                  buf(coef_f[0], (size_t) cap_rows * kHcCoef) && buf(coef_f[1], (size_t) cap_rows * kHcCoef) &&
                  buf(hc_ws, hc_mixes_workspace_floats(cap_rows)) && buf(rlogits, (size_t) cap_rows * kExperts) &&
                  buf(rw, (size_t) cap_rows * kUsed) && buf(kvraw, Rows * kLatent) &&
                  buf(blockkv, (size_t) cap_rows * kLatent) && buf(qr, (size_t) cap_rows * kAttnQRank) &&
                  buf(q, (size_t) cap_rows * kAttnHeads * kAttnHeadDim) &&
                  buf(attn, (size_t) cap_rows * kAttnHeads * kAttnHeadDim) &&
                  buf(oa, attn_out_scratch_floats(cap_rows)) &&
                  buf(mws, sparse_mqa_workspace_floats(mws_rows, kT) + 64) &&
                  buf(sh_g, (size_t) cap_rows * kFF) && buf(sh_u, (size_t) cap_rows * kFF) &&
                  buf(sh_h, (size_t) cap_rows * kFF) && buf(moe_d, (size_t) cap_rows * kUsed * kN) &&
                  buf(logits, (size_t) cap_rows * V) && buf(col, (size_t) batch_cap * V) &&
                  buf(w1p, (size_t) cap_rows * kMarkovR) && buf(dconf, (size_t) cap_rows) && buf(hcout, Tn) &&
                  buf(feat, kInjectRows * ff) && buf(mainx, kInjectRows * (size_t) kN) &&
                  buf(mainxn, kInjectRows * (size_t) kN);
        const size_t xq_bytes = std::max<size_t>({kernels::native_q8_1_bytes((int) ff, kInjectRows),
                                                   kernels::native_q8_1_bytes(kN, std::max(cap_rows, 8)),
                                                   attn_out_scratch_bytes(cap_rows), 1 << 16});
        ok = ok && alloc(&xq, xq_bytes) && alloc(&xq2, std::max<size_t>(q_path_scratch_bytes(cap_rows), 1 << 16)) &&
             alloc(&sh_q1, kernels::native_q8_1_bytes(kN, cap_rows)) &&
             alloc(&sh_q2, kernels::native_q8_1_bytes(kFF, cap_rows)) &&
             alloc(&moe_hq, kernels::native_q8_1_bytes(cap_rows * kUsed * kFF, 1)) &&
             alloc(&am_ws, argmax_workspace_bytes()) &&
             alloc(&sample_ws, (size_t) batch_cap * dspark_sample_workspace_bytes()) &&
             alloc(&vhead_scratch, kernels::q6k_vhead_scratch_bytes()) &&
             buf(d_draw_meta, (size_t) batch_cap) && buf(d_q_ids, (size_t) cap_rows * kDsparkQMax) &&
             buf(d_q_p, (size_t) cap_rows * kDsparkQMax) && buf(ids, (size_t) cap_rows * kUsed) &&
             buf(dmeta, kMetaInts) && buf(dpos1, kInjectRows) && buf(x_mask, (size_t) 4 * (kT - 1) * kN) &&
             buf(staged, (size_t) kStages * kInjectRows * kLatent) && buf(s_pos, kInjectRows);
        if (batch_cap > 1) {
            ok = ok && alloc(&am_ws_batch, dspark_argmax_batch_workspace_bytes(batch_cap)) &&
                 buf(dmeta_b, (size_t) batch_cap * kMetaUpload) && buf(dpos_b, (size_t) cap_rows) &&
                 buf(dsel_b, (size_t) cap_rows * kT) && buf(dlive_b, (size_t) batch_cap) &&
                 buf(dtok_b, (size_t) batch_cap * (kT + 1));
        }
        if (!ok) {
            err = "dspark: out of device memory (scratch)";
            return false;
        }
        dpos = dmeta;
        dstart = dmeta + kT;
        dn = dmeta + 2 * kT;
        dlim = dmeta + 3 * kT;
        dsel = dmeta + 4 * kT;
        dlive = dmeta + 4 * kT + kT * kT;
        dtok = dlive + 1;
        {
            std::vector<float> rows((size_t) 4 * (kT - 1) * kN);
            for (size_t r = 0; r < (size_t) 4 * (kT - 1); ++r) std::memcpy(rows.data() + r * kN, mask_emb.data(), (size_t) kN * 4);
            if (basalt::core::device_copy(x_mask, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dspark: cannot upload the mask rows";
                return false;
            }
        }
        if (cudaHostAlloc((void**) &h_feat, (size_t) kInjectRows * ff * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_pos, kInjectRows * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_emb, (size_t) kN * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &h_meta, 64 * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h_emb_dev, h_emb, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h_meta_dev, h_meta, 0) != cudaSuccess ||
            cudaHostAlloc((void**) &h_out, 8 * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_conf, 8 * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_draw_meta, sizeof(DsparkDrawMeta), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_ids, (size_t) kT * kDsparkQMax * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_p, (size_t) kT * kDsparkQMax * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
            err = "dspark: cannot allocate pinned staging";
            return false;
        }
        if (batch_cap > 1) {
            if (cudaHostAlloc((void**) &h_emb_b, (size_t) batch_cap * kN * sizeof(float),
                              cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
                cudaHostAlloc((void**) &h_meta_b, (size_t) batch_cap * kMetaUpload * sizeof(int32_t),
                              cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &h_emb_b_dev, h_emb_b, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &h_meta_b_dev, h_meta_b, 0) != cudaSuccess ||
                cudaHostAlloc((void**) &h_out_b, (size_t) batch_cap * (kT + 1) * sizeof(int32_t),
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc((void**) &h_conf_b, (size_t) cap_rows * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc((void**) &h_draw_b, (size_t) batch_cap * sizeof(DsparkDrawMeta),
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc((void**) &h_q_ids_b, (size_t) cap_rows * kDsparkQMax * sizeof(int32_t),
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc((void**) &h_q_p_b, (size_t) cap_rows * kDsparkQMax * sizeof(float),
                              cudaHostAllocPortable) != cudaSuccess) {
                err = "dspark: cannot allocate batched pinned staging";
                return false;
            }
        }
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        if (cudaStreamCreate(&st) != cudaSuccess ||
            cudaStreamCreateWithFlags(&br_st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev_body) != cudaSuccess ||
            cudaEventCreate(&ev1) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_br[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_br[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithPriority(&stage_st, cudaStreamNonBlocking, least) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_staged, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_free, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_inject, cudaEventDisableTiming) != cudaSuccess) {
            err = "dspark: cannot create a stream";
            return false;
        }
        return true;
    }

    // The canonical ring pointer for window `w` at stage `l`: `stage[l].ring` when `w` is live, else `w`'s slice in `store`.
    uint16_t* ring_of(int w, int l) {
        if (w == live) return stage[l].ring;
        const size_t ring = (size_t) kWindowSlots * kLatent;
        return store + ((size_t) w * kStages + l) * ring;
    }

    // The stages' rings hold window `w`'s rows: the live window's go to its store, `w`'s come back from its own.
    void bind(int w) {
        if (w == live) return;
        const size_t ring = (size_t) kWindowSlots * kLatent;
        for (int l = 0; l < kStages; ++l) {
            cudaMemcpyAsync(store + ((size_t) live * kStages + l) * ring, stage[l].ring, ring * 2, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(stage[l].ring, store + ((size_t) w * kStages + l) * ring, ring * 2, cudaMemcpyDeviceToDevice, st);
        }
        live = w;
    }

    // Window latents of n <= kInjectRows positions from their target features `f` (device) and positions `pos`
    // (device): stage l's row of position p goes to rows[l] at slot p % slots.
    void project(const float* f, const int32_t* pos, int n, uint16_t* const* rows, int slots, cudaStream_t s) {
        const size_t ff = (size_t) kN * target_layers.size();
        kernels::native_quantize_q8_1(f, xq, (int) ff, n, s);
        kernels::native_mmvq(fc.type, fc.p, xq, mainx, (int) ff, kN, n, s);
        rms_norm_rows(mainx, enc_norm, n, kN, kEps, mainxn, s);
        kernels::native_quantize_q8_1(mainxn, xq, kN, n, s);
        for (int l = 0; l < kStages; ++l) {
            kernels::native_mmvq(stage[l].wkv.type, stage[l].wkv.p, xq, kvraw, kN, kLatent, n, s);
            dspark_kv_rope(kvraw, stage[l].kv_norm, pos, n, kEps, freq, nullptr, rows[l], slots, s);
        }
    }

    // Window latents of n <= kInjectRows positions from the staged host features into window `w`'s rings.
    void inject_staged(int w, int n) {
        const size_t ff = (size_t) kN * target_layers.size();
        cudaMemcpyAsync(feat, h_feat, (size_t) n * ff * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(dpos1, h_pos, (size_t) n * 4, cudaMemcpyHostToDevice, st);
        uint16_t* const rings[kStages] = {ring_of(w, 0), ring_of(w, 1), ring_of(w, 2)};
        project(feat, dpos1, n, rings, kWindowSlots, st);
    }

    static void after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
        cudaEventRecord(ev, from);
        cudaStreamWaitEvent(to, ev, 0);
    }

    // The block's stages: its inputs (the metadata and the anchor's row, read from the mapped staging by a kernel: copy
    // nodes start a graph late; the mask rows), then every stage over all rows.
    void run_body() {
        dspark_block_inputs(h_meta_dev, kMetaUpload, h_emb_dev, x_mask, kN, kT, dmeta, x, cur, st);
        HcArgs hca;
        hca.n_embd = kN;
        hca.rms_eps = kEps;
        hca.hc_eps = 1e-6f;
        hca.sinkhorn_iters = 20;
        RouterArgs ra;
        ra.n_expert = kExperts;
        ra.n_embd = kN;
        ra.k = kUsed;
        ra.weight_scale = 1.5f;
        for (int l = 0; l < kStages; ++l) {
            const Stage& s = stage[l];
            after(st, br_st, ev_br[0]);
            hc_mixes(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, kT, hca, hc_ws, coef_a, br_st);
            if (l == 0) {
                rms_norm_rows(cur, s.attn_norm, kT, kN, kEps, normed, st);   // cur holds stream 0 of each input row
            } else {
                hc_pre_rms_norm(x, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, kT, kN, kEps, cur, normed, st);
            }
            kernels::native_quantize_q8_1(normed, xq, kN, kT, st);
            after(st, br_st, ev_br[0]);
            kernels::native_mmvq(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, kT, br_st);
            dspark_kv_rope(kvraw, s.kv_norm, dpos, kT, kEps, freq, blockkv, nullptr, 0, br_st);
            QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
            q_path(xq, qw, kT, dpos, rope, xq2, qr, q, st);
            after(br_st, st, ev_br[1]);
            MqaArgs a;
            a.n_tokens = kT;
            a.q = q;
            a.win = s.ring;
            a.win_type = LatentType::F16;
            a.win_cap = kWindowSlots;
            a.win_start = dstart;
            a.win_n = dn;
            a.comp = blockkv;
            a.comp_type = LatentType::F32;
            a.sel = dsel;
            a.n_sel = kT;
            a.comp_limit = dlim;
            a.sinks = s.sinks;
            a.pos = dpos;
            a.rope = rope;
            a.out = attn;
            sparse_mqa(a, mws, st);
            AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type};
            attn_out(attn, ow, kT, xq, oa, attn_o, st);
            hc_post(attn_o, x, coef_a, kHcCoef, kT, kN, x2, st);

            after(st, br_st, ev_br[0]);
            hc_mixes(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, kT, hca, hc_ws, coef_f[l & 1], br_st);
            hc_pre_rms_norm(x2, coef_a, kHcCoef, s.ffn_norm, kT, kN, kEps, cur, normed, st);
            ra.n_expert = s.n_exp;
            router(normed, s.router, s.router_bias, kT, ra, rlogits, ids, rw, st);
            kernels::native_quantize_q8_1(normed, sh_q1, kN, kT, st);   // the routed and the shared experts' input
            after(st, br_st, ev_br[0]);
            // the last stage's routed experts run for the rows the head reads only: its other rows feed nothing
            const int32_t* live = l == kStages - 1 ? dlive : nullptr;
            dspark_moe_gate_up(s.gate_exps.p, s.up_exps.p, kN, kFF, sh_q1, ids, kT, kUsed, 10.f, live, moe_hq, st);
            dspark_moe_down(s.down_exps.p, kFF, kN, moe_hq, ids, kT, kUsed, live, moe_d, st);
            kernels::native_mmvq(s.sh_gate.type, s.sh_gate.p, sh_q1, sh_g, kN, kFF, kT, br_st);
            kernels::native_mmvq(s.sh_up.type, s.sh_up.p, sh_q1, sh_u, kN, kFF, kT, br_st);
            kernels::swiglu_clamped(sh_g, sh_u, 10.f, sh_h, 1, kT * kFF, kT * kFF, br_st);
            kernels::native_quantize_q8_1(sh_h, sh_q2, kFF, kT, br_st);
            kernels::native_mmvq(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, kT, br_st);
            after(br_st, st, ev_br[1]);
            dspark_moe_combine(moe_d, rw, sh_out, kT, kUsed, kN, ffn_sum, st);
            hc_post(ffn_sum, x2, coef_f[l & 1], kHcCoef, kT, kN, x, st);
        }
        // collapse with the last FFN's pre-mix (no head mix), norm
        hc_pre(x, coef_f[(kStages - 1) & 1], kHcCoef, kT, kN, hcout, st);
        rms_norm_rows(hcout, out_norm, kT, kN, kEps, normed, st);
    }

    // The main model's output matrix and the Markov chain over the first `n` rows (row i is biased by the token before
    // it), their tokens and confidences (and proposal distributions when drawing stochastically) to the host.
    void run_head(int n, bool draw_stochastic) {
        const size_t V = (size_t) main.geo().n_vocab;
        kernels::native_quantize_q8_1(normed, xq, kN, n, st);
        // Only read main.head_vproxy() when this drafter lives on the head card; otherwise use own_vproxy or fall back
        // to exact native_mmvq. Draft-only logits are verified against exact target logits (and lossless rejection
        // sampling holds for any valid proposal distribution), so approximate tail logits beneath the Markov bias
        // cannot affect target correctness.
        const void* vp = main.tiers().draft_head_exact ? nullptr
                         : device == main.card_device(main.head_card()) ? main.head_vproxy() : own_vproxy;
        if (vp && vhead_scratch && head.type == 14 && kernels::q6k_vhead_supported(kN, (int) V, n)) {
            kernels::q6k_vhead(vp, head.p, xq, logits, kN, (int) V, n, vhead_scratch, st);
        } else {
            kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, n, st);
        }
        const int32_t* tok0 = dtok;   // [0] = anchor, [i + 1] = the token of row i
        for (int i = 0; i < n; ++i) {
            float* wi = w1p + (size_t) i * kMarkovR;
            dspark_markov_gather(w1, tok0 + i, wi, st);
            after(st, br_st, ev_br[0]);
            dspark_conf(conf_w, hcout + (size_t) i * kN, wi, kN, dconf + i, br_st);
            dspark_markov_bias(w2, wi, logits + (size_t) i * V, (int) V, col, st);
            if (draw_stochastic) {
                dspark_sample_row(col, (int) V, d_draw_meta, i, dtok + i + 1, d_q_ids + (size_t) i * kDsparkQMax,
                                  d_q_p + (size_t) i * kDsparkQMax, sample_ws, st);
            } else {
                argmax_index(col, (int) V, dtok + i + 1, am_ws, st);
            }
        }
        if (n > 0) after(br_st, st, ev_br[1]);
        cudaMemcpyAsync(h_out, dtok + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_conf, dconf, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
        if (draw_stochastic) {
            cudaMemcpyAsync(h_q_ids, d_q_ids, (size_t) n * kDsparkQMax * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_q_p, d_q_p, (size_t) n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
        }
    }

    // Batched stage pre-attention over `S * kT` rows (graph-capturable: independent of per-slot ring pointers).
    void run_stage_pre_attn_batch(int S, int l) {
        const int rows = S * kT;
        const Stage& s = stage[l];
        HcArgs hca;
        hca.n_embd = kN;
        hca.rms_eps = kEps;
        hca.hc_eps = 1e-6f;
        hca.sinkhorn_iters = 20;
        after(st, br_st, ev_br[0]);
        hc_mixes(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, rows, hca, hc_ws, coef_a, br_st);
        if (l == 0) {
            rms_norm_rows(cur, s.attn_norm, rows, kN, kEps, normed, st);
        } else {
            hc_pre_rms_norm(x, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, rows, kN, kEps, cur, normed, st);
        }
        kernels::native_quantize_q8_1(normed, xq, kN, rows, st);
        after(st, br_st, ev_br[0]);
        kernels::native_mmvq(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, rows, br_st);
        dspark_kv_rope(kvraw, s.kv_norm, dpos_b, rows, kEps, freq, blockkv, nullptr, 0, br_st);
        QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
        q_path(xq, qw, rows, dpos_b, rope, xq2, qr, q, st);
        after(br_st, st, ev_br[1]);
    }

    // Batched stage post-attention + FFN over `S * kT` rows (graph-capturable).
    void run_stage_post_ffn_batch(int S, int l) {
        const int rows = S * kT;
        const Stage& s = stage[l];
        HcArgs hca;
        hca.n_embd = kN;
        hca.rms_eps = kEps;
        hca.hc_eps = 1e-6f;
        hca.sinkhorn_iters = 20;
        RouterArgs ra;
        ra.n_expert = s.n_exp;
        ra.n_embd = kN;
        ra.k = kUsed;
        ra.weight_scale = 1.5f;
        AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type};
        attn_out(attn, ow, rows, xq, oa, attn_o, st);
        hc_post(attn_o, x, coef_a, kHcCoef, rows, kN, x2, st);

        after(st, br_st, ev_br[0]);
        hc_mixes(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, rows, hca, hc_ws, coef_f[l & 1], br_st);
        hc_pre_rms_norm(x2, coef_a, kHcCoef, s.ffn_norm, rows, kN, kEps, cur, normed, st);
        router(normed, s.router, s.router_bias, rows, ra, rlogits, ids, rw, st);
        kernels::native_quantize_q8_1(normed, sh_q1, kN, rows, st);
        after(st, br_st, ev_br[0]);
        const int32_t* live_ptr = l == kStages - 1 ? dlive_b : nullptr;
        const int live_stride = l == kStages - 1 ? kT : 0;
        dspark_moe_gate_up(s.gate_exps.p, s.up_exps.p, kN, kFF, sh_q1, ids, rows, kUsed, 10.f, live_ptr, moe_hq, st,
                           live_stride);
        dspark_moe_down(s.down_exps.p, kFF, kN, moe_hq, ids, rows, kUsed, live_ptr, moe_d, st, live_stride);
        kernels::native_mmvq(s.sh_gate.type, s.sh_gate.p, sh_q1, sh_g, kN, kFF, rows, br_st);
        kernels::native_mmvq(s.sh_up.type, s.sh_up.p, sh_q1, sh_u, kN, kFF, rows, br_st);
        kernels::swiglu_clamped(sh_g, sh_u, 10.f, sh_h, 1, rows * kFF, rows * kFF, br_st);
        kernels::native_quantize_q8_1(sh_h, sh_q2, kFF, rows, br_st);
        kernels::native_mmvq(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, rows, br_st);
        after(br_st, st, ev_br[1]);
        dspark_moe_combine(moe_d, rw, sh_out, rows, kUsed, kN, ffn_sum, st);
        hc_post(ffn_sum, x2, coef_f[l & 1], kHcCoef, rows, kN, x, st);
    }

    // One of the four graph-captured body segments around the three per-stage ragged sparse_mqa_batch launches.
    void run_body_batch_seg(int S, int seg) {
        const int rows = S * kT;
        if (seg == 0) {
            dspark_block_inputs_batch(h_meta_b_dev, kMetaUpload, S, h_emb_b_dev, x_mask, kN, kT, dmeta_b, dpos_b,
                                      dsel_b, dlive_b, dtok_b, x, cur, st);
            run_stage_pre_attn_batch(S, 0);
        } else if (seg < kStages) {
            run_stage_post_ffn_batch(S, seg - 1);
            run_stage_pre_attn_batch(S, seg);
        } else {
            run_stage_post_ffn_batch(S, kStages - 1);
            hc_pre(x, coef_f[(kStages - 1) & 1], kHcCoef, rows, kN, hcout, st);
            rms_norm_rows(hcout, out_norm, rows, kN, kEps, normed, st);
        }
    }

    // Ragged multi-window sparse MQA for stage `l` over `S` active windows without moving rings.
    void run_mqa_batch(int S, int l, const DsparkBatchItem* items) {
        MqaBatchArgs a;
        a.n_rows = S * kT;
        a.n_segs = S;
        a.pos_stride = kT;
        a.win_cap = kWindowSlots;
        a.win_type = LatentType::F16;
        a.comp_type = LatentType::F32;
        a.n_sel = kT;
        a.q = q;
        a.sel = dsel_b;
        a.sinks = stage[l].sinks;
        a.qpos = dpos_b;
        a.rope = rope;
        a.out = attn;
        for (int s = 0; s < S; ++s) {
            a.seg[s].win = ring_of(items[s].window, l);
            a.seg[s].comp = blockkv + (size_t) s * kT * kLatent;
            a.seg[s].dpos = dmeta_b + (size_t) s * kMetaUpload;
            for (int t = 0; t < kT; ++t) {
                a.row_seg[s * kT + t] = (uint8_t) s;
                a.row_local[s * kT + t] = (uint8_t) t;
            }
        }
        sparse_mqa_batch(a, mws_rows, mws, st);
    }

    // Batched LM head + Markov chain + confidence + argmax/sample over `S` slots and `n` draft steps.
    void run_head_batch(int S, int n, bool draw_stochastic) {
        const size_t V = (size_t) main.geo().n_vocab;
        const int total_n = S * n;
        const float* head_in = normed;
        if (n < kT) {
            dspark_compact_rows(normed, S, kT, n, kN, cur, st);
            head_in = cur;
        }
        kernels::native_quantize_q8_1(head_in, xq, kN, total_n, st);
        const void* vp = main.tiers().draft_head_exact ? nullptr
                         : device == main.card_device(main.head_card()) ? main.head_vproxy() : own_vproxy;
        if (vp && vhead_scratch && head.type == 14 && kernels::q6k_vhead_supported(kN, (int) V, 1)) {
            const size_t xrow = kernels::native_q8_1_bytes(kN, 1);
            for (int c = 0; c < total_n; c += 8) {
                const int nc = std::min(8, total_n - c);
                kernels::q6k_vhead(vp, head.p, (const char*) xq + (size_t) c * xrow, logits + (size_t) c * V, kN,
                                   (int) V, nc, vhead_scratch, st);
            }
        } else {
            kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, total_n, st);
        }
        for (int i = 0; i < n; ++i) {
            float* wi = w1p + (size_t) i * S * kMarkovR;
            dspark_markov_gather_batch(w1, dtok_b, kT + 1, i, S, wi, st);
            after(st, br_st, ev_br[0]);
            dspark_conf_batch(conf_w, hcout, kT, i, wi, kN, S, kT, dconf, br_st);
            dspark_markov_bias_batch(w2, wi, logits, (int) V, S, n, i, col, st);
            if (draw_stochastic) {
                dspark_sample_batch(col, (int) V, d_draw_meta, i, S, dtok_b, kT + 1, n, d_q_ids, d_q_p, sample_ws, st);
            } else {
                dspark_argmax_batch(col, (int) V, S, dtok_b, kT + 1, i + 1, am_ws_batch, st);
            }
        }
        if (n > 0) after(br_st, st, ev_br[1]);
        cudaMemcpyAsync(h_out_b, dtok_b, (size_t) S * (kT + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_conf_b, dconf, (size_t) S * kT * sizeof(float), cudaMemcpyDeviceToHost, st);
        if (draw_stochastic) {
            cudaMemcpyAsync(h_q_ids_b, d_q_ids, (size_t) total_n * kDsparkQMax * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_q_p_b, d_q_p, (size_t) total_n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
        }
    }

    // Captures `body` into `exec` once, then launches the instance.
    template <class F>
    bool launch(cudaGraphExec_t& exec, F&& body, std::string& err) {
        if (!exec) {
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                err = "dspark: cannot begin a graph capture";
                return false;
            }
            body();
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(st, &g);
            const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
            if (g) cudaGraphDestroy(g);
            if (ci != cudaSuccess) {
                err = std::string("dspark: graph capture: ") + cudaGetErrorString(ci);
                return false;
            }
        }
        if (cudaGraphLaunch(exec, st) != cudaSuccess) {
            err = "dspark: graph launch failed";
            return false;
        }
        return true;
    }
};

DsparkDrafter::DsparkDrafter(std::unique_ptr<Impl> i) : p_(std::move(i)) {}

DsparkDrafter::~DsparkDrafter() {
    const Impl& d = *p_;
    if (d.blocks == 0) return;
    basalt::log::info("basalt deepseek41", "drafter: %lld blocks, %.2f ms each (stages %.2f, head %.2f)", (long long) d.blocks,
                      (d.ms_body + d.ms_head) / (double) d.blocks, d.ms_body / (double) d.blocks, d.ms_head / (double) d.blocks);
}

std::vector<std::vector<int>> dspark_kept_experts(const std::vector<std::pair<int32_t, int32_t>>& ranked, int stages, int experts,
                                                  int keep) {
    std::vector<std::vector<int>> out((size_t) stages);
    std::vector<uint8_t> taken((size_t) stages * (size_t) experts, 0);
    const auto take = [&](int s, int e) {
        if (s < 0 || s >= stages || e < 0 || e >= experts || (int) out[(size_t) s].size() >= keep) return;
        uint8_t& t = taken[(size_t) s * (size_t) experts + (size_t) e];
        if (t) return;
        t = 1;
        out[(size_t) s].push_back(e);
    };
    for (const auto& [s, e] : ranked) take(s, e);
    for (int s = 0; s < stages; ++s) {
        for (int e = 0; e < experts; ++e) take(s, e);
        std::sort(out[(size_t) s].begin(), out[(size_t) s].end());
    }
    return out;
}

std::unique_ptr<DsparkDrafter> DsparkDrafter::create(const DsModel& main, int device, const std::string& ranking, int keep,
                                                     int windows, std::string& err) {
    core::OnDevice g(device);
    auto i = std::make_unique<Impl>(main);
    i->device = device;
    const int n_win = std::max(windows, 1);
    i->ring_pos.resize((size_t) n_win);
    i->batch_cap = std::clamp(n_win, 1, kDsparkMaxBatchSlots);
    i->mws_rows = std::min(i->batch_cap * kT, 20);
    try {
        if (!i->load(main.pack().dspark, ranking, keep, err)) return nullptr;
    } catch (const std::exception& e) {
        err = std::string("dspark: ") + e.what();
        return nullptr;
    }
    return std::unique_ptr<DsparkDrafter>(new DsparkDrafter(std::move(i)));
}

int DsparkDrafter::feature_floats() const { return kN * (int) p_->target_layers.size(); }
int DsparkDrafter::feature_slot(int il) const {
    for (size_t k = 0; k < p_->target_layers.size(); ++k)
        if (p_->target_layers[k] == il) return (int) k;
    return -1;
}
int DsparkDrafter::device() const { return p_->device; }
uint64_t DsparkDrafter::device_bytes() const { return p_->bytes_taken; }
const std::string& DsparkDrafter::kept() const { return p_->kept_note; }

int DsparkDrafter::open_window() { return p_->opened < (int) p_->ring_pos.size() ? p_->opened++ : -1; }

void DsparkDrafter::forget_from(int w, int64_t pos) {
    for (int64_t& rp : p_->ring_pos[(size_t) w])
        if (rp >= pos) rp = -1;
}

void DsparkDrafter::reset(int w) { std::fill(p_->ring_pos[(size_t) w].begin(), p_->ring_pos[(size_t) w].end(), -1); }

bool DsparkDrafter::inject(int w, int64_t pos0, int n_rows, const float* features, std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    try {
        const size_t ff = (size_t) feature_floats();
        for (int r = 0; r < n_rows; r += kInjectRows) {
            const int n = std::min(kInjectRows, n_rows - r);
            core::window_sync::host_sync(d.st);   // the staging is reused
            std::memcpy(d.h_feat, features + (size_t) r * ff, (size_t) n * ff * 4);
            for (int j = 0; j < n; ++j) {
                const int64_t p = pos0 + r + j;
                d.h_pos[j] = (int32_t) p;
                ring_pos[(size_t) (p % kWindowSlots)] = p;
            }
            d.inject_staged(w, n);
        }
    } catch (const std::exception& e) {
        err = std::string("dspark inject: ") + e.what();
        return false;
    }
    return true;
}

bool DsparkDrafter::inject_device(int w, int64_t pos0, int n_rows, const float* dev_features, void* ready_stream,
                                  std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (w < 0 || (size_t) w >= d.ring_pos.size()) {
        err = "dspark inject_device: window out of range";
        return false;
    }
    if (n_rows < 1) return true;
    std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    if (ready_stream) {
        if (cudaEventRecord(d.ev_inject, (cudaStream_t) ready_stream) != cudaSuccess ||
            cudaStreamWaitEvent(d.st, d.ev_inject, 0) != cudaSuccess) {
            err = "dspark inject_device: cannot order stream dependency";
            return false;
        }
    }
    uint16_t* const rings[kStages] = {d.ring_of(w, 0), d.ring_of(w, 1), d.ring_of(w, 2)};
    const size_t ff = (size_t) feature_floats();
    try {
        for (int r = 0; r < n_rows; r += kInjectRows) {
            const int n = std::min(kInjectRows, n_rows - r);
            dspark_fill_positions(d.dpos1, pos0 + r, n, d.st);
            d.project(dev_features + (size_t) r * ff, d.dpos1, n, rings, kWindowSlots, d.st);
            for (int j = 0; j < n; ++j) {
                const int64_t p = pos0 + r + j;
                ring_pos[(size_t) (p % kWindowSlots)] = p;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("dspark inject_device: ") + e.what();
        return false;
    }
    if (cudaEventRecord(d.ev_staged, d.st) != cudaSuccess) {
        err = "dspark inject_device: cannot record completion event";
        return false;
    }
    d.staging_used = true;
    return true;
}

bool DsparkDrafter::stage(int w, int64_t pos0, int n_rows, const float* features, void* ready, std::string& err) {
    Impl& d = *p_;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev != d.device || n_rows < 1 || n_rows > kInjectRows) return false;
    // the staging reuses the block's scratch: it starts after the drafter stream's last work
    if (cudaEventRecord(d.ev_free, d.st) != cudaSuccess || cudaStreamWaitEvent(d.stage_st, d.ev_free, 0) != cudaSuccess ||
        cudaStreamWaitEvent(d.stage_st, (cudaEvent_t) ready, 0) != cudaSuccess) {
        err = "dspark stage: cannot order the staging";
        return false;
    }
    uint16_t* const rows[kStages] = {d.staged, d.staged + (size_t) kInjectRows * kLatent, d.staged + (size_t) 2 * kInjectRows * kLatent};
    try {
        dspark_fill_positions(d.s_pos, pos0, n_rows, d.stage_st);
        d.project(features, d.s_pos, n_rows, rows, kInjectRows, d.stage_st);
    } catch (const std::exception& e) {
        err = std::string("dspark stage: ") + e.what();
        return false;
    }
    // the drafter stream's later work (the commit, an inject, a block) shares the scratch: it runs after the staging
    if (cudaEventRecord(d.ev_staged, d.stage_st) != cudaSuccess || cudaStreamWaitEvent(d.st, d.ev_staged, 0) != cudaSuccess) {
        err = "dspark stage: cannot order its end";
        return false;
    }
    d.staged_w = w;
    d.staged_pos0 = pos0;
    d.staged_n = n_rows;
    d.staging_used = true;
    return true;
}

bool DsparkDrafter::commit(int w, int64_t pos0, int n_rows, std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (d.staged_w != w || d.staged_pos0 != pos0 || n_rows > d.staged_n) return false;
    d.staged_w = -1;
    if (n_rows < 1) return true;
    std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    try {
        dspark_commit_rows(d.staged, kInjectRows, d.ring_of(w, 0), d.ring_of(w, 1), d.ring_of(w, 2), kWindowSlots, pos0,
                           n_rows, d.st);
    } catch (const std::exception& e) {
        err = std::string("dspark commit: ") + e.what();
        return false;
    }
    for (int j = 0; j < n_rows; ++j) ring_pos[(size_t) ((pos0 + j) % kWindowSlots)] = pos0 + j;
    return true;
}

void DsparkDrafter::after_staging(void* stream) {
    if (p_->staging_used) cudaStreamWaitEvent((cudaStream_t) stream, p_->ev_staged, 0);
}

bool DsparkDrafter::draft_begin(int w, int32_t anchor, int64_t pos, int n_out, std::string& err,
                                const DsparkDrawMeta* draw) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (w < 0 || (size_t) w >= d.ring_pos.size()) {
        err = "dspark draft: window out of range";
        return false;
    }
    const std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    n_out = std::clamp(n_out, 1, kT);
    // An abandoned block may still be reading the mapped host staging on d.st.
    if (d.block_live) {
        const cudaError_t se = cudaStreamSynchronize(d.st);
        d.block_live = false;
        if (se != cudaSuccess) {
            err = std::string("dspark draft: ") + cudaGetErrorString(se);
            return false;
        }
    }
    try {
        // the block's host inputs: the anchor's embedding (the block copies it into the four hyper-connection streams),
        // then the index arrays (the last block, which read them, has ended; an inject before this block may still run)
        if (!d.main.embedding_row(anchor, d.h_emb, err)) return false;
        // the window is the run of positions before `pos` the rings hold
        int64_t start = pos;
        while (start > 0 && pos - start < kDsparkWindow && ring_pos[(size_t) ((start - 1) % kWindowSlots)] == start - 1) --start;
        int32_t* m = d.h_meta;
        for (int t = 0; t < kT; ++t) {
            m[t] = (int32_t) (pos + t);
            m[kT + t] = (int32_t) start;
            m[2 * kT + t] = (int32_t) (pos - start);
            m[3 * kT + t] = kT;
            for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
        }
        m[4 * kT + kT * kT] = n_out;
        m[4 * kT + kT * kT + 1] = anchor;
        const bool stochastic = draw != nullptr && draw->temperature > 0.0f;
        d.bind(w);
        if (stochastic) {
            *d.h_draw_meta = *draw;
            if (cudaMemcpyAsync(d.d_draw_meta, d.h_draw_meta, sizeof(DsparkDrawMeta), cudaMemcpyHostToDevice, d.st) !=
                cudaSuccess) {
                err = "dspark draft: cannot upload draw meta";
                return false;
            }
        }
        if (d.own_vproxy && !d.own_vproxy_packed) {
            kernels::q6k_vproxy_pack(d.head.p, kN, (int64_t) d.main.geo().n_vocab, d.own_vproxy, d.st);
            d.own_vproxy_packed = true;
        }
        cudaEventRecord(d.ev0, d.st);
        if (!d.launch(d.g_body, [&] { d.run_body(); }, err)) return false;
        cudaEventRecord(d.ev_body, d.st);
        cudaGraphExec_t& head_g = stochastic ? d.g_head_draw[n_out] : d.g_head[n_out];
        if (!d.launch(head_g, [&] { d.run_head(n_out, stochastic); }, err)) return false;
        cudaEventRecord(d.ev1, d.st);
        d.block_live = true;
        d.block_drawn = stochastic;
        d.block_pos = pos;
        d.block_anchor = anchor;
        d.n_out = n_out;
    } catch (const std::exception& e) {
        err = std::string("dspark draft: ") + e.what();
        return false;
    }
    return true;
}

bool DsparkDrafter::draft_end(DsparkDraft& out, std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (!d.block_live) {
        err = "dspark draft: no block was started";
        return false;
    }
    d.block_live = false;
    const cudaError_t e = cudaStreamSynchronize(d.st);
    if (e != cudaSuccess) {
        err = std::string("dspark draft: ") + cudaGetErrorString(e);
        return false;
    }
    float body = 0, all = 0;
    cudaEventElapsedTime(&body, d.ev0, d.ev_body);
    cudaEventElapsedTime(&all, d.ev0, d.ev1);
    ++d.blocks;
    d.ms_body += body;
    d.ms_head += all - body;
    out.n = d.n_out;
    out.drawn = d.block_drawn;
    out.pos = d.block_pos;
    out.anchor = d.block_anchor;
    for (int i = 0; i < d.n_out; ++i) {
        out.token[i] = d.h_out[i];
        out.conf[i] = d.h_conf[i];
        if (d.block_drawn) {
            std::memcpy(out.q_ids[i], d.h_q_ids + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(int32_t));
            std::memcpy(out.q_p[i], d.h_q_p + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(float));
        }
    }
    return true;
}

bool DsparkDrafter::draft_batch(const DsparkBatchItem* items, int count, DsparkDraft* out, std::string& err) {
    if (count <= 0) return true;
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (d.block_live) {
        const cudaError_t se = cudaStreamSynchronize(d.st);
        d.block_live = false;
        if (se != cudaSuccess) {
            err = std::string("dspark draft_batch: ") + cudaGetErrorString(se);
            return false;
        }
    }
    try {
        if (d.own_vproxy && !d.own_vproxy_packed) {
            kernels::q6k_vproxy_pack(d.head.p, kN, (int64_t) d.main.geo().n_vocab, d.own_vproxy, d.st);
            d.own_vproxy_packed = true;
        }
        for (int base = 0; base < count; ) {
            const int S = std::min(d.batch_cap, count - base);
            if (S == 1) {
                const DsparkBatchItem& it = items[base];
                if (!draft_begin(it.window, it.anchor, it.pos, it.n_out, err, it.draw) || !draft_end(out[base], err))
                    return false;
                base += 1;
                continue;
            }
            int max_n = 1;
            bool any_stochastic = false;
            int n_outs[kDsparkMaxBatchSlots] = {};
            for (int s = 0; s < S; ++s) {
                const DsparkBatchItem& it = items[base + s];
                if (it.window < 0 || (size_t) it.window >= d.ring_pos.size()) {
                    err = "dspark draft_batch: window out of range";
                    return false;
                }
                const int no = std::clamp(it.n_out, 1, kT);
                n_outs[s] = no;
                if (no > max_n) max_n = no;
                if (it.draw && it.draw->temperature > 0.0f) any_stochastic = true;
                if (!d.main.embedding_row(it.anchor, d.h_emb_b + (size_t) s * kN, err)) return false;
                const std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) it.window];
                int64_t start = it.pos;
                while (start > 0 && it.pos - start < kDsparkWindow &&
                       ring_pos[(size_t) ((start - 1) % kWindowSlots)] == start - 1)
                    --start;
                int32_t* m = d.h_meta_b + (size_t) s * kMetaUpload;
                for (int t = 0; t < kT; ++t) {
                    m[t] = (int32_t) (it.pos + t);
                    m[kT + t] = (int32_t) start;
                    m[2 * kT + t] = (int32_t) (it.pos - start);
                    m[3 * kT + t] = kT;
                    for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
                }
                m[4 * kT + kT * kT] = no;
                m[4 * kT + kT * kT + 1] = it.anchor;
            }
            if (any_stochastic) {
                for (int s = 0; s < S; ++s) {
                    const DsparkBatchItem& it = items[base + s];
                    if (it.draw && it.draw->temperature > 0.0f) {
                        d.h_draw_b[s] = *it.draw;
                    } else {
                        d.h_draw_b[s] = DsparkDrawMeta{};
                        d.h_draw_b[s].top_k = 1;
                        d.h_draw_b[s].temperature = 0.0f;
                    }
                }
                if (cudaMemcpyAsync(d.d_draw_meta, d.h_draw_b, (size_t) S * sizeof(DsparkDrawMeta),
                                    cudaMemcpyHostToDevice, d.st) != cudaSuccess) {
                    err = "dspark draft_batch: cannot upload draw meta";
                    return false;
                }
            }
            cudaEventRecord(d.ev0, d.st);
            if (!d.launch(d.g_body_b[S][0], [&] { d.run_body_batch_seg(S, 0); }, err)) return false;
            d.run_mqa_batch(S, 0, items + base);
            if (!d.launch(d.g_body_b[S][1], [&] { d.run_body_batch_seg(S, 1); }, err)) return false;
            d.run_mqa_batch(S, 1, items + base);
            if (!d.launch(d.g_body_b[S][2], [&] { d.run_body_batch_seg(S, 2); }, err)) return false;
            d.run_mqa_batch(S, 2, items + base);
            if (!d.launch(d.g_body_b[S][3], [&] { d.run_body_batch_seg(S, 3); }, err)) return false;
            cudaEventRecord(d.ev_body, d.st);
            cudaGraphExec_t& head_g = any_stochastic ? d.g_head_draw_b[S][max_n] : d.g_head_b[S][max_n];
            if (!d.launch(head_g, [&] { d.run_head_batch(S, max_n, any_stochastic); }, err)) return false;
            cudaEventRecord(d.ev1, d.st);
            const cudaError_t se = cudaStreamSynchronize(d.st);
            if (se != cudaSuccess) {
                err = std::string("dspark draft_batch: ") + cudaGetErrorString(se);
                return false;
            }
            float body = 0, all = 0;
            cudaEventElapsedTime(&body, d.ev0, d.ev_body);
            cudaEventElapsedTime(&all, d.ev0, d.ev1);
            d.blocks += S;
            d.ms_body += body;
            d.ms_head += all - body;
            for (int s = 0; s < S; ++s) {
                const DsparkBatchItem& it = items[base + s];
                DsparkDraft& o = out[base + s];
                const int no = n_outs[s];
                const bool slot_drawn = it.draw != nullptr && it.draw->temperature > 0.0f;
                o.n = no;
                o.drawn = slot_drawn;
                o.pos = it.pos;
                o.anchor = it.anchor;
                const int32_t* tok_row = d.h_out_b + (size_t) s * (kT + 1) + 1;
                const float* conf_row = d.h_conf_b + (size_t) s * kT;
                for (int i = 0; i < no; ++i) {
                    o.token[i] = tok_row[i];
                    o.conf[i] = conf_row[i];
                    if (slot_drawn) {
                        const size_t q_off = ((size_t) s * max_n + i) * kDsparkQMax;
                        std::memcpy(o.q_ids[i], d.h_q_ids_b + q_off, (size_t) kDsparkQMax * sizeof(int32_t));
                        std::memcpy(o.q_p[i], d.h_q_p_b + q_off, (size_t) kDsparkQMax * sizeof(float));
                    }
                }
            }
            base += S;
        }
    } catch (const std::exception& e) {
        err = std::string("dspark draft_batch: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
