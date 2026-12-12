// src/models/llama/adapter.cpp - the plain-llama adapter (LlamaForCausalLM dense: Nanbeige4.3-33B): registers the
// architecture, reads its pack into the shared dense stack (every layer a standard grouped-query attention layer with
// a dense SwiGLU FFN) and hands out its sessions. A simplification of src/models/qwen35/adapter.cpp, each difference
// a plain-llama fact: one card (no peer hooks, no layer split, no prompt stage), no routed experts, no vision, no
// drafter weights yet (the detection stays, for the packs that carry MTP or DFlash layers), attention heads 128 wide
// with no gate half, and no q/k norm tensors: the layers pass null norms and the kernel hands q and k to the rope
// exactly as the projections made them (the checkpoint trains none; HF's LlamaAttention normalizes neither).
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/llama/adapter.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/log.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/glm_forms.hpp"
#include "models/llama/meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace basalt::models::llama {
namespace {

// --vram-reserve-mib on this model: given as it is, none when unset (program/flag_rules.hpp)
program::VramReserve vram_reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kLlamaReserve.mib, 0);
}

// The device bytes a weight takes: its payload in its card's weight block, 256-byte aligned (load_weights carves every
// tensor from one allocation per card, so the planner counts exactly what the load takes).
uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

// Whether the load places tensor `name` on a card: the layers [lo, hi), and with lo == 0 the head and the drafter in use.
bool on_card(const std::string& name, const dense::Options& o, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && (name.starts_with("output") || (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")) ||
                       (o.drafter == dense::Drafter::Mtp && name.starts_with("mtp.")));
}

// The dense stack's options for a run of these flags (the drafter the pack carries, when drafting).
dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, const std::string& kv,
                           int64_t kv_resident) {
    const auto has = [&](const char* name) {
        for (const TensorInfo& t : gg.tensors())
            if (t.name == name) return true;
        return false;
    };
    // the pack's drafter layers, when one is carried (the published pack carries none; the detection stays so a pack
    // with mtp.fc.weight or dflash.fc.0.weight drafts as soon as its weights are read)
    const bool has_mtp = has("mtp.fc.weight");
    const bool block = draft && has("dflash.fc.0.weight"), mtp = draft && !block && has_mtp;
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = spec;
    o.draft = draft;
    o.drafter = block ? dense::Drafter::Block : mtp ? dense::Drafter::Mtp : dense::Drafter::None;
    o.kv_int8 = kv == "int8" || kv == "nvfp4";
    o.kv_fp4 = kv == "nvfp4";
    o.kv_k8v5 = kv == "k8v5";
    o.kv_resident = kv_resident;
    o.arch = "llama";
    return o;
}

// The pack's weight bytes of each layer (its blk.N tensors), the one figure the server's weight map shares.
std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers) {
    std::vector<uint64_t> layer((size_t) n_layers, 0);
    for (const TensorInfo& t : gg.tensors()) {
        if (!t.name.starts_with("blk.")) continue;
        const int il = std::atoi(t.name.c_str() + 4);
        if (il >= 0 && il < n_layers) layer[(size_t) il] += weight_bytes(t);
    }
    return layer;
}

class Loaded final : public model::LoadedModel {
public:
    ~Loaded() override {
        model_.reset();
        for (auto& [dev, b] : blocks_) {
            const core::OnDevice on(dev);
            cudaFree(b.base);
        }
        if (embd_) cudaFreeHost(embd_);
        if (embd_dev_) {
            const core::OnDevice on(embd_dev_id_);
            cudaFree(embd_dev_);
        }
    }

    const model::ModelDesc& desc() const override { return desc_; }

    // The weights and the model are planned, the sessions made in attach().
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        std::string err;
        if (req.paths.empty()) return {model::Status::Error, "llama: no model path"};
        program::log_vram_reserve("basalt llama", vram_reserve(req));
        if (!plan_load(req, reads, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        if (std::string err; !dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
        const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
        for (int i = 0; i < std::max(req.sessions, 1); ++i) {
            std::string err;
            // with the KV pool a slot costs nothing idle: slots past the first are made while the pool still holds one
            // conversation of the whole context (running slots are admitted by its pages)
            if (i > 0 && !dense::room_for_session(*model_, reserve)) {
                basalt::log::info("basalt llama", "%d slots of %d: the next would leave the KV pool short of one conversation "
                                  "of the whole context", i, req.sessions);
                break;
            }
            std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
            if (!s) return {model::Status::Error, err};
            sessions.push_back(std::move(s));
        }
        if (std::string err; !dense::size_kv_pool(*model_, reserve, err))
            return {model::Status::Error, err};
        return {};
    }

private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
        const std::string& path = req.paths.front();
        const GgufFile gg(path);
        desc_ = describe_meta(gg);
        dense::Geometry g = geometry(gg, err);
        if (!err.empty()) return false;
        // the rope scaling of the run (rope_flags.hpp): the model's own base and trained context, the pack's keys, the flags
        g.rope.scaling.freq_base = g.rope.theta;
        g.rope.scaling.orig_ctx = (double) (g.context_length > 0 ? g.context_length : 262144);
        if (!model::resolve_rope_scaling(req.rope, model::rope_keys(gg, "llama"), req.max_context, "basalt llama", g.rope.scaling,
                                         err)) {
            err = "llama: " + err;
            return false;
        }
        g.rope.theta = (float) g.rope.scaling.freq_base;
        // the longest context: the trained one, or as far as the scaling stretches it
        const int64_t longest = g.rope.scaling.type == kernels::RopeScalingType::None
                                    ? g.context_length
                                    : (int64_t) (g.rope.scaling.orig_ctx / g.rope.scaling.freq_scale());
        if (longest > 0 && req.max_context > longest) {
            err = "llama: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
                  std::to_string((long long) longest) +
                  (g.rope.scaling.type == kernels::RopeScalingType::None ? " (--rope-scaling yarn --rope-scale F extends it)"
                                                                         : " with this rope scaling");
            return false;
        }
        for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
        dense::Options o = run_options(gg, req.max_context, req.sessions, req.spec, req.draft, req.kv, req.kv_resident);
        // the quantized caches need 256-wide heads (the gate kernels read 256); plain llama's heads are 128
        if (o.kv_fp4 || o.kv_k8v5) {
            err = "llama: --kv " + std::string(o.kv_fp4 ? "nvfp4" : "k8v5") + " needs 256-wide heads; llama heads are 128";
            return false;
        }
        // one card (gpu_modes {0, 0, 0}): every cell comes from the KV pool (dense::Options::kv_pool) unless
        // --kv-resident keeps cells of its own
        o.kv_pool = req.kv_pool && o.kv_resident == 0;
        plan_file_ = plan_.file(path);
        dense::Weights w;
        const int H = g.n_embd;
        // The token embedding: page-locked RAM when it can be pinned, VRAM otherwise (a row lookup per token reads it
        // from wherever it lies); the load reads it in the start's one pass like every other weight.
        const TensorInfo* te = need(gg, "token_embd.weight", kTypeBf16, (int64_t) H * g.n_vocab, err);
        if (!te) return false;
        const uint64_t embd_bytes = tensor_payload_bytes(*te);
        core::LoadItem embd_it;
        embd_it.file = plan_file_;
        embd_it.off = gg.data_start() + te->offset;
        embd_it.bytes = embd_bytes;
        core::MappedTable embd;
        {
            int main_dev = 0;
            if (!req.gpus.cards.empty()) main_dev = req.gpus.cards[0].device;
            else (void) cudaGetDevice(&main_dev);
            const core::OnDevice on(main_dev);
            auto alloc_embd = [&](uint64_t b) -> void* {
                void* p = nullptr;
                if (cudaMalloc(&p, b) != cudaSuccess) return nullptr;
                embd_dev_ = p;
                return p;
            };
            if (!core::alloc_mapped_or_vram(embd_bytes, embd_it, "basalt llama", "the token embedding", alloc_embd, embd, err))
                return false;
        }
        embd_ = embd.host;
        embd_dev_id_ = embd.device;
        plan_.add(embd_it);
        w.embd = static_cast<const uint16_t*>(embd.dev);
        // the layers' and the head's weights in one block on the main card
        if (!reserve_block(gg, o, 0, g.n_layers, err)) return false;
        w.out_norm = floats(gg, "output_norm.weight", H, err);
        if (!w.out_norm || !linear(gg, "output", g.n_vocab, H, w.head, err)) return false;
        for (int il = 0; il < g.n_layers; ++il) {
            dense::Layer L;
            if (!layer(gg, g, il, L, err)) return false;
            w.layers.push_back(L);
        }
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        basalt::log::info("basalt llama", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in %s; "
                          "%.2f GiB free", n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) embd_bytes / 1073741824.0,
                          embd_ ? "page-locked RAM" : "VRAM", (double) free_b / 1073741824.0);
        o.host_embedding_bytes = embd_ ? embd_bytes : 0;
        o.gpu_weight_bytes = dev_bytes_ + (embd_dev_ ? embd_bytes : 0);
        o.layer_bytes = layer_weights(gg, g.n_layers);
        // with the KV pool a session holds no cells and the slots are made as the memory allows (attach): one slot and one
        // conversation of the whole context must fit
        const bool mtp = o.drafter == dense::Drafter::Mtp;
        const uint64_t full_s = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident, 0, 0);
        const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                                (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s);
        if (const uint64_t host_b = dense::session_host_bytes(g, o.max_context, o.kv_format(), o.kv_resident))
            basalt::log::info("basalt llama", "K/V streaming: %lld of %lld cells per attention layer in VRAM, %.2f GiB in page-locked "
                              "RAM per slot", (long long) dense::resident_cells(o.max_context, o.kv_resident), (long long) o.max_context,
                              (double) host_b / 1073741824.0);
        const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
        if (need_b + reserve + (512ull << 20) > free_b) {
            err = "llama: " + std::to_string((long long) o.sessions) + " session(s) of " + std::to_string((long long) o.max_context) +
                  " cells need " + std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free; lower --max-context or --max-running";
            return false;
        }
        model_ = dense::make_model(g, w, o, err);
        if (!model_) return false;
        reads.append(plan_);
        return true;
    }

    // layer il's weights (on the current device)
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
        const int H = g.n_embd;
        const int AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        const std::string p = "blk." + std::to_string(il) + ".";
        L.kind = g.kinds[(size_t) il];
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
        if (!L.attn_norm || !L.ffn_norm) return false;
        // q projects queries only: no gate half per head (the Qwen3.5 family's gated q is 2 x AQ rows), and the
        // attention's output runs ungated (Geometry::attn_gated false)
        if (!linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
            !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err))
            return false;
        // The checkpoint carries no q/k norm tensors and HF's LlamaAttention normalizes neither q nor k: the layer
        // passes null and attn_qk_prepare_kernel hands them to the rope as the projections made them (dense_ops.cu).
        L.q_norm = nullptr;
        L.k_norm = nullptr;
        if (!linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
            return false;
        return true;
    }

    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
        (void) gg;
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = "llama: the pack has no " + name;
            return nullptr;
        }
        const TensorInfo* t = &it->second;
        if ((int) t->type != type || (int64_t) t->elements() != elems) {
            err = "llama: " + name + " is not the expected type and size";
            return nullptr;
        }
        return t;
    }

    // One allocation on the current device for the tensors the load places there (on_card's), carved by take().
    bool reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err) {
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg.tensors())
            if (on_card(t.name, o, lo, hi)) bytes += weight_bytes(t);
        int dev = 0;
        cudaGetDevice(&dev);
        Block& b = blocks_[dev];
        if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            blocks_.erase(dev);
            err = "llama: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights on CUDA" +
                  std::to_string(dev);
            return false;
        }
        b.size = bytes;
        return true;
    }
    // `bytes` of the current device's block (256-byte aligned)
    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        int dev = 0;
        cudaGetDevice(&dev);
        const auto it = blocks_.find(dev);
        const uint64_t need = (bytes + 255) & ~(uint64_t) 255;
        if (it == blocks_.end() || it->second.used + need > it->second.size) {
            err = "llama: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev);
            return nullptr;
        }
        void* d = it->second.base + it->second.used;
        it->second.used += need;
        ++n_tensors_;
        return d;
    }

    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
        void* d = take(tensor_payload_bytes(t), t.name, err);
        if (!d) return nullptr;
        queue(gg, t, d);
        dev_bytes_ += tensor_payload_bytes(t);
        return d;
    }

    // `t`'s bytes to device memory `dst` on the current device, read in the start's one pass
    void queue(const GgufFile& gg, const TensorInfo& t, void* dst) {
        core::LoadItem it;
        it.file = plan_file_;
        it.off = gg.data_start() + t.offset;
        it.bytes = tensor_payload_bytes(t);
        it.dev = dst;
        cudaGetDevice(&it.device);
        plan_.add(it);
    }

    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
        return t ? (const float*) upload(gg, *t, err) : nullptr;
    }

    // `<base>.weight` (Q8_0, NVFP4_PLANES or F8_E4M3, rows x cols) and, for the last two, its tensor scale `<base>.scale`
    // (F32 [1]; the F8 head's may be F32 [rows], a scale per row)
    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
        auto it = tensors_.find(base + ".weight");
        if (it == tensors_.end()) {
            err = "llama: the pack has no " + base + ".weight";
            return false;
        }
        const int type = (int) it->second.type;
        if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) return false;
        const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
        if (!t || (int64_t) t->shape[0] != cols) {
            if (err.empty()) err = "llama: " + base + ".weight has the wrong shape";
            return false;
        }
        l.type = type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload(gg, *t, err);
        if (!l.w) return false;
        if (type == kTypeNvfp4Planes || type == kTypeF8) {
            auto sc = tensors_.find(base + ".scale");
            if (type == kTypeF8 && base == "output" && sc != tensors_.end() && (int64_t) sc->second.elements() == rows && rows > 1) {
                l.row_scales = floats(gg, base + ".scale", rows, err);
                return l.row_scales != nullptr;
            }
            l.scale = floats(gg, base + ".scale", 1, err);
            if (!l.scale) return false;
        }
        return true;
    }

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;        // per CUDA device: its weights, one allocation
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    void* embd_ = nullptr;
    void* embd_dev_ = nullptr;
    int embd_dev_id_ = -1;
    core::LoadPlan plan_;                // the model's reads, for the start's one pass
    int plan_file_ = 0;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "llama"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "llama"}; }
    // The pack's tokenizer names its pre-tokenizer "llama" (tokenizer.ggml.pre): the Metaspace rewrite over the text,
    // then the pieces BPE merges (src/program/tokenizer/pretok_llama.cpp).
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "llama";
        p.split = program::tokenizer::pretok_llama;
        // the vocabulary is raw Unicode spelling the space mark as U+2581: SentencePiece's BPE with byte fallback
        p.sentencepiece = true;
        p.metaspace = true;
        return p;
    }
    // Llama-3 packs name `llama3`: the checkpoint's Split regex over the text, its vocabulary the byte-level alphabet
    // (the space as Ġ), so neither the Metaspace rewrite nor the byte-fallback vocabulary of SentencePiece applies.
    // The rule is the one pretok_glm4.cpp holds (the same expression llama.cpp spells for both models), so it is
    // reused here under its own name; unlike glm4 no piece is a vocabulary entry by itself, so `ignore_merges` stays off.
    std::vector<PreTokenizer> pretokenizers() const override {
        return {pretokenizer(), {"llama3", program::tokenizer::pretok_glm4}};
    }
    // The ChatML tokens are the Qwen family's own (<|im_start|>, <|im_end|>, <tool_response>, <|endoftext|>); the
    // model is text-only, so its image and video pads are never asked for. A Llama-3 pack names none of them, which
    // token_names(const core::ModelFile&) below answers from the pack's vocabulary.
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    // The vocabulary names which dialect the pack is: `<|eot_id|>` is a control token of Llama-3's alone (the
    // Metaspace family as Nanbeige4.3-33B writes ChatML and names neither), so the same sniff tool_form() below uses
    // picks the names here too; without a readable vocabulary the ChatML names stand, as they always did.
    model::TokenNames token_names(const core::ModelFile& file) const override {
        std::vector<uint8_t> text;
        std::string err;
        if (!core::read_range(file.range("tokenizer/vocab.json"), text, err) ||
            !vocab_is_llama3(std::string_view((const char*) text.data(), text.size())))
            return program::qwen_token_names();
        return llama3_token_names();
    }
    // The pack's tool form is the XML `<tool_call>` / `<function=NAME>` / `<parameter=NAME>` blocks of its chat
    // template (chat_template.jinja), which is qwen_tool_form()'s to the character.
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    // Llama-3 packs write a call as `<|python_tag|>` then one JSON object of the tool's parameters, its own object
    // closed and the turn ended by the end-of-turn token; the Metaspace family as Nanbeige4.3-33B writes the XML
    // blocks above. The pack's vocabulary names which dialect it is (vocab_is_llama3), the same rule token_names() asks.
    program::grammar::ToolForm tool_form(const core::ModelFile& file) const override {
        std::vector<uint8_t> text;
        std::string err;
        if (!core::read_range(file.range("tokenizer/vocab.json"), text, err) ||
            !vocab_is_llama3(std::string_view((const char*) text.data(), text.size())))
            return program::qwen_tool_form();
        program::grammar::ToolForm f;
        f.call_open = "<|python_tag|>";
        f.fn_mid = "{\"name\":{name},\"parameters\":";
        f.fn_close = "}";
        f.call_close = "<|eot_id|>";
        f.json_args = true;
        return f;
    }
    // A reply's thinking: <think>\n ... \n</think>, then the answer (the chat template's).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<think>";
        f.think_close = "</think>";
        return f;
    }
    // with the KV pool the slots are state slots, as many as kMaxRunning, their windows packed into batch windows of
    // kBatch rows
    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    // the slots cost nothing idle while every cell backs from the KV pool (not with --kv-resident)
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_pool && o.kv_resident == 0; }
    // one card only (gpu_modes {0, 0, 0}): a prompt reads beside the running slots' windows, as the dense stack does
    bool reads_beside(const program::CommonOptions& o) const override { (void) o; return true; }
    // one card holds every weight; a second card has nothing to take
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }

    // --rope-scaling and friends; --spec, --kv, --kv-resident, --suffix-draft, --draft-log, --diag-tree-verify
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (model::parse_rope_flag(a, args, o.rope)) {}
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        else if (a == "--draft-log") basalt::core::diagnostics().draft_log = args.next("--draft-log");
        else if (a == "--diag-tree-verify") basalt::core::diagnostics().exp["dense-tree-check"] = 1.0;
        else return false;
        return true;
    }

    // the pack's drafter runs in windows of up to 16 unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? default_spec() : 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        // fp16 (the default) or int8: the NVFP4 and K8V5 caches need 256-wide heads, and plain llama's are 128
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8") {
            if (o.kv == "nvfp4" || o.kv == "k8v5")
                basalt::log::error("basalt llama", "--kv %s needs 256-wide heads; llama heads are 128", o.kv.c_str());
            else
                basalt::log::error("basalt llama", "--kv %s: fp16 (the default) or int8", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "basalt llama")) return code;
        if (o.kv_resident < 0) {
            basalt::log::error("basalt llama", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            basalt::log::error("basalt llama", "--spec %d: 0 (off) to 16", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? default_spec() : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            basalt::log::warn("basalt llama", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    // a dense model's best window is the most the engine's graphs take; the routed-expert shortening does not apply
    int default_spec() const { return 16; }
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && (t->get("mtp.fc.weight") != nullptr || t->get("dflash.fc.0.weight") != nullptr);
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::llama