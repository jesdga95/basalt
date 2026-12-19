#include "models/muse_glimmer/loaded.hpp"
#include "models/muse_glimmer/sizing.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

namespace basalt::models::muse_glimmer {

program::VramReserve vram_reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseGlimmerReserve.mib, 0);
}

bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    const auto u = [&](const char* k) {
        const MetaValue* v = gg.get(std::string("muse_glimmer.dflash.") + k);
        return v ? (int) v->u : 0;
    };
    const auto f = [&](const char* k) {
        const MetaValue* v = gg.get(std::string("muse_glimmer.dflash.") + k);
        return v ? (float) v->num() : 0.0f;
    };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const int n_blocks = u("block_count");
    d.target_layers.clear();
    if (const MetaValue* t = gg.get("muse_glimmer.dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    bool targets_ok = !d.target_layers.empty();
    for (int tl : d.target_layers) targets_ok = targets_ok && tl >= 0 && tl < n_layers;
    const int ck = u("conv_kernel");
    const bool conv_ok = (ck == 0 && d.conv_group == 0) || (ck == 2 && d.conv_group > 0 && H % d.conv_group == 0);
    if (d.block < 2 || d.block > 16 || !targets_ok || !conv_ok || n_blocks <= 0 ||
        d.n_kv <= 0 || d.n_head <= 0 || d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 8 ||
        (d.head_dim != 128 && d.head_dim != 256) || d.top_k <= 0 || d.top_k > 64 || d.rank <= 0 ||
        d.window <= 0) {
        err = "muse_glimmer: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}

uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

bool on_card(const std::string& name, const dense::Options& o, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && (name.starts_with("output") || (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")));
}

dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, const std::string& kv) {
    bool has_dflash = false;
    for (const TensorInfo& t : gg.tensors())
        if (t.name == "dflash.fc.0.weight") {
            has_dflash = true;
            break;
        }
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = spec;
    o.draft = draft && has_dflash;
    o.drafter = o.draft ? dense::Drafter::Block : dense::Drafter::None;
    o.kv_int8 = kv == "int8";
    o.arch = "muse_glimmer";
    return o;
}

std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers) {
    std::vector<uint64_t> layer((size_t) n_layers, 0);
    for (const TensorInfo& t : gg.tensors()) {
        if (!t.name.starts_with("blk.")) continue;
        const int il = std::atoi(t.name.c_str() + 4);
        if (il >= 0 && il < n_layers) layer[(size_t) il] += weight_bytes(t);
    }
    return layer;
}

Loaded::~Loaded() {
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

model::Result Loaded::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                           std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (req.paths.empty()) return {model::Status::Error, "muse_glimmer: no model path"};
    program::log_vram_reserve("basalt muse_glimmer", vram_reserve(req));
    if (!plan_load(req, reads, err)) return {model::Status::Error, err};
    return {};
}

model::Result Loaded::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (std::string err; !dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
    const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        std::string err;
        if (i > 0 && !dense::room_for_session(*model_, reserve)) {
            basalt::log::info("basalt muse_glimmer",
                              "%d slots of %d: the next would leave the KV pool short of one conversation of the whole context",
                              i, req.sessions);
            break;
        }
        std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
        if (!s) return {model::Status::Error, err};
        sessions.push_back(std::move(s));
    }
    if (std::string err; !sessions.empty() && !dense::size_kv_pool(*model_, reserve, err))
        return {model::Status::Error, err};
    return {};
}

bool Loaded::plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
    const std::string& path = req.paths.front();
    const GgufFile gg(path);
    desc_ = describe_meta(gg);
    dense::Geometry g = geometry(gg, err);
    if (!err.empty()) return false;
    if (g.context_length > 0 && req.max_context > g.context_length) {
        err = "muse_glimmer: --max-context " + std::to_string((long long) req.max_context) +
              " is beyond the model's " + std::to_string((long long) g.context_length);
        return false;
    }
    if (req.gpus.cards.size() > 1) {
        err = "muse_glimmer: single GPU only";
        return false;
    }
    for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
    dense::Options o = run_options(gg, req.max_context, req.sessions, req.spec, req.draft, req.kv);
    o.kv_pool = true;
    o.kv_floor = req.kv_floor;
    const bool want_block = o.drafter == dense::Drafter::Block;
    plan_file_ = plan_.file(path);
    dense::BlockDrafter bd_meta;
    if (want_block && !block_meta(gg, bd_meta, g.n_embd, g.n_layers, err)) return false;
    if (want_block) bd_meta.window = (int) std::min<int64_t>(bd_meta.window, req.max_context);
    dense::Weights w;
    const int H = g.n_embd;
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
        if (!core::alloc_mapped_or_vram(embd_bytes, embd_it, "basalt muse_glimmer", "the token embedding", alloc_embd, embd, err))
            return false;
    }
    embd_ = embd.host;
    embd_dev_id_ = embd.device;
    plan_.add(embd_it);
    w.embd = static_cast<const uint16_t*>(embd.dev);
    if (!reserve_block(gg, o, 0, g.n_layers, err)) return false;
    w.out_norm = floats(gg, "output_norm.weight", H, err);
    if (!w.out_norm || !linear(gg, "output", g.head_rows(), H, w.head, err)) return false;
    for (int il = 0; il < g.n_layers; ++il) {
        dense::Layer L;
        L.kind = dense::Mixer::Attention;
        if (!layer(gg, g, il, L, err)) return false;
        w.layers.push_back(L);
    }
    if (want_block && !block_drafter(gg, w.dflash, H, g.n_layers, err)) return false;
    if (want_block) w.dflash.window = (int) std::min<int64_t>(w.dflash.window, req.max_context);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    basalt::log::info("basalt muse_glimmer", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in %s; %.2f GiB free",
                      n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) embd_bytes / 1073741824.0,
                      embd_ ? "page-locked RAM" : "VRAM", (double) free_b / 1073741824.0);
    o.host_embedding_bytes = embd_ ? embd_bytes : 0;
    o.gpu_weight_bytes = dev_bytes_ + (embd_dev_ ? embd_bytes : 0);
    o.layer_bytes = layer_weights(gg, g.n_layers);
    const uint64_t full_s = dense::session_bytes(g, o.max_context, false, o.kv_format(), 0);
    const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), 0) + full_s;
    const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
    if (const auto why = session_refusal(o.sessions, o.max_context, need_b, reserve, free_b); !why.empty()) {
        err = basalt::core::refuse_settings(why);
        return false;
    }
    model_ = dense::make_model(g, w, o, err);
    if (!model_) return false;
    reads.append(plan_);
    return true;
}

bool Loaded::layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
    const int H = g.n_embd, AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
    const std::string p = "blk." + std::to_string(il) + ".";
    L.kind = dense::Mixer::Attention;
    L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
    L.post_attn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
    L.ffn_norm = floats(gg, p + "ffn_norm.weight", H, err);
    L.post_ffn_norm = floats(gg, p + "post_ffw_norm.weight", H, err);
    L.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
    L.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
    if (!L.attn_norm || !L.post_attn_norm || !L.ffn_norm || !L.post_ffn_norm || !L.q_norm || !L.k_norm) return false;
    if (!linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
        !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_gate", AQ, H, L.attn_gate, err) ||
        !linear(gg, p + "attn_output", H, AQ, L.o, err) || !linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) ||
        !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) || !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
        return false;
    return true;
}

bool Loaded::block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    if (!block_meta(gg, d, H, n_layers, err)) return false;
    d.layers.clear();
    d.present = false;
    const auto u = [&](const char* k) {
        const MetaValue* v = gg.get(std::string("muse_glimmer.dflash.") + k);
        return v ? (int) v->u : 0;
    };
    const int layers = u("block_count"), ff = u("feed_forward_length");
    if (ff <= 0) {
        err = "muse_glimmer: the pack's block drafter has an invalid feed_forward_length";
        return false;
    }
    const int AQ = d.n_head * d.head_dim, KV = d.n_kv * d.head_dim;
    const int conv = d.conv_group > 0 ? 2 * 2 * (H / d.conv_group) : 0;
    for (size_t j = 0; j < d.target_layers.size(); ++j) {
        d.fc.emplace_back();
        if (!linear(gg, "dflash.fc." + std::to_string(j), H, H, d.fc.back(), err)) return false;
    }
    d.hidden_norm = floats(gg, "dflash.hidden_norm.weight", H, err);
    d.norm = floats(gg, "dflash.norm.weight", H, err);
    if (!d.hidden_norm || !d.norm) return false;
    for (int l = 0; l < layers; ++l) {
        const std::string p = "dflash.blk." + std::to_string(l) + ".";
        dense::BlockDrafter::Layer L;
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
        L.q_norm = floats(gg, p + "attn_q_norm.weight", d.head_dim, err);
        L.k_norm = floats(gg, p + "attn_k_norm.weight", d.head_dim, err);
        if (conv > 0) {
            L.base_a = floats(gg, p + "attn_conv.base", 4 * (int64_t) H, err);
            L.base_f = floats(gg, p + "ffn_conv.base", 4 * (int64_t) H, err);
            if (!L.base_a || !L.base_f || !linear(gg, p + "attn_conv", conv, H, L.conv_a, err) ||
                !linear(gg, p + "ffn_conv", conv, H, L.conv_f, err))
                return false;
        }
        if (!L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm ||
            !linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
            !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
            !linear(gg, p + "ffn_gate", ff, H, L.gate, err) || !linear(gg, p + "ffn_up", ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down", H, ff, L.down, err))
            return false;
        d.layers.push_back(L);
    }
    d.sel_h = bf16(gg, "dflash.selector.hidden.weight", (int64_t) d.rank * H, err);
    d.pred = bf16(gg, "dflash.selector.pred", (int64_t) d.rank * desc_.n_vocab, err);
    d.succ = bf16(gg, "dflash.selector.succ", (int64_t) d.rank * desc_.n_vocab, err);
    if (!d.sel_h || !d.pred || !d.succ) return false;
    d.present = true;
    return true;
}

const uint16_t* Loaded::bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
    return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
}

const TensorInfo* Loaded::need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
    (void) gg;
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        err = "muse_glimmer: the pack has no " + name;
        return nullptr;
    }
    const TensorInfo* t = &it->second;
    if ((int) t->type != type || (int64_t) t->elements() != elems) {
        err = "muse_glimmer: " + name + " is not the expected type and size";
        return nullptr;
    }
    return t;
}

bool Loaded::reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err) {
    uint64_t bytes = 0;
    for (const TensorInfo& t : gg.tensors())
        if (on_card(t.name, o, lo, hi)) bytes += weight_bytes(t);
    int dev = 0;
    cudaGetDevice(&dev);
    Block& b = blocks_[dev];
    if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        blocks_.erase(dev);
        err = "muse_glimmer: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights";
        return false;
    }
    b.size = bytes;
    return true;
}

void* Loaded::take(uint64_t bytes, const std::string& name, std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    const auto it = blocks_.find(dev);
    const uint64_t need_b = (bytes + 255) & ~(uint64_t) 255;
    if (it == blocks_.end() || it->second.used + need_b > it->second.size) {
        err = "muse_glimmer: " + name + " does not fit the weights' block";
        return nullptr;
    }
    void* d = it->second.base + it->second.used;
    it->second.used += need_b;
    ++n_tensors_;
    return d;
}

void* Loaded::upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
    void* d = take(tensor_payload_bytes(t), t.name, err);
    if (!d) return nullptr;
    queue(gg, t, d);
    dev_bytes_ += tensor_payload_bytes(t);
    return d;
}

void Loaded::queue(const GgufFile& gg, const TensorInfo& t, void* dst) {
    core::LoadItem it;
    it.file = plan_file_;
    it.off = gg.data_start() + t.offset;
    it.bytes = tensor_payload_bytes(t);
    it.dev = dst;
    cudaGetDevice(&it.device);
    plan_.add(it);
}

const float* Loaded::floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
    return t ? (const float*) upload(gg, *t, err) : nullptr;
}

bool Loaded::linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
    auto it = tensors_.find(base + ".weight");
    if (it == tensors_.end()) {
        err = "muse_glimmer: the pack has no " + base + ".weight";
        return false;
    }
    const int type = (int) it->second.type;
    if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) return false;
    const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
    if (!t || (int64_t) t->shape[0] != cols) {
        if (err.empty()) err = "muse_glimmer: " + base + ".weight has the wrong shape";
        return false;
    }
    l.type = type;
    l.rows = rows;
    l.cols = cols;
    l.w = upload(gg, *t, err);
    if (!l.w) return false;
    if (type == kTypeNvfp4Planes || type == kTypeF8) {
        l.scale = floats(gg, base + ".scale", 1, err);
        if (!l.scale) return false;
    }
    return true;
}

}  // namespace basalt::models::muse_glimmer
