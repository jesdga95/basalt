#include "model.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <sstream>

namespace basalt::models::minicpm5 {
namespace {
uint64_t number(const core::Json& object, const char* name) {
    const auto* f = object.get(name);
    if (!f || f->type != core::Json::Type::Int || f->neg) throw std::runtime_error(std::string("invalid ") + name);
    return f->u;
}

void read_layout(const core::ModelFile& file, core::ExpertTierSpec& spec) {
    spec.range = file.range("experts");
    std::vector<uint8_t> bytes;
    std::string err;
    if (spec.range.bytes != (Layers - 1) * Experts * Blob || file.range("experts.layout").bytes > 65536)
        throw std::runtime_error("invalid expert section size");
    if (!file.read("experts.layout", bytes, err)) throw std::runtime_error(err);
    std::istringstream input(std::string(bytes.begin(), bytes.end()));
    std::string line;
    if (!std::getline(input, line) || !line.starts_with("# experts v6:")) throw std::runtime_error("expected experts.layout v6");
    spec.layers.resize(Layers);
    for (int i = 1; i < Layers; ++i) {
        int layer, gu, down;
        uint64_t offset, size;
        if (!(input >> layer >> gu >> down >> offset >> size) || layer != i || gu != 40 || down != 40 ||
            offset != (i - 1) * Experts * Blob || size != Blob)
            throw std::runtime_error("bad expert layout for layer " + std::to_string(i));
        spec.layers[i] = {gu, down, offset, size};
    }
    if (input >> line) throw std::runtime_error("extra expert layout row");
}
}  // namespace

Model::~Model() {
    if (stream) cudaStreamSynchronize(stream);
    tier.reset();
    if (routes_ready) cudaEventDestroy(routes_ready);
    if (host) cudaFreeHost(host);
    if (embedding.host) cudaFreeHost(embedding.host);
    if (draft && draft->w1.host) cudaFreeHost(draft->w1.host);
    for (void* p : owned) cudaFree(p);
    if (stream) cudaStreamDestroy(stream);
    if (fd >= 0) platform::close_fd(fd);
}

void* Model::take(size_t bytes) {
    bool ok = true;
    void* p = core::device_take(owned, bytes, ok);
    if (!ok) throw std::runtime_error("out of VRAM allocating " + std::to_string(bytes) + " bytes");
    return p;
}

Result Model::plan(const model::LoadRequest& r, core::LoadPlan& reads, Sessions&) try {
    if (r.paths.size() != 1 || r.sessions > 1 || r.vision || r.spec > VerifyRows)
        return error("expected one native text pack, one session and at most eight verify rows");
    if (!r.kv.empty() && !model::kv_accepts(cache_formats(), r.kv)) return error(model::kv_refusal(cache_formats(), r.kv));
    int8_kv = r.kv == "int8";
    if (r.max_context <= 0 || r.max_context > MaxContext) return error("context outside the model range");
    capacity = (int) r.max_context;
    verify_rows = std::max(1, r.spec);
    core::ModelFile file;
    std::string err;
    if (!file.open(r.paths.front(), err) || !file.load_meta(err)) return error(err);
    // Single-file packs have a zero pack_id. The store fingerprint includes the section hashes.
    pack_identity = core::conversation_store_hash_file(file.path(), 1);
    const auto* tensors = file.meta().get("tensors");
    const auto* arch = file.meta().get("arch");
    if (!arch || arch->s != "minicpm5" || !tensors || !tensors->is_object()) return error("invalid pack metadata");
    core::ExpertTierSpec spec;
    read_layout(file, spec);
    fd = platform::open_fd_utf8(file.path());
    if (fd < 0) return error("cannot open " + file.path());
    const int source = reads.file_fd(fd);
    const auto dense = file.range("gguf");
    check(cudaGetDevice(&device));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<std::pair<uint64_t,uint64_t>> spans;
    auto load = [&](const std::string& name, int type, int cols, int rows = 0, bool widen = false,
                    core::MappedTable* lookup = nullptr) -> void* {
        const auto* t = tensors->get(name);
        if (!t || number(*t, "type_id") != (uint64_t) type) throw std::runtime_error("missing or mistyped " + name);
        const auto* shape = t->get("shape");
        const uint64_t count = (uint64_t) cols * std::max(rows, 1);
        const uint64_t bytes = type == 45 ? count * 9 / 16 : count * (type == 30 ? 2 : 4);
        const uint64_t off = number(*t, "offset");
        if (!shape || !shape->is_array() || shape->count != (rows ? 2u : 1u) || shape->items[0].num() != cols ||
            (rows && shape->items[1].num() != rows) || number(*t, "bytes") != bytes || off % 4096 ||
            off > dense.bytes || bytes > dense.bytes - off) throw std::runtime_error("bad shape or range for " + name);
        spans.emplace_back(off, off + bytes);
        if (name.starts_with("dspark.") && !draft) return nullptr;
        core::LoadItem item;
        item.file = source;
        item.off = dense.offset + off;
        item.bytes = bytes;
        if (lookup) {
            auto alloc_vram = [&](uint64_t n) {
                bool ok = true;
                return core::device_take(owned, n, ok);
            };
            if (!core::alloc_mapped_or_vram(bytes, item, "basalt minicpm5", name.c_str(), alloc_vram, *lookup, err))
                throw std::runtime_error(err);
            reads.add(item);
            return lookup->dev;
        }
        item.device = device;
        item.dev = take(widen ? bytes * 2 : bytes);
        item.conv = widen ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        reads.add(item);
        return item.dev;
    };
    auto norm = [&](const std::string& name) { return (float*) load(name + ".weight", 30, H, 0, true); };
    auto product = [&](wg::Call& call, int cols, int type, wg::Epilogue epi) {
        call.K = cols;
        call.fmt = type == 45 ? wg::Format::Nvfp4 : wg::Format::Bf16;
        call.epi = epi;
        call.n = 0;
    };
    auto matrix = [&](wg::Call& call, const std::string& name, int rows, float* y) {
        const bool packed = call.fmt == wg::Format::Nvfp4;
        auto& w = call.m[call.n++];
        w.w = (uint8_t*) load(name + ".weight", packed ? 45 : 30, (int) call.K, rows);
        if (packed) w.scale = (float*) load(name + ".scale", 0, 1);
        w.rows = w.ld_y = rows;
        w.y = y;
        if (call.epi == wg::Epilogue::AddBf16) w.y16 = residual;
    };
    auto budget = [&](const wg::Call& call) {
        size_t floats, tickets;
        wg::workspace_need(call, floats, tickets);
        workspace.partial_floats = std::max(workspace.partial_floats, floats);
        workspace.tickets_n = std::max(workspace.tickets_n, tickets);
    };

    input = alloc<int32_t>(Window);
    pos3 = alloc<int32_t>(3 * Window);
    pick = alloc<int32_t>(verify_rows);
    history = alloc<int32_t>(verify_rows * capacity);
    logits = alloc<float>(verify_rows * Vocab);
    lp_out = alloc<float>(verify_rows * kernels::kLogprobStride);
    lp_scratch = alloc<float>(kernels::row_logprobs_scratch_floats(verify_rows, Vocab));
    residual = alloc<uint16_t>(Window * H);
    act = take(wg::act_bytes(H));
    intermediate = take(wg::act_bytes(Dense));
    x = alloc<float>(Window * H);
    qgate = alloc<float>(Window * 2 * Q);
    k = alloc<float>(Window * KV);
    v = alloc<float>(Window * KV);
    query = alloc<float>(Window * Q);
    check(cudaEventCreateWithFlags(&routes_ready, cudaEventDisableTiming));
    scores = alloc<float>(Window * Experts);
    weights = alloc<float>(Window * Used);
    ids = alloc<int32_t>(Window * Used);
    shared = alloc<float>(Window * H);
    xh = alloc<uint16_t>(Window * H);
    hidden = alloc<uint16_t>(Window * Used * FF);
    groups = alloc<Groups<MaxPairs>>(2);
    check(cudaHostAlloc(&host, sizeof(Staging), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&mapped, host, 0));

    const bool has_draft = tensors->get("dspark.fc.weight") != nullptr;
    const bool active = has_draft && r.draft && verify_rows > 1;
    // Sparse lookups touch one row per token. Leave room for routed weights.
    if (active) load("token_embd.weight", 30, H, Vocab, false, &embedding);
    else embedding = {nullptr, load("token_embd.weight", 30, H, Vocab), device};
    final_norm = norm("output_norm");
    product(head, H, 30, wg::Epilogue::Store);
    matrix(head, "output", Vocab, logits);
    budget(head);
    const int shared_type = tensors->get("blk.1.ffn_gate_shexp.scale") ? 45 : 30;
    const int glu_size = std::max(shared_type == 30 ? Window * FF : 0, active ? Block * Dense : 0);
    if (glu_size) {
        gate = alloc<float>(glu_size);
        up = alloc<float>(glu_size);
    }
    auto allocate_cache = [&](Layer& l) {
        const size_t values = size_t(capacity) * KV;
        if (int8_kv) {
            const size_t scales = scale_bytes(capacity) / sizeof(uint16_t);
            l.q8 = {alloc<int8_t>(values), alloc<int8_t>(values), alloc<uint16_t>(scales), alloc<uint16_t>(scales)};
        } else {
            l.keys = alloc<uint16_t>(values);
            l.values = alloc<uint16_t>(values);
        }
    };
    for (int i = 0; i < Layers; ++i) {
        auto& l = layers[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        allocate_cache(l);
        l.attn_norm = norm(b + "attn_norm");
        l.ffn_norm = norm(b + "ffn_norm");
        product(l.qkv, H, 30, wg::Epilogue::Store);
        matrix(l.qkv, b + "attn_q", 2 * Q, qgate);
        matrix(l.qkv, b + "attn_k", KV, k);
        matrix(l.qkv, b + "attn_v", KV, v);
        product(l.output, Q, 30, wg::Epilogue::AddBf16);
        matrix(l.output, b + "attn_output", H, nullptr);
        if (i) {
            l.router = (uint16_t*) load(b + "ffn_gate_inp.weight", 30, H, Experts);
            l.bias = (float*) load(b + "exp_probs_b.bias", 0, Experts);
        }
        const int type = i ? shared_type : 45, width = i ? FF : Dense;
        const std::string suffix = i ? "_shexp" : "";
        product(l.gate_up, H, type, type == 45 ? wg::Epilogue::SwiGLU : wg::Epilogue::Store);
        matrix(l.gate_up, b + "ffn_gate" + suffix, width, type == 45 ? nullptr : gate);
        matrix(l.gate_up, b + "ffn_up" + suffix, width, type == 45 ? nullptr : up);
        if (type == 45) l.gate_up.act_out = intermediate;
        product(l.down, width, type, i ? wg::Epilogue::Store : wg::Epilogue::AddBf16);
        matrix(l.down, b + "ffn_down" + suffix, H, i ? shared : nullptr);
        for (auto* call : {&l.qkv, &l.output, &l.gate_up, &l.down}) budget(*call);
    }
    if (has_draft) {
        if (active) draft = std::make_unique<DSpark>();
        DSpark unused{};
        auto& ds = active ? *draft : unused;
        if (active) {
            ds.taps = alloc<uint16_t>(Window * Stages * H);
            ds.base = alloc<float>(Block * Vocab);
            ds.features = alloc<float>(Block * H);
        }
        ds.hidden_norm = norm("dspark.hidden_norm");
        ds.norm = norm("dspark.norm");
        ds.confidence = (float*) load("dspark.confidence_head.proj.weight", 30, H + Rank, 1, true);
        ds.bias = (float*) load("dspark.confidence_head.proj.bias", 30, 1, 0, true);
        load("dspark.markov_head.markov_w1.weight", 30, Rank, Vocab, false, &ds.w1);
        product(ds.markov, Rank, 30, wg::Epilogue::Add);
        matrix(ds.markov, "dspark.markov_head.markov_w2", Vocab, ds.base);
        product(ds.fc, Stages * H, 30, wg::Epilogue::Store);
        matrix(ds.fc, "dspark.fc", H, x);
        ds.head = head;
        ds.head.m[0].y = ds.base;
        if (active) {
            budget(ds.markov);
            budget(ds.fc);
        }
        for (int i = 0; i < Stages; ++i) {
            auto& l = ds.layers[i];
            const std::string b = "dspark.layers." + std::to_string(i) + ".";
            if (active) {
                allocate_cache(l);
            }
            l.attn_norm = norm(b + "input_layernorm");
            l.ffn_norm = norm(b + "post_attention_layernorm");
            l.q_norm = (float*) load(b + "self_attn.q_norm.weight", 30, D, 0, true);
            l.k_norm = (float*) load(b + "self_attn.k_norm.weight", 30, D, 0, true);
            product(l.qkv, H, 30, wg::Epilogue::Store);
            matrix(l.qkv, b + "self_attn.q_proj", Q, qgate);
            matrix(l.qkv, b + "self_attn.k_proj", KV, k);
            matrix(l.qkv, b + "self_attn.v_proj", KV, v);
            l.context = l.qkv;
            l.context.n = 2;
            l.context.m[0] = l.qkv.m[1];
            l.context.m[1] = l.qkv.m[2];
            product(l.output, Q, 30, wg::Epilogue::AddBf16);
            matrix(l.output, b + "self_attn.o_proj", H, nullptr);
            product(l.gate_up, H, 30, wg::Epilogue::Store);
            matrix(l.gate_up, b + "mlp.gate_proj", Dense, gate);
            matrix(l.gate_up, b + "mlp.up_proj", Dense, up);
            product(l.down, Dense, 30, wg::Epilogue::AddBf16);
            matrix(l.down, b + "mlp.down_proj", H, nullptr);
            if (active)
                for (auto* call : {&l.context, &l.qkv, &l.output, &l.gate_up, &l.down}) budget(*call);
        }
    }
    if (spans.size() != tensors->members.size()) return error("unexpected dense tensor");
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second) return error("overlapping dense tensors");
    // Split-K reductions, attention scratch and routed outputs have disjoint
    // lifetimes on the same stream. The shared FFN runs before routed tiles.
    const auto attn = kernels::gqa_decode_scratch_floats(capacity, AttentionRows, Heads, D);
    workspace.partial_floats = std::max({attn, workspace.partial_floats, size_t(MaxPairs) * H});
    workspace.partial = alloc<float>(workspace.partial_floats);
    workspace.tickets = alloc<int32_t>(workspace.tickets_n);
    check(cudaMemsetAsync(workspace.tickets, 0, workspace.tickets_n * sizeof(int32_t), stream));

    spec.area = "basalt minicpm5";
    spec.name = "minicpm5";
    spec.n_layers = Layers;
    spec.n_expert = Experts;
    spec.top_k = Used;
    spec.n_embd = H;
    spec.n_ff = FF;
    spec.path = file.path();
    spec.fd = fd;
    spec.gpus = r.gpus;
    spec.diag_tier_ram = r.diag_tier_ram;
    spec.diag_tier_vram = r.diag_tier_vram;
    spec.diag_tier_frozen = r.diag_tier_frozen;
    spec.vram_reserve_mib = r.vram_reserve_mib;
    spec.expert_cache = r.expert_cache;
    spec.resident_budget = r.resident_budget;
    spec.pool_workers = r.pool_workers;
    spec.pool_affinity = r.pool_affinity;
    spec.pool_affinity_given = r.pool_affinity_given;
    spec.expert_profile = r.expert_profile;
    spec.claims_per_row = 128;
    spec.victim_half_life = 256;
    spec.admit_margin = 2;
    tier = std::make_unique<core::ExpertTier>(std::move(spec));
    core::ExpertTier::Reserve reserve;
    reserve.homes = reserve.copies = reserve.modules = 256ull << 20;
    // The tier reads free memory after the mapped tables and any VRAM fallback are allocated.
    if (!tier->open(reserve, host->rows, reads, err)) return error(err);
    return {};
} catch (const std::exception& e) { return error(e.what()); }

Result Model::attach(const model::LoadRequest&, Sessions& sessions) {
    std::string err;
    if (!tier->attach(err)) return error(err);
    if (draft) {
        if (cudaMemcpy(draft->projection, draft->confidence, sizeof(draft->projection), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&draft->intercept, draft->bias, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return error("cannot read DSpark confidence weights");
    }
    sessions.push_back(std::make_unique<Session>(*this));
    return {};
}

}  // namespace basalt::models::minicpm5
