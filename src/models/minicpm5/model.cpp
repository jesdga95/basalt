#include "memory_plan.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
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
    spec.layers.resize(Layers - 1);
    for (int i = 1; i < Layers; ++i) {
        int layer, gu, down;
        uint64_t offset, size;
        if (!(input >> layer >> gu >> down >> offset >> size) || layer != i || gu != 40 || down != 40 ||
            offset != (i - 1) * Experts * Blob || size != Blob)
            throw std::runtime_error("bad expert layout for layer " + std::to_string(i));
        spec.layers[i - 1] = {gu, down, offset, size};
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

StartPlan Model::measure(const model::LoadRequest& r, const core::ModelFile& file) {
    if (file.part_paths().size() != 1 || r.sessions > 1 || r.vision || r.spec > VerifyRows)
        throw std::runtime_error("expected one native text pack, one session and at most eight verify rows");
    StartPlan plan;
    auto& spec = plan.spec;
    read_layout(file, spec);
    spec.area = "basalt minicpm5";
    spec.name = "minicpm5";
    spec.n_layers = Layers - 1;
    // Expert profiles use the original transformer layer numbers.
    spec.profile_layers = Layers;
    spec.profile_layer_lo = 1;
    spec.n_expert = Experts;
    spec.top_k = Used;
    spec.n_embd = H;
    spec.n_ff = FF;
    spec.path = file.path();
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
    spec.keep_homes = true;  // The full KV and prompt workspace are allocated before the tier opens.
    spec.claims_per_row = 128;
    spec.victim_half_life = 256;
    spec.admit_margin = 2;
    auto& reserve = plan.reserve;
    reserve.homes = reserve.copies = reserve.modules = 256ull << 20;
    // One home keeps the CPU path available for the other routes. An explicit cache must fit in full.
    auto minimum = spec;
    minimum.top_k = std::clamp(spec.expert_cache / spec.n_layers, 1, Experts);
    plan.minimum = core::ExpertTier::least_free(minimum, reserve);
    plan.unified = core::current_device_unified_memory();
    Model preview;
    plan.size = preview.layout(r, file, nullptr);
    return plan;
}

// With no read plan, validate the same tensors and size the same calls without taking any buffers.
Sizing Model::layout(const model::LoadRequest& r, const core::ModelFile& file, core::LoadPlan* reads) {
    Sizing size;
    std::string err;
    verify_rows = std::max(1, r.spec);
    const int source = reads ? reads->file_fd(fd) : -1;
    const auto dense = file.range("gguf");
    const auto* tensors = file.meta().get("tensors");
    const auto* arch = file.meta().get("arch");
    if (!arch || arch->s != "minicpm5" || !tensors || !tensors->is_object()) throw std::runtime_error("invalid pack metadata");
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
        const uint64_t device_bytes = widen ? bytes * 2 : bytes;
        if (lookup) size.pinned += bytes;
        else size.weights += core::cuda_malloc_bytes(device_bytes);
        if (!reads) return nullptr;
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
            if (lookup->in_vram()) {
                size.pinned -= bytes;
                size.weights += core::cuda_malloc_bytes(bytes);
            }
            reads->add(item);
            return lookup->dev;
        }
        item.device = device;
        item.dev = take(device_bytes);
        item.conv = widen ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        reads->add(item);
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

    auto scratch = [&](size_t bytes) -> void* {
        size.scratch += core::cuda_malloc_bytes(std::max<size_t>(16, bytes));
        return reads ? take(bytes) : nullptr;
    };
    auto buffer = [&]<class T>(T*& dst, size_t count) { dst = static_cast<T*>(scratch(count * sizeof(T))); };
    buffer(input, Window);
    buffer(pos3, 3 * Window);
    buffer(pick, verify_rows);
    buffer(logits, verify_rows * Vocab);
    buffer(lp_out, verify_rows * kernels::kLogprobStride);
    buffer(lp_scratch, kernels::row_logprobs_scratch_floats(verify_rows, Vocab));
    buffer(residual, Window * H);
    act = scratch(wg::act_bytes(H));
    intermediate = scratch(wg::act_bytes(Dense));
    buffer(x, Window * H);
    buffer(qgate, Window * 2 * Q);
    buffer(k, Window * KV);
    buffer(v, Window * KV);
    buffer(query, Window * Q);
    if (reads) check(cudaEventCreateWithFlags(&routes_ready, cudaEventDisableTiming));
    buffer(scores, Window * Experts);
    buffer(weights, Window * Used);
    buffer(ids, Window * Used);
    buffer(shared, Window * H);
    buffer(xh, Window * H);
    buffer(hidden, Window * Used * FF);
    buffer(groups, 2);
    if (reads) {
        check(cudaHostAlloc(&host, sizeof(Staging), cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&mapped, host, 0));
    }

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
        buffer(gate, glu_size);
        buffer(up, glu_size);
    }
    for (int i = 0; i < Layers; ++i) {
        auto& l = layers[i];
        const std::string b = "blk." + std::to_string(i) + ".";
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
            buffer(ds.taps, Window * Stages * H);
            buffer(ds.base, Block * Vocab);
            buffer(ds.features, Block * H);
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
    if (spans.size() != tensors->members.size()) throw std::runtime_error("unexpected dense tensor");
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second) throw std::runtime_error("overlapping dense tensors");
    buffer(workspace.tickets, workspace.tickets_n);
    size.layers = cache_layers();
    size.rows = verify_rows;
    size.split_floats = workspace.partial_floats;
    return size;
}

void Model::allocate_context(const Sizing& size) {
    history = alloc<int32_t>(size.history_count(capacity));
    workspace.partial_floats = size.partial_floats(capacity);
    workspace.partial = alloc<float>(workspace.partial_floats);
    check(cudaMemsetAsync(workspace.tickets, 0, workspace.tickets_n * sizeof(int32_t), stream));
    for (int i = 0; i < size.layers; ++i) {
        Layer& l = i < Layers ? layers[i] : draft->layers[i - Layers];
        if (int8_kv) {
            const auto bytes = data_bytes(capacity), scales = scale_bytes(capacity) / sizeof(uint16_t);
            l.q8 = {alloc<int8_t>(bytes), alloc<int8_t>(bytes), alloc<uint16_t>(scales), alloc<uint16_t>(scales)};
        } else {
            const auto values = data_bytes(capacity) / sizeof(uint16_t);
            l.keys = alloc<uint16_t>(values);
            l.values = alloc<uint16_t>(values);
        }
    }
}

Result Model::plan(const model::LoadRequest& r, core::LoadPlan& reads, Sessions&) try {
    if (r.paths.size() != 1) return error("expected one native text pack");
    if (!r.kv.empty() && !model::kv_accepts(cache_formats(), r.kv)) return error(model::kv_refusal(cache_formats(), r.kv));
    int8_kv = r.kv == "int8";
    core::ModelFile file;
    std::string err;
    if (!file.open(r.paths.front(), err) || !file.load_meta(err)) return error(err);
    auto plan = measure(r, file);
    uint64_t free = 0, total = 0;
    if (!core::device_memory(-1, free, total, err)) return error(err);
    if (auto why = plan.refusal(r.max_context, int8_kv, free); !why.empty()) return {Status::Refused, why};
    capacity = (int) r.max_context;
    // Single-file packs have a zero pack_id. The store fingerprint includes the section hashes.
    pack_identity = core::conversation_store_hash_file(file.path(), 1);
    fd = platform::open_fd_utf8(file.path());
    if (fd < 0) return error("cannot open " + file.path());
    check(cudaGetDevice(&device));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto pinned = plan.size.pinned;
    plan.size = layout(r, file, &reads);
    // A failed host pin moves a table to the card. Recheck before allocating the full context.
    if (plan.size.pinned != pinned) {
        if (auto why = plan.refusal(capacity, int8_kv, free); !why.empty()) return {Status::Refused, why};
    }
    allocate_context(plan.size);
    core::LoadProgress::kv(core::LoadProgress::cuda(device), cache_bytes(capacity), capacity);
    plan.spec.fd = fd;
    tier = std::make_unique<core::ExpertTier>(std::move(plan.spec));
    // The tier reads free memory after the mapped tables and any VRAM fallback are allocated.
    if (!tier->open(plan.reserve, host->rows, reads, err)) return error(err);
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
