#include "experts.hpp"
#include "attention.hpp"
#include "mtp.hpp"
#include "vision.hpp"
#include "session.hpp"
#include "placement.hpp"
#include "tokenizer.hpp"
#include "weights.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace basalt::models::nemochonk {
namespace {
using model::Result;
using model::Status;
using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
constexpr uint64_t layer_bytes = uint64_t(kExpertBytes)*expert_count;

model::ModelDesc description() {
    model::ModelDesc d;
    d.arch = "nemochonk";
    d.n_layers = 72;
    d.n_embd = width;
    d.n_vocab = vocab;
    d.n_expert = expert_count;
    d.n_expert_used = kExpertTopK;
    d.n_ff_exp = kExpertHidden;
    d.n_expert_shared = 1;
    d.context_length = max_context;
    d.expert_gate_up_type.assign(72,-1);
    d.expert_down_type.assign(72,-1);
    for (int i = 1; pattern[i]; ++i)
        if (pattern[i]=='E') d.expert_gate_up_type[i-1] = d.expert_down_type[i-1] = 39;
    return d;
}

struct DenseSource {
    const GgufFile& gg;
    const core::ModelFile::Section& section;
    core::LoadPlan& reads;
    int file;
    uint8_t* arena;
    uint64_t cursor = 0;

    const void* take(const std::string& k, int rows, int cols, bool fp32, bool widen) {
        const auto* t = gg.find(k);
        const uint64_t bytes = uint64_t(rows)*(cols ? cols : 1)*(fp32 ? 4 : 2);
        if (!t || t->type != (fp32 ? 0u : 30u) || t->shape.size() != (cols ? 2u : 1u) ||
            t->shape.back() != uint64_t(rows) || (cols && t->shape.front() != uint64_t(cols)) ||
            t->offset < section.offset || bytes > section.bytes || t->offset-section.offset > section.bytes-bytes)
            throw std::runtime_error("missing or malformed weight " + k);
        core::LoadItem item;
        item.file = file;
        item.off = t->offset;
        item.bytes = bytes;
        item.conv = widen ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        const auto start = cursor;
        cursor += (core::conv_out_bytes(item.conv,bytes) + 255) & ~uint64_t(255);
        if (!arena) return nullptr;
        item.dev = arena + start;
        reads.add(item);
        return item.dev;
    }
    Matrix mat(const std::string& k, int rows, int cols) {
        return static_cast<Matrix>(take(k,rows,cols,false,false));
    }
    Vector vec(const std::string& k, int rows, int cols = 0) {
        return static_cast<Vector>(take(k,rows,cols,false,true));
    }
    Vector bias(const std::string& k) {
        return static_cast<Vector>(take(k,expert_count,0,true,false));
    }
};

struct Tier {
    uint8_t* device = nullptr;
    core::RamAllocation ram;
    core::RamPin pin;
    ~Tier() { if (ram.data()) core::unpin_ram(ram.data(), pin); }
};

class Loaded final : public model::LoadedModel {
    model::ModelDesc desc_ = description();
    Network net_{};
    Mtp mtp_{};
    std::unique_ptr<Vision> vision_;
    std::vector<const uint8_t*> draft_table_;
    std::array<Tier,moe_layers> tiers_{};
    std::vector<void*> owned_;
    Placement place_;
    int context_ = 0;
    void* take(size_t bytes) {
        bool ok = true;
        void* p = core::device_take(owned_,bytes,ok);
        if (!ok) throw std::runtime_error("device allocation failed for " + std::to_string(bytes) + " bytes");
        return p;
    }
public:
    ~Loaded() override { for (void* p : owned_) cudaFree(p); }
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }

    Result plan(const model::LoadRequest& req, core::LoadPlan& reads, Sessions& sessions) override try {
        if (req.paths.size() != 1 || req.sessions < 1 || req.sessions > 4 || req.spec < 0 || req.spec > 4)
            return {Status::Refused, "nemochonk: use 1 to 4 sessions and --spec 0 to 4"};
        if (req.sessions > 1 && !req.diag_dump.empty())
            return {Status::Refused, "nemochonk: --diag-dump requires a single session"};
        if (req.max_context < 1 || req.max_context > max_context)
            return {Status::Refused, "nemochonk: --max-context must be between 1 and 1048576"};
        context_ = static_cast<int>(req.max_context);
        core::ModelFile pack;
        std::string err;
        if (!pack.open(req.paths.front(),err,true)) return {Status::Error,err};
        const auto* dense = pack.find("gguf");
        const auto* routed = pack.find("experts");
        const auto* draft = pack.find("mtp/experts");
        if (req.draft && (!draft || draft->bytes != layer_bytes))
            return {Status::Refused,"nemochonk: --spec requires a pack with the Nano MTP weights"};
        if (req.vision) {
            if (!pack.find("vision/mmproj"))
                return {Status::Refused,"nemochonk: --vision requires a pack with the Pixtral encoder"};
            vision_ = std::make_unique<Vision>();
            if (!vision_->stage(pack.range("vision/mmproj"),err)) return {Status::Error,err};
        }
        if (!dense || !routed || routed->bytes != layer_bytes*moe_layers)
            return {Status::Error, "nemochonk: missing trunk or invalid MXFP4 section"};
        const GgufFile gg(req.paths.front());
        DenseSource src{gg,*dense,reads,reads.file(dense->path),nullptr};
        bind_network(src);
        if (req.draft) bind_mtp(src);
        size_t free = 0, total = 0;
        const int base = req.vram_reserve_given ? std::max(0,req.vram_reserve_mib) : 1024;
        const uint64_t reserve = uint64_t(base + (req.vision ? 1024 : 0))<<20;
        const bool fp8 = req.kv == "fp8";
        const uint64_t cache_bytes = uint64_t(context_)*(kv_layers*(fp8 ? fp8_row_bytes : 1280)+int(req.draft)*1280);
        const uint64_t draft_bytes = req.draft ? layer_bytes : 0;
        const uint64_t per_slot = cache_bytes + std::max(req.spec,1)*sizeof(Recurrent) + sizeof(Work);
        if (core::gpu_mem_info(&free,&total) != cudaSuccess ||
            free < src.cursor + reserve + draft_bytes + per_slot*req.sessions)
            return {Status::Refused, "nemochonk: insufficient free VRAM for BF16 trunk, cache and reserve"};
        src.arena = static_cast<uint8_t*>(take(src.cursor));
        src.cursor = 0;
        net_ = bind_network(src);
        if (req.draft) {
            mtp_ = bind_mtp(src);
            core::LoadItem item;
            item.file = reads.file(draft->path);
            item.off = draft->offset;
            item.bytes = layer_bytes;
            item.dev = take(layer_bytes);
            reads.add(item);
            for (int e = 0; e < expert_count; ++e)
                draft_table_.push_back(static_cast<uint8_t*>(item.dev)+size_t(e)*kExpertBytes);
            mtp_.block.table = static_cast<const uint8_t* const*>(take(expert_count*sizeof(uint8_t*)));
        }
        place_.table = static_cast<const uint8_t**>(take(Placement::total*sizeof(uint8_t*)));
        place_.counts = static_cast<uint32_t*>(take(2*Placement::total*sizeof(uint32_t)));
        place_.changes = static_cast<Exchange*>(take(Placement::limit*sizeof(Exchange)));
        place_.frozen = req.diag_tier_frozen;
        int j = 0;
        for (auto& b : net_.blocks) {
            if (!b.router) continue;
            b.table = place_.table+j*expert_count;
            b.counts = place_.counts+j*expert_count;
            ++j;
        }
        if (j != moe_layers) return {Status::Error,"nemochonk: incorrect MoE layer count"};
        for (int i = 0; i < req.sessions; ++i)
            sessions.push_back(make_session(net_,context_,place_,req.diag_dump,vision_.get(),
                                            req.draft ? &mtp_ : nullptr,std::max(1,req.spec),fp8));
        if (core::gpu_mem_info(&free,&total) != cudaSuccess)
            return {Status::Error,"nemochonk: cannot query device memory"};
        const uint64_t leave = reserve + core::pin_mapping_bytes(layer_bytes*moe_layers);
        if (free < leave) return {Status::Refused,"nemochonk: insufficient VRAM for mapped expert tables"};
        const int room = int(std::min<uint64_t>(Placement::total,(free-leave)/kExpertBytes));
        int slots = req.expert_cache > 0 ? req.expert_cache : room;
        if (req.diag_tier_vram >= 0) {
            if (req.diag_tier_vram > expert_count) return {Status::Refused,"nemochonk: invalid fixed tier size"};
            slots = req.diag_tier_vram*moe_layers;
        }
        if (slots > room)
            return {Status::Refused,"nemochonk: only "+std::to_string(room)+" expert slots fit in free VRAM"};
        place_.init(slots,req.expert_profile);
        const uint64_t ram = uint64_t(Placement::total-slots)*kExpertBytes, avail = platform::available_memory();
        if ((req.resident_budget && ram > req.resident_budget) ||
            (avail && ram > core::ram_tier_room(avail,core::kPostPlanHostBytes,true)))
            return {Status::Refused,"nemochonk: insufficient RAM for mapped experts ("+std::to_string(ram>>20)+" MiB)"};
        reads.planned_ram_bytes = ram;
        const int file = reads.file(routed->path);
        for (int l = 0; l < moe_layers; ++l) {
            auto& t = tiers_[l];
            auto first = place_.homes.begin()+l*expert_count;
            const size_t hot = std::count(first, first+expert_count,0)*size_t(kExpertBytes);
            if (hot) t.device = static_cast<uint8_t*>(take(hot));
            if (hot < layer_bytes && !t.ram.allocate(layer_bytes-hot))
                return {Status::Error,"nemochonk: RAM allocation failed"};
            size_t dev_off = 0, ram_off = 0;
            for (int e = 0; e < expert_count;) {
                int end = e+1;
                while (end < expert_count && first[end] == first[e]) ++end;
                core::LoadItem item;
                item.file = file;
                item.off = routed->offset + l*layer_bytes + size_t(e)*kExpertBytes;
                item.bytes = size_t(end-e)*kExpertBytes;
                if (first[e] == 0) { item.dev = t.device+dev_off; dev_off += item.bytes; }
                else { item.host = t.ram.data()+ram_off; ram_off += item.bytes; }
                reads.add(item);
                e = end;
            }
        }
        log::info("basalt nemochonk", "%d MXFP4 experts on device, %d in RAM",slots,Placement::total-slots);
        return {};
    } catch (const std::exception& e) { return {Status::Error,std::string("nemochonk: ")+e.what()}; }

    Result attach(const model::LoadRequest&, Sessions&) override {
        if (!draft_table_.empty() && cudaMemcpy(const_cast<const uint8_t**>(mtp_.block.table),draft_table_.data(),
                draft_table_.size()*sizeof(uint8_t*),cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error,"nemochonk: cannot upload MTP expert addresses"};
        int id = 0;
        for (auto& t : tiers_) {
            const uint8_t* alias = nullptr;
            if (t.ram.data()) {
                t.pin = core::pin_ram(t.ram,{},true,&alias);
                if (!alias || t.pin.registered_bytes < t.ram.bytes())
                    return {Status::Error,"nemochonk: cannot map the expert RAM tier: "+t.pin.refused};
            }
            int gpu = 0, cpu = 0;
            for (int e = 0; e < expert_count; ++e, ++id)
                place_.addresses[id] = place_.homes[id] == 0 ? t.device + size_t(gpu++)*kExpertBytes :
                                                             alias + size_t(cpu++)*kExpertBytes;
        }
        if (cudaMemcpy(place_.table,place_.addresses.data(),Placement::total*sizeof(uint8_t*),cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error,"nemochonk: could not upload expert addresses"};
        return {};
    }
};

class Adapter final : public model::ModelAdapter {
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        return !path.empty() && file.open(path,err,true) && file.find("mtp/experts") != nullptr;
    }
public:
    const char* arch() const override { return "nemochonk"; }
    std::string validate(const GgufFile& g) const override {
        const auto* p = g.get("nemochonk.pattern");
        const auto* layout = g.get("nemochonk.expert_layout");
        const auto* tokens = g.get("tokenizer.ggml.tokens");
        if (!p || p->s != pattern || !layout || layout->s != "e2m1-paired-e8m0-v1" ||
            !tokens || tokens->count != vocab) return "nemochonk: expected the Nano 95B MXFP4 preview pack";
        for (const auto& pair : {std::pair{"block_count",72}, {"embedding_length",width},
                                 {"expert_count",expert_count}, {"expert_used_count",10}, {"context_length",max_context}}) {
            const auto* val = g.get(std::string("nemochonk.")+pair.first);
            if (!val || val->u != uint64_t(pair.second)) return std::string("nemochonk: invalid ")+pair.first;
        }
        return {};
    }
    model::ModelDesc describe(const GgufFile&) const override { return description(); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens","tekken"}; }
    PreTokenizer pretokenizer() const override { return {"tekken-v15",pretok_tekken,true}; }
    model::TokenNames token_names() const override { return {{"</s>"},"[INST]","[IMG]","","",""}; }
    program::grammar::ReplyForm reply_form() const override { return {"[THINK]","[/THINK]","","",true}; }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = f.trigger = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        return f;
    }
    int max_slots() const override { return 4; }
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {}; }
    model::KvFormats kv_formats() const override { return {{"bf16"},{"fp8",true}}; }
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? 4 : 0;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.spec < 0 || o.spec > 4) {
            log::error("basalt nemochonk", "--spec accepts 0 to 4 (up to three drafts)");
            return 2;
        }
        if (!o.spec_given) o.spec = planned_spec(o);
        else if (o.spec >= 2 && !has_drafter(o.model)) {
            log::warn("basalt nemochonk", "--spec %d off: the pack has no MTP layer",o.spec);
            o.spec = 0;
        }
        return model::check_kv(kv_formats(),o.kv,"basalt nemochonk");
    }
};
}  // namespace
std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }
}  // namespace basalt::models::nemochonk
