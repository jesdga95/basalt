// DeepSeek V4.1's real dry run (DsModel::plan_memory) with fixed pack metadata and host readings (CPU only).
// Verifies --ple-row-cache budget evaluation and expert-tier sizing after --plan-reclaim-mib host:MIB, including
// split-domain cgroups and the fallback path when host_available_memory() fails.
#include "models/deepseek41/model.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/shared_memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;
constexpr int kLayers = 10;
constexpr int kExperts = 64;
constexpr uint64_t kBlob = 80 * MiB;   // 800 MiB per slot across 10 layers; 64 experts = 50 GiB
constexpr uint64_t kUnit = kLayers * kBlob;

bool g_have_host_mem = true;
uint64_t g_available = 4 * GiB;
uint64_t g_container = ~uint64_t{0};
uint64_t g_container_limit = ~uint64_t{0};
uint64_t g_phys_total = 128 * GiB;
uint64_t g_reserve_bytes = 2 * GiB;
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    if (!g_have_host_mem) return false;
    h.host_available = h.host_pinnable = g_available;
    h.cgroup_available = g_container;
    h.cgroup_limit = g_container_limit;
    h.available = h.pinnable = std::min(g_available, g_container);
    return true;
}
uint64_t total_physical_memory() { return g_phys_total; }
uint64_t ram_reserve() { return g_reserve_bytes; }
}  // namespace basalt::platform

namespace basalt::adapter {
Bank::~Bank() = default;
}  // namespace basalt::adapter

namespace basalt::core {
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
SharedRamRegion::SharedRamRegion() = default;
SharedRamRegion::~SharedRamRegion() = default;
void RamTable::close() {}
}  // namespace basalt::core

namespace basalt::ngram {
PleReader::~PleReader() = default;
uint64_t PleReader::cache_index_bytes(uint32_t cache_rows) { return uint64_t(cache_rows) * 8; }
}  // namespace basalt::ngram

namespace basalt::models::deepseek41 {
struct VisionBlas::Impl {};
PromptHost::~PromptHost() = default;
VisionBlas::VisionBlas() = default;
VisionBlas::~VisionBlas() = default;
DsModel::~DsModel() = default;

int64_t DsModel::ctxp_default() { return ctxp::kLegacyContext; }
model::Result DsModel::plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) { std::abort(); }
model::Result DsModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) { std::abort(); }
model::PeerHooks* DsModel::peer() const { return nullptr; }
std::string DsModel::gpu_report(int) const { return {}; }
model::SplitSpec DsModel::split_spec(const model::GpuCards&) const { std::abort(); }
bool DsModel::split_place(const model::SplitCut&, const std::vector<int>&, std::string&) { std::abort(); }
std::string DsModel::split_part(size_t) const { std::abort(); }

prefillp::Dims DsModel::prompt_dims() const {
    prefillp::Dims d;
    d.n_embd = 256;
    d.n_used = pack_.geo.n_used;
    d.n_expert = pack_.geo.n_expert;
    d.n_ff_exp = 256;
    d.expert_blob_bytes = kBlob;
    return d;
}

uint64_t DsModel::session_bytes() const { return 64 * MiB; }
uint64_t DsModel::slot_buffer_bytes(int) const { return 1 * MiB; }

core::KvFloorShape DsModel::kv_floor_shape(int) const {
    core::KvFloorShape s;
    s.label = "CUDA0";
    s.plan.slots = 1;
    s.plan.context = ctx_;
    s.plan.conv = [](int64_t pos) { return (uint64_t) pos * 1024; };
    s.after = 0;
    return s;
}

core::ExpertTier::Reserve DsModel::tier_reserve(int) const {
    core::ExpertTier::Reserve r;
    r.copies = 512 * MiB;
    r.homes = 2560 * MiB;
    r.beside_homes = 1024 * MiB;
    r.modules = 512 * MiB;
    return r;
}

core::ExpertTierSpec DsModel::tier_spec(int) const {
    core::ExpertTierSpec s;
    s.n_embd = 256;
    s.n_ff = 256;
    for (const ExpertLayer& e : pack_.experts) {
        core::ExpertTierSpec::Layer l;
        l.blob_bytes = e.blob_bytes;
        s.layers.push_back(l);
    }
    return s;
}

uint64_t tensor_dev_bytes(const std::string&, const TensorRef& t, bool) { return t.bytes; }
bool dspark_weight_bytes(const Pack&, int, const std::string&, uint64_t&, std::string&) { return false; }
bool f32_range_is_bf16(int, uint64_t, uint64_t, bool&, std::string&) { return false; }

bool open_pack(const std::string&, Pack& p, std::string&) {
    p.geo.n_layers = kLayers;
    p.geo.n_expert = kExperts;
    p.geo.n_used = 8;
    p.geo.context_length = 65536;
    p.geo.compress_ratio.assign(kLayers, 0);
    p.geo.compress_ratio[2] = 4;
    ExpertLayer el;
    el.gu_type = el.d_type = 39;
    el.blob_bytes = kBlob;
    p.experts.assign(kLayers, el);
    p.engram.present = true;
    p.engram.rows = 100000;
    p.engram.row_bytes = 144;
    return true;
}
}  // namespace basalt::models::deepseek41

int main() {
    using namespace basalt::models::deepseek41;
    int failures = 0;

    auto base_ask = [] {
        basalt::model::MemoryAsk a;
        a.req.paths = {"synthetic"};
        a.req.vram_reserve_given = true;
        a.req.vram_reserve_mib = 512;
        a.req.ple_io = "direct";
        a.req.ple_row_cache = 250000000;   // cache_index_bytes ~ 2.0 GiB (exceeds tight 1 GiB budget)
        a.cards = {{0, 0, 8 * GiB, 16 * GiB}};
        a.context = 8192;
        a.kv = "fp8";
        return a;
    };

    const uint64_t ple_bytes = basalt::ngram::PleReader::cache_index_bytes(250000000);
    if (ple_bytes < 1500 * MiB) {
        std::fprintf(stderr, "unexpected ple cache index size: %llu\n", (unsigned long long) ple_bytes);
        return 1;
    }

    // 1. Live HostMemory path: tight RAM refuses --ple-row-cache; crediting host reclaim makes it succeed.
    {
        g_have_host_mem = true;
        g_available = 3 * GiB;   // 3 GiB - 2 GiB reserve = 1 GiB < ~2 GiB ple_row_cache
        g_container = g_container_limit = ~uint64_t{0};
        g_phys_total = 128 * GiB;
        g_reserve_bytes = 2 * GiB;
        basalt::platform::HostMemory live_hm;
        basalt::platform::host_available_memory(live_hm);

        basalt::model::MemoryAsk tight = base_ask();
        basalt::model::apply_host_reclaim(tight, live_hm, 0, g_phys_total);
        basalt::model::MemoryPlan p_tight;
        DsModel::plan_memory(tight, p_tight);
        if (p_tight.reason.find("--ple-row-cache") == std::string::npos) {
            std::fprintf(stderr, "expected --ple-row-cache refusal when tight, got reason='%s' why='%s'\n",
                         p_tight.reason.c_str(), p_tight.why.c_str());
            ++failures;
        }

        basalt::model::MemoryAsk reclaimed = base_ask();
        basalt::model::apply_host_reclaim(reclaimed, live_hm, 8 * GiB, g_phys_total);
        basalt::model::MemoryPlan p_rec;
        DsModel::plan_memory(reclaimed, p_rec);
        if (!p_rec.reason.empty() || !p_rec.why.empty() || p_rec.host.ple != ple_bytes) {
            std::fprintf(stderr, "reclaimed --ple-row-cache failed: reason='%s' why='%s' ple=%llu\n",
                         p_rec.reason.c_str(), p_rec.why.c_str(), (unsigned long long) p_rec.host.ple);
            ++failures;
        }
    }

    // 2. Fallback when host_available_memory() fails: checks ask.host_available - ram_reserve(), and allows 0 (unknown).
    {
        g_have_host_mem = false;
        g_reserve_bytes = 2 * GiB;
        basalt::model::MemoryAsk tight = base_ask();
        tight.host_available = 3 * GiB;
        basalt::model::MemoryPlan p_tight, p_rec, p_unknown;
        DsModel::plan_memory(tight, p_tight);
        basalt::model::reclaim_host(tight, 8 * GiB, g_phys_total);
        DsModel::plan_memory(tight, p_rec);
        basalt::model::MemoryAsk unknown = base_ask();
        unknown.host_available = 0;
        DsModel::plan_memory(unknown, p_unknown);
        if (p_tight.reason.find("--ple-row-cache") == std::string::npos ||
            !p_rec.reason.empty() || !p_rec.why.empty() ||
            !p_unknown.reason.empty() || !p_unknown.why.empty()) {
            std::fprintf(stderr, "fallback --ple-row-cache mismatch: tight='%s' rec='%s' unk='%s'\n",
                         p_tight.reason.c_str(), p_rec.reason.c_str(), p_unknown.reason.c_str());
            ++failures;
        }
    }

    // 3. Split-domain cgroup with high --ram-reserve-mib: host clamps to phys (128G) while leaf clamps to 72G ->
    // zero false SSD spill, matching a direct 100G host / 72G cgroup reading.
    {
        g_have_host_mem = true;
        g_phys_total = 128 * GiB;
        g_reserve_bytes = 32 * GiB;
        g_available = 40 * GiB;
        g_container = 60 * GiB;
        g_container_limit = 72 * GiB;
        basalt::platform::HostMemory live_hm;
        basalt::platform::host_available_memory(live_hm);

        basalt::model::MemoryAsk cg = base_ask();
        cg.req.ple_row_cache = 0;
        cg.cards = {{0, 0, 8 * GiB, 16 * GiB}};
        basalt::model::MemoryPlan p_tight, p_rec, p_direct;
        basalt::model::apply_host_reclaim(cg, live_hm, 0, g_phys_total);
        DsModel::plan_memory(cg, p_tight);
        basalt::model::apply_host_reclaim(cg, live_hm, 60 * GiB, g_phys_total);
        DsModel::plan_memory(cg, p_rec);

        g_available = 100 * GiB;
        g_container = 72 * GiB;
        basalt::platform::HostMemory direct_hm;
        basalt::platform::host_available_memory(direct_hm);
        basalt::model::apply_host_reclaim(cg, direct_hm, 0, g_phys_total);
        DsModel::plan_memory(cg, p_direct);

        if (!p_tight.reason.empty() || !p_tight.why.empty() ||
            !p_rec.reason.empty() || !p_rec.why.empty() || !p_direct.reason.empty() || !p_direct.why.empty() ||
            p_tight.host.expert_bytes >= kExperts * kUnit ||
            p_rec.host.expert_bytes != kExperts * kUnit ||
            p_rec.host.expert_bytes != p_direct.host.expert_bytes) {
            std::fprintf(stderr, "deepseek41 split-domain cgroup mismatch: tight=%llu rec=%llu direct=%llu want=%llu (%s / %s)\n",
                         (unsigned long long) p_tight.host.expert_bytes,
                         (unsigned long long) p_rec.host.expert_bytes,
                         (unsigned long long) p_direct.host.expert_bytes,
                         (unsigned long long) (kExperts * kUnit),
                         p_rec.reason.c_str(), p_rec.why.c_str());
            ++failures;
        }
    }

    if (failures == 0) std::printf("deepseek41_memory_plan_test: ok\n");
    return failures ? 1 : 0;
}
