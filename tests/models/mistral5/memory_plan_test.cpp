// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr int layers = 28, experts = 512;
constexpr uint64_t blob = 3342336;   // two MXFP4 matrices of 768 x 4096
constexpr uint64_t unit = layers * blob;
uint64_t available = 50 * GiB;
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    return true;
}
uint64_t total_physical_memory() { return 64 * GiB; }
uint64_t ram_reserve() { return 2 * GiB; }
}  // namespace basalt::platform

namespace basalt::core {
uint64_t ram_padded(uint64_t) { std::abort(); }
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
}  // namespace basalt::core

// The single-card and peer dry runs must never enter the tensor-mode path.
namespace basalt::kernels {
bool mx_screen_supported(int) noexcept { std::abort(); }
size_t mx_screen_bytes(int, int64_t) { std::abort(); }
size_t mx_vproxy_bytes(int, int64_t) { std::abort(); }
size_t mx_vhead_scratch_bytes() { std::abort(); }
bool mx_vhead_supported(int, int, int) { std::abort(); }
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t[2], int, int, int, bool, int, const std::vector<float>&) { std::abort(); }
std::vector<float> tp_layer_slot_weights(int) { std::abort(); }
uint64_t tp_cache_side_bytes(uint64_t, uint64_t, int, int, int) { std::abort(); }
int verify_window_rows(const model::LoadRequest&, int) { std::abort(); }
uint64_t tp_slot_bytes(const Geometry&, bool, int) { std::abort(); }
uint64_t batch_bytes(const Geometry&, int, int, int64_t, bool, bool, bool) { std::abort(); }

bool open_pack(const std::string&, Pack& p, std::string&) {
    p.geo.n_moe = layers;
    p.geo.n_expert = experts;
    p.geo.n_used = 10;
    p.geo.context_length = 262144;
    p.geo.vision = true;
    p.experts.assign(layers, ExpertLayer{39, 39, 0, blob});
    for (const char* name : {"output", "output_norm", "readout"}) p.tensors[name].bytes = 4096;
    return true;
}

Sizing size_start(const Geometry&, KvFmt, bool, int, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>&, uint64_t) {
    Sizing z;
    if (req.kv_host_vmm) {
        z.kv_per_token = 1152;
        z.kv_host_bytes = 4224ull * (uint64_t) context;
    } else {
        z.kv_per_token = 5376;
    }
    return z;
}
uint64_t vhead_bytes(const Geometry&, const std::vector<ExpertLayer>&, const Sizing&, int, uint64_t, uint64_t) { return 0; }
core::ExpertTier::Reserve tier_reserve(const Sizing&) {
    core::ExpertTier::Reserve r;
    r.copies = GiB;
    r.homes = r.beside_homes = 6 * GiB;   // no extra slots past the homes
    return r;
}
uint64_t cell_bytes(const Geometry&, KvFmt, bool) { return 0; }
uint64_t scratch_bytes(const Geometry&, int, int, int64_t, bool) { return 0; }
uint64_t ImageEncoder::staged_bytes(const Geometry&) { return 0; }
uint64_t ImageEncoder::resident_bytes(const Geometry&) { return 4 * GiB; }
uint64_t draft_head_bytes(const Geometry&, size_t) { return 0; }
std::string read_draft_ids(int, std::vector<int32_t>&, std::string&, std::string&) { return {}; }
}  // namespace basalt::models::mistral5

int main() {
    basalt::model::MemoryAsk ask;
    ask.req.paths = {"metadata"};
    ask.req.vram_reserve_given = true;
    ask.req.vram_reserve_mib = 512;
    ask.cards = {{0, 0, 14 * GiB, 16 * GiB}};
    ask.context = 32768;
    ask.kv = "fp8";
    int failures = 0;
    const auto check = [&](uint64_t budget, int ram, int gpu, int cache = 0, int peer = 0) {
        ask.req.resident_budget = budget;
        ask.req.expert_cache = cache;
        ask.host_available = available;
        basalt::model::MemoryPlan p;
        basalt::models::mistral5::plan_memory(ask, p);
        // A spill here needs the 4 GiB floor (two full layers are smaller). Count the spare and its pins too.
        const uint64_t pinned = p.host.expert_bytes + unit;
        const uint64_t used = basalt::core::plan_reserve(basalt::platform::ram_reserve()) + pinned +
                              basalt::core::pin_tracking_bytes(pinned);
        const bool cache_fits = ram + gpu + peer >= experts || used + basalt::core::kMinFileCacheBytes <= available;
        if (p.reason.empty() && p.why.empty() && p.cards.size() == (peer ? 2u : 1u) && p.cards[0].experts == gpu * layers &&
            (!peer || p.cards[1].experts == peer * layers) && p.host.expert_bytes == ram * unit &&
            p.host.experts == (experts - gpu - peer) * layers && cache_fits) return;
        std::fprintf(stderr, "budget %llu cache %d: got %llu RAM bytes and %lld/%lld card slots, wanted %llu and %d/%d. %s%s %s\n",
                     (unsigned long long) budget, cache, (unsigned long long) p.host.expert_bytes,
                     p.cards.empty() ? -1LL : (long long) p.cards[0].experts,
                     p.cards.size() < 2 ? 0LL : (long long) p.cards[1].experts, (unsigned long long) (ram * unit),
                     gpu * layers, peer * layers, cache_fits ? "" : "cache floor lost. ", p.reason.c_str(), p.why.c_str());
        ++failures;
    };
    // The card holds 143 copies per layer or 86 homes. One byte short of full RAM coverage switches to homes.
    check(GiB, 11, 86);
    check(30 * GiB, 344, 86);
    check(unit - 1, 0, 86);
    check(experts * unit - 1, experts - 86, 86);
    check(experts * unit, experts, 143);
    check(64 * GiB, experts, 143);
    check(0, experts, 143);
    check(0, experts, 16, 448);
    check(30 * GiB, 344, 16, 448);

    // Keep the file cache beside both reserves, pin tracking and one spare, even with a large cap.
    available = 12 * GiB;
    check(0, 43, 86);
    check(GiB, 11, 86);
    check(4 * GiB, 43, 86);   // 45 slots fit the cap alone
    check(30 * GiB, 43, 86);

    // A second card holds another 86 experts per layer. The resident cap still applies to the remaining experts.
    ask.req.gpus.mode = basalt::program::GpuMode::Peer;
    ask.req.gpus.cards = {{0, {}, 0, "main", 14 * GiB}, {1, {}, 1, "peer", 8 * GiB}};
    ask.req.peer_reserve_mib = 512;
    ask.cards.push_back({1, 1, 8 * GiB, 8 * GiB});
    check(0, 43, 86, 0, 86);
    check(GiB, 11, 86, 0, 86);
    check(4 * GiB, 43, 86, 0, 86);

    // --vision-gpu on another card: the resident encoder's bytes are checked against that card's room and listed as
    // an offload card, and no pinned host staging is counted for it.
    {
        basalt::model::MemoryAsk v_ask;
        v_ask.req.paths = {"metadata"};
        v_ask.req.vram_reserve_given = true;
        v_ask.req.vram_reserve_mib = 512;
        v_ask.req.vision = true;
        v_ask.req.vision_device = 1;
        v_ask.cards = {{0, 0, 14 * GiB, 16 * GiB}};
        v_ask.context = 32768;
        v_ask.kv = "fp8";
        v_ask.host_available = 64 * GiB;
        v_ask.offloads = {{"vision", 1, 1, 2 * GiB, 8 * GiB}};
        basalt::model::MemoryPlan tight;
        basalt::models::mistral5::plan_memory(v_ask, tight);
        if (tight.why.find("--vision-gpu 1 needs 4096 MiB") == std::string::npos || tight.offload_cards.empty())
            std::fprintf(stderr, "vision offload refusal: %s\n", tight.why.c_str()), ++failures;
        v_ask.offloads[0].free = v_ask.offloads[0].total = 8 * GiB;
        basalt::model::MemoryPlan fits, plain;
        basalt::models::mistral5::plan_memory(v_ask, fits);
        v_ask.req.vision = false;
        basalt::models::mistral5::plan_memory(v_ask, plain);
        if (!fits.why.empty() || fits.offload_cards.size() != 1 || fits.offload_cards[0].role != "vision" ||
            fits.offload_cards[0].used() != 4 * GiB || fits.host.pinned != plain.host.pinned || !plain.offload_cards.empty())
            std::fprintf(stderr, "vision offload plan: why=%s cards=%zu pinned=%llu vs %llu\n", fits.why.c_str(),
                         fits.offload_cards.size(), (unsigned long long) fits.host.pinned,
                         (unsigned long long) plain.host.pinned),
            ++failures;
    }
    // Host KV reports indexer-only device bytes per token and counts host-VMM KV bytes in host.pinned.
    {
        basalt::model::MemoryAsk h_ask;
        h_ask.req.paths = {"metadata"};
        h_ask.req.vram_reserve_given = true;
        h_ask.req.vram_reserve_mib = 512;
        h_ask.cards = {{0, 0, 14 * GiB, 16 * GiB}};
        h_ask.context = 32768;
        h_ask.kv = "fp8";
        h_ask.host_available = 64 * GiB;
        basalt::model::MemoryPlan p_dev, p_host;
        basalt::models::mistral5::plan_memory(h_ask, p_dev);
        h_ask.req.kv_host_vmm = true;
        basalt::models::mistral5::plan_memory(h_ask, p_host);
        if (p_dev.cards[0].kv_per_token != 5376 || p_host.cards[0].kv_per_token != 1152 ||
            p_host.host.pinned != p_dev.host.pinned + 4224ull * 32768ull) {
            std::fprintf(stderr, "host KV plan mismatch: dev_tok=%llu host_tok=%llu dev_pin=%llu host_pin=%llu\n",
                         (unsigned long long) p_dev.cards[0].kv_per_token, (unsigned long long) p_host.cards[0].kv_per_token,
                         (unsigned long long) p_dev.host.pinned, (unsigned long long) p_host.host.pinned);
            ++failures;
        }
    }
    return failures ? 1 : 0;
}
