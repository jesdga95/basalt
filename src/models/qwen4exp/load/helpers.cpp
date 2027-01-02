#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "helpers.hpp"

namespace basalt::models::qwen4exp::generate {

// A start-ending failure: one `basalt error:` line, which the server shows as the reason.  Returns the exit code.
int fatal_start_error(const std::string& text) {
    basalt::log::error("basalt", "%s", text.c_str());
    return 1;
}
void checkpoint_parts(const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss,
                      const std::vector<std::unique_ptr<GpuStage>>& stages, const basalt::core::SessionState* tp_ss,
                      uint64_t& bytes, std::vector<uint64_t>& parts) {
    bytes = 0;
    parts.clear();
    uint64_t state_bytes = basalt::core::conversation_checkpoint_bytes(ss, g);
    for (const auto& st : stages) state_bytes += basalt::core::conversation_checkpoint_bytes(st->ss, g);
    if (tp_ss != nullptr) state_bytes += basalt::core::conversation_checkpoint_bytes(*tp_ss, g);
    if (state_bytes == 0) return;
    bytes = state_bytes + basalt::core::kRunningHeadBytes;
    parts.push_back(bytes >= basalt::core::CheckpointBytes::allocator_type::kMinBytes ? bytes : 0);
}

bool arena_skip(const std::vector<std::string>& shards, const basalt::core::Json& meta, const basalt::core::PackFiles& pack,
                std::set<std::string>& skip, std::string& err) {
    if (!basalt::core::NativeDense::served_names(shards, true, skip, err)) return false;
    // the projections the pack holds as int8 copies are served from those (meta.dense_i8; an int8-only pack has no GGUF
    // blocks for them)
    if (const basalt::core::Json* di = meta.get("dense_i8"))
        if (const basalt::core::Json* t = di->get("tensors"))
            for (const auto& kv : t->members)
                if (basalt::core::NativeDense::projection_name(kv.first)) skip.insert(kv.first);
    // the projections the pack holds as dense STQ-Trellis copies are served from those (meta.dense_stq)
    if (const basalt::core::Json* ds = meta.get("dense_stq"))
        if (const basalt::core::Json* t = ds->get("tensors"))
            for (const auto& kv : t->members)
                if (basalt::core::NativeDense::projection_name(kv.first)) skip.insert(kv.first);
    skip.insert("output.weight");
    // a PLE key the dense index holds in BF16 stays in the arena
    if (!basalt::core::NativeDense::keep_unquantized_ple_key(pack, skip, err)) return false;
    skip.insert("token_embd.weight");
    return true;
}

// " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the error first)
std::string vram_free_note() {
    (void) cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

/// Calls `f` with the tensor name of every row of a pack index (the first field of each non-comment line).
bool for_each_index_name(const basalt::core::FileRange& index, const std::function<void(const std::string&)>& f) {
    std::vector<uint8_t> raw;
    std::string err;
    if (!basalt::core::read_range(index, raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        char name[256];
        if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%255s", name) != 1) continue;
        f(name);
    }
    return true;
}


int argmax(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = (int) i;
    return best;
}

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share for a x16 link) from 20 GB/s
// up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about what the
// x16 share costs.  Continuous, so a reading near either edge does not move the share by a large part of its range.
double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

// The most experts one adaptive round swaps into the VRAM tier, for a link measured at `gbps`.  A round's copies run
// over the link beside the next decode window and share it with the window's own host traffic, so their bytes must
// stay a small part of what the link moves in a window: `base` from 50 GB/s up, below that in proportion to the
// bandwidth, at least `floor`.
int adapt_swaps_for_gbps(double gbps, int base, int floor) {
    if (gbps <= 0.0 || gbps >= 50.0) return base;
    return std::max(floor, (int) std::lround((double) base * gbps / 50.0));
}

// The chunk size from which one card streams every expert, for a link measured at `gbps`.  Streaming them all costs
// one pass of the non-resident experts over the link and leaves the CPU pool idle; a routed chunk moves only the
// share the pool does not take, and the pool's time grows with the chunk.  The crossover therefore moves up as the
// link slows: `base` from 50 GB/s up, below that in inverse proportion to the bandwidth, in steps of 1024 tokens,
// at most `cap`.
int64_t stream_all_min_for_gbps(double gbps, int64_t base, int64_t cap) {
    if (gbps <= 0.0 || gbps >= 50.0) return base;
    const int64_t t = (int64_t) std::ceil((double) base * 50.0 / gbps / 1024.0) * 1024;
    return std::clamp<int64_t>(t, base, cap);
}

// The current card's host-to-device rate the plans use: the startup probe's best burst, or under --reproducible the
// link the driver reports (generation and width, never timed) times what a copy reaches of it, so every start plans the
// same.  `how` (when given) says which, for the log; 0 when neither can say.
double link_gbps(bool reproducible, std::string* how, const std::function<void()>& quiet) {
    if (!reproducible) {
        if (how == nullptr) return basalt::core::probe_h2d_gbps(nullptr, quiet);
        std::string bursts;
        const double gbps = basalt::core::probe_h2d_gbps(&bursts, quiet);
        *how = "best of " + bursts;
        return gbps;
    }
    constexpr double kCopyShare = 0.9;   // what a host-to-device copy reaches of the link's line rate
    if (how != nullptr) *how = "the driver's link rate x 0.9, not probed";
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return basalt::core::device_rates(dev).link_bytes * kCopyShare / 1e9;
}

bool peer_moe_tail_ok() {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    for (size_t l = 0; l < lay.fmt.size(); ++l) {
        const auto& f = lay.fmt[l];
        if (!basalt::kernels::dec_moe_layer_ok(f, true)) return false;
        if (f.gu_act == basalt::kernels::cpu::kNativeActF32 && lay.has_per_expert((int) l)) return false;   // mixed-rate layers stay host-planned
    }
    return true;
}

}  // namespace
