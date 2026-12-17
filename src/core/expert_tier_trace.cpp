#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::core {

bool ExpertTier::trace_open(std::string& err) {
    if (s_.diag_tier_trace.empty()) return true;
    trace_ = platform::open_file_utf8(s_.diag_tier_trace, "wb");
    if (!trace_) {
        err = "cannot open the expert-tier trace " + s_.diag_tier_trace;
        return false;
    }
    trace_t0_ = std::chrono::steady_clock::now();
    struct Header {
        char magic[8];
        uint32_t version, event_bytes;
        int32_t layers, experts, layer_lo, reserved;
        uint64_t header_bytes;
    } h = {};
    static_assert(sizeof(Header) == 40 && sizeof(TraceEvent) == 72);
    std::memcpy(h.magic, "BSTIER01", 8);
    h.version = 1;
    h.event_bytes = sizeof(TraceEvent);
    h.layers = n_layers_;
    h.experts = n_expert_;
    h.layer_lo = s_.profile_layer_lo;
    h.header_bytes = sizeof(Header) + (uint64_t) n_layers_ * sizeof(uint64_t);
    std::vector<uint64_t> sizes((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) sizes[(size_t) l] = s_.layers[(size_t) l].blob_bytes;
    const bool ok = std::fwrite(&h, sizeof h, 1, trace_) == 1 &&
                    (sizes.empty() || std::fwrite(sizes.data(), sizeof(uint64_t), sizes.size(), trace_) == sizes.size());
    if (!ok) {
        std::fclose(trace_);
        trace_ = nullptr;
        err = "cannot write the expert-tier trace " + s_.diag_tier_trace;
        return false;
    }
    trace_events_.reserve(4096);
    return true;
}

uint64_t ExpertTier::trace_time_ns() const {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - trace_t0_).count();
}

void ExpertTier::trace_add(uint32_t kind, int layer, int expert, int victim, uint32_t before, uint32_t after,
                           uint32_t flags, uint32_t count, uint64_t bytes, uint64_t wait_ns) {
    if (!trace_ || trace_full_noted_) return;
    if (trace_written_ + trace_events_.size() >= (uint64_t) std::max(s_.diag_tier_trace_events, 1)) {
        trace_full_noted_ = true;
        return;
    }
    TraceEvent e;
    e.sequence = trace_sequence_++;
    e.token = token_;
    e.time_ns = trace_time_ns();
    e.kind = kind;
    e.layer = layer;
    e.expert = expert;
    e.victim = victim;
    e.before = before;
    e.after = after;
    e.flags = flags;
    e.count = count;
    e.bytes = bytes;
    e.wait_ns = wait_ns;
    trace_events_.push_back(e);
}

void ExpertTier::trace_flush() {
    if (!trace_ || trace_events_.empty()) return;
    const size_t n = trace_events_.size();
    if (std::fwrite(trace_events_.data(), sizeof(TraceEvent), n, trace_) != n) {
        basalt::log::warn(s_.area.c_str(), "cannot write the expert-tier trace %s", s_.diag_tier_trace.c_str());
        std::fclose(trace_);
        trace_ = nullptr;
    } else {
        trace_written_ += n;
    }
    trace_events_.clear();
}

void ExpertTier::trace_close() {
    trace_flush();
    if (trace_) {
        std::fclose(trace_);
        trace_ = nullptr;
    }
    if (trace_full_noted_)
        basalt::log::info(s_.area.c_str(), "expert-tier trace stopped at %llu events", (unsigned long long) trace_written_);
}

}  // namespace basalt::core
