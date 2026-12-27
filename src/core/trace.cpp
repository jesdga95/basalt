// src/core/trace.cpp - the event rings of trace_ring.hpp, and the NVTX side of trace.hpp: the "basalt" domain, its
// registered site names and the range and mark calls. The one file that includes <nvtx3/nvToolsExt.h>, whose functions
// compile into every file that includes it.
#include "basalt/core/trace.hpp"
#include "basalt/core/trace_ring.hpp"

#if defined(BASALT_NVTX) && BASALT_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace basalt::core::trace {

std::array<std::unique_ptr<Ring>, kLanes>& rings() {
    static auto* const table = new std::array<std::unique_ptr<Ring>, kLanes>();
    return *table;
}

Ring* lane_ring(int lane) {
    return (lane >= 0 && lane < kLanes) ? rings()[(size_t) lane].get() : nullptr;
}

void enable_rings(size_t entries) {
    for (int lane = 0; lane < kLanes; ++lane) rings()[lane] = std::make_unique<Ring>(entries);
    ring_on.store(true, std::memory_order_release);
}

void disable_rings() {
    ring_on.store(false, std::memory_order_relaxed);
    for (auto& r : rings()) r.reset();
}

void push_event(uint8_t kind, uint64_t t0_ns, uint64_t t1_ns, uint8_t site, int64_t payload,
                int32_t slot) {
    if (!ring_on.load(std::memory_order_acquire)) return;   // acquire: seeing the flag means seeing the rings
    const uint8_t lane = thread_lane;
    if (lane >= kLanes) { unbound_drops.fetch_add(1, std::memory_order_relaxed); return; }   // unbound thread
    Ring* const r = rings()[lane].get();
    if (r == nullptr) return;
    const Event e{t0_ns, t1_ns, payload, site, kind, lane, 0, slot};
    r->push(e);
}

#if defined(BASALT_NVTX) && BASALT_NVTX
namespace {

constexpr uint32_t kCommandCategory = 1;
constexpr int kNamedSites = (int) Site::kGeneric + 1;

struct Domain {
    nvtxDomainHandle_t handle;
    nvtxStringHandle_t names[kNamedSites];
    Domain() : handle(nvtxDomainCreateA("basalt")) {
        for (int i = 0; i < kNamedSites; ++i) names[i] = nvtxDomainRegisterStringA(handle, site_name((Site) i));
        nvtxDomainNameCategoryA(handle, kCommandCategory, "command");
    }
};

const Domain& domain() {
    static const Domain d;
    return d;
}

nvtxEventAttributes_t attrs(const Domain& d, Site s, int64_t payload) {
    nvtxEventAttributes_t a = {};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    a.message.registered = d.names[(int) s < kNamedSites ? (int) s : (int) Site::kGeneric];
    a.category = kCommandCategory;
    a.payloadType = NVTX_PAYLOAD_TYPE_INT64;
    a.payload.llValue = payload;
    return a;
}

}  // namespace

void nvtx_push(Site s, int64_t payload) {
    const Domain& d = domain();
    const nvtxEventAttributes_t a = attrs(d, s, payload);
    nvtxDomainRangePushEx(d.handle, &a);
}

void nvtx_pop() { nvtxDomainRangePop(domain().handle); }

void nvtx_mark(Site s, int64_t payload) {
    const Domain& d = domain();
    const nvtxEventAttributes_t a = attrs(d, s, payload);
    nvtxDomainMarkEx(d.handle, &a);
}
#else
void nvtx_push(Site, int64_t) {}
void nvtx_pop() {}
void nvtx_mark(Site, int64_t) {}
#endif

}  // namespace basalt::core::trace
