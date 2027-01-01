#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/ram_load.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace basalt::prefill {
using namespace detail;

namespace {

// Nominal pinned host<->device DMA efficiency relative to raw NVML PCIe link line rate (matches load/helpers.cpp).
constexpr double kNvmlCopyShare = 0.9;

double device_mem_bw(int dev) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess ||
        khz <= 0 || bits <= 0) {
        (void) cudaGetLastError();
        return 0.0;
    }
    return 2.0 * (double) khz * 1e3 * ((double) bits / 8.0);
}

}  // namespace

void Prefill::set_ring_peer(core::PeerExperts* peer) {
    impl_->ring_peer = peer != nullptr && peer->valid() ? peer : nullptr;
}

void Prefill::set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device) {
    const bool on = res != nullptr && cache != nullptr && device >= 0;
    impl_->remote_res = on ? res : nullptr;
    impl_->remote_cache = on ? cache : nullptr;
    impl_->remote_dev = on ? device : -1;
}

void Prefill::set_peer_share(bool on) { impl_->peer_share = on; }
int64_t Prefill::peer_split_defer_max() const {
    return impl_->pp ? std::min<int64_t>(impl_->pp->T_max, kPeerSplitDeferMax) : 0;
}

void Prefill::set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
    if (layer_end < 0 && impl_->g != nullptr) layer_end = impl_->g->n_layers;   // after init: resolved here
    stage_lb_ = layer_begin;
    stage_le_ = layer_end;
    next_ = next;
    if (layer_begin == 0) {   // the first stage reads its tokens, not rows a stage before it left
        hand_in_ = nullptr;
        rows_in_place_ = false;
    }
}

static bool peer_all_in_place(const core::ModelGeometry& g, const MmqPlan& mp) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.native || MMQ_GROUP > mmq::kGatherGroupMax || lay.fmt.size() < (size_t) g.n_layers) return false;
    bool any = false;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if ((size_t) l >= mp.layer.size() || !mp.layer[(size_t) l]) continue;
        any = true;
        const auto& f = lay.fmt[(size_t) l];
        const int ut = f.up_type >= 0 ? f.up_type : f.gu_type;
        if (mmq::read_past_bytes(f.gu_type, g.n_embd) != 0 ||
            mmq::read_past_bytes(ut, g.n_embd) != 0 ||
            mmq::read_past_bytes(f.d_type, g.n_ff) != 0)
            return false;
    }
    return any;
}

// The peer card's prompt buffers for routed-only chunks of up to `Tp` tokens in launches of up to `G` rows: the shared
// transport's dimensions, in one place so that the tier's reserve and the allocation count the same bytes.
static PeerShare::Dims share_dims(const core::ModelGeometry& g, int64_t Tp, int64_t G, const MmqPlan& mp) {
    const bool zc = peer_all_in_place(g, mp);
    PeerShare::Dims d;
    d.n_embd = g.n_embd;
    d.n_ff = g.n_ff;
    d.group_bytes = zc ? MMQ_SCALES : (peer_down_at(mp) + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES);
    d.act_bytes = mmq::q8_bytes(Tp, g.n_embd);
    d.max_tokens = (int) Tp;
    d.max_rows = Tp * g.n_expert_used;   // no row cap: only the row tables grow with it
    d.n_expert = (int) g.n_expert;
    d.launch_experts = MMQ_GROUP;
    d.launch_rows = G;
    // In-place layers only stage the 16-byte scale tails per expert, so two buffers overlap point_group with MMQ.
    d.stage_bufs = zc ? 2 : 1;
    d.bufs = 2;
    d.reduce_tokens = (int) Tp;
    return d;
}

// Every routed-only chunk below `kStreamAllMinPeer` can send a balanced share of peer-resident experts; capping
// per-launch rows at `kPeerLaunchRowsMax` bounds peer scratch memory across all routed-only chunk sizes.
static int64_t peer_tokens(int64_t chunk) {
    return std::min<int64_t>(chunk, Prefill::kStreamAllMinPeer - 1);
}

static int64_t peer_launch_rows(int64_t Tp) {
    return std::min<int64_t>(Tp, kPeerLaunchRowsMax);
}

Prefill::PeerMemory Prefill::peer_memory(const core::ModelGeometry& g, int64_t chunk) {
    if (!mmq_plan().any || chunk <= 0) return {};
    const int64_t Tp = peer_tokens(chunk);
    const auto dims = share_dims(g, Tp, peer_launch_rows(Tp), mmq_plan());
    const uint64_t host = PeerShare::host_bytes(dims);
    const uint64_t mappings = core::pin_mapping_bytes(host);
    return {PeerShare::main_bytes(dims) + mappings, PeerShare::peer_bytes(dims) + mappings, host};
}

bool Prefill::set_peer(core::PeerExperts* peer, std::string& err, PeerOptions opts) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    if (!mmq_plan().any) {
        m.pp.reset();
        if (mmq_plan().mx8_any || mmq_plan().stq_any) return true;   // MXFP8 / STQ-PAIR1 run on CUDA0, reading peer/RAM blobs via staging
        err = "prefill peer: needs the MMQ prompt path";
        return false;
    }
    int prim = m.device;
    if (prim < 0) cudaGetDevice(&prim);
    const core::OnDevice od(prim);

    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->T_max = peer_tokens(m.T_max);
    pp->G = peer_launch_rows(pp->T_max);
    pp->cap_rows = pp->T_max * K;
    pp->dev = peer->device();
    pp->share = std::make_unique<PeerShare>();
    std::string e2;
    const bool ok = pp->share->open(prim, pp->dev, share_dims(*m.g, pp->T_max, pp->G, mmq_plan()), e2);
    size_t fb = 0, tb = 0;
    {
        const core::OnDevice op(pp->dev);
        basalt::core::gpu_mem_info(&fb, &tb);
    }
    if (!ok) {
        cudaGetLastError();
        err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib)";
        return false;
    }

    const core::DeviceRates r0 = core::device_rates(prim);
    const core::DeviceRates r1 = core::device_rates(pp->dev);
    const double link0 = (opts.measured_links && opts.main_link_gbps > 0.0) ? opts.main_link_gbps * 1e9
                                                                            : r0.link_bytes * kNvmlCopyShare;
    const double link1 = (opts.measured_links && opts.peer_link_gbps > 0.0) ? opts.peer_link_gbps * 1e9
                                                                            : r1.link_bytes * kNvmlCopyShare;
    int peer_major = 0;
    const bool peer_no_fp4 =
        cudaDeviceGetAttribute(&peer_major, cudaDevAttrComputeCapabilityMajor, pp->dev) == cudaSuccess &&
        peer_major < 10;
    const uint64_t blob0 = (uint64_t) basalt::kernels::cpu::expert_layout().max_blob;
    pp->rates = analytical_peer_rates(link0, r0.sm_hz, device_mem_bw(prim),
                                      link1, r1.sm_hz, device_mem_bw(pp->dev),
                                      fp4_pack(), peer_no_fp4, N, FF, blob0);

    basalt::log::info("basalt prefill",
                      "peer balance (links %.1f/%.1f GB/s; peer mmq %.1f us + %.2f us/row; "
                      "main fp4 %.1f us + %.2f us/row; main mmq %.1f us + %.2f us/row)",
                      pp->rates.link0 * 1e-9, pp->rates.link1 * 1e-9,
                      pp->rates.peer_mmq_a * 1e6, pp->rates.peer_mmq_b * 1e6,
                      pp->rates.main_fp4_a * 1e6, pp->rates.main_fp4_b * 1e6,
                      pp->rates.main_mmq_a * 1e6, pp->rates.main_mmq_b * 1e6);
    basalt::log::info("basalt prefill", "peer GPU %d computes balanced experts' rows of routed chunks up to %lld tokens "
                      "(launch_rows %lld), with compact group buffers and peer-side reduction; %zu MiB left free on it",
                      pp->dev, (long long) pp->T_max, (long long) pp->G, fb >> 20);
    m.pp = std::move(pp);
    return true;
}

void PeerStage::must(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill peer stage: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool PeerStage::setup(int peer_dev, size_t blob_bytes) {
    if (ok && dev == peer_dev && bytes >= blob_bytes) return true;
    release();
    dev = peer_dev;
    if (cudaGetDevice(&primary_dev) != cudaSuccess) { cudaGetLastError(); release(); return false; }
    bytes = blob_bytes;
    for (int i = 0; i < kBufs; ++i)
        if (cudaHostAlloc((void**) &buf[i], bytes, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); release(); return false; }
    // h2d is recorded on the primary's copy stream, so it belongs to the current (primary) device; the rest to the peer
    for (int i = 0; i < kBufs; ++i)
        if (cudaEventCreateWithFlags(&h2d[i], cudaEventDisableTiming) != cudaSuccess) { release(); return false; }
    const core::OnDevice od(dev);
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { release(); return false; }
    for (int i = 0; i < kBufs; ++i)
        if (cudaEventCreateWithFlags(&d2h[i], cudaEventDisableTiming) != cudaSuccess) { release(); return false; }
    ok = true;
    return true;
}

void PeerStage::copy(void* dst, const void* src, size_t nbytes, cudaStream_t copy_stream) {
    const int b = n++ % kBufs;
    {
        const core::OnDevice od(dev);
        must(cudaStreamWaitEvent(stream, h2d[b], 0), "wait for the buffer's previous host-to-device copy");
        must(cudaMemcpyAsync(buf[b], src, nbytes, cudaMemcpyDeviceToHost, stream), "device-to-host copy");
        must(cudaEventRecord(d2h[b], stream), "record the device-to-host copy");
    }
    must(cudaStreamWaitEvent(copy_stream, d2h[b], 0), "wait for the device-to-host copy");
    must(cudaMemcpyAsync(dst, buf[b], nbytes, cudaMemcpyHostToDevice, copy_stream), "host-to-device copy");
    must(cudaEventRecord(h2d[b], copy_stream), "record the host-to-device copy");
}

void PeerStage::release() {
    ok = false;
    if (dev >= 0) {
        const core::OnDevice od(dev);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < kBufs; ++i)
            if (d2h[i]) { cudaEventDestroy(d2h[i]); d2h[i] = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
    if (primary_dev >= 0) {
        const core::OnDevice op(primary_dev);
        for (int i = 0; i < kBufs; ++i)
            if (h2d[i]) {
                cudaEventSynchronize(h2d[i]);
                cudaEventDestroy(h2d[i]);
                h2d[i] = nullptr;
            }
    }
    for (int i = 0; i < kBufs; ++i) {
        if (buf[i]) { cudaFreeHost(buf[i]); buf[i] = nullptr; }
        d2h[i] = h2d[i] = nullptr;
    }
    stream = nullptr;
    n = 0;
    dev = -1;
    primary_dev = -1;
}

}  // namespace basalt::prefill
