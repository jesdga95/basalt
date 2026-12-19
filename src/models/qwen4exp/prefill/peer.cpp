#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device.hpp"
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
#include <cmath>
#include <string>
#include <utility>
#include <memory>

namespace basalt::prefill {
using namespace detail;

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
int64_t Prefill::peer_routed_rows_max() const { return impl_->pp ? impl_->pp->T_max : 0; }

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

// The peer card's prompt buffers for routed-only chunks of up to `Tp` tokens in groups of `G` rows: the shared
// transport's dimensions, in one place so that the tier's reserve and the allocation count the same bytes.
static PeerShare::Dims share_dims(const core::ModelGeometry& g, int64_t Tp, int64_t G, const MmqPlan& mp) {
    PeerShare::Dims d;
    d.n_embd = g.n_embd;
    d.n_ff = g.n_ff;
    d.group_bytes = peer_down_at(mp) + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES;
    d.act_bytes = mmq::q8_bytes(Tp, g.n_embd);
    d.max_tokens = (int) Tp;
    d.max_rows = Tp * g.n_expert_used;   // no row cap: only the row tables grow with it
    d.n_expert = (int) g.n_expert;
    d.launch_experts = MMQ_GROUP;
    d.launch_rows = G;
    // one group buffer, as many as its own gathers had: the group's gather follows the last group's products
    d.stage_bufs = 1;
    d.bufs = 2;
    return d;
}

// The longest routed-only chunk peer card `dev` takes for chunks of up to `chunk` tokens: an NVFP4 pack's share on a
// card without FP4 tensor cores stops at kPeerNoFp4Rows, the main card's FP4 path being the faster past it.
static int64_t peer_tokens(int64_t chunk, int dev) {
    int major = 0;
    const bool no_fp4 = fp4_pack() && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        major < 10;
    return std::min<int64_t>({chunk, no_fp4 ? kPeerNoFp4Rows : kPeerSlowRows, Prefill::kStreamAllMinPeer - 1});
}

// The host-memory share was measured on matched cards and links. Different rates keep the existing resident-only
// peer path until the balance is measured there, without reserving a raw buffer on those configurations.
static ShareRates peer_ram_rates(const core::ModelGeometry& g, int main_dev, int peer_dev) {
    int main_sms = 0, peer_sms = 0;
    if (cudaDeviceGetAttribute(&main_sms, cudaDevAttrMultiProcessorCount, main_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&peer_sms, cudaDevAttrMultiProcessorCount, peer_dev) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    if (main_sms <= 0 || main_sms != peer_sms) return {};
    const core::DeviceRates r0 = core::device_rates(main_dev), r1 = core::device_rates(peer_dev);
    if (r0.link_bytes <= 0 || r0.sm_hz <= 0 || r0.link_bytes != r1.link_bytes || r0.sm_hz != r1.sm_hz) return {};
    return share_rates(r0.link_bytes, r0.sm_hz, r1.link_bytes, r1.sm_hz, g.n_embd, g.n_ff);
}

Prefill::PeerMemory Prefill::peer_memory(const core::ModelGeometry& g, int64_t chunk, int main_dev, int peer_dev) {
    if (!mmq_plan().any || chunk <= 0) return {};
    const int64_t Tp = peer_tokens(chunk, peer_dev);
    const auto dims = share_dims(g, Tp, Tp, mmq_plan());
    const uint64_t host = PeerShare::host_bytes(dims);
    const uint64_t mappings = core::pin_mapping_bytes(host);
    const size_t raw = peer_ram_rates(g, main_dev, peer_dev).rows0 > 0 ? peer_raw_bytes() : 0;
    return {PeerShare::main_bytes(dims) + mappings, PeerShare::peer_bytes(dims) + mappings + raw, host};
}

bool Prefill::set_peer(core::PeerExperts* peer, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    // The peer takes the rows of the routed-only chunks (below stream_all_min()) up to kPeerSlowRows tokens
    // (kPeerNoFp4Rows for an NVFP4 pack on a card without FP4 tensor cores): the activations and result rows cross
    // through host staging (cudaMemcpyPeerAsync) and the streamed ring stays off.  Where the main card would run a
    // layer's experts with MMQ too, the peer also takes the share of the routed experts in pinned host memory that the
    // two links and the two cards' products price lowest (peer_take), copied over its own link.
    if (!mmq_plan().any) {
        m.pp.reset();
        if (mmq_plan().mx8_any) return true;   // MXFP8 runs on CUDA0, reading peer/RAM blobs via staging
        err = "prefill peer: needs the MMQ prompt path";
        return false;
    }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->T_max = peer_tokens(m.T_max, peer->device());
    pp->G = pp->T_max;   // one expert never has more rows than the chunk has tokens
    pp->cap_rows = pp->T_max * K;
    int prim = 0;
    cudaGetDevice(&prim);
    pp->dev = peer->device();
    pp->share = std::make_unique<PeerShare>();
    std::string e2;
    const bool ok = pp->share->open(prim, pp->dev, share_dims(*m.g, pp->T_max, pp->G, mmq_plan()), e2);
    size_t fb = 0, tb = 0;
    pp->rates = peer_ram_rates(*m.g, prim, pp->dev);
    const size_t raw_bytes = pp->rates.rows0 > 0 ? peer_raw_bytes() : 0;
    bool raw_ok = false;
    {
        const core::OnDevice od(pp->dev);
        raw_ok = ok && raw_bytes > 0 && cudaMalloc((void**) &pp->raw, raw_bytes) == cudaSuccess;
        if (ok && raw_bytes > 0 && !raw_ok) {
            cudaGetLastError();
            pp->raw = nullptr;
        }
        basalt::core::gpu_mem_info(&fb, &tb);
    }
    if (!ok) {
        cudaGetLastError();
        err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib)";
        return false;
    }
    if (!raw_ok && raw_bytes > 0) {
        basalt::log::warn("basalt prefill", "peer GPU %d: no room for its buffer of experts from host memory; it "
                          "computes only the experts it holds", pp->dev);
    }
    basalt::log::info("basalt prefill", "peer GPU %d computes its experts' rows of each prompt chunk up to %lld tokens, with "
                      "compact group buffers%s; %zu MiB left free on it", pp->dev, (long long) pp->T_max,
                      raw_ok ? " and host expert sharing" : "", fb >> 20);
    m.pp = std::move(pp);
    return true;
}

}  // namespace basalt::prefill
