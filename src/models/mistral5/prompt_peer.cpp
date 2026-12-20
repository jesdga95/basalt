// src/models/mistral5/prompt_peer.cpp - a prompt pass with one second card that the main card reaches only through the host:
// the second card computes its homes' pairs where they live, stages part of each layer's page-locked RAM experts over its
// own link and computes theirs too, and sends back one weighted partial row a token. Its experts then cross no link, and
// the RAM experts' copies are split between the two cards' links.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {
constexpr uint64_t kPeerKeep = 64ull << 20;   // left free on the second card beside its staging

struct OnDevice {   // the current device for a scope
    int prev = 0;
    explicit OnDevice(int dev) {
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
    }
    ~OnDevice() { cudaSetDevice(prev); }
};
}  // namespace

void PromptPath::close_peer_run() {
    if (pr_.dev >= 0) {
        OnDevice on(pr_.dev);
        for (cudaStream_t s : {pr_.st, pr_.pcopy})
            if (s) {
                cudaStreamSynchronize(s);
                cudaStreamDestroy(s);
            }
        for (void* p : pr_.pbufs) cudaFree(p);
        if (pr_.pstaging) cudaFree(pr_.pstaging);
        for (int b = 0; b < 2; ++b)
            for (cudaEvent_t e : {pr_.hfree[b], pr_.pdone[b], pr_.pcopied[b], pr_.pstdone[b]})
                if (e) cudaEventDestroy(e);
    }
    for (cudaStream_t s : {pr_.out, pr_.in})
        if (s) {
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
        }
    for (int b = 0; b < 2; ++b)
        for (cudaEvent_t e : {pr_.ready[b], pr_.sent[b], pr_.pfree[b]})
            if (e) cudaEventDestroy(e);
    for (void* p : pr_.mbufs) cudaFree(p);
    for (void* h : {(void*) pr_.h_lat, (void*) pr_.h_ids, (void*) pr_.h_rw, (void*) pr_.h_part})
        if (h) cudaFreeHost(h);
    pr_ = PeerRun{};
}

// One second card that holds expert homes and that the main card cannot reach card to card: its pairs run there. The
// buffers are held for the session (a chunk's rows, the second card's product blocks and the host hand-off).
bool PromptPath::open_peer_run() {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().size() != 1 || tier->peer_homes() <= 0) return true;
    if (!direct_.empty() && direct_[0]) return true;   // card to card: its copies cost the main card's link no host leg
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, NL = g.n_moe, k = g.n_used, LT = g.n_latent, B = PeerRun::kBlock;
    const int64_t P = (int64_t) B * k;
    pr_.dev = tier->peers()[0]->device();
    bool ok = true;
    size_t pfree = 0;
    {
        OnDevice on(pr_.dev);
        ok = cudaStreamCreateWithFlags(&pr_.st, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&pr_.pcopy, cudaStreamNonBlocking) == cudaSuccess;
        for (int b = 0; b < 2 && ok; ++b)
            for (cudaEvent_t* e : {&pr_.hfree[b], &pr_.pdone[b], &pr_.pcopied[b], &pr_.pstdone[b]})
                ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        const auto pa = [&](size_t bytes) { return core::device_take(pr_.pbufs, bytes, ok); };
        pr_.lat = (float*) pa((size_t) kMaxChunk * LT * 4);
        pr_.part = (float*) pa((size_t) kMaxChunk * LT * 4);
        pr_.ids = (int32_t*) pa((size_t) kMaxChunk * k * 4);
        pr_.rw = (float*) pa((size_t) kMaxChunk * k * 4);
        pr_.out_rows = (float*) pa((size_t) P * LT * 4);
        pr_.xq_lat = pa(mx::act_bytes(B, LT));
        pr_.eb.sort_scr = pa(bk::moe_sort_scratch((int) P, NE));
        pr_.eb.bounds = (int32_t*) pa((size_t) (NE + 1) * 4);
        pr_.eb.tok = (int32_t*) pa((size_t) P * 4);
        pr_.eb.dst = (int32_t*) pa((size_t) P * 4);
        pr_.eb.exp = (int32_t*) pa((size_t) P * 4);
        pr_.eb.blk = (int32_t*) pa((size_t) (NE + 1) * 4);
        pr_.eb.xq_h = pa(mx::act_bytes(P, g.n_ff_exp));
        pr_.up = (const void**) pa((size_t) NL * NE * sizeof(void*));
        pr_.dn = (const void**) pa((size_t) NL * NE * sizeof(void*));
        size_t total = 0;
        if (ok) core::gpu_mem_info(&pfree, &total);
    }
    ok = ok && cudaStreamCreateWithFlags(&pr_.out, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&pr_.in, cudaStreamNonBlocking) == cudaSuccess;
    for (int b = 0; b < 2 && ok; ++b)
        for (cudaEvent_t* e : {&pr_.ready[b], &pr_.sent[b], &pr_.pfree[b]})
            ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
    pr_.map = (uint8_t*) core::device_take(pr_.mbufs, (size_t) NL * NE, ok);
    const auto host = [&](void** p, size_t bytes) {
        if (ok && cudaHostAlloc(p, bytes, cudaHostAllocPortable) != cudaSuccess) {
            *p = nullptr;
            ok = false;
        }
    };
    host((void**) &pr_.h_lat, (size_t) 2 * kMaxChunk * LT * 4);
    host((void**) &pr_.h_part, (size_t) 2 * kMaxChunk * LT * 4);
    host((void**) &pr_.h_ids, (size_t) 2 * kMaxChunk * k * 4);
    host((void**) &pr_.h_rw, (size_t) 2 * kMaxChunk * k * 4);
    if (!ok) {
        cudaGetLastError();
        close_peer_run();
        basalt::log::warn("basalt mistral5", "prompt: no room for the second card to compute its experts; they are copied in");
        return true;
    }
    pr_.enabled = true;
    basalt::log::info("basalt mistral5", "prompt: the second card computes its experts' pairs and part of the RAM experts' "
                      "(blocks of %d rows, %zu MiB free on it)", B, pfree >> 20);
    return true;
}

void PromptPath::free_peer_staging() {
    if (!pr_.pstaging) return;
    OnDevice on(pr_.dev);
    cudaStreamSynchronize(pr_.pcopy);
    cudaStreamSynchronize(pr_.st);
    cudaFree(pr_.pstaging);
    pr_.pstaging = nullptr;
    pr_.xcap = 0;
}

// The second card's staging for a read: two layers of as many slots as its free memory holds beside kPeerKeep, at most
// half a layer's experts.
void PromptPath::open_peer_staging(uint64_t slot) {
    free_peer_staging();
    OnDevice on(pr_.dev);
    size_t pf = 0, pt = 0;
    if (core::gpu_mem_info(&pf, &pt) != cudaSuccess) return;
    const uint64_t spare = pf > kPeerKeep + 4096 ? pf - kPeerKeep - 4096 : 0;
    const int x = (int) std::min<uint64_t>((uint64_t) m_.geo().n_expert / 2, spare / (2 * slot));
    if (x <= 0) return;
    const size_t bytes = 2 * (size_t) x * slot;
    if (cudaMalloc((void**) &pr_.pstaging, bytes) != cudaSuccess) {
        cudaGetLastError();
        pr_.pstaging = nullptr;
        return;
    }
    pr_.xcap = x;
}

// Layer l's RAM experts the second card computes, into its staging half l & 1 over its own link, once its products of
// the layer two before are done.
void PromptPath::issue_peer(int l) {
    if (!pr_.pstaging || l >= (int) pr_.pram.size() || pr_.pram[(size_t) l].empty()) return;
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    OnDevice on(pr_.dev);
    cudaStreamWaitEvent(pr_.pcopy, pr_.pstdone[b], 0);
    for (const Staged& x : pr_.pram[(size_t) l]) {
        pr_.bd.push_back(pr_.pstaging + ((size_t) b * pr_.xcap + x.k) * slot);
        pr_.bs.push_back(x.host);
        pr_.bl.push_back(x.bytes);
    }
    if (!core::memcpy_batch_async(pr_.bd, pr_.bs, pr_.bl, pr_.pcopy))
        for (size_t i = 0; i < pr_.bd.size(); ++i) cudaMemcpyAsync(pr_.bd[i], pr_.bs[i], pr_.bl[i], cudaMemcpyHostToDevice, pr_.pcopy);
    pr_.bd.clear();
    pr_.bs.clear();
    pr_.bl.clear();
    cudaEventRecord(pr_.pcopied[b], pr_.pcopy);
}

// A chunk's first two layers of the second card's staging, after the chunk before's last reads of it.
void PromptPath::start_peer() {
    if (!pr_.active || !pr_.pstaging) return;
    {
        OnDevice on(pr_.dev);
        cudaEventRecord(pr_.pstdone[0], pr_.st);
        cudaEventRecord(pr_.pstdone[1], pr_.st);
    }
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue_peer(l);
}

void PromptPath::end_peer() {
    if (!pr_.enabled) return;
    cudaStreamSynchronize(pr_.out);
    cudaStreamSynchronize(pr_.in);
    {
        OnDevice on(pr_.dev);
        cudaStreamSynchronize(pr_.st);
        cudaStreamSynchronize(pr_.pcopy);
    }
    pr_.pending.clear();
    free_peer_staging();
}

// The second card's pairs of layer l: the rows, choices and weights out to it through the host, its products in blocks
// of kBlock rows, the weighted partial rows back to the host. The main card's products then take `mine`.
const int32_t* PromptPath::experts_peer(int l, const int32_t* ids, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, b = pr_.calls++ & 1;
    if (pr_.pending.size() >= 2) throw std::runtime_error("mistral5 prompt: the second card's parts are not taken in order");
    const size_t P = (size_t) rows_ * k;
    int32_t* mine = pr_.mine + (size_t) b * P;
    int32_t* theirs = pr_.theirs + (size_t) b * P;
    cudaStreamWaitEvent(st, pr_.sent[b], 0);   // the half's choices two calls back are out
    prompt_split(ids, rows * k, pr_.map + (size_t) l * NE, mine, theirs, st);
    cudaEventRecord(pr_.ready[b], st);
    float* hl = pr_.h_lat + (size_t) b * kMaxChunk * LT;
    int32_t* hi = pr_.h_ids + (size_t) b * kMaxChunk * k;
    float* hw = pr_.h_rw + (size_t) b * kMaxChunk * k;
    float* hp = pr_.h_part + (size_t) b * kMaxChunk * LT;
    cudaStreamWaitEvent(pr_.out, pr_.ready[b], 0);
    cudaStreamWaitEvent(pr_.out, pr_.hfree[b], 0);
    cudaMemcpyAsync(hl, pr_.lat_src, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, pr_.out);
    cudaMemcpyAsync(hi, theirs, (size_t) rows * k * 4, cudaMemcpyDeviceToHost, pr_.out);
    cudaMemcpyAsync(hw, pr_.rw_src, (size_t) rows * k * 4, cudaMemcpyDeviceToHost, pr_.out);
    cudaEventRecord(pr_.sent[b], pr_.out);
    {
        OnDevice on(pr_.dev);
        cudaStreamWaitEvent(pr_.st, pr_.sent[b], 0);
        cudaMemcpyAsync(pr_.lat, hl, (size_t) rows * LT * 4, cudaMemcpyHostToDevice, pr_.st);
        cudaMemcpyAsync(pr_.ids, hi, (size_t) rows * k * 4, cudaMemcpyHostToDevice, pr_.st);
        cudaMemcpyAsync(pr_.rw, hw, (size_t) rows * k * 4, cudaMemcpyHostToDevice, pr_.st);
        cudaEventRecord(pr_.hfree[b], pr_.st);
        if (pr_.pstaging && !pr_.pram[(size_t) l].empty()) cudaStreamWaitEvent(pr_.st, pr_.pcopied[l & 1], 0);
        for (int r0 = 0; r0 < rows; r0 += PeerRun::kBlock) {
            const int n = std::min(PeerRun::kBlock, rows - r0);
            mx::quantize_tokens(pr_.lat + (size_t) r0 * LT, n, LT, LT, pr_.xq_lat, pr_.st);
            expert_products(g, pr_.eb, reinterpret_cast<const unsigned long long*>(pr_.up + (size_t) l * NE),
                            reinterpret_cast<const unsigned long long*>(pr_.dn + (size_t) l * NE), pr_.xq_lat, n,
                            pr_.ids + (size_t) r0 * k, n, (int64_t) n * k, pr_.out_rows, pr_.st);
            prompt_partial(pr_.out_rows, pr_.ids + (size_t) r0 * k, pr_.rw + (size_t) r0 * k, n, k, LT,
                           pr_.part + (size_t) r0 * LT, pr_.st);
        }
        cudaStreamWaitEvent(pr_.st, pr_.pfree[b], 0);
        cudaMemcpyAsync(hp, pr_.part, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, pr_.st);
        cudaEventRecord(pr_.pdone[b], pr_.st);
        if (pr_.pstaging && !hold_) cudaEventRecord(pr_.pstdone[l & 1], pr_.st);   // the layer's staging is free for l + 2
    }
    if (pr_.pstaging && !hold_ && l + 2 < g.n_moe) issue_peer(l + 2);
    pr_.pending.push_back(b);
    return mine;
}

// The tables of a read: a pair another card computes is left out of the products, so its entry in the other card's
// table only needs to be readable; the second card's tables and the map go to it and to the main card.
bool PromptPath::write_peer_tables(std::vector<const void*>& up, std::vector<const void*>& dn, std::vector<const void*>& pup,
                                   std::vector<const void*>& pdn, const std::vector<uint8_t>& pmap, cudaStream_t st) {
    const int NL = m_.geo().n_moe, NE = m_.geo().n_expert;
    const auto fill = [&](std::vector<const void*>& t, std::vector<const void*>& t2) {
        for (int l = 0; l < NL; ++l) {
            const void *a = nullptr, *b = nullptr;
            for (int e = 0; e < NE && !a; ++e) a = t[(size_t) l * NE + e], b = t2[(size_t) l * NE + e];
            for (int e = 0; e < NE; ++e)
                if (!t[(size_t) l * NE + e]) t[(size_t) l * NE + e] = a, t2[(size_t) l * NE + e] = b;
        }
    };
    fill(up, dn);
    fill(pup, pdn);
    int lo = NE, hi = 0;
    for (const std::vector<Staged>& v : pr_.pram) lo = std::min(lo, (int) v.size()), hi = std::max(hi, (int) v.size());
    if (hi != pr_.logged) {
        pr_.logged = hi;
        basalt::log::info("basalt mistral5", "prompt: the second card stages %d to %d RAM experts a layer (room for %d)", lo, hi,
                          pr_.xcap);
    }
    cudaMemcpyAsync(pr_.map, pmap.data(), pmap.size(), cudaMemcpyHostToDevice, st);
    OnDevice on(pr_.dev);
    return cudaMemcpy((void*) pr_.up, pup.data(), pup.size() * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy((void*) pr_.dn, pdn.data(), pdn.size() * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess;
}

void PromptPath::experts_finish(int l, const int32_t* ids, const float* rw, int rows, float* out, cudaStream_t st) {
    if (!pr_.active || pr_.pending.empty()) return;
    const Geometry& g = m_.geo();
    const int k = g.n_used, LT = g.n_latent, b = pr_.pending.front();
    pr_.pending.erase(pr_.pending.begin());
    float* pm = pr_.part_main + (size_t) b * rows_ * LT;
    cudaStreamWaitEvent(pr_.in, pr_.pdone[b], 0);
    cudaMemcpyAsync(pm, pr_.h_part + (size_t) b * kMaxChunk * LT, (size_t) rows * LT * 4, cudaMemcpyHostToDevice, pr_.in);
    cudaEventRecord(pr_.pfree[b], pr_.in);
    cudaStreamWaitEvent(st, pr_.pfree[b], 0);
    prompt_place(out, ids, pr_.map + (size_t) l * g.n_expert, rw, pm, rows, k, LT, st);
}

}  // namespace basalt::models::mistral5
