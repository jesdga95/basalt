#pragma once

#include "common.hpp"
#include "layout.hpp"
#include "peer_balance.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>
#include <vector>
#include <memory>

namespace basalt::prefill {
using namespace detail;

// multi-GPU: the peer GPU's share of a routed-only prompt chunk's experts, on the shared transport (prefill::PeerShare).
// Per MoE layer the peer computes a balanced subset of the rows routed to the experts it holds (MMQ from its own slots
// gathered into group buffers), and the rows land in the primary's Dm as one contiguous block between the local GPU
// rows and any CPU rows.
struct PeerPrefill {
    core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    // per-launch row cap on the peer card: groups pack up to MMQ_GROUP experts within G rows (PeerShare splits larger experts across launches)
    int64_t G = 0;
    PeerRates rates;
    std::unique_ptr<PeerShare> share;
};

// A peer group buffer: gate/up of up to MMQ_GROUP experts and a zeroed tail, then from this offset their down matrices,
// a zeroed tail and the NVFP4 scale tails (grp_scales).
inline size_t peer_down_at(const MmqPlan& mp) { return al256(MMQ_GROUP * mp.gu_max + MMQ_TAIL); }

// Exact q8_1 activation payload bytes PeerShare::run transfers per layer (excluding mmq::q8_bytes's 18 KiB allocation tail).
inline uint64_t peer_act_payload_bytes(int64_t tokens, int64_t n_embd) {
    return (uint64_t) tokens * (uint64_t) (mmq::q8_bytes(1, n_embd) - mmq::q8_bytes(0, n_embd));
}

// Copies a blob from the peer card's memory to the primary through pinned host buffers with only asynchronous calls:
// the peer's device-to-host copies run ahead of the primary's host-to-device ones, and no host thread blocks in a
// synchronous staged peer copy.
struct PeerStage {
    // a failed call here would let a buffer be reused early and corrupt weights silently: stop instead
    static void must(cudaError_t e, const char* what) {
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "prefill peer stage: %s: %s", what, cudaGetErrorString(e));
            std::exit(1);
        }
    }
    static constexpr int kBufs = 16;
    uint8_t* buf[kBufs] = {};
    cudaEvent_t d2h[kBufs] = {}, h2d[kBufs] = {};
    cudaStream_t stream = nullptr;
    int dev = -1, primary_dev = -1, n = 0;
    bool ok = false;
    size_t bytes = 0;
    bool setup(int peer_dev, size_t blob_bytes) {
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
    // queue `src` (on the peer) into `dst` (on the current device) behind `copy_stream`'s earlier work
    void copy(void* dst, const void* src, size_t nbytes, cudaStream_t copy_stream) {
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
    void release() {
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
    ~PeerStage() { release(); }
};

}  // namespace basalt::prefill
