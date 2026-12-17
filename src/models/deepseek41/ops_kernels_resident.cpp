// src/models/deepseek41/ops_kernels_resident.cpp - decode with every expert in VRAM: the routing planned on the device,
// inside the layer head graph.
#include "basalt/ggml/ggml.h"
#include "models/deepseek41/ops_kernels_internal.hpp"

namespace basalt::models::deepseek41 {
namespace {

bool enable_link(int from, int to) {
    core::OnDevice here(from);
    const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
    if (e != cudaSuccess) (void) cudaGetLastError();
    return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
}

}  // namespace

KernelOps::RoutePeer::~RoutePeer() {
    if (dev < 0) return;
    if (ready) cudaEventDestroy(ready);
    core::OnDevice there(dev);
    if (stream) cudaStreamDestroy(stream);
    if (done) cudaEventDestroy(done);
    if (plan) cudaFree(plan);
    if (q8) cudaFree(q8);
    if (scratch) cudaFree(scratch);
    if (rows) cudaFree(rows);
}

// Called after position growth and any tier reclaim. Slots alone do not prove coverage.
// No lookup, promotion or exchange is started inside a resident window. Only the table's
// contents can change between windows, never an address embedded in a replayed graph.
bool KernelOps::prepare_routes(int T, void* stream, std::string& err) {
    route_active_ = false;
    if (!tier_ || !tier_->placement_idle() || tier_->route_lossy() || sc_->has_exl3 || sc_->has_v8 ||
        T * g_.n_used > DeviceRoutePlan::cap || T > m_.batch_rows()) return true;
    const int layers = m_.tier_layers(card_);
    const int ne = g_.n_expert;
    if (tier_->gpu_slots() < (int64_t) layers * ne) return true;
    auto* peer = tier_->peer();
    route_next_.resize((size_t) layers * ne);
    int remote = 0;
    for (int l = 0; l < layers; ++l) {
        if (tier_->peer_for(l) != peer) return true;
        const auto& el = m_.pack().experts[tier_lo_ + l];
        // The MXFP8 peer uses a different (tile) arithmetic path.
        if (el.gu_type == GGML_TYPE_MXFP8 || kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp).bytes != el.blob_bytes)
            return true;
        for (int e = 0; e < ne; ++e) {
            const auto h = tier_->locate(l, e);
            if (!h.dev && !h.peer) return true;
            remote += h.peer != nullptr;
            route_next_[(size_t) l * ne + e] = {(unsigned long long) h.dev, (unsigned long long) h.peer};
        }
    }
    auto& p = route_peer_;
    const size_t bytes = route_next_.size() * sizeof(RouteHome);
    if (!route_table_) {
        if (peer && (!enable_link(dev_, peer->device()) || !enable_link(peer->device(), dev_))) return true;
        if (!alloc((void**) &route_table_, bytes)) return oom(err);
        if (peer) {
            const auto st = staging();
            p.dev = peer->device();
            if (cudaEventCreateWithFlags(&p.ready, cudaEventDisableTiming) != cudaSuccess) return oom(err);
            core::OnDevice there(p.dev);
            if (cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming) != cudaSuccess ||
                cudaMalloc(&p.plan, sizeof(*p.plan)) != cudaSuccess || cudaMalloc(&p.q8, st.xq) != cudaSuccess ||
                cudaMalloc(&p.scratch, st.scr) != cudaSuccess || cudaMalloc(&p.rows, st.rows) != cudaSuccess) return oom(err);
        }
    }
    if (route_next_ != route_uploaded_) {
        if (cudaMemcpyAsync(route_table_, route_next_.data(), bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
            err = "deepseek41: cannot publish the resident routing table";
            return false;
        }
        route_uploaded_.swap(route_next_);
        basalt::log::info("basalt deepseek41", "device routes GPU %d: layers %d-%d, %d local + %d peer experts",
                          dev_, tier_lo_, tier_lo_ + layers - 1, layers * ne - remote, remote);
    }
    route_active_ = true;
    return true;
}

void KernelOps::stage_device_rows(int T, const float* x, void* stream) {
    kernels::quantize_q8_1_rows(x, T, g_.n_embd, ex_xq_, stream);
    if (route_peer_.plan)
        copy_rows((const float*) ex_xq_, (float*) route_peer_.q8, (int) (kernels::native_q8_1_bytes(g_.n_embd, T) / 4), stream);
}

bool KernelOps::device_experts(int il, int T, const float* x, const int32_t* ids, const float* w, float* out,
                               float* shared, void* stream, std::string& err) {
    static_assert(sizeof(DeviceRoutePlan) <= kPlanSlotBytes);
    const int k = g_.n_used, n = g_.n_embd, cap = T * k;
    const auto& el = m_.pack().experts[il];
    const auto L = kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    const float limit = g_.clamp_exp[il];
    auto* local = (DeviceRoutePlan*) ex_plan_;
    auto& p = route_peer_;
    auto st = (cudaStream_t) stream;
    plan_routes(ids, route_table_ + (size_t) (il - tier_lo_) * g_.n_expert, cap, k, local, p.plan, st);
    if (p.plan) {
        if (!after(st, p.stream, p.ready)) {
            err = "deepseek41: cannot fork peer routing";
            return false;
        }
        core::OnDevice there(p.dev);
        const bool prev = kernels::native_grouped_set_dependents(false);
        kernels::native_expert_grouped_clamped(L, limit, p.plan->ptr, p.plan->start, p.plan->counts, p.plan->dst,
                                               p.plan->tok, cap, cap, p.q8, p.scratch, p.rows, p.stream);
        kernels::native_grouped_set_dependents(prev);
        kernels::scatter_rows_f32(p.rows, ex_rows_, p.plan->row, cap, n, p.stream, p.plan->counts + 1);
        if (cudaEventRecord(p.done, p.stream) != cudaSuccess) {
            err = "deepseek41: cannot record peer routing";
            return false;
        }
    }
    if (!shared_impl(il, T, x, shared, st, err)) return false;
    kernels::native_expert_grouped_clamped(L, limit, local->ptr, local->start, local->counts, local->dst,
                                           local->tok, cap, cap, ex_xq_, ex_scr_, ex_rows_, st);
    if (p.plan && cudaStreamWaitEvent(st, p.done, 0) != cudaSuccess) {
        err = "deepseek41: cannot join peer routing";
        return false;
    }
    WindowRowPtrs rows{};
    for (int r = 0; r < cap; ++r) rows.p[r] = ex_rows_ + (size_t) r * n;
    weighted_sum_window(rows, w, T, k, n, out, st, shared);
    return true;
}

}  // namespace basalt::models::deepseek41
