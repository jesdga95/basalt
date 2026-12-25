// src/models/museglimmer/drafter_device.cpp - see drafter_device.hpp.
#include "models/museglimmer/drafter_device.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "models/museglimmer/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {
// A batch round issues about 33 staging operations; enough slots keep slot reuse out of the round's critical path.
constexpr int kStages = 48;

size_t align256(size_t v) { return (v + 255) & ~size_t{255}; }
}  // namespace

DrafterOffload::~DrafterOffload() {
    if (device >= 0) {
        const core::OnDevice on(device);
        if (stream) cudaStreamSynchronize(stream);
        for (Stage& s : stages) {
            if (s.m2d_free) cudaEventDestroy(s.m2d_free);
            if (s.d2m_ready) cudaEventDestroy(s.d2m_ready);
        }
        if (prompt.free) cudaEventDestroy(prompt.free);
    }
    if (main_device >= 0) {
        const core::OnDevice on(main_device);
        for (Stage& s : stages) {
            if (s.m2d_ready) cudaEventDestroy(s.m2d_ready);
            if (s.d2m_free) cudaEventDestroy(s.d2m_free);
        }
        if (prompt.ready) cudaEventDestroy(prompt.ready);
    }
    for (Stage& s : stages)
        if (s.h) cudaFreeHost(s.h);
    if (prompt.stage_h) cudaFreeHost(prompt.stage_h);
    if (device >= 0) {
        const core::OnDevice on(device);
        for (void* p : bufs)
            if (p) cudaFree(p);
        if (stream) cudaStreamDestroy(stream);
    }
}

void DrafterOffload::fail(const char* what, cudaError_t e) {
    if (error.empty()) error = std::string("drafter offload: ") + what + ": " + cudaGetErrorString(e);
    (void) cudaGetLastError();
}

bool DrafterOffload::init(const MuseGlimmerModel& m, std::string& err) {
    device = m.drafter_device();
    main_device = m.device();
    const Geometry& g = m.geo();
    if (g.draft.layers < 1) {
        err = "no DFlash 2 drafter in the pack";
        return false;
    }
    rows = std::max(m.window_rows(), kRows);
    const int E = g.n_embd;
    const int64_t kd = (int64_t) g.draft.n_kv * g.draft.hd;
    const core::OnDevice on(device);
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the drafter's stream on GPU " + std::to_string(device);
        (void) cudaGetLastError();
        return false;
    }
    auto alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    // the context commit's and the draft block passes' scratch, over max rows
    bool ok = true;
    lay_draft(scratch, g, rows, rows, [&](size_t bytes) -> void* {
        void* p = alloc(bytes);
        if (!p) ok = false;
        return p;
    });
    // the split-K workspace
    size_t partial = 0, tickets = 0;
    window_workspace(g, partial, tickets, m.pack().mx8);
    const int64_t groups = (rows + kernels::wgemm::kRows - 1) / kernels::wgemm::kRows;
    partial *= (size_t) groups;
    tickets *= (size_t) groups;
    ws.partial_floats = partial;
    ws.tickets_n = tickets;
    if (ok && tickets) {
        ws.partial = static_cast<float*>(alloc(partial * sizeof(float)));
        ws.tickets = static_cast<int32_t*>(alloc(tickets * sizeof(int32_t)));
        ok = ws.partial && ws.tickets && cudaMemset(ws.tickets, 0, tickets * sizeof(int32_t)) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        err = "out of device memory for the drafter's scratch on GPU " + std::to_string(device);
        return false;
    }
    // the prompt path's context commit: its rows (up to kChunk), its slice products and hidden_norm rows
    const size_t C = kChunk;
    const size_t slice_rows = (size_t) kernels::wgemm::kRows;
    prompt.dacc = static_cast<float*>(alloc(C * (size_t) E * sizeof(float)));
    prompt.dact = static_cast<uint16_t*>(alloc(C * (size_t) E * sizeof(uint16_t)));
    prompt.bk = static_cast<float*>(alloc(slice_rows * (size_t) kd * sizeof(float)));
    prompt.bv = static_cast<float*>(alloc(slice_rows * (size_t) kd * sizeof(float)));
    prompt.cpos = static_cast<int32_t*>(alloc(C * 3 * sizeof(int32_t)));
    size_t p_partial = 0, p_tickets = 0;
    window_workspace(g, p_partial, p_tickets, m.pack().mx8);
    prompt.ws.partial_floats = p_partial;
    prompt.ws.tickets_n = p_tickets;
    bool pok = prompt.dacc && prompt.dact && prompt.bk && prompt.bv && prompt.cpos;
    if (pok && p_tickets) {
        prompt.ws.partial = static_cast<float*>(alloc(p_partial * sizeof(float)));
        prompt.ws.tickets = static_cast<int32_t*>(alloc(p_tickets * sizeof(int32_t)));
        pok = prompt.ws.partial && prompt.ws.tickets && cudaMemset(prompt.ws.tickets, 0, p_tickets * sizeof(int32_t)) == cudaSuccess;
    }
    if (!pok) {
        (void) cudaGetLastError();
        err = "out of device memory for the prompt drafter";
        return false;
    }
    // the prompt's dacc crosses whole, with its positions after it in the same pinned staging
    const size_t dacc_bytes = align256(C * (size_t) E * sizeof(float));
    const size_t cpos_bytes = C * 3 * sizeof(int32_t);
    prompt.stage_bytes = dacc_bytes + cpos_bytes;
    if (cudaMallocHost(reinterpret_cast<void**>(&prompt.stage_h), prompt.stage_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of host memory for the drafter's prompt staging";
        return false;
    }
    {
        const core::OnDevice mon(main_device);
        if (cudaEventCreateWithFlags(&prompt.ready, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the drafter's prompt event";
            return false;
        }
    }
    if (cudaEventCreateWithFlags(&prompt.free, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create the drafter's prompt event";
        return false;
    }
    // the shared staging slots: ready on the model's stream, free on the drafter's
    stages.resize(kStages);
    for (Stage& s : stages) {
        {
            const core::OnDevice mon(main_device);
            if (cudaEventCreateWithFlags(&s.m2d_ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&s.d2m_free, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the drafter's staging event";
                return false;
            }
        }
        const core::OnDevice on_dev(device);
        if (cudaEventCreateWithFlags(&s.m2d_free, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.d2m_ready, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the drafter's staging event";
            return false;
        }
    }
    error.clear();
    basalt::log::info("basalt museglimmer", "drafter: running on GPU %d (%.2f GiB scratch and staging there; staging crosses "
                      "through the host because GPU %d and GPU %d have no peer access)",
                      device, (double) (rows * (size_t) E * 12 + C * (size_t) E * 16) / (double) (1ull << 30), main_device, device);
    return true;
}

bool DrafterOffload::to_device(const void* src_main, void* dst_d, size_t bytes, cudaStream_t main_stream) {
    if (bytes == 0) return true;
    Stage& s = stages[stage_next++ % stages.size()];
    if (s.used) {
        if (const cudaError_t e = cudaEventSynchronize(s.last_free); e != cudaSuccess) {
            fail("waiting for a staging slot", e);
            return false;
        }
        s.used = false;
    }
    if (s.bytes < bytes) {
        if (s.h) {
            cudaFreeHost(s.h);
            s.h = nullptr;
            s.bytes = 0;
        }
        if (cudaMallocHost(reinterpret_cast<void**>(&s.h), bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            error = "out of host memory for the drafter staging";
            return false;
        }
        s.bytes = bytes;
    }
    {
        const core::OnDevice on(main_device);
        cudaError_t e = cudaMemcpyAsync(s.h, src_main, bytes, cudaMemcpyDeviceToHost, main_stream);
        if (e == cudaSuccess) e = cudaEventRecord(s.m2d_ready, main_stream);
        if (e != cudaSuccess) {
            fail("copying to the drafter's staging", e);
            return false;
        }
    }
    {
        const core::OnDevice on(device);
        cudaError_t e = cudaStreamWaitEvent(stream, s.m2d_ready, 0);
        if (e == cudaSuccess) e = cudaMemcpyAsync(dst_d, s.h, bytes, cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess) e = cudaEventRecord(s.m2d_free, stream);
        if (e != cudaSuccess) {
            fail("copying to the drafter's card", e);
            return false;
        }
    }
    s.used = true;
    s.last_free = s.m2d_free;
    return true;
}

bool DrafterOffload::to_main(void* dst_main, const void* src_d, size_t bytes, cudaStream_t main_stream) {
    if (bytes == 0) return true;
    Stage& s = stages[stage_next++ % stages.size()];
    if (s.used) {
        if (const cudaError_t e = cudaEventSynchronize(s.last_free); e != cudaSuccess) {
            fail("waiting for a staging slot", e);
            return false;
        }
        s.used = false;
    }
    if (s.bytes < bytes) {
        if (s.h) {
            cudaFreeHost(s.h);
            s.h = nullptr;
            s.bytes = 0;
        }
        if (cudaMallocHost(reinterpret_cast<void**>(&s.h), bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            error = "out of host memory for the drafter staging";
            return false;
        }
        s.bytes = bytes;
    }
    {
        const core::OnDevice on(device);
        cudaError_t e = cudaMemcpyAsync(s.h, src_d, bytes, cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaEventRecord(s.d2m_ready, stream);
        if (e != cudaSuccess) {
            fail("copying from the drafter's card", e);
            return false;
        }
    }
    {
        const core::OnDevice on(main_device);
        cudaError_t e = cudaStreamWaitEvent(main_stream, s.d2m_ready, 0);
        if (e == cudaSuccess) e = cudaMemcpyAsync(dst_main, s.h, bytes, cudaMemcpyHostToDevice, main_stream);
        if (e == cudaSuccess) e = cudaEventRecord(s.d2m_free, main_stream);
        if (e != cudaSuccess) {
            fail("copying from the drafter's staging", e);
            return false;
        }
    }
    s.used = true;
    s.last_free = s.d2m_free;
    return true;
}

bool DrafterOffload::host_to_device(const void* src_host, void* dst_d, size_t bytes) {
    if (bytes == 0) return true;
    Stage& s = stages[stage_next++ % stages.size()];
    if (s.used) {
        if (const cudaError_t e = cudaEventSynchronize(s.last_free); e != cudaSuccess) {
            fail("waiting for a staging slot", e);
            return false;
        }
        s.used = false;
    }
    if (s.bytes < bytes) {
        if (s.h) {
            cudaFreeHost(s.h);
            s.h = nullptr;
            s.bytes = 0;
        }
        if (cudaMallocHost(reinterpret_cast<void**>(&s.h), bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            error = "out of host memory for the drafter staging";
            return false;
        }
        s.bytes = bytes;
    }
    std::memcpy(s.h, src_host, bytes);
    {
        const core::OnDevice on(device);
        cudaError_t e = cudaMemcpyAsync(dst_d, s.h, bytes, cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess) e = cudaEventRecord(s.m2d_free, stream);
        if (e != cudaSuccess) {
            fail("copying to the drafter's card", e);
            return false;
        }
    }
    s.used = true;
    s.last_free = s.m2d_free;
    return true;
}

}  // namespace basalt::models::museglimmer
