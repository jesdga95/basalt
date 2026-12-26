// src/models/deepseek41/far_shared.cpp - lab: see far_shared.hpp.
#include "models/deepseek41/far_shared.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace basalt::models::deepseek41 {

bool FarShared::wanted() {
    static const bool on = [] { const char* v = std::getenv("LAB_FAR"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool FarShared::open(const DsModel& m, int fd, std::string& err) {
    m_ = &m;
    const Geometry& geo = m.geo();
    n_ = (int) geo.n_embd;
    nf_ = geo.n_ff_exp * std::max(geo.n_shared, 1);
    const auto fail = [&](const char* what) {
        (void) cudaGetLastError();
        err = std::string("lab: the shared experts on the other card: ") + what;
        return false;
    };
    std::vector<uint8_t> raw;
    for (int c = 0; c < 2; ++c) {
        Way& w = way_[c];
        w.near = c, w.far = 1 - c, w.near_dev = m.card_device(c), w.far_dev = m.card_device(1 - c);
        w.lo = c == 0 ? 0 : m.split_at(), w.hi = c == 0 ? m.split_at() : geo.n_layers;
        const size_t q1 = kernels::native_q8_1_bytes(n_, kRows), q2 = kernels::native_q8_1_bytes(nf_ * kRows);
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        {
            core::OnDevice there(w.far_dev);
            for (int il = w.lo; il < w.hi; ++il)
                for (int k = 0; k < 3; ++k) {
                    const TensorRef& t = m.pack().tensors.at("blk." + std::to_string(il) + (k == 0 ? ".ffn_gate_shexp.weight" : k == 1 ? ".ffn_up_shexp.weight" : ".ffn_down_shexp.weight"));
                    int& type = k == 2 ? w.down_t : w.gate_t;
                    if (il > w.lo && t.type != type) return fail("the layers' types differ");
                    type = t.type;
                    raw.resize((size_t) t.bytes);
                    void* p = nullptr;
                    if (!platform::pread_all(fd, raw.data(), t.bytes, t.offset)) return fail("cannot read them");
                    if (cudaMalloc(&p, raw.size() + 256) != cudaSuccess || cudaMemcpy(p, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) return fail("no room");
                    (k == 0 ? w.gate : k == 1 ? w.up : w.down).push_back(p);
                    bytes_ += raw.size();
                }
            if (cudaMalloc(&w.xq, q1) != cudaSuccess || cudaMalloc(&w.q2, q2) != cudaSuccess || cudaMalloc((void**) &w.g, (size_t) kRows * nf_ * 4) != cudaSuccess ||
                cudaMalloc((void**) &w.u, (size_t) kRows * nf_ * 4) != cudaSuccess || cudaMalloc((void**) &w.o, (size_t) kRows * n_ * 4) != cudaSuccess ||
                cudaMalloc((void**) &w.far_from, 64) != cudaSuccess || cudaMemset(w.far_from, 0, 64) != cudaSuccess ||
                cudaStreamCreateWithFlags(&w.st, cudaStreamNonBlocking) != cudaSuccess || cudaHostAlloc((void**) &w.in, 256, kMapped) != cudaSuccess ||
                cudaHostAlloc(&w.x, q1, kMapped) != cudaSuccess || cudaHostAlloc((void**) &w.y, (size_t) kRows * n_ * 4, kMapped) != cudaSuccess)
                return fail("no room for the buffers");
            w.out = w.in + 32;
            *w.in = *w.out = 0;
        }
        {
            core::OnDevice here(w.near_dev);
            if (cudaMalloc((void**) &w.near_from, 64) != cudaSuccess || cudaMemset(w.near_from, 0, 64) != cudaSuccess) return fail("no room for the numbers");
        }
    }
    // every kernel has to be on its card before one of them waits there (a first launch may wait for the whole card): the graphs are made and run once now, with
    // the waits already served, and so are the near card's own launches
    for (Way& w : way_) {
        *w.in = *w.out = (uint32_t) (w.hi - w.lo);
        std::vector<float> zero;
        for (int T = 1; T <= kRows; ++T) {
            core::OnDevice there(w.far_dev);
            if (!capture(w, T, err) || cudaGraphLaunch(w.graph[T], w.st) != cudaSuccess || cudaStreamSynchronize(w.st) != cudaSuccess) return err.empty() ? fail("a graph failed") : false;
        }
        core::OnDevice here(w.near_dev);
        cudaStream_t s = nullptr;
        void* x = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess || cudaMalloc(&x, (size_t) kRows * n_ * 4) != cudaSuccess) return fail("no room");
        for (int T = 1; T <= kRows; ++T) send(w.near, w.lo, T, x, s), take(w.near, w.lo, T, (float*) x, s);
        const bool ok = cudaStreamSynchronize(s) == cudaSuccess;
        cudaFree(x);
        cudaStreamDestroy(s);
        if (!ok) return fail("the exchange failed");
        *w.in = *w.out = 0;
        w.last = 0;
    }
    basalt::log::info("basalt deepseek41", "lab: %.0f MB of shared experts stand on the other card a second time", (double) bytes_ / 1e6);
    return true;
}

void FarShared::close() {
    release();
    for (Way& w : way_) {
        if (w.st) {
            core::OnDevice there(w.far_dev);
            cudaStreamSynchronize(w.st);
            for (cudaGraphExec_t& g : w.graph)
                if (g) cudaGraphExecDestroy(g);
            cudaStreamDestroy(w.st);
            for (auto* v : {&w.gate, &w.up, &w.down})
                for (void* p : *v) cudaFree(p);
            for (void* p : {w.xq, w.q2, (void*) w.g, (void*) w.u, (void*) w.o, (void*) w.far_from})
                if (p) cudaFree(p);
        }
        if (w.near_from) {
            core::OnDevice here(w.near_dev);
            cudaFree(w.near_from);
        }
        for (void* p : {(void*) w.in, w.x, (void*) w.y})
            if (p) cudaFreeHost(p);
        w = Way{};
    }
}

bool FarShared::capture(Way& w, int T, std::string& err) {
    if (cudaStreamBeginCapture(w.st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "lab: cannot capture the other card's shared experts";
        return false;
    }
    for (int il = w.lo; il < w.hi; ++il) {
        const size_t k = (size_t) (il - w.lo);
        wait_number(w.in, w.far_from, (int) k, w.st);
        copy_rows((const float*) w.x, (float*) w.xq, (int) (kernels::native_q8_1_bytes(n_, T) / 4), w.st);
        kernels::native_mmvq(w.gate_t, w.gate[k], w.xq, w.g, n_, nf_, T, w.st);
        kernels::native_mmvq(w.gate_t, w.up[k], w.xq, w.u, n_, nf_, T, w.st);
        kernels::swiglu_clamped_q8_1(w.g, w.u, m_->geo().clamp_shexp[(size_t) il], w.q2, (int64_t) nf_ * T, w.st);
        kernels::native_mmvq(w.down_t, w.down[k], w.q2, w.o, nf_, n_, T, w.st);
        copy_rows(w.o, w.y, T * n_, w.st);
        raise_number(w.out, w.far_from, (int) k, w.st);
    }
    cudaGraph_t g = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(w.st, &g);
    const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&w.graph[T], g, 0) : ce;
    if (g) cudaGraphDestroy(g);
    if (ci != cudaSuccess) err = std::string("lab: capturing the other card's shared experts: ") + cudaGetErrorString(ci);
    return ci == cudaSuccess;
}

bool FarShared::begin(int card, int T, void* stream) {
    Way& w = way_[card];
    if (T < 1 || T > kRows || w.graph[T] == nullptr) return false;
    w.from = w.last + 1;
    w.last += (uint32_t) (w.hi - w.lo);
    w.T = T;
    put_words(&w.from, w.near_from, 1, stream);
    return true;
}

bool FarShared::start(int card) {
    Way& w = way_[card];
    if (w.T == 0) return false;
    core::OnDevice there(w.far_dev);
    put_words(&w.from, w.far_from, 1, w.st);
    return cudaGraphLaunch(w.graph[std::exchange(w.T, 0)], w.st) == cudaSuccess;
}

void FarShared::send(int card, int il, int T, const void* xq, void* stream) const {
    const Way& w = way_[card];
    copy_rows((const float*) xq, (float*) w.x, (int) (kernels::native_q8_1_bytes(n_, T) / 4), stream);
    raise_number(w.in, w.near_from, il - w.lo, stream);
}

void FarShared::take(int card, int il, int T, float* y, void* stream) const {
    const Way& w = way_[card];
    wait_number(w.out, w.near_from, il - w.lo, stream);
    copy_rows(w.y, y, T * n_, stream);
}

void FarShared::release() {
    for (Way& w : way_)
        if (w.in) *(volatile uint32_t*) w.in = w.last, *(volatile uint32_t*) w.out = w.last;
}

}  // namespace basalt::models::deepseek41
