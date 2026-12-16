// src/model/loop/adapter.cpp - a looped adapter's device tables.  See include/basalt/model/loop/adapter.hpp.
#include "basalt/model/loop/adapter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

namespace basalt::model::loop {

Adapter::~Adapter() { release(); }

void Adapter::release() {
    if (arena_ != nullptr) {
        core::OnDevice on(device_);
        cudaFree(arena_);
    }
    arena_ = nullptr;
    device_ = -1;
    bytes_ = 0;
    (void) core::cuda_drain_error("loop adapter release");
    entry_.clear();
    mixer_.clear();
    lora_.clear();
}

bool Adapter::upload(const Checkpoint& ck, std::string& err) {
    release();
    cfg_ = ck.cfg;
    max_rank_ = ck.max_rank();
    if (!cfg_.on()) return true;
    // one host blob, 256-byte aligned tables, uploaded in one copy; the tables hold offsets until then
    std::vector<float> blob;
    std::vector<std::pair<const float**, size_t>> fix;
    const auto put = [&](const float*& slot, const std::vector<float>& src) {
        if (src.empty()) return;
        fix.emplace_back(&slot, blob.size());
        blob.insert(blob.end(), src.begin(), src.end());
        blob.resize((blob.size() + 63) & ~(size_t) 63);
    };
    const int T = cfg_.passes;
    const int64_t CL = cfg_.core_len();
    entry_.assign((size_t) (T - 1), kernels::LoopEntry{});
    mixer_.assign((size_t) ((T - 1) * CL), kernels::LoopMixer{});
    lora_.assign((size_t) ((T - 1) * CL + cfg_.coda), {});
    // the tables every pass shares go in once, and later passes copy the pointers after the upload
    kernels::LoopEntry& e0 = entry_[0];
    put(e0.norm_s, ck.norm_s);
    put(e0.norm_a, ck.norm_a);
    put(e0.a, ck.entry_a);
    put(e0.b, ck.entry_b);
    for (int p = 1; p < T; ++p) {
        kernels::LoopEntry& e = entry_[(size_t) p - 1];
        e.rank = ck.entry_rank;
        e.delta_rms_match = ck.delta_rms_match;
        if ((size_t) p - 1 < ck.gs.size()) put(e.gs, ck.gs[(size_t) p - 1]);
        if ((size_t) p - 1 < ck.gm.size()) put(e.gm, ck.gm[(size_t) p - 1]);
    }
    for (const HostMixer& hm : ck.mixers) {
        kernels::LoopMixer& m0 = mixer_[(size_t) hm.core];
        put(m0.norm, hm.norm);
        put(m0.a, hm.a);
        put(m0.b, hm.b);
        for (int p = 1; p < T; ++p) {
            kernels::LoopMixer& m = mixer_[(size_t) ((p - 1) * CL + hm.core)];
            m.rank = ck.mixer_rank;
            m.delta_rms_match = ck.delta_rms_match;
            if ((size_t) p - 1 < hm.g.size()) put(m.g, hm.g[(size_t) p - 1]);
            if ((size_t) p - 1 < hm.dk.size()) put(m.dk, hm.dk[(size_t) p - 1]);
        }
    }
    size_t n_targets = 0;
    for (const HostLora& h : ck.loras) n_targets = std::max(n_targets, (size_t) h.target + 1);
    for (auto& set : lora_) set.assign(n_targets, kernels::LoopLora{});
    for (const HostLora& h : ck.loras) {
        kernels::LoopLora& l = lora_[(size_t) h.set][(size_t) h.target];
        l.rank = h.rank;
        l.in = (int) (h.a.size() / (size_t) h.rank);
        l.out = (int) (h.b.size() / (size_t) h.rank);
        put(l.a, h.a);
        put(l.b, h.b);
    }
    bytes_ = blob.size() * sizeof(float);
    if (bytes_ == 0) return true;   // a checkpoint of the configuration alone (the host-side sizing tests)
    if (cudaGetDevice(&device_) != cudaSuccess || cudaMalloc(&arena_, bytes_) != cudaSuccess ||
        core::device_copy(arena_, blob.data(), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "loop adapter: the device tables (" + std::to_string((unsigned long long) (bytes_ >> 20)) + " MiB) do not fit";
        release();
        return false;
    }
    const float* base = (const float*) arena_;
    for (auto& [slot, off] : fix) *slot = base + off;
    for (size_t i = 1; i < entry_.size(); ++i) {
        entry_[i].norm_s = e0.norm_s;
        entry_[i].norm_a = e0.norm_a;
        entry_[i].a = e0.a;
        entry_[i].b = e0.b;
    }
    for (const HostMixer& hm : ck.mixers)
        for (int p = 2; p < T; ++p) {
            kernels::LoopMixer& m = mixer_[(size_t) ((p - 1) * CL + hm.core)];
            const kernels::LoopMixer& m0 = mixer_[(size_t) hm.core];
            m.norm = m0.norm;
            m.a = m0.a;
            m.b = m0.b;
        }
    return true;
}

const kernels::LoopEntry* Adapter::entry(const Visit& v) const {
    if (!v.entry || v.pass < 1 || (size_t) v.pass - 1 >= entry_.size()) return nullptr;
    const kernels::LoopEntry& e = entry_[(size_t) v.pass - 1];
    return e.a != nullptr && e.gs != nullptr ? &e : nullptr;
}

const kernels::LoopMixer* Adapter::mixer(const Visit& v) const {
    return v.mixer >= 0 && (size_t) v.mixer < mixer_.size() && mixer_[(size_t) v.mixer].a != nullptr && mixer_[(size_t) v.mixer].g != nullptr ? &mixer_[(size_t) v.mixer] : nullptr;
}

const kernels::LoopLora* Adapter::lora(const Visit& v, int target) const {
    if (v.lora < 0 || (size_t) v.lora >= lora_.size() || target < 0 || (size_t) target >= lora_[(size_t) v.lora].size()) return nullptr;
    const kernels::LoopLora& l = lora_[(size_t) v.lora][(size_t) target];
    return l.on() ? &l : nullptr;
}

}  // namespace basalt::model::loop
