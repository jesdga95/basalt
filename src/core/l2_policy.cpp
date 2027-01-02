// src/core/l2_policy.cpp - Blackwell/CUDA L2 persistence policy (l2_policy.hpp).
#include "basalt/core/l2_policy.hpp"

#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <set>

namespace basalt::core {

namespace {

size_t align_down(size_t value, size_t granule) noexcept {
    return value / granule * granule;
}

size_t align_up_clamped(size_t value, size_t granule, size_t ceiling) noexcept {
    if (value >= ceiling) return ceiling;
    const size_t rem = value % granule;
    if (rem == 0) return value;
    const size_t add = granule - rem;
    if (add >= ceiling - value) return ceiling;
    return value + add;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
struct DevicePersistState {
    std::multiset<size_t> active_bytes;
    size_t applied_limit = 0;
    size_t baseline_limit = 0;
};

std::mutex& persist_state_mu() {
    static std::mutex mu;
    return mu;
}

std::map<int, DevicePersistState>& persist_states() {
    static std::map<int, DevicePersistState> states;
    return states;
}

void clear_stream_l2_policy(cudaStream_t stream, int device) noexcept {
    if (stream == nullptr) return;
    const OnDevice on_dev(device);
    if (!on_dev.ok()) return;

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}
#endif

}  // namespace

L2PersistPlan plan_l2_persist(size_t want_bytes, size_t max_persist, size_t l2_bytes,
                              size_t max_window) noexcept {
    L2PersistPlan plan{};
    if (want_bytes == 0 || max_persist == 0 || l2_bytes == 0) return plan;

    // Leave at least 50% of total L2 for non-persisting streaming weights and KV traffic.
    const size_t l2_cap = l2_bytes / 2;
    const size_t raw_budget = std::min(max_persist, l2_cap);
    const size_t granule = raw_budget >= kL2PersistAlign ? kL2PersistAlign : kL2SectorAlign;
    const size_t budget = align_down(raw_budget, granule);
    if (budget == 0) return plan;

    size_t window = want_bytes;
    if (max_window > 0 && window > max_window) window = max_window;
    if (window == 0) return plan;

    if (window <= budget) {
        plan.persist_bytes = align_up_clamped(window, granule, budget);
        plan.window_bytes = window;
        plan.hit_ratio = 1.0f;
        return plan;
    }

    const float ratio = static_cast<float>(static_cast<double>(budget) / static_cast<double>(window));
    if (ratio <= 0.0f) return L2PersistPlan{};

    plan.persist_bytes = budget;
    plan.window_bytes = window;
    plan.hit_ratio = std::min(1.0f, ratio);
    return plan;
}

L2Caps query_l2_caps(int device) noexcept {
    L2Caps caps{};
    if (device < 0) return caps;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    static std::mutex mu;
    static std::map<int, L2Caps> cache;
    std::lock_guard<std::mutex> lock(mu);
    const auto it = cache.find(device);
    if (it != cache.end()) return it->second;

    int l2 = 0;
    int max_persist = 0;
    int max_window = 0;
    const bool l2_ok = cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess;
    if (!l2_ok) (void) cudaGetLastError();
    const bool persist_ok =
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, device) == cudaSuccess;
    if (!persist_ok) (void) cudaGetLastError();
    const bool window_ok =
        cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, device) == cudaSuccess;
    if (!window_ok) (void) cudaGetLastError();
    if (!l2_ok || !persist_ok || !window_ok) return L2Caps{};

    if (l2 > 0) caps.l2_bytes = static_cast<size_t>(l2);
    if (max_persist > 0) caps.max_persist_bytes = static_cast<size_t>(max_persist);
    if (max_window > 0) caps.max_window_bytes = static_cast<size_t>(max_window);
    cache[device] = caps;
#endif
    return caps;
}

L2PersistGuard::L2PersistGuard(int device, cudaStream_t stream, void* base_ptr, size_t bytes) noexcept {
    (void) attach(device, stream, base_ptr, bytes);
}

L2PersistGuard::~L2PersistGuard() {
    reset();
}

L2PersistGuard::L2PersistGuard(L2PersistGuard&& other) noexcept
    : device_(other.device_), stream_(other.stream_), plan_(other.plan_), active_(other.active_) {
    other.device_ = -1;
    other.stream_ = nullptr;
    other.plan_ = {};
    other.active_ = false;
}

L2PersistGuard& L2PersistGuard::operator=(L2PersistGuard&& other) noexcept {
    if (this != &other) {
        reset();
        device_ = other.device_;
        stream_ = other.stream_;
        plan_ = other.plan_;
        active_ = other.active_;
        other.device_ = -1;
        other.stream_ = nullptr;
        other.plan_ = {};
        other.active_ = false;
    }
    return *this;
}

bool L2PersistGuard::attach(int device, cudaStream_t stream, void* base_ptr, size_t bytes) noexcept {
    reset();
    if (device < 0 || stream == nullptr || base_ptr == nullptr || bytes == 0) return false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    const L2Caps caps = query_l2_caps(device);
    const L2PersistPlan plan = plan_l2_persist(bytes, caps.max_persist_bytes, caps.l2_bytes, caps.max_window_bytes);
    if (!plan.active()) return false;

    std::lock_guard<std::mutex> lock(persist_state_mu());
    const OnDevice on_dev(device);
    if (!on_dev.ok()) return false;

    DevicePersistState& st = persist_states()[device];
    size_t prev_limit = st.applied_limit;
    if (st.active_bytes.empty()) {
        size_t cur_limit = 0;
        if (cudaDeviceGetLimit(&cur_limit, cudaLimitPersistingL2CacheSize) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        prev_limit = cur_limit;
    }
    const size_t next_limit = std::max(prev_limit, plan.persist_bytes);

    if (next_limit > prev_limit) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, next_limit) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = plan.window_bytes;
    attr.accessPolicyWindow.hitRatio = plan.hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
        if (next_limit != prev_limit) {
            (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prev_limit);
            if (st.active_bytes.empty() && prev_limit == 0) {
                (void) cudaCtxResetPersistingL2Cache();
            }
            (void) cudaGetLastError();
        }
        return false;
    }

    if (st.active_bytes.empty()) {
        st.baseline_limit = prev_limit;
    }
    st.active_bytes.insert(plan.persist_bytes);
    st.applied_limit = next_limit;
    device_ = device;
    stream_ = stream;
    plan_ = plan;
    active_ = true;
    return true;
#else
    return false;
#endif
}

void L2PersistGuard::reset() noexcept {
    if (!active_) return;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    const int dev = device_;
    const cudaStream_t stream = stream_;
    const size_t released_bytes = plan_.persist_bytes;
    device_ = -1;
    stream_ = nullptr;
    plan_ = {};
    active_ = false;

    clear_stream_l2_policy(stream, dev);

    std::lock_guard<std::mutex> lock(persist_state_mu());
    auto it = persist_states().find(dev);
    if (it == persist_states().end()) return;

    DevicePersistState& st = it->second;
    const auto bit = st.active_bytes.find(released_bytes);
    if (bit != st.active_bytes.end()) st.active_bytes.erase(bit);

    const OnDevice on_dev(dev);
    if (!on_dev.ok()) {
        if (st.active_bytes.empty()) {
            st.applied_limit = 0;
            st.baseline_limit = 0;
        }
        return;
    }

    if (st.active_bytes.empty()) {
        if (st.applied_limit != st.baseline_limit) {
            (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, st.baseline_limit);
        }
        if (st.baseline_limit == 0) {
            (void) cudaCtxResetPersistingL2Cache();
        }
        (void) cudaGetLastError();
        st.applied_limit = 0;
        st.baseline_limit = 0;
    } else {
        const size_t next_limit = std::max(st.baseline_limit, *st.active_bytes.rbegin());
        if (next_limit != st.applied_limit) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, next_limit) == cudaSuccess) {
                st.applied_limit = next_limit;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
#else
    device_ = -1;
    stream_ = nullptr;
    plan_ = {};
    active_ = false;
#endif
}

}  // namespace basalt::core
