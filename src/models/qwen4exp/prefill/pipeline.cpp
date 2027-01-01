#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/cuda_error.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace {
bool is_pin_refusal(cudaError_t status) {
    return status == cudaErrorMemoryAllocation || status == cudaErrorOperatingSystem ||
           status == cudaErrorNotSupported;
}
}  // namespace

bool alloc_hand_off_buffer(float*& ptr, bool& pinned, size_t bytes, int index, std::string& err,
                           int simulated_pin_error) {
    ptr = nullptr;
    pinned = false;
    if (bytes == 0) {
        err = "prefill: the layer split's hand-off buffers: empty allocation";
        return false;
    }
    const cudaError_t status = simulated_pin_error != 0
                                   ? static_cast<cudaError_t>(simulated_pin_error)
                                   : core::host_alloc((void**) &ptr, bytes, cudaHostAllocPortable);
    if (status == cudaSuccess) {
        pinned = true;
        return true;
    }
    if (!is_pin_refusal(status)) {
        err = "prefill: the layer split's hand-off buffers: " + core::cuda_error_text(status);
        return false;
    }
    if (simulated_pin_error == 0) (void) cudaGetLastError();
    ptr = static_cast<float*>(platform::alloc_aligned(bytes, 4096));
    if (ptr == nullptr) {
        err = "prefill: the layer split's hand-off buffers: " + core::cuda_error_text(status) +
              " (pageable fallback failed)";
        return false;
    }
    basalt::log::warn("basalt prefill",
                      "cannot pin %.0f MiB for layer-split hand-off buffer %d (%s), falling back to pageable memory",
                      (double) bytes / 1048576.0, index, core::cuda_error_text(status).c_str());
    return true;
}

void free_hand_off_buffer(float*& ptr, bool& pinned) {
    if (ptr == nullptr) {
        pinned = false;
        return;
    }
    if (pinned) (void) cudaFreeHost(ptr);
    else platform::free_aligned(ptr);
    ptr = nullptr;
    pinned = false;
}

float* Prefill::hand_buffer(int b) const { return b == 0 || b == 1 ? impl_->hand[b] : nullptr; }

int64_t Prefill::hand_rows() const { return impl_->hand[0] != nullptr && impl_->hand[1] != nullptr ? impl_->hand_rows : 0; }

bool Prefill::reserve_hand_off(int64_t rows, std::string& err) {
    Impl& m = *impl_;
    if (rows <= 0) {
        err = "prefill: the layer split's hand-off buffers";
        return false;
    }
    if (m.hand[0] != nullptr && m.hand[1] != nullptr && m.hand_rows >= rows && m.hand_row_bytes >= (size_t) D * 4) return true;
    for (int b = 0; b < 2; ++b) free_hand_off_buffer(m.hand[b], m.hand_pinned[b]);
    m.hand_rows = 0;
    m.hand_row_bytes = 0;
    for (int b = 0; b < 2; ++b) {
        if (!alloc_hand_off_buffer(m.hand[b], m.hand_pinned[b], (size_t) rows * D * 4, b, err)) {
            for (int j = 0; j < b; ++j) free_hand_off_buffer(m.hand[j], m.hand_pinned[j]);
            return false;
        }
    }
    m.hand_rows = rows;
    m.hand_row_bytes = (size_t) D * 4;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    bool settled = false;
    struct PipelineGuard {
        Prefill& self;
        bool& settled;
        ~PipelineGuard() noexcept {
            if (settled) return;
            try {
                self.impl_->warm.pending = false;
                if (self.impl_->warm.fut.valid()) {
                    self.impl_->warm.stop.store(true, std::memory_order_release);
                    self.impl_->warm.fut.wait();
                }
            } catch (...) {}
            for (Prefill* stage = &self; stage != nullptr; stage = stage->next_) {
                if (stage->next_run_.valid()) {
                    try { (void) stage->next_run_.get(); } catch (...) {}
                }
            }
        }
    } guard{*this, settled};

    const bool body_ok = run_impl(tokens, n, pos0, err);
    // the tokens the warm-up reads belong to this request: wait for it once the run that reads them is over
    impl_->warm.pending = false;
    const bool stop_warm = !body_ok || (should_stop && should_stop());
    if (impl_->warm.fut.valid() && (stop_warm || pos0 + n >= impl_->warm.to)) {
        if (stop_warm) impl_->warm.stop.store(true, std::memory_order_release);
        impl_->warm.fut.wait();
    }

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);
    settled = true;

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    return true;
}

}  // namespace basalt::prefill
