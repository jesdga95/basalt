#include "basalt/core/local_expert_execution.hpp"

#include "basalt/core/window_sync.hpp"

namespace basalt::core {

bool LocalExpertExecution::arm_peer(const kernels::NativeExpertLayout& layout, const float* x, int tokens,
                                    int picks, int groups, std::string& err) {
    if (!peer_) return true;
    peer_attempted_ = true; // An arm that fails part way through may already have queued work.
    return peer_->arm(layout, x, tokens, picks, groups, err);
}

bool LocalExpertExecution::lookup(const int32_t* ids, int count, std::string& err) {
    lookup_attempted_ = true;
    return tier_.lookup(layer_, ids, count, lookup_, err);
}

void LocalExpertExecution::start_cpu() {
    cpu_ = true;
    tier_.start_cpu_window(layer_, x_, lookup_, uses_, rows_);
}

void LocalExpertExecution::failed(const std::string& err) {
    if (failure_.empty()) failure_ = err.empty() ? "local expert execution failed" : err;
}

bool LocalExpertExecution::drain(bool cancel, std::string& err) {
    std::string detail;
    if (!joined_) {
        if (cpu_) tier_.finish_cpu();
        if (lookup_attempted_) {
            if (!tier_.await_reads(detail)) failed(detail);
            if (!cancel && failure_.empty() && reading_) {
                tier_.start_cpu_window(layer_, x_, lookup_, uses_, rows_, true);
                tier_.finish_cpu();
            }
        }
        if (peer_attempted_) {
            if (!peer_->finish(nullptr, detail)) failed(detail);
            // An empty peer plan still queued activation work and borrowed the pinned input rows.
            if (!peer_->prepare_for_copy_pump(detail)) failed(detail);
        }
        // Every host writer has joined or failed; release the main stream even on the error path.
        join_.raise();
        joined_ = true;
    }
    if ((cancel || !failure_.empty()) && !quiesced_) {
        // The sum can now run. Copy streams may depend on it, so release its word before draining them.
        if (peer_attempted_ && !peer_->drain(detail)) failed(detail);
        if (lookup_attempted_ && !tier_.drain(detail)) failed(detail);
        const cudaError_t e = window_sync::host_sync(main_);
        if (e != cudaSuccess) failed(std::string("local expert execution: main stream: ") + cudaGetErrorString(e));
        quiesced_ = true;
    }
    if (!failure_.empty()) { err = failure_; return false; }
    return true;
}

}  // namespace basalt::core
