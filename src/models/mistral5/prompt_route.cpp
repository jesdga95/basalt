// src/models/mistral5/prompt_route.cpp - the Mistral prompt path's read-ahead guesses and expert staging off the drives.
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/experts.hpp"

#include "basalt/core/prompt_reads.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

core::PromptReads::Blob PromptPath::file_blob(int l, int e) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    return {l * m_.geo().n_expert + e, m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes, el.blob_bytes, false};
}

void PromptPath::guess_files(int l) {
    if (!by_route_ || l >= m_.geo().n_moe) return;
    std::vector<core::PromptReads::Blob> next;
    for (const Routed& x : routed_[(size_t) l])
        if (!x.host) next.push_back(file_blob(l, x.e));
    m_.prompt_reads()->guess(next);
}

// The experts of routed_ that `ids` name go to layer l's staging, but those an earlier chunk of the pass brought. The drives
// go on with the next layer's meanwhile.
void PromptPath::stage_routed(int l, const int32_t* ids, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const auto ok = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("staging a prompt's experts: ") + cudaGetErrorString(e));
    };
    if (routed_layer_ != l) {
        routed_layer_ = l;
        routed_k_.assign((size_t) g.n_expert, -1);
        routed_host_.assign((size_t) g.n_expert, nullptr);
        for (const Routed& x : routed_[(size_t) l]) {
            routed_k_[(size_t) x.e] = x.k;
            routed_host_[(size_t) x.e] = x.host;
        }
    }
    ok(cudaMemcpyAsync(ids_h_, ids, (size_t) rows * g.n_used * 4, cudaMemcpyDeviceToHost, st));
    ok(cudaEventRecord(ids_ev_, st));
    ok(cudaEventSynchronize(ids_ev_));
    const int b = l % banks_;
    const uint64_t slot = m_.stage_slot(), bytes = m_.pack().experts[(size_t) l].blob_bytes;
    const auto queue = [&](int k, const uint8_t* from) {
        batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + k) * slot);
        batch_src_.push_back(from);
        batch_len_.push_back(bytes);
    };
    std::vector<core::PromptReads::Blob> want;
    std::vector<int> to((size_t) g.n_expert, -1);
    bool any = false;
    for (int64_t i = 0; i < (int64_t) rows * g.n_used; ++i) {
        const int e = ids_h_[i];
        if (e < 0 || e >= g.n_expert || routed_k_[(size_t) e] < 0) continue;
        any = true;
        const int k = std::exchange(routed_k_[(size_t) e], -2);
        if (const uint8_t* host = routed_host_[(size_t) e]) {
            queue(k, host);
            continue;
        }
        to[(size_t) e] = k;
        want.push_back(file_blob(l, e));
    }
    core::PromptReads& reads = *m_.prompt_reads();
    reads.want(want);
    if (!hold_) guess_files(l + 1);
    flush_copies(cudaMemcpyHostToDevice, copy_);
    std::vector<core::PromptReads::Landed> landed;
    for (size_t left = want.size(); left > 0; left -= landed.size()) {
        landed.clear();
        if (!reads.take(landed, 1, 16)) throw std::runtime_error("an expert could not be read from the pack");
        for (const core::PromptReads::Landed& x : landed) queue(to[(size_t) (x.key - l * g.n_expert)], x.data);
        flush_copies(cudaMemcpyHostToDevice, copy_);
        if (!reads.release(landed, copy_)) throw std::runtime_error("cannot record the end of an expert's copy");
        (void) cudaStreamQuery(copy_);   // submit them now
    }
    if (any) ok(cudaEventRecord(copied_[b], copy_));
}

void PromptPath::start(cudaStream_t st) {
    if (by_route_) {   // nothing of a pass that failed or stopped halfway counts as staged or read
        m_.prompt_reads()->clear();
        routed_layer_ = -1;
        guess_files(0);
    }
    first_pending_ = staging_ && m_.geo().n_moe > 0;
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
}

}  // namespace basalt::models::mistral5
