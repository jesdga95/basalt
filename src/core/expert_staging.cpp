// src/core/expert_staging.cpp - see basalt/core/expert_staging.hpp.
#include "basalt/core/expert_staging.hpp"

#include <algorithm>
#include <utility>

namespace basalt::core {

ExpertStaging::~ExpertStaging() {
    end();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1]})
        if (e) cudaEventDestroy(e);
    if (copy_) cudaStreamDestroy(copy_);
}

bool ExpertStaging::init(int n_layers, int n_expert, uint64_t slot, std::vector<uint64_t> blob_bytes, int stage_max,
                         std::string& err) {
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    slot_ = slot;
    blob_bytes_ = std::move(blob_bytes);
    stage_max_ = stage_max;
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path\x27s staging";
        return false;
    }
    return true;
}

bool ExpertStaging::begin(ExpertTier& tier, unsigned long long* tabs, cudaStream_t st, std::string& err) {
    tier_ = &tier;
    tabs_ = tabs;
    // every copy lands (the promotions the last window queued too); with experts off the card, the copies beside the
    // homes give the staging its room
    if (stage_max_ > 0) tier.shrink();
    tier.settle();
    const int NE = n_expert_;
    ram_.assign((size_t) n_layers_, {});
    int most = 0;
    for (int l = 0; l < n_layers_; ++l) {
        int n = 0;
        for (int e = 0; e < NE; ++e) n += tier.locate(l, e).dev == nullptr;
        most = std::max(most, n);
    }
    if (most > stage_max_) {
        if (stage_max_ > 0) tier.grow();
        err = "the prompt's staging holds " + std::to_string(stage_max_) + " experts a layer, a layer has " +
              std::to_string(most) + " off the card";
        return false;
    }
    if (most > 0) {
        stage_n_ = most;
        // zeroed bytes after the last blob: the products' last loads read past it
        const size_t bytes = 2 * (size_t) most * slot_ + 4096;
        if (cudaMalloc((void**) &staging_, bytes) != cudaSuccess || cudaMemset(staging_, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            staging_ = nullptr;
            if (stage_max_ > 0) tier.grow();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    began_ = true;
    std::vector<unsigned long long> tab((size_t) n_layers_ * NE);
    for (int l = 0; l < n_layers_; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const ExpertTier::Source s = tier.locate(l, e);
            if (s.dev) {
                tab[(size_t) l * NE + e] = (unsigned long long) s.dev;
                continue;
            }
            tab[(size_t) l * NE + e] = (unsigned long long) (staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot_);
            ram_[(size_t) l].push_back({k++, tier.host_blob(l, e), blob_bytes_[(size_t) l]});
        }
    }
    if (cudaMemcpyAsync(tabs_, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        end();   // the staging this window took is given back
        err = "cannot write the prompt's expert tables";
        return false;
    }
    return true;
}

void ExpertStaging::end() {
    if (!began_) return;
    began_ = false;
    if (staging_) {
        cudaStreamSynchronize(copy_);
        cudaFree(staging_);
        staging_ = nullptr;
        stage_n_ = 0;
    }
    if (stage_max_ > 0) tier_->grow();
}

void ExpertStaging::issue(int l) {
    const int b = l & 1;
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) l])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot_, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void ExpertStaging::prime() {
    if (staging_)
        for (int l = 0; l < std::min(2, n_layers_); ++l) issue(l);
}

void ExpertStaging::before(int l, cudaStream_t st) {
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
}

void ExpertStaging::after(int l, cudaStream_t st) {
    if (!staging_) return;   // the buffer is free for the layer after the next
    cudaEventRecord(done_[l & 1], st);
    if (l + 2 < n_layers_) issue(l + 2);
}

}  // namespace basalt::core
