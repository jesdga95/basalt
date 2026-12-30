// src/models/mistral5/prompt_files.cpp - the prompt path's experts that only the pack file holds: the page-locked banks their reads land
// in (prompt_file_ring.hpp), the copies from those to the staging and the events that free a bank.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// A bank's copies to one half of the staging, on the copy stream with the others of the layer, and the bank's event behind them.
struct PromptPath::FileCopies final : PromptFileRing::Copies {
    PromptPath& path;
    uint8_t* half;

    FileCopies(PromptPath& p, int layer)
        : path(p), half(p.staging_ + (size_t) (layer % p.banks_) * (size_t) p.stage_n_ * p.m_.stage_slot()) {}

    bool over(int bank) override {
        if (cudaEventQuery(path.file_done_[(size_t) bank]) == cudaSuccess) return true;
        (void) cudaGetLastError();   // "not ready" is no error of the launches after it; wait() tells the others
        return false;
    }
    bool wait(int bank, std::string& err) override {
        return told(cudaEventSynchronize(path.file_done_[(size_t) bank]), err);
    }
    bool queue(int bank, const std::vector<PromptFileRing::Landed>& experts, std::string& err) override {
        for (const PromptFileRing::Landed& x : experts) {
            path.batch_dst_.push_back(half + (size_t) x.k * path.m_.stage_slot());
            path.batch_src_.push_back(x.from);
            path.batch_len_.push_back(x.bytes);
        }
        path.flush_copies(cudaMemcpyHostToDevice, path.copy_);
        if (!told(cudaEventRecord(path.file_done_[(size_t) bank], path.copy_), err)) return false;
        (void) over(bank);   // submits them: the host may wait for the next bank's reads
        return true;
    }

private:
    static bool told(cudaError_t e, std::string& err) {
        if (e == cudaSuccess) return true;
        err = std::string("cannot copy experts of the pack file to the card: ") + cudaGetErrorString(e);
        return false;
    }
};

// As for the routed reads' room: what the driver still backs or, where it does not tell, no limit but only beside a RAM tier it
// page-locked whole.
uint64_t PromptPath::file_pins_left() const {
    uint64_t left = 0;
    if (routed_pins_left(left)) return left;
    const Geometry& g = m_.geo();
    const core::ExpertTier* tier = m_.tier();
    bool locked = true;
    for (int l = 0; l < g.n_moe && locked; ++l)
        for (int e = 0; e < g.n_expert && locked; ++e) locked = !tier->ram_blob(l, e) || tier->pinned_blob(l, e);
    return locked ? UINT64_MAX : 0;
}

// The same for native_experts(): a group's slots for each half of the staging.
void PromptPath::open_chosen() {
    if (file_asked_) return;
    file_asked_ = true;
    const uint64_t bytes = 2 * iq::kGroup * m_.stage_slot();
    const uint64_t left = file_pins_left();
    std::string why = "no room is left to page-lock for their reads";
    if (left >= bytes) {
        if (cudaHostAlloc((void**) &chosen_pin_, bytes, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            chosen_pin_ = nullptr;
        } else if (!core::devices_allocate({-1}, why)) {   // past what the driver backs a card stops answering
            close_files();
        }
    }
    if (!chosen_pin_)
        basalt::log::warn("basalt mistral5", "prompt path: experts only the pack file holds are copied in from its mapping, not read ahead (%s)",
                          why.c_str());
}

// Asked for once, by the first staging with such experts, and kept while the model is loaded. Without it they are copied from the mapped file.
void PromptPath::open_files() {
    if (file_asked_) return;
    file_asked_ = true;
    const core::FileRange& experts = m_.pack().experts_range;
    uint64_t largest = 0;
    for (const ExpertLayer& e : m_.pack().experts) largest = std::max(largest, e.blob_bytes);
    const uint64_t left = file_pins_left();
    int banks = PromptFileRing::banks_in(left - std::min(left, PromptFileRing::kAlign), largest);
    std::string why = "no room is left to page-lock for their reads";
    for (; banks > 0; banks /= 2) {
        if (cudaHostAlloc(&file_pin_, PromptFileRing::bytes(largest, banks) + PromptFileRing::kAlign, cudaHostAllocDefault) == cudaSuccess) break;
        (void) cudaGetLastError();
        file_pin_ = nullptr;
    }
    bool ok = banks > 0;
    for (int b = 0; b < banks && ok; ++b) {
        cudaEvent_t done = nullptr;
        const cudaError_t e = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
        ok = e == cudaSuccess;
        if (ok) {
            file_done_.push_back(done);
        } else {
            (void) cudaGetLastError();
            why = std::string("no events for their copies: ") + cudaGetErrorString(e);
        }
    }
    // past what the driver backs a card stops answering: it gets the room back then
    ok = ok && core::devices_allocate({-1}, why);
    if (ok) {
        uint8_t* host = static_cast<uint8_t*>(file_pin_);
        if (const uint64_t in = reinterpret_cast<uintptr_t>(host) % PromptFileRing::kAlign) host += PromptFileRing::kAlign - in;
        ok = file_ring_.open(experts.path, m_.fd(), experts.offset + experts.bytes, host, banks, largest, why);
    }
    if (!ok) {
        close_files();
        basalt::log::warn("basalt mistral5", "prompt path: experts only the pack file holds are copied in from its mapping, not read ahead (%s)",
                          why.c_str());
        return;
    }
    // Where the RAM keeps the whole file cached the mapping gives them as fast as RAM does: no reads around that cache.
    if (file_ring_.unbuffered() && core::should_keep_page_cache(experts.bytes)) {
        close_files();
        basalt::log::info("basalt mistral5", "prompt path: experts only the pack file holds are copied in from the file cache, which has room for all");
        return;
    }
    basalt::log::info("basalt mistral5", "prompt path: experts only the pack file holds are read ahead through %llu MiB of page-locked memory",
                      (unsigned long long) (PromptFileRing::bytes(largest, banks) >> 20));
}

void PromptPath::close_files() {
    file_ring_.close();   // what is being read lands first
    for (cudaEvent_t e : file_done_) cudaEventDestroy(e);
    file_done_.clear();
    if (file_pin_) cudaFreeHost(file_pin_);
    file_pin_ = nullptr;
    if (chosen_pin_) cudaFreeHost(chosen_pin_);
    chosen_pin_ = nullptr;
}

// The reads of layer `l` on their way, as far as banks are free. A pass begins with layer 0; a copy that begin() staged from a displaced one
// serves the first pass, so that one does not read it.
void PromptPath::read_files(int l) {
    if (l == 0) {
        file_ring_.begin_pass();
        for (size_t i = 0; i < ram_.size(); ++i)
            for (const Staged& x : ram_[i])
                if (x.file && !x.ready) file_ring_.add((int) i, {x.at, x.bytes, x.k});
    }
    FileCopies copies(*this, l);
    file_ring_.read_ahead(copies);
}

bool PromptPath::copy_files(int l, cudaStream_t st, std::string& err) {
    // The host may wait for reads now. The driver can hold queued work until a query: submit the layer before's kernels and the RAM tier's copies.
    (void) cudaStreamQuery(st);
    (void) cudaStreamQuery(copy_);
    (void) cudaGetLastError();
    FileCopies copies(*this, l);
    if (file_ring_.take(l, copies, err)) return true;
    err = "mistral5 prompt: " + err;
    return false;
}

}  // namespace basalt::models::mistral5
