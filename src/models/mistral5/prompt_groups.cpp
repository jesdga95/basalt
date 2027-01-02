// src/models/mistral5/prompt_groups.cpp - a prompt path whose card cannot hold two whole layers of experts: when a layer is staged in
// groups (PromptPath::group()), and the page-locked halves that experts in pageable RAM are copied in through.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {

// Two whole layers and a chunk of kHomeChunk rows do not fit even with every copy lent: stage in groups. A read past kMaxChunk rows
// would be several passes then, so it keeps whole layers where a pass of kShareChunk-row chunks holds more rows than that (their
// streams go into what sharing the layout saves). `most`: the experts off the card in the layer that has the most; `room`: what the
// buffers can have at most, 0 where groups are out of the question.
bool PromptPath::choose_group(int rows, int pass_chunks, int most, uint64_t& room, std::string& err) {
    group_ = 0;
    room = 0;
    if (boundary_ >= 0 || most <= 0 || pass_chunks > 1) return true;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        err = "cannot query free memory for the prompt path";
        return false;
    }
    const core::ExpertTier& tier = *m_.tier();
    room = (uint64_t) free_b + tier.lent_bytes() + (uint64_t) std::max<int64_t>(0, tier.mapped_base());
    uint64_t buffers = work_bytes(std::min(rows_, kHomeChunk));
    if (rows > kMaxChunk) {
        const uint64_t streams = (uint64_t) kMaxChunk * pass_row_bytes(m_.geo()), sav = layout_savings(kShareChunk);
        buffers = work_bytes(kShareChunk) + (streams > sav ? streams - sav : 0);
        most = m_.geo().n_expert;
    }
    const uint64_t whole = tier.free_floor() + buffers + kMargin + 2 * (uint64_t) most * m_.stage_slot();
    if (room >= whole) return true;
    group_ = std::min(kStageGroup, m_.geo().n_expert);
    if (!group_met_)
        basalt::log::info("basalt mistral5", "prompt path: a layer's experts are staged %d at a time (%llu MiB of room, two whole layers "
                          "ask for %llu)", group_, (unsigned long long) (room >> 20), (unsigned long long) (whole >> 20));
    group_met_ = true;
    return true;
}

void PromptPath::open_locked() {
    if (locked_asked_) return;
    bool any = false;
    for (const std::vector<Staged>& turn : ram_)
        for (const Staged& x : turn) any = any || (x.host && !x.batch && !x.file);
    if (!any) return;
    locked_asked_ = true;
    const size_t bytes = (size_t) 2 * group_ * m_.stage_slot();
    std::string why;
    if (cudaHostAlloc((void**) &locked_h_, bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        locked_h_ = nullptr;
        why = "no room is left to page-lock";
    } else if (!core::devices_allocate({-1}, why)) {   // past what the driver backs a card stops answering: give it back
        cudaFreeHost(locked_h_);
        locked_h_ = nullptr;
    }
    if (locked_h_)
        basalt::log::info("basalt mistral5", "prompt path: experts in pageable RAM are copied in through %llu MiB of page-locked memory",
                          (unsigned long long) (bytes >> 20));
    else
        basalt::log::warn("basalt mistral5", "prompt path: experts in pageable RAM are copied in from there, below the rate of the link (%s)", why.c_str());
}

// The pageable experts of turn `q` into its page-locked half, and from there onto the batch of copies. The half is free once the
// turn two before has landed on the card.
bool PromptPath::through_locked(int q, std::string& err) {
    const int b = q % banks_;
    const uint64_t slot = m_.stage_slot();
    std::vector<const Staged*> todo;
    for (const Staged& x : ram_[(size_t) q])
        if (x.host && !x.ready && !x.batch && !x.file) todo.push_back(&x);
    if (todo.empty()) return true;
    if (const cudaError_t e = cudaEventSynchronize(copied_[b]); e != cudaSuccess) {
        err = std::string("mistral5 prompt: a group of experts did not reach the card: ") + cudaGetErrorString(e);
        return false;
    }
    uint8_t* half = locked_h_ + (size_t) b * group_ * slot;
    const int n = std::min<int>({(int) todo.size(), 8, std::max(1, (int) std::thread::hardware_concurrency() / 2)});
    const auto fill = [&](int w) {
        for (size_t i = (size_t) w; i < todo.size(); i += (size_t) n) std::memcpy(half + (size_t) todo[i]->k * slot, todo[i]->host, todo[i]->bytes);
    };
    std::vector<std::thread> workers;
    workers.reserve((size_t) n);
    int started = 1;
    try {
        for (; started < n; ++started) workers.emplace_back(fill, started);
    } catch (const std::system_error&) {}   // fewer threads: this one takes their share
    fill(0);
    for (int w = started; w < n; ++w) fill(w);
    for (std::thread& t : workers) t.join();
    for (const Staged* x : todo) {
        batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x->k) * slot);
        batch_src_.push_back(half + (size_t) x->k * slot);
        batch_len_.push_back(x->bytes);
    }
    return true;
}

}  // namespace basalt::models::mistral5
