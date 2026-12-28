// src/models/mistral5/prompt_peer.cpp - direct and bounced transfers for the prompt's second cards.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/queued_copy.hpp"

namespace basalt::models::mistral5 {
namespace {

std::vector<PeerPingTarget> peer_ping_targets(const core::ExpertTier& tier, const std::vector<char>& direct,
                                              const std::vector<cudaStream_t>& streams) {
    const auto& peers = tier.peers();
    const size_t n = std::min({peers.size(), direct.size(), streams.size()});
    std::vector<PeerPingTarget> out;
    out.reserve(n);
    for (size_t c = 0; c < n; ++c) out.push_back({peers[c]->device(), direct[c] != 0, (void*) streams[c]});
    return out;
}

struct CudaPeerPingOps {
    int ok_code = (int) cudaSuccess;
    int oom_code = (int) cudaErrorMemoryAllocation;
    int get_device(int* dev) const { return (int) cudaGetDevice(dev); }
    int set_device(int dev) const { return (int) cudaSetDevice(dev); }
    int malloc_word(void** ptr) const { return (int) cudaMalloc(ptr, 4); }
    int free_word(void* ptr) const { return (int) cudaFree(ptr); }
    int memset_word(void* ptr, void* st) const { return (int) cudaMemsetAsync(ptr, 1, 4, (cudaStream_t) st); }
    void clear_last_error() const { (void) cudaGetLastError(); }
};

}  // namespace

// Called only on a refused copy. Do not submit the pending batch or unwind a live peer transfer.
void PromptPath::pageable_copy_failed(cudaError_t e, const std::vector<char>& on_card) {
    (void) cudaGetLastError();
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
    // A bounced peer's outgoing copies are not yet ordered behind the main device's copy stream.
    const auto join = [](cudaStream_t stream) {
        if (cudaStreamSynchronize(stream) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return cudaDeviceSynchronize() == cudaSuccess;
    };
    const core::OnDevice on_main(m_.device());
    bool drained = on_main.ok() && join(copy_);
    for (size_t card = 0; drained && card < on_card.size(); ++card) {
        if (!on_card[card] || (!direct_.empty() && direct_[card])) continue;
        const core::OnDevice there(m_.tier()->peers()[card]->device());
        drained = there.ok() && join(bounce_.st[card]);
    }
    if (!drained) {
        // Cleanup cannot release staging or lender homes while a copy may still use them.
        platform::arm_hard_exit_deadline(1, core::kEndEngineDeadlineMs);
        try {
            basalt::log::error("basalt mistral5", "cannot drain prompt transfers after a pageable expert copy failed: %s",
                               core::cuda_error_text(e).c_str());
            core::end_engine(1);
        } catch (...) {
            platform::hard_exit(1);
        }
    }
    require_queued(e, "pageable expert weights");
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches with verified peer access, and the other way: its experts are
    // copied card to card in one hop in place of two through the bounce.
    direct_.assign(peers.size(), 0);
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = core::enable_peer_access_pair(m_.device(), peers[c]->device()) &&
                     core::enable_peer_access_pair(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    peer_ping_.clear();
    if (ok) {
        const PeerPingStatus ping_st =
            alloc_peer_ping_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
        if (!ping_st.ok) {
            err = ping_st.err;
            return false;
        }
    }
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::ping_direct_peers(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || peer_ping_.empty() || direct_.empty() || bounce_.st.empty()) return true;
    const PeerPingStatus st =
        ping_peer_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
    if (!st.ok) {
        err = st.err;
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
