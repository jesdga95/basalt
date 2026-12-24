// src/models/mistral5/prompt_peer.cpp - direct and bounced transfers for the prompt's second cards.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"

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
