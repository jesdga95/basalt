// The primary stream waits on one peer share at a time. Its gap can hold up copy streams too.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace basalt::core {

template<class Peer>
class PeerJoin {
public:
    // For mapped output the host can release the join itself. A P2P join in VRAM has a separate mapped abort word.
    void arm(Peer& peer, uint32_t* release, uint32_t value) {
        peer_ = &peer;
        release_ = release;
        value_ = value;
    }

    bool finish(Peer& peer, bool& failed, std::string& err, bool before_pump = false) {
        const bool ok = before_pump ? peer.prepare_for_copy_pump(err) : peer.finish(nullptr, err);
        if (!ok) failed = true;
        if (peer_ == &peer) {
            // Discard the pending rows and unblock the primary stream before draining copies behind its gap.
            if (!ok) std::atomic_ref<uint32_t>(*release_).store(value_, std::memory_order_release);
            peer_ = nullptr;
        }
        return ok;
    }

    // Other shares may belong to host workers and must be left alone.
    bool settle(bool& failed, std::string& err) { return !peer_ || finish(*peer_, failed, err); }

    template<class Peers>
    bool finish_window(const Peers& peers, bool& failed, std::string& err) {
        for (const auto& p : peers)
            if (p) finish(*p, failed, err);
        return !failed;
    }

private:
    Peer* peer_ = nullptr;
    uint32_t* release_ = nullptr;
    uint32_t value_ = 0;
};

}  // namespace basalt::core
