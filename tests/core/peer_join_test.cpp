// Inject a failed peer behind a primary wait, with a promotion copy already waiting for the primary gap.
#include "basalt/core/peer_join.hpp"

#include <array>
#include <cstdio>

namespace {

struct Peer {
    bool fail = false;
    int finishes = 0, prepares = 0;
    bool finish(float*, std::string& err) {
        ++finishes;
        if (fail) err = "injected peer failure";
        return !fail;
    }
    bool prepare_for_copy_pump(std::string& err) {
        ++prepares;
        return finish(nullptr, err);
    }
};

enum class Exit { Settle, Window, BeforePump, Immediate };

// The promotion's copy stream waits on a gap recorded after the primary wait. Model that dependency without
// blocking the test on a missing signal, and count a copy as applied only if the tier is still healthy.
struct PendingCopy {
    bool pending = true, applied = false;

    void drain(uint32_t completion, uint32_t seq, uint32_t abort, bool failed) {
        if (completion != seq && !abort) return;
        pending = false;
        applied = !failed;
    }
};

bool check(Exit exit, bool p2p, bool fail) {
    basalt::core::PeerJoin<Peer> join;
    Peer owner{fail}, other;
    const std::array peers{&other, &owner};
    std::string err;
    bool failed = false;
    uint32_t mapped = 9, device = 9, abort = 0;
    constexpr uint32_t seq = 10;
    join.arm(owner, p2p ? &abort : &mapped, p2p ? 1u : seq);
    // One copy is queued behind the gap. A successful peer releases the primary wait itself.
    PendingCopy copy;
    if (!fail) (p2p ? device : mapped) = seq;
    bool ok = false;
    switch (exit) {
        case Exit::Settle: ok = join.settle(failed, err); break;
        case Exit::Window: ok = join.finish_window(peers, failed, err); break;
        case Exit::BeforePump: ok = join.finish(owner, failed, err, true); break;
        case Exit::Immediate: ok = join.finish(owner, failed, err); break;
    }
    // A synchronization here would hang if the wait had not been released before the copy drain.
    copy.drain(p2p ? device : mapped, seq, abort, failed);
    if (copy.pending || copy.applied == fail) return false;
    if (abort != (fail && p2p) || (p2p && mapped != 9)) return false;
    if (ok == fail || failed != fail || err != (fail ? "injected peer failure" : "")) return false;
    if (other.finishes != (exit == Exit::Window) || owner.prepares != (exit == Exit::BeforePump)) return false;
    if (!join.settle(failed, err) || owner.finishes != 1) return false;
    owner.fail = false;
    // A later successful cleanup must never turn an incomplete window into a usable one.
    return join.finish_window(peers, failed, err) == !fail;
}

}  // namespace

int main() {
    for (auto exit : {Exit::Settle, Exit::Window, Exit::BeforePump, Exit::Immediate})
        for (bool p2p : {false, true})
            for (bool fail : {false, true})
                if (!check(exit, p2p, fail)) {
                    std::fprintf(stderr, "peer join failed: exit=%d p2p=%d fail=%d\n", int(exit), p2p, fail);
                    return 1;
                }
    std::puts("peer_join_test: ok");
}
