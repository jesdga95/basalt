// Dispatch disjoint session windows while keeping the eligible subset batched.
#pragma once
#include "basalt/model/adapter.hpp"

#include <vector>

namespace basalt::model {

// The caller checks that all sessions are distinct and share one model.
// Requests own their output pointers, so no result has to be permuted back.
template<class Session, class Ready>
Result decode_mixed(Session* const* peers, const DecodeRequest* reqs, int n, Ready ready) {
    std::vector<Session*> group;
    std::vector<DecodeRequest> windows;
    std::vector<int> solo;
    for (int i = 0; i < n; ++i) {
        if (ready(i)) {
            group.push_back(peers[i]);
            windows.push_back(reqs[i]);
        } else {
            solo.push_back(i);
        }
    }
    if (group.size() > 1) {
        if (Result r = group.front()->decode_batch(group.data(), windows.data(), (int) group.size()); !r.ok()) return r;
    } else if (group.size() == 1) {
        if (Result r = group.front()->decode_window(windows.front()); !r.ok()) return r;
    }
    for (int i : solo)
        if (Result r = peers[i]->decode_window(reqs[i]); !r.ok()) return r;
    return {};
}

}  // namespace basalt::model
