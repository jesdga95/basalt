// include/basalt/core/deferred_restore.hpp - CUDA-free state-machine rules for deferred peer-homed expert refills.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// True when a tier may defer missing peer-homed copy refills past decode windows.
inline bool can_defer_peer_restore(bool has_peers, bool has_file_homes, bool multi_class) {
    return has_peers && !has_file_homes && !multi_class;
}

/// True when a missing copy should stay deferred on its peer card rather than copying over PCIe during TTFT.
inline bool should_defer_slot(bool ram_homed, bool has_peer_blob) {
    return !ram_homed && has_peer_blob;
}

/// True when PromptPath::end() must drain a deferred restore even though no prompt workspace is currently open.
inline bool prompt_end_drains_deferred(bool began, bool defer_peer, bool has_deferred) {
    return !began && !defer_peer && has_deferred;
}

/// Runs `drain()` only when PromptPath::end() is called with no open prompt, defer_peer=false, and queued refills.
template <class DrainFn>
inline bool drain_deferred_on_end(bool began, bool defer_peer, bool has_deferred, DrainFn&& drain) {
    if (!prompt_end_drains_deferred(began, defer_peer, has_deferred)) return true;
    return drain();
}

/// Cancels any deferred peer restore before lend()'s free-memory early return so claimed slots return to recall_.
template <class CancelFn, class EnoughFn, class LendBytesFn>
inline bool lend_with_deferred_cancel(bool has_deferred, CancelFn&& cancel, EnoughFn&& enough, LendBytesFn&& lend_bytes) {
    if (has_deferred && !cancel()) return false;
    if (enough()) return true;
    return lend_bytes();
}

/// Returns every queued deferred slot to recall_, clears owner_/busy_, sorts touched layers, and empties `queue`.
template <class Entry, class RecallFn, class ClearSlotFn, class SortLayersFn>
inline void cancel_deferred_entries(std::vector<Entry>& queue, RecallFn&& recall, ClearSlotFn&& clear_slot,
                                    SortLayersFn&& sort_layers) {
    for (const Entry& p : queue) {
        recall(p);
        clear_slot(p);
    }
    sort_layers();
    queue.clear();
}

/// Submits queued deferred entries, skipping unpinned experts and rolling any unsubmitted tail back to recall_.
template <class Entry, class PinnedFn, class CopyFn, class RecallFn, class ClearSlotFn, class SortLayersFn>
inline bool submit_deferred_entries(std::vector<Entry>& queue, PinnedFn&& is_pinned, CopyFn&& copy_entry,
                                    RecallFn&& recall, ClearSlotFn&& clear_slot, SortLayersFn&& sort_layers) {
    bool submit_ok = true;
    size_t i = 0;
    for (; i < queue.size(); ++i) {
        const Entry& p = queue[i];
        if (!is_pinned(p)) {
            clear_slot(p);
            continue;
        }
        if (!copy_entry(p)) {
            submit_ok = false;
            break;
        }
    }
    if (!submit_ok) {
        for (size_t j = i; j < queue.size(); ++j) {
            recall(queue[j]);
            clear_slot(queue[j]);
        }
        sort_layers();
    }
    queue.clear();
    return submit_ok;
}

}  // namespace basalt::core
