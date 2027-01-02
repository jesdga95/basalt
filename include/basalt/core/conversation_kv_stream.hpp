// include/basalt/core/conversation_kv_stream.hpp - a conversation's K/V from a disk read into device buffers, piece
// by piece, with the sink contract every model must honour enforced once instead of three times.
//
// The store's read delivers bytes to a sink (`conversation_stream.hpp`) from worker threads without an exception
// boundary and without knowing where the bytes belong.  Everything model-side that must be true of a sink - complete
// validation before the first destination write, a non-throwing sink, a serve-watchdog beat per piece, checked device
// selection, the integrated-device copy-landing guard, and a device completion barrier on every destination before
// success is reported - lives here.  A model supplies only the destination table: what its layout derivation says
// each (layer, part) is, where it is, how its pages are strided, and which device owns it.
#pragma once

#include "basalt/core/conversation_stream.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// One destination buffer of one K/V layer: the part's `bytes` land at `dst`, which lives on CUDA device `device`.
/// The store delivers the part's image bytes contiguous; a destination that keeps those pages `stride` bytes apart
/// (a strided VRAM range, a host-VMM array row) says so with `page` < `stride`.  `page` 0 or `page == stride` is a
/// contiguous destination.  The caller owns `dst`: it must be exactly `bytes` long, a live device (or device-mapped
/// host) allocation on `device`, quiesced, and backed.  The driver checks sizes and arithmetic, not VRAM extents -
/// only the model knows what `dst` is.
struct ConversationKvPart {
    void* dst = nullptr;
    uint64_t bytes = 0;
    uint64_t page = 0;
    uint64_t stride = 0;
    int device = 0;
};

/// One K/V layer's five parts, in the store's order: k, v, k scales, v scales, pooled rows.
struct ConversationKvLayer {
    std::array<ConversationKvPart, 5> parts;
};

/// Restores `kv` (a conversation's K/V left where a disk read found it) into `layers`, in the same layer order.
/// Every `parts[p].bytes` must equal `kv.bytes(layer, p)`; a part with bytes must have a destination.  All of it is
/// validated before the first destination write - sizes, destinations, page arithmetic and selectable devices: what
/// the destination IS remains the caller's check, the driver cannot see an allocation's extent or backing.  The sink
/// never throws and touches no shared state unsynchronized; it beats the serve watchdog per piece, selects each
/// part's device with checked cudaSetDevice, and copies 1-D and strided 2-D through the landing guard
/// (`device_copy.hpp`).  Before returning true the driver has completed a whole-device synchronization on every
/// distinct destination device - unrelated work on those cards waits with it - and has restored the calling
/// thread's current device.
///
/// A false return means a destination may be partly written: the caller MUST invalidate every destination in the
/// table (only the caller's validity bookkeeping can) - a model that cannot yet do so does not satisfy this
/// contract and must not be judged by the reference's weaker behaviour, which predates it.  A true return means
/// every byte is in place and landed; only then may the caller publish the state as valid.
bool conversation_kv_stream_restore(ConversationKvRead& kv, const std::vector<ConversationKvLayer>& layers,
                                    std::string& error);

}  // namespace basalt::core
