// Fixed resident ring and state, followed by row-interleaved FP32 keys or packed previews shared by the slot's layers.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

class KvArena;
struct ModelGeometry;

/// Replace only the extra slots' FP32 index. Zero means this geometry cannot use the compact layout.
uint64_t tensor_compact_bytes(const ModelGeometry& g, int64_t cells);
uint64_t tensor_host_index_bytes(const ModelGeometry& g, int64_t cells);

/// Reserve the planned slot budget. An unsupported full layout leaves the arena closed.
bool open_tensor_slot(const ModelGeometry& g, int64_t cells, KvArena& arena, std::string& err, bool compact = false);

struct TensorIndexSide {
    KvArena* slot;
    int device;
    uint64_t reserve;
};

/// Back a write on both ranks. A peer refusal rolls the first rank back to its previous prefix.
bool grow_tensor_slot(TensorIndexSide primary, TensorIndexSide peer, int64_t cells, bool& refused, std::string& err);

}  // namespace basalt::core
