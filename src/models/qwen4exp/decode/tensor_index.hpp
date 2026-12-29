// Fixed resident ring and state, followed by a row-interleaved FP32 index shared by the slot's layers.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

class KvArena;
struct ModelGeometry;

/// Reserve the usual tensor slot budget. An unsupported layout leaves the arena closed.
bool open_tensor_slot(const ModelGeometry& g, int64_t cells, KvArena& arena, std::string& err);

struct TensorIndexSide {
    KvArena* slot;
    int device;
    uint64_t reserve;
};

/// Back a write on both ranks. A peer refusal rolls the first rank back to its previous prefix.
bool grow_tensor_slot(TensorIndexSide primary, TensorIndexSide peer, int64_t cells, bool& refused, std::string& err);

}  // namespace basalt::core
