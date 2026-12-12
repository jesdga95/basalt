// basalt/models/qwen4exp/shape.hpp - the shapes of the Qwen4-Exp architecture the kernels are compiled for.
//
// A pack states its own widths in its metadata.  Several sets of widths are built into the engine: Flash-Next's,
// Qwen4-MoE's (transformers' Qwen4MoeTextConfig defaults), Qwen4-35B-A3B's and dense Qwen4-27B's (predicted: Qwen3.8-27B's
// backbone with the Qwen4 layers, the hyper-connection rank n_embd / 8).  All are compiled in; the load picks one
// from the pack's geometry (`select_shape`) and a pack of any other shape is refused.  Kernels that hold a width as a compile-time
// constant are instantiated for each shape and called through the active one, so Flash-Next keeps exactly the code it
// had.  Host code reads the active shape.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp {

struct Shape {
    int embd;          ///< hidden size
    int heads;         ///< attention query heads (head width 256)
    int kv;            ///< attention KV heads
    int gdn_v;         ///< GDN value heads (key heads 16, head width 128)
    int idx_heads;     ///< indexer query heads (one key head)
    int idx_dim;       ///< indexer head width
    int ff;            ///< routed (and shared) expert width; a dense model's MLP width
    int lr;            ///< hyper-connection low rank (hc_lowrank)
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (equals heads * 256)
    constexpr int group() const { return heads / kv; }                  ///< query heads per KV head
    constexpr int idx_q() const { return idx_heads * idx_dim; }         ///< indexer query width
    constexpr bool operator==(const Shape&) const = default;
};
inline constexpr Shape kFlash{2560, 24, 2, 48, 4, 128, 640, 320};
inline constexpr Shape kMoe{2048, 16, 2, 32, 4, 256, 512, 320};
inline constexpr Shape kA3b{2048, 16, 2, 32, 4, 128, 512, 256};
inline constexpr Shape k27b{5120, 24, 4, 48, 4, 128, 17408, 640};
static_assert(kFlash.value() == kFlash.heads * 256 && kMoe.value() == kMoe.heads * 256 && kA3b.value() == kA3b.heads * 256 &&
                  k27b.value() == k27b.heads * 256,
              "the attention output and the GDN output share buffers of one width");

/// Every shape built in, by index.  The index is what the dispatching entry points switch on (each kernel file built per shape has
/// one case per entry here, and a `static_assert` on kShapeCount: a new shape is a row here and a case there).
inline constexpr Shape kShapes[] = {kFlash, kMoe, kA3b, k27b};
inline constexpr int kShapeCount = (int) (sizeof kShapes / sizeof kShapes[0]);
inline constexpr int kFlashShape = 0, kMoeShape = 1, kA3bShape = 2, k27bShape = 3;

/// The shape the loaded pack runs on (Flash-Next's until a load selects another); one model per process.
inline int& active_shape_index_ref() {
    static int index = kFlashShape;
    return index;
}
inline int shape_index() { return active_shape_index_ref(); }
inline const Shape& active_shape() { return kShapes[shape_index()]; }
/// Flash-Next's shape: the fast paths built for its widths only (the fused hyper-connection read, the mid chain) key on this.
inline bool shape_is_flash() { return shape_index() == kFlashShape; }

}  // namespace basalt::models::qwen4exp
