// basalt/models/qwen4exp/shape.hpp - the two shapes of the Qwen4-Exp architecture the kernels are compiled for.
//
// A pack states its own widths in its metadata.  Two sets of widths are built into the engine: Flash-Next's and
// Qwen4-MoE's (transformers' Qwen4MoeTextConfig defaults).  Both are compiled in; the load picks one from the pack's
// geometry (`select_shape`) and a pack of any other shape is refused.  Kernels that hold a width as a compile-time
// constant are instantiated for each shape and called through the active one, so Flash-Next keeps exactly the code it
// had.  Host code reads the active shape.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp {

struct Shape {
    int embd;          ///< hidden size
    int heads;         ///< attention query heads (head width 256)
    int gdn_v;         ///< GDN value heads (key heads 16, head width 128)
    int idx_dim;       ///< indexer head width (4 query heads, one key head)
    int ff;            ///< routed (and shared) expert width
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (equals heads * 256)
    constexpr int idx_q() const { return 4 * idx_dim; }                 ///< indexer query width
    constexpr bool operator==(const Shape&) const = default;
};
inline constexpr Shape kFlash{2560, 24, 48, 128, 640};
inline constexpr Shape kMoe{2048, 16, 32, 256, 512};
static_assert(kFlash.value() == kFlash.heads * 256 && kMoe.value() == kMoe.heads * 256,
              "the attention output and the GDN output share buffers of one width");

/// The shape the loaded pack runs on (Flash-Next's until a load selects another); one model per process.
inline const Shape*& active_shape_ptr() {
    static const Shape* p = &kFlash;
    return p;
}
inline const Shape& active_shape() { return *active_shape_ptr(); }
inline bool shape_is_flash() { return active_shape_ptr() == &kFlash; }

}  // namespace basalt::models::qwen4exp
