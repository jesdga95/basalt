// include/basalt/models/qwen4exp/kernels/i8_proxy.hpp - the two-stage draft head for the pack's row-scaled int8 head
// (head_i8, dense_tc.hpp's W8A8 head): a 2-bit copy (head_proxy.cuh) of a subset's rows packed from the int8 rows through a
// row map, the rows near the best approximate score rescored exactly with the W8A8 head's arithmetic (one int32 dot, then
// the token's and the row's scales), the exact best is the pick.  The pick is the full head's whenever its best row is
// among the rescored ones.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The rescoring window: the rows whose approximate score is within this of the best one (at most 64, the best by that
/// score) are scored exactly.
constexpr float kI8ProxyDelta = 8.0f;

/// Whether rows of `n_in` values have a copy (the widths the kernels are built for).
bool i8_proxy_supported(int n_in) noexcept;
/// The 2-bit copy of `n_cap` rows of `n_in` values, and the scratch a call needs.
size_t i8_proxy_bytes(int n_in, int64_t n_cap);
size_t i8_proxy_scratch_bytes(int64_t n_cap);

/// Copy rows [row0, row0 + n) packed from the plane's rows rows[r] (`plane`: n_out int8 rows of n_in, then FP32 row
/// scales); a negative entry leaves the row as it is.
void i8_proxy_pack(const void* plane, int n_in, int64_t n_out, const int32_t* rows, int64_t row0, int64_t n, void* proxy,
                   int64_t n_cap, void* stream);

/// The argmax over the copy's first n_rows rows, row r being the plane's row map[r] (a negative entry never wins):
/// x_q8_1 (one q8_1 row) feeds the approximate pass, `act` (w8a8_plane of the same row) the exact one.  out_id = map[pick]
/// (the lower row on a tie); out_prob its softmax probability, the copy's approximate terms with the rescored rows' exact
/// ones; out_logit, when given, the pick's logit, the bits of w8a8_head_rows.  `scratch`: i8_proxy_scratch_bytes(n_cap).
/// `delta`: the rescoring window (kI8ProxyDelta).
/// Device pointers; capturable.  False (nothing launched) on a shape it does not take.
bool i8_proxy_top1(const void* proxy, const void* plane, int n_in, int64_t n_out, const void* x_q8_1, const void* act,
                   int n_rows, int64_t n_cap, const int32_t* map, int32_t* out_id, float* out_prob, void* scratch,
                   void* stream, float* out_logit = nullptr, float delta = kI8ProxyDelta);

}  // namespace basalt::kernels
