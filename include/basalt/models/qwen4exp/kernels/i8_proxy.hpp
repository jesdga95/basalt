// include/basalt/models/qwen4exp/kernels/i8_proxy.hpp - the two-stage draft head for the pack's row-scaled int8 head
// (head_i8, dense_tc.hpp's W8A8 head): a 2-bit copy (head_proxy.cuh) of a subset's rows packed from the int8 rows through a
// row map scores every row approximately; the rows near the best approximate score are rescored exactly with the W8A8
// head's arithmetic (one int32 dot, then the token's and the row's scales), and the exact best is the pick.  The pick is
// the full head's whenever its best row is among the rescored ones.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The rescoring window: every row whose approximate score is within this of the best one is scored exactly; when more
/// than kI8ProxyMaxRows are, the kI8ProxyMaxRows best by approximate score (the lower copy row on a tie).
constexpr float kI8ProxyDelta = 8.0f;
constexpr int kI8ProxyMaxRows = 64;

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
/// x_q8_1 (one q8_1 row) feeds the approximate pass, `act` (w8a8_plane of the same row) the exact one.  out_id = map[pick],
/// the largest exact score among the rescored rows (the lower copy row on a tie); out_prob its probability under the
/// softmax over every row, the rescored rows at their exact scores and the others at their approximate ones.  A NaN score
/// leaves its row out and +inf counts as the largest float; when no rescored row has an exact score left, the pick is the
/// lowest rescored row (map[0] when every row is left out) and its probability 0.  out_logit, when given: the pick's exact score, the bits of
/// w8a8_head_rows.  out_rows, when given (kI8ProxyMaxRows + 1 ints): the number of rescored rows, then those copy rows in
/// ascending order.  `scratch`: i8_proxy_scratch_bytes(n_cap).  `delta`: the rescoring window (kI8ProxyDelta, >= 0).
/// Device pointers; capturable.  False (nothing launched) on a shape it does not take.
bool i8_proxy_top1(const void* proxy, const void* plane, int n_in, int64_t n_out, const void* x_q8_1, const void* act,
                   int n_rows, int64_t n_cap, const int32_t* map, int32_t* out_id, float* out_prob, void* scratch,
                   void* stream, float* out_logit = nullptr, float delta = kI8ProxyDelta, int32_t* out_rows = nullptr);

}  // namespace basalt::kernels
