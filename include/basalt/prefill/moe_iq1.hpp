// include/basalt/prefill/moe_iq1.hpp - a prompt chunk's IQ1_S and IQ1_M experts on int8 tensor cores, in place of MMQ's
// products (moe_mmq.hpp). The weights are read where they lie. A launch's activation rows are laid out in tiles of eight,
// each expert's from a tile of its own on, so a row's values depend on the row and the weights alone, not on the rows or
// the experts beside it. The integer sums are exact and every scale keeps the precision it is stored in: only the fp32 sums
// round.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::iq1 {

/// The ggml type (IQ1_M) whose activation rows `gather` takes from mmq::quantize and mmq::swiglu_clamped_quantize: an fp32
/// scale per 32 values.
constexpr int kRowsType = 29;
/// The most experts of one launch.
constexpr int kMaxExperts = 32;

/// There is a product for weights of `ggml_type` with `w_rows` rows of `w_cols` values.
bool fits(int ggml_type, int64_t w_rows, int64_t w_cols);
/// Bytes of a launch's tiles: `rows` activation rows of `cols` values over `n` experts.
size_t tile_bytes(int64_t rows, int n, int64_t cols);

/// The launch context, bound to the device it is made on, whose kernels it loads. Its launches go on one stream at a time.
class Context {
public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    /// A launch's rows into tiles: row i is row ids[i] of `xq` (`src_rows` rows of `cols` values, quantized for kRowsType),
    /// and expert e takes the rows [bounds[e], bounds[e + 1]) of the launch's `rows` (n + 1 bounds from 0 on, device).
    void gather(const void* xq, int64_t src_rows, const int32_t* ids, const int32_t* bounds, int n, int64_t rows,
                int64_t cols, void* tiles, void* stream);
    /// mmq::Context::run over tiles: `xq` is what `gather` wrote for the same bounds, `w_ptrs` the experts' matrices (each
    /// 8-byte aligned, and read up to the next 16-byte boundary behind it), and row i goes to dst + i * ld_dst (`ids` is
    /// not read).
    void run(const mmq::Product& p, void* stream);

private:
    int32_t* next_ = nullptr;   // device: the units a launch's blocks have asked for, 0 between launches
    int sms_ = 0;
};

}  // namespace basalt::prefill::iq1
