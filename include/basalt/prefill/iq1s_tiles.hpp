// include/basalt/prefill/iq1s_tiles.hpp - IQ1_S and IQ1_M experts of a prompt's launch on the int8 tensor cores, two and a half times as fast as through ggml's MMQ kernels.
//
// The activations of an expert's rows are kept in tiles of eight rows, laid out as the tensor cores read them, and the kernel walks over 256 values a step with the next
// step's weights and activations on their way into a second buffer (src/prefill/iq1s_tiles.cu says how). The integer sums and the scales are those of the decode kernels
// (native_gu2_kernel, native_down_sub8_kernel), only the order of the float sums differs; MMQ rounds the scales to half precision on the way.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::iq1s {

constexpr int kRowsType = 19;    // the ggml type (IQ1_S) whose activation blocks `gather` reads: what mmq::quantize is asked for
constexpr int kTileRows = 8;     // activation rows a tile
constexpr int kChunkTiles = 8;   // most tiles a block multiplies at once

/// Some rows of one expert: what a block of the product takes.
struct Chunk {
    int32_t e, ng;       // the expert's number in the launch, tiles
    int32_t row, rows;   // the first of the launch's rows, and how many
    int32_t at;          // tiles of all chunks before this one
};
/// Eight rows (fewer at an expert's end) of a chunk: what a block of `gather` and `gate` writes.
struct Tile {
    int32_t row, rows;   // the first of the launch's rows, and how many
    int32_t at, g, ng;   // its chunk's `at`, its place in the chunk, the chunk's tiles
};

/// A launch's experts cut into chunks and tiles. `mem` (host) takes the chunks, then the tiles: plan_bytes for a launch's rows and experts are enough.
struct Plan {
    int chunks = 0, tiles = 0;
    size_t tiles_at = 0;   // bytes from the first chunk to the first tile
    size_t bytes() const { return tiles_at + (size_t) tiles * sizeof(Tile); }
};
Plan plan(const int32_t* bounds, int n, void* mem);
inline int64_t most_tiles(int64_t rows, int experts) { return rows / kTileRows + experts; }
inline size_t plan_bytes(int64_t rows, int experts) { return (size_t) most_tiles(rows, experts) * (sizeof(Chunk) + sizeof(Tile)); }
/// Bytes of `tiles` tiles of rows with `cols` values.
size_t tile_bytes(int64_t tiles, int64_t cols);

struct Device;

/// There is a kernel for [w_rows, w_cols] weights of `type` (19: IQ1_S, 29: IQ1_M).
bool fits(int type, int64_t w_rows, int64_t w_cols);

/// The kernels on the current device. Their few KB of device memory are taken once a device and kept; launches of a device go on one stream at a time.
class Context {
public:
    bool reserve();   // the device's memory, the kernels loaded; false: no room
    /// The launch's rows out of `xq` (`src_rows` rows of `cols` values, quantized by mmq::quantize for kRowsType): row i of the launch is row ids[i].
    void gather(const void* xq, int64_t src_rows, const int32_t* ids, const Plan& p, const void* plan_dev, int64_t cols, void* tiles, void* stream);
    /// h = silu(min(g, limit)) clamp(u, limit) of [rows][gate n_ff, up n_ff], rounded as mmq::swiglu_clamped_quantize does.
    void gate(const float* gu, const Plan& p, const void* plan_dev, int64_t n_ff, float limit, void* tiles, void* stream);
    /// dst[row] = the expert's [w_rows, w_cols] weights of `type` (w[e], on the device) times the launch's row.
    void product(int type, const void* const* w, const Plan& p, const void* plan_dev, int64_t w_rows, int64_t w_cols, const void* tiles, float* dst, int64_t ld, void* stream);

private:
    Device* dev_ = nullptr;
};

}  // namespace basalt::prefill::iq1s
