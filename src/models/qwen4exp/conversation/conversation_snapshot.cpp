#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "conversation_checked.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cstring>
#include <limits>

namespace basalt::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = basalt::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8 || st.kv_k8v5)) {
        error = "conversation snapshot: hybrid K8V4 requires an identity layout and distinct format flags";
        return false;
    }
    if (st.kv_k8v5 && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8 || st.kv_hybrid)) {
        error = "conversation snapshot: K8V5 requires an identity layout and distinct format flags";
        return false;
    }
    const auto s = basalt::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (st.kv_q4 && g.head_dim % 32) || (st.kv_k8v5 && g.head_dim % 32) ||
        (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_k8v5 ? (size_t) basalt::kernels::kv_k8v5_key_bytes_per_head(g.head_dim)
                      : st.kv_q4 ? (size_t) basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                 : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V
    // (KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (Q4_0 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid && !st.kv_k8v5 ? 16 : 0;
    l = {(st.kv_k8v5 ? 5 : st.kv_hybrid ? 3 : st.kv_fp4 ? 4 : qsa_kv_format(st)) + rotated,
         cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    } else if (st.kv_k8v5) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   basalt::kernels::kv_k8v5_value_bytes_per_head(g.head_dim)})) {
            error = "conversation snapshot: K8V5 V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid) return {st.k_q, st.v_q4, st.k_scale, nullptr, st.idx_pooled};
    if (st.kv_k8v5)
        return {host ? st.host.k_q80 : st.k_q80, host ? st.host.v_q51 : st.v_q51, nullptr, nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_k8v5 ? !st.k_q80 || !st.v_q51
                     : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                  : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// An elastic state backs only a prefix of its cells; a copy past it would fault inside the driver.
bool backed(const QsaState& st, const Layout& l, std::string& error) {
    int64_t have = st.kv_arena ? st.kv_arena->cells() : l.cells;
    if (st.kv_group) have = std::min(have, st.kv_group->cells());
    if (have >= l.cells) return true;
    error = "conversation snapshot: " + std::to_string((long long) l.cells) + " cells to copy, " +
            std::to_string((long long) have) + " backed";
    return false;
}

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = basalt::core::device_copy(dst, src, n, cudaMemcpyDefault);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

// An array of a session's shared range (QsaState::page_mul > 1) has its pages `stride` bytes apart; the image holds them end to
// end. Bytes [at, at + n) of the image side against the array's pages (to_dev: the image is the source).
bool paged_transfer(bool to_dev, void* dev, size_t page, size_t stride, void* image, size_t n, size_t at, std::string& error) {
    if (!n) return true;
    if (stride == page || page == 0) return to_dev ? transfer(static_cast<uint8_t*>(dev) + at, image, n, error)
                                                   : transfer(image, static_cast<const uint8_t*>(dev) + at, n, error);
    if (!dev || !image) { error = "conversation snapshot: missing state buffer"; return false; }
    const auto copy2d = [&](size_t first, size_t offset, size_t width, size_t height, size_t done) {
        uint8_t* d = static_cast<uint8_t*>(dev) + first * stride + offset;
        uint8_t* h = static_cast<uint8_t*>(image) + done;
        const cudaError_t e = to_dev ? cudaMemcpy2D(d, stride, h, page, width, height, cudaMemcpyDefault)
                                     : cudaMemcpy2D(h, page, d, stride, width, height, cudaMemcpyDefault);
        if (e == cudaSuccess) return true;
        error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
        return false;
    };
    size_t done = 0;
    while (done < n) {
        const size_t pos = at + done, pg = pos / page, off = pos % page;
        if (off != 0 || n - done < page) {   // a partial page
            const size_t w = std::min(page - off, n - done);
            if (!copy2d(pg, off, w, 1, done)) return false;
            done += w;
        } else {                              // whole pages
            const size_t h = (n - done) / page;
            if (!copy2d(pg, 0, page, h, done)) return false;
            done += h * page;
        }
    }
    return true;
}

// The pool array i (K, V, their scales: 0..3; 4 the pooled indexer keys) of `st` holding `bytes` of image: its page bytes
// (a pooled row for 4) and its pages' stride.
void page_span(const QsaState& st, const Layout& l, size_t bytes, size_t i, size_t& page, size_t& stride) {
    if (i == 4) {
        page = l.pooled_rows > 0 && bytes ? bytes / (size_t) l.pooled_rows : 0;
        stride = page != 0 ? (size_t) st.idx_pooled_stride * sizeof(float) : 0;
        return;
    }
    page = l.cells > 0 && bytes ? bytes / (size_t) (l.cells / l.page_size) : 0;
    stride = i < 4 && st.page_mul > 1 && st.kv_group != nullptr ? page * (size_t) st.page_mul : page;
}
} // namespace

static bool capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, size_t& bytes, std::string& error, size_t* full_segments) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    if (full_segments)
        for (const size_t n : sizes) *full_segments += n / ConversationBuffer::segment_bytes;
    return true;
}

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error) {
    return capture_bytes(image, st, g, upto, index, bytes, error, nullptr);
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, size_t* full_segments) {
    size_t bytes = 0;
    std::string error;
    return capture_bytes({}, st, g, upto, index, bytes, error, full_segments) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes, ConversationSegmentPool* pool) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error) || !backed(st, l, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    image.held_from = -1;   // a draft store's save sets it
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / basalt::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
        dst[i]->resize_for_overwrite(sizes[i], pool);   // every new byte is copied in below
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                return paged_transfer(false, src[i], page, stride, p, n, at, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    return true;
}

// The tail of a streamed park: captures only the cells [tail_from, upto) - the K/V past the last whole block - into
// the image's buffers.  The blocks themselves stream device-to-slot-to-disk; this is the small remainder that rides
// in the conversation file.  The metadata describes the whole extent, as a whole-image save writes it, so the
// conversation file's K/V header reads the same whether the image arrived whole or was streamed.
bool conversation_kv_save_tail(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                               int64_t tail_from, int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error) || !backed(st, l, error)) return false;
    if (tail_from < 0 || tail_from > l.cells) {
        error = "conversation snapshot: tail start past the K/V extent";
        return false;
    }
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    for (size_t i = 0; i < dst.size(); ++i) {
        // Where the tail begins in the device's linear space and how much of it there is: K, V and their scales are
        // `unit` bytes a cell past tail_from; the indexer is `unit` bytes a pooled row past tail_from's row.
        const uint64_t unit = i == 4 ? (l.pooled_rows > 0 ? sizes[i] / (uint64_t) l.pooled_rows : 0)
                                     : (l.cells > 0 ? sizes[i] / (uint64_t) l.cells : 0);
        const uint64_t base = unit * (uint64_t) (i == 4 ? tail_from / ib : tail_from);
        const uint64_t n = base < sizes[i] ? sizes[i] - base : 0;
        dst[i]->resize_for_overwrite(n);
        if (!n) continue;
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        if (!dst[i]->visit(0, n, [&](uint8_t* p, size_t got, size_t at) {
                return paged_transfer(false, src[i], page, stride, p, got, base + at, error);
            })) return false;
    }
    return true;
}

// The tail of a layer already captured whole: the same `unit` arithmetic save_tail uses, over the image's buffers
// instead of the pools', so the two agree byte for byte on the cells [tail_from, extent) and on the whole extent's
// metadata (which is what the store's tail sections and the reader's extent check are cut against).
bool conversation_kv_tail_from_image(ConversationKv& tail, const ConversationKv& whole, int64_t tail_from,
                                     std::string& error) {
    if (tail_from < 0 || tail_from > whole.cells) {
        error = "conversation snapshot: tail start past the K/V extent";
        return false;
    }
    tail.format = whole.format;
    tail.cells = whole.cells;
    tail.heads = whole.heads;
    tail.head_dim = whole.head_dim;
    tail.page_size = whole.page_size;
    tail.pooled_rows = whole.pooled_rows;
    tail.idx_dim = whole.idx_dim;
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    const std::array<const ConversationBuffer*, 5> src = {&whole.k, &whole.v, &whole.k_scale, &whole.v_scale,
                                                          &whole.pooled};
    const std::array<ConversationBuffer*, 5> dst = {&tail.k, &tail.v, &tail.k_scale, &tail.v_scale, &tail.pooled};
    for (size_t i = 0; i < dst.size(); ++i) {
        const int64_t rows = i == 4 ? whole.pooled_rows : whole.cells;
        const size_t total = src[i]->size();
        const uint64_t unit = rows > 0 ? (uint64_t) total / (uint64_t) rows : 0;
        const uint64_t base = unit * (uint64_t) (i == 4 ? tail_from / ib : tail_from);
        const uint64_t n = base < total ? (uint64_t) total - base : 0;
        dst[i]->resize_for_overwrite(n);
        if (!n) continue;
        const ConversationBuffer* from = src[i];
        if (!dst[i]->visit(0, n, [&](uint8_t* p, size_t got, size_t at) {
                return from->visit(base + at, got, [&](const uint8_t* q, size_t m, size_t) {
                    if (m != got) { error = "conversation snapshot: tail run does not line up"; return false; }
                    std::memcpy(p, q, m);
                    return true;
                });
            })) return false;
    }
    return true;
}

// The restore side's mirror of conversation_kv_save_tail: the tail's buffers - the cells [tail_from, upto), the small
// remainder that rode in the conversation file - go back into the device's pools.  The blocks themselves the caller
// streams slot-to-device through conversation_kv_block_restore.  Write-only, like that seam: the metadata describes
// the whole extent (as save_tail wrote it), so the tail's own payload size is what is validated here, and the
// resident refill a restored conversation needs is the caller's, once every write - tail and blocks - has landed.
bool conversation_kv_restore_tail(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                  int64_t tail_from, int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error) || !backed(st, l, error)) return false;
    if (tail_from < 0 || tail_from > l.cells) {
        error = "conversation snapshot: tail start past the K/V extent";
        return false;
    }
    if (image.format != l.format || image.heads != g.n_head_kv || image.head_dim != g.head_dim ||
        image.page_size != l.page_size || image.pooled_rows != l.pooled_rows || image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    const auto dst = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    for (size_t i = 0; i < dst.size(); ++i) {
        // save_tail's base reversed: where the tail begins in the device's linear space and how much of it there is.
        const uint64_t unit = i == 4 ? (l.pooled_rows > 0 ? sizes[i] / (uint64_t) l.pooled_rows : 0)
                                     : (l.cells > 0 ? sizes[i] / (uint64_t) l.cells : 0);
        const uint64_t base = unit * (uint64_t) (i == 4 ? tail_from / ib : tail_from);
        const uint64_t n = base < sizes[i] ? sizes[i] - base : 0;
        if (src[i]->size() != n) { error = "conversation snapshot: invalid tail payload size"; return false; }
        if (!n) continue;
        if (!dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        if (!src[i]->visit(0, n, [&](const uint8_t* p, size_t got, size_t at) {
                return paged_transfer(true, dst[i], page, stride, const_cast<uint8_t*>(p), got, base + at, error);
            })) return false;
    }
    return true;
}

// One K/V layer's bytes per cell and per pooled row - the rates a streamed park's block seam and the store's
// put_streaming are given.  Pure geometry: the layout's byte counts over its cells and rows, so the slot's sections
// size exactly as the block file's section table records them.
bool conversation_kv_rates(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                           ConversationRate& rates, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    rates = ConversationRate{};
    if (l.cells > 0) {
        const std::array<size_t, 4> sizes = {l.data, l.value_data, l.scales, l.value_scales};
        for (int k = 0; k < 4; ++k) rates.cell[k] = sizes[k] / (uint64_t) l.cells;
    }
    rates.row = l.pooled_rows > 0 ? l.pooled / (uint64_t) l.pooled_rows : 0;
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    return true;
}

namespace {
// After the authoritative pools are written: the resident copies refill from them before any attention reads.
bool settle_resident(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    if (st.kv_mode == 1) basalt::kernels::kv_stream_reset(st.map, nullptr);
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = basalt::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        basalt::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, nullptr);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}
}  // namespace

// The resident refill the streaming seams leave to the caller: settle_resident, exposed for the serve-side hook.
bool conversation_kv_settle(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    return settle_resident(st, g, upto, error);
}

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !backed(st, l, error)) return false;
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i) {
        size_t page = 0, stride = 0;
        page_span(st, l, src[i]->size(), i, page, stride);
        if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return paged_transfer(true, dst[i], page, stride, const_cast<uint8_t*>(p), n, at, error);
            })) return false;
    }
    return settle_resident(st, g, upto, error);
}

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, bool index,
                          std::string& error) {
    Layout a{}, b{};
    if (!layout(from, g, upto, index, a, error) || !valid(from, a, upto, error) || !backed(from, a, error) ||
        !layout(to, g, upto, index, b, error) || !valid(to, b, upto, error) || !backed(to, b, error))
        return false;
    if (a.format != b.format || a.cells != b.cells || a.pooled_rows != b.pooled_rows || a.page_size != b.page_size ||
        a.data != b.data || a.scales != b.scales || a.pooled != b.pooled || a.value_data != b.value_data ||
        a.value_scales != b.value_scales) {
        error = "conversation snapshot: the two sessions' K/V layouts differ";
        return false;
    }
    const auto src = pools(from);
    const auto dst = pools(to);
    const std::array<size_t,5> sizes = {a.data, a.value_data, a.scales, a.value_scales, a.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
        size_t page = 0, from_stride = 0, to_stride = 0;
        page_span(from, a, sizes[i], i, page, from_stride);
        page_span(to, b, sizes[i], i, page, to_stride);
        if (from_stride == page && to_stride == page) {
            if (!transfer(dst[i], src[i], sizes[i], error)) return false;
        } else if (sizes[i]) {   // pages of the shared ranges are apart: the pages copy as one 2-D copy
            const cudaError_t e = cudaMemcpy2D(dst[i], to_stride, src[i], from_stride, page, sizes[i] / page, cudaMemcpyDefault);
            if (e != cudaSuccess) { error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e); return false; }
        }
    }
    return settle_resident(to, g, upto, error);
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash, size_t page = 0,
                       size_t stride = 0, size_t base = 0) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!paged_transfer(false, const_cast<void*>(device), page, stride, buffer.data(), n, base + offset, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i) {
        size_t page = 0, stride = 0;
        Layout l{};
        if (!layout(st, g, upto, index, l, error)) return false;
        page_span(st, l, saved[i]->size(), i, page, stride);
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(authoritative[i], p, n, true, page, stride, at);
            })) return false;
    }
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

namespace {
// The copy a streamed block makes, shared by its two halves: for every K/V layer, each of the five buffers' cells
// over [cell_start, cell_start + cell_count) move between the device pool and the slot at `off`, in the section
// order the block file records.  `to_dev` picks the direction.  The rates and row_cells are the ones the
// conversation was put with, so the slot's layout is the file's section table exactly.
bool stream_kv_block(uint8_t* slot, const ConversationKvLayer* layers, size_t n_layers, const ModelGeometry& g,
                     const std::vector<ConversationRate>& rates, int64_t row_cells, int64_t cell_start,
                     int64_t cell_count, int64_t upto, bool to_dev, std::string& error) {
    if (n_layers != rates.size()) { error = "conversation block: a rate per K/V layer is required"; return false; }
    if (cell_start < 0 || cell_count <= 0) { error = "conversation block: invalid cell range"; return false; }
    const int64_t ib = row_cells > 0 ? row_cells : 1;
    if (cell_start % ib || cell_count % ib) {
        error = "conversation block: the cell range does not align to pooled rows";
        return false;
    }
    uint64_t off = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        if (layers[i].image) {
            // A host-resident layer (a batch-spec draft's, which its owner captured whole out of the drafter's K/V
            // store): its buffers already hold the cells in this file's order, so its block slice is a copy.  The
            // rates are the same ones the whole-image save of those bytes gives, so the slot lays out identically.
            if (to_dev) { error = "conversation block: a host-resident layer is not restored through the seam"; return false; }
            const ConversationKv& img = *layers[i].image;
            if (cell_start + cell_count > img.cells) {
                error = "conversation block: the cell range runs past the K/V extent";
                return false;
            }
            const std::array<const ConversationBuffer*, 5> bufs = {&img.k, &img.v, &img.k_scale, &img.v_scale,
                                                                   &img.pooled};
            for (int k = 0; k < 5; ++k) {
                const uint64_t unit = k < 4 ? rates[i].cell[k] : rates[i].row;
                const uint64_t count = k < 4 ? (uint64_t) cell_count : (uint64_t) (cell_count / ib);
                const uint64_t n = unit * count;
                const uint64_t at = unit * (uint64_t) (k < 4 ? cell_start : cell_start / ib);
                if (n) {
                    if (at + n > bufs[k]->size()) {
                        error = "conversation block: the layer's image is shorter than its rates";
                        return false;
                    }
                    const ConversationBuffer* from = bufs[k];
                    if (!from->visit(at, n, [&](const uint8_t* p, size_t m, size_t o) {
                            std::memcpy(slot + off + (o - at), p, m);
                            return true;
                        })) return false;
                }
                off += n;
            }
            continue;
        }
        const QsaState& st = *layers[i].state;
        Layout l{};
        if (!layout(st, g, upto, layers[i].index, l, error)) return false;
        if (!valid(st, l, upto, error) || !backed(st, l, error)) return false;
        if (cell_start + cell_count > l.cells) {
            error = "conversation block: the cell range runs past the K/V extent";
            return false;
        }
        const std::array<size_t, 5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
        const auto pool = pools(st);
        for (int k = 0; k < 5; ++k) {
            const uint64_t unit = k < 4 ? rates[i].cell[k] : rates[i].row;
            const uint64_t count = k < 4 ? (uint64_t) cell_count : (uint64_t) (cell_count / ib);
            const uint64_t n = unit * count;
            if (n) {
                // Where the range starts in the device's linear space: a cell's bytes sit `unit` apart, a pooled row's
                // `unit` apart over the block's first row.  paged_transfer maps that position to the page it lives on.
                const uint64_t at = unit * (uint64_t) (k < 4 ? cell_start : cell_start / ib);
                size_t page = 0, stride = 0;
                page_span(st, l, sizes[k], (size_t) k, page, stride);
                if (!paged_transfer(to_dev, pool[k], page, stride, slot + off, n, at, error)) return false;
            }
            off += n;
        }
    }
    return true;
}
}  // namespace

bool conversation_kv_block_save(uint8_t* slot, const ConversationKvLayer* layers, size_t n_layers,
                                const ModelGeometry& g, const std::vector<ConversationRate>& rates,
                                int64_t row_cells, int64_t cell_start, int64_t cell_count, int64_t upto,
                                std::string& error) {
    return stream_kv_block(slot, layers, n_layers, g, rates, row_cells, cell_start, cell_count, upto, false, error);
}

bool conversation_kv_block_restore(uint8_t* slot, const ConversationKvLayer* layers, size_t n_layers,
                                   const ModelGeometry& g, const std::vector<ConversationRate>& rates,
                                   int64_t row_cells, int64_t cell_start, int64_t cell_count, int64_t upto,
                                   std::string& error) {
    return stream_kv_block(slot, layers, n_layers, g, rates, row_cells, cell_start, cell_count, upto, true, error);
}

} // namespace basalt::core
