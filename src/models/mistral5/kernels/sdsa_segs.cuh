// Score and select from distinct caches in a batch. Included in namespace basalt::models::mistral5 in sdsa.cu.
#pragma once

namespace {

// One group per narrow query tile. Prefix ends flatten unequal key buckets without launching empty blocks
// for the difference. The table is a read-only kernel argument, not per-thread local storage or device scratch.
constexpr int kIdxGroups = 16;
struct IdxGroups {
    struct Group {
        const uint8_t* idx;
        int64_t stride;
        unsigned end_block;
        uint16_t row0, end_row;
    } group[kIdxGroups];
};
static_assert(sizeof(IdxGroups) <= 384 && kBatchCap <= UINT16_MAX);

__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_segs_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int top_k,
    __grid_constant__ const IdxGroups groups, int count, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (blockIdx.x < groups.group[mid].end_block) hi = mid;
        else lo = mid + 1;
    }
    const auto& g = groups.group[lo];
    const unsigned first = lo ? groups.group[lo - 1].end_block : 0;
    idx_scores_decode_stage<false>(qf, qw, pos, g.end_row, top_k, g.idx, g.stride, scores, ld, g.row0,
                                   (int64_t) (blockIdx.x - first) * kDecScoreKeys);
}

// One block per segment and key tile. Intersect the device range with this pass before reading its cache.
// The score stage masks each row at pos[r]+1 and skips short rows and tiles beyond the last visible key.
__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_batch_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int top_k,
    const GdpSeg* __restrict__ segs, const uint8_t* const* __restrict__ row_idx, int64_t stride,
    float* __restrict__ scores, int64_t ld, int base, int rows) {
    bk::pdl_wait();
    const GdpSeg& sg = segs[blockIdx.y];
    const int first = max(0, sg.row0 - base), end = min(rows, sg.row0 + sg.rows - base);
    for (int r = first; r < end; r += kDecScoreRows) {
        if (r != first) __syncthreads();   // the preceding query tile has finished reading shared memory
        idx_scores_decode_stage<false>(qf, qw, pos, end, top_k, row_idx[sg.row0], stride, scores, ld, r,
                                (int64_t) blockIdx.x * kDecScoreKeys);
    }
}

}  // namespace

void idx_select_batch(const float* qf, const float* qw, const int32_t* pos, int rows, const GdpSeg* segs, int count,
                      const uint8_t* const* row_idx, int64_t stride, int heads, int top_k, int64_t max_keys,
                      float* scores, int64_t score_cap, int32_t* sel, void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads || score_cap < max_keys) basalt::throw_runtime("mistral5 idx_select_batch: invalid score shape");
    // Tiling by rows alone keeps the launches independent of the segments, even when a pass splits one.
    const int pass = (int) std::min<int64_t>(rows, score_cap / max_keys);
    const dim3 grid((unsigned) ((max_keys + kDecScoreKeys - 1) / kDecScoreKeys), (unsigned) count);
    for (int base = 0; base < rows; base += pass) {
        const int n = std::min(pass, rows - base);
        bk::launch_pdl(idx_scores_batch_kernel, grid, dim3(kDecScoreWarps * 32), 0, (cudaStream_t) stream,
                       qf + base * heads * kIdxDim, qw + base * heads, pos + base, top_k, segs, row_idx, stride,
                       scores, max_keys, base, n);
        check("idx_scores_batch");
        idx_topk(scores, max_keys, pos + base, n, top_k, max_keys, sel + (size_t) base * top_k, scratch, stream);
    }
}

void idx_select_segs(const float* qf, const float* qw, const int32_t* pos, const IdxSeg* segs, int count, int heads,
                     int top_k, float* scores, int64_t score_cap, int32_t* sel, void* scratch, void* stream) {
    if (heads != kIdxHeads) basalt::throw_runtime("mistral5 idx_select_segs: the indexer has 4 heads");
    for (int i = 0; i < count;) {
        const IdxSeg& first = segs[i];
        if (first.keys <= top_k) { ++i; continue; }
        const int base = first.row0;
        const float* q = qf + (size_t) base * heads * kIdxDim;
        const float* w = qw + (size_t) base * heads;
        int32_t* selected = sel + (size_t) base * top_k;
        if (first.rows > score_cap / first.keys)
            basalt::throw_runtime("mistral5 idx_select_segs: a segment exceeds the score buffer");
        // Keep the ordinary score stage for a wide segment or an unpaired tail.
        if (first.rows > 8 || i + 1 == count) {
            idx_scores(q, w, pos + base, first.rows, heads, top_k, *first.cache, first.keys, scores, first.keys, stream);
            idx_topk(scores, first.keys, pos + base, first.rows, top_k, first.keys, selected, scratch, stream);
            ++i;
            continue;
        }
        IdxGroups groups{};
        int n = 0, rows = 0;
        unsigned blocks = 0;
        int64_t ld = 0;
        for (; i < count; ++i) {
            const IdxSeg& sg = segs[i];
            if (sg.keys <= top_k) continue;
            const int end = sg.row0 - base + sg.rows;
            const int64_t width = std::max(ld, sg.keys);
            if (sg.rows > 8 || n + (sg.rows + kDecScoreRows - 1) / kDecScoreRows > kIdxGroups ||
                end * width > score_cap) break;
            rows = end;
            ld = width;
            for (int r = sg.row0 - base; r < end; r += kDecScoreRows) {
                blocks += (unsigned) ((sg.keys + kDecScoreKeys - 1) / kDecScoreKeys);
                groups.group[n++] = {sg.cache->idx, idx_stride(*sg.cache), blocks, (uint16_t) r, (uint16_t) end};
            }
        }
        // Only pos[r]+1 keys are live, not ld. The exact selector skips short rows between groups. Its scratch
        // bound is monotone in rows and bucket; both fit the window allocation. Finish before overwriting scores.
        bk::launch_pdl(idx_scores_segs_kernel, dim3(blocks), dim3(kDecScoreWarps * 32), 0, (cudaStream_t) stream,
                       q, w, pos + base, top_k, groups, n, scores, ld);
        check("idx_scores_segs");
        idx_topk(scores, ld, pos + base, rows, top_k, ld, selected, scratch, stream);
    }
}
