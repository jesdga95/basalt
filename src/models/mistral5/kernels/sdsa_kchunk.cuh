// src/models/mistral5/kernels/sdsa_kchunk.cuh - K-chunked prompt indexer launch wrappers.
// Included inside namespace basalt::models::mistral5 at the end of sdsa.cu.
#pragma once

void idx_panels_split(const SdsaCache& c, int k_split, int count, const float* qf, int rows, float* queries,
                      uint32_t* keys_lo, uint32_t* keys_hi, void* stream) {
    if (count <= 0 || rows < 32) return;
    if (k_split <= 0 || k_split >= count || (k_split % kKeyPanel) != 0)
        basalt::throw_runtime("mistral5 idx_panels_split: k_split must lie in (0, count) and align to 128");
    if (rows % 32 != 0) basalt::throw_runtime("mistral5 idx_panels_split: rows must be a multiple of 32");
    if (((uintptr_t) keys_lo & 15u) != 0 || ((uintptr_t) keys_hi & 15u) != 0 || ((uintptr_t) queries & 15u) != 0 ||
        ((uintptr_t) qf & 15u) != 0)
        basalt::throw_runtime("mistral5 idx_panels_split: buffers must be 16-byte aligned");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t stride = idx_stride(c);
    bk::launch_pdl(idx_key_panels_kernel, dim3((unsigned) ((k_split + kKeyPanel - 1) / kKeyPanel)), dim3(256), 0, st,
                   c.idx, stride, keys_lo, k_split, 0);
    bk::launch_pdl(idx_key_panels_kernel, dim3((unsigned) (((count - k_split) + kKeyPanel - 1) / kKeyPanel)), dim3(256),
                   0, st, c.idx, stride, keys_hi, count, k_split);
    bk::launch_pdl(idx_query_panels_kernel, dim3((unsigned) (rows / 32)), dim3(256), 0, st,
                   reinterpret_cast<const float4*>(qf), reinterpret_cast<uint4*>(queries));
    check("idx_panels_split");
}

void idx_panel_scores_kchunk(const float* queries, const float* qw, const int32_t* pos, int rows, int top_k,
                             const uint32_t* keys, int k_offset, int k_count, float* scores, int64_t ld, void* stream,
                             int panel_k_offset) {
    if (rows <= 0 || k_count <= 0) return;
    if (rows % 32 != 0) basalt::throw_runtime("mistral5 idx_panel_scores_kchunk: rows must be a multiple of 32");
    if (k_offset % kKeyPanel != 0 || panel_k_offset < 0 || panel_k_offset % kKeyPanel != 0 || k_offset < panel_k_offset)
        basalt::throw_runtime("mistral5 idx_panel_scores_kchunk: offsets must align to 128 and lie in panel range");
    const int n_tiles = (k_count + kKeyPanel - 1) / kKeyPanel;
    const bool cs = panel_use_stream_stores(rows, ld, stream);
    bk::launch_pdl(cs ? idx_panel_scores_kernel<true> : idx_panel_scores_kernel<false>,
                   panel_score_grid(rows, n_tiles, stream), dim3(256), 0, (cudaStream_t) stream,
                   reinterpret_cast<const uint4*>(queries), qw, pos, top_k, keys, scores, ld, PanelScreen{},
                   k_offset / kKeyPanel, n_tiles, panel_k_offset / kKeyPanel);
    check("idx_panel_scores_kchunk");
}

int idx_kchunk_rows(int max_pass, void* stream) {
    const int sms = multiprocessors((cudaStream_t) stream);
    const int wave = std::max(128, (sms / 32) * 32);
    return std::min(max_pass, wave);
}

void idx_topk_kchunk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int k_chunk, int kc,
                     int chunks, void* scratch, void* stream) {
    if (rows <= 0 || chunks <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    auto* cand = static_cast<uint64_t*>(scratch);
    auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
    const dim3 cgrid(1u, (unsigned) rows);
    if (two_sweep_select_fits()) {
        bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), kTwoSweepSmem, st, scores, ld, pos,
                       top_k, k_chunk, chunks, cand, count, kc);
    } else {
        bk::launch_pdl(idx_topk_chunk_kernel<false>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, k_chunk,
                       chunks, cand, count, kc);
    }
    check("idx_topk_kchunk");
}

void idx_topk_kchunk_merge(const int32_t* pos, int rows, int top_k, int k_chunk, int chunks, int32_t* sel,
                           void* scratch, void* stream) {
    if (rows <= 0 || chunks <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    auto* cand = static_cast<uint64_t*>(scratch);
    auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
    static_assert(kTopMaxChunks <= 64 && kTopMergeFan == 8);
    const bool cached = rows <= 4 && top_k == 2048;
    if (chunks > kTopMergeFan) {
        const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
        const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
        auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
        auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
        bk::launch_pdl(cached ? idx_topk_group_kernel<true> : idx_topk_group_kernel<false>, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                       top_k, k_chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
        bk::launch_pdl(cached ? idx_topk_merge_groups_kernel<true> : idx_topk_merge_groups_kernel<false>, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, k_chunk, groups,
                       (const uint64_t*) gcand, (const int*) gcount, sel);
    } else {
        bk::launch_pdl(cached ? idx_topk_merge_kernel<true> : idx_topk_merge_kernel<false>, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, k_chunk, chunks,
                       (const uint64_t*) cand, (const int*) count, sel);
    }
    check("idx_topk_kchunk_merge");
}
