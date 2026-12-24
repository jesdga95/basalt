// src/models/mistral5/kernels/sdsa_kchunk.cuh - K-chunked prompt indexer launch wrappers.
// Included inside namespace basalt::models::mistral5 at the end of sdsa.cu.
#pragma once

void idx_panel_scores_kchunk(const float* queries, const float* qw, const int32_t* pos, int rows, int top_k,
                             const uint32_t* keys, int k_offset, int k_count, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || k_count <= 0) return;
    if (rows % 32 != 0) throw std::runtime_error("mistral5 idx_panel_scores_kchunk: rows must be a multiple of 32");
    if (k_offset % kKeyPanel != 0)
        throw std::runtime_error("mistral5 idx_panel_scores_kchunk: k_offset must be a multiple of 128");
    const int n_tiles = (k_count + kKeyPanel - 1) / kKeyPanel;
    const bool cs = panel_use_stream_stores(rows, ld, stream);
    bk::launch_pdl(cs ? idx_panel_scores_kernel<true> : idx_panel_scores_kernel<false>,
                   panel_score_grid(rows, n_tiles, stream), dim3(256), 0, (cudaStream_t) stream,
                   reinterpret_cast<const uint4*>(queries), qw, pos, top_k, keys, scores, ld, PanelScreen{},
                   k_offset / kKeyPanel, n_tiles);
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
    if (chunks > kTopMergeFan) {
        const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
        const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
        auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
        auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
        bk::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                       top_k, k_chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
        bk::launch_pdl(idx_topk_merge_groups_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, k_chunk, groups,
                       (const uint64_t*) gcand, (const int*) gcount, sel);
    } else {
        bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, k_chunk, chunks,
                       (const uint64_t*) cand, (const int*) count, sel);
    }
    check("idx_topk_kchunk_merge");
}
