// tests/models/qwen4exp/kernels/qsa_topk_parity.cpp - the QSA top-k the engine dispatches (qsa_block_topk) and the prompt
// path's partitioned select (qsa_block_topk_part) against the original kernel (qsa_block_topk_ref): the selected cells
// must be identical (GPU, synthetic, no model).
//
// A case is a context under a capacity (the engine's --max-context; max_blocks = capacity / 4 + 2, and without an
// active-block count the dispatch follows it), with consecutive queries at the context's end so that the tail block
// holds 0 to 3 cells.  Six score sets per case: continuous, 64 levels (many ties at the threshold), all equal with the
// tail block scored as any other (the rule's ties go to the lowest index), all equal below the tail block, rising
// with the block index (the best blocks are the context's last: every merge of the partitioned select keeps its last
// list) and one 4096-block partition above the others (its blocks are the selection).  The dispatch is called as a
// decode window calls it (no block count) and as the prompt path does (with the call's largest block count); the
// prompt path's call also runs the partitioned select, with the scratch of the whole call and with the scratch of
// three queries (the call in slices), on every set that scores the tail block as the scorers do (far above the
// others: the partitioned select keeps it without reading its score).  The kernels are also timed.
//
// Usage: qsa_topk_parity --selftest
//        qsa_topk_parity CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] [COUNT=1]   (COUNT=0: no block count)
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

// Independent CPU selection: rank blocks by score, prefer the lower ID on ties, then emit cells in index order.
std::vector<int32_t> cpu_cells(const float* scores, const int32_t* step, int64_t block_size) {
    const int32_t n_cells = step[k::kStepNKv], width = step[k::kStepWidth];
    const int32_t n_blocks = (int32_t) ((n_cells + block_size - 1) / block_size);
    std::vector<int32_t> blocks((size_t) n_blocks);
    for (int32_t i = 0; i < n_blocks; ++i) blocks[(size_t) i] = i;
    if (n_cells > width) {
        std::sort(blocks.begin(), blocks.end(), [&](int32_t a, int32_t b) {
            if (scores[a] == scores[b]) return a < b;
            return scores[a] > scores[b];
        });
    }
    std::vector<int32_t> selected;
    selected.reserve((size_t) width);
    for (const int32_t block : blocks) {
        const int64_t first = block * block_size;
        for (int64_t at = first; at < std::min<int64_t>(n_cells, first + block_size) && selected.size() < (size_t) width; ++at)
            selected.push_back((int32_t) at);
        if (selected.size() == (size_t) width) break;
    }
    std::sort(selected.begin(), selected.end());
    return selected;
}

bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted, bool require_cluster = false) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    std::mt19937 rng((uint32_t) (ctx * 31 + capacity));
    std::normal_distribution<float> nd(0.f, 1.f);
    constexpr int kSets = 6;
    const char* const set_names[kSets] = {"continuous", "64 levels", "equal scores", "equal below the tail", "rising",
                                          "one partition"};
    const bool tail_raised[kSets] = {true, true, false, true, true, true};
    std::vector<float> sets[kSets];
    for (auto& v : sets) v.resize((size_t) (nq * max_blocks));
    std::vector<float>&scores = sets[0], &tied = sets[1], &equal = sets[2], &level = sets[3], &rising = sets[4], &one = sets[5];
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) row[b] = nd(rng);
        // the tail block as the scorers leave it: far above the others when it holds cells
        const bool tail = st[k::kStepNKv] % s.idx_block != 0;
        if (tail) row[st[k::kStepNBid]] += 1e9f;
        const int64_t mid = st[k::kStepNBid] / 2 / 4096 * 4096;   // the first block of the partition the last set raises
        for (int64_t b = 0; b < max_blocks; ++b) {
            const size_t at = (size_t) (i * max_blocks + b);
            const bool is_tail = tail && b == st[k::kStepNBid];
            tied[at] = is_tail ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;   // ~64 levels
            equal[at] = 0.25f;
            level[at] = is_tail ? row[b] : 0.25f;
            rising[at] = is_tail ? row[b] : (float) b * 0.5f - 1000.0f;
            one[at] = is_tail ? row[b] : row[b] + (b >= mid && b < mid + 4096 ? 100.0f : 0.0f);
        }
    }
    const int64_t active = counted ? steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1 : -1;
    // the partitioned select's candidates: the whole call's, and three queries' (the call in slices)
    const uint64_t part_bytes = counted ? k::qsa_block_topk_part_scratch_bytes(nq, active) : 0;
    const uint64_t part_slice = counted ? k::qsa_block_topk_part_scratch_bytes(3, active) : 0;
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr, *ids_part = nullptr;
    float* d_scores = nullptr;
    void* d_part = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc");
    ck(cudaMalloc(&ids_ref, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_part, (size_t) (nq * cap) * 4), "malloc");
    if (part_bytes > 0) ck(cudaMalloc(&d_part, part_bytes), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    std::vector<int32_t> a((size_t) (nq * cap)), b(a.size()), c(a.size());
    const auto free_buffers = [&] {
        cudaFree(d_steps);
        cudaFree(d_scores);
        cudaFree(ids_ref);
        cudaFree(ids_new);
        cudaFree(ids_part);
        cudaFree(d_part);
    };
    // the queries of `got` whose cells are the reference's, -1 when one of the three checked on the CPU is not the
    // CPU's selection
    auto matches = [&](const std::vector<float>& sc, const std::vector<int32_t>& got, const char* what) -> int64_t {
        int64_t n = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int32_t* step = steps.data() + i * k::kStepCount;
            const int64_t w = step[k::kStepWidth];
            n += std::equal(a.begin() + i * cap, a.begin() + i * cap + w, got.begin() + i * cap);
            if (i == 0 || i == nq / 2 || i == nq - 1) {
                const auto expected = cpu_cells(sc.data() + i * max_blocks, step, s.idx_block);
                if (expected.size() != (size_t) w || !std::equal(expected.begin(), expected.end(), got.begin() + i * cap)) {
                    std::fprintf(stderr, "CPU Top-k mismatch (%s): context %lld, query %lld\n", what, (long long) ctx,
                                 (long long) i);
                    return -1;
                }
            }
        }
        return n;
    };
    // per set: the queries the dispatched kernel and the partitioned select return as the reference does
    int64_t same_new[kSets], same_part[kSets];
    bool failed = false;
    for (int set = kSets - 1; set >= 0 && !failed; --set) {   // the continuous set last: it stays in d_scores for the timing
        const std::vector<float>& sc = sets[set];
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload");
        ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset");
        ck(cudaMemset(ids_new, 0xff, a.size() * 4), "memset");
        k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
        if (require_cluster) {
            if (!k::qsa_block_topk_cluster(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr)) {
                std::fprintf(stderr, "cluster refused the requested score capacity\n");
                failed = true;
                break;
            }
        } else {
            k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
        }
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
        same_new[set] = matches(sc, b, "dispatched");
        same_part[set] = nq;
        if (counted && tail_raised[set]) {
            // the whole call, then slices of three queries; both must be the reference's cells
            for (const uint64_t bytes : {part_bytes, part_slice}) {
                ck(cudaMemset(ids_part, 0xff, a.size() * 4), "memset");
                if (!k::qsa_block_topk_part(d_scores, d_steps, nq, max_blocks, cap, s, ids_part, d_part, bytes, nullptr, active)) {
                    std::fprintf(stderr, "the partitioned select refused context %lld\n", (long long) ctx);
                    failed = true;
                    break;
                }
                ck(cudaDeviceSynchronize(), "sync");
                ck(cudaMemcpy(c.data(), ids_part, c.size() * 4, cudaMemcpyDeviceToHost), "down");
                same_part[set] = std::min(same_part[set], matches(sc, c, "partitioned"));
            }
            // a scratch short of one query's candidates is refused, and nothing is launched
            if (!failed && part_bytes > 0 &&
                k::qsa_block_topk_part(d_scores, d_steps, nq, max_blocks, cap, s, ids_part, d_part, part_bytes / (uint64_t) nq - 8,
                                       nullptr, active)) {
                std::fprintf(stderr, "the partitioned select took a scratch short of one query: context %lld\n", (long long) ctx);
                failed = true;
            }
        }
        if (failed || same_new[set] < 0 || same_part[set] < 0) {
            failed = true;
            break;
        }
        // one query of the call alone: the same cells at any batch width and position
        const int64_t middle = nq / 2;
        const int32_t* middle_step = steps.data() + middle * k::kStepCount;
        const int64_t width = middle_step[k::kStepWidth];
        const int64_t one_active = counted ? middle_step[k::kStepNBid] + 1 : -1;
        k::qsa_block_topk(d_scores + middle * max_blocks, d_steps + middle * k::kStepCount,
                          1, max_blocks, cap, s, ids_new, nullptr, one_active);
        std::vector<int32_t> single((size_t) width);
        ck(cudaMemcpy(single.data(), ids_new, single.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "download single");
        bool alone = std::equal(single.begin(), single.end(), b.begin() + middle * cap);
        if (counted && tail_raised[set]) {
            alone = alone && k::qsa_block_topk_part(d_scores + middle * max_blocks, d_steps + middle * k::kStepCount, 1, max_blocks,
                                                    cap, s, ids_part, d_part, part_bytes, nullptr, one_active);
            ck(cudaMemcpy(single.data(), ids_part, single.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "download single");
            alone = alone && std::equal(single.begin(), single.end(), b.begin() + middle * cap);
        }
        if (!alone) {
            std::fprintf(stderr, "Top-k changed with batch width or position: context %lld\n", (long long) ctx);
            failed = true;
        }
    }
    if (failed) {
        free_buffers();
        return false;
    }
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto timed = [&](auto f) {
        ck(cudaEventRecord(e0), "record");
        for (int r = 0; r < reps; ++r) f();
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / (float) reps;
    };
    const float t_ref = timed([&] { k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr); });
    const float t_new = timed([&] { k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active); });
    const float t_part = counted ? timed([&] {
        k::qsa_block_topk_part(d_scores, d_steps, nq, max_blocks, cap, s, ids_part, d_part, part_bytes, nullptr, active);
    }) : 0.0f;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    free_buffers();
    bool ok = true;
    std::string sets_line;
    for (int set = 0; set < kSets; ++set) {
        ok = ok && same_new[set] == nq && same_part[set] == nq;
        sets_line += std::string(set ? ", " : "") + set_names[set] + " " + std::to_string(same_new[set]);
        if (counted && tail_raised[set]) sets_line += "+" + std::to_string(same_part[set]);
        sets_line += "/" + std::to_string(nq);
    }
    std::printf("%s context %lld under a capacity of %lld (%lld blocks), %lld queries %s: reference %.3f ms, "
                "dispatched %.3f ms (%.1fx)", ok ? "PASS" : "FAIL", (long long) ctx, (long long) capacity,
                (long long) max_blocks, (long long) nq, counted ? "with their block count" : "without a block count",
                t_ref, t_new, t_ref / t_new);
    if (counted) std::printf(", partitioned %.3f ms (%.1fx)", t_part, t_ref / t_part);
    std::printf("; identical ids (dispatched%s): %s\n", counted ? "+partitioned" : "", sets_line.c_str());
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--cluster-512k") == 0) {
        bool ok = true;
        for (const int64_t context : {9000, 262144, 524288}) {
            ok = run_case(context, 8, 24, 524288, false, true) && ok;
        }
        return ok ? 0 : 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        // {context, capacity}: both sides of the register kernel's reach (33,792 blocks = 135,168 cells), short
        // contexts under a long capacity (fewer blocks than the kernel's threads; a prompt batch below the dispatch's
        // 4,608 blocks), and the long contexts themselves.  For the partitioned select: one partition, both sides of
        // 16 partitions (262,144 cells: past it a level of merges), a last partition of fewer blocks than it keeps
        // (262,160 and 327,720 cells), and both sides of 256 partitions (4,194,304 cells: two levels of merges)
        const int64_t cases[][2] = {{9000, 9000},     {135160, 135160}, {135176, 135176},   {2100, 262144},
                                    {9000, 262144},   {32768, 262144},  {262100, 262144},   {262144, 262144},
                                    {262160, 524288}, {300001, 524288}, {327720, 1048576},  {524288, 524288},
                                    {9000, 1048576},  {800003, 1048576}, {1048576, 1048576}};
        bool ok = true;
        for (const auto& c : cases) {
            ok = run_case(c[0], 8, 3, c[1], false) && ok;     // a decode window's call
            ok = run_case(c[0], 64, 3, c[1], true) && ok;     // the prompt path's
        }
        for (const int64_t deep : {4194000, 4194400, 4300003}) ok = run_case(deep, 12, 3, 4300004, true) && ok;
        std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: qsa_topk_parity --selftest | CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] "
                             "[COUNT=1]\n");
        return 2;
    }
    const int64_t ctx = std::atoll(argv[1]);
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : ctx;
    if (ctx < nq || nq <= 0 || reps <= 0 || capacity < ctx) {
        std::fprintf(stderr, "qsa_topk_parity: CONTEXT >= QUERIES > 0, REPS > 0, CAPACITY >= CONTEXT\n");
        return 2;
    }
    return run_case(ctx, nq, reps, capacity, argc <= 5 || std::atoi(argv[5]) != 0) ? 0 : 1;
}
