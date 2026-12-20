// ExpertCache::seg_start_below: the boundary a keep at `pos` would stop at - the largest mapped segment start
// below `pos`, or -1 when there is none.  kv_fit's retry uses it to shrink once more to a boundary `shrink`
// selects exactly, so this test pins the same `off[i] < pos` rule against shrink and slots_after_shrink,
// including the keep-past-the-last-start case the retry exists for, and that the segments the open maps are
// ExpertCache::segments' (the ones --gpu-plan cuts along).  Needs a CUDA device with virtual memory
// management (exits 77 without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    constexpr int64_t kBlob = 1 << 20, kSlots = 96, kSeg = 8ll << 20;
    // 96 x 1 MiB slots in 8 MiB segments: 12 segments, starts at 0, 8 MiB, ..., 88 MiB; all mapped by open
    basalt::core::ExpertCache c;
    c.set_segment_bytes(kSeg);
    std::string err;
    if (!c.open(kSlots, 4, 64, kBlob, err)) {
        if (err.find("virtual memory management") != std::string::npos) {
            std::printf("%s: skipped\n", err.c_str());
            return 77;
        }
        return fail("open", err);
    }
    if (!c.segmented() || c.mapped_bytes() != kSlots * kBlob) return fail("open sizes");
    const int64_t mapped = c.mapped_bytes();   // 96 MiB
    const basalt::core::ExpertCache::Segments sg =
        basalt::core::ExpertCache::segments((uint64_t) (kSlots * kBlob), kSeg, 0, basalt::core::vmm::granularity());
    for (int64_t pos = 1; pos <= mapped + kSeg; pos += 499 * 1024)
        if (c.seg_start_below(pos) != sg.start_below(pos, (int64_t) sg.off.size())) return fail("the open's segments are segments()'");

    // no candidates: pos at or below zero, and an unsegmented cache
    if (c.seg_start_below(0) != -1 || c.seg_start_below(-1) != -1) return fail("pos <= 0");
    basalt::core::ExpertCache d;
    std::string derr;
    if (!d.open(8, 2, 4, kBlob, derr) || d.segmented()) return fail("unsegmented open", derr);
    if (d.seg_start_below(mapped) != -1 || d.seg_start_below(1) != -1) return fail("unsegmented");

    // the rule: the largest mapped start strictly below pos
    if (c.seg_start_below(1) != 0) return fail("first segment");
    if (c.seg_start_below(kSeg) != 0) return fail("start is not below itself");
    if (c.seg_start_below(kSeg + 1) != kSeg) return fail("just past a start");
    if (c.seg_start_below(mapped) != mapped - kSeg) return fail("the last mapped segment's own start");
    if (c.seg_start_below(mapped + 1) != mapped - kSeg) return fail("past the mapped end");
    if (c.seg_start_below(1ll << 40) != mapped - kSeg) return fail("far past the mapped end");
    for (int64_t pos = 1; pos <= mapped + (4ll << 20); pos += 997) {   // the result is always a start below pos
        const int64_t got = c.seg_start_below(pos);
        if (got >= pos || (got % kSeg) != 0) return fail("seg_start_below invariant");
    }

    // the kv_fit retry case: a keep just past the last mapped segment's start unmaps nothing ...
    if (!c.shrink(mapped - 7, err)) return fail("shrink past the last start", err);
    if (c.mapped_bytes() != mapped) return fail("shrink past the last start kept too much");
    // ... so the retry shrinks to the nearest segment start below the mapped end, which shrink unmaps exactly
    const int64_t cand = c.seg_start_below(c.mapped_bytes());
    if (cand != mapped - kSeg) return fail("the retry candidate");
    if (c.slots_after_shrink(cand) != cand / kBlob) return fail("slots_after_shrink at the candidate");
    if (!c.shrink(cand, err)) return fail("the retry shrink", err);
    if (c.mapped_bytes() != cand) return fail("the retry shrink boundary");
    if (c.slots() != cand / kBlob) return fail("the retry shrink slots");

    // after a shrink the candidate is the new mapped end's own start, still below the old keep
    if (c.seg_start_below(c.mapped_bytes()) != cand - kSeg) return fail("the candidate after the shrink");
    c.close();
    std::puts("expert cache seg_start_below: the largest mapped start below pos, the kv_fit retry boundary");
    return 0;
}