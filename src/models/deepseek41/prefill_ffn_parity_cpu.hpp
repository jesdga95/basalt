// The DeepSeek prompt's CPU experts share inputs and return a row per routed pair.
#pragma once

#include "basalt/ggml/ggml.h"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <iterator>

namespace dstest {

inline void test_cpu_rows(Verdict& v, cudaStream_t st, int n, int ff, float limit, const uint8_t* blobs, size_t stride) {
    using namespace basalt::models::deepseek41;
    namespace cpu = basalt::kernels::cpu;
    constexpr int chunk = prefillp::kHomeChunk, cap = 384;
    const auto x = randn((size_t) chunk * n, 17);
    Dev<float> dx(x);
    PromptHost host;
    host.share_rows = cap;
    check(cudaHostAlloc(&host.hrows, ((size_t) cap * n + 1) * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped),
          "CPU rows");
    // Only the requested rows fit. Exercise the end of the source chunk and a non-monotonic order.
    for (int count : {0, 1, 191, cap - 1, cap}) {
        std::vector<int32_t> tokens((size_t) count);
        for (int i = 0; i < count; ++i) tokens[(size_t) i] = i == 0 ? chunk - 1 : (i - 1) * 37 % (chunk - 1);
        if (count == cap) std::reverse(tokens.begin(), tokens.end());
        std::fill_n(host.hrows, (size_t) count * n + 1, 123.0f);
        const bool ok = host.read_cpu_inputs(dx.p, n, tokens, st);
        v.expect(ok, "read CPU inputs");
        if (!ok) return;
        for (size_t i = 0; i < tokens.size(); ++i)
            v.expect(std::memcmp(host.hrows + i * n, x.data() + (size_t) tokens[i] * n, n * sizeof(float)) == 0,
                     "CPU input matches the requested token bitwise");
        v.expect(host.hrows[(size_t) count * n] == 123.0f, "CPU inputs stop after the requested rows");
    }
    v.expect(!host.read_cpu_inputs(dx.p, n, std::vector<int32_t>(cap + 1), st), "reject oversized CPU input list");

    cpu::NativeFmt fmt;
    std::string err;
    host.act = (uint8_t*) basalt::platform::alloc_aligned(cap * cpu::kNativeActBytes, 64);
    const bool ready = host.act && cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, n, ff, fmt, err, limit);
    v.expect(ready, "CPU expert format and activations");
    if (!ready) return;
    Geometry g;
    g.n_used = 6;
    g.n_embd = n;
    std::vector<int32_t> slots(chunk, -1);
    CpuRows rows;
    rows.add(g, host, blobs, {42}, slots);
    rows.add(g, host, blobs + stride, {43}, slots);
    rows.add(g, host, blobs + 2 * stride, {16, 44}, slots);
    rows.add(g, host, blobs + 3 * stride, {0, 6, 12, 18, 24, 30, 36, 45}, slots);
    v.expect(rows.act_tokens == std::vector<int32_t>{7, 2, 0, 1, 3, 4, 5, 6}, "one input per distinct token in job order");
    v.expect(rows.pair == std::vector<int32_t>{42, 43, 16, 44, 0, 6, 12, 18, 24, 30, 36, 45}, "one output per pair");
    const bool ok = host.read_cpu_inputs(dx.p, n, rows.act_tokens, st);
    v.expect(ok, "stage shared CPU inputs");
    if (!ok) return;
    cpu::ExpertPool pool(2);
    rows.run(host, fmt, pool);

    // The reference gives every job row its own activation and uses separate output storage.
    constexpr int inputs[] = {7, 7, 2, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<cpu::ExpertJobMulti> jobs(4);
    std::vector<uint8_t> act(std::size(inputs) * cpu::kNativeActBytes);
    std::vector<float> ref(std::size(inputs) * n);
    for (size_t i = 0; i < std::size(inputs); ++i) {
        auto* a = act.data() + i * cpu::kNativeActBytes;
        cpu::native_quant_act(fmt, x.data() + (size_t) inputs[i] * n, a);
        const size_t expert = i < 2 ? i : i < 4 ? 2 : 3;
        auto& job = jobs[expert];
        job.blob = blobs + expert * stride;
        job.nact[job.nt] = a;
        job.out[job.nt] = ref.data() + i * n;
        ++job.nt;
    }
    pool.run_split_multi_native(fmt, jobs.data(), (int) jobs.size());
    v.expect(std::memcmp(host.hrows, ref.data(), ref.size() * sizeof(float)) == 0, "CPU jobs share inputs bitwise");

    // One expert spans full batches and a tail. Another shares the last token across that boundary.
    constexpr int count = 129;
    std::vector<int32_t> pairs;
    for (int t = 0; t < count; ++t) pairs.push_back((chunk - 1 - t) * g.n_used);
    std::fill(slots.begin(), slots.end(), -1);
    CpuRows wide;
    wide.add(g, host, blobs, pairs, slots);
    wide.add(g, host, blobs + stride, {pairs.back() + 1}, slots);
    const size_t batches = (count + cpu::MAXT - 1) / cpu::MAXT;
    const bool shape = wide.jobs.size() == batches + 1 && wide.act_tokens.size() == count &&
                       wide.pair.size() == count + 1 && wide.jobs[batches - 1].nt == 1 &&
                       wide.jobs.back().nact[0] == wide.jobs[batches - 1].nact[0];
    v.expect(shape, "multi-batch CPU expert shares its tail input");
    if (!shape) return;
    const bool loaded = host.read_cpu_inputs(dx.p, n, wide.act_tokens, st);
    v.expect(loaded, "stage compact multi-batch CPU inputs");
    if (!loaded) return;
    wide.run(host, fmt, pool, /*parallel_quant=*/true);
    for (int i = 0; i < count; ++i) {
        cpu::native_quant_act(fmt, x.data() + (size_t) (chunk - 1 - i) * n, act.data());
        v.expect(std::memcmp(act.data(), host.act + (size_t) i * cpu::kNativeActBytes, fmt.act_bytes) == 0,
                 "parallel CPU input matches serial quantization");
    }
    // Recompute the two outputs for the shared tail using independent jobs and buffers.
    jobs.assign(2, {});
    for (int i = 0; i < 2; ++i) {
        auto& job = jobs[(size_t) i];
        job.blob = blobs + (size_t) i * stride;
        job.nt = 1;
        job.nact[0] = act.data();
        job.out[0] = ref.data() + (size_t) i * n;
    }
    pool.run_split_multi_native(fmt, jobs.data(), 2);
    v.expect(std::memcmp(host.hrows + (size_t) (count - 1) * n, ref.data(), 2 * n * sizeof(float)) == 0,
             "multi-batch CPU outputs retain pair order");
}

}  // namespace dstest
