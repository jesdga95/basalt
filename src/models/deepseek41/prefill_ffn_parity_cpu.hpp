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

// The STQ CPU-share path over EXL3 mul1 blobs at the real geometry: CpuRows (add + read_cpu_inputs + run on the CPU
// pool) against the GPU STQ routed path's rows over the same blobs - fused exl3_expert_grouped at <= kStqFusedRows,
// FP16 dequant + clamped-SwiGLU cuBLAS GEMMs above. The fused rate covers 2 x 6-row experts; the GEMM rate covers 4
// x 40-row experts over 160 distinct tokens (>= 128, so run() takes the parallel quantize branch). Cross-path bars:
// fused <= 5e-3, GEMM <= 1e-2 (fp16-activation reference domain). Runs on the GPU in the :18033 bench window, not in QA.
inline void test_cpu_rows_exl3(Verdict& v, cudaStream_t st, int n, int ff, float limit) {
    using namespace basalt::models::deepseek41;
    namespace cpu = basalt::kernels::cpu;
    namespace kg = basalt::kernels;
    constexpr int tok = 256, kMaxExperts = 4;
    const int rates[2] = {cpu::kExl3TypeBase + 4, cpu::kExl3TypeBase + 5};   // 164, 165: EXL3 mul1 at 2.0 / 2.5 bpw
    const int rows_of[2] = {6, 40};   // 6 <= kStqFusedRows (fused reference); 40 > it (dequant + GEMM reference)
    const bool types_ok = cpu::exl3_supported(rates[0]) && cpu::exl3_supported(rates[1]);
    v.expect(types_ok, "EXL3 mul1 types 164/165 are supported");
    if (!types_ok) return;
    const size_t rows_cap = (size_t) rows_of[1];
    const std::vector<float> x = randn((size_t) tok * n, 23);
    Dev<float> dx(x);
    PromptHost host;
    host.share_rows = prefillp::kCpuShareRows;
    check(cudaHostAlloc(&host.hrows, ((size_t) host.share_rows * n + 1) * sizeof(float),
                        cudaHostAllocPortable | cudaHostAllocMapped),
          "EXL3 CPU rows");
    host.act_stride = (size_t) n * sizeof(float);
    v.expect(host.act_stride % 64 == 0, "EXL3 CPU activation stride is whole 64-byte units");
    host.act = (uint8_t*) basalt::platform::alloc_aligned((size_t) host.share_rows * host.act_stride, 64);
    v.expect(host.act != nullptr, "EXL3 CPU activation buffer");
    if (!host.act) return;
    Geometry g;
    g.n_used = 6;
    g.n_embd = n;

    cublasHandle_t blas = nullptr;
    v.expect(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "cublasCreate in the EXL3 CPU parity test");
    if (!blas) return;
    v.expect(cublasSetStream(blas, st) == CUBLAS_STATUS_SUCCESS, "cublasSetStream in the EXL3 CPU parity test");
    Dev<uint16_t> dq_gu((size_t) 2 * ff * n), dq_dn((size_t) n * ff), xq1(rows_cap * (size_t) n),
        xq2(rows_cap * (size_t) ff);
    Dev<float> gu(rows_cap * (size_t) 2 * ff);
    void* fused_scr = nullptr;
    check(cudaMalloc(&fused_scr, kg::exl3_expert_scratch_bytes(prefill_ffn_detail::kStqFusedRows, n, ff)),
          "EXL3 CPU parity fused scratch");
    const float one = 1.0f, zero = 0.0f;
    std::mt19937 rng(20261229);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.25f, 4.0f);
    cpu::ExpertPool pool(2);

    for (int ri = 0; ri < 2; ++ri) {
        const int gu_t = rates[ri], d_t = rates[ri], rows = rows_of[ri];
        const int kRate = ri == 1 ? kMaxExperts : 2;
        const kg::NativeExpertLayout L = kg::exl3_expert_layout(gu_t, d_t, n, ff);
        cpu::NativeFmt fmt;
        std::string err;
        const bool ready = cpu::native_fmt(gu_t, d_t, n, ff, fmt, err, limit);
        v.expect(ready, "EXL3 CPU expert format");
        if (!ready) return;
        // Trellis bytes: the codebook's masks fix the exponent of every decoded weight, so any bytes decode to finite
        // fp16 - random bytes are valid, deterministic weights. The last six fp16 vectors are the scales.
        std::vector<std::vector<uint8_t>> blobs((size_t) kRate, std::vector<uint8_t>(L.bytes));
        const size_t vec_bytes = cpu::exl3_vec_bytes(n, ff);
        for (auto& blob : blobs) {
            for (uint8_t& b : blob) b = (uint8_t) byte_d(rng);
            std::vector<__half> vec(vec_bytes / 2);
            for (__half& h : vec) h = __float2half(scale_d(rng));
            std::memcpy(blob.data() + (L.bytes - vec_bytes), vec.data(), vec.size() * sizeof(__half));
        }
        // Pair rows: the fused rate's two 6-row experts share a 12-token band; the GEMM rate's four 40-row experts
        // cover disjoint bands (tokens 0..159 = 160 distinct inputs >= 128 so CpuRows::run takes the parallel
        // quantize branch, quant_cpu_inputs `count >= 128`).
        std::vector<std::vector<int32_t>> pairs((size_t) kRate);
        for (int k = 0; k < kRate; ++k)
            for (int j = 0; j < rows; ++j) {
                const int token = ri == 1 ? (k * rows + j) : ((k * 37 + j * 13) % tok);
                pairs[(size_t) k].push_back(token * g.n_used + (j % g.n_used));
            }
        std::vector<int32_t> slots((size_t) tok, -1);
        CpuRows cpu_rows;
        for (int k = 0; k < kRate; ++k) cpu_rows.add(g, host, blobs[(size_t) k].data(), pairs[(size_t) k], slots);
        const bool loaded = host.read_cpu_inputs(dx.p, n, cpu_rows.act_tokens, st);
        v.expect(loaded, "EXL3 CPU inputs staged");
        if (!loaded) return;
        cpu_rows.run(host, fmt, pool, /*parallel_quant=*/true);
        if (ri == 1) v.expect(cpu_rows.act_tokens.size() >= 128,
                              "GEMM-rate EXL3 control covers >= 128 inputs (parallel quantize branch)");
        // Host-side positive control (after run(): host.act holds each distinct input's EXL3 row; host.hrows now holds
        // the pair outputs): read the staged input from x at act_tokens[i] and compare a serial native_quant_act to
        // host.act row i at act_stride.
        std::vector<uint8_t> tmp(fmt.act_bytes);
        for (size_t i = 0; i < cpu_rows.act_tokens.size(); ++i) {
            cpu::native_quant_act(fmt, x.data() + (size_t) cpu_rows.act_tokens[i] * (size_t) n, tmp.data());
            v.expect(std::memcmp(tmp.data(), host.act + i * host.act_stride, fmt.act_bytes) == 0,
                     "EXL3 CPU input matches serial quantization after run");
        }
        for (int k = 0; k < kRate; ++k) {
            const bool fused = rows <= prefill_ffn_detail::kStqFusedRows;
            const auto& pk = pairs[(size_t) k];
            std::vector<int32_t> tk(pk.size());
            for (size_t j = 0; j < pk.size(); ++j) tk[j] = pk[j] / g.n_used;
            std::vector<float> got((size_t) rows * (size_t) n);
            std::memcpy(got.data(), host.hrows + (size_t) k * (size_t) rows * (size_t) n, got.size() * sizeof(float));
            bool finite = true;
            for (float f : got) finite = finite && std::isfinite(f);
            uint8_t* blob_dev = nullptr;
            check(cudaMalloc((void**) &blob_dev, L.bytes), "EXL3 reference blob alloc");
            check(cudaMemcpy(blob_dev, blobs[(size_t) k].data(), L.bytes, cudaMemcpyHostToDevice),
                  "EXL3 reference blob upload");
            Dev<float> ref((size_t) rows * (size_t) n);
            Dev<int32_t> dtok(tk);
            if (fused) {
                std::vector<int32_t> ident(tk.size());
                for (size_t j = 0; j < ident.size(); ++j) ident[j] = (int32_t) j;
                Dev<int32_t> dident(ident);
                StqFusedPlan hp;
                hp.ptr = (unsigned long long) blob_dev;
                hp.start[0] = 0;
                hp.start[1] = rows;
                hp.ng = 1;
                Dev<StqFusedPlan> dplan(1);
                dplan.up({hp});
                kg::exl3_expert_grouped(L, &dplan.p->ptr, dplan.p->start, &dplan.p->ng, dident.p, dtok.p, 1, rows,
                                        dx.p, fused_scr, ref.p, st, 1, limit);
                check(cudaStreamSynchronize(st), "EXL3 reference fused sync");
            } else {
                kg::exl3_dequant_gu_f16(L, blob_dev, dq_gu.p, st);
                kg::exl3_dequant_down_f16(L, blob_dev, dq_dn.p, st);
                gather_f32_to_f16(dx.p, dtok.p, xq1.p, rows, n, st);
                v.expect(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, rows, n, &one, dq_gu.p, CUDA_R_16F, n,
                                      xq1.p, CUDA_R_16F, n, &zero, gu.p, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                         "EXL3 reference gate/up GEMM");
                swiglu_interleaved_clamped_f16(gu.p, xq2.p, rows, ff, limit, st);
                v.expect(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, ff, &one, dq_dn.p, CUDA_R_16F, ff,
                                      xq2.p, CUDA_R_16F, ff, &zero, ref.p, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                         "EXL3 reference down GEMM");
                check(cudaStreamSynchronize(st), "EXL3 reference GEMM sync");
            }
            const std::vector<float> refh = ref.down();
            check(cudaFree(blob_dev), "EXL3 reference blob free");
            const Err e = compare(got, refh);
            std::printf("EXL3 CPU rows (%s rate %d expert %d, %d rows): max_abs %.3g rms_rel %.3g\n",
                        fused ? "fused" : "GEMM", gu_t, k, rows, e.max_abs, e.rms_rel);
            v.expect(finite, "EXL3 CPU rows are finite");
            const double bar = fused ? 5e-3 : 1e-2;   // measured: fused 1.74-1.76e-3; fp16-activation GEMM 2.69-2.92e-3
            char what[192];
            std::snprintf(what, sizeof(what),
                          "EXL3 CPU rows match the GPU STQ %s reference (rate %d expert %d, %d rows, rms_rel <= %s)",
                          fused ? "fused" : "GEMM", gu_t, k, rows, fused ? "5e-3" : "1e-2");
            v.expect(e.rms_rel <= bar, what);
        }
    }
    cublasDestroy(blas);
    check(cudaFree(fused_scr), "EXL3 CPU parity fused scratch free");
}

}  // namespace dstest
