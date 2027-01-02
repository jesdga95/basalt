// tests/models/deepseek41/cpu_rows_perexpert_fmt_test.cpp - a mixed-rate CPU expert batch over CpuRows::add's
// fmt_override: each job carries its expert's own NativeFmt (ExpertJobMulti::fmt) and the pool decodes every expert
// with its own format; the pre-fix state (null fmt, layer default) decodes the other rate wrong.
//
// CPU-only at runtime: no cuda* call, no device, no pack. Two EXL3 mul1 rates (164 at 2.0 bpw, 165 at 2.5 bpw) over
// synthetic trellis blobs at 256 x 256; the batch format is fmtA and expert B's job overrides it with fmtB.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "models/deepseek41/prompt_host.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
using namespace basalt::models::deepseek41;

namespace {

// Trellis bytes: the codebook's masks fix the exponent of every decoded weight, so any bytes decode to finite fp16.
// The last exl3_vec_bytes(n, ff) bytes are the six fp16 scale vectors; here positive finite values.
std::vector<uint8_t> make_blob(const cpu::NativeFmt& f, uint32_t seed) {
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (uint8_t& b : blob) b = (uint8_t) byte_d(rng);
    static constexpr uint16_t kScales[] = {0x3400, 0x3800, 0x3C00, 0x4000, 0x4400};   // fp16 0.25 .. 4.0
    const size_t vec = cpu::exl3_vec_bytes(f.n_embd, f.n_ff);
    const size_t base = f.bytes - vec;
    for (size_t i = 0; i < vec / 2; ++i) {
        const uint16_t s = kScales[i % (sizeof(kScales) / sizeof(kScales[0]))];
        std::memcpy(blob.data() + base + 2 * i, &s, sizeof s);
    }
    return blob;
}

}  // namespace

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    constexpr int n = 256, ff = 256;
    constexpr float kLimit = 10.0f;
    constexpr int kRows = 6;   // pairs (and distinct tokens) per expert
    constexpr int kTok = 64;   // slots vector cover
    constexpr int kCap = 64;   // host capacity in distinct inputs and output pairs
    // EXL3 mul1 rates 164 (k2 = 4) and 165 (k2 = 5): distinct gu_type and matrix bytes.
    cpu::NativeFmt fmtA, fmtB;
    std::string err;
    const bool okA = cpu::native_fmt(cpu::kExl3TypeBase + 4, cpu::kExl3TypeBase + 4, n, ff, fmtA, err, kLimit);
    const bool okB = okA && cpu::native_fmt(cpu::kExl3TypeBase + 5, cpu::kExl3TypeBase + 5, n, ff, fmtB, err, kLimit);
    check(okA && okB, "EXL3 mul1 formats 164/165 built at 256 x 256");
    if (!okA || !okB) {
        std::printf("FAILED\n");
        return 1;
    }
    check(fmtA.gu_type == cpu::kExl3TypeBase + 4 && fmtB.gu_type == cpu::kExl3TypeBase + 5 &&
              fmtA.gu_type != fmtB.gu_type && fmtA.bytes != fmtB.bytes,
          "the two formats differ in gu_type and blob bytes");
    const std::vector<uint8_t> blobA = make_blob(fmtA, 20261231u), blobB = make_blob(fmtB, 20261232u);

    Geometry g;
    g.n_used = kRows;   // 6 slots per token
    g.n_embd = n;

    // A PromptHost without open(): act is allocated here, hrows is a plain host vector and is nulled before the
    // destructor runs (its destructor calls cudaFreeHost on hrows). No read_cpu_inputs (it calls cudaMemcpy).
    PromptHost host;
    host.share_rows = kCap;
    host.act_stride = (size_t) n * sizeof(float);   // EXL3 act rows are the tokens' floats
    check(host.act_stride % 64 == 0, "CPU activation stride is whole 64-byte units");
    host.act = (uint8_t*) basalt::platform::alloc_aligned((size_t) host.share_rows * host.act_stride, 64);
    check(host.act != nullptr, "CPU activation buffer");
    if (!host.act) {
        std::printf("FAILED\n");
        return 1;
    }
    std::vector<float> hrows((size_t) kCap * (size_t) n);
    for (size_t i = 0; i < hrows.size(); ++i) hrows[i] = (float) ((int) (i % 257) - 128) * 0.01f + 0.005f;
    host.hrows = hrows.data();

    // Expert A over tokens 0..5, expert B over tokens 8..13: disjoint token bands.
    std::vector<int32_t> pairsA, pairsB;
    for (int j = 0; j < kRows; ++j) {
        pairsA.push_back(j * g.n_used + (j % g.n_used));
        pairsB.push_back((8 + j) * g.n_used + (j % g.n_used));
    }
    const std::vector<int32_t> expected_tok = {0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13};

    {
        CpuRows plain;
        std::vector<int32_t> plain_slots((size_t) kTok, -1);
        plain.add(g, host, blobA.data(), {0}, plain_slots);
        check(plain.jobs.size() == 1 && plain.jobs[0].fmt == nullptr,
              "add without fmt_override leaves job.fmt null (batch format fallback)");
    }
    std::vector<int32_t> slots((size_t) kTok, -1);
    CpuRows rows;
    rows.add(g, host, blobA.data(), pairsA, slots, &fmtA);
    rows.add(g, host, blobB.data(), pairsB, slots, &fmtB);
    check(rows.jobs.size() == 2, "one CPU job per expert");
    check(rows.jobs.size() == 2 && rows.jobs[0].fmt == &fmtA && rows.jobs[1].fmt == &fmtB,
          "each job carries its expert's format override pointer");
    check(rows.pair.size() == 2 * (size_t) kRows && rows.act_tokens == expected_tok,
          "one output per pair and one input per distinct token in job order");
    if (rows.jobs.size() != 2) {
        host.hrows = nullptr;
        std::printf("FAILED\n");
        return 1;
    }

    // Inputs before run() overwrites hrows with the outputs.
    const std::vector<float> in_rows(hrows.begin(), hrows.begin() + (size_t) (2 * kRows) * (size_t) n);
    cpu::ExpertPool pool(2);
    rows.run(host, fmtA, pool, /*parallel_quant=*/false);

    // Independent reference: each expert alone, its own format (the job's own fmt), its own activation and output
    // storage. The pool is deterministic, so the outputs compare bitwise.
    std::vector<float> refOut((size_t) 2 * kRows * (size_t) n);
    std::vector<float> actRef((size_t) 2 * kRows * (size_t) n);
    for (int k = 0; k < 2; ++k) {
        const cpu::NativeFmt& fk = k == 0 ? fmtA : fmtB;
        const std::vector<uint8_t>& bk = k == 0 ? blobA : blobB;
        cpu::ExpertJobMulti job;
        job.blob = bk.data();
        job.fmt = &fk;
        job.nt = kRows;
        for (int t = 0; t < kRows; ++t) {
            const size_t r = (size_t) (k * kRows + t);
            cpu::native_quant_act(fk, in_rows.data() + r * (size_t) n, actRef.data() + r * (size_t) n);
            job.nact[t] = actRef.data() + r * (size_t) n;
            job.out[t] = refOut.data() + r * (size_t) n;
        }
        pool.run_split_multi_native(fk, &job, 1);
    }
    bool finite = true;
    for (float v : refOut) finite = finite && std::isfinite(v);
    check(finite, "reference outputs are finite");
    bool sameA = true, sameB = true;
    const float* got = host.hrows;
    for (int t = 0; t < kRows; ++t) {
        sameA = sameA && std::memcmp(got + (size_t) t * n, refOut.data() + (size_t) t * n, n * sizeof(float)) == 0;
        sameB = sameB && std::memcmp(got + (size_t) (kRows + t) * n, refOut.data() + (size_t) (kRows + t) * n,
                                     n * sizeof(float)) == 0;
    }
    check(sameA, "expert A (fmtA) output matches its reference bitwise through CpuRows::run");
    check(sameB, "expert B (fmtB per-job override) output matches its reference bitwise through CpuRows::run");

    // Negative control (the pre-fix state): the same two jobs built by hand with job.fmt == nullptr and run with the
    // layer default fmtA. Expert A must still match (the harness is sound); expert B must differ.
    std::vector<float> negOut((size_t) 2 * kRows * (size_t) n);
    std::vector<uint8_t> negAct((size_t) 2 * kRows * host.act_stride);
    for (int i = 0; i < 2 * kRows; ++i)
        cpu::native_quant_act(fmtA, in_rows.data() + (size_t) i * n, negAct.data() + (size_t) i * host.act_stride);
    cpu::ExpertJobMulti negJobs[2];
    for (int k = 0; k < 2; ++k) {
        cpu::ExpertJobMulti& j = negJobs[k];
        j.blob = k == 0 ? blobA.data() : blobB.data();
        j.fmt = nullptr;
        j.nt = kRows;
        for (int t = 0; t < kRows; ++t) {
            const size_t r = (size_t) (k * kRows + t);
            j.nact[t] = negAct.data() + r * host.act_stride;
            j.out[t] = negOut.data() + r * (size_t) n;
        }
    }
    pool.run_split_multi_native(fmtA, negJobs, 2);
    bool negA = true, negB_same = true;
    for (int t = 0; t < kRows; ++t) {
        negA = negA && std::memcmp(negOut.data() + (size_t) t * n, refOut.data() + (size_t) t * n,
                                   n * sizeof(float)) == 0;
        negB_same = negB_same && std::memcmp(negOut.data() + (size_t) (kRows + t) * n,
                                             refOut.data() + (size_t) (kRows + t) * n, n * sizeof(float)) == 0;
    }
    check(negA, "negative-control batch: expert A still matches (layer default fmtA is its format)");
    check(!negB_same, "negative-control batch: expert B decoded with the layer default fmtA differs (the bug)");

    host.hrows = nullptr;   // the destructor calls cudaFreeHost on hrows; act is freed by free_aligned
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}