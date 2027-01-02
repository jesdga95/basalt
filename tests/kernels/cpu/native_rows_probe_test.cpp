// tests/kernels/cpu/native_rows_probe_test.cpp - --diag-cpu-dispatch counts the native rows by operation, formats and
// token count, and the part of a call the ggml dots ran.
#include "iq_avx2_test.hpp"

#include "basalt/core/diag.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace basalt::kernels::cpu;
using namespace iq_avx2_test;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

const NativeRowsCount* find(const std::vector<NativeRowsCount>& v, int op, int gu, int up, int nt) {
    for (const NativeRowsCount& c : v)
        if (c.op == op && c.gu_type == gu && c.up_type == up && c.nt == nt) return &c;
    return nullptr;
}

}  // namespace

int main() {
    basalt::core::diagnostics().cpu_dispatch = true;
    constexpr int kCols = 5120, kRows = 2304;
    NativeFmt gf;
    std::string err;
    if (!native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, kCols, kRows, gf, err, 10.f)) {
        std::printf("SKIP: native_fmt: %s\n", err.c_str());
        return 77;
    }
    std::vector<uint8_t> blob(gf.bytes);
    fill(blob, GGML_TYPE_IQ3_XXS, 4242, 0);
    std::mt19937_64 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(kCols), h(kRows);
    for (float& v : x) v = nd(rng);
    for (float& v : h) v = nd(rng);
    std::vector<uint8_t> act(gf.act_bytes), hq(gf.h_bytes);
    native_quant_act(gf, x.data(), act.data());
    native_quant_h(gf, h.data(), hq.data());
    const void* acts[2] = {act.data(), act.data()};
    const void* hqs[2] = {hq.data(), hq.data()};
    std::vector<float> o1(kRows), o2(kRows), d1(kCols), d2(kCols);
    float* outs[2] = {o1.data(), o2.data()};
    float* douts[2] = {d1.data(), d2.data()};
    const uint64_t gu_bytes = (uint64_t) kRows * (gf.gu_row + gf.up_row);
    const uint64_t d_bytes = (uint64_t) kCols * gf.d_row;

    (void) native_rows_counts();   // start clean

    native_gu_rows(gf, blob.data(), acts, 1, outs, 0, kRows);
    native_gu_rows(gf, blob.data(), acts, 1, outs, 0, kRows);
    native_gu_rows(gf, blob.data(), acts, 2, outs, 0, kRows);
    native_down_rows(gf, blob.data(), hqs, 1, douts, 0, kCols);
    const std::vector<NativeRowsCount> v = native_rows_counts();

    const NativeRowsCount* gu1 = find(v, 0, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 1);
    check(gu1 != nullptr, "two one-token gate/up calls are counted in the one-token bucket");
    if (gu1) {
        check(gu1->calls == 2 && gu1->rows == 2 * (uint64_t) kRows, "calls and rows accumulate");
        check(gu1->bytes == 2 * gu_bytes, "the bytes are the gate and up rows");
        check(gu1->ns > 0, "the time is counted");
        check(gu1->ggml_bytes == 0 || gu1->ggml_bytes == 2 * gu_bytes,
              "a uniform layer's rows all take ggml's dot or none do");
    }
    const NativeRowsCount* gu2 = find(v, 0, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 2);
    check(gu2 != nullptr && gu2->calls == 1 && gu2->rows == (uint64_t) kRows, "a two-token call is in the 2+ bucket");
    const NativeRowsCount* dn = find(v, 1, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 1);
    check(dn != nullptr && dn->calls == 1 && dn->bytes == d_bytes, "down rows are counted under the down operation");
    check(v.size() == 3, "one entry per operation, formats and token bucket");
    check(native_rows_counts().empty(), "a report clears the counts");

    basalt::core::diagnostics().cpu_dispatch = false;
    native_gu_rows(gf, blob.data(), acts, 1, outs, 0, kRows);
    check(native_rows_counts().empty(), "nothing is counted with the flag off");

    std::printf("native_rows_probe_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
