// tests/models/qwen4exp/kernels/kv_ssd_tier_parity.cpp - the 3-tier KV parity test driver.
// Each case lives in its own translation unit; this file lists and runs them.
#include "kv_ssd_tier_parity.hpp"

int host_roundtrip(bool fp4);
int part_reads(bool fp4);
int deferred_evict_reads(bool fp4);
int targeted_drain(bool fp4);
int ring_budget_cap();
int store_short_read_rejected();
int ram_ref_bits(bool fp4);
int flush_growth(bool fp4);
int reset_vs_inflight_drain(bool fp4);
int rewind_partial_tail(bool fp4);
int failed_read_zeroes_staging(bool fp4);
int failed_read_then_success(bool fp4);
int rewind_clears_abort(bool fp4);
int shared_flush_int8_scales();
int ram_pool_concurrency(bool fp4, bool shared);
int run(bool fp4);

int main() {
    // Unbuffered stdout so a crash still shows which test was running (Windows pipes fully buffer by default).
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("No CUDA device; skipping.\n");
        return 77;
    }
    int rc = 0;
    std::printf("store_short_read_rejected...\n");
    if (store_short_read_rejected() != 0) rc = 1;
    for (const bool fp4 : {false, true}) {
        std::printf("--- %s ---\n", fp4 ? "nvfp4" : "int8");
        std::printf("host_roundtrip...\n"); if (host_roundtrip(fp4) != 0) rc = 1;
        std::printf("part_reads...\n");     if (part_reads(fp4) != 0) rc = 1;
        std::printf("deferred_evict_reads...\n"); if (deferred_evict_reads(fp4) != 0) rc = 1;
        std::printf("targeted_drain...\n");       if (targeted_drain(fp4) != 0) rc = 1;
        std::printf("ring_budget_cap...\n");      if (ring_budget_cap() != 0) rc = 1;
        std::printf("reset_vs_inflight_drain...\n"); if (reset_vs_inflight_drain(fp4) != 0) rc = 1;
        std::printf("rewind_partial_tail...\n"); if (rewind_partial_tail(fp4) != 0) rc = 1;
        std::printf("failed_read_zeroes_staging...\n"); if (failed_read_zeroes_staging(fp4) != 0) rc = 1;
        std::printf("failed_read_then_success...\n"); if (failed_read_then_success(fp4) != 0) rc = 1;
        std::printf("rewind_clears_abort...\n"); if (rewind_clears_abort(fp4) != 0) rc = 1;
        if (!fp4) {
            std::printf("shared_flush_int8_scales...\n");
            if (shared_flush_int8_scales() != 0) rc = 1;
        }
        std::printf("ram_pool_concurrency [private]...\n");
        if (ram_pool_concurrency(fp4, false) != 0) rc = 1;
        std::printf("ram_pool_concurrency [shared]...\n");
        if (ram_pool_concurrency(fp4, true) != 0) rc = 1;
        std::printf("flush_growth...\n");   if (flush_growth(fp4) != 0) rc = 1;
        std::printf("ram_ref_bits...\n");   if (ram_ref_bits(fp4) != 0) rc = 1;
        std::printf("run...\n");            if (run(fp4) != 0) rc = 1;
    }
    if (rc != 0) std::fprintf(stderr, "FAIL\n");
    return rc;
}
