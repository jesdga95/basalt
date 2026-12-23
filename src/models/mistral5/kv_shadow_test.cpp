// src/models/mistral5/kv_shadow_test.cpp - host (CPU-only) tests for Mistral 5 BF16 shadow KV sizing,
// tail ring rewind/advance invariants, and --kv-sink / --kv-tail CLI validation.
#include "basalt/program/options.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include <cstdio>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

using namespace basalt::models::mistral5;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// Mirrors Session::shadow_rewind / Session::shadow_advance to test every ring-validity transition on host.
struct RingTracker {
    int32_t tail_cap = 0;
    int64_t hi = 0;
    int64_t valid_from = 0;

    void rewind(int64_t pos0) {
        if (tail_cap <= 0) return;
        if (pos0 <= 0) {
            hi = 0;
            valid_from = 0;
        } else if (pos0 < hi) {
            if (pos0 < valid_from) valid_from = pos0;
            hi = pos0;
        }
    }
    void advance(int64_t end_pos) {
        if (tail_cap <= 0) return;
        hi = end_pos;
        const int64_t floor = end_pos - tail_cap;
        if (floor > valid_from) valid_from = floor;
    }
};
}  // namespace

int main() {
    // 1. Power-of-two tail capacity >= tail_n + kSoloRows (32).
    CHECK(shadow_tail_cap(0) == 0);
    CHECK(shadow_tail_cap(-1) == 0);
    CHECK(shadow_tail_cap(1) == 64);
    CHECK(shadow_tail_cap(32) == 64);
    CHECK(shadow_tail_cap(33) == 128);
    CHECK(shadow_tail_cap(64) == 128);
    CHECK(shadow_tail_cap(512) == 1024);
    CHECK(shadow_tail_cap(992) == 1024);
    CHECK(shadow_tail_cap(993) == 2048);
    CHECK(shadow_tail_cap(1024) == 2048);
    CHECK(shadow_tail_cap(2048) == 4096);
    for (int n : {1, 16, 32, 64, 128, 512, 992, 1024, 2048}) {
        const int32_t cap = shadow_tail_cap(n);
        CHECK((cap & (cap - 1)) == 0);
        CHECK(cap >= n + kSoloRows);
    }

    // 2. Shadow layer counts & slot bytes (Mistral 5 geometry: 8 target SDSA layers; MTP keeps native BF16 caches).
    Geometry g{};
    for (int i = 0; i < 8; ++i) g.blocks.push_back(Block{i, Kind::Sdsa, -1});
    CHECK(g.sdsa_layers() == 8);
    CHECK(shadow_layers(g, KvFmt::Fp8, false) == 8);
    CHECK(shadow_layers(g, KvFmt::Fp8, true) == 8);
    CHECK(shadow_layers(g, KvFmt::Int8, true) == 8);

    CHECK(shadow_slot_bytes(g, KvFmt::Fp8, true, 0, 0) == 0);
    CHECK(shadow_slot_bytes(g, KvFmt::Int8, true, 0, 0) == 0);
    // M=128, N=1024 => tail_cap=2048, 2176 rows * 1024 B = 2,228,224 B/layer.
    CHECK(shadow_slot_bytes(g, KvFmt::Fp8, true, 128, 1024) == 8ull * 2176ull * 1024ull);
    CHECK(shadow_slot_bytes(g, KvFmt::Fp8, true, 128, 0) == 8ull * 128ull * 1024ull);
    CHECK(shadow_slot_bytes(g, KvFmt::Int8, false, 0, 512) == 8ull * 1024ull * 1024ull);

    // 3. Zero-overhead default: slot_bytes and PromptPath::buffer_bytes unchanged when M=0, N=0.
    CHECK(slot_bytes(g, true, kSoloRows, KvFmt::Fp8, 0, 0) == slot_bytes(g, true, kSoloRows));
    CHECK(slot_bytes(g, true, kSoloRows, KvFmt::Fp8, 128, 1024) >
          slot_bytes(g, true, kSoloRows, KvFmt::Fp8, 0, 0) + 17ull * (1ull << 20));
    CHECK(PromptPath::buffer_bytes(g, 32768, 8192, true) - PromptPath::buffer_bytes(g, 32768, 8192, false) ==
          8192ull * kShadowRowBytes);

    // 4. Ring rewind/advance invariants across prefill wrap, speculative reject, partial rewind, deep rewind, reset.
    {
        RingTracker rt{shadow_tail_cap(512), 0, 0};   // tail_cap = 1024
        rt.advance(2048);
        CHECK(rt.hi == 2048 && rt.valid_from == 1024);
        rt.advance(4096);
        CHECK(rt.hi == 4096 && rt.valid_from == 3072);
        // Speculative verify window of 32 tokens [4096..4127], then reject back to 4097.
        rt.advance(4128);
        CHECK(rt.hi == 4128 && rt.valid_from == 3104);
        rt.rewind(4097);
        CHECK(rt.hi == 4097 && rt.valid_from == 3104);
        CHECK(4097 - rt.valid_from >= 512);   // entire tail window [3586..4097] still intact!
        // Partial rewind inside valid suffix: valid_from preserved.
        rt.rewind(3500);
        CHECK(rt.hi == 3500 && rt.valid_from == 3104);
        // Deep rewind before valid_from: old suffix invalidated so no stale ring slots are read.
        rt.rewind(2500);
        CHECK(rt.hi == 2500 && rt.valid_from == 2500);
        rt.advance(2501);
        CHECK(rt.hi == 2501 && rt.valid_from == 2500);
        // Full reset.
        rt.rewind(0);
        CHECK(rt.hi == 0 && rt.valid_from == 0);
    }

    // 5. CLI finish_flags validation: accept One/Peer, reject Tensor and > 1<<20.
    {
        auto ad = make_adapter();
        basalt::program::CommonOptions o;
        o.kv = "fp8";
        o.kv_sink = 128;
        o.kv_tail = 1024;
        o.gpus.mode = basalt::program::GpuMode::One;
        CHECK(!ad->finish_flags(o).has_value());
        o.gpus.mode = basalt::program::GpuMode::Peer;
        CHECK(!ad->finish_flags(o).has_value());
        o.gpus.mode = basalt::program::GpuMode::Tensor;
        CHECK(ad->finish_flags(o).value_or(0) == 2);
        // Tensor mode with shadow off (0, 0) remains valid.
        o.kv_sink = 0;
        o.kv_tail = 0;
        CHECK(!ad->finish_flags(o).has_value());
        // Oversized values rejected.
        o.gpus.mode = basalt::program::GpuMode::One;
        o.kv_tail = (1 << 20) + 1;
        CHECK(ad->finish_flags(o).value_or(0) == 2);
    }

    if (g_fail > 0) {
        std::printf("mistral5_kv_shadow_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("mistral5_kv_shadow_test: all passed\n");
    return 0;
}
