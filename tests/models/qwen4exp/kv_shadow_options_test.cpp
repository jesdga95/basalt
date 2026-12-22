// tests/models/qwen4exp/kv_shadow_options_test.cpp - CPU unit tests for --kv-sink / --kv-tail flags,
// sizing, KvArena zero-page-bytes idle accounting, and shadow rewind/invalidation tracking.
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/kv_shadow.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/adapter.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

basalt::core::ModelGeometry flash_geometry() {
    basalt::core::ModelGeometry g;
    g.n_layers = 48;
    g.qsa_interval = 4;
    g.n_embd = 2560;
    g.n_head = 24;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;
    g.n_expert = 512;
    g.n_expert_used = 10;
    return g;
}

basalt::core::ModelGeometry a3b_geometry() {
    basalt::core::ModelGeometry g = flash_geometry();
    g.n_layers = 40;
    g.n_embd = 2048;
    g.n_head = 16;
    return g;
}

}  // namespace

int main() {
    namespace k = basalt::kernels;
    namespace c = basalt::core;
    namespace q4 = basalt::models::qwen4exp;

    // 1. Power-of-two ring capacity (tail_len + 256 verify margin)
    check(k::kv_shadow_tail_cap(-5) == 0, "tail_cap(-5) == 0");
    check(k::kv_shadow_tail_cap(0) == 0, "tail_cap(0) == 0");
    check(k::kv_shadow_tail_cap(1) == 512, "tail_cap(1) == 512");
    check(k::kv_shadow_tail_cap(256) == 512, "tail_cap(256) == 512");
    check(k::kv_shadow_tail_cap(512) == 1024, "tail_cap(512) == 1024");
    check(k::kv_shadow_tail_cap(768) == 1024, "tail_cap(768) == 1024");
    check(k::kv_shadow_tail_cap(1024) == 2048, "tail_cap(1024) == 2048");
    check(k::kv_shadow_tail_cap(2048) == 4096, "tail_cap(2048) == 4096");

    // 2. Per-layer FP16 shadow byte sizing
    {
        k::QsaShapes s = k::qsa_real_shapes();
        s.n_head_kv = 2;
        s.head_dim = 256;
        check(k::kv_shadow_row_bytes(s) == 1024, "row_bytes == 1024");
        check(k::kv_shadow_layer_bytes(s, 0, 0) == 0, "layer_bytes(0,0) == 0");
        check(k::kv_shadow_layer_bytes(s, 64, 0) == 64ull * 2048ull, "sink-only layer_bytes(64,0)");
        check(k::kv_shadow_layer_bytes(s, 0, 512) == 1024ull * 2048ull, "tail-only layer_bytes(0,512)");
        check(k::kv_shadow_layer_bytes(s, 64, 512) == 1088ull * 2048ull, "layer_bytes(64,512) == 2.125 MiB");
        check(k::kv_shadow_layer_bytes(s, 64, 1024) == 2112ull * 2048ull, "layer_bytes(64,1024) == 4.125 MiB");
    }

    // 3. Host validity tracker (reset, advance, speculative rejection, deep rewind, invalidate)
    {
        k::QsaShadowTrack tr;
        k::kv_shadow_track_reset(tr, 64);
        check(tr.sink_valid == 64 && tr.valid_from == 0 && tr.tail_hi == 0, "track reset");

        k::kv_shadow_track_advance(tr, 1500);
        check(tr.tail_hi == 1500, "track advance 1500");

        // Speculative rejection of 5 tokens at ctx=1500 (tail_cap=1024 -> ring_floor=476; tail [984..1495) 100% intact)
        k::kv_shadow_track_rewind(tr, 1495, 64, 1024);
        check(tr.sink_valid == 64 && tr.valid_from == 476 && tr.tail_hi == 1495, "speculative rejection rewind");

        // Deep rewind past overwritten cells (pos=200 < valid_from=476 -> valid_from=200, sink stays 64)
        k::kv_shadow_track_rewind(tr, 200, 64, 1024);
        check(tr.sink_valid == 64 && tr.valid_from == 200 && tr.tail_hi == 200, "deep rewind clamps valid_from");

        // Legacy snapshot invalidate at pos=800 -> sink_valid=0, valid_from=800
        k::kv_shadow_track_invalidate(tr, 800);
        check(tr.sink_valid == 0 && tr.valid_from == 800 && tr.tail_hi == 800, "legacy snapshot invalidate");

        // Partial rewind after invalidate (0 < pos < M) must keep sink_valid == 0
        k::kv_shadow_track_rewind(tr, 20, 64, 1024);
        check(tr.sink_valid == 0 && tr.valid_from == 20 && tr.tail_hi == 20, "partial rewind keeps invalidated sink=0");

        // Full reset via rewind(0) restores sink_valid == M
        k::kv_shadow_track_rewind(tr, 0, 64, 1024);
        check(tr.sink_valid == 64 && tr.valid_from == 0 && tr.tail_hi == 0, "rewind(0) restores full sink");
    }

    // 4. KvArena::array_bytes with page_bytes == 0 (0 B idle slot, tail_bytes mapped on first live cell)
    {
        constexpr uint64_t kGran = 2ull << 20;
        const uint64_t sh_total = 12ull * 1088ull * 2048ull;   // 12 layers x 2.125 MiB = 25.5 MiB -> 26 MiB @ 2 MiB gran
        check(c::KvArena::array_bytes(0, sh_total, 8192, 4, 0, kGran, 0) == 0, "KvArena shadow idle == 0 B");
        check(c::KvArena::array_bytes(0, sh_total, 8192, 4, 0, kGran, 1) == (26ull << 20),
              "KvArena shadow mapped at cells=1 == 26 MiB");
        check(c::KvArena::array_bytes(0, sh_total, 8192, 4, 0, kGran, 32768) == (26ull << 20),
              "KvArena shadow stays constant at 32K ctx");
    }

    // 5. qsa_state_bytes & qsa_kv_floor_bytes accounting for Flash-Next (12 QSA) and A3B (10 QSA)
    for (const c::ModelGeometry& g : {flash_geometry(), a3b_geometry()}) {
        q4::active_shape_index_ref() = g.n_head == 16 ? q4::kA3bShape : q4::kFlashShape;
        constexpr uint64_t kGran = 2ull << 20;
        c::qsa_set_kv_int8(false);
        c::qsa_set_kv_fp4(true);
        c::qsa_set_kv_hybrid(false);
        c::qsa_set_kv_k8v5(false);
        c::qsa_set_kv_shadow(0, 0);
        const uint64_t st_base = c::qsa_state_bytes(g, 8192, false);
        const uint64_t fl_idle_base = c::qsa_kv_floor_bytes(g, 8192, g.n_qsa_layers(), false, kGran, 0);
        const uint64_t fl_live_base = c::qsa_kv_floor_bytes(g, 8192, g.n_qsa_layers(), false, kGran, 4096);

        c::qsa_set_kv_shadow(64, 512);
        const uint64_t st_sh = c::qsa_state_bytes(g, 8192, false);
        const uint64_t fl_idle_sh = c::qsa_kv_floor_bytes(g, 8192, g.n_qsa_layers(), false, kGran, 0);
        const uint64_t fl_live_sh = c::qsa_kv_floor_bytes(g, 8192, g.n_qsa_layers(), false, kGran, 4096);
        k::QsaShapes shs = k::qsa_real_shapes();
        shs.n_head = g.n_head;
        shs.n_head_kv = g.n_head_kv;
        shs.head_dim = g.head_dim;
        const uint64_t expect_layer = k::kv_shadow_layer_bytes(shs, 64, 512);
        const uint64_t expect_floor_delta = ((uint64_t) g.n_qsa_layers() * expect_layer + kGran - 1) / kGran * kGran;
        check(st_sh - st_base >= expect_layer && st_sh - st_base <= expect_layer + 512,
              "qsa_state_bytes adds per-layer shadow");
        check(fl_idle_base == 0 && fl_idle_sh == 0, "elastic qsa_kv_floor_bytes(0) stays 0 B with shadow");
        check(fl_live_sh - fl_live_base == expect_floor_delta, "elastic qsa_kv_floor_bytes(4096) adds grouped shadow");

        c::qsa_set_kv_shadow(0, 0);
        c::qsa_set_kv_fp4(false);
    }

    // 6. CLI flag validation via finish_flags
    {
        for (const char* kv : {"nvfp4", "int8", "k8v5", "k8v4"}) {
            q4::Options o;
            o.kv = kv;
            o.kv_sink = 64;
            o.kv_tail = 1024;
            const auto rc = q4::finish_flags(o);
            check(!rc.has_value() && o.kv_sink == 64 && o.kv_tail == 1024, "finish_flags accepts quantized + shadow");
        }
        // fp16 clean no-op
        {
            q4::Options o;
            o.kv = "fp16";
            o.kv_sink = 64;
            o.kv_tail = 512;
            const auto rc = q4::finish_flags(o);
            check(!rc.has_value() && o.kv_sink == 0 && o.kv_tail == 0, "finish_flags --kv fp16 zeroes shadow cleanly");
        }
        // negative rejected
        {
            q4::Options o;
            o.kv = "nvfp4";
            o.kv_sink = -1;
            check(q4::finish_flags(o) == std::optional<int>(2), "finish_flags rejects negative --kv-sink");
        }
        {
            q4::Options o;
            o.kv = "nvfp4";
            o.kv_tail = -1;
            check(q4::finish_flags(o) == std::optional<int>(2), "finish_flags rejects negative --kv-tail");
        }
        // > 1<<20 rejected
        {
            q4::Options o;
            o.kv = "nvfp4";
            o.kv_tail = (1 << 20) + 1;
            check(q4::finish_flags(o) == std::optional<int>(2), "finish_flags rejects --kv-tail > 1<<20");
        }
        // --kv-resident rejected
        {
            q4::Options o;
            o.kv = "nvfp4";
            o.kv_sink = 64;
            o.kv_resident = 20480;
            check(q4::finish_flags(o) == std::optional<int>(2), "finish_flags rejects --kv-resident + shadow");
        }
        // --kv-disk rejected
        {
            q4::Options o;
            o.kv = "int8";
            o.kv_tail = 512;
            o.kv_disk = "/tmp/kv_shadow_test_disk";
            check(q4::finish_flags(o) == std::optional<int>(2), "finish_flags rejects --kv-disk + shadow");
        }
        // --gpu-mode tensor rejected
        {
            q4::Options o;
            o.kv = "nvfp4";
            o.kv_sink = 64;
            o.gpu_mode = "tensor";
            check(q4::finish_flags(o) == std::optional<int>(2), "finish_flags rejects --gpu-mode tensor + shadow");
        }
        // shadow off allows --kv-resident and --gpu-mode tensor
        {
            q4::Options o;
            o.kv = "int8";
            o.kv_sink = 0;
            o.kv_tail = 0;
            o.kv_resident = 20480;
            o.gpu_mode = "tensor";
            check(!q4::finish_flags(o).has_value(), "finish_flags allows streaming/tensor when shadow is 0/0");
        }
    }

    // 7. Copy-on-write slot fork (slot_copy_cells): kv_shadow_track_copy forces device meta resync and safe rewinds
    {
        k::QsaShadowTrack src;
        k::kv_shadow_track_reset(src, 64);
        k::kv_shadow_track_advance(src, 16500);
        src.synced_sink = src.sink_valid;
        src.synced_valid_from = src.valid_from;

        // Fork within ring window (16500 - 16000 = 500 < tail_cap 1024): keeps [15476, 16000) + sink [0, 64)
        k::QsaShadowTrack dst;
        dst.synced_sink = 0;
        dst.synced_valid_from = 5000;
        k::kv_shadow_track_copy(dst, src);
        check(dst.synced_sink == -1 && dst.synced_valid_from == -1, "track_copy invalidates dst sync cache");
        k::kv_shadow_track_rewind(dst, 16000, 64, 1024);
        check(dst.sink_valid == 64 && dst.valid_from == 15476 && dst.tail_hi == 16000,
              "CoW fork rewind within ring preserves sink and valid tail floor");

        // Fork past ring overwrite (17500 - 16000 = 1500 > tail_cap 1024): invalidates overwritten tail, keeps sink
        k::kv_shadow_track_advance(src, 17500);
        k::kv_shadow_track_copy(dst, src);
        k::kv_shadow_track_rewind(dst, 16000, 64, 1024);
        check(dst.sink_valid == 64 && dst.valid_from == 16000 && dst.tail_hi == 16000,
              "CoW fork rewind past ring overwrite invalidates stale tail and preserves sink");

        // Fork from legacy-restored src (sink_valid=0) into dst that previously had synced_sink=64
        k::kv_shadow_track_invalidate(src, 1000);
        src.synced_sink = 0;
        src.synced_valid_from = 1000;
        dst.synced_sink = 64;
        dst.synced_valid_from = 0;
        k::kv_shadow_track_copy(dst, src);
        k::kv_shadow_track_rewind(dst, 1000, 64, 1024);
        check(dst.sink_valid == 0 && dst.valid_from == 1000 && dst.synced_sink == -1 && dst.synced_valid_from == -1,
              "CoW fork from legacy src keeps sink_valid=0 and forces device meta sync");
    }

    std::printf("qwen4exp_kv_shadow_options_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
