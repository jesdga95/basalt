#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <algorithm>
#include <cstdio>
#include <initializer_list>

using basalt::core::Dflash2Drafter;
using basalt::core::bind_batch_drawn_row;
using basalt::kernels::CandidateDraw;
using basalt::kernels::SamplerParams;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL   %s\n", what);
        ++failures;
    }
}

constexpr int slots = Dflash2Drafter::kBatchSlots, drafts = 7, top = 16, stride = drafts * top;

void graph_cache() {
    using Cache = basalt::core::Dflash2GraphCache;
    Cache cache;
    constexpr int block = 8;
    // A non-null stand-in for a captured graph, never passed to the runtime.
    const auto replay = reinterpret_cast<cudaGraphExec_t>(&cache);
    for (int count = 1; count <= (int) Cache::kMaxBatch; ++count) {
        check(cache.find(0, block, count) == nullptr && cache.batches.size() == (size_t) count - 1,
              "lookup does not reserve a key");
        auto* g = cache.admit(0, block, count);
        check(g != nullptr, "the first sixteen shape keys fit");
        if (!g) return;
        g->tried = true;
        g->exec = replay;
    }
    check(!cache.admit(0, block, (int) Cache::kMaxBatch + 1), "new shape key falls back at capacity");
    check(cache.find(0, block, (int) Cache::kMaxBatch) && cache.find(0, block, 1), "existing shape keys still replay");
    check(!cache.find(0, block - 1, 1), "a different block width misses");
    check(!cache.find(1, block, 1), "a different output offset misses");
    cache = {};
    const auto admit_slots = [&](int out0, int blk, std::initializer_list<int> slots_set) {
        return cache.admit(out0, blk, (int) slots_set.size());
    };
    auto* g_a = admit_slots(0, block, {0, 1, 2});
    auto* g_b = admit_slots(0, block, {3, 1, 0});
    check(g_a != nullptr && g_a == g_b && cache.batches.size() == 1,
          "distinct slot sets with the same (out0, block, count) share one graph entry");
    check(cache.find(0, block, 3) == g_a, "matching (out0, block, count) hits the cached entry");
    check(!cache.find(1, block, 3) && !cache.find(0, block - 1, 3) && !cache.find(0, block, 2),
          "out0, block, and count each distinguish distinct graph shapes");
    check(cache.admit(1, block, 3) != g_a && cache.admit(0, block - 1, 3) != g_a && cache.admit(0, block, 2) != g_a &&
              cache.batches.size() == 4,
          "distinct (out0, block, count) shapes allocate separate entries");
    check(!Cache::position_ok(2050, block, 2048, 3) && Cache::position_ok(2051, block, 2048, 3),
          "copied prefix needs a clamped window up to its floor");
    check(!Cache::position_ok(-1, block, 2048, 0) && Cache::position_ok(INT_MAX - block, block, 2048, 0) &&
              !Cache::position_ok(INT64_MAX, block, 2048, 0), "only representable positions use graphs");
    check(Dflash2Drafter::graph_default_min_mib(false, false) == 450 &&
              Dflash2Drafter::graph_default_min_mib(false, true) == 450, "batch draft graphs keep the 450 MiB floor");
    check(Dflash2Drafter::graph_default_min_mib(true, true) == 256 &&
              Dflash2Drafter::graph_default_min_mib(true, false) == 128, "solo draft graphs follow the driver floor");
    constexpr size_t kMiB = 1048576ull;
    check(Dflash2Drafter::graph_room_ok(384 * kMiB, Dflash2Drafter::graph_default_min_mib(true, true)) &&
              !Dflash2Drafter::graph_room_ok(384 * kMiB, Dflash2Drafter::graph_default_min_mib(false, true)),
          "mid-range free VRAM admits solo draft graph on paging drivers while holding back batch draft graphs");
    check(!Dflash2Drafter::graph_room_ok(256 * kMiB - 1, Dflash2Drafter::graph_default_min_mib(true, true)) &&
              Dflash2Drafter::graph_room_ok(256 * kMiB, Dflash2Drafter::graph_default_min_mib(true, true)) &&
              !Dflash2Drafter::graph_room_ok(128 * kMiB - 1, Dflash2Drafter::graph_default_min_mib(true, false)) &&
              Dflash2Drafter::graph_room_ok(128 * kMiB, Dflash2Drafter::graph_default_min_mib(true, false)),
          "solo draft graph floor boundaries");
    check(Dflash2Drafter::graph_room_ok(0, 0) && Dflash2Drafter::graph_room_ok(0, -1),
          "non-positive floor disables the VRAM gate");
    const auto ok_room = Dflash2Drafter::graph_room_from(cudaSuccess, 384 * kMiB, 256);
    check(ok_room.ok && ok_room.status == cudaSuccess && ok_room.free_bytes == 384 * kMiB && ok_room.min_mib == 256,
          "successful query above floor records room");
    const auto low_room = Dflash2Drafter::graph_room_from(cudaSuccess, 215 * kMiB, 256);
    check(!low_room.ok && low_room.status == cudaSuccess && low_room.free_bytes == 215 * kMiB && low_room.min_mib == 256,
          "successful query below floor preserves free and required MiB");
    const auto err_zero = Dflash2Drafter::graph_room_from(cudaErrorNoDevice, 512 * kMiB, 0);
    check(!err_zero.ok && err_zero.status == cudaErrorNoDevice && err_zero.free_bytes == 0 && err_zero.min_mib == 0,
          "failed query stays conservative and preserves CUDA status even with a disabled threshold");
    const auto err_pos = Dflash2Drafter::graph_room_from(cudaErrorMemoryAllocation, 512 * kMiB, 256);
    check(!err_pos.ok && err_pos.status == cudaErrorMemoryAllocation && err_pos.free_bytes == 0 && err_pos.min_mib == 256,
          "failed query zeroes free bytes and preserves CUDA status");
}

void ring_desc_staging() {
    using basalt::kernels::KvRingPtrs;
    using Cache = basalt::core::Dflash2GraphCache;
    constexpr int layers = 5;
    constexpr int block = 8;
    uint16_t dummy_k[slots][layers] = {};
    uint16_t dummy_v[slots][layers] = {};
    const auto ring_of = [&](int s_id, int l) -> KvRingPtrs {
        return {&dummy_k[s_id][l], &dummy_v[s_id][l]};
    };
    std::vector<KvRingPtrs> last((size_t) slots * layers, KvRingPtrs{});
    std::vector<KvRingPtrs> stage((size_t) slots * layers, KvRingPtrs{});
    Cache cache;
    const auto replay = reinterpret_cast<cudaGraphExec_t>(&cache);
    int uploads = 0;
    int captures = 0;
    const auto run_pass = [&](const int* sess, int count, int out0, bool upload_ok = true) -> bool {
        const bool dirty = Dflash2Drafter::stage_ring_desc_if_dirty(sess, count, out0, layers, ring_of, last.data(), stage.data());
        if (dirty) {
            if (!upload_ok) return true;
            ++uploads;
            Dflash2Drafter::commit_ring_desc(count, out0, layers, stage.data(), last.data());
        }
        auto* bg = cache.admit(out0, block, count);
        if (bg != nullptr && bg->exec == nullptr) {
            bg->tried = true;
            bg->exec = replay;
            ++captures;
        }
        return dirty;
    };

    const int steady4[] = {0, 1, 2, 3};
    // Failed upload must not commit last_ring_desc_.
    check(run_pass(steady4, 4, 0, false), "first pass is dirty");
    check(uploads == 0 && captures == 0, "failed upload skips commit and capture");
    check(run_pass(steady4, 4, 0, true), "retry after failed upload is still dirty");
    check(uploads == 1 && captures == 1, "first successful pass uploads once and captures once");
    for (int l = 0; l < layers; ++l)
        for (int i = 0; i < 4; ++i) {
            const KvRingPtrs& got = stage[(size_t) l * 4 + (size_t) i];
            const KvRingPtrs want = ring_of(steady4[i], l);
            check(got.k == want.k && got.v == want.v, "layer-major descriptor layout matches slot rings");
        }
    // Steady-slot replays must skip redundant H2D descriptor uploads completely.
    for (int step = 0; step < 5; ++step)
        check(!run_pass(steady4, 4, 0), "steady slots skip redundant descriptor upload");
    check(uploads == 1 && captures == 1, "steady-slot replays incur zero extra uploads and zero recaptures");

    // Staggered slot-ID rotation at fixed count triggers descriptor upload but reuses the single captured graph.
    const int rot_a[] = {4, 1, 2, 3};
    const int rot_b[] = {4, 5, 2, 3};
    const int rot_c[] = {5, 4, 3, 2};
    check(run_pass(rot_a, 4, 0), "slot rotation triggers descriptor upload");
    check(!run_pass(rot_a, 4, 0), "steady replay after rotation skips upload");
    check(run_pass(rot_b, 4, 0), "second slot rotation triggers descriptor upload");
    check(run_pass(rot_c, 4, 0), "slot permutation triggers descriptor upload");
    check(!run_pass(rot_c, 4, 0), "steady replay after permutation skips upload");
    check(uploads == 4 && captures == 1 && cache.batches.size() == 1,
          "slot rotation at fixed count uploads only on change and never recaptures");

    // Multi-pass disjointness: pass 1 at out0=4 does not clobber pass 0 at out0=0.
    const int pass1[] = {6, 7};
    check(run_pass(pass1, 2, 4), "second pass uploads into its own out0*layers slice");
    check(!run_pass(pass1, 2, 4), "second pass steady replay skips upload");
    check(!run_pass(rot_c, 4, 0), "pass 0 remains clean after pass 1 upload");
    check(uploads == 5 && captures == 2 && cache.batches.size() == 2,
          "distinct out0 passes maintain independent dirty state and graph entries");

    // Changing count at the same out0 changes layer-major stride and forces re-upload.
    const int shrink2[] = {5, 4};
    check(run_pass(shrink2, 2, 0), "shrinking count at out0=0 marks descriptors dirty");
    check(run_pass(rot_c, 4, 0), "growing count back at out0=0 marks descriptors dirty");
    check(uploads == 7 && captures == 3, "count change uploads and captures distinct count graph");
}

void plans() {
    const auto taps = Dflash2Drafter::prompt_taps();
    constexpr int ld = 5 * 2048;
    check(taps.scratch_rows == 256 && taps.rows == 2048, "prompt scratch is chunked but taps span the full prompt chunk");
    check(taps.device_bytes(ld) == 40ULL << 20, "plan and device fallback include every prompt tap row");
    check(taps.device_bytes(ld, true) == 0, "mapped prompt taps consume no device buffer");
    int all[slots];
    for (int i = 0; i < slots; ++i) all[i] = i;
    check(Dflash2Drafter::batch_plan_valid(all, slots), "all physical slots");
    for (int i = 0; i <= slots; ++i)
        check(Dflash2Drafter::bank_offset(i, drafts, top) == (size_t) i * stride, "disjoint slot and solo banks");
    for (int count : {-1, 0, slots + 1})
        check(!Dflash2Drafter::batch_plan_valid(all, count), "invalid count");
    for (int bad : {-1, slots, 0}) {
        all[slots - 1] = bad;
        check(!Dflash2Drafter::batch_plan_valid(all, slots), "invalid or repeated slot");
    }
}

void interleaved(const int* first, int nfirst, const int* next, int nnext) {
    int32_t ids[(slots + 1) * stride] = {};
    float p[(slots + 1) * stride] = {};
    CandidateDraw draw;
    draw.temperature = 1.0f;
    const auto launch = [&](const int* group, int count, int tag) {
        for (int i = 0; i < count; ++i) {
            Dflash2Drafter::bind_draw_bank(draw, group, i, drafts, top, ids, p);
            std::fill_n(draw.q_ids, stride, tag + i);
            std::fill_n(draw.q_p, stride, (float) (tag + i));
        }
    };
    launch(first, nfirst, 10);
    launch(next, nnext, 20);   // both groups have a compact row zero
    launch(nullptr, 1, 30);
    check(draw.q_ids == ids + slots * stride && draw.q_p == p + slots * stride, "solo writes its own bank");
    draw.temperature = 0.0f;
    Dflash2Drafter::bind_draw_bank(draw, first, 0, drafts, top, ids, p);
    check(!draw.q_ids && !draw.q_p, "a non-drawn row has no proposal outputs");
    const size_t off = Dflash2Drafter::bank_offset(0, drafts, top);
    check(std::count(ids + off, ids + off + stride, 10) == stride &&
          std::count(p + off, p + off + stride, 10.0f) == stride, "slot zero retains its entire proposal until verify");
}

bool cleared(const SamplerParams& sp) {
    return sp.n_drawn == 0 && !sp.drafts && !sp.q_ids && !sp.q_p && sp.q_n == 0;
}

void rows() {
    int32_t tokens[8] = {}, ids[stride] = {};
    float p[stride] = {};
    SamplerParams slot;
    slot.n_drawn = drafts;
    slot.q_n = top;
    slot.q_ids = ids;
    slot.q_p = p;
    int t = 0;
    for (int n : {3, 1, 4}) {
        for (int j = 0; j < n; ++j, ++t) {
            SamplerParams sp = slot;
            bind_batch_drawn_row(sp, t, j, n, tokens);
            if (j + 1 == n) check(cleared(sp), "bonus and single-row segments have no proposal");
            else check(sp.n_drawn == 1 && sp.drafts == tokens + t + 1 && sp.q_ids == ids + j * top &&
                       sp.q_p == p + j * top && sp.q_n == top, "next staged token and segment-local q row");
        }
    }
    const auto disarmed = [&](SamplerParams sp) {
        sp.drafts = tokens;
        bind_batch_drawn_row(sp, 5, 1, 4, tokens);
        return cleared(sp);
    };
    SamplerParams sp = slot;
    sp.q_ids = nullptr;
    check(disarmed(sp), "missing proposal ids");
    sp = slot;
    sp.q_p = nullptr;
    check(disarmed(sp), "missing proposal probabilities");
    sp = slot;
    sp.q_n = 0;
    check(disarmed(sp), "empty proposal row");
    sp = slot;
    sp.n_drawn = 1;
    check(disarmed(sp), "row beyond the drawn prefix");
}
}  // namespace

int main() {
    const int even[] = {0, 2}, odd[] = {1, 3};
    const int group[] = {0, 1, 2}, ready[] = {1, 2};
    plans();
    graph_cache();
    ring_desc_staging();
    interleaved(even, 2, odd, 2);
    interleaved(group, 3, ready, 2);
    rows();
    return failures != 0;
}
