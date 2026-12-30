// src/models/museglimmer/prompt_chunk_test.cpp - which prompt chunk a `--kv-resident auto` start takes.
#include "models/museglimmer/model.hpp"

#include <functional>

using namespace basalt::models::museglimmer;

/// The least free VRAM at which `fits` holds.
uint64_t least_room(const std::function<bool(uint64_t)>& fits) {
    uint64_t below = 0, room = 256 * kGiB;
    while (room - below > 1) (fits(below + (room - below) / 2) ? room : below) = below + (room - below) / 2;
    return room;
}

void check_prompt_chunk(void (*check)(bool, const char*), const Pack& pack, KvType kv, int64_t ctx, uint64_t gran, int rows) {
    // auto reads in the larger chunk down to the last byte that keeps the whole KV beside it, then in the smaller one down
    // to its own last byte, and below that, where both spill, in the larger one again.
    Pack whole = pack;
    whole.geo.n_ff = 9216, whole.geo.draft = {};
    whole.mx8 = true;   // size the workspace without querying window GEMM occupancy on a GPU
    basalt::model::LoadRequest lone_req;
    lone_req.draft = false;
    lone_req.vram_reserve_given = true;
    const auto chunk_at = [&](uint64_t f) { return auto_chunk(whole, lone_req, ctx, kv, gran, rows, 0, f); };
    Pack small = whole;
    small.geo.chunk = kSmallChunk;
    const auto room = [&](const Pack& p) {   // the least that holds the whole KV beside a chunk's buffers and rings
        return least_room([&](uint64_t f) {
            return device_kv_fits(kv_floor_shape(p, kv, ctx, 1, false, rows, gran), 0,
                                  shared_bytes(p.geo, ctx, kv, 1, false, p.has_stq, p.mx8, rows, false, 0), 0,
                                  kSessionOwn + conv_bytes(p.geo, ctx, kv, false, rows), f);
        });
    };
    const uint64_t large_room = room(whole), small_room = room(small);
    check(small_room < large_room && chunk_at(large_room) == kChunk && chunk_at(large_room - 1) == kSmallChunk,
          "auto drops to the smaller prompt chunk one byte below the larger one's room");
    check(chunk_at(small_room) == kSmallChunk && chunk_at(small_room - 1) == kChunk && chunk_at(0) == kChunk,
          "auto keeps the larger prompt chunk where the smaller one would spill too");
    check(ring_cells(small.geo) == (512 + kSmallChunk + 95) / 96 * 96 && prompt_grid(0, kSmallChunk) == kSmallChunk,
          "a start's chunk sizes its rings and its grid");
    check(prompt_chunk(small.geo) == kSmallChunk, "prompt scratch follows the selected chunk");
    Pack native = pack;
    native.geo.native = true;
    check(prompt_chunk(native.geo) == kNativeChunk && auto_chunk(native, lone_req, ctx, kv, gran, rows, 0, 0) == kChunk,
          "native MMQ keeps its scratch chunk and checkpoint grid under auto placement");
}
