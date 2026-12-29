// tests/models/inkling2/prompt_layout_test.cpp - the prompt path's chunk carve at Inkling 2's geometry (2304 wide,
// 128 experts of 1152, top 8, the loop's rank-64 controllers): the experts' buffers fit the arena at both chunk
// sizes, with and without the drafter's tap. The carve is host-side arithmetic (a counting Carve takes no memory and
// calls no CUDA), so the test needs no GPU: it fails wherever the FP4 planes do not fit xq or xq reaches the MLP's
// normed rows -- the packed planes of the block-scaled path and the wider FP16 rows of the fallback path alike.
//
//     build/inkling2_prompt_layout_test

#include "models/inkling2/prompt_internal.hpp"

#include <cstdio>
#include <stdexcept>

using namespace basalt::models::inkling2;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// The pack's geometry (inkling2.embedding_length and the loop's, expert_count, expert_used_count,
// expert_feed_forward_length, loop.gate_rank).
Geometry geometry() {
    Geometry g;
    g.n_embd = 2304;
    g.n_expert = 128;
    g.n_used = 8;
    g.n_ff_exp = 1152;
    g.gate_rank = 64;
    return g;
}

// A carve that counts only (no base): it must not throw, and its total is the arena's size.
size_t counted(const Geometry& g, int chunk, bool has_tap) {
    Carve c;
    Bufs b;
    prompt_detail::carve(c, b, g, chunk, has_tap);
    return c.at;
}

}  // namespace

int main() {
    const Geometry g = geometry();
    bool threw = false;
    try {
        for (int chunk : {kPromptChunk, kWidePromptChunk}) {
            for (bool tap : {false, true}) {
                counted(g, chunk, tap);
                // a base turns the carve's overlap checks on: the FP4 planes inside xq, xq clear of the normed rows
                Carve c{(uint8_t*) (uintptr_t) 0x10000};
                Bufs b;
                prompt_detail::carve(c, b, g, chunk, tap);
                check(c.at == counted(g, chunk, tap), "the counted and based carves agree");
                // the token planes (a4x, inside xq) end at or before the next allocation (gu): the sizing rule the
                // fix protects, checked on the pointers rather than by the carve's own throw
                const size_t a4x_bytes = fp4::token_bytes((int64_t) chunk, 2 * (int64_t) g.n_embd);
                check((uint8_t*) b.a4x + a4x_bytes <= (uint8_t*) b.gu, "the token planes end at or before the next allocation");
            }
        }
    } catch (const std::exception& e) {
        std::printf("FAIL the carve threw: %s\n", e.what());
        ++failures;
        threw = true;
    }
    if (!threw) {
        check(true, "the carve fits at both chunk sizes, with and without the drafter's tap");
        const size_t narrow = counted(g, kPromptChunk, false), wide = counted(g, kWidePromptChunk, false);
        check(wide > narrow, "the wide chunk's arena is the larger");
        check(prompt_bytes(g, true) > prompt_bytes(g, false), "the drafter's tap grows the prompt path");
        check(prompt_bytes(g, false) == counted(g, kPromptChunk, false) + kMmqSpare,
              "prompt_bytes is the narrow carve plus the MMQ spare");
    }
    std::printf("%s\n", failures ? "FAILED" : "passed");
    return failures ? 1 : 0;
}