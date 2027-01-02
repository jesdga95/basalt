// src/models/hy4flash/context_policy_test.cpp - the context sizes, the refusal rule and the prompt chunk a card holds.
#include "models/hy4flash/context_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace basalt::models::hy4flash::ctxp;
using basalt::models::hy4flash::KvRow;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-52s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };
    // 12 sparse layers: 13,824 B of rows per position (design: 14.5 GB at 1M, BF16)
    check(cache_bytes(1 << 20, 12) >= 12ull * (1 << 20) * 1152 && cache_bytes(1 << 20, 12) < 16ull << 30, "1M positions: BF16 rows plus fp16 pooled keys");
    check(ring_bytes(512, 30) == 30ull * 512 * 1152, "window rings");
    check(cache_bytes(1 << 20, 12, KvRow::Fp8) < 10ull << 30 && cache_bytes(1 << 20, 12, KvRow::Fp8) > 8ull << 30, "1M positions: FP8 rows (656 B) and fp16 pooled keys");
    check(cache_bytes(4, 1, KvRow::Int8) == 4 * 704 + 2 * 256, "INT8 rows and pooled keys");
    check(cache_bytes(4, 1, KvRow::Nvfp4) == 4 * 416 + 2 * 256, "NVFP4 rows and pooled keys");
    check(cache_bytes(4, 1, KvRow::F32) == 4 * 2304 + 2 * 256, "F32 rows and pooled keys");
    for (auto row : {KvRow::Fp16, KvRow::Fp8, KvRow::Int8, KvRow::Nvfp4, KvRow::F32})
        check(basalt::models::hy4flash::kv_row_format(kv_row_name(row)) == row, kv_row_name(row));
    const uint64_t gib = 1ull << 30;
    check(plan_context(8192, 1 << 20, 20 * gib, 12).context == 8192, "8K fits");
    check(plan_context(1 << 20, 1 << 20, 20 * gib, 12).context == (1 << 20), "1M accepted: only the first 32,768 positions are backed");
    check(!plan_context(1 << 20, 1 << 20, gib / 2, 12).error.empty(), "refused when the first positions do not fit");
    // A layer split: each card only backs the sparse layers it runs, so the caller passes each card's own count.
    {
        const int total = 12, on_card0 = 5, on_card1 = total - on_card0;
        const uint64_t room = 3 * gib;
        check(plan_context(1 << 19, 1 << 20, room, on_card0).context == (1 << 19) &&
              plan_context(1 << 19, 1 << 20, room, on_card1).context == (1 << 19),
              "split: each card counts only its own sparse layers");
        check(!plan_context(1 << 19, 1 << 20, 1024 * 1024, total).error.empty(),
              "split: the per-card plan refuses when that card's layers do not fit");
    }
    check(!plan_context(512, 1 << 20, 40 * gib, 12).error.empty(), "below the least refused");
    check(!plan_context(2 << 20, 1 << 20, 40 * gib, 12).error.empty(), "past the native maximum refused");
    // A prompt's chunk, halved until the card holds it. The sizes are near make_bufs': 2 GiB whatever the rows and 256 KiB a
    // row, an STQ pack's FP16 latent rows (1,536 values, past a decode window's rows) beside them.
    {
        constexpr int kMin = 8, kWant = 16384;
        const auto need = [&](int rows, bool stq = false) {
            return 2 * gib + (uint64_t) rows * (256 << 10) + (stq && rows > kMin ? (uint64_t) rows * 1536 * 2 : 0);
        };
        // open_prompt's last loop: the first chunk it asks the driver for, 0 when it refuses every one
        const auto pick = [&](bool paging, uint64_t avail, int forced = 0, bool stq = false, uint64_t ring = 0) {
            for (int R = forced ? forced : kWant; R >= (forced ? forced : kMin); R /= 2)
                if (chunk_fits(paging, need(R, stq) + ring, avail, last_chunk(R, kMin, forced > 0))) return R;
            return 0;
        };
        check(!chunk_fits(true, need(16384), 5 * gib, false) && chunk_fits(true, need(8192), 5 * gib, false), "paging: 16,384 rows past the card, 8,192 not");
        check(pick(true, 5 * gib) == 8192, "paging: 16,384 rows step down to 8,192");
        check(chunk_fits(false, need(16384), 0, false) && pick(false, 0) == kWant, "not paging: the allocation answers");
        check(chunk_fits(true, 4 * gib, 4 * gib, false) && !chunk_fits(true, 4 * gib + 1, 4 * gib, false), "paging: the last byte fits, one more does not");
        check(pick(true, need(8192)) == 8192 && pick(true, need(8192) - 1) == 4096, "paging: a byte short steps down");
        check(!chunk_fits(true, need(kMin), 0, false) && pick(true, 0) == kMin, "paging: the narrowest chunk is tried on a full card");
        check(last_chunk(8, kMin, false) && last_chunk(10, kMin, false) && last_chunk(15, kMin, false) && !last_chunk(16, kMin, false),
              "the last of a halving that misses the least rows");
        // a split's second card takes the first's rows or refuses them, down to the least
        check(pick(true, need(8192), 8192) == 8192 && pick(true, need(8192) - 1, 8192) == 0, "split: forced rows fit or are refused");
        check(!last_chunk(12, kMin, true) && last_chunk(kMin, kMin, true) && pick(true, 0, kMin) == kMin, "split: only the least rows are forced through");
        check(pick(false, 0, 8192) == 8192, "split, not paging: the allocation answers");
        // open_prompt_both: the first card opens at most `cap` rows, and a refusal halves them for both
        const auto both = [&](uint64_t avail0, uint64_t avail1) {
            for (int cap = kWant;;) {
                int rows = cap;
                while (!chunk_fits(true, need(rows), avail0, last_chunk(rows, kMin, false))) rows /= 2;
                if (pick(true, avail1, rows) == rows) return rows;
                if (rows <= kMin) return 0;
                cap = std::max(kMin, rows / 2);
            }
        };
        check(both(5 * gib, need(4096)) == 4096 && both(5 * gib, 8 * gib) == 8192 && both(5 * gib, 0) == kMin, "split: both cards agree on a chunk");
        // what else the chunk's bytes hold: an STQ pack's FP16 rows, and the ring a pack that is not all STQ opens beside it
        check(need(kMin, true) == need(kMin) && pick(true, need(8192), 0, true) == 4096 && pick(true, need(8192, true), 0, true) == 8192,
              "STQ: the FP16 latent rows count");
        check(pick(true, need(8192), 0, false, gib) == 4096 && pick(true, need(8192) + gib, 0, false, gib) == 8192, "the expert ring counts beside the chunk");
    }
    // A prompt chunk's shared scratch: what one stage holds at once never overlaps, and what takes turns shares its bytes.
    {
        const auto apart = [](const std::vector<PromptSlice>& live, uint64_t bytes) {
            for (size_t i = 0; i < live.size(); ++i) {
                if (live[i].bytes == 0 || live[i].at % kPromptSliceAlign != 0 || live[i].end() > bytes) return false;
                for (size_t j = 0; j < i; ++j)
                    if (live[i].at < live[j].end() && live[j].at < live[i].end()) return false;
            }
            return true;
        };
        // 32 heads, 8 experts a row; a step takes at most 2,048 rows
        const auto at_rows = [](int64_t rows) {
            return prompt_scratch({rows, std::min<int64_t>(rows, 2048), 32, 256, 256, 512, 3072, 8, 1536});
        };
        const auto saved = [](const PromptScratch& s) {
            uint64_t alone = 0;
            for (const PromptSlice& p : {s.erows, s.ekv, s.q, s.vout, s.qabs, s.olat, s.qcur, s.gate, s.pair_rows}) alone += p.bytes;
            return alone - s.bytes;
        };
        std::vector<PromptScratch> all;
        for (const int64_t rows : {8, 12, 300, 2048, 2049, 3584, 7104, 16384, 32768}) all.push_back(at_rows(rows));
        all.push_back(prompt_scratch({3, 3, 1, 250, 130, 510, 50, 3, 70}));   // widths that leave every slice off the alignment
        all.push_back(prompt_scratch({3, 3, 1, 130, 250, 510, 50, 3, 70}));   // ... and values wider than the query
        bool engram = true, query = true, output = true, experts = true, turns = true;
        for (const PromptScratch& s : all) {
            engram = engram && apart({s.erows, s.ekv}, s.bytes);
            query = query && apart({s.q, s.qabs, s.qcur, s.gate}, s.bytes);
            output = output && apart({s.qcur, s.olat, s.gate}, s.bytes) && apart({s.olat, s.vout, s.gate}, s.bytes);
            experts = experts && apart({s.pair_rows}, s.bytes);
            turns = turns && s.olat.at == s.qabs.at && s.olat.bytes == s.qabs.bytes && s.vout.at == s.q.at;
        }
        check(engram, "prompt scratch: erows and ekv apart");
        check(query, "prompt scratch: q, qabs, qcur and gate apart");
        check(output, "prompt scratch: olat, vout and gate apart");
        check(experts, "prompt scratch: pair_rows inside");
        check(turns, "prompt scratch: olat over qabs, vout over q");
        const uint64_t mib = 1ull << 20;
        check(at_rows(3584).bytes == 400 * mib && saved(at_rows(3584)) == 504 * mib, "prompt scratch: 3,584 rows take 504 MiB less");
        check(at_rows(7104).bytes == 400 * mib && saved(at_rows(7104)) == 669 * mib, "prompt scratch: 7,104 rows take 669 MiB less");
        check(at_rows(16384).bytes == 768 * mib && at_rows(16384).pair_rows.bytes == 768 * mib, "prompt scratch: a wide chunk's pair_rows set its size");
    }
    // STQ prompt FP16 dequant ring & split-mode scratch accounting: each slot allocates gate/up (2*F*L*2) and down
    // (L*F*2) separately via cudaMalloc, so at 1536 x 1536 each slot rounds to 10 + 6 = 16 MiB (64 MiB for 4 slots).
    check(kStqDqSlots == 4, "STQ dequant ring depth is 4 slots");
    check(stq_dequant_ring_bytes(1536, 1536) == (64ull << 20), "STQ dequant ring: 4 slots at 1536x1536 map 64 MiB");
    check(stq_dequant_ring_bytes(1536, 1536, 2) == (32ull << 20), "STQ dequant ring: 2 slots at 1536x1536 map 32 MiB");
    check(stq_split_room_bytes(1536, 1536) == (152ull << 20), "STQ split room: 64 MiB ring + 24 MiB gu + 64 MiB base");
    // --kv-resident host: sparse latent rows move to host NUMA VMM while pooled indexer keys stay in VRAM.
    {
        const uint64_t vram_512k = cache_bytes(1 << 19, 12, KvRow::Fp16, true);
        const uint64_t host_512k = host_cache_bytes(1 << 19, 12, KvRow::Fp16);
        check(vram_512k + host_512k == cache_bytes(1 << 19, 12, KvRow::Fp16, false),
              "kv_host_vmm: VRAM pooled keys + host latent == total cache");
        check(vram_512k < 400ull << 20 && host_512k > 6ull << 30,
              "kv_host_vmm: 512K fp16 keeps <400 MiB in VRAM and >6 GiB in RAM");
        // On a tight 16 GB card (512 MiB free after dense weights), default fp16 refuses 512K while host VMM accepts it.
        check(!plan_context(1 << 19, 1 << 20, gib / 2, 12, KvRow::Fp16, false).error.empty(),
              "512K fp16 VRAM refused with 512 MiB free");
        check(plan_context(1 << 19, 1 << 20, gib / 2, 12, KvRow::Fp16, true).context == (1 << 19),
              "512K fp16 --kv-resident host accepted with 512 MiB free");
    }
    // Prompt sizing & reopen guard for image-led prompts (#5520)
    check(prompt_total_rows(38148, 900) == 38148 && prompt_total_rows(0, 900) == 900,
          "prompt_total_rows uses remaining length or floors at span");
    check(prompt_kv_need(88719, 38148, 524288) == 126867 && prompt_kv_need(500000, 38148, 524288) == 524288,
          "prompt_kv_need reserves full remaining tail clamped to context");
    check(prompt_needs_reopen(900, 900, 12000, 32768),
          "reopens when workspace was sized for a smaller span");
    check(!prompt_needs_reopen(2048, 38148, 37248, 32768),
          "does not reopen when VRAM capped a workspace already sized for the prompt");
    check(!prompt_needs_reopen(32768, 32768, 65536, 32768) && !prompt_needs_reopen(0, 0, 12000, 32768),
          "does not reopen at max chunk or when closed");
    return failures ? 1 : 0;
}
