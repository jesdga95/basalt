// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/prefill_reads.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

static void early_experts() {
    using Plan = EarlyExperts;
    constexpr int n = Plan::kSlots;
    CHECK(Plan::limit(-32, false) == 0 && Plan::limit(0, false) == 0 && Plan::limit(31, false) == 0);
    CHECK(Plan::limit(32, false) == 1 && Plan::limit(32 * n - 1, false) == n - 1);
    CHECK(Plan::limit(32 * n, false) == n && Plan::limit(kHomeChunk, false) == n);
    CHECK(Plan::limit(32, true) == 0 && Plan::limit(kHomeChunk, true) == 0);
    // A repeated prediction can claim only one destination, even with a partially filled buffer.
    uint8_t src[2 * n] = {}, dst[n] = {};
    Plan partial;
    for (int i = 0; i < n; ++i) partial.slots[i].dst = dst + i;
    partial.slots[0] = {7, src + 7, dst};
    partial.slots[1] = {7, src + 7, dst + 1};
    partial.slots[2] = {4, src + 4, dst + 2};
    partial.match({1, 7, 9}, 3);
    CHECK(partial.slots[1].ready(0, 7, src + 7));
    CHECK(partial.slots[1].dst == dst);
    for (int i = 0; i < n; ++i) {
        if (i != 1) CHECK(!partial.slots[i].src);
        for (int j = 0; j < i; ++j) CHECK(partial.slots[i].dst != partial.slots[j].dst);
    }
    // The row budget can end the first launch before the expert limit. The next launch uses the other buffer.
    for (int first : {1, 4, kStageExperts - 1, kStageExperts}) {
        Plan plan;
        std::vector<int> used;
        for (int i = 0; i < n; ++i) {
            used.push_back(i);
            plan.slots[i] = {n - i - 1, src + n - i - 1, dst + i};
        }
        plan.match(used, first);
        for (int i = 0; i < n; ++i) {
            const auto& slot = plan.slots[i];
            const int e = i < first ? i : i - kStageExperts + first;
            if (i < first || i >= kStageExperts) {
                CHECK(slot.ready(i / kStageExperts, e, src + e));
                CHECK(slot.dst == dst + n - 1 - e);
            } else {
                CHECK(!slot.src && slot.dst);
            }
            for (int j = 0; j < i; ++j) CHECK(slot.dst != plan.slots[j].dst);
        }
    }
    // Even IDs are predicted in reverse order. Odd IDs need their own free slots.
    for (int count : {0, 1, kStageExperts - 1, kStageExperts, kStageExperts + 1, n - 1, n, n + 1}) {
        std::vector<int> used;
        for (int e = 0; e < count; ++e) used.push_back(e);
        Plan plan;
        for (int i = 0; i < n; ++i) {
            const int e = 2 * (n - i - 1);
            plan.slots[i] = {e, src + e, dst + i};
        }
        CHECK(plan.staged(0, src));
        CHECK(!plan.staged(0, src + 1));
        CHECK(!plan.staged(0, nullptr));
        CHECK(!plan.staged(1, src + 1));
        plan.match(used, std::min(count, kStageExperts));
        bool taken[n] = {};
        for (int i = 0; i < n; ++i) {
            const auto& slot = plan.slots[i];
            CHECK(slot.dst != nullptr);
            if (!slot.dst) continue;
            const auto at = slot.dst - dst;
            CHECK(at >= 0 && at < n && !taken[at]);
            if (at >= 0 && at < n) taken[at] = true;
            const int group = i / kStageExperts;
            const bool hit = i < count && i % 2 == 0;
            CHECK(slot.ready(group, i, src + i) == hit);
            if (hit) CHECK(at == n - 1 - i / 2);
            CHECK(!slot.ready(group, i, src + i + 1));  // changed RAM backing
            CHECK(!slot.ready(group, i + 1, src + i));  // short first launch
            CHECK(!slot.ready(group + 2, i, src + i));  // reused stage
        }
    }
    CHECK(EarlyExperts::window(384, kStageExperts) == (size_t) (2 * kStageExperts));
    CHECK(EarlyExperts::window(384, 12) == (size_t) (12 + kStageExperts));
    CHECK(EarlyExperts::window(20, kStageExperts) == 20u);
    CHECK(EarlyExperts::window(10, -1) == 10u);
}

static void cpu_small() {
    using Ids = std::vector<int>;
    static const uint8_t blob[100] = {};
    const auto ram = [](int e) { return blob + e; };
    const auto rows = [](std::initializer_list<int> n) {
        std::vector<std::vector<int32_t>> by;
        for (int c : n) by.emplace_back((size_t) c);
        return by;
    };
    const Ids used = {0, 1, 2, 3, 4, 5};
    const auto by = rows({1, 1, 3, 9, 9, 9});
    const auto take = [&](int pinned, int cap, int most, const EarlyExperts* early = nullptr) {
        return cpu_small_experts(used, by, pinned, cap, most, early, ram);
    };
    // Two experts with 2 rows leave 4 of 6 on the bus. The third would bring 5 rows for 3.
    CHECK(take(6, 100, 8) == Ids({0, 1}));
    CHECK(take(7, 100, 8) == Ids({0, 1}));
    CHECK(take(8, 100, 8) == Ids({0, 1, 2}));
    CHECK(take(100, 4, 8) == Ids({0, 1}));
    CHECK(take(100, 5, 8) == Ids({0, 1, 2}));
    CHECK(take(100, 100, 9).size() == 6);
    CHECK(take(100, 100, 0).empty());
    // One already on its way to the card is left out, and the next smallest takes the room. A copy of another blob counts for nothing.
    EarlyExperts early;
    early.slots[5].expert = 0;
    early.slots[5].src = blob;
    CHECK(take(6, 100, 8, &early) == Ids({1, 2}));
    early.slots[5].src = blob + 1;
    CHECK(take(6, 100, 8, &early) == Ids({0, 1}));
    // Its place in the list does not matter: the second card's experts ahead of it leave the list later.
    Ids many;
    for (int e = 0; e < 100; ++e) many.push_back(e);
    std::vector<std::vector<int32_t>> one(100, std::vector<int32_t>(9));
    one[80].resize(1);
    one[90].resize(1);
    early.slots[5].expert = 80;
    early.slots[5].src = blob + 80;
    CHECK(cpu_small_experts(many, one, 100, 100, 8, &early, ram) == Ids({90}));
    // Both groups have a copy in flight. A third expert sharing the same source is still eligible,
    // and the skipped copies must not use any of the two-row CPU budget.
    EarlyExperts both;
    both.slots[0] = {0, blob, nullptr};
    both.slots[EarlyExperts::kSlots - 1] = {2, blob, nullptr};
    const auto shared = [](int) { return blob; };
    CHECK(cpu_small_experts({0, 1, 2, 3}, rows({1, 1, 1, 1}), 4, 2, 1, &both, shared) == Ids({1, 3}));
    // An expert the RAM does not hold is never taken, and the fewest rows go first whatever the expert's number.
    CHECK(cpu_small_experts({0, 1, 2}, rows({3, 2, 1}), 100, 100, 8, nullptr, [&](int e) { return e == 1 ? nullptr : ram(e); }) == Ids({2, 0}));
}

static void file_predictions() {
    const auto rank = [](int r) { return 63 - r; };
    auto predict = [&](int rows, size_t places, const std::vector<int>& recent) {
        std::vector<int> reads;
        prime_iq_experts(rows, places, recent, 64, rank, [&](int e) {
            if (e % 2 == 0) return false;   // already resident
            reads.push_back(e);
            return true;
        });
        return reads;
    };
    CHECK(predict(kShortPrompt - 1, 32, {1}).empty());
    CHECK(predict(kHomeChunk, 0, {1}).empty());
    CHECK(predict(kShortPrompt, 32, {}).size() == 8);
    CHECK(predict(kHomeChunk / 2, 32, {}).size() == 16);
    CHECK(predict(kHomeChunk, 31, {}).size() == 31);
    CHECK(predict(kHomeChunk, 2, {1, 2, 3, 5}) == std::vector<int>({1, 3}));
    CHECK(predict(kHomeChunk, 5, {2, 9, 61, 62}) == std::vector<int>({9, 61, 63, 59, 57}));
    // Count only complete row intervals. Stop before consulting the ranking if the padded stage fills.
    constexpr int step = kHomeChunk / kStageExperts;
    CHECK(predict(kShortPrompt + step - 1, 32, {}).size() == 8);
    CHECK(predict(kShortPrompt + step, 32, {}).size() == 9);
    constexpr uint64_t page = 4096, slot = page + 1;
    const auto stage = file_stage(kStageExperts, slot, page);
    CHECK(stage.stride == 3 * page && stage.places == 10);
    std::vector<int> recent, issued;
    for (int e = 0; e < kStageExperts; ++e) recent.push_back(e);
    int lookups = 0;
    prime_iq_experts(kHomeChunk, stage.places, recent, 64, [&](int r) { ++lookups; return rank(r); }, [&](int e) {
        issued.push_back(e);
        return true;
    });
    CHECK(lookups == 0);
    CHECK(issued == std::vector<int>(recent.begin(), recent.begin() + stage.places));
    CHECK(issued.size() * stage.stride <= kStageExperts * slot);
    CHECK((issued.size() + 1) * stage.stride > kStageExperts * slot);
    const auto full = predict(kHomeChunk, 32, {1, 3, 63});
    CHECK(full.size() == 32);
    for (int e = 1; e < 64; e += 2) CHECK(std::count(full.begin(), full.end(), e) == 1);
    int attempts = 0;
    prime_iq_experts(kHomeChunk, 31, {0, 7, 63}, 64, rank, [&](int) {
        ++attempts;
        return false;   // every expert is resident
    });
    CHECK(attempts == 64);
}

static void prediction_recovery() {
    struct Reader {
        using Blob = int;
        bool attempted = false, pending = false, landed = false;
        ~Reader() { CHECK(!pending); }
        bool open(const std::string&, int fd, std::string& err, basalt::platform::FileCache cache) {
            CHECK(cache == (fd == 2 ? basalt::platform::FileCache::BypassOnLinux : basalt::platform::FileCache::Bypass));
            CHECK(!attempted);   // a failed open leaves resources owned by this instance
            attempted = true;
            if (fd >= 0) return true;
            err = "open failed";
            return false;
        }
        void start(const std::vector<Blob>& blobs) {
            CHECK(!pending && !blobs.empty());
            pending = true;
            landed = !blobs.empty() && blobs.front() != 0;
        }
        bool wait(std::string& err) {
            CHECK(pending);
            pending = false;
            if (!landed) err = "read failed";
            return landed;
        }
    };
    PromptFileReads<Reader> reads;
    std::string err;
    int fences = 0;
    auto ready = [&](std::string&) { ++fences; return true; };
    // Predictions can open a fresh reader before the first demand read.
    {
        PromptFileReads<Reader> fresh;
        CHECK(fresh.prime(2, "", 2, {1}, [](std::string&) { return true; }, err, basalt::platform::FileCache::BypassOnLinux));
        CHECK(fresh.finish(2));
    }
    // No disk access required yet. A failed prediction setup must leave demand free to retry.
    CHECK(reads.prime(3, "", -1, {1}, ready, err));
    CHECK(err.empty() && fences == 0 && !reads.finish(3));
    CHECK(!reads.open("", -1, err) && err == "open failed");
    err.clear();
    Reader* demand = reads.open("", 1, err);
    CHECK(demand && err.empty());
    if (!demand) return;
    demand->start({1});
    CHECK(demand->wait(err));
    CHECK(reads.prime(3, "", 1, {}, ready, err) && fences == 0);
    CHECK(reads.prime(3, "", 1, {0}, ready, err));
    CHECK(!reads.finish(3) && err.empty() && !demand->pending);
    CHECK(reads.prime(3, "", 1, {1}, ready, err));
    CHECK(!reads.finish(4) && !demand->pending);
    CHECK(reads.prime(3, "", 1, {0}, ready, err));
    CHECK(reads.prime(4, "", 1, {1}, ready, err));   // discard an abandoned failed batch
    CHECK(reads.finish(4) && !reads.finish(4) && fences == 4);
    CHECK(reads.prime(3, "", 1, {1}, ready, err));
    CHECK(!reads.finish() && !demand->pending);
    auto failed_fence = [](std::string& e) { e = "copy failed"; return false; };
    CHECK(!reads.prime(3, "", 1, {1}, failed_fence, err));
    CHECK(err == "copy failed" && !demand->pending && !reads.finish(3));
}

int main() {
    early_experts();
    cpu_small();
    file_predictions();
    prediction_recovery();
    constexpr uint64_t GiB = 1ull << 30;
    // Unaligned mixed-size experts must neither read outside the pack section nor
    // overwrite a neighbouring slot, even with both ends on different pages.
    {
        constexpr uint64_t page = 4096, section = 123, length = 32 * page, largest = 3 * page + 1;
        for (const uint64_t bytes : {page - 1, page, page + 1, largest}) {
            for (uint64_t left = 0; left < 2 * page; ++left) {
                for (uint64_t off : {section + left, section + length - bytes - left}) {
                    const auto s = file_span(section, length, off, bytes, page);
                    CHECK(s.offset >= section && s.offset + s.bytes <= section + length);
                    CHECK(s.offset + s.skip == off && s.skip + bytes <= s.bytes);
                    CHECK(s.bytes <= file_stride(largest, page));
                    if (left >= page) CHECK(s.offset % page == 0 && s.bytes % page == 0);
                }
            }
        }
        for (const uint64_t slot : {page, page + 1, largest, 3792 * page}) {
            const int pieces = file_pieces(slot, page);
            const uint64_t need = file_stride(slot, page) * kFileBanks * kFileBatch;
            CHECK(pieces <= kRingPieces && (uint64_t) pieces * slot >= need);
            CHECK((uint64_t) (pieces - 1) * slot < need);
        }
        CHECK(file_pieces(0, page) == kRingPieces);
        CHECK(file_pieces(UINT64_MAX, page) == kRingPieces);
        // All-STQ packs use the banked file reader on one card and on a layer split; peer and non-STQ packs stay off it.
        CHECK(stq_file_reader_allowed(1, false, true));
        CHECK(stq_file_reader_allowed(2, false, true));
        CHECK(!stq_file_reader_allowed(1, true, true));
        CHECK(!stq_file_reader_allowed(1, false, false));
        CHECK(!stq_file_reader_allowed(0, false, true));
        // Single-card and peer-tier main cards (cards == 1) may use moe_iq on uniform non-STQ layers;
        // split mode (cards > 1), invalid card counts, EXL3/STQ layers, and per-expert layers retain MMQ.
        CHECK(iq_prefill_allowed(1, false, false));
        CHECK(!iq_prefill_allowed(2, false, false));
        CHECK(!iq_prefill_allowed(4, false, false));
        CHECK(!iq_prefill_allowed(0, false, false));
        CHECK(!iq_prefill_allowed(-1, false, false));
        CHECK(!iq_prefill_allowed(1, true, false));
        CHECK(!iq_prefill_allowed(1, false, true));
        CHECK(!iq_prefill_allowed(2, true, false));
        CHECK(!iq_prefill_allowed(2, false, true));
        const uint64_t stq_slot = 11ull * (1ull << 20);
        const int stq_pieces = file_pieces(stq_slot, page);
        CHECK(stq_pieces < kRingPieces);
        CHECK((uint64_t) stq_pieces * stq_slot >= file_stride(stq_slot, page) * kFileBanks * kFileBatch);
        CHECK((uint64_t) (kRingPieces - stq_pieces) * stq_slot > 2 * GiB);
    }
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        const auto resumes = [&](int64_t pos, int64_t held, int64_t stop) { return may_resume(pos, held, stop, whole, kWin); };
        CHECK(resumes(kStop, kStop, kStop + 1) && resumes(whole, kStop, kStop));
        CHECK(!resumes(whole - 1, kStop, kStop) && !resumes(cut, kStop, kStop) && !resumes(1, kStop, kStop));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(resumes(cut, cut, kStop) && resumes(0, kStop, 1));
        // a read given up at 8192 goes on to its own stop or a later one; a sooner stop and a decode step need the rows left short
        CHECK(resumes(8192, 8192, kStop) && resumes(8192, 8192, kStop + 5000));
        CHECK(!resumes(8192, 8192, kStop - 1) && !resumes(8192, 8192, 8200));
        CHECK(!may_decode(8192, whole) && may_decode(kStop, whole) && may_decode(0, whole) && may_decode(8192, 0));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(engram_scratch_rows(kMinChunk) == 5 * kMinChunk);
    CHECK(engram_scratch_rows(kGridChunk) == 5120);
    CHECK(engram_scratch_rows(kMaxChunk) == kMaxChunk);
    CHECK(engram_stripe(kMinChunk) == kMinChunk);
    CHECK(engram_stripe(kHomeChunk) == 1024);
    CHECK(engram_stripe(kMaxChunk) == 3072);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) ==
          per_token_bytes(d) * 4096 - 1024ull * d.n_embd * sizeof(float));
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    {
        Dims flash = d;
        flash.n_expert = 384;
        CHECK(!peer_windows(flash, kHomeChunk));
        CHECK(runtime_chunk_bytes(flash, kMaxChunk, 128000) == chunk_bytes(flash, kMaxChunk, 128000));
        flash.peer_group = true;
        CHECK(!peer_windows(flash, kGridChunk));
        CHECK(!peer_windows(flash, kHomeChunk));
        flash.attn_scratch = 484ull << 20;
        CHECK(peer_windows(flash, kMaxChunk));
        Dims smaller = flash;
        smaller.n_expert = 256;
        CHECK(!peer_windows(smaller, kMaxChunk));
        CHECK(peer_split(kHomeChunk, kHomeChunk) == 0);
        CHECK(peer_split(kHomeChunk + 1, kHomeChunk + 1) == kHomeChunk);
        CHECK(peer_split(kMaxChunk, kMaxChunk) == kHomeChunk);
        CHECK(peer_split(kMaxChunk, kHomeChunk) == 0);
        CHECK(peer_split(kMaxChunk, kHomeChunk + 1) == 1);
        // At 25,600 tokens the last 9,216-row chunk keeps only 2,668 rows after prompt skip.
        constexpr int stop = kMaxChunk + kHomeChunk + 1024;
        const int kept = stop - (int) far_below(stop, 40, 20, 128);
        CHECK(kept == 2668 && peer_split(stop - kMaxChunk, kept) == 1644);
        // For every tail length compare the two original windows after removing the skipped prefix.
        for (int chunk = 1; chunk <= kMaxChunk; ++chunk) {
            const int rows = std::min(chunk, kept);
            const int first = std::max(0, std::min(chunk, kHomeChunk) - (chunk - rows));
            CHECK(peer_split(chunk, rows) == (first == rows ? 0 : first));
        }
        CHECK(runtime_chunk_bytes(flash, kMaxChunk, 128000) + flash.attn_scratch ==
              workspace_bytes(flash, kMaxChunk));
        flash.stq_dq_bytes = 1;
        CHECK(!peer_windows(flash, kMaxChunk));
        flash.stq_dq_bytes = 0;
        CHECK(stage_rows(6, 8192, 384) == 12288);
        CHECK(stage_rows(6, 4096, 384) == kStageRows);
        CHECK(stage_rows(6, 16384, 384) == kStageRows);
        CHECK(stage_rows(6, 8192, 256) == kStageRows);
        CHECK(fixed_bytes(flash, 8192) + (100ull << 20) < fixed_bytes(flash, 4096));
        CHECK(workspace_bytes(flash, 4096) < workspace_bytes(flash, 8192));
        const auto budget = workspace_bytes(flash, 8192) + kMargin;
        CHECK(plan_chunk(flash, budget, kMargin, 32000).chunk == 8192);
        CHECK(plan_chunk(flash, budget - 1, kMargin, 32000).chunk == 4096);
    }
    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    // dual-chunk eligibility geometry shared by tier lending and run_rows
    {
        Dims flash = d;
        flash.n_expert = 384;
        CHECK(dual_extra_bytes(flash, 0) == 0);
        CHECK(dual_extra_bytes(flash, -16) == 0);
        Dims stq = flash;
        stq.stq_dq_bytes = 256ull << 20;
        CHECK(dual_extra_bytes(stq, kMaxChunk) == 0);
        Dims no_nat = flash;
        no_nat.native_experts = false;
        CHECK(dual_extra_bytes(no_nat, kMaxChunk) == 0);
        const uint64_t d8 = dual_extra_bytes(flash, 8192);
        const uint64_t d16 = dual_extra_bytes(flash, kMaxChunk);
        CHECK(d8 > 0 && d8 < d16);
        CHECK(d16 < workspace_bytes(flash, kMaxChunk));

        std::vector<int> ratios(40, 4);
        for (int il = 20; il < 40; ++il) ratios[(size_t) il] = 1;
        const std::vector<int> eng{1, 14};
        CHECK(prompt_skip_layer(true, 40, ratios, eng) == 20);
        CHECK(prompt_skip_layer(false, 40, ratios, eng) == -1);
        CHECK(prompt_skip_layer(true, 40, ratios, {1, 20}) == -1);
        std::vector<int> r_bad = ratios;
        r_bad[25] = 4;
        CHECK(prompt_skip_layer(true, 40, r_bad, eng) == -1);
        CHECK(prompt_skip_layer(true, 40, std::vector<int>(40, 1), eng) == -1);

        const int yl = 20;
        const int cap = kMaxChunk;   // 16384 * 6 >= kAheadPairs
        const int64_t cut_margin = 20 * 127 + 128;   // far_below margin for (40-20) compressed layers at window 128
        // At rows_after = 0 cut_rel = total - cut_margin, so cut_rel >= cap iff total >= cap + cut_margin.
        const int64_t first_pair_min_tokens = cap + cut_margin;
        CHECK(first_pair_min_tokens >= cap + kDualMinChunkTokens);
        CHECK(dual_pair_shape_ok(flash, cap, cap, kDualMinChunkTokens, cap, yl));
        CHECK(!dual_pair_shape_ok(flash, cap, cap, kDualMinChunkTokens - 1, cap, yl));
        CHECK(!dual_pair_shape_ok(flash, cap, cap, kDualMinChunkTokens, cap - 1, yl));
        CHECK(!dual_pair_shape_ok(flash, cap, cap - 1, kDualMinChunkTokens, cap, yl));
        CHECK(!dual_pair_shape_ok(flash, 8192, 8192, 8192, 20000, yl));   // 8192*6 < kAheadPairs: no read-ahead budget
        CHECK(!dual_pair_shape_ok(flash, cap, cap, 4096, cap, -1));
        CHECK(!dual_pair_shape_ok(stq, cap, cap, 4096, cap, yl));
        const uint64_t d16_after = chunk_bytes(flash, cap, 511000) - workspace_bytes(flash, cap) + kMargin;
        CHECK(dual_enable_free_bytes(flash, cap, d16_after, kMargin) == d16 + ahead_bytes(flash) + kMargin);
        CHECK(dual_enable_free_bytes(flash, cap, d16_after + (512ull << 20), kMargin) ==
              d16 + d16_after + (512ull << 20));
        CHECK(dual_enable_free_bytes(stq, cap, d16_after, kMargin) == 0);
        // Session's conservative cut_rel at rows_after = 0 uses first_pair_min_tokens
        CHECK(first_pair_min_tokens - cut_margin >= cap);
        CHECK(first_pair_min_tokens - 1 - cut_margin < cap);
    }
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the reserve starts at exactly kAheadPairs: one prompt token below it, the larger chunk still fits
    {
        Dims e = d;
        e.n_used = 8;
        const uint64_t budget = workspace_bytes(e, 8192) + kMargin;
        CHECK(plan_chunk(e, budget, kMargin, 6249).chunk == 8192);
        CHECK(plan_chunk(e, budget, kMargin, 6250).chunk == 4096);
    }
    // An STQ/EXL3 pack never starts the MMQ read-ahead ring: ahead_bytes is 0 (for both tier_reserve and chunk_bytes),
    // while MMQ packs keep their full read-ahead reserve.
    {
        Dims s = d;
        s.stq_dq_bytes = 300ull << 20;
        s.native_experts = false;
        CHECK(ahead_bytes(d) == kAheadSlots * d.expert_blob_bytes * kStageExperts && ahead_bytes(d) > 0);
        CHECK(ahead_bytes(s) == 0);
        CHECK(chunk_bytes(s, 16384, kLong) == workspace_bytes(s, 16384));
        CHECK(chunk_bytes(s, (int) pairs_chunk, kLong) == workspace_bytes(s, (int) pairs_chunk));
        CHECK(plan_chunk(s, workspace_bytes(s, 16384) + kMargin, kMargin, kLong).chunk == 16384);
        CHECK(per_token_bytes(s) == per_token_bytes(d) + 2 * (uint64_t) d.n_embd - (uint64_t) d.n_embd * 36 / 32);
        // Mixed STQ + native packs skip the MMQ read-ahead ring too, while counting both kinds' staging buffers.
        Dims both = s;
        both.native_experts = true;
        CHECK(ahead_bytes(both) == 0);
        CHECK(chunk_bytes(both, 16384, kLong) == workspace_bytes(both, 16384));
        CHECK(fixed_bytes(both, 1024) - fixed_bytes(s, 1024) == 2 * (kStageExperts - 1) * d.expert_blob_bytes);
        CHECK(per_token_bytes(both) == per_token_bytes(s) + (uint64_t) d.n_embd * 36 / 32);
    }
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096 - 1024ull * a.n_embd * sizeof(float));
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    // Engram layer ordering: picture rows skip Engram completely (nothing staged or timed); text rows sort & filter by n_run
    {
        const std::vector<int> layers = {15, 1, -1, 25};
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/true).empty());
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/false) == (std::vector<size_t>{1, 0, 3}));
        CHECK(engram_layer_order(layers, 21, /*picture_rows=*/false) == (std::vector<size_t>{1, 0}));
        CHECK(engram_layer_order(layers, 10, /*picture_rows=*/false) == (std::vector<size_t>{1}));
        CHECK(engram_layer_order(layers, 1, /*picture_rows=*/false).empty());
        CHECK(engram_layer_order({}, 40, /*picture_rows=*/false).empty());
    }

    // Reopened chunk planning: cap at remaining tokens so short trailing chunks stay beside the warm VRAM tier
    {
        CHECK(plan_chunk_tokens(0, 10000, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 5904, 4096, true) == 5904);
        CHECK(plan_chunk_tokens(10000, 1808, 1808, false) == 1808);
        CHECK(plan_chunk_tokens(4500, 404, 404, false) == 404);
        CHECK(plan_chunk_tokens(4500, 34, 34, false) == 34);
        CHECK(plan_chunk_tokens(10000, 0, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(596, 4904, 4096, true) == 4904);
        CHECK(plan_chunk_tokens(596, 4096, 4096, false) == 4096);
        CHECK(plan_chunk_tokens(4500, 100, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 4096, true) == 4096);
        CHECK(plan_chunk_tokens(1000, 0, 4096, true) == 4096);
    }

    // STQ peer prefill load balancing: symmetric peer-heavy pulls largest-ne experts to main;
    // main-heavy hands smallest-ne RAM experts to peer; zero/invalid rates safely no-op.
    {
        const double link = 63.0e9, rows = 2.1e6;
        const uint64_t blob = 9500000ull;
        // 1) Peer holds 200 large experts, main has 0 VRAM / 80 RAM experts -> pulls largest-ne from peer
        std::vector<StqPeerItem> peer_heavy(200, {300, blob});
        for (size_t i = 0; i < 40; ++i) peer_heavy[i].rows = 800;
        std::vector<StqPeerItem> ram_light(80, {150, blob});
        const StqPeerSplit s1 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_heavy, ram_light);
        CHECK(s1.pull_from_peer > 0);
        CHECK(s1.give_from_ram == 0);
        // 2) Main holds 240 RAM experts, peer holds only 40 -> hands smallest-ne RAM experts to peer
        std::vector<StqPeerItem> peer_small(40, {180, blob});
        std::vector<StqPeerItem> ram_heavy(240, {220, blob});
        const StqPeerSplit s2 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s2.pull_from_peer == 0);
        CHECK(s2.give_from_ram > 0 && s2.give_from_ram < ram_heavy.size());
        // 3) Asymmetric weak peer (1/4 compute) receives fewer RAM experts than symmetric peer
        const StqPeerSplit s3 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, peer_small, ram_heavy);
        CHECK(s3.give_from_ram < s2.give_from_ram);
        // 4) Non-positive rates safely return 0 moves
        const StqPeerSplit s4 =
            plan_stq_peer_split(0.0, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s4.pull_from_peer == 0 && s4.give_from_ram == 0);
        // 5) Peer-side reduction: with VRAM-resident main + peer-heavy experts, pulls fewer than unreduced (P2P capped at [T])
        const StqPeerSplit s5_unred = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                          0.0, peer_heavy, {}, /*peer_reduce=*/false);
        const StqPeerSplit s5_red = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                        0.0, peer_heavy, {}, /*peer_reduce=*/true);
        CHECK(s5_red.pull_from_peer < s5_unred.pull_from_peer);
        // 6) Split-mode offload (empty peer_items, main-VRAM items with from_ram=false): offloads ~35-50% to idle partner
        std::vector<StqPeerItem> split_vram(384, {340, blob, /*from_ram=*/false});
        const StqPeerSplit s6 = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, {},
                                                    split_vram, /*peer_reduce=*/true);
        CHECK(s6.pull_from_peer == 0);
        CHECK(s6.give_from_ram > 100 && s6.give_from_ram < 250);
        // 7) Split-mode with weaker partner offloads fewer experts than symmetric partner
        const StqPeerSplit s7 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, {}, split_vram, /*peer_reduce=*/true);
        CHECK(s7.give_from_ram < s6.give_from_ram);
    }

    // STQ peer prefill reserve: covers at least the smallest chunk candidate's footprint + runtime slack + tier slack
    // across both uniform and mixed-rate v8 packs (issue #2622).
    {
        StqPeerDims sp;
        sp.n_embd = 5120;
        sp.n_ff = 1536;
        sp.max_tokens = kMaxChunk;
        sp.max_rows = (int64_t) kMaxChunk * 8;
        sp.max_blob_bytes = 10ull << 20;
        sp.fused_scratch_bytes = 2ull << 20;
        sp.fused_plan_bytes = 64;

        const uint64_t fp_min = stq_peer_footprint(sp, kStqPeerMinChunkRows);
        const uint64_t fp_max = stq_peer_footprint(sp, 2048);
        const uint64_t res = stq_peer_reserve_bytes(sp);
        CHECK(fp_min > (448ull << 20));   // the old flat 448 MiB constant was already smaller than footprint(512)
        CHECK(fp_max > fp_min);
        CHECK(res == fp_min + kStqPeerSlackBytes + kStqPeerTierSlackBytes);
        // After open_slots/allocator overhead up to kStqPeerTierSlackBytes, open()'s check still passes.
        CHECK(res - kStqPeerTierSlackBytes >= fp_min + kStqPeerSlackBytes);

        // Larger mixed-rate v8 blob grows the reserve by 2 * delta (double-buffered d_blob_[2]).
        StqPeerDims v8 = sp;
        v8.max_blob_bytes = 35ull << 20;
        CHECK(stq_peer_reserve_bytes(v8) - res == 2 * (v8.max_blob_bytes - sp.max_blob_bytes));

        // Optional peer-side reduction buffers grow footprint(with_acc=true) without changing the required reserve.
        const uint64_t fp_acc = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/true);
        const uint64_t acc_delta = (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 4 + 2 * (uint64_t) sp.max_rows * 4;
        CHECK(fp_acc == fp_min + acc_delta);
        CHECK(stq_peer_reserve_bytes(sp) == res);

        // FP16-only activation mode halves d_x_ and omits the FP32-only fused scratch/plan buffers.
        const uint64_t fp_f16 = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/false, /*fp16_x=*/true);
        const uint64_t f16_save =
            (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 2 + sp.fused_scratch_bytes + sp.fused_plan_bytes;
        CHECK(fp_min - fp_f16 == f16_save);

        // Tight peer VRAM geometry: 5120 x 2304, 16384-token chunk, 11 MiB max blob, with available peer VRAM slightly
        // below the FP32 512-row footprint + slack. Without fp16_x fallback open() declines; with allow_fp16_x=true it
        // opens at full 2048 chunk_rows without costing any peer decode slots.
        StqPeerDims ds = sp;
        ds.n_ff = 2304;
        ds.max_blob_bytes = 11ull << 20;
        const uint64_t avail_tight = 562ull << 20;
        const uint64_t ds_fp32_min = stq_peer_footprint(ds, kStqPeerMinChunkRows, false, false);
        CHECK(ds_fp32_min + kStqPeerSlackBytes > avail_tight);
        const StqPeerConfig no_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/false);
        CHECK(no_fb.chunk_rows == 0);
        const StqPeerConfig with_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(with_fb.chunk_rows == 2048);
        CHECK(!with_fb.with_acc);
        CHECK(with_fb.fp16_x);

        // When ample VRAM is free, FP32 d_x_ is still chosen (unchanged behavior).
        const StqPeerConfig ample = stq_peer_pick_config(ds, 1024ull << 20, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(ample.chunk_rows == 2048);
        CHECK(!ample.fp16_x);

        // With enable_reduce=true, keeps peer-side reduction via fp16_x when FP32+acc would spill over avail.
        const uint64_t fp_acc_f16 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/true);
        const uint64_t fp_acc_f32 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/false);
        CHECK(fp_acc_f16 < fp_acc_f32);
        const StqPeerConfig red_fb =
            stq_peer_pick_config(ds, fp_acc_f16 + kStqPeerSlackBytes, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(red_fb.chunk_rows == 512);
        CHECK(red_fb.with_acc);
        CHECK(red_fb.fp16_x);

        // Truly insufficient VRAM still declines cleanly.
        const StqPeerConfig oom = stq_peer_pick_config(ds, 128ull << 20, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(oom.chunk_rows == 0);

        // Invalid dimensions yield 0.
        StqPeerDims bad = sp;
        bad.max_tokens = 0;
        CHECK(stq_peer_footprint(bad, kStqPeerMinChunkRows) == 0);
        CHECK(stq_peer_reserve_bytes(bad) == 0);
        CHECK(stq_peer_pick_config(bad, 1024ull << 20, true, true).chunk_rows == 0);
    }

    // Shared short-prompt workspace reuse and AttnBatch cacheability boundaries.
    {
        CHECK(short_prefill_reusable(true, kShortChunk, 256));
        CHECK(short_prefill_reusable(true, kShortChunk, kShortChunk));
        // Prompts in (kShortChunk, kShortPrompt] chunk at kShortChunk and reuse the standing kShortChunk workspace.
        CHECK(short_prefill_reusable(true, kShortChunk, 1536));
        CHECK(short_prefill_reusable(true, kShortChunk, kShortPrompt));
        // A shrunk cached workspace reuses for smaller prompts and reallocates when a larger short chunk arrives.
        CHECK(short_prefill_reusable(true, 512, 256));
        CHECK(short_prefill_reusable(true, 512, 512));
        CHECK(!short_prefill_reusable(true, 512, 1024));
        CHECK(!short_prefill_reusable(true, 512, kShortPrompt));
        // Long prompts and empty/zero states never reuse.
        CHECK(!short_prefill_reusable(false, kShortChunk, 512));
        CHECK(!short_prefill_reusable(true, 0, 256));
        CHECK(!short_prefill_reusable(true, kShortChunk, 0));

        CHECK(!attn_batch_cacheable(0));
        CHECK(!attn_batch_cacheable(-1));
        CHECK(attn_batch_cacheable(256));
        CHECK(attn_batch_cacheable(kShortChunk));
        CHECK(!attn_batch_cacheable(kShortChunk + 1));
        CHECK(!attn_batch_cacheable(kMaxChunk));
    }

    // One split card can still have a peer. A single STQ layer rules out the whole mixed pack.
    CHECK(adaptive_cpu_allowed(1, false, false, false, 0));
    CHECK(adaptive_cpu_allowed(1, false, false, false, 2));
    CHECK(!adaptive_cpu_allowed(1, true, false, false, 2));
    CHECK(!adaptive_cpu_allowed(1, false, true, false, 2));
    CHECK(!adaptive_cpu_allowed(2, false, false, false, 2));
    CHECK(!adaptive_cpu_allowed(1, false, false, true, 2));
    CHECK(!adaptive_cpu_allowed(1, false, false, false, 1));

    // STQ/EXL3 routed-path CPU share: the gate is its own predicate (adaptive_cpu_allowed's !has_stq rule stays for
    // the MMQ path): one card, no second card, not reproducible, a real pool.
    CHECK(stq_cpu_share_allowed(1, false, false, 0));
    CHECK(stq_cpu_share_allowed(1, false, false, 2));
    CHECK(!stq_cpu_share_allowed(1, true, false, 2));
    CHECK(!stq_cpu_share_allowed(2, false, false, 2));
    CHECK(!stq_cpu_share_allowed(1, false, true, 2));
    CHECK(!stq_cpu_share_allowed(1, false, false, 1));

    // plan_stq_cpu_share: only pinned-RAM experts are candidates (ascending rows, id tiebreak); work prices the distinct
    // tokens each candidate needs beyond the earlier ones; main_rows/main_bytes carry the rest of the active set.
    {
        const int n_used = 6, T = 16;
        const std::vector<StqShareExpert> active = {
            {0, 900, 9000000ull, /*dev=*/true, false, false},
            {1, 10, 9000000ull, false, true, false},
            {2, 4, 8000000ull, false, true, false},
            {3, 10, 10000000ull, false, true, false},
            {4, 300, 9500000ull, false, false, false},   // file-backed
            {5, 50, 9200000ull, false, false, true},     // peer card's
        };
        std::vector<std::vector<int32_t>> by((size_t) 6);
        by[0] = {0, 6};
        by[1] = {0, 6, 12};       // tokens 0, 1, 2
        by[2] = {6, 60};          // tokens 1, 10
        by[3] = {12, 18, 12};     // tokens 2, 3, 2
        by[4] = {18, 24};
        by[5] = {30, 36};
        const StqSharePlan plan = plan_stq_cpu_share(active, by, n_used, T);
        CHECK(plan.order == (std::vector<int>{2, 1, 3}));
        CHECK(plan.work.size() == 3);
        if (plan.work.size() == 3) {
            CHECK(plan.work[0].pairs == 2 && plan.work[0].new_inputs == 2);
            CHECK(plan.work[1].pairs == 3 && plan.work[1].new_inputs == 2);   // token 1 already seen in id 2
            CHECK(plan.work[2].pairs == 3 && plan.work[2].new_inputs == 1);   // token 2 seen; the duplicate counted once
        }
        CHECK(plan.main_rows == 1250);
        CHECK(plan.main_bytes == 9.5e6);
        CHECK(plan.blob == (8.0e6 + 9.0e6 + 1.0e7) / 3.0);
        for (int id : plan.order) CHECK(id != 0 && id != 4 && id != 5);

        const double row_b = 5120.0 * 4.0;
        const StqSharePlan empty = plan_stq_cpu_share({}, {}, n_used, T);
        CHECK(empty.order.empty() && empty.work.empty() && empty.blob == 0.0);
        CpuPrefillRates no_rates;
        CHECK(cpu_prefill_take(no_rates, empty.work, empty.main_rows, empty.main_bytes, empty.blob, row_b, row_b,
                               kCpuShareRows, false, 8) == 0);
        const std::vector<StqShareExpert> no_pinned = {
            {0, 900, 9000000ull, true, false, false},
            {4, 300, 9500000ull, false, false, false},
            {5, 50, 9200000ull, false, false, true},
        };
        const StqSharePlan none = plan_stq_cpu_share(no_pinned, by, n_used, T);
        CHECK(none.order.empty() && none.blob == 0.0 && none.main_rows == 1250);

        // Pricing: ~113 pinned candidates (rows 1..24 then 32..120) plus one file-backed expert. The link-bound rate
        // set takes the cheap head and leaves the expensive tail; a slow CPU takes nothing.
        std::vector<int> row_list;
        for (int r = 1; r <= 24; ++r) row_list.push_back(r);
        for (int r = 32; r <= 120; ++r) row_list.push_back(r);
        std::vector<StqShareExpert> many;
        std::vector<std::vector<int32_t>> many_by(row_list.size() + 1);
        for (size_t e = 0; e < row_list.size(); ++e) {
            const int rows = row_list[e];
            many.push_back({(int) e, rows, 9000000ull, false, true, false});
            for (int t = 0; t < rows; ++t) many_by[e].push_back(t * n_used);
        }
        const int file_id = (int) row_list.size();
        many.push_back({file_id, 4000, 9000000ull, false, false, false});
        many_by[(size_t) file_id] = {0, 6, 12};
        const StqSharePlan mp = plan_stq_cpu_share(many, many_by, n_used, /*T=*/128);
        CHECK((int) mp.order.size() == (int) row_list.size());
        CpuPrefillRates r;
        r.link0 = 28.4e9;
        r.rows0 = 2.5e6;
        r.batch_base_s = 170e-6;
        r.batch_row_s = 6e-6;
        r.quant_tok_s = 0.2e-6;
        r.max_t = 8;
        const int take = cpu_prefill_take(r, mp.work, mp.main_rows, mp.main_bytes, mp.blob, row_b, row_b,
                                          kCpuShareRows, false, /*small_rows=*/8);
        CHECK(take > 0 && take < (int) mp.order.size());
        CpuPrefillRates slow = r;
        slow.batch_base_s = 50e-3;
        CHECK(cpu_prefill_take(slow, mp.work, mp.main_rows, mp.main_bytes, mp.blob, row_b, row_b, kCpuShareRows,
                               false, /*small_rows=*/8) == 0);

        // Budgeted STQ take: budget clamps from the measured GPU span; the take is the longest ascending-rows prefix
        // whose priced pool makespan fits the budget and the row cap.
        CHECK(stq_cpu_share_budget(0.0) == 0.020);
        CHECK(stq_cpu_share_budget(0.010) == 0.012);
        CHECK(stq_cpu_share_budget(0.040) == 0.030);
        CHECK(stq_cpu_share_budget(0.200) == 0.050);
        // The flag-explicit form equals the defaulted rule: factor 0.75, clamp 12-50 ms, no override.
        CHECK(stq_cpu_share_budget(0.040, 0.75, 12 / 1000.0, 50 / 1000.0, 0.0) == 0.75 * 0.040);
        CHECK(stq_cpu_share_budget(0.0, 0.75, 12 / 1000.0, 50 / 1000.0, 0.0) == 0.020);
        // A custom factor scales the derived budget; custom clamps bound it from below and above.
        CHECK(stq_cpu_share_budget(0.040, 0.5, 12 / 1000.0, 50 / 1000.0, 0.0) == 0.020);
        CHECK(stq_cpu_share_budget(0.040, 0.5, 25 / 1000.0, 50 / 1000.0, 0.0) == 0.025);
        CHECK(stq_cpu_share_budget(0.200, 0.75, 12 / 1000.0, 40 / 1000.0, 0.0) == 0.040);
        // A fixed budget overrides the rule, with or without a span, and is not clamped.
        CHECK(stq_cpu_share_budget(0.040, 0.75, 0.012, 0.050, 0.030) == 0.030);
        CHECK(stq_cpu_share_budget(0.0, 0.75, 0.012, 0.050, 0.030) == 0.030);
        CHECK(stq_cpu_share_budget(0.040, 0.75, 0.012, 0.050, 0.060) == 0.060);

        CpuPrefillRates hr;
        hr.link0 = 30e9;
        hr.batch_base_s = 2e-4;
        hr.batch_row_s = 1e-5;
        hr.quant_tok_s = 0.0;
        hr.max_t = 8;
        const double xb = 20480.0;
        std::vector<CpuExpertRows> hw;
        for (int i = 0; i < 39; ++i) hw.push_back({1, 1});
        for (int i = 0; i < 10; ++i) hw.push_back({12, 10});
        for (int i = 0; i < 10; ++i) hw.push_back({60, 50});
        const double c4 = stq_cpu_share_cost_s(hr, hw, stq_cpu_share_take(hr, hw, xb, 100000, 0.004, hw.size()), xb);
        const int take4 = stq_cpu_share_take(hr, hw, xb, 100000, 0.004, hw.size());
        CHECK(take4 > 0 && take4 < (int) hw.size());
        CHECK(c4 <= 0.004);
        CHECK(stq_cpu_share_cost_s(hr, hw, take4 + 1, xb) > 0.004);
        const int take30 = stq_cpu_share_take(hr, hw, xb, 100000, 0.030, hw.size());
        CHECK(take30 > take4);
        const double c30 = stq_cpu_share_cost_s(hr, hw, take30, xb);
        CHECK(c30 <= 0.030);
        CHECK(stq_cpu_share_cost_s(hr, hw, take30 + 1, xb) > 0.030);
        CHECK(stq_cpu_share_take(hr, hw, xb, 45, 1.0, hw.size()) == 39);   // 39 pairs of smalls; the 12-row next exceeds 45
        CHECK(stq_cpu_share_take(hr, hw, xb, 100000, 1.0, 3) <= 3);
        CHECK(stq_cpu_share_take(hr, hw, xb, 100000, 1.0, 0) == 0);
        CpuPrefillRates hr_bad = hr;
        hr_bad.link0 = 0.0;
        CHECK(stq_cpu_share_take(hr_bad, hw, xb, 100000, 1.0, hw.size()) == 0);
        hr_bad = hr;
        hr_bad.max_t = 0;
        CHECK(stq_cpu_share_take(hr_bad, hw, xb, 100000, 1.0, hw.size()) == 0);
        hr_bad = hr;
        hr_bad.batch_base_s = 0.0;
        hr_bad.batch_row_s = 0.0;
        CHECK(stq_cpu_share_take(hr_bad, hw, xb, 100000, 1.0, hw.size()) == 0);
        CHECK(stq_cpu_share_take(hr, hw, xb, 100000, 0.0, hw.size()) == 0);
        CHECK(stq_cpu_share_take(hr, hw, xb, 100000, 1e-12, hw.size()) == 0);

        // Widening control on a 3/16/60-row mix with link-bound rates and a 0.052 s span: the 0.039 s budget reaches
        // past the old <=8-row head into the 9-24-row bucket and stops on the priced makespan.
        CpuPrefillRates w2;
        w2.link0 = 28.4e9;
        w2.batch_base_s = 1.902e-4;
        w2.batch_row_s = 1.35e-5;
        w2.quant_tok_s = 4.7e-7;
        w2.max_t = 8;
        std::vector<CpuExpertRows> w2w;
        for (int i = 0; i < 40; ++i) w2w.push_back({3, 3});
        for (int i = 0; i < 10; ++i) w2w.push_back({16, 15});
        for (int i = 0; i < 10; ++i) w2w.push_back({60, 55});
        const double w2_budget = stq_cpu_share_budget(0.052);
        CHECK(w2_budget == 0.039);
        const int take_w2 = stq_cpu_share_take(w2, w2w, xb, 12288, w2_budget, w2w.size());
        CHECK(take_w2 > 40);
        CHECK(stq_cpu_share_cost_s(w2, w2w, take_w2, xb) <= w2_budget);
        CHECK(stq_cpu_share_cost_s(w2, w2w, take_w2 + 1, xb) > w2_budget);
    }

    // CPU+GPU prefill pricing
    {
        CpuPrefillRates r;
        r.link0 = 56e9;
        r.rows0 = 2.5e6;
        r.batch_base_s = 60e-6;
        r.batch_row_s = 12e-6;
        r.quant_tok_s = 0.2e-6;
        r.max_t = 8;

        const double blob = 8.0e6;
        const double row_b = 5120.0 * 4.0;

        // 1. PCIe-bound routed chunk (T=1024, 159 RAM experts sorted ascending by row count): CPU takes a meaningful share.
        std::vector<CpuExpertRows> ram_short(159);
        for (int i = 0; i < 159; ++i) ram_short[(size_t) i] = {4 + i / 6, 4};
        const int take_short = cpu_prefill_take(r, ram_short, /*main_rows=*/4000, /*main_bytes=*/0.0, blob,
                                                row_b, row_b, /*max_cpu_rows=*/12288, false);
        CHECK(take_short >= 30 && take_short <= 100);

        // 2. Larger routed chunk (T=4096, more rows per expert): CPU takes fewer experts than T=1024.
        std::vector<CpuExpertRows> ram_4k(159);
        for (int i = 0; i < 159; ++i) ram_4k[(size_t) i] = {20 + i / 2, 20};
        const int take_4k = cpu_prefill_take(r, ram_4k, /*main_rows=*/15000, /*main_bytes=*/0.0, blob,
                                             row_b, row_b, /*max_cpu_rows=*/12288, false);
        CHECK(take_4k >= 10 && take_4k < take_short);

        // 3. Very slow CPU yields 0 (never stalls GPU).
        CpuPrefillRates slow = r;
        slow.batch_base_s = 50e-3;
        CHECK(cpu_prefill_take(slow, ram_short, 4000, 0.0, blob, row_b, row_b, 12288) == 0);

        // 4. Hard max_cpu_rows cap is strictly respected.
        const int take_cap = cpu_prefill_take(r, ram_short, 4000, 0.0, blob, row_b, row_b, /*max_cpu_rows=*/30);
        int64_t sum_cap = 0;
        for (int i = 0; i < take_cap; ++i) sum_cap += ram_short[(size_t) i].pairs;
        CHECK(sum_cap <= 30 && take_cap > 0);

        // 5. keep_one_gpu prevents taking all experts when every used expert is in RAM.
        std::vector<CpuExpertRows> all_ram(4, {1, 1});
        CHECK(cpu_prefill_take(r, all_ram, 0, 0.0, blob, row_b, row_b, 12288, /*keep_one_gpu=*/true) <= 3);
        std::vector<CpuExpertRows> single_ram(1, {1, 1});
        CHECK(cpu_prefill_take(r, single_ram, 0, 0.0, blob, row_b, row_b, 12288, /*keep_one_gpu=*/true) == 0);

        // 6. Serialized return H2D prevents offloading when GPU is compute-bound and return bytes exceed saved GPU compute.
        CpuPrefillRates fast_gpu = r;
        fast_gpu.rows0 = 1.0e7;
        std::vector<CpuExpertRows> ram_heavy(10, {500, 400});
        CHECK(cpu_prefill_take(fast_gpu, ram_heavy, /*main_rows=*/200000, /*main_bytes=*/0.0, blob,
                               row_b, row_b * 16.0, 12288) == 0);

        // With expensive input quantization the second expert fits only if it reuses the first token.
        CpuPrefillRates shared = r;
        shared.quant_tok_s = 85e-6;
        shared.batch_base_s = 10e-6;
        CHECK(cpu_prefill_take(shared, {{1, 1}, {1, 0}}, 1, 0, blob, row_b, row_b, 2) == 2);
        CHECK(cpu_prefill_take(shared, {{1, 1}, {1, 1}}, 1, 0, blob, row_b, row_b, 2) == 1);

        // 7. Compute-bound large chunk (PCIe bytes already hidden behind GPU compute): heavy experts return 0 even
        // with small_rows enabled, while cold small-row RAM experts offload up to half of t_gpu and stop before heavy ones.
        std::vector<CpuExpertRows> ram_8k(149, {120, 40});
        CHECK(cpu_prefill_take(r, ram_8k, /*main_rows=*/28400, /*main_bytes=*/0.0, /*blob=*/3.5e6,
                               row_b, row_b, 12288, false, /*small_rows=*/8) == 0);
        std::vector<CpuExpertRows> ram_8k_mixed;
        for (int i = 0; i < 20; ++i) ram_8k_mixed.push_back({3, 3});
        for (int i = 0; i < 80; ++i) ram_8k_mixed.push_back({120, 40});
        CHECK(cpu_prefill_take(r, ram_8k_mixed, /*main_rows=*/40000, /*main_bytes=*/0.0, blob,
                               row_b, row_b, 12288, false, /*small_rows=*/0) == 0);
        CHECK(cpu_prefill_take(r, ram_8k_mixed, /*main_rows=*/40000, /*main_bytes=*/0.0, blob,
                               row_b, row_b, 12288, false, /*small_rows=*/8) == 20);
        CHECK(cpu_prefill_take(slow, ram_8k_mixed, /*main_rows=*/40000, /*main_bytes=*/0.0, blob,
                               row_b, row_b, 12288, false, /*small_rows=*/8) == 0);

        // 8. Invalid rates return 0 cleanly.
        CpuPrefillRates bad{};
        CHECK(cpu_prefill_take(bad, ram_short, 4000, 0.0, blob, row_b, row_b, 12288) == 0);
    }

    {   // the copy-ahead choice of a layer and the bytes of its buffer
        const std::vector<uint32_t> rows = {0, 5, 9, 5, 0, 0, 7, 0};          // experts 1..3 and 6 had rows last chunk
        const std::vector<int> tier_order = {7, 6, 5, 4, 3, 2, 1, 0};         // the tier's order of use
        const std::vector<uint8_t> ram = {1, 1, 0, 1, 1, 0, 1, 1};            // 2 is on a card, 5 on the file
        const auto ram_only = [&](int e) { return ram[(size_t) e] != 0; };
        const auto ranked = [&](int r) { return tier_order[(size_t) r]; };
        // seen first, most rows first (2 is skipped: a card holds it), a tie to the lower id; then the tier's order
        CHECK((stq_ahead_pick(rows, 8, ram_only, ranked) == std::vector<int>{6, 1, 3, 7, 4, 0}));
        CHECK((stq_ahead_pick(rows, 2, ram_only, ranked) == std::vector<int>{6, 1}));      // the cap cuts the seen ones
        CHECK((stq_ahead_pick(rows, 4, ram_only, ranked) == std::vector<int>{6, 1, 3, 7}));
        CHECK(stq_ahead_pick(rows, 0, ram_only, ranked).empty());
        CHECK(stq_ahead_pick(rows, 8, [](int) { return false; }, ranked).empty());       // nothing in RAM only
        const std::vector<uint32_t> none(8, 0);                                            // a first chunk: the tier's order alone
        CHECK((stq_ahead_pick(none, 3, ram_only, ranked) == std::vector<int>{7, 6, 4}));
        CHECK((stq_ahead_pick(rows, 8, ram_only, [](int) { return 99; }) == std::vector<int>{6, 1, 3}));   // an id out of range is left
        // the count: half the buffer on a prompt's first chunk, all of it after, an expert for every 32 rows at most
        CHECK(stq_ahead_count(4096, false) == kStqAhead / 2 && stq_ahead_count(16384, false) == kStqAhead / 2);
        CHECK(stq_ahead_count(16384, true) == kStqAhead && stq_ahead_count(4096, true) == kStqAhead);
        CHECK(stq_ahead_count(2048, false) == 64 && stq_ahead_count(2048, true) == 64 && stq_ahead_count(3072, true) == 96);
        CHECK(stq_ahead_count(kStqAheadFrom, true) == kStqAheadFrom / 32);
        // of those, what the link brings in the time measured: 0.8 of 0.004 ms a row at half a millisecond a copy
        CHECK(stq_ahead_fit(64, 2048, 0.004, 0.5) == 13 && stq_ahead_fit(64, 8192, 0.004, 0.5) == 52);
        CHECK(stq_ahead_fit(64, 16384, 0.004, 0.5) == 64);                                     // never over the cap
        CHECK(stq_ahead_fit(64, 2048, 0, 0) == 8 && stq_ahead_fit(64, 2048, 0, 0.5) == 1);     // nothing measured; no time at all
        CHECK(stq_ahead_fit(0, 2048, 0.004, 0.5) == 0);
        Dims sd;
        sd.native_experts = false;
        sd.stq_dq_bytes = 1;
        sd.expert_blob_bytes = 7ull << 20;
        CHECK(stq_ahead_bytes(sd, kStqAheadFrom) == (uint64_t) kStqAhead * sd.expert_blob_bytes);
        CHECK(stq_ahead_bytes(sd, kStqAheadFrom - 1) == 0);   // a short workspace has none
        Dims nd = sd;
        nd.native_experts = true;                              // some layer runs the MMQ products: none
        CHECK(stq_ahead_bytes(nd, kMaxChunk) == 0);
        CHECK(workspace_bytes(sd, kMaxChunk) == fixed_bytes(sd, kMaxChunk) + per_token_bytes(sd) * (uint64_t) kMaxChunk);   // no plan counts the buffer
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
