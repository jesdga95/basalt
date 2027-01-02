// --expert-profile-save's profile - rank_learned_profile's order (resident first, then the counted routing, then
// the profile the engine started from) and write_expert_profile's file, byte for byte the profile format,
// read back by read_expert_profile.  CPU only: no device is touched.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/profile_learning.hpp"
#include "basalt/platform/clock.hpp"
#include "tier_profile.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    {
        const std::vector<int32_t> prior_order = {4, 3, 0, 2, 1, 5};
        const uint64_t bytes[] = {16, 16, 32, 32, 16, 32};
        const uint64_t counts[] = {2, 9, 6, 0, 2, 6};
        auto order = prior_order;
        basalt::core::rank_by_lookups(order, counts, [&](int e) { return bytes[e]; });
        check(order == std::vector<int32_t>{1, 2, 4, 5, 0, 3}, "equal-size experts by lookups, prior order on ties");
        for (size_t i = 0; i < order.size(); ++i)
            check(bytes[order[i]] == bytes[prior_order[i]], "prefix budgets preserved");
        const uint64_t cold[6] = {};
        basalt::core::rank_by_lookups(order, cold, [](int) { return 16; });
        check(order == std::vector<int32_t>{1, 2, 4, 5, 0, 3}, "cold restart preserves the saved ranking");
    }
    using Pair = std::pair<int32_t, int32_t>;
    const int64_t L = 3, E = 4;   // 12 pairs, index = layer * 4 + expert
    std::vector<uint8_t> resident(12, 0);
    resident[5] = 1;              // (1, 1)
    resident[2] = 1;              // (0, 2)
    std::vector<double> heat(12, 0.0);
    heat[2] = 1.0;
    heat[5] = 7.0;
    heat[11] = 9.0;               // (2, 3): the hottest, but not resident
    heat[0] = 3.0;
    const std::vector<Pair> prior = {{2, 0}, {1, 3}, {0, 1}};   // a profile that ranks three pairs
    const std::vector<Pair> r = basalt::core::rank_learned_profile(L, E, resident, heat, prior);
    check(r.size() == 12, "every pair is ranked");
    const std::vector<Pair> head = {{1, 1}, {0, 2}, {2, 3}, {0, 0}, {2, 0}, {1, 3}, {0, 1}, {0, 3}};
    for (size_t i = 0; i < head.size() && i < r.size(); ++i)
        check(r[i] == head[i], "resident by heat, then the rest by heat, then the prior, then the index");
    // no counts at all: the resident ones, then the prior's order
    const std::vector<Pair> r0 = basalt::core::rank_learned_profile(L, E, resident, {}, prior);
    check(r0.size() == 12 && r0[0] == Pair(0, 2) && r0[1] == Pair(1, 1) && r0[2] == Pair(2, 0) &&
          r0[3] == Pair(1, 3) && r0[4] == Pair(0, 1) && r0[5] == Pair(0, 0), "without heat: resident, then prior");

    namespace fs = std::filesystem;
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = "profile_save_test_" + std::to_string(id);
    if (!fs::create_directory(dir)) return 1;
    const auto model = fs::absolute(dir / "model.tmp").string();
    const std::string sentinel = "disposable model bytes";
    std::ofstream(model, std::ios::binary) << sentinel;
    auto unchanged = [&] {
        std::ifstream in(model, std::ios::binary);
        check(std::string(std::istreambuf_iterator<char>(in), {}) == sentinel, "model bytes unchanged");
    };
    const std::string path = (dir / "learned.bin").string();
    std::string err;
    auto refuse = [&](const std::string& output) {
        check(!basalt::core::check_profile_save_path(output, model, err), "load refuses model alias");
        check(!basalt::core::write_expert_profile(output, model, L, E, r, err), "save refuses model alias");
        unchanged();
    };
    refuse((dir / "model.tmp").string());
    refuse((dir / "model").string());
    check(basalt::core::check_profile_save_path(path, model, err), "absent output and temporary file allowed");
    for (const auto& alias : {path, path + ".tmp"}) {
        fs::create_hard_link(model, alias);
        refuse(path);
        check(fs::equivalent(model, alias), "refused save preserves hard link");
        fs::remove(alias);
    }
    check(!basalt::core::check_profile_save_path(path, model + ".missing", err), "missing model refused");
    check(basalt::core::write_expert_profile(path, model, L, E, r, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    // the profile format's bytes for the same ranking
    std::vector<uint8_t> want;
    auto u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (v >> (8 * b))); };
    auto u16 = [&](uint32_t v) { want.push_back((uint8_t) v); want.push_back((uint8_t) (v >> 8)); };
    for (uint32_t v : {1u, 3u, 4u, 12u, 12u}) u32(v);
    for (const Pair& p : r) { u16((uint32_t) p.first); u16((uint32_t) p.second); }
    std::vector<int32_t> table(12, -1);
    for (size_t i = 0; i < r.size(); ++i) table[(size_t) (r[i].first * E + r[i].second)] = (int32_t) i;
    for (int32_t v : table) u32((uint32_t) v);
    std::vector<uint8_t> got(want.size() + 1);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        got.resize(std::fread(got.data(), 1, got.size(), f));
        std::fclose(f);
    }
    check(got == want, "the file is the profile format, byte for byte");
    std::vector<Pair> back;
    int64_t slots = 0;
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r && slots == 12,
          "read back by the loader");
    // a second save replaces the first (the rename over an existing file)
    std::ofstream(path + ".tmp") << "stale";
    check(basalt::core::write_expert_profile(path, model, L, E, r0, err), "distinct existing paths allowed");
    unchanged();
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r0, "replaced");
    check(!basalt::core::write_expert_profile(path, model, L, E, {{3, 0}}, err), "a pair out of range is refused");
    check(!basalt::core::write_expert_profile(path, model, L, E, {{1, 2}, {1, 2}}, err), "a duplicate pair is refused");
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r0,
          "a refused save keeps the file");
    // Corrupt profiles: duplicate pairs, n_ranked > n_layers * n_expert, and invalid geometry are refused without clobbering `back`.
    {
        const std::vector<Pair> saved_back = back;
        const int64_t saved_slots = slots;
        auto write_raw = [&](const std::string& p, const std::vector<uint32_t>& hdr, const std::vector<Pair>& pairs) {
            std::vector<uint8_t> bytes;
            auto pu32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back((uint8_t) (v >> (8 * b))); };
            auto pu16 = [&](uint32_t v) { bytes.push_back((uint8_t) v); bytes.push_back((uint8_t) (v >> 8)); };
            for (uint32_t v : hdr) pu32(v);
            for (const Pair& pr : pairs) { pu16((uint32_t) pr.first); pu16((uint32_t) pr.second); }
            if (std::FILE* f = std::fopen(p.c_str(), "wb")) {
                std::fwrite(bytes.data(), 1, bytes.size(), f);
                std::fclose(f);
            }
        };
        const std::string dup_path = (dir / "dup.bin").string();
        write_raw(dup_path, {1u, 3u, 4u, 2u, 2u}, {{1, 2}, {1, 2}});
        check(!basalt::core::read_expert_profile(basalt::core::FileRange(dup_path), L, E, back, slots, err) &&
                  back == saved_back && slots == saved_slots,
              "duplicate pair in expert profile is refused without clobbering output");

        const std::string over_path = (dir / "over.bin").string();
        std::vector<Pair> thirteen(13, {0, 0});
        write_raw(over_path, {1u, 3u, 4u, 13u, 13u}, thirteen);
        check(!basalt::core::read_expert_profile(basalt::core::FileRange(over_path), L, E, back, slots, err) &&
                  back == saved_back && slots == saved_slots,
              "n_ranked > n_layers * n_expert is refused");

        check(!basalt::core::read_expert_profile(basalt::core::FileRange(path), 0, E, back, slots, err) &&
                  back == saved_back && slots == saved_slots,
              "invalid model expert geometry is refused");
        const std::string truncated_path = (dir / "truncated.bin").string();
        write_raw(truncated_path, {1u, 3u, 4u, 12u, 12u}, {{1, 2}});
        check(!basalt::core::read_expert_profile(basalt::core::FileRange(truncated_path), L, E, back, slots, err) &&
                  back == saved_back && slots == saved_slots,
              "a truncated ranked list is refused without clobbering output");
    }

    // periodic interval check (short --expert-profile-save-every) and in-flight residency overlay
    {
        using Clock = std::chrono::steady_clock;
        namespace qs = basalt::models::qwen4exp::serve;
        const auto t0 = Clock::now();
        check(!qs::profile_save_due(false, 0.0001, t0, t0 + std::chrono::milliseconds(50)),
              "disabled profile save never triggers");
        check(!qs::profile_save_due(true, 0.0, t0, t0 + std::chrono::hours(1)),
              "zero interval stays exit-only");
        check(!qs::profile_save_due(true, 0.001, t0, t0 + std::chrono::milliseconds(10)),
              "save waits for short interval to elapse");
        check(qs::profile_save_due(true, 0.0001, t0, t0 + std::chrono::milliseconds(10)),
              "save fires once short interval elapses");

        struct FakeSwap { int32_t layer, in, out, lout; };
        // host_res has (0,2) and (1,1) resident
        std::vector<int32_t> host_res(12, basalt::core::kNotResident);
        host_res[2] = 0;
        host_res[5] = 1;

        // xq_stage == 1: (0,2) is being evicted for hot (2,3)
        const std::vector<FakeSwap> s1 = {{2, 3, 2, 0}};
        const auto res1 = qs::profile_residency(E, host_res, {}, 1, s1, {}, {}, 0);
        check(res1[2] == 0 && res1[5] == 1 && res1[11] == 1,
              "stage 1 clears evicted victim and marks incoming resident");

        // xq_stage == 2: victim already cleared from host_res; (2,3) succeeded, (0,0) copy failed; (1,3) returning via loan
        std::vector<int32_t> host_res2(12, basalt::core::kNotResident);
        host_res2[5] = 1;
        const std::vector<FakeSwap> s2 = {{2, 3, 2, 0}, {0, 0, 1, 0}};
        const std::vector<uint8_t> ok2 = {1, 0};
        const std::vector<std::pair<int32_t, int32_t>> loans = {{5, 1}, {7, 2}};
        const auto res2 = qs::profile_residency(E, host_res2, {{1, 3}}, 2, s2, ok2, loans, 1);
        check(res2[11] == 1 && res2[0] == 0 && res2[7] == 1 && res2[1] == 1 && res2[5] == 1,
              "stage 2 keeps successful xq arrival, skips failed copy, overlays pending and unpublished loans");
        const auto ranked2 = basalt::core::rank_learned_profile(L, E, res2, heat, prior);
        check(!ranked2.empty() && ranked2[0] == Pair(2, 3),
              "in-flight xq hot expert ranks ahead of colder resident experts");
    }

    // Multi-layer restart round-trip (29 layers x 8 experts, matching Mistral 5 trunk + MTP tail slice semantics).
    {
        const int64_t ML = 29, ME = 8;
        std::vector<Pair> m_pairs;
        for (int l = 0; l < ML; ++l) {
            std::vector<int32_t> ord = {3, 1, 2, 0, 4, 5, 6, 7};
            uint64_t cnt[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            if (l == 28) std::memset(cnt, 0, sizeof(cnt));   // untouched tail drafter layer keeps startup order
            basalt::core::rank_by_lookups(ord, cnt, [](int) { return 64ull; });
            for (int32_t e : ord) m_pairs.emplace_back(l, e);
        }
        const std::string mpath = (dir / "m5_learned.prof").string();
        std::string merr;
        check(basalt::core::write_expert_profile(mpath, model, ML, ME, m_pairs, merr), "29-layer learned profile written");
        std::vector<Pair> m_back;
        int64_t m_slots = 0;
        check(basalt::core::read_expert_profile(basalt::core::FileRange(mpath), ML, ME, m_back, m_slots, merr) &&
                  m_back == m_pairs,
              "29-layer learned profile reloads identically on restart");
        std::vector<int32_t> rank_full, rank_trunk;
        check(basalt::core::build_expert_rank(m_back, ML, 0, ML, ME, rank_full, merr) &&
                  rank_full[0] == 7 && rank_full[28 * ME] == 3 && rank_full[28 * ME + 3] == 0,
              "full-model reload puts hottest trunk expert first and preserves untouched tail layer");
        check(basalt::core::build_expert_rank(m_back, ML, 0, 28, ME, rank_trunk, merr) &&
                  rank_trunk[0] == 7 && rank_trunk[27 * ME + 0] == 7,
              "trunk-only slice (--spec 0) reloads learned trunk order from 29-layer saved file");
    }

    std::filesystem::remove_all(dir);
    if (fails == 0) std::puts("expert_profile_save_test: OK");
    return fails == 0 ? 0 : 1;
}
