// Concurrent file visits using the synthetic pack in expert_tier_grow_test.cpp.
#pragma once

static void check_visits(core::ExpertTier& tier, const std::vector<uint8_t>& data, uint64_t blob) {
    std::string err;
    const auto same = [&](int l, int e) {
        const uint8_t* got = tier.host_blob(l, e);
        return got && std::memcmp(got, data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0;
    };
    // a whole visit: the experts it read, or -1 when one did not have its bytes
    const auto visit = [&](int l, const int32_t* ids, int n) {
        bool reading[kExperts], landed[kExperts];
        std::string why;
        if (!tier.visit(l, ids, n, reading, why)) return -1;
        bool good = true;
        const int reads = (int) std::count(reading, reading + n, true);
        for (int i = 0; i < n; ++i) landed[i] = !reading[i];
        int more = 0;
        do {
            for (int i = 0; i < n; ++i) good = good && (!landed[i] || same(l, ids[i]));
            more = tier.next_landed(reading, landed, n, why);
        } while (more > 0);
        for (int i = 0; i < n; ++i) good = good && same(l, ids[i]);
        return good && more == 0 ? reads : -1;
    };

    // The experts visited longest ago give up their places. A lookup reads nothing and counts what a visit read once.
    core::ExpertTier::Lookup lk;
    const int32_t ids[] = {44, 45, 46, 47, 40, 41, 42, 43, 36, 37, 38, 39, 32, 33, 34, 35};
    for (const int first : {0, 4, 8, 12}) CHECK(visit(0, ids + first, 4) == 4);
    CHECK(visit(0, ids + 8, 4) == 0);
    CHECK(tier.lookup(0, ids + 8, 4, lk, err) && tier.file_lookups() == 4);
    CHECK(tier.lookup(0, ids + 8, 4, lk, err) && tier.file_lookups() == 4);
    const std::vector<int32_t> ram = tier.ram_table();
    CHECK(tier.lookup(0, ids, 4, lk, err) && !lk.reading[0] && tier.ram_table() == ram && ram[(size_t) ids[0]] < 0);

    cudaEvent_t merged = nullptr;
    CHECK(cudaEventCreate(&merged) == cudaSuccess && cudaEventRecord(merged, nullptr) == cudaSuccess);
    const std::vector<int32_t> first = tier.residency_table();
    constexpr int k = 16;   // more than a layer's RAM places: some experts are computed from the mapped file
    int32_t chosen[2][kLayers][k];
    Lcg pick{41};
    for (int window = 0; window < 300; ++window) {
        auto& now = chosen[window % 2];
        const auto& before = chosen[1 - window % 2];
        for (auto& row : now)
            for (int i = 0; i < k; ++i)
                do row[i] = (int32_t) (pick.next() % kExperts);
                while (std::find(row, row + i, row[i]) != row + i);
        const std::vector<int32_t> on_card = tier.residency_table();   // the window's tables stay as launched
        std::atomic<int> merges{0};
        bool good = true;
        std::thread computing([&] {
            for (int l = 0; l < kLayers; ++l) {
                int32_t off[k];
                int n = 0;
                for (const int32_t e : now[l])
                    if (on_card[(size_t) l * kExperts + (size_t) e] < 0) off[n++] = e;
                good = visit(l, off, n) >= 0 && good;
                merges.store(l + 1, std::memory_order_release);
            }
        });
        if (window % 8 == 0) {
            tier.settle();   // nothing to learn: the next window's start can come while the visits still run
        } else {
            tier.begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                while (merges.load(std::memory_order_acquire) <= l) std::this_thread::yield();
                CHECK(tier.lookup(l, before[l], k, lk, err));
                tier.promote(l, lk);
                tier.issue_after(l, merged);
            }
        }
        computing.join();
        CHECK(good);
        tier.settle();
        if (window % 10 == 9) {
            tier.shrink();
            tier.grow();
        }
        int resident = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, resident) && resident == tier.slots());
    }
    CHECK(tier.residency_table() != first);
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int32_t> places;
        for (int e = 0; e < kExperts; ++e)
            if (const int32_t place = tier.ram_table()[(size_t) l * kExperts + (size_t) e]; place >= 0) {
                CHECK(same(l, e));
                places.push_back(place);
            }
        std::sort(places.begin(), places.end());
        CHECK(places.size() == 12 && std::adjacent_find(places.begin(), places.end()) == places.end());
    }
    cudaEventDestroy(merged);
}
