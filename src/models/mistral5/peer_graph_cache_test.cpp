// src/models/mistral5/peer_graph_cache_test.cpp - host tests for peer chain graph eviction.
#include "models/mistral5/peer_graph_cache.hpp"

#include <cstdio>
#include <utility>
#include <vector>

namespace {

using basalt::models::mistral5::evict_peer_graphs;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

struct Result {
    size_t evicted = 0;
    size_t queries = 0;
    size_t post_build = 0;
};

Result run_case(size_t initial, size_t max_graphs, size_t keep_graphs, size_t floor_bytes,
                const std::vector<std::pair<bool, size_t>>& responses) {
    size_t live = initial;
    Result r;
    const auto query = [&](size_t& free_b) {
        const auto& resp = responses.empty() ? std::pair<bool, size_t>{false, 0}
                           : r.queries < responses.size() ? responses[r.queries]
                                                          : responses.back();
        ++r.queries;
        free_b = resp.second;
        return resp.first;
    };
    const auto drop = [&] {
        check(live > 0, "drop_oldest never called on empty cache");
        if (live > 0) --live;
        ++r.evicted;
    };
    evict_peer_graphs(live, max_graphs, keep_graphs, floor_bytes, query, drop);
    r.post_build = live + 1;
    return r;
}

}  // namespace

int main() {
    constexpr size_t kKeep = 12;
    constexpr size_t kFloor = 160ull << 20;

    // Below kGraphsKept: adding one graph reaches kGraphsKept without querying or evicting.
    {
        const Result r = run_case(11, 128, kKeep, kFloor, {{true, 0}});
        check(r.evicted == 0 && r.queries == 0 && r.post_build == 12, "count 11 with zero free keeps all");
    }

    // At kGraphsKept with successful zero free memory: evict one so post-build stays at kGraphsKept.
    {
        const Result r = run_case(12, 128, kKeep, kFloor, {{true, 0}});
        check(r.evicted == 1 && r.queries == 1 && r.post_build == 12, "count 12 with zero free evicts one");
    }

    // At kGraphsKept with free memory at floor: no eviction, growth above kGraphsKept is allowed.
    {
        const Result r = run_case(12, 128, kKeep, kFloor, {{true, kFloor}});
        check(r.evicted == 0 && r.queries == 1 && r.post_build == 13, "count 12 at floor allows growth");
    }

    // At kGraphsKept with failed query (even with zero written to free_b): no eviction.
    {
        const Result r = run_case(12, 128, kKeep, kFloor, {{false, 0}});
        check(r.evicted == 0 && r.queries == 1 && r.post_build == 13, "count 12 failed query skips eviction");
    }

    // Above kGraphsKept with repeated successful zero free memory: evict down so post-build is kGraphsKept.
    {
        const Result r = run_case(15, 128, kKeep, kFloor, {{true, 0}});
        check(r.evicted == 4 && r.queries == 4 && r.post_build == 12, "count 15 with zero free evicts four");
    }

    // Above kGraphsKept with failed query: stop pressure reclamation immediately.
    {
        const Result r = run_case(15, 128, kKeep, kFloor, {{false, 0}});
        check(r.evicted == 0 && r.queries == 1 && r.post_build == 16, "count 15 failed query skips eviction");
    }

    // Above kGraphsKept: reclaim once while below floor, then stop once free memory reaches floor.
    {
        const Result r = run_case(15, 128, kKeep, kFloor, {{true, 0}, {true, kFloor}});
        check(r.evicted == 1 && r.queries == 2 && r.post_build == 15, "count 15 stops when free reaches floor");
    }

    // Exact floor - 1 vs floor boundary.
    {
        const Result r = run_case(15, 128, kKeep, kFloor, {{true, kFloor - 1}, {true, kFloor}});
        check(r.evicted == 1 && r.queries == 2 && r.post_build == 15, "floor - 1 evicts and floor stops");
    }

    // max_graphs == kGraphsKept: cap eviction runs once without needing a free-memory query.
    {
        const Result r = run_case(12, kKeep, kKeep, kFloor, {{true, 0}});
        check(r.evicted == 1 && r.queries == 0 && r.post_build == 12, "cap at kGraphsKept skips query");
    }

    // max_graphs cap still evicts one when the subsequent pressure query fails.
    {
        const Result r = run_case(15, 15, kKeep, kFloor, {{false, 0}});
        check(r.evicted == 1 && r.queries == 1 && r.post_build == 15, "cap evicts before failed query");
    }

    // max_graphs cap plus zero free memory evicts down to kGraphsKept post-build.
    {
        const Result r = run_case(15, 15, kKeep, kFloor, {{true, 0}});
        check(r.evicted == 4 && r.queries == 3 && r.post_build == 12, "cap plus zero free reaches kGraphsKept");
    }

    // keep_graphs == 0 edge case: zero free evicts the remaining entry without underflow.
    {
        const Result r = run_case(1, 128, 0, kFloor, {{true, 0}});
        check(r.evicted == 1 && r.queries == 1 && r.post_build == 1, "keep 0 evicts single graph");
    }

    if (g_fail != 0) {
        std::printf("mistral5_peer_graph_cache_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("mistral5_peer_graph_cache_test: ok\n");
    return 0;
}
