// src/models/mistral5/tp_peer_shadow_test.cpp - Regression test for TP=2 resident-to-shadow handoff:
// before eviction (resident on GPU 0/1), during KV-growth eviction (served by peer shadow), and after restore.
#include "models/mistral5/tp_peer_route.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace basalt::models::mistral5;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr uint8_t kCpu = 2;

// Evaluates a routed expert row under either shadow-enabled or no-shadow routing and asserts single-source execution.
float eval_routed_row(const std::vector<int>& ids, const std::vector<float>& w, const std::vector<uint8_t>& owner,
                      const std::vector<int>& peer_of, const std::vector<float>& expert_val, bool use_shadow,
                      int& peer_hits, int& cpu_hits, int& main_hits) {
    float sum = 0.0f;
    for (size_t j = 0; j < ids.size(); ++j) {
        const int e = ids[j];
        const int pi = use_shadow ? peer_of[(size_t) e] : -1;
        CHECK(tp_peer_active_sources(owner[(size_t) e], pi >= 0) == 1);
        const TpExpertSource src = tp_peer_resolve_source(owner[(size_t) e], pi);
        if (src == TpExpertSource::MainRank0 || src == TpExpertSource::MainRank1) ++main_hits;
        else if (src == TpExpertSource::PeerCard) ++peer_hits;
        else ++cpu_hits;
        sum += w[j] * expert_val[(size_t) e];
    }
    return sum;
}
}  // namespace

int main() {
    // Experts 0,1 on GPU 0; 2,3 on GPU 1; 4,5 cold on Peer 0/1; 6,7 in RAM.
    // Experts 1 (GPU 0) and 3 (GPU 1) are shadow-cached on Peer 0 and Peer 1.
    std::vector<uint8_t> owner = {0, 0, 1, 1, kCpu, kCpu, kCpu, kCpu};
    std::vector<int> peer_of = {-1, 0, -1, 1, 0, 1, -1, -1};
    std::vector<float> val = {1.25f, -2.50f, 3.75f, 0.50f, -1.125f, 2.0f, 0.25f, -0.75f};
    const std::vector<int> route_ids = {0, 1, 3, 4, 6};
    const std::vector<float> route_w = {0.3f, 0.25f, 0.2f, 0.15f, 0.1f};

    // Phase 1: Before eviction — experts 1 & 3 are resident on GPU 0/1; peer shadow copies stay inactive.
    {
        int p_sh = 0, c_sh = 0, m_sh = 0, p_no = 0, c_no = 0, m_no = 0;
        CHECK(tp_peer_resolve_source(owner[1], peer_of[1]) == TpExpertSource::MainRank0);
        CHECK(tp_peer_resolve_source(owner[3], peer_of[3]) == TpExpertSource::MainRank1);
        const float out_sh = eval_routed_row(route_ids, route_w, owner, peer_of, val, true, p_sh, c_sh, m_sh);
        const float out_no = eval_routed_row(route_ids, route_w, owner, peer_of, val, false, p_no, c_no, m_no);
        CHECK(std::fabs(out_sh - out_no) == 0.0f);
        CHECK(m_sh == 3 && p_sh == 1 && c_sh == 1);   // only expert 4 uses peer; 1 & 3 stay on GPU 0/1
        CHECK(m_no == 3 && p_no == 0 && c_no == 2);
    }

    // Phase 2: KV growth forces shadowed experts 1 & 3 off GPU 0/1 -> owner becomes kCpu, peer shadow serves them.
    owner[1] = kCpu;
    owner[3] = kCpu;
    {
        int p_sh = 0, c_sh = 0, m_sh = 0, p_no = 0, c_no = 0, m_no = 0;
        CHECK(tp_peer_resolve_source(owner[1], peer_of[1]) == TpExpertSource::PeerCard);
        CHECK(tp_peer_resolve_source(owner[3], peer_of[3]) == TpExpertSource::PeerCard);
        const float out_sh = eval_routed_row(route_ids, route_w, owner, peer_of, val, true, p_sh, c_sh, m_sh);
        const float out_no = eval_routed_row(route_ids, route_w, owner, peer_of, val, false, p_no, c_no, m_no);
        CHECK(std::fabs(out_sh - out_no) == 0.0f);
        CHECK(m_sh == 1 && p_sh == 3 && c_sh == 1);   // 1, 3, 4 on peer; 0 on GPU 0; 6 on CPU
        CHECK(m_no == 1 && p_no == 0 && c_no == 4);
    }

    // Phase 3: Reclaim restores experts 1 & 3 locally onto GPU 0/1 -> main GPU takes over again, single active source.
    owner[1] = 0;
    owner[3] = 1;
    {
        int p_sh = 0, c_sh = 0, m_sh = 0, p_no = 0, c_no = 0, m_no = 0;
        CHECK(tp_peer_resolve_source(owner[1], peer_of[1]) == TpExpertSource::MainRank0);
        CHECK(tp_peer_resolve_source(owner[3], peer_of[3]) == TpExpertSource::MainRank1);
        const float out_sh = eval_routed_row(route_ids, route_w, owner, peer_of, val, true, p_sh, c_sh, m_sh);
        const float out_no = eval_routed_row(route_ids, route_w, owner, peer_of, val, false, p_no, c_no, m_no);
        CHECK(std::fabs(out_sh - out_no) == 0.0f);
        CHECK(m_sh == 3 && p_sh == 1 && c_sh == 1);
        CHECK(m_no == 3 && p_no == 0 && c_no == 2);
    }

    // Phase 4: Shadow selection order under non-identity profile (`rank_pos -> expert_id`, hottest first).
    {
        constexpr int kNE = 512;
        std::vector<uint8_t> own(kNE, kCpu);
        std::vector<int32_t> sl(kNE, -1);
        for (int e = 0; e < 4; ++e) {
            own[(size_t) e] = (uint8_t) (e & 1);
            sl[(size_t) e] = e;
        }
        std::vector<uint32_t> prof(kNE);
        for (int i = 0; i < kNE; ++i) prof[(size_t) i] = (uint32_t) i;
        // Specific non-identity profile [2, 0, 3, 1, 4, ...]: coldest resident is 1, then 3, 0, 2.
        prof[0] = 2; prof[1] = 0; prof[2] = 3; prof[3] = 1;
        const auto cands = tp_peer_order_shadow_candidates(1, kNE, own, kCpu, prof, sl);
        CHECK(cands.size() == 4);
        CHECK(cands[0].second == 1 && cands[1].second == 3 && cands[2].second == 0 && cands[3].second == 2);

        // Exhaustively verify all 24 permutations of the 4 resident experts.
        std::vector<uint32_t> perm = {0, 1, 2, 3};
        do {
            for (int i = 0; i < 4; ++i) prof[(size_t) i] = perm[(size_t) i];
            const auto ord = tp_peer_order_shadow_candidates(1, kNE, own, kCpu, prof, sl);
            CHECK(ord.size() == 4);
            for (int i = 0; i < 4; ++i) CHECK((uint32_t) ord[(size_t) i].second == perm[(size_t) (3 - i)]);
        } while (std::next_permutation(perm.begin(), perm.end()));

        // Fallback with empty profile orders by descending slot index.
        const auto fb = tp_peer_order_shadow_candidates(1, kNE, own, kCpu, {}, sl);
        CHECK(fb.size() == 4 && fb[0].second == 3 && fb[3].second == 0);
    }

    if (g_fail) {
        std::printf("mistral5_tp_peer_shadow_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("mistral5_tp_peer_shadow_test: all passed\n");
    return 0;
}
