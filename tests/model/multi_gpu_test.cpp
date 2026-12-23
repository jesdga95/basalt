// tests/model/multi_gpu_test.cpp - the shared multi-GPU layer over fake card tables: the shares and their defaults, a split's
// cut from the shares, the expert deal and the prompt stages of a peer, the peer hooks' driver over a fake model, each
// refusal's text and the start line; the split hooks' driver the same way.
#include "basalt/model/multi_gpu.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/core/ram_load.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::model;
using basalt::program::GpuMode;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CHECK_EQ(a, b)                                                                                   \
    do {                                                                                                 \
        if (!((a) == (b))) {                                                                             \
            std::printf("FAIL %s:%d: %s\n  got  %s\n  want %s\n", __FILE__, __LINE__, #a, std::string(a).c_str(), \
                        std::string(b).c_str());                                                         \
            ++g_fail;                                                                                    \
        }                                                                                                \
    } while (0)

static constexpr uint64_t GiB = 1ull << 30;

// an RTX 5090 (main) and an RTX 5060 Ti, as nvidia-smi 0 and 1, with their free memory at start
static GpuCards two(GpuMode mode, uint64_t free0 = 31 * GiB, uint64_t free1 = 15 * GiB) {
    GpuCards c;
    c.mode = mode;
    const char* names[2] = {"RTX 5090", "RTX 5060 Ti"};
    const double gbps[2] = {1792, 448};
    const uint64_t free[2] = {free0, free1};
    for (int i = 0; i < 2; ++i) {
        GpuCards::Card k;
        k.device = i;
        k.index = i;
        k.info.smi = i;
        k.info.name = names[i];
        k.info.mem_gbps = gbps[i];
        k.label = std::string("GPU ") + std::to_string(i) + " (" + names[i] + ")";
        k.free = free[i];
        c.cards.push_back(k);
    }
    return c;
}

static bool near(double a, double b) { return a > b - 1e-9 && a < b + 1e-9; }

// a model's peer as the driver sees it: each peer card's room, what it divides, and what it was dealt
struct FakePeer final : PeerHooks {
    std::vector<uint64_t> rooms;   // per card (the main card's unused)
    PeerSpec spec;
    std::vector<int> opened;       // the devices peer_card opened, in order
    PeerPlacement got;
    bool placed = false;
    bool peer_card(size_t, int device, std::string&) override {
        opened.push_back(device);
        return true;
    }
    uint64_t peer_room(size_t card) const override { return rooms[card]; }
    PeerSpec peer_spec() const override { return spec; }
    bool peer_place(const PeerPlacement& p, std::string&) override {
        got = p;
        placed = true;
        return true;
    }
    std::string peer_main() const override { return "dense, KV"; }
};

// a model's split as the driver sees it: its bytes, and the cut and devices it was given
struct FakeSplit final : SplitHooks {
    SplitSpec spec;
    SplitCut got;
    std::vector<int> devs;
    bool placed = false;
    SplitSpec split_spec(const GpuCards&) const override { return spec; }
    bool split_place(const SplitCut& cut, const std::vector<int>& devices, std::string&) override {
        got = cut;
        devs = devices;
        placed = true;
        return true;
    }
    std::string split_part(size_t card) const override { return card == 0 ? "8 experts" : ""; }
};

int main() {
    // ---- shares: gpu-share when given, else free VRAM for layers and experts, bandwidth for prompt stages
    {
        GpuCards c = two(GpuMode::Peer, 30 * GiB, 10 * GiB);
        Shares s = shares_for(c, ShareUse::Split);
        CHECK(s.from == "free VRAM" && near(s.of[0], 0.75) && near(s.of[1], 0.25));
        s = shares_for(c, ShareUse::Stages);
        CHECK(s.from == "bandwidth" && near(s.of[0], 0.8) && near(s.of[1], 0.2));
        c.given = {0.6, 0.4};
        s = shares_for(c, ShareUse::Stages);
        CHECK(s.from == "gpu-share" && near(s.of[1], 0.4));
        c.given.clear();
        c.cards[1].info.mem_gbps = 0;   // a figure unknown: equal
        s = shares_for(c, ShareUse::Stages);
        CHECK(s.from == "equal" && near(s.of[0], 0.5));
    }
    // the peers' shares among themselves: three cards, the main card's left out
    {
        GpuCards c = two(GpuMode::Peer, 30 * GiB, 10 * GiB);
        c.cards.push_back(c.cards[1]);
        c.cards[2].free = 30 * GiB;
        const std::vector<double> p = peer_shares(c, ShareUse::Experts);
        CHECK(p.size() == 2 && near(p[0], 0.25) && near(p[1], 0.75));
    }

    // ---- split: 48 even layers of 0.5 GiB, 2 GiB fixed on the main card and 1 GiB on the second
    SplitSpec spec;
    spec.layer.assign(48, GiB / 2);
    spec.fixed = {2 * GiB, 1 * GiB};
    spec.room = {30 * GiB, 14 * GiB};
    {
        // free VRAM 31 + 15 GiB: shares 0.674 / 0.326 of 27 GiB; the main card's 2 GiB + 32 layers is nearest 18.2 GiB
        const SplitCut cut = split_cut(two(GpuMode::Split), spec);
        CHECK(cut.error.empty());
        CHECK(cut.first.size() == 2 && cut.first[0] == 0 && cut.first[1] == 32);
        CHECK(cut.need[0] == 18 * GiB && cut.need[1] == 9 * GiB);
        CHECK_EQ(cut_layers(cut, 1, 48), "layers 32-47");
    }
    {
        // gpu-share moves it: 1,1 halves the bytes, 3,1 gives the second card a quarter
        GpuCards c = two(GpuMode::Split);
        c.given = {0.5, 0.5};
        CHECK(split_cut(c, spec).first[1] == 23);   // half of 27 GiB: the main card's 2 GiB and 23 layers
        c.given = {0.75, 0.25};
        CHECK(split_cut(c, spec).first[1] == 36);
    }
    {
        // --diag-gpu-cut takes the cut as given, and out of range is refused
        GpuCards c = two(GpuMode::Split);
        c.diag_cut = 40;
        CHECK(split_cut(c, spec).first[1] == 40);
        c.diag_cut = 48;
        CHECK_EQ(split_cut(c, spec).error, "--diag-gpu-cut 48: expected a layer from 1 to 47 with two cards");
    }
    {
        // main_first: the main card takes what its room holds (2 GiB + 56 layers past 30 GiB: 56 > 48, so all but the one
        // the second card keeps), a tighter one fills and the rest goes on; gpu-share still divides by its shares; the
        // start line names no shares
        GpuCards c = two(GpuMode::Split);
        c.main_first = true;
        SplitSpec s = spec;
        SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty() && cut.first[1] == 47);
        s.room = {12 * GiB, 16 * GiB};
        cut = split_cut(c, s);
        CHECK(cut.error.empty() && cut.first[1] == 20 && cut.need[0] == 12 * GiB);
        s.room = {12 * GiB, 4 * GiB};
        CHECK_EQ(split_cut(c, s).error, "gpu-mode split: GPU 1 (RTX 5060 Ti) takes layers 20-47 with the cards before it full and "
                                        "needs 15.0 GiB, 4.0 GiB free; lower its gpu-share, max-context or parallel");
        CHECK_EQ(gpu_start_line(c), "gpus: split; RTX 5090 (nvidia-smi 0) main; RTX 5060 Ti (nvidia-smi 1) split (main card first)");
        c.given = {0.5, 0.5};
        s.room = spec.room;
        CHECK(split_cut(c, s).first[1] == 23);
        c.diag_cut = 40;
        CHECK(split_cut(c, s).first[1] == 40);
        c.diag_cut = 0;
        // without main_first the same cards keep the free-VRAM cut
        c.given.clear();
        c.main_first = false;
        CHECK(split_cut(c, spec).first[1] == 32);
    }
    {
        // a card whose share is less than a layer would hold nothing
        GpuCards c = two(GpuMode::Split);
        c.given = {0.99, 0.01};
        CHECK_EQ(split_cut(c, spec).error, "gpu-mode split: GPU 1 (RTX 5060 Ti) would hold nothing: its share 0.01 (gpu-share) is "
                                           "less than a layer; raise its gpu-share or leave it out of gpu");
        c.given = {0.001, 0.999};
        CHECK_EQ(split_cut(c, spec).error, "gpu-mode split: GPU 0 (RTX 5090) would hold nothing: its share 0.00 (gpu-share) is "
                                           "less than a layer; raise its gpu-share or leave it out of gpu");
    }
    {
        // a part that does not fit its card is refused with its numbers
        GpuCards c = two(GpuMode::Split);
        c.given = {0.4, 0.6};
        CHECK_EQ(split_cut(c, spec).error, "gpu-mode split: GPU 1 (RTX 5060 Ti) takes layers 18-47 at share 0.60 and needs 16.0 GiB, "
                                           "14.0 GiB free; lower its gpu-share, max-context or parallel");
    }
    {
        // a big main card and a small peer: with free-VRAM shares a third
        SplitSpec s = spec;
        s.layer.assign(24, GiB);
        s.fixed = {4 * GiB, 2 * GiB};
        s.room = {30 * GiB, 14 * GiB};
        const SplitCut cut = split_cut(two(GpuMode::Split), s);
        CHECK(cut.error.empty() && cut.first[1] > 12 && cut.first[1] < 23);
    }
    {
        // three equal cards, a heavy fixed cost on the main card: the byte share gives it fewer layers, and that cut fits,
        // so it stays. The same shares as gpu-share are the same cut. A tighter main card does not fit that cut, and the
        // nearest one that does moves layers off it; gpu-share is not moved.
        SplitSpec s = spec;
        s.fixed = {8 * GiB, GiB, GiB};
        s.room = {16 * GiB, 16 * GiB, 16 * GiB};
        GpuCards c = two(GpuMode::Split, 15 * GiB, 15 * GiB);
        c.cards.push_back(c.cards[1]);
        c.cards[2].device = 2;
        c.cards[2].index = 2;
        c.cards[2].info.smi = 2;
        c.cards[2].free = 15 * GiB;
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 7, 27}));
        c.given = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
        const SplitCut bytes = split_cut(c, s);
        CHECK(bytes.error.empty() && bytes.first == cut.first);
        c.given.clear();
        s.room[0] = 10 * GiB;
        const SplitCut moved = split_cut(c, s);
        CHECK(moved.error.empty());
        CHECK(moved.first == std::vector<int>({0, 4, 27}));
        c.given = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
        CHECK(!split_cut(c, s).error.empty());
    }
    {
        // free VRAM 2:1 puts three of six equal layers on the main card, and its fixed bytes then do not fit. The nearest
        // cut that does keeps one layer there. gpu-share is not moved, and a cut that still does not fit is refused.
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {25, 5};
        s.room = {40, 60};
        GpuCards c = two(GpuMode::Split, 2 * GiB, GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 1}));
        CHECK(cut.need[0] == 35 && cut.need[1] == 55);
        c.given = {2.0 / 3.0, 1.0 / 3.0};
        CHECK(!split_cut(c, s).error.empty());
        s.room = {30, 30};
        c.given.clear();
        const std::string refused = split_cut(c, s).error;
        CHECK(refused.find("layers 0-2") != std::string::npos);
    }
    {
        // three cards, free VRAM 2:1:1: the byte share puts two layers on the main card, which do not fit. The nearest
        // cut keeps one layer there.
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {20, 0, 0};
        s.room = {30, 40, 40};
        GpuCards c = two(GpuMode::Split, 2 * GiB, GiB);
        c.cards.push_back(c.cards[1]);
        c.cards[2].device = 2;
        c.cards[2].index = 2;
        c.cards[2].free = GiB;
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 1, 4}));
    }

    {
        // Non-additive totals: range staging and page rounding change the total at each boundary.
        GpuCards c = two(GpuMode::Split, 15 * GiB, 15 * GiB);
        SplitSpec s;
        s.boundaries = {{{11, 27}, {}}, {{17, 19}, {}}, {{21, 20}, {}}, {{31, 12}, {}}};
        s.room = {32, 32};
        CHECK(split_cut(c, s).first == std::vector<int>({0, 3}));
        c.main_first = true;   // main-first placement uses per-layer costs, not exact boundaries
        const SplitCut exact = split_cut(c, s);
        CHECK(exact.error.empty() && exact.first == std::vector<int>({0, 3}));
        c.main_first = false;
        c.given = {0.5, 0.5};
        CHECK(split_cut(c, s).need == std::vector<uint64_t>({21, 20}));
        s.room[0] = 17;
        CHECK(!split_cut(c, s).error.empty() && split_cut(c, s).first[1] == 3);
        c.given.clear();
        CHECK(split_cut(c, s).error.empty() && split_cut(c, s).first[1] == 2);
        c.diag_cut = 3;
        CHECK(!split_cut(c, s).error.empty() && split_cut(c, s).first[1] == 3);
        s.room[0] = 32;
        s.boundaries[2].refusal = "the second range needs an earlier layer";
        CHECK_EQ(split_cut(c, s).error, s.boundaries[2].refusal);
        c.diag_cut = 0;
        CHECK(split_cut(c, s).error.empty() && split_cut(c, s).first[1] == 2);
        c.given = {0.75, 0.25};
        CHECK(split_cut(c, s).error.empty() && split_cut(c, s).first[1] == 4);
    }

    // ---- peer: the expert deal by share
    {
        // one peer takes what fits its room, hottest first, whatever its share
        const std::vector<uint64_t> bytes(10, 100);
        std::vector<int> owner = deal_experts(bytes, {450}, {1.0});
        CHECK(owner == std::vector<int>({0, 0, 0, 0, -1, -1, -1, -1, -1, -1}));
        // two peers at 3:1 take three for one; a full peer closes and the other keeps taking
        owner = deal_experts(bytes, {10000, 10000}, {0.75, 0.25});
        int a = 0;
        for (int i = 0; i < 8; ++i) a += owner[(size_t) i] == 0;
        CHECK(a == 6);
        owner = deal_experts(bytes, {200, 10000}, {0.75, 0.25});
        CHECK(owner[0] == 0 && owner[2] == 0 && owner[3] == 1 && owner[9] == 1);
        auto owners = [](const std::vector<int>& o) {
            std::string s;
            for (int x : o) s += x < 0 ? std::string("-") : std::to_string(x);
            return s;
        };
        const std::vector<uint64_t> eq(8, 10);
        CHECK_EQ(owners(deal_experts(eq, {40, 40}, {0.5, 0.5})), "01010101");
        CHECK_EQ(owners(deal_experts(eq, {80, 80}, {2.0 / 3, 1.0 / 3})), "01001001");
        CHECK_EQ(owners(deal_experts(eq, {20, 100}, {0.8, 0.2})), "01011111");
        CHECK_EQ(owners(deal_experts(eq, {0, 30}, {0.5, 0.5})), "111-----");
        CHECK_EQ(owners(deal_experts(eq, {0, 0, 0}, {0.3, 0.3, 0.4})), "--------");
    }
    {
        // the refusal of a peer that would hold nothing
        GpuCards c = two(GpuMode::Peer);
        CHECK_EQ(peer_holds_nothing(c, 1, "the main card holds every expert"),
                 "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: the main card holds every expert; use gpu 0");
        c.cards.push_back(c.cards[1]);
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        CHECK_EQ(peer_holds_nothing(c, 2, "no room for an expert"),
                 "gpu-mode peer: GPU 2 (RTX 5060 Ti) would hold nothing: no room for an expert; leave it out of gpu");
    }
    {
        // prompt stages: bandwidth 1792:448 gives the RTX 5060 Ti the last fifth of 48 layers; gpu-share moves it; a stage
        // stays within the layers its weights may hold, and every card reads one layer at least
        GpuCards c = two(GpuMode::Peer);
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 38}));
        CHECK(stage_cuts(c, 64, 44) == std::vector<int>({0, 51}));
        c.given = {0.5, 0.5};
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 24}));
        CHECK(stage_cuts(c, 64, 44) == std::vector<int>({0, 44}));
        c.given = {0.999, 0.001};
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 47}));
        c.cards.push_back(c.cards[1]);
        c.given = {0.5, 0.25, 0.25};
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 24, 36}));
    }

    // ---- peer hooks: the deal by layer block, one by one, the stages, the refusals and each card's part
    {
        // blocks: one expert a layer of 10 layers is 100 bytes; a peer with room for 3 per layer past its reserve holds 3
        PeerSpec s;
        s.deal = PeerDeal::Blocks;
        s.unit.assign(10, 100);
        s.block_most = 8;
        s.reserve = 50;
        std::string err;
        GpuCards c = two(GpuMode::Peer);
        PeerPlacement p = deal_peers(c, s, {0, 50 + 3 * 1000 + 99}, err);
        CHECK(err.empty() && p.homes == 3 && p.first[1] == 0 && p.end[1] == 10);
        CHECK_EQ(peer_part(p, 1, 0), "30 experts, layers 0-9");
        // capped at the layer's experts
        p = deal_peers(c, s, {0, 1u << 30}, err);
        CHECK(err.empty() && p.homes == 8);
        // two peers: the blocks follow the rooms, or each peer's gpu-share of them
        c.cards.push_back(c.cards[1]);
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        p = deal_peers(c, s, {0, 50 + 2 * 700, 50 + 2 * 300}, err);
        CHECK(err.empty() && p.homes == 2 && p.end[1] == 7 && p.first[2] == 7 && p.end[2] == 10);
        CHECK_EQ(peer_part(p, 2, 0), "6 experts, layers 7-9");
        p = deal_peers(c, s, {0, 1450, 1450}, err);
        CHECK(err.empty() && p.homes == 2 && p.end[1] == 3 && p.first[2] == 3);
        c.given = {0.5, 0.375, 0.125};   // the peers 3:1 of their 2900 bytes: the second keeps 725
        p = deal_peers(c, s, {0, 1450, 1450}, err);
        CHECK(err.empty() && p.homes == 2 && p.end[1] == 7 && p.first[2] == 7);
        // a peer whose block cannot take one expert a layer is refused, named
        c.given.clear();
        p = deal_peers(c, s, {0, 50 + 2000, 40}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 2 (RTX 5060 Ti) would hold nothing: no room for an expert; leave it out of gpu");
        err.clear();
        s.main_holds_all = true;
        p = deal_peers(two(GpuMode::Peer), s, {0, 40}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: the main card holds every expert; use gpu 0");
    }
    {
        // one by one: the experts outside the main card dealt within each peer's room less its reserve; a peer dealt none
        // is refused
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.unit.assign(6, GiB);
        s.reserve = GiB / 2;
        std::string err;
        PeerPlacement p = deal_peers(two(GpuMode::Peer), s, {0, 4 * GiB}, err);
        CHECK(err.empty() && p.held[1] == 3 && p.owner == std::vector<int>({1, 1, 1, -1, -1, -1}));
        CHECK_EQ(peer_part(p, 1, 0), "3 experts (3.0 GiB)");
        s.unit.clear();
        p = deal_peers(two(GpuMode::Peer), s, {0, 4 * GiB}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: the main card holds every expert; use gpu 0");
    }
    {
        // a peer beside a main card that holds every expert takes copies alone; the refusal stays for a peer with no room
        // (the deal's order and each card's pick: tests/models/qwen4exp/load/peer_deal_test.cpp)
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.unit.assign(20, GiB);
        s.reserve = GiB / 2;
        std::string err;
        PeerPlacement p = deal_peers(two(GpuMode::Peer), s, {0, 6 * GiB}, err);
        CHECK(err.empty() && p.held[1] == 5 && p.owner[4] == 1 && p.owner[5] == -1);
        // a room that is not a whole number of experts leaves the remainder free
        p = deal_peers(two(GpuMode::Peer), s, {0, 6 * GiB + GiB / 2 - 1}, err);
        CHECK(err.empty() && p.held[1] == 5);
        // a peer with no room is refused with the room's reason, as without copies
        p = deal_peers(two(GpuMode::Peer), s, {0, GiB / 2}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: no room for an expert; use gpu 0");
        err.clear();
        p = deal_peers(two(GpuMode::Peer), s, {0, 0}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: no room for an expert; use gpu 0");
        {
        // measured links replace the free-VRAM shares: the fast peer takes its link's fraction, the slow peer keeps
        // its own, and a given gpu-share or a failed probe leaves the shares alone
        GpuCards c = two(GpuMode::Peer, 15 * GiB, 15 * GiB);
        GpuCards::Card k;
        k.device = 2;
        k.index = 2;
        k.info.smi = 2;
        k.info.name = "RTX 5060 Ti";
        k.info.mem_gbps = 448;
        k.label = "GPU 2 (RTX 5060 Ti)";
        k.free = 15 * GiB;
        c.cards.push_back(k);
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.unit.assign(100, 1);
        s.link_gbps = {0, 20.0, 2.0};
        std::string err;
        PeerPlacement p = deal_peers(c, s, {0, 1000, 1000}, err);
        CHECK(err.empty() && p.held[1] + p.held[2] == 100 && p.held[2] > 0 && p.held[1] > p.held[2] * 5);
        c.given = {0.34, 0.33, 0.33};
        p = deal_peers(c, s, {0, 1000, 1000}, err);
        CHECK(err.empty() && p.held[1] == 50 && p.held[2] == 50);
        c.given.clear();
        s.link_gbps = {0, 20.0, 0};
        p = deal_peers(c, s, {0, 1000, 1000}, err);
        CHECK(err.empty() && p.held[1] == 50 && p.held[2] == 50);
        // a link vector that does not cover every peer is no measurement: the free-VRAM shares stand
        s.link_gbps = {0, 20.0};
        p = deal_peers(c, s, {0, 1000, 1000}, err);
        CHECK(err.empty() && p.held[1] == 50 && p.held[2] == 50);
        // one expert and a slow peer: the deal leaves it holding nothing, and the start refuses it
        s.unit.assign(1, 1);
        s.link_gbps = {0, 10000.0, 1.0};
        p = deal_peers(c, s, {0, 1000, 1000}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 2 (RTX 5060 Ti) would hold nothing: no room for an expert; leave it out of gpu");
        }
    }
    {
        // Extra reserve on the second peer leaves the first peer's capacity intact.
        GpuCards c = two(GpuMode::Peer);
        c.cards.push_back(c.cards[1]);
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        {
            PeerSpec s;
            s.deal = PeerDeal::Experts;
            s.unit.assign(10, GiB);
            s.reserve = GiB / 2;
            s.reserves = {GiB / 2, 3 * GiB};
            std::string err;
            PeerPlacement p = deal_peers(c, s, {0, 6 * GiB, 6 * GiB}, err);
            CHECK(err.empty() && p.held[1] == 5 && p.held[2] == 3);
            s.reserves = {GiB / 2, 6 * GiB};
            p = deal_peers(c, s, {0, 6 * GiB, 6 * GiB}, err);
            CHECK_EQ(err, "gpu-mode peer: GPU 2 (RTX 5060 Ti) would hold nothing: no room for an expert; leave it out of gpu");
        }
        {
            PeerSpec s;
            s.deal = PeerDeal::Blocks;
            s.unit.assign(6, 100);
            s.block_most = 8;
            s.reserve = 500;
            s.reserves = {100, 500};
            std::string err;
            PeerPlacement p = deal_peers(c, s, {0, 1000, 1000}, err);
            CHECK(err.empty() && p.homes == 2 && p.end[1] == 4 && p.first[2] == 4 && p.end[2] == 6);
            s.reserves = {100, 950};
            p = deal_peers(c, s, {0, 1000, 1000}, err);
            CHECK_EQ(err, "gpu-mode peer: GPU 2 (RTX 5060 Ti) would hold nothing: no room for an expert; leave it out of gpu");
        }
    }
    {
        // the driver: every peer card opened, then the rooms, the deal and the placement; each card's part after; stages
        FakePeer f;
        f.rooms = {0, 50 + 3 * 1000};
        f.spec.deal = PeerDeal::Blocks;
        f.spec.unit.assign(10, 100);
        f.spec.block_most = 8;
        f.spec.reserve = 50;
        f.spec.stage_layers = 48;
        f.spec.stage_lo = 2;
        std::string err;
        CHECK(f.peer_report(1).empty());
        CHECK(f.peer_open(two(GpuMode::Peer), err) && err.empty() && f.placed && f.opened == std::vector<int>({1}));
        CHECK(f.got.homes == 3 && f.got.stage_first == std::vector<int>({0, 38}));
        CHECK_EQ(f.peer_report(0), "dense, KV");
        CHECK_EQ(f.peer_report(1), "30 experts, layers 0-9, prompt layers 38-47");
        // one card, or another mode: nothing opens
        FakePeer one;
        GpuCards solo = two(GpuMode::One);
        solo.cards.pop_back();
        CHECK(one.peer_open(solo, err) && one.opened.empty() && !one.placed && one.peer_report(0).empty());
        // a refusal stops the open before the placement
        FakePeer none = f;
        none.placed = false;
        none.opened.clear();
        none.rooms = {0, 40};
        CHECK(!none.peer_open(two(GpuMode::Peer), err) && !none.placed &&
              err == "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: no room for an expert; use gpu 0");
        // Pin-map headroom leaves room for the pinned RAM tier's page tables before peers are dealt.
        FakePeer headroom = f;
        headroom.placed = false;
        headroom.opened.clear();
        headroom.rooms = {0, 50 + 5 * 1000};
        CHECK(headroom.peer_open(two(GpuMode::Peer), err, basalt::core::pin_mapping_bytes(256 * 1024)) && headroom.got.homes == 4);
    }
    {
        // Pin-map reservation is capped by the resident budget and by the compact expert set.
        const uint64_t room = 100 * GiB;
        CHECK(basalt::core::pin_map_reserve_bytes(room, 0, 40 * GiB) == basalt::core::pin_mapping_bytes(40 * GiB));
        CHECK(basalt::core::pin_map_reserve_bytes(room, 8 * GiB, 40 * GiB) == basalt::core::pin_mapping_bytes(8 * GiB));
        CHECK(basalt::core::pin_map_reserve_bytes(room, 0, 200 * GiB) == basalt::core::pin_mapping_bytes(room));
    }

    // ---- the split hooks' driver: the cut by the shares, --diag-gpu-same, a refusal, the parts
    {
        FakeSplit f;
        f.spec.layer.assign(48, 1 * GiB);
        f.spec.fixed = {0, 0};
        f.spec.room = {40 * GiB, 14 * GiB};
        GpuCards c = two(GpuMode::Split);
        c.given = {0.75, 0.25};
        std::string err;
        CHECK(f.split_open(c, err) && f.placed && f.got.first == std::vector<int>({0, 36}) && f.devs == std::vector<int>({0, 1}));
        CHECK_EQ(f.split_report(0), "layers 0-35, 8 experts");
        CHECK_EQ(f.split_report(1), "layers 36-47");
        // --diag-gpu-same: the cut as given, every part on the main card, no room checked (one card holds both)
        FakeSplit same = f;
        same.placed = false;
        c.given.clear();
        c.diag_cut = 20;
        c.diag_same = true;
        CHECK(same.split_open(c, err) && same.got.first == std::vector<int>({0, 20}) && same.devs == std::vector<int>({0, 0}));
        c.diag_cut = 0;
        CHECK(!same.split_open(c, err) &&
              err == "--diag-gpu-same needs two cards and --diag-gpu-cut L, the layer the second part starts at");
        // a part that does not fit is refused before the placement
        FakeSplit big = f;
        big.placed = false;
        GpuCards d = two(GpuMode::Split);
        d.given = {0.5, 0.5};
        CHECK(!big.split_open(d, err) && !big.placed &&
              err == "gpu-mode split: GPU 1 (RTX 5060 Ti) takes layers 24-47 at share 0.50 and needs 24.0 GiB, 14.0 GiB free; lower "
                     "its gpu-share, max-context or parallel");
        // not split mode: nothing happens
        FakeSplit idle;
        idle.spec = f.spec;
        CHECK(idle.split_open(two(GpuMode::Peer), err) && !idle.placed && idle.split_report(0).empty());
    }

    // ---- the start lines
    {
        GpuCards c = two(GpuMode::Peer);
        CHECK_EQ(gpu_start_line(c), "gpus: peer; RTX 5090 (nvidia-smi 0) main, share 0.80; RTX 5060 Ti (nvidia-smi 1) peer, share 0.20 "
                                    "(bandwidth)");
        c.mode = GpuMode::Split;
        c.given = {0.75, 0.25};
        CHECK_EQ(gpu_start_line(c), "gpus: split; RTX 5090 (nvidia-smi 0) main, share 0.75; RTX 5060 Ti (nvidia-smi 1) split, share 0.25 "
                                    "(gpu-share)");
        CHECK_EQ(gpu_parts_line(c, {"layers 0-35", "layers 36-47"}), "gpus: RTX 5090 layers 0-35; RTX 5060 Ti layers 36-47");
        CHECK_EQ(gpu_parts_line(c, {"", ""}), "");
        GpuCards one = two(GpuMode::One);
        one.cards.pop_back();
        CHECK_EQ(gpu_start_line(one), "gpus: RTX 5090 (nvidia-smi 0)");
        CHECK(one.peers().empty() && c.peers() == std::vector<int>({1}));
    }
    if (g_fail) return 1;
    std::printf("multi_gpu_test: ok\n");
    return 0;
}
