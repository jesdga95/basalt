// tests/program/gpu_select_test.cpp - the gpu, gpu-mode and gpu-share settings over fake card tables: parsing, every error
// text, the card choice, the model's modes, the roles.
#include "basalt/program/gpu_select.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/platform/process.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace basalt::program;

// the capability this build is for: a "Blackwell" card of the tests is one of it
static const int kOursMinor = basalt::core::kCudaCCMinor;
static const std::string kOurs = basalt::core::cuda_cc_name();

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CHECK_STR(got, want)                                                                         \
    do {                                                                                             \
        const std::string g_ = (got);                                                                \
        const std::string w_ = (want);                                                               \
        if (g_ != w_) { std::printf("FAIL %s:%d: got \"%s\" want \"%s\"\n", __FILE__, __LINE__, g_.c_str(), w_.c_str()); ++g_fail; } \
    } while (0)

static constexpr uint64_t G = 1ull << 30;

static GpuCard card(int smi, const char* name, int major, int minor, double gbps, uint64_t gib) {
    GpuCard c;
    c.token = std::to_string(smi);
    c.smi = smi;
    c.name = name;
    c.cc_major = major;
    c.cc_minor = minor;
    c.mem_gbps = gbps;
    c.vram = gib * G;
    return c;
}

static GpuChoice pick(const std::string& text, const std::vector<GpuCard>& v, const std::string& mode = "",
                      const std::string& share = "", bool known = true) {
    GpuSpec s;
    GpuMode m = GpuMode::One;
    std::string err;
    GpuChoice c;
    if (!parse_gpu_spec(text, s, err) || !parse_gpu_mode(mode, m, err)) {
        c.error = err;
        return c;
    }
    return choose_gpus(s, m, share, v, known);
}

static std::string cards(const GpuChoice& c) {
    std::string s;
    for (int i : c.cards) s += (s.empty() ? "" : ",") + std::to_string(i);
    return s;
}

int main() {
    // --plan-reclaim-mib: CARD:MIB (by --gpu number) and host:MIB records, in bytes
    {
        std::vector<GpuReclaim> r;
        std::string err;
        CHECK(parse_plan_reclaim("", r, err) && r.empty() && reclaim_host(r) == 0);
        CHECK(parse_plan_reclaim(" 0:21504, 1:3100 ", r, err) && r.size() == 2);
        CHECK(reclaim_of(r, 0) == 21504ull << 20 && reclaim_of(r, 1) == 3100ull << 20 && reclaim_of(r, 2) == 0);
        CHECK(reclaim_host(r) == 0 && reclaim_of(r, kHostReclaimCard) == 0);
        CHECK(parse_plan_reclaim("0:18054, host:32768, 1:11224", r, err) && r.size() == 3);
        CHECK(reclaim_of(r, 0) == 18054ull << 20 && reclaim_of(r, 1) == 11224ull << 20);
        CHECK(reclaim_host(r) == 32768ull << 20 && reclaim_of(r, kHostReclaimCard) == 0);
        CHECK(parse_plan_reclaim("host:4096", r, err) && r.size() == 1 && reclaim_host(r) == 4096ull << 20 && reclaim_of(r, 0) == 0);
        CHECK(!parse_plan_reclaim("0:1,0:2", r, err));
        CHECK_STR(err, "plan-reclaim-mib 0:1,0:2: GPU 0 is listed twice");
        CHECK(!parse_plan_reclaim("host:1,host:2", r, err));
        CHECK_STR(err, "plan-reclaim-mib host:1,host:2: host is listed twice");
        for (const char* bad : {"0", "0:", ":5", "0:-1", "a:1", "0:1,", "0:1x", "HOST:1", "host:", "host:-1", "host:1x"}) {
            CHECK(!parse_plan_reclaim(bad, r, err));
            CHECK(err.find("expected CARD:MIB pairs like 0:21504,1:3100") != std::string::npos);
        }
    }
    // Parsing: a number, a list, all; any other word (the removed "auto" too) gets the one error.
    {
        const char* want = "gpu \"%s\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md";
        GpuSpec s;
        std::string err;
        CHECK(parse_gpu_spec("", s, err) && s.kind == GpuSpec::Kind::Unset);
        CHECK(parse_gpu_spec("all", s, err) && s.kind == GpuSpec::Kind::All && s.text == "all");
        CHECK(parse_gpu_spec("0", s, err) && s.kind == GpuSpec::Kind::List && s.list.size() == 1 && s.text == "0");
        CHECK(parse_gpu_spec(" 1 , 0 ", s, err) && s.kind == GpuSpec::Kind::List && s.list.size() == 2 && s.list[0] == 1 && s.text == "1,0");
        CHECK(parse_gpu_spec("1,0,2", s, err) && s.list.size() == 3);
        CHECK(!parse_gpu_spec("0,0", s, err));
        CHECK_STR(err, "gpu 0,0: GPU 0 is listed twice");
        for (const char* bad : {"auto", "x", "0,", "-1", "0,all", "ALL"}) {
            CHECK(!parse_gpu_spec(bad, s, err));
            char b[160];
            std::snprintf(b, sizeof b, want, bad);
            CHECK_STR(err, b);
        }
        GpuMode m = GpuMode::Tensor;
        CHECK(parse_gpu_mode("", m, err) && m == GpuMode::One);
        CHECK(parse_gpu_mode("peer", m, err) && m == GpuMode::Peer);
        CHECK(parse_gpu_mode(" split ", m, err) && m == GpuMode::Split);
        CHECK(parse_gpu_mode("tensor", m, err) && m == GpuMode::Tensor);
        CHECK(!parse_gpu_mode("auto", m, err));
        CHECK_STR(err, "gpu-mode \"auto\": expected peer, split or tensor; see docs/configuration/gpus.md");
        CHECK(!parse_gpu_mode("Peer", m, err));
    }
    // A 5090 and a 5060 Ti, in nvidia-smi order.
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5090", 12, kOursMinor, 1792, 32), card(1, "RTX 5060 Ti", 12, kOursMinor, 448, 16)};
        GpuChoice c = pick("", v);
        CHECK_STR(cards(c), "0");
        CHECK(c.mode == GpuMode::One && c.shares.empty() && c.error.empty());
        CHECK_STR(c.warning, "GPU 1 (RTX 5060 Ti) unused; to use more cards set gpu (0,1 or all) and gpu-mode");
        c = pick("0,1", v, "peer");
        CHECK_STR(cards(c), "0,1");
        CHECK(c.warning.empty() && c.error.empty() && c.mode == GpuMode::Peer && c.shares.empty());
        CHECK_STR(cards(pick("1,0", v, "split")), "1,0");
        CHECK_STR(cards(pick("0,1", v, "tensor")), "0,1");
        CHECK_STR(cards(pick("1", v)), "1");
        CHECK(pick("1", v).warning.empty());
        c = pick("all", v, "peer");
        CHECK_STR(cards(c), "0,1");
        CHECK(c.error.empty() && c.warning.empty());
        CHECK_STR(pick("2", v).error, "gpu 2: 2 GPUs are visible (0-1)");
        CHECK_STR(pick("0,2", v, "peer").error, "gpu 2: 2 GPUs are visible (0-1)");
        CHECK_STR(pick("0,0", v).error, "gpu 0,0: GPU 0 is listed twice");
        // shares: normalized, in the order of gpu
        c = pick("0,1", v, "peer", "3,1");
        CHECK(c.error.empty() && c.shares.size() == 2 && c.shares[0] == 0.75 && c.shares[1] == 0.25);
        for (const char* ratio : {"6,2", "0.3,0.1", "3e0,1E+0", "+3,1", "3e-300,1e-300"})
            CHECK(pick("0,1", v, "peer", ratio).shares == c.shares);
        // 64 prompt layers put the first cut exactly at 45.5. Rounding the inputs separately lost one layer.
        for (const char* ratio : {"91,37", "9.1,3.7", "910e-2,37e-1"}) {
            const auto shares = pick("0,1", v, "peer", ratio).shares;
            CHECK(shares.size() == 2 && shares[0] * 64 == 45.5 && shares[1] * 64 == 18.5);
        }
        CHECK(pick("0,1", v, "split", "1e308,1e308").shares == pick("0,1", v, "split", "1,1").shares);
        c = pick("1,0", v, "split", " 1 , 1 ");
        CHECK(c.error.empty() && c.shares.size() == 2 && c.shares[0] == 0.5);
        c = pick("all", v, "tensor", "2.5,7.5");
        CHECK(c.error.empty() && c.shares.size() == 2 && c.shares[0] == 0.25);
        CHECK_STR(gpu_plan_json(v, pick("1,0", v, "peer", "3,1")),
                  "{\"devices\":\"1,0\",\"cards\":[{\"visible\":1,\"token\":\"1\",\"smi\":1,\"name\":\"RTX 5060 Ti\"},"
                  "{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"RTX 5090\"}],\"mode\":\"peer\",\"shares\":[0.75,0.25],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json(v, pick("0,1", v, "split")),
                  "{\"devices\":\"0,1\",\"cards\":[{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"RTX 5090\"},"
                  "{\"visible\":1,\"token\":\"1\",\"smi\":1,\"name\":\"RTX 5060 Ti\"}],\"mode\":\"split\",\"shares\":[],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json(v, pick("0,1", v, "tensor", "1,1")),
                  "{\"devices\":\"0,1\",\"cards\":[{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"RTX 5090\"},"
                  "{\"visible\":1,\"token\":\"1\",\"smi\":1,\"name\":\"RTX 5060 Ti\"}],\"mode\":\"tensor\",\"shares\":[0.5,0.5],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json(v, pick("0", v)),
                  "{\"devices\":\"0\",\"cards\":[{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"RTX 5090\"}],\"mode\":\"\","
                  "\"shares\":[],\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json({}, GpuChoice{}, "qwen4exp", "", 0, 8, 8192, "Qwen3.8-Flash-Next", "--route-tail-skip"),
                  "{\"arch\":\"qwen4exp\",\"model\":\"Qwen3.8-Flash-Next\",\"community_kv\":\"\",\"quality_flags\":\"\",\"quality_window\":\"0\","
                  "\"lossy\":\"--route-tail-skip\",\"spec\":8,\"max_context\":8192,\"devices\":\"\",\"cards\":[],\"mode\":\"\",\"shares\":[],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":0}");
        CHECK_STR(gpu_plan_json({}, GpuChoice{}, "qwen35", "", 0, 0, 0, "Qwen3.8-27B", "", "",
                                "{\"supported\":[\"fp16\",\"k8v5\"],\"default\":\"fp16\",\"experimental\":[\"k8v5\"]}"),
                  "{\"arch\":\"qwen35\",\"model\":\"Qwen3.8-27B\",\"community_kv\":\"\",\"quality_flags\":\"\",\"quality_window\":\"0\","
                  "\"lossy\":\"\",\"kv\":{\"supported\":[\"fp16\",\"k8v5\"],\"default\":\"fp16\",\"experimental\":[\"k8v5\"]},"
                  "\"spec\":0,\"max_context\":0,\"devices\":\"\",\"cards\":[],\"mode\":\"\",\"shares\":[],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":0}");
        // every error text of the setting rules
        CHECK_STR(pick("0,1", v).error, "gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("1,0", v).error, "gpu 1,0 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("all", v).error, "gpu all names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("0,1", v, "auto").error, "gpu-mode \"auto\": expected peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("0", v, "peer").error, "gpu-mode peer: gpu names one card (gpu \"0\"); a mode needs two or more");
        CHECK_STR(pick("", v, "split").error, "gpu-mode split: gpu names one card (gpu \"0\"); a mode needs two or more");
        CHECK_STR(pick("1", v, "tensor").error, "gpu-mode tensor: gpu names one card (gpu \"1\"); a mode needs two or more");
        CHECK_STR(pick("0", v, "peer", "1").error, "gpu-mode peer: gpu names one card (gpu \"0\"); a mode needs two or more");
        CHECK_STR(pick("0", v, "", "1").error, "gpu-share: gpu names one card (gpu \"0\"); shares need two or more");
        CHECK_STR(pick("", v, "", "3,1").error, "gpu-share: gpu names one card (gpu \"0\"); shares need two or more");
        CHECK_STR(pick("0,1", v, "peer", "3").error, "gpu-share \"3\": expected one positive number per card of gpu (2 cards), like 3,1");
        CHECK_STR(pick("0,1", v, "peer", "3,1,1").error, "gpu-share \"3,1,1\": expected one positive number per card of gpu (2 cards), like 3,1");
        for (const char* bad : {"0,1", "-1,2", "a,b", "3,", ",1", "nan,1", "inf,1", "1 2", "1e,2", "1e999,2",
                                "1e-999,1", "1e-308,1e308", "0x1,2", "++1,2"}) {
            char b[160];
            std::snprintf(b, sizeof b, "gpu-share \"%s\": expected one positive number per card of gpu (2 cards), like 3,1", bad);
            CHECK_STR(pick("0,1", v, "split", bad).error, b);
        }
        CHECK_STR(pick("all", v, "peer", "1,1,1").error, "gpu-share \"1,1,1\": expected one positive number per card of gpu (2 cards), like 3,1");
        CHECK(pick("0,1", v, "peer", "3,1").cards.size() == 2);
        CHECK(pick("0,1", v, "peer", "3,1").error.empty());
        CHECK(pick("0,2", v, "peer", "3").cards.empty());   // the card number is checked first
    }
    // one visible card: all names one card
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5090", 12, kOursMinor, 1792, 32)};
        CHECK_STR(cards(pick("all", v)), "0");
        CHECK_STR(pick("all", v, "peer").error, "gpu-mode peer: gpu names one card (gpu \"all\"); a mode needs two or more");
        CHECK_STR(pick("all", v, "", "1,1").error, "gpu-share: gpu names one card (gpu \"all\"); shares need two or more");
        CHECK(pick("", v).warning.empty());
        const std::vector<GpuCard> none;
        CHECK_STR(pick("all", none).error, "gpu all: no GPU is visible");
        CHECK_STR(pick("all", none, "", "", false).error, "gpu all: GPUs not listable (no NVML)");
    }
    // The model's side: the mode it runs and the cards it takes.
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5090", 12, kOursMinor, 1792, 32), card(1, "RTX 5060 Ti", 12, kOursMinor, 448, 16),
                                        card(2, "RTX 5060 Ti", 12, kOursMinor, 448, 16), card(3, "RTX 5060 Ti", 12, kOursMinor, 448, 16),
                                        card(4, "RTX 5060 Ti", 12, kOursMinor, 448, 16)};
        const GpuModes hy4{4, 0, 0}, dense{2, 8, 0}, flash{4, 8, 0};
        CHECK_STR(check_gpu_modes(pick("0,1", v, "peer"), "Hy4-flash", hy4), "");
        CHECK_STR(check_gpu_modes(pick("0,1,2,3", v, "peer"), "Hy4-flash", hy4), "");
        CHECK_STR(check_gpu_modes(pick("0", v), "Hy4-flash", hy4), "");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "split"), "Hy4-flash", hy4), "gpu-mode split: Hy4-flash does not run it; it runs peer");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "tensor"), "Qwen3.8-27B", dense),
                  "gpu-mode tensor: Qwen3.8-27B does not run it (not built); it runs peer or split");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "tensor"), "Hy4-flash", hy4), "gpu-mode tensor: Hy4-flash does not run it (not built); it runs peer");
        // a model that runs no multi-card mode (Gemma 4) still names what it runs
        CHECK_STR(check_gpu_modes(pick("0,1", v, "split"), "Gemma-4-31B", GpuModes{0, 0, 0}), "gpu-mode split: Gemma-4-31B does not run it; it runs on one card");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "peer"), "Gemma-4-31B", GpuModes{0, 0, 0}), "gpu-mode peer: Gemma-4-31B does not run it; it runs on one card");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "tensor"), "Gemma-4-31B", GpuModes{0, 0, 0}), "gpu-mode tensor: Gemma-4-31B does not run it; it runs on one card");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "peer"), "Inkling-2-Mini", GpuModes{0, 2, 0}), "gpu-mode peer: Inkling-2-Mini does not run it; it runs split");
        CHECK_STR(check_gpu_modes(pick("0,1,2,3,4", v, "peer"), "Hy4-flash", hy4),
                  "gpu-mode peer: Hy4-flash takes at most 4 cards (the main card and 3 peers); gpu names 5");
        CHECK_STR(check_gpu_modes(pick("all", v, "peer"), "Hy4-flash", hy4),
                  "gpu-mode peer: Hy4-flash takes at most 4 cards (the main card and 3 peers); gpu names 5");
        CHECK_STR(check_gpu_modes(pick("0,1,2", v, "peer"), "Qwen3.8-27B", dense),
                  "gpu-mode peer: Qwen3.8-27B takes at most 2 cards (the main card and 1 peer); gpu names 3");
        CHECK_STR(check_gpu_modes(pick("0,1,2", v, "split"), "Qwen3.8-27B", dense), "");
        CHECK_STR(check_gpu_modes(pick("0,1,2,3,4", v, "split"), "Qwen3.8-Flash-Next", flash), "");
        CHECK_STR(check_gpu_modes(pick("0,1,2,3,4", v, "peer"), "Qwen3.8-Flash-Next", flash),
                  "gpu-mode peer: Qwen3.8-Flash-Next takes at most 4 cards (the main card and 3 peers); gpu names 5");
        // an sm_89 peer, which only a -DPEER_ADA=ON build lists: a model whose peer kernels that build does not compile refuses it
        const std::vector<GpuCard> ada = {card(0, "RTX 5090", 12, kOursMinor, 1792, 32), card(1, "RTX 4060 Ti", 8, 9, 288, 16)};
        GpuChoice two;
        two.cards = {0, 1};
        two.mode = GpuMode::Peer;
        CHECK_STR(check_gpu_modes(two, "Hy4-flash", hy4, ada), "gpu-mode peer: GPU 1 (RTX 4060 Ti) is sm_89; Hy4-flash runs peer on " + kOurs + " cards");
        CHECK_STR(check_gpu_modes(two, "Qwen3.8-Flash-Next", GpuModes{4, 8, 0, true}, ada), "");
        // an sm_86 peer (a -DPEER_AMPERE=ON build) is refused by the same models
        const std::vector<GpuCard> ampere = {card(0, "RTX 5090", 12, kOursMinor, 1792, 32), card(1, "RTX 3090", 8, 6, 936, 24)};
        CHECK_STR(check_gpu_modes(two, "Hy4-flash", hy4, ampere), "gpu-mode peer: GPU 1 (RTX 3090) is sm_86; Hy4-flash runs peer on " + kOurs + " cards");
        CHECK_STR(check_gpu_modes(two, "Qwen3.8-Flash-Next", GpuModes{4, 8, 0, true}, ampere), "");
    }
    // The same cards with the slower one first.
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5060 Ti", 12, kOursMinor, 448, 16), card(1, "RTX 5090", 12, kOursMinor, 1792, 32)};
        CHECK_STR(cards(pick("all", v, "split")), "0,1");   // the order is the user's: GPU 0 is main
        CHECK_STR(cards(pick("1,0", v, "split")), "1,0");
        CHECK_STR(cards(pick("", v)), "0");
    }
    // Four mixed cards, one of them not Blackwell: all takes them all and refuses the one that cannot run.
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5070 Ti", 12, kOursMinor, 896, 16), card(1, "RTX 3090", 8, 6, 936, 24),
                                        card(2, "RTX 5090", 12, kOursMinor, 1792, 32), card(3, "RTX 5060 Ti", 12, kOursMinor, 448, 16)};
#if defined(BASALT_PEER_AMPERE)
        CHECK_STR(pick("all", v, "peer").error, "");
#else
        CHECK_STR(pick("all", v, "peer").error, "gpu-mode peer: GPU 1 (RTX 3090) is sm_86; peer takes sm_86 in a -DPEER_AMPERE=ON build");
#endif
        CHECK_STR(pick("0,2,3", v, "peer").error, "");
        CHECK_STR(cards(pick("3,2,0", v, "split")), "3,2,0");
        CHECK_STR(pick("0,1", v, "split").error,
                  "gpu-mode split: GPU 1 (RTX 3090) is sm_86; split and tensor run on " + kOurs + " cards (peer takes sm_86 in a -DPEER_AMPERE=ON build)");
        CHECK_STR(pick("0,1", v, "tensor").error,
                  "gpu-mode tensor: GPU 1 (RTX 3090) is sm_86; split and tensor run on " + kOurs + " cards (peer takes sm_86 in a -DPEER_AMPERE=ON build)");
        GpuChoice c = pick("", v);
        CHECK_STR(cards(c), "0");
#if defined(BASALT_PEER_AMPERE)
        CHECK_STR(c.warning, "GPU 1 (RTX 3090), GPU 2 (RTX 5090), GPU 3 (RTX 5060 Ti) unused; to use more cards set gpu (0,1 or all) and gpu-mode");
#else
        CHECK_STR(c.warning, "GPU 2 (RTX 5090), GPU 3 (RTX 5060 Ti) unused; to use more cards set gpu (0,1 or all) and gpu-mode");
#endif
        CHECK_STR(pick("1", v).error, "gpu 1: GPU 1 (RTX 3090) is sm_86; the main card must be " + kOurs);
        CHECK_STR(pick("1,0", v, "peer").error, "gpu 1,0: GPU 1 (RTX 3090) is sm_86; the main card must be " + kOurs);
    }
    // An Ada (sm_89) card: never the main card; a peer only in a -DPEER_ADA=ON build; never in split or tensor
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5080", 12, kOursMinor, 960, 16), card(1, "RTX 4060 Ti", 8, 9, 288, 16)};
        CHECK_STR(pick("1,0", v, "peer").error, "gpu 1,0: GPU 1 (RTX 4060 Ti) is sm_89; the main card must be " + kOurs);
        CHECK_STR(pick("1,0", v, "split").error, "gpu 1,0: GPU 1 (RTX 4060 Ti) is sm_89; the main card must be " + kOurs);
        CHECK_STR(pick("1", v).error, "gpu 1: GPU 1 (RTX 4060 Ti) is sm_89; the main card must be " + kOurs);
        CHECK_STR(pick("0,1", v, "split").error,
                  "gpu-mode split: GPU 1 (RTX 4060 Ti) is sm_89; split and tensor run on " + kOurs + " cards (peer takes sm_89 in a -DPEER_ADA=ON build)");
        CHECK_STR(pick("all", v, "tensor").error,
                  "gpu-mode tensor: GPU 1 (RTX 4060 Ti) is sm_89; split and tensor run on " + kOurs + " cards (peer takes sm_89 in a -DPEER_ADA=ON build)");
#if defined(BASALT_PEER_ADA)
        CHECK_STR(cards(pick("0,1", v, "peer")), "0,1");
        CHECK_STR(cards(pick("all", v, "peer")), "0,1");
#else
        CHECK_STR(pick("0,1", v, "peer").error, "gpu-mode peer: GPU 1 (RTX 4060 Ti) is sm_89; peer takes sm_89 in a -DPEER_ADA=ON build");
        CHECK_STR(pick("all", v, "peer").error, "gpu-mode peer: GPU 1 (RTX 4060 Ti) is sm_89; peer takes sm_89 in a -DPEER_ADA=ON build");
#endif
    }
    // A data-centre Ampere card (sm_80): the Ampere option covers the line, not only sm_86
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5090", 12, kOursMinor, 1792, 32), card(1, "A100-PCIE-40GB", 8, 0, 1555, 40)};
        CHECK_STR(pick("1,0", v, "peer").error, "gpu 1,0: GPU 1 (A100-PCIE-40GB) is sm_80; the main card must be " + kOurs);
        CHECK_STR(pick("1", v).error, "gpu 1: GPU 1 (A100-PCIE-40GB) is sm_80; the main card must be " + kOurs);
        CHECK_STR(pick("0,1", v, "split").error,
                  "gpu-mode split: GPU 1 (A100-PCIE-40GB) is sm_80; split and tensor run on " + kOurs +
                      " cards (peer takes sm_80 in a -DPEER_AMPERE=ON build)");
#if defined(BASALT_PEER_AMPERE)
        CHECK_STR(cards(pick("0,1", v, "peer")), "0,1");
        CHECK_STR(cards(pick("all", v, "peer")), "0,1");
#else
        CHECK_STR(pick("0,1", v, "peer").error,
                  "gpu-mode peer: GPU 1 (A100-PCIE-40GB) is sm_80; peer takes sm_80 in a -DPEER_AMPERE=ON build");
        CHECK_STR(pick("all", v, "peer").error,
                  "gpu-mode peer: GPU 1 (A100-PCIE-40GB) is sm_80; peer takes sm_80 in a -DPEER_AMPERE=ON build");
#endif
    }
    // A laptop's own card beside a desktop card in an enclosure: the order is the user's, and unset is GPU 0 alone.
    {
        const std::vector<GpuCard> v = {card(0, "RTX 5080 Laptop GPU", 12, kOursMinor, 896, 16), card(1, "RTX 5090", 12, kOursMinor, 1792, 32)};
        CHECK_STR(cards(pick("1,0", v, "peer")), "1,0");
        CHECK_STR(cards(pick("", v)), "0");
        CHECK(!pick("", v).warning.empty());
    }
    // A first card Basalt cannot run: unset is an error.
    {
        const std::vector<GpuCard> v = {card(0, "RTX 4090", 8, 9, 1008, 24), card(1, "RTX 5090", 12, kOursMinor, 1792, 32)};
        CHECK_STR(pick("", v).error, "gpu 0: GPU 0 (RTX 4090) is sm_89; the main card must be " + kOurs);
        CHECK_STR(pick("all", v, "peer").error, "gpu all: GPU 0 (RTX 4090) is sm_89; the main card must be " + kOurs);
        CHECK_STR(cards(pick("1", v)), "1");
    }
    // The other Blackwell as the first card: the refusal names the package that runs it; any other card keeps the plain text.
    {
        const std::string integrated = "sm_121, an integrated Blackwell: this build is for sm_120 (discrete cards); use the arm64 package "
                                       "(basalt-vX.Y.Z-linux-arm64 or -windows-arm64)";
        const std::string discrete = "sm_120, a discrete Blackwell: this build is for sm_121 (integrated Blackwell); use the x64 package "
                                     "(basalt-vX.Y.Z-linux-x64 or -windows-x64)";
        CHECK_STR(basalt::core::cuda_cc_package_hint(12, 1, 120), integrated);
        CHECK_STR(basalt::core::cuda_cc_package_hint(12, 0, 121), discrete);
        CHECK_STR(basalt::core::cuda_cc_package_hint(12, 0, 120), "");
        CHECK_STR(basalt::core::cuda_cc_package_hint(12, 1, 121), "");
        CHECK_STR(basalt::core::cuda_cc_package_hint(8, 9, 120), "");
        CHECK_STR(basalt::core::cuda_cc_package_hint(8, 9, 121), "");
        CHECK_STR(basalt::core::cuda_cc_package_hint(10, 0, 120), "");
        const std::vector<GpuCard> v = {card(0, "RTX Spark N1X", 12, 1 - kOursMinor, 273, 128), card(1, "RTX 5090", 12, kOursMinor, 1792, 32)};
        const std::string other = kOursMinor == 0 ? integrated : discrete;
        CHECK_STR(pick("", v).error, "gpu 0: GPU 0 (RTX Spark N1X) is " + other);
        CHECK_STR(pick("0,1", v, "peer").error, "gpu 0,1: GPU 0 (RTX Spark N1X) is " + other);
        CHECK_STR(cards(pick("1", v)), "1");
    }
    // No card list (no management library, no CUDA_VISIBLE_DEVICES): numbers pass, all cannot run.
    {
        const std::vector<GpuCard> none;
        CHECK_STR(cards(pick("", none, "", "", false)), "0");
        CHECK(pick("", none, "", "", false).warning.empty());
        CHECK_STR(cards(pick("3,1", none, "peer", "", false)), "3,1");
        CHECK_STR(pick("3,1", none, "", "", false).error, "gpu 3,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK(!pick("all", none, "", "", false).error.empty());
        CHECK_STR(pick("", none, "", "", true).error, "gpu: no GPU is visible");
    }
    // Under CUDA_VISIBLE_DEVICES the numbers count within its list, and the narrowed list keeps its tokens.
    {
        basalt::platform::set_env("CUDA_VISIBLE_DEVICES", "1,0");
        bool known = false;
        const std::vector<GpuCard> v = visible_gpus(known);
        CHECK(known && v.size() == 2);
        if (v.size() == 2) {
            CHECK_STR(v[0].token, "1");
            CHECK_STR(v[1].token, "0");
            apply_gpus(v, pick("1", v).cards);
            const char* now = std::getenv("CUDA_VISIBLE_DEVICES");
            CHECK_STR(now ? now : "", "0");
            const char* order = std::getenv("CUDA_DEVICE_ORDER");
            CHECK_STR(order ? order : "", "PCI_BUS_ID");
        }
        basalt::platform::set_env("CUDA_VISIBLE_DEVICES", "-1");
        CHECK(visible_gpus(known).empty() && known);
    }
    // Offload flags name an nvidia-smi card; each extra card is appended after the model's cards and its flag becomes
    // its CUDA ordinal. Cards of different capacities are just numbers here.
    {
        const std::vector<GpuCard> v = {card(0, "Card 0", 12, kOursMinor, 1792, 32),
                                        card(1, "Card 1", 12, kOursMinor, 960, 16),
                                        card(2, "Card 2", 12, kOursMinor, 504, 12),
                                        card(3, "Card 3", 12, kOursMinor, 272, 8)};
        std::vector<int> applied, ord;
        CHECK_STR(place_offload_cards(v, {0}, {{1, "--vision-gpu"}}, applied, ord), "");
        CHECK(applied == std::vector<int>({0, 1}) && ord == std::vector<int>({1}));
        // Main card is not appended again: the flag resolves to CUDA device 0.
        CHECK_STR(place_offload_cards(v, {0}, {{0, "--vision-gpu"}}, applied, ord), "");
        CHECK(applied == std::vector<int>({0}) && ord == std::vector<int>({0}));
        // A card already chosen as the model's second card keeps its chosen ordinal.
        CHECK_STR(place_offload_cards(v, {0, 2}, {{2, "--drafter-gpu"}}, applied, ord), "");
        CHECK(applied == std::vector<int>({0, 2}) && ord == std::vector<int>({1}));
        // A different main card: nvidia-smi 2 is ordinal 0, the appended card is ordinal 1.
        CHECK_STR(place_offload_cards(v, {2}, {{3, "--vision-gpu"}}, applied, ord), "");
        CHECK(applied == std::vector<int>({2, 3}) && ord == std::vector<int>({1}));
        // The same card requested twice shares one entry.
        CHECK_STR(place_offload_cards(v, {0}, {{1, "--drafter-gpu"}, {1, "--drafter-gpu"}}, applied, ord), "");
        CHECK(applied == std::vector<int>({0, 1}) && ord == std::vector<int>({1, 1}));
        // Requests on different cards each keep their own ordinal, in the requested order.
        CHECK_STR(place_offload_cards(v, {0}, {{1, "--vision-gpu"}, {3, "--drafter-gpu"}}, applied, ord), "");
        CHECK(applied == std::vector<int>({0, 1, 3}) && ord == std::vector<int>({1, 2}));
        // A hidden or nonexistent card is refused with its flag's name.
        CHECK_STR(place_offload_cards(v, {0}, {{9, "--drafter-gpu"}}, applied, ord),
                  "--drafter-gpu 9: GPU 9 not visible in this process");
        CHECK_STR(place_offload_cards(v, {0}, {{7, "--vision-gpu"}}, applied, ord),
                  "--vision-gpu 7: GPU 7 not visible in this process");
        // The placements carry the role, the card the user named, its visible index and CUDA ordinal, and the plan
        // JSON names them when present (absent when empty, so existing plans stay as they were).
        std::vector<OffloadPlacement> placed;
        CHECK_STR(place_offload_cards(v, {0}, {{1, "--vision-gpu"}, {3, "--drafter-gpu"}}, applied, ord, &placed), "");
        CHECK(placed.size() == 2 && placed[0].role == "vision" && placed[0].flag == "--vision-gpu" &&
              placed[0].card == 1 && placed[0].visible == 1 && placed[0].device == 1 &&
              placed[0].info.name == "Card 1" && placed[0].label == "GPU 1 (Card 1)");
        CHECK(placed.size() == 2 && placed[1].role == "drafter" && placed[1].card == 3 && placed[1].device == 2);
        const GpuChoice one = pick("0", v);
        const std::string with_off = gpu_plan_json(v, one, {}, {}, 1, 0, 0, {}, {}, {}, {}, {}, placed);
        CHECK(with_off.find("\"offload\":[{\"role\":\"vision\",\"flag\":\"--vision-gpu\",\"card\":1,\"visible\":1,"
                            "\"device\":1,\"name\":\"Card 1\",\"label\":\"GPU 1 (Card 1)\"},") != std::string::npos);
        CHECK(gpu_plan_json(v, one).find("offload") == std::string::npos);
        // A narrowed, reordered view: physical card 3 is visible first, but the model on card 2 takes CUDA ordinal 0.
        // Both roles must survive in the plan while sharing a single entry in the applied device list.
        const std::vector<GpuCard> reordered = {v[3], v[2]};
        CHECK_STR(place_offload_cards(reordered, {1}, {{3, "--vision-gpu"}, {3, "--drafter-gpu"}}, applied, ord, &placed), "");
        CHECK(applied == std::vector<int>({1, 0}) && ord == std::vector<int>({1, 1}));
        CHECK(placed.size() == 2 && placed[0].role == "vision" && placed[1].role == "drafter");
        for (const auto& p : placed)
            CHECK(p.card == 3 && p.visible == 0 && p.device == 1 && p.info.name == "Card 3");
        // A hidden physical card is not a valid target just because its number is a visible index.
        CHECK_STR(place_offload_cards(reordered, {1}, {{0, "--vision-gpu"}}, applied, ord),
                  "--vision-gpu 0: GPU 0 not visible in this process");
        // An offload card of an older architecture cannot run the encoder/drafter kernels built for this build.
        const std::vector<GpuCard> mixed = {card(0, "RTX 5090", 12, kOursMinor, 1792, 32),
                                            card(1, "RTX 4060 Ti", 8, 9, 288, 16)};
        CHECK_STR(place_offload_cards(mixed, {0}, {{1, "--vision-gpu"}}, applied, ord, &placed),
                  "--vision-gpu 1: GPU 1 (RTX 4060 Ti) is sm_89; the vision runs on " + basalt::core::cuda_cc_name() + " cards");
        CHECK_STR(place_offload_cards(mixed, {0}, {{1, "--drafter-gpu"}}, applied, ord, &placed),
                  "--drafter-gpu 1: GPU 1 (RTX 4060 Ti) is sm_89; the drafter runs on " + basalt::core::cuda_cc_name() + " cards");
    }
    CHECK_STR(gpu_identity(3), "0,1,2");
    if (g_fail) { std::printf("gpu_select_test: %d failures\n", g_fail); return 1; }
    std::printf("gpu_select_test: ok\n");
    return 0;
}
