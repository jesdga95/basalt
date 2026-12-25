// tests/core/expert_tier_late_test.cpp - ExpertTierSpec::late_places: the CPU share of a window reads the file's experts
// itself (read_late), they join the RAM tier in place at the window's lookup, and RAM and the card's copies hold different
// experts. After every step each expert the tier names, wherever it is, has the pack's bytes. Needs a GPU.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 2, kExperts = 64, kPicks = 6, kDim = 1024, kQ4K = 12;
constexpr int kRam = 16, kCard = 12, kLate = 3;

struct Pack {
    std::string path;
    std::vector<uint8_t> data;
    uint64_t bytes = 0;   ///< of an expert
    int fd = -1;

    explicit Pack(uint64_t expert) : path(std::string(BASALT_TEST_TMPDIR) + "/expert_tier_late_test.bin"), bytes(expert) {
        data.resize((size_t) kLayers * kExperts * bytes);
        std::mt19937_64 rng(11);
        for (size_t i = 0; i + 8 <= data.size(); i += 8) {
            const uint64_t x = rng();
            std::memcpy(&data[i], &x, 8);
        }
        std::ofstream(path, std::ios::binary | std::ios::trunc).write((const char*) data.data(), (std::streamsize) data.size());
        fd = platform::open_fd_utf8(path);
    }
    const uint8_t* expert(int l, int e) const { return data.data() + ((size_t) l * kExperts + (size_t) e) * bytes; }
};

core::ExpertTierSpec spec_of(const Pack& pack, int card) {
    core::ExpertTierSpec s;
    s.area = "basalt test";
    s.name = "late";
    s.n_layers = kLayers;
    s.n_expert = kExperts;
    s.top_k = kPicks;
    s.n_embd = s.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) s.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * pack.bytes, pack.bytes, 0.f});
    s.path = pack.path;
    s.fd = pack.fd;
    s.range = core::FileRange(pack.path, 0, pack.data.size());
    s.diag_tier_ram = kRam;
    s.diag_tier_vram = card;
    s.admit_uses = 2;
    s.victim_half_life = 64;
    s.low_ram = true;
    s.late_places = kLate;
    return s;
}

struct Places { int card = 0, ram = 0, both = 0; };

// Every expert the tier names, on the card or in RAM, against the pack.
Places check_all(const core::ExpertTier& tier, const Pack& pack) {
    Places n;
    std::vector<uint8_t> back((size_t) pack.bytes);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source at = tier.locate(l, e);
            const bool ram = tier.ram_table()[(size_t) l * kExperts + (size_t) e] >= 0;
            n.card += at.dev != nullptr;
            n.ram += ram;
            n.both += at.dev && ram;
            if (at.dev) {
                CHECK(cudaMemcpy(back.data(), at.dev, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), pack.expert(l, e), back.size()) == 0);
            }
            if (ram) CHECK(std::memcmp(tier.host_blob(l, e), pack.expert(l, e), (size_t) pack.bytes) == 0);
        }
    return n;
}

// What a window's CPU share does for one layer: the experts neither the card nor RAM holds, in rounds of at most late_places.
int read_window(core::ExpertTier& tier, const Pack& pack, int layer, const std::vector<int32_t>& ids) {
    std::vector<core::ExpertTier::LateRead> x;
    for (int32_t e : ids) {
        const core::ExpertTier::Source at = tier.locate(layer, e);
        if (!at.dev && !at.pinned) x.push_back({e, nullptr, nullptr});
    }
    int reads = 0;
    std::string err;
    for (size_t from = 0; from < x.size();) {
        const int n = tier.read_late(layer, x.data() + from, (int) (x.size() - from));
        CHECK(n >= 1 && n <= kLate);
        if (n < 1) break;
        CHECK(tier.wait_late(err));
        for (int i = 0; i < n; ++i) {
            const core::ExpertTier::LateRead& r = x[from + (size_t) i];
            CHECK(!r.state || r.state->load() == core::FileReads::State::Ready);
            CHECK(r.at && std::memcmp(r.at, pack.expert(layer, r.expert), (size_t) pack.bytes) == 0);
            reads += r.state != nullptr;
        }
        from += (size_t) n;
    }
    return reads;
}

bool open(core::ExpertTier& tier, uint64_t bytes, bool homes, float* rows) {
    core::ExpertTier::Reserve reserve;
    // room for about half the card's slots in the arrangement tested, the rest beside them: those close for a prompt
    size_t free_b = 0, total_b = 0;
    CHECK(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    const uint64_t keep = free_b - (uint64_t) (kCard / 2 + 1) * kLayers * bytes;
    reserve.homes = homes ? keep : 1ull << 40;
    reserve.copies = homes ? 0 : keep;
    core::LoadPlan plan;
    core::Loader loader;
    std::string err;
    if (tier.open(reserve, rows, plan, err) && loader.run(plan, err) && tier.attach(err)) return true;
    std::fprintf(stderr, "late: %s\n", err.c_str());
    ++g_fail;
    return false;
}

void windows(const Pack& pack, bool homes, float* rows) {
    core::ExpertTier tier(spec_of(pack, kCard));
    if (!open(tier, pack.bytes, homes, rows)) return;
    CHECK(tier.late_reads());
    CHECK((tier.main_card_homes() > 0) == homes);
    CHECK(tier.gpu_slots() == kLayers * kCard);
    int closed = 0;
    std::mt19937 rng(homes ? 3 : 4);
    std::string err;
    int reads = 0, again = 0;
    for (int t = 0; t < 160; ++t) {
        tier.begin_token(1);
        for (int l = 0; l < kLayers; ++l) {
            // a warm set that drifts, and a cold pick or two: hits, promotions and evictions all happen
            std::vector<int32_t> ids;
            while ((int) ids.size() < kPicks) {
                const int32_t e = rng() % 4 ? (int32_t) ((rng() % 20 + (uint32_t) t / 16) % kExperts) : (int32_t) (rng() % kExperts);
                if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
            }
            reads += read_window(tier, pack, l, ids);
            if (t % 5 == 0) again += read_window(tier, pack, l, {ids[0]});   // a second row's pick of the same expert
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(l, ids.data(), kPicks, lk, err));
            tier.promote(l, lk);
        }
        CHECK(tier.await_reads(err));
        tier.settle();
        const Places n = check_all(tier, pack);
        CHECK(n.ram <= kLayers * kRam);
        CHECK(!tier.tier_failed());
        if (t % 40 == 39) {   // a prompt closes the slots beside the base arena and gives them back
            const int before = check_all(tier, pack).card;
            tier.shrink();
            CHECK(tier.gpu_slots() < kLayers * kCard);
            closed += before - check_all(tier, pack).card;
            tier.grow();
            tier.settle();
            check_all(tier, pack);
        }
    }
    const Places n = check_all(tier, pack);
    CHECK(closed > 0);
    CHECK(reads > kExperts);
    CHECK(n.card + n.ram - n.both > kLayers * kRam);   // together they hold more than RAM alone
    std::printf("expert_tier_late_test: %s: %d reads, %d of a repeated pick; at the end %d on the card, %d in RAM, %d on both\n",
                homes ? "homes" : "copies", reads, again, n.card, n.ram, n.both);
}

// A file that ends early: the read says so, and what it did not bring is not handed out later as if it were there.
void failure(const Pack& pack, float* rows) {
    core::ExpertTier tier(spec_of(pack, kCard));
    if (!open(tier, pack.bytes, true, rows)) return;
    int cold = kExperts - 1;
    while (cold >= 0 && (tier.locate(1, cold).dev || tier.locate(1, cold).pinned)) --cold;
    CHECK(cold >= 0);
    std::error_code held;
    std::filesystem::resize_file(pack.path, 4096, held);
    if (held) {   // Windows does not cut a file that is open
        std::printf("expert_tier_late_test: a file that ends early: skipped (%s)\n", held.message().c_str());
        return;
    }
    std::string err;
    for (int round = 0; round < 2; ++round) {
        core::ExpertTier::LateRead x{cold, nullptr, nullptr};
        CHECK(tier.read_late(1, &x, 1) == 1);
        CHECK(x.state != nullptr);   // read again, not found
        CHECK(!tier.wait_late(err) && !err.empty());
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_late_test: no GPU, skipped\n");
        return 77;
    }
    float* rows = nullptr;
    CHECK(cudaHostAlloc((void**) &rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    const uint64_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    const uint64_t page = platform::DirectFile::alignment();
    for (const uint64_t bytes : {(blob + page - 1) / page * page, blob + 2304}) {   // whole pages (Mistral 5's), and not
        const Pack pack(bytes);
        CHECK(pack.fd >= 0);
        windows(pack, /*homes=*/true, rows);
        windows(pack, /*homes=*/false, rows);
        failure(pack, rows);
        std::error_code held;
        std::filesystem::remove(pack.path, held);
    }
    cudaFreeHost(rows);
    if (g_fail == 0) std::printf("expert_tier_late_test: ok\n");
    return g_fail ? 1 : 0;
}
