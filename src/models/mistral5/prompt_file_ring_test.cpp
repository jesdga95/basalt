// src/models/mistral5/prompt_file_ring_test.cpp - a pass's file-only experts reach the staging byte for byte through the ring of banks,
// ahead of their layers and never from a bank read into again too early (no GPU).
#include "models/mistral5/prompt_file_ring.hpp"

#include "basalt/core/sidecar.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

namespace {

using basalt::models::mistral5::PromptFileRing;
using Plan = std::vector<std::vector<PromptFileRing::Expert>>;   // [layer]

int g_fail = 0;
#define CHECK(c)                                                    \
    do {                                                            \
        if (!(c)) {                                                 \
            std::printf("%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                               \
        }                                                           \
    } while (0)

constexpr int kExperts = 24;
constexpr uint8_t kUntouched = 0x5a;
// longer and shorter than a read's piece and than a page; the file ends with the last expert, inside a page
const std::vector<uint64_t> kBlob = {70001, (256u << 10) + 13, 4096, 100, 300000, 12289};
constexpr uint64_t kLargest = 300000;
constexpr uint64_t kSection = 777;   // the experts start inside a page

std::vector<uint8_t> g_file;

uint64_t expert_at(int layer, int e) {
    uint64_t at = kSection;
    for (int l = 0; l < layer; ++l) at += kBlob[(size_t) l] * kExperts;
    return at + kBlob[(size_t) layer] * (uint64_t) e;
}

// `counts[l]` experts of each layer picked at random, their staging slots in another order than their places in the file.
Plan make_plan(std::mt19937& rng, const std::vector<int>& counts) {
    Plan plan(counts.size());
    for (size_t l = 0; l < counts.size(); ++l) {
        std::vector<int> pick((size_t) kExperts);
        for (int e = 0; e < kExperts; ++e) pick[(size_t) e] = e;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int i = 0; i < counts[l]; ++i) plan[l].push_back({expert_at((int) l, pick[(size_t) i]), kBlob[l], counts[l] - 1 - i});
    }
    return plan;
}

enum class Lag { None, Waited, Random };

// The card's side. Copies queued from a bank read its bytes only when they run: at once, when somebody waits for them, or at some query.
// They run in the order they were queued, as a stream's do.
struct Card final : PromptFileRing::Copies {
    struct Copy {
        const uint8_t* from;
        const uint8_t* want;
        uint8_t* to;
        uint64_t bytes;
    };
    struct Job {
        int bank;
        std::vector<Copy> copies;
    };
    Lag lag;
    std::mt19937 rng{11};
    std::deque<Job> out;
    const Plan* plan = nullptr;
    int layer = 0;
    std::vector<std::vector<uint8_t>> staging;   // [layer] kExperts slots of kLargest bytes
    int reads = 0, waits = 0, queued = 0;        // banks given to a read, waited for, and copied from
    bool refuse = false;

    explicit Card(Lag l) : lag(l) {}

    void begin(const Plan& p) {
        plan = &p;
        staging.assign(p.size(), std::vector<uint8_t>((size_t) kExperts * kLargest, kUntouched));
        reads = waits = queued = 0;
    }
    bool is_out(int bank) const {
        return std::any_of(out.begin(), out.end(), [&](const Job& j) { return j.bank == bank; });
    }
    void run_one() {
        for (const Copy& c : out.front().copies) {
            CHECK(std::memcmp(c.from, c.want, c.bytes) == 0);   // the bank still holds what landed in it
            std::memcpy(c.to, c.from, c.bytes);
        }
        out.pop_front();
    }
    void run_through(int bank) {
        while (is_out(bank)) run_one();
    }
    void finish() {
        while (!out.empty()) run_one();
    }

    bool over(int bank) override {
        if (lag == Lag::Random && rng() % 2) run_through(bank);
        if (is_out(bank)) return false;
        ++reads;
        return true;
    }
    bool wait(int bank, std::string&) override {
        run_through(bank);
        ++waits, ++reads;
        return true;
    }
    bool queue(int bank, const std::vector<PromptFileRing::Landed>& experts, std::string& err) override {
        if (refuse) {
            err = "refused";
            return false;
        }
        CHECK(!is_out(bank));
        CHECK(!experts.empty() && experts.size() <= (size_t) PromptFileRing::kBatch);
        Job job{bank, {}};
        const auto& mine = (*plan)[(size_t) layer];
        for (const PromptFileRing::Landed& x : experts) {
            const auto it = std::find_if(mine.begin(), mine.end(), [&](const PromptFileRing::Expert& e) { return e.k == x.k; });
            CHECK(it != mine.end() && it->bytes == x.bytes);
            if (it == mine.end()) continue;
            const uint8_t* want = g_file.data() + it->at;
            CHECK(std::memcmp(x.from, want, x.bytes) == 0);   // landed before its copy is queued
            job.copies.push_back({x.from, want, staging[(size_t) layer].data() + (size_t) x.k * kLargest, x.bytes});
        }
        out.push_back(std::move(job));
        ++queued;
        if (lag == Lag::None) finish();
        return true;
    }

    // Every planned slot holds its expert and nothing past it, every other slot nothing.
    void check() const {
        for (size_t l = 0; l < plan->size(); ++l) {
            std::vector<uint8_t> want(staging[l].size(), kUntouched);
            for (const PromptFileRing::Expert& x : (*plan)[l])
                std::memcpy(want.data() + (size_t) x.k * kLargest, g_file.data() + x.at, x.bytes);
            CHECK(staging[l] == want);
        }
    }
};

struct Banks {
    explicit Banks(int n) : bytes(PromptFileRing::bytes(kLargest, n)) {
        host = (uint8_t*) basalt::platform::alloc_aligned(bytes + PromptFileRing::kAlign, PromptFileRing::kAlign);
        if (host) std::memset(host, 0, bytes), std::memset(host + bytes, kUntouched, PromptFileRing::kAlign);
    }
    ~Banks() {
        CHECK(host && std::all_of(host + bytes, host + bytes + PromptFileRing::kAlign, [](uint8_t b) { return b == kUntouched; }));
        basalt::platform::free_aligned(host);
    }
    Banks(const Banks&) = delete;
    Banks& operator=(const Banks&) = delete;
    uint64_t bytes;
    uint8_t* host;
};

void fill_pass(PromptFileRing& ring, const Plan& plan) {
    ring.begin_pass();
    for (size_t l = 0; l < plan.size(); ++l)
        for (const PromptFileRing::Expert& x : plan[l]) ring.add((int) l, x);
}

bool take(PromptFileRing& ring, Card& card, int layer, std::string& err) {
    card.layer = layer;
    ring.read_ahead(card);
    return ring.take(layer, card, err);
}

void whole_pass(PromptFileRing& ring, Card& card, const Plan& plan) {
    card.begin(plan);
    fill_pass(ring, plan);
    std::string err;
    int batches = 0;
    for (size_t l = 0; l < plan.size(); ++l) {
        CHECK(take(ring, card, (int) l, err));
        batches += ((int) plan[l].size() + PromptFileRing::kBatch - 1) / PromptFileRing::kBatch;
        CHECK(card.queued == batches);   // all of the layer's, none of a later one's
    }
    CHECK(card.reads == batches);
    card.finish();
    card.check();
}

void test_sizes() {
    const uint64_t four = PromptFileRing::bytes(kLargest, 4);
    CHECK(PromptFileRing::banks_in(four, kLargest) == 4);
    CHECK(PromptFileRing::banks_in(four - 1, kLargest) == 3);
    CHECK(PromptFileRing::banks_in(four / 4 - 1, kLargest) == 0);
    CHECK(PromptFileRing::banks_in(0, kLargest) == 0);
    CHECK(PromptFileRing::banks_in(UINT64_MAX, kLargest) == PromptFileRing::kBanks);
}

// Several passes over one ring, each with other experts, for every number of banks and every pace of the card.
void test_passes(const std::string& path, int fd) {
    std::mt19937 rng(7);
    for (int banks = 1; banks <= PromptFileRing::kBanks; ++banks)
        for (const Lag lag : {Lag::None, Lag::Waited, Lag::Random}) {
            const Banks host(banks);
            PromptFileRing ring;
            std::string err;
            CHECK(ring.open(path, fd, g_file.size(), host.host, banks, kLargest, err));
            if (!ring.is_open()) return;
            Card card(lag);
            whole_pass(ring, card, make_plan(rng, {20, 8, 0, 9, 24, 1}));
            whole_pass(ring, card, make_plan(rng, {0, 3, 24, 24, 0, 0}));   // the first and last layers have none
            whole_pass(ring, card, make_plan(rng, {24, 24, 24, 24, 24, 24}));
            whole_pass(ring, card, make_plan(rng, {1, 1, 1, 1, 1, 1}));
        }
}

// The banks fill with the next layers' experts before those are asked for, and wrap only behind the copies.
void test_read_ahead(const std::string& path, int fd) {
    std::mt19937 rng(8);
    const Banks host(PromptFileRing::kBanks);
    PromptFileRing ring;
    std::string err;
    CHECK(ring.open(path, fd, g_file.size(), host.host, PromptFileRing::kBanks, kLargest, err));
    if (!ring.is_open()) return;
    const Plan plan = make_plan(rng, {8, 8, 8, 8, 8, 8});
    Card card(Lag::Waited);
    card.begin(plan);
    fill_pass(ring, plan);
    ring.read_ahead(card);
    CHECK(card.reads == PromptFileRing::kBanks);
    for (int l = 0; l < PromptFileRing::kBanks; ++l) CHECK(take(ring, card, l, err));
    CHECK(card.reads == PromptFileRing::kBanks && card.waits == 0);   // each bank's copy is still out
    CHECK(take(ring, card, 4, err));
    CHECK(card.reads == 5 && card.waits == 1);
    CHECK(take(ring, card, 5, err));
    CHECK(card.reads == 6 && card.waits == 2);   // nothing is read past the last layer
    card.finish();
    card.check();
}

// A pass left in the middle: its reads end, its copies keep their bytes and the next pass takes none of what it had read ahead.
void test_left_pass(const std::string& path, int fd) {
    std::mt19937 rng(9);
    for (int stop = 0; stop < 3; ++stop) {
        const Banks host(PromptFileRing::kBanks);
        PromptFileRing ring;
        std::string err;
        CHECK(ring.open(path, fd, g_file.size(), host.host, PromptFileRing::kBanks, kLargest, err));
        if (!ring.is_open()) return;
        const Plan left = make_plan(rng, {8, 16, 24, 8, 24, 8});
        Card card(Lag::Waited);
        card.begin(left);
        fill_pass(ring, left);
        ring.read_ahead(card);
        for (int l = 0; l < stop; ++l) CHECK(take(ring, card, l, err));
        const Plan next = make_plan(rng, {24, 8, 8, 24, 8, 24});
        fill_pass(ring, next);
        ring.read_ahead(card);
        card.finish();   // the first pass's copies, which its staging still belongs to
        whole_pass(ring, card, next);
        fill_pass(ring, left);
        ring.read_ahead(card);
        ring.close();    // with reads out: they land before the banks may go
        CHECK(!ring.is_open());
        ring.close();
        ring.begin_pass();
    }
}

void test_failures(const std::string& path, int fd) {
    std::mt19937 rng(10);
    const Banks host(PromptFileRing::kBanks);
    PromptFileRing ring;
    std::string err;
    CHECK(!ring.open(path, fd, g_file.size(), nullptr, PromptFileRing::kBanks, kLargest, err) && !err.empty());
    CHECK(!ring.open(path, fd, g_file.size(), host.host + 1, PromptFileRing::kBanks, kLargest, err));
    CHECK(!ring.open(path, fd, g_file.size(), host.host, 0, kLargest, err));
    CHECK(!ring.is_open());
    CHECK(ring.open(path, fd, g_file.size(), host.host, PromptFileRing::kBanks, kLargest, err));
    if (!ring.is_open()) return;
    Card card(Lag::Random);

    // no expert in the file: no read, no bank, no copy
    const Plan none(kBlob.size());
    whole_pass(ring, card, none);
    CHECK(card.reads == 0 && card.waits == 0 && card.queued == 0);

    // an expert that cannot be read fails its own layer, not those read with it
    const Plan good = make_plan(rng, {8, 8, 8, 8, 8, 8});
    Plan bad = good;
    bad[2][3].at = g_file.size() - 10;
    card.begin(bad);
    fill_pass(ring, bad);
    err.clear();
    CHECK(take(ring, card, 0, err));
    CHECK(take(ring, card, 1, err));
    CHECK(!take(ring, card, 2, err));
    CHECK(err.find("layer 2") != std::string::npos);
    card.finish();
    whole_pass(ring, card, good);

    // copies the card refuses
    card.begin(good);
    fill_pass(ring, good);
    card.refuse = true;
    CHECK(!take(ring, card, 0, err));
    CHECK(err == "refused");
    card.refuse = false;
    whole_pass(ring, card, good);

    // a layer passed over would leave its staging as it was
    card.begin(good);
    fill_pass(ring, good);
    CHECK(!take(ring, card, 1, err));
    whole_pass(ring, card, good);
}

void test_spill_sidecar(const std::string& path, int fd) {
    using basalt::core::ExpertSidecarExtent;
    using basalt::core::ExpertSidecarHeader;
    using basalt::core::kExpertSidecarMagic;
    using basalt::core::kSidecarAlign;
    using basalt::core::kSidecarVersion;

    const std::string sc_path = std::string(BASALT_TEST_TMPDIR) + "/mistral5_prompt_file_ring_test.basaltxs";
    const uint64_t aligned = g_file.size() / kSidecarAlign * kSidecarAlign;
    const uint64_t half = (aligned / 2) / kSidecarAlign * kSidecarAlign;
    const std::vector<ExpertSidecarExtent> exts = {
        {0, half / 2 / kSidecarAlign * kSidecarAlign, kSidecarAlign},
        {half, half / 2 / kSidecarAlign * kSidecarAlign, kSidecarAlign + half / 2 / kSidecarAlign * kSidecarAlign},
    };
    std::vector<uint8_t> buf(kSidecarAlign, 0);
    ExpertSidecarHeader hdr{};
    std::memcpy(hdr.magic, kExpertSidecarMagic, sizeof hdr.magic);
    hdr.version = kSidecarVersion;
    hdr.n_extents = (uint32_t) exts.size();
    hdr.source_bytes = g_file.size();
    hdr.data_offset = kSidecarAlign;
    std::memcpy(buf.data(), &hdr, sizeof hdr);
    std::memcpy(buf.data() + sizeof hdr, exts.data(), exts.size() * sizeof(ExpertSidecarExtent));
    for (const ExpertSidecarExtent& e : exts)
        buf.insert(buf.end(), g_file.begin() + (ptrdiff_t) e.section_offset,
                   g_file.begin() + (ptrdiff_t) (e.section_offset + e.length));

    std::FILE* f = std::fopen(sc_path.c_str(), "wb");
    const bool written = f && std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    if (f) std::fclose(f);
    CHECK(written);
    if (written) {
        const Banks host(PromptFileRing::kBanks);
        PromptFileRing ring;
        std::string err;
        CHECK(ring.open(path, fd, {sc_path}, 0, g_file.size(), nullptr, host.host, PromptFileRing::kBanks, kLargest, err));
        if (ring.is_open()) {
            std::mt19937 rng(12);
            Card card(Lag::Random);
            whole_pass(ring, card, make_plan(rng, {20, 8, 12, 24, 9, 6}));
            whole_pass(ring, card, make_plan(rng, {24, 24, 24, 24, 24, 24}));
        }
        ring.close();

        // A stale byte in the sidecar must be rejected on open.
        buf[kSidecarAlign + 17] ^= 0xff;
        std::FILE* fb = std::fopen(sc_path.c_str(), "wb");
        if (fb) {
            (void) std::fwrite(buf.data(), 1, buf.size(), fb);
            std::fclose(fb);
        }
        err.clear();
        CHECK(!ring.open(path, fd, {sc_path}, 0, g_file.size(), nullptr, host.host, PromptFileRing::kBanks, kLargest, err));
        CHECK(!err.empty());
    }
    std::remove(sc_path.c_str());
}

}  // namespace

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/mistral5_prompt_file_ring_test.bin";
    g_file.resize((size_t) (expert_at((int) kBlob.size() - 1, kExperts - 1) + kBlob.back()));
    std::mt19937 rng(6);
    for (uint8_t& b : g_file) b = (uint8_t) rng();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    const bool written = f && std::fwrite(g_file.data(), 1, g_file.size(), f) == g_file.size();
    if (f) std::fclose(f);
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(written && fd >= 0);
    if (written && fd >= 0) {
        test_sizes();
        test_passes(path, fd);
        test_read_ahead(path, fd);
        test_left_pass(path, fd);
        test_failures(path, fd);
        test_spill_sidecar(path, fd);
    }
    if (fd >= 0) basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("mistral5_prompt_file_ring_test: ok\n");
    return 0;
}
