// tests/core/expert_tier_segment_homes_test.cpp - bounded prompt loans of uniform and mixed-size VRAM homes.
#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
            return false;                                                            \
        }                                                                            \
    } while (0)

constexpr int kLayers = 4, kExperts = 48, kDim = 256, kQ8 = 8, kQ4K = 12;

struct Pack {
    core::ExpertTierSpec spec;
    std::vector<uint8_t> data;

    ~Pack() {
        if (spec.fd >= 0) platform::close_fd(spec.fd);
    }

    bool write(bool mixed) {
        const uint64_t large = kernels::native_expert_layout(kQ8, kQ8, kDim, kDim).bytes;
        const uint64_t small = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
        CHECK(small > 0 && small < large);
        spec.area = "basalt test";
        spec.name = mixed ? "mixed-homes" : "uniform-homes";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.n_embd = spec.n_ff = kDim;
        spec.top_k = 2;
        spec.pool_workers = 1;
        spec.keep_homes = spec.segment_homes = true;
        spec.lend_segment = core::vmm::granularity();
        spec.path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_" + spec.name + ".bin";
        constexpr size_t header = 4096;
        data.resize(header);
        spec.layers.resize(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            auto& layer = spec.layers[l];
            layer.gu_type = layer.d_type = kQ8;
            layer.offset = data.size() - header;
            layer.blob_bytes = large;
            for (int e = 0; e < kExperts; ++e) {
                const int type = mixed && e % 2 ? kQ4K : kQ8;
                const uint64_t size = type == kQ8 ? large : small;
                if (mixed) {
                    layer.expert_gu_type.push_back(type);
                    layer.expert_up_type.push_back(type);
                    layer.expert_d_type.push_back(type);
                    layer.expert_offset.push_back(data.size() - header - layer.offset);
                    layer.expert_bytes.push_back(size);
                }
                const size_t start = data.size();
                data.resize(start + size);
                for (size_t i = 0; i < size; ++i) data[start + i] = (uint8_t) (l * kExperts + e + 31 * i + (i >> 8));
            }
        }
        spec.range = core::FileRange(spec.path, header, data.size() - header);
        std::ofstream f(spec.path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
        f.close();
        CHECK(f.good());
        spec.fd = platform::open_fd_utf8(spec.path);
        return spec.fd >= 0;
    }

    const uint8_t* blob(int l, int e) const {
        const auto& layer = spec.layers[l];
        const uint64_t off = layer.has_per_expert() ? layer.expert_offset[e] : e * layer.blob_bytes;
        return data.data() + spec.range.offset + layer.offset + off;
    }

    bool verify(const core::ExpertTier& tier) const {
        std::vector<uint8_t> got(spec.layers.front().blob_bytes);
        int resident = 0;
        for (int l = 0; l < kLayers; ++l) {
            const auto& layer = spec.layers[l];
            for (int e = 0; e < kExperts; ++e) {
                const size_t bytes = layer.has_per_expert() ? layer.expert_bytes[e] : layer.blob_bytes;
                const auto src = tier.locate(l, e);
                if (src.dev) {
                    ++resident;
                    CHECK(cudaMemcpy(got.data(), src.dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(std::memcmp(got.data(), blob(l, e), bytes) == 0);
                }
                const uint8_t* host = tier.host_blob(l, e);
                CHECK(src.dev || host);
                if (host) CHECK(std::memcmp(host, blob(l, e), bytes) == 0);
            }
        }
        return resident == tier.slots();
    }
};

bool open(core::ExpertTier& tier, const core::ExpertTier::Reserve& reserve, float* rows) {
    core::LoadPlan plan;
    core::Loader loader;
    std::string err;
    if (tier.open(reserve, rows, plan, err) && loader.run(plan, err) && tier.attach(err)) return true;
    std::fprintf(stderr, "tier open: %s\n", err.c_str());
    return false;
}

bool uniform(Pack& pack, float* rows, bool spill) {
    auto& spec = pack.spec;
    spec.diag_tier_vram = 36;
    spec.diag_tier_ram = spill ? 12 : kExperts;
    auto tier = std::make_unique<core::ExpertTier>(spec);
    const uint64_t blob = spec.layers.front().blob_bytes;
    uint64_t free = 0, total = 0;
    std::string err;
    CHECK(core::device_memory(-1, free, total, err));
    const uint64_t room = 28 * kLayers * blob + kLayers * blob / 2;
    CHECK(free > room);
    core::ExpertTier::Reserve reserve;
    reserve.homes = free - room;
    CHECK(open(*tier, reserve, rows));
    const int main = tier->main_card_homes();
    const int64_t full = tier->mapped_base(), ext = tier->mapped_ext(), base = full - ext;
    CHECK(main > 0 && ext > 0 && base > 0 && tier->homes_whole());
    CHECK(tier->reads_open() == spill && (tier->spill().experts > 0) == spill);
    CHECK(pack.verify(*tier));
    CHECK(tier->lend_bytes(ext) && tier->mapped_base() == base && tier->homes_whole());
    CHECK(tier->reclaim(err, true) && tier->mapped_base() == full);

    // Touch the homes in ascending order, then the copies. Even the newest copy must leave first.
    core::ExpertTier::Lookup lk;
    for (int l = 0; l < kLayers; ++l)
        for (int32_t e = 0; e <= main; ++e)
            CHECK(tier->lookup(l, &e, 1, lk, err) && lk.dev[0]);
    const auto before = tier->residency_table();
    CHECK(core::device_memory(-1, free, total, err));
    const uint64_t miss = ext + base / 2;
    CHECK(!tier->lend(free + miss));
    CHECK(!tier->lend_bytes(miss, /*scratch=*/true, 0, 0, /*allow_homes=*/true));
    CHECK(tier->mapped_base() == full && tier->residency_table() == before);
    CHECK(tier->lend(free + miss, false, 0, 0, /*allow_homes=*/true));
    CHECK(!tier->homes_whole() && tier->mapped_ext() == 0 && tier->mapped_base() < base);
    const int64_t kept = tier->mapped_base();
    CHECK(kept > 0 && !tier->lend_bytes(1, false, 0, 0, true) && tier->mapped_base() == kept);
    for (int l = 0; l < kLayers; ++l) {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) n += tier->locate(l, e).dev != nullptr;
        CHECK(n > 0 && n < main);
        for (int e = 0; e < kExperts; ++e) {
            const auto src = tier->locate(l, e);
            CHECK((src.dev != nullptr) == (e >= main - n && e < main));
            if (e < main) CHECK(!tier->ram_blob(l, e));
        }
        const int32_t cold = 0;
        CHECK(tier->lookup(l, &cold, 1, lk, err) && lk.host[0] && !lk.reading[0]);
        CHECK(std::memcmp(lk.host[0], pack.blob(l, cold), blob) == 0 && !tier->ram_blob(l, cold));
    }
    CHECK(tier->reclaim(err, true) && tier->homes_whole() && tier->mapped_base() == full);
    CHECK(tier->reads_open() == spill && pack.verify(*tier));
    for (size_t i = 0; i < before.size(); ++i)
        CHECK((tier->residency_table()[i] >= 0) == (before[i] >= 0));

    if (spill) {
        // Evict the first extension copy from RAM, then make its GPU copy hottest. It is still disposable.
        for (int32_t e = main + 1; e < kExperts; ++e)
            if (tier->ram_blob(0, e)) CHECK(tier->lookup(0, &e, 1, lk, err));
        const int32_t file = kExperts - 1, copy = main;
        CHECK(tier->lookup(0, &file, 1, lk, err) && lk.reading[0] && tier->await_reads(err));
        CHECK(!tier->ram_blob(0, copy) && tier->lookup(0, &copy, 1, lk, err) && lk.dev[0]);
    }

    // Simulate lost remap room without allocating the rest of the device.
    CHECK(tier->lend_bytes(miss, false, 0, 0, true));
    CHECK(!tier->locate(0, main).dev);
    int32_t id = 0;
    while (id < main && tier->locate(0, id).dev) ++id;
    CHECK(id < main && !tier->ram_blob(0, id));
    tier->set_free_floor((int64_t) (total >> 20) + 1);
    CHECK(tier->reclaim(err, true) == spill);
    CHECK(!tier->homes_whole() && tier->tier_failed() == !spill);
    if (!spill) {
        CHECK(!err.empty() && !tier->lookup(0, &id, 1, lk, err));
    } else {
        CHECK(tier->lookup(0, &id, 1, lk, err) && tier->await_reads(err));
        CHECK(lk.host[0] && std::memcmp(lk.host[0], pack.blob(0, id), blob) == 0);
        tier->set_free_floor(-1);
        CHECK(tier->grow() && tier->homes_whole() && pack.verify(*tier));
        for (int e = 0; e < main; ++e) CHECK(tier->locate(0, e).dev);
    }
    return true;
}

bool mixed_spill(float* rows) {
    Pack pack;
    CHECK(pack.write(true));
    pack.spec.diag_tier_vram = 24;
    pack.spec.diag_tier_ram = 12;
    auto tier = std::make_unique<core::ExpertTier>(pack.spec);
    CHECK(open(*tier, {}, rows) && tier->reads_open() && tier->main_card_homes() == 24);
    std::string err;
    core::ExpertTier::Lookup lk;
    // Fill the retained large slots with small hot experts. The displaced large homes still need those slots.
    for (int l = 0; l < kLayers; ++l)
        for (int32_t e = 1; e < 24; e += 2) CHECK(tier->lookup(l, &e, 1, lk, err));
    CHECK(tier->lend_bytes(tier->mapped_base() * 2 / 3, false, 0, 0, true));
    CHECK(!tier->homes_whole() && tier->slots() > 0);
    // The planner allows one spare large slot. Two large promotions would exceed that slack.
    const int32_t large[] = {24, 26};
    CHECK(tier->ram_blob(0, large[0]) && tier->ram_blob(0, large[1]));
    for (int t = 0; t < 32; ++t) {
        tier->begin_token(1);
        tier->pump(0, 0);
        CHECK(tier->lookup(0, large, 2, lk, err) && tier->await_reads(err));
        tier->promote(0, lk);
        tier->mark_gap(nullptr);
        tier->pump(-1, 3);
    }
    tier->settle();
    CHECK(tier->reclaim(err, true) && tier->homes_whole());
    return pack.verify(*tier);
}

bool mixed(float* rows) {
    Pack pack;
    CHECK(pack.write(true));
    pack.spec.diag_tier_ram = 0;
    auto tier = std::make_unique<core::ExpertTier>(pack.spec);
    CHECK(open(*tier, {}, rows) && tier->all_on_main());
    std::string err;
    core::ExpertTier::Lookup lk;
    // Each layer has exactly as many large slots as large experts. Make every small expert hotter.
    for (int l = 0; l < kLayers; ++l)
        for (int32_t e = 1; e < kExperts; e += 2) CHECK(tier->lookup(l, &e, 1, lk, err));
    const int64_t full = tier->mapped_base();
    CHECK(tier->lend_bytes(full * 2 / 3, false, 0, 0, true));
    CHECK(tier->slots() > 0 && tier->slots() < kLayers * kExperts / 2);
    const auto& res = tier->residency_table();
    for (int i = 0; i < kLayers * kExperts; ++i)
        if (i % 2 == 0) CHECK(res[i] < 0);
    CHECK(!tier->homes_whole() && res[kExperts - 1] >= 0);
    int displaced = 0;
    for (int i = 1; i < kLayers * kExperts; i += 2) displaced += res[i] >= 0 && res[i] % 2 == 0;
    CHECK(displaced > 0);
    CHECK(tier->reclaim(err, true) && tier->homes_whole() && tier->all_on_main());
    for (int i = 0; i < kLayers * kExperts; ++i) CHECK(res[i] % 2 == i % 2);
    CHECK(pack.verify(*tier));
    // A failed prompt allocation skips restoring copies, but still owes the tier its homes.
    CHECK(tier->lend_bytes(full / 3, false, 0, 0, true));
    CHECK(tier->reclaim(err) && tier->homes_whole());
    return pack.verify(*tier);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1 || !core::vmm::supported()) return 77;
    platform::set_ram_reserve(0);
    float* rows = nullptr;
    if (cudaMallocHost((void**) &rows, 2 * kDim * sizeof(float)) != cudaSuccess) return 1;
    Pack pack;
    const bool ok = pack.write(false) && uniform(pack, rows, false) && uniform(pack, rows, true) && mixed(rows) && mixed_spill(rows);
    cudaFreeHost(rows);
    return ok ? 0 : 1;
}
