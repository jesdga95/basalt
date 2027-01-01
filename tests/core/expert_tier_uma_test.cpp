// tests/core/expert_tier_uma_test.cpp - unified-memory direct file->VRAM streaming tier: zero RAM LRU, shared
// device-accessible staging ring + SM copy into permanent VRAM slots, ext_ seeding (uniform and mixed-rate v8
// ext_cap_), shrink/grow recall, >kStageSlots overflow fallback, and frozen mode. Skips with 77 on discrete GPUs.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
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

// Spread the fixed 16-blob staging ring over enough layers to leave base homes after staging is allocated.
constexpr int kLayers = 8, kExperts = 48, kSlots = 8, kDim = 256, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;
    if (!core::current_device_unified_memory()) return 77;

    const kernels::NativeExpertLayout lay = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = lay.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_uma.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    Lcg fill{20260101};
    for (uint8_t& b : data) b = (uint8_t) fill.next();
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);

    core::ExpertTierSpec s;
    s.area = "basalt test";
    s.name = "test-uma-direct";
    s.n_layers = kLayers;
    s.n_expert = kExperts;
    s.top_k = 4;
    s.n_embd = kDim;
    s.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) s.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    s.path = path;
    s.fd = fd;
    s.range = core::FileRange(path, 0, data.size());
    s.diag_tier_ram = 0;        // force homes_.ram == 0, homes_.file > 0 -> activates direct_vram_ssd_
    s.diag_tier_vram = 12;      // cap total VRAM slots/layer at 12 (base and extension) out of 48 experts
    s.victim_half_life = 64;

    // 1. Uniform pack: ext_ seeding, 200 multi-expert ring-wrapping windows, shrink/grow recall, >16 overflow fallback.
    {
        auto tier_p = std::make_unique<core::ExpertTier>(s); auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve res;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        const uint64_t one_each = (uint64_t) kLayers * ((blob + 255ull) / 256ull * 256ull);
        const uint64_t floor_b = platform::ram_reserve();
        if (core::device_memory(-1, free_b, total_b, why) && free_b > floor_b + (uint64_t) kSlots * one_each + (64ull << 20)) {
            // Leave room for up to 8 base homes before staging, then add extension slots in attach() (up to diag_tier_vram = 12).
            res.homes = free_b - floor_b - (uint64_t) kSlots * one_each;
            res.beside_homes = 0;
            res.modules = 0;
        }
        bool ok = tier.open(res, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "uma direct: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            CHECK(tier.ram_bytes() == 0);
            // The shared RAM reserve can raise the opening floor without an external loan.
            const uint64_t start = tier.free_floor();
            CHECK(start > ((uint64_t) s.vram_reserve_mib << 20));
            CHECK(!tier.above_start_floor());
            tier.set_free_floor((int64_t) (start >> 20) + 1);
            CHECK(tier.above_start_floor());
            tier.set_free_floor(-1);
            CHECK(tier.free_floor() == start);
            CHECK(!tier.above_start_floor());
            const int64_t full_slots = tier.slots();
            CHECK(full_slots >= (int64_t) kLayers * kSlots && full_slots <= (int64_t) kLayers * 12);
            auto verify_vram = [&](int64_t expect_slots) {
                std::vector<uint8_t> back(blob);
                int n_res = 0;
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < kExperts; ++e) {
                        const core::ExpertTier::Source src = tier.locate(l, e);
                        if (!src.dev) continue;
                        CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                        ++n_res;
                    }
                CHECK(n_res == expect_slots);
            };
            verify_vram(full_slots);
            CHECK(!tier.keep_for_prompt(0, tier.free_floor()));
            Lcg ru{2026};
            for (int t = 0; t < 200; ++t) {
                tier.begin_token(4);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[6];
                    int n = 0;
                    while (n < 6) {
                        const int32_t e = (int32_t) (ru.next() % kExperts);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, 6, lk, err));
                    const int nf = tier.fetch(l, lk);
                    for (int i = 0; i < 6; ++i) CHECK(!lk.reading[i]);
                    if (nf > 0) CHECK(tier.await_fetch(st, err));
                    tier.promote(l, lk);
                }
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            tier.settle();
            CHECK(tier.offloaded() > 0);
            CHECK(tier.file_lookups() > 0);
            verify_vram(full_slots);

            tier.shrink();
            const int64_t shrunk_slots = tier.slots();
            verify_vram(shrunk_slots);
            tier.grow();
            CHECK(tier.slots() == full_slots);
            verify_vram(full_slots);

            // Wide window with 20 misses (> 16 staging slots): first slots fill VRAM, excess stays host fallback.
            {
                int32_t cold[20];
                int nc = 0;
                for (int e = 0; e < kExperts && nc < 20; ++e)
                    if (!tier.locate(0, e).dev) cold[nc++] = e;
                CHECK(nc == 20);
                tier.begin_token(8);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(0, cold, nc, lk, err));
                const int nf = tier.fetch(0, lk);
                CHECK(nf > 0 && nf <= full_slots / kLayers);
                CHECK(tier.await_fetch(st, err));
                CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                int dev_cnt = 0, host_cnt = 0;
                for (int i = 0; i < nc; ++i) {
                    if (lk.dev[i]) ++dev_cnt;
                    else if (lk.host[i]) ++host_cnt;
                }
                CHECK(dev_cnt == nf && dev_cnt + host_cnt == nc);
                verify_vram(full_slots);
            }

            std::printf("expert_tier_uma_test: uniform ok (slots=%lld->%lld->%lld, offloaded=%lld, file_lookups=%lld)\n",
                        (long long) full_slots, (long long) shrunk_slots, (long long) tier.slots(),
                        (long long) tier.offloaded(), (long long) tier.file_lookups());
        }
    }

    // Keep an extension larger than the staging ring. Give up its tail, then check every visible
    // blob during the prompt, after remapping, and after a retry that needs the rest of the arena.
    {
        auto spec = s;
        spec.keep_direct = true;
        spec.lend_segment = 2ull << 20;
        spec.diag_tier_vram = 36;
        auto p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *p;
        uint64_t free_b = 0, total_b = 0;
        std::string err;
        CHECK(core::device_memory(-1, free_b, total_b, err));
        core::ExpertTier::Reserve reserve;
        const uint64_t base = kLayers * kSlots * ((blob + 255) / 256 * 256);
        if (free_b > platform::ram_reserve() + base) reserve.homes = free_b - platform::ram_reserve() - base;
        core::LoadPlan plan;
        core::Loader loader;
        if (!tier.open(reserve, h_rows, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "direct extension setup: %s\n", err.c_str());
            return 1;
        }
        const int64_t full = tier.slots();
        const uint64_t floor = tier.free_floor();
        std::vector<uint8_t> back(blob);
        auto resident = [&]() {
            std::vector<int> ids;
            for (int l = 0; l < kLayers; ++l) {
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier.locate(l, e);
                    if (!src.dev) continue;
                    const int id = l * kExperts + e;
                    ids.push_back(id);
                    CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(std::memcmp(back.data(), data.data() + id * blob, blob) == 0);
                }
            }
            return ids;
        };
        const auto all = resident();
        CHECK((int64_t) all.size() == full);
        CHECK(!tier.keep_for_prompt(UINT64_MAX, floor));
        CHECK(tier.keep_for_prompt(0, floor));
        const int64_t homes = tier.slots();
        CHECK(homes < full && resident() == all);
        // Retained mappings are already paid for, even with no room for another extension.
        CHECK(core::device_memory(-1, free_b, total_b, err));
        tier.set_free_floor((int64_t) (free_b >> 20));
        tier.grow();
        CHECK(!tier.keeping_for_prompt() && resident() == all);
        tier.set_free_floor(-1);
        tier.grow();
        const uint64_t mapped = tier.slots_by_card().front().bytes;
        if (core::vmm::supported() && core::vmm::granularity() <= spec.lend_segment) {
            CHECK(tier.keep_for_prompt(1, floor));
            const auto part = resident();
            CHECK((int64_t) part.size() > homes && (int64_t) part.size() < full);
            CHECK(tier.slots_by_card().front().bytes < mapped);
            tier.grow();
            CHECK(tier.slots_by_card().front().bytes == mapped && resident() == all);
        }
        CHECK(tier.keep_for_prompt(0, floor));
        tier.lend_all();
        CHECK(!tier.keeping_for_prompt() && (int64_t) resident().size() == homes);
        tier.grow();
        CHECK(resident() == all);
    }

    // First use stays on the CPU. A repeat can replace an untouched slot alongside another CPU read.
    // Shift the pack within the file: both paths must skip the leading bytes, even at a partial last page.
    {
        auto spec = s;
        constexpr size_t prefix = 3840;
        const std::string shifted = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_uma_shifted.bin";
        {
            std::ofstream f(shifted, std::ios::binary | std::ios::trunc);
            f.write((const char*) data.data(), prefix);
            f.write((const char*) data.data(), (std::streamsize) data.size());
        }
        spec.path = shifted;
        spec.fd = platform::open_fd_utf8(shifted);
        CHECK(spec.fd >= 0);
        spec.range = core::FileRange(shifted, prefix, data.size());
        const int layer = kLayers - 1;
        const auto* expected = data.data() + (size_t) layer * kExperts * blob;
        spec.admit_margin = 2;
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        if (!tier.open({}, h_rows, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "admission: %s\n", err.c_str());
            return 1;
        }
        const int32_t ids[] = {kExperts - 1, kExperts - 2};
        core::ExpertTier::Lookup lk;
        // Abandon a CPU-only batch before await_reads(). The next lookup must drain it.
        const int32_t abandoned = kExperts - 3;
        tier.begin_token(1);
        CHECK(tier.lookup(layer, &abandoned, 1, lk, err));
        CHECK(tier.fetch(layer, lk) == 0 && lk.reading[0]);
        for (int n : {1, 2}) {
            tier.begin_token(1);
            CHECK(tier.lookup(layer, ids, n, lk, err));
            CHECK(tier.fetch(layer, lk) == n - 1);
            if (n == 2) CHECK(tier.await_fetch(st, err));
            float input[kDim] = {};
            CHECK(tier.run_reading_cpu(layer, input, lk, nullptr, nullptr, nullptr, h_rows, err));
            CHECK(lk.reading[n - 1] && !lk.dev[n - 1] && !tier.locate(layer, ids[n - 1]).dev);
            CHECK(lk.host[n - 1] && !std::memcmp(lk.host[n - 1], expected + ids[n - 1] * blob, blob));
        }
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        std::vector<uint8_t> back(blob);
        CHECK(lk.dev[0] && !lk.reading[0] && tier.locate(layer, ids[0]).dev == lk.dev[0]);
        CHECK(cudaMemcpy(back.data(), lk.dev[0], blob, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(!std::memcmp(back.data(), expected + ids[0] * blob, blob));
        tier_p.reset();
        platform::close_fd(spec.fd);
    }

    // 2. Frozen placement on UMA direct: fetch() must not evict or modify resident slots.
    {
        core::ExpertTierSpec sf = s;
        sf.diag_tier_frozen = true;
        auto tier_p = std::make_unique<core::ExpertTier>(sf); auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve res;
        bool ok = tier.open(res, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        CHECK(ok);
        if (ok) {
            int32_t cold = -1;
            for (int e = 0; e < kExperts; ++e)
                if (!tier.locate(0, e).dev) { cold = e; break; }
            CHECK(cold >= 0);
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, &cold, 1, lk, err));
            CHECK(tier.fetch(0, lk) == 0);
            CHECK(!lk.dev[0] && lk.host[0] != nullptr);
            CHECK(!tier.locate(0, cold).dev);
        }
    }

    // A short final blob must fail the fetch that requested it, even if there is no next lookup.
    {
        const std::string short_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_uma_short.bin";
        {
            std::ofstream f(short_path, std::ios::binary | std::ios::trunc);
            f.write((const char*) data.data(), (std::streamsize) data.size() - 1);
            CHECK(f.good());
        }
        const int short_fd = platform::open_fd_utf8(short_path);
        CHECK(short_fd >= 0);
        if (short_fd >= 0) {
            core::ExpertTierSpec spec = s;
            spec.path = short_path;
            spec.fd = short_fd;
            spec.range = core::FileRange(short_path, 0, data.size());
            auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
            core::LoadPlan plan;
            core::Loader loader;
            std::string err;
            const bool ok = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
            CHECK(ok);
            if (ok) {
                constexpr int layer = kLayers - 1;
                const int32_t cold = kExperts - 1;
                tier.begin_token(1);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(layer, &cold, 1, lk, err));
                CHECK(tier.fetch(layer, lk) == 1);
                CHECK(!tier.await_fetch(st, err));
                CHECK(err.find("cannot read an expert") != std::string::npos);
                CHECK(!tier.locate(layer, cold).dev);
            }
            platform::close_fd(short_fd);
        }
    }

    // 3. v8 mixed-rate per-expert pack (Q8_0 > Q6_K > Q4_K): verify multi-class ext_cap_ seeding, fetch, and shrink/grow.
    {
        const kernels::NativeExpertLayout l_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
        const kernels::NativeExpertLayout l_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
        const kernels::NativeExpertLayout l_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
        CHECK(l_xl.bytes > l_md.bytes && l_md.bytes > l_sm.bytes);
        const std::string v8_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_uma_v8.bin";
        std::vector<uint8_t> v8_data;
        std::vector<core::ExpertTierSpec::Layer> v8_layers(kLayers);
        Lcg rng{987654};
        for (int l = 0; l < kLayers; ++l) {
            auto& ly = v8_layers[(size_t) l];
            ly.gu_type = kQ8_0;
            ly.d_type = kQ8_0;
            ly.offset = v8_data.size();
            ly.blob_bytes = l_xl.bytes;
            ly.expert_gu_type.resize(kExperts);
            ly.expert_up_type.resize(kExperts);
            ly.expert_d_type.resize(kExperts);
            ly.expert_offset.resize(kExperts);
            ly.expert_bytes.resize(kExperts);
            uint64_t rel = 0;
            for (int e = 0; e < kExperts; ++e) {
                const int ty = e < 6 ? kQ8_0 : (e < 16 ? kQ6K : kQ4K);
                const uint64_t sz = e < 6 ? l_xl.bytes : (e < 16 ? l_md.bytes : l_sm.bytes);
                ly.expert_gu_type[(size_t) e] = ty;
                ly.expert_up_type[(size_t) e] = ty;
                ly.expert_d_type[(size_t) e] = ty;
                ly.expert_offset[(size_t) e] = rel;
                ly.expert_bytes[(size_t) e] = sz;
                const size_t base = v8_data.size();
                v8_data.resize(base + (size_t) sz);
                for (size_t i = 0; i < (size_t) sz; ++i) v8_data[base + i] = (uint8_t) rng.next();
                rel += sz;
            }
        }
        {
            std::ofstream f(v8_path, std::ios::binary | std::ios::trunc);
            f.write((const char*) v8_data.data(), (std::streamsize) v8_data.size());
        }
        const int v8_fd = platform::open_fd_utf8(v8_path);
        CHECK(v8_fd >= 0);
        if (v8_fd >= 0) {
            core::ExpertTierSpec sv = s;
            sv.name = "test-uma-direct-v8";
            sv.keep_direct = true;
            sv.layers = v8_layers;
            sv.path = v8_path;
            sv.fd = v8_fd;
            sv.range = core::FileRange(v8_path, 0, v8_data.size());
            sv.diag_tier_vram = 14;   // base and multi-class extension slots
            auto tier_p = std::make_unique<core::ExpertTier>(sv); auto& tier = *tier_p;
            core::LoadPlan plan;
            std::string err;
            core::ExpertTier::Reserve res;
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            const uint64_t one_each = (uint64_t) kLayers * ((l_xl.bytes + 255ull) / 256ull * 256ull);
            const uint64_t floor_b = platform::ram_reserve();
            if (core::device_memory(-1, free_b, total_b, why) && free_b > floor_b + (uint64_t) kSlots * one_each + (64ull << 20)) {
                res.homes = free_b - floor_b - (uint64_t) kSlots * one_each;
                res.beside_homes = 0;
                res.modules = 0;
            }
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) {
                core::Loader loader;
                ok = loader.run(plan, err) && tier.attach(err);
            }
            if (!ok) std::fprintf(stderr, "uma direct v8: %s\n", err.c_str());
            CHECK(ok);
            if (ok) {
                CHECK(tier.ram_bytes() == 0);
                auto verify_v8 = [&]() {
                    std::vector<uint8_t> buf(l_xl.bytes);
                    int n_res = 0;
                    for (int l = 0; l < kLayers; ++l) {
                        const auto& ly = v8_layers[(size_t) l];
                        for (int e = 0; e < kExperts; ++e) {
                            const core::ExpertTier::Source src = tier.locate(l, e);
                            if (!src.dev) continue;
                            const uint64_t sz = ly.expert_bytes[(size_t) e];
                            const uint8_t* want = v8_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                            ++n_res;
                        }
                    }
                    CHECK(n_res > 0);
                };
                verify_v8();
                Lcg rv{7777};
                for (int t = 0; t < 100; ++t) {
                    tier.begin_token(4);
                    for (int l = 0; l < kLayers; ++l) {
                        int32_t ids[6];
                        int n = 0;
                        while (n < 6) {
                            const int32_t e = (int32_t) (rv.next() % kExperts);
                            bool dup = false;
                            for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                            if (!dup) ids[n++] = e;
                        }
                        core::ExpertTier::Lookup lk;
                        CHECK(tier.lookup(l, ids, 6, lk, err));
                        if (tier.fetch(l, lk) > 0) CHECK(tier.await_fetch(st, err));
                        tier.promote(l, lk);
                    }
                }
                CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                tier.settle();
                verify_v8();
                CHECK(tier.keep_for_prompt(0, tier.free_floor()));
                verify_v8();
                tier.grow();
                verify_v8();
                tier.shrink();
                verify_v8();
                tier.grow();
                verify_v8();
                std::printf("expert_tier_uma_test: v8 mixed-rate ext_cap ok (slots=%lld, offloaded=%lld)\n",
                            (long long) tier.slots(), (long long) tier.offloaded());
            }
            tier_p.reset();
            // A fixed cache must preserve every neighboring payload as replacement offsets change.
            sv.shared_direct = true;
            sv.prompt_admit_margin = 1;
            sv.admit_margin = 2;
            sv.expert_cache = 14 * kLayers;
            auto fixed = std::make_unique<core::ExpertTier>(sv);
            core::LoadPlan fixed_plan;
            core::Loader fixed_loader;
            const bool opened = fixed->open({}, h_rows, fixed_plan, err) && fixed_loader.run(fixed_plan, err) && fixed->attach(err);
            CHECK(opened);
            if (opened) {
                std::vector<uint8_t> bytes(l_xl.bytes);
                int fills = 0;
                for (int use = 0; use < 2; ++use) {
                    fixed->begin_token();
                    const int32_t id = kExperts - 1;
                    core::ExpertTier::Lookup request;
                    CHECK(fixed->lookup(0, &id, 1, request, err));
                    const int got = fixed->fetch(0, request);
                    CHECK(got == use);
                    if (got) {
                        CHECK(fixed->await_fetch(st, err));
                        fixed->release_fetch(st);
                        ++fills;
                    }
                    CHECK(fixed->await_reads(err));
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                }
                for (int pass = 0; pass < 3; ++pass) {
                    for (int e = kExperts - 1; e >= 0; --e) {
                        fixed->begin_token();
                        const int32_t id = e;
                        core::ExpertTier::Lookup lk;
                        CHECK(fixed->lookup(0, &id, 1, lk, err));
                        if (fixed->fetch(0, lk)) {
                            CHECK(fixed->await_fetch(st, err));
                            fixed->release_fetch(st);
                            ++fills;
                        }
                        CHECK(fixed->await_reads(err));
                        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                        for (int q = 0; q < kExperts; ++q) {
                            const auto* ptr = fixed->locate(0, q).dev;
                            if (!ptr) continue;
                            const auto size = v8_layers[0].expert_bytes[q];
                            CHECK(cudaMemcpy(bytes.data(), ptr, size, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(bytes.data(), v8_data.data() + v8_layers[0].expert_offset[q], size) == 0);
                        }
                    }
                }
                CHECK(fills > 0);
                fixed->settle();
                // Two fresh layers: one large home absent from the prompt. Prefer it over a
                // smaller prompt hit through the last eligible row, then use ordinary best fit.
                for (int layer : {1, 2}) {
                    fixed->forget_use();
                    std::vector<int> rows(kExperts, 1);
                    rows[0] = 0;
                    rows[1] = 2;
                    fixed->retain_prompt(layer, rows, nullptr, 0, 16);
                    CHECK(fixed->finish_retained(st, true));
                    CHECK(fixed->locate(layer, 0).dev);
                    const int32_t id = kExperts - 1;
                    core::ExpertTier::Lookup request;
                    fixed->begin_token(kExperts / sv.top_k + layer - 1);
                    CHECK(fixed->lookup(layer, &id, 1, request, err));
                    CHECK(fixed->fetch(layer, request) == 1);
                    CHECK(fixed->await_fetch(st, err));
                    CHECK(!request.dev[0] && request.reading[0] && request.host[0]);
                    CHECK(fixed->locate(layer, id).dev == request.host[0]);
                    CHECK((fixed->locate(layer, 0).dev != nullptr) == (layer == 2));
                    fixed->release_fetch(st);
                    fixed->settle();
                }
                std::vector<int> counts(kExperts, 0);
                int cold = -1;
                for (int q = kExperts - 1; q >= 0; --q) {
                    if (!fixed->locate(0, q).dev) { cold = q; break; }
                }
                CHECK(cold >= 0);
                if (cold >= 0) {
                    counts[cold] = 2;
                    const auto dst = fixed->retain_prompt(0, counts, nullptr, 0, 16);
                    if (dst[cold]) {
                        CHECK(!fixed->locate(0, cold).dev);
                        CHECK(!fixed->finish_retained(st, false));
                        CHECK(!fixed->locate(0, cold).dev);
                        const auto next = fixed->retain_prompt(0, counts, nullptr, 0, 16);
                        CHECK(next[cold]);
                        if (next[cold]) {
                            const auto size = v8_layers[0].expert_bytes[cold];
                            const auto* want = v8_data.data() + v8_layers[0].expert_offset[cold];
                            CHECK(cudaMemcpyAsync(next[cold], want, size, cudaMemcpyDefault, st) == cudaSuccess);
                            CHECK(fixed->finish_retained(st, true));
                            CHECK(fixed->locate(0, cold).dev == next[cold]);
                            CHECK(std::memcmp(next[cold], want, size) == 0);
                            fixed->forget_use();
                            fixed->begin_token();
                            core::ExpertTier::Lookup request;
                            const int32_t id = cold;
                            CHECK(fixed->lookup(0, &id, 1, request, err));
                            CHECK(fixed->fetch(0, request) == 0);
                            CHECK(!request.dev[0] && request.host[0] == next[cold]);
                        }
                    } else {
                        std::printf("expert_tier_uma_test: prompt retention path unavailable\n");
                    }
                }
            }
            fixed.reset();
            // Displace a whole layer. The next group requires more logical device
            // inputs than fit in the staging ring. Interrupt it before publication.
            sv.diag_tier_vram = kExperts / 2;
            sv.expert_cache = kLayers * sv.diag_tier_vram;
            auto wide = std::make_unique<core::ExpertTier>(sv);
            core::LoadPlan wide_plan;
            core::Loader wide_loader;
            const bool available = wide->open({}, h_rows, wide_plan, err) && wide_loader.run(wide_plan, err) && wide->attach(err);
            CHECK(available);
            uint8_t* ring = nullptr;
            const size_t room = kExperts * (l_xl.bytes + 8192);
            CHECK(cudaHostAlloc(&ring, room, cudaHostAllocMapped) == cudaSuccess);
            if (available && ring) {
                std::vector<int> counts(kExperts, 0);
                std::vector<int32_t> original;
                for (int e = 0; e < kExperts; ++e) {
                    if (wide->locate(0, e).dev) original.push_back(e);
                    else counts[e] = 2;
                }
                CHECK(original.size() == kExperts / 2);
                const auto small = wide->retain_prompt(0, counts, ring, 1, kExperts);
                CHECK(std::count(small.begin(), small.end(), nullptr) == kExperts);
                const auto dst = wide->retain_prompt(0, counts, ring, room, kExperts);
                int moved = 0;
                const auto& ly = v8_layers[0];
                for (int e = 0; e < kExperts; ++e) {
                    if (!dst[e]) continue;
                    CHECK(cudaMemcpyAsync(dst[e], v8_data.data() + ly.expert_offset[e], ly.expert_bytes[e],
                                          cudaMemcpyDefault, st) == cudaSuccess);
                    ++moved;
                }
                CHECK(wide->finish_retained(st, true));
                if (moved) {
                    CHECK(moved > 16);
                    for (int pass = 0; pass < 3; ++pass) {
                        wide->begin_token(8);
                        core::ExpertTier::Lookup request;
                        CHECK(wide->lookup(0, original.data(), (int) original.size(), request, err));
                        const int count = wide->fetch(0, request);
                        if (!pass) { CHECK(count > 16); wide->settle(); continue; }
                        if (count) CHECK(wide->await_fetch(st, err));
                        std::vector<uint8_t> buf(l_xl.bytes);
                        for (size_t i = 0; i < original.size(); ++i) {
                            const int e = original[i];
                            CHECK(request.dev[i] != nullptr);
                            if (!request.dev[i]) continue;
                            CHECK(cudaMemcpyAsync(buf.data(), request.dev[i], ly.expert_bytes[e], cudaMemcpyDefault, st) == cudaSuccess);
                            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                            CHECK(std::memcmp(buf.data(), v8_data.data() + ly.expert_offset[e], ly.expert_bytes[e]) == 0);
                        }
                        if (count) wide->release_fetch(st);
                    }
                    std::printf("expert_tier_uma_test: retained %d, interrupted and repeated wide fetch ok\n", moved);
                }
                wide->settle();
            }
            wide.reset();
            if (ring) cudaFreeHost(ring);
            platform::close_fd(v8_fd);
        }
        // A failed batch must not publish the other destination either. Retry
        // after forgetting use: both physical and logical admission were aborted.
        const auto truncated = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_uma_short.bin";
        {
            std::ofstream file(truncated, std::ios::binary | std::ios::trunc);
            file.write((const char*) v8_data.data(), (std::streamsize) v8_data.size() - 1);
            CHECK(file.good());
        }
        const int fd_bad = platform::open_fd_utf8(truncated);
        CHECK(fd_bad >= 0);
        if (fd_bad >= 0) {
            core::ExpertTierSpec spec = s;
            spec.keep_direct = spec.shared_direct = true;
            spec.prompt_admit_margin = 1;
            spec.admit_margin = 2;
            spec.layers = v8_layers;
            spec.path = truncated;
            spec.fd = fd_bad;
            spec.range = core::FileRange(truncated, 0, v8_data.size());
            spec.expert_cache = kLayers * spec.diag_tier_vram;
            auto tier = std::make_unique<core::ExpertTier>(spec);
            core::LoadPlan plan;
            core::Loader loader;
            std::string err;
            const bool ok = tier->open({}, h_rows, plan, err) && loader.run(plan, err) && tier->attach(err);
            CHECK(ok);
            if (ok) {
                constexpr int layer = kLayers - 1;
                const int32_t ids[] = {kExperts - 2, kExperts - 1};
                const std::vector<int> counts(kExperts, 0);
                tier->retain_prompt(layer, counts, nullptr, 0, 2);
                CHECK(tier->finish_retained(st, true));
                core::ExpertTier::Lookup request;
                for (int pass = 0; pass < 2; ++pass) {
                    tier->begin_token();
                    CHECK(tier->lookup(layer, ids, 2, request, err));
                    CHECK(tier->fetch(layer, request) == 2);
                    CHECK(!tier->await_fetch(st, err));
                    CHECK(err.find("cannot read an expert") != std::string::npos);
                    for (int id : ids) CHECK(!tier->locate(layer, id).dev);
                    tier->settle();
                    err.clear();
                }
                tier->forget_use();
                tier->begin_token();
                CHECK(tier->lookup(layer, ids, 1, request, err));
                CHECK(tier->fetch(layer, request) == 1);
                CHECK(tier->await_fetch(st, err));
                CHECK(!request.dev[0] && request.reading[0] && request.host[0]);
                const auto& ly = v8_layers[layer];
                const auto* expected = v8_data.data() + ly.offset + ly.expert_offset[ids[0]];
                if (request.host[0]) CHECK(std::memcmp(request.host[0], expected, ly.expert_bytes[ids[0]]) == 0);
                CHECK(tier->locate(layer, ids[0]).dev == request.host[0]);
                tier->release_fetch(st);
                tier->settle();
            }
            tier.reset();
            platform::close_fd(fd_bad);
        }
    }

    cudaStreamDestroy(st);
    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_uma_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
