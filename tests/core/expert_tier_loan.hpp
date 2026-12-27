#pragma once

#include "basalt/core/device.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

// Exercise the boundary between the external allocation and the prompt's temporary loan.
inline bool check_nested_loan(basalt::core::ExpertTier& tier, uint64_t segment) {
    const int64_t boundary = tier.mapped_base();
    const int64_t remaining = tier.slots();
    std::string err;
    if (tier.lent_bytes()) {
        // The mapped tail is already in use by a scratch buffer.
        return !tier.lend_bytes(segment) && !tier.reclaim_to(boundary, err) &&
               tier.mapped_base() == boundary && tier.slots() == remaining;
    }
    if (tier.lend_bytes((uint64_t) boundary) || tier.mapped_base() != boundary || tier.slots() != remaining) return false;
    if (!tier.lend_bytes(segment) || tier.mapped_base() >= boundary || tier.slots() >= remaining) return false;
    if (tier.reclaim_to(-1, err)) return false;
    err.clear();
    return tier.reclaim_to(boundary, err) && tier.mapped_base() == boundary && tier.slots() == remaining;
}

inline bool check_loan_release(basalt::core::ExpertTier& tier, int64_t full, std::string& err) {
    tier.lend_all();
    if (tier.lent_bytes() != 0 || tier.lent_data() != nullptr || tier.slots() != 0 || tier.partial_lend()) return false;
    return tier.reclaim(err) && tier.slots() == full && tier.partial_lend();
}

// A follow-up lend for a small remaining miss (the vision encoder retries after WDDM takes part of the freed room
// back): another lend_bytes() gives up more of the mapped arena, and a request past what the arena still maps is
// refused without changing the slots that remain.
inline bool check_retry_lend(basalt::core::ExpertTier& tier, uint64_t segment) {
    const int64_t before = tier.slots();
    if (before <= 0 || !tier.lend_bytes(segment / 8) || tier.slots() >= before) return false;
    const int64_t after = tier.slots();
    return !tier.lend_bytes((uint64_t) tier.mapped_base() + 1) && tier.slots() == after;
}

// Exercise nested lend_bytes() / mapped_base() / reclaim_to() when a live VMM-segmented ext_ arena is present:
// sub-extension loans must report released space via (boundary - mapped_base()), restore exact boundaries without
// over-growing past an intermediate external loan, and handle overflow across ext_ into the base arena.
template <typename VerifyFn>
inline bool check_ext_nested_loan(basalt::core::ExpertTier& tier, uint64_t segment, uint64_t ext_bytes,
                                  bool homes_only, VerifyFn&& verify_resident) {
    const int64_t full_boundary = tier.mapped_base();
    const int64_t full_slots = tier.slots();
    const int64_t full_ext = tier.ext_live_slots();
    if (full_ext <= 0 || full_boundary <= (int64_t) ext_bytes || !tier.partial_lend()) return false;
    std::string err;
    // Lending the entire mapped extent must fail cleanly without disturbing either arena.
    if (tier.lend_bytes((uint64_t) full_boundary) || tier.mapped_base() != full_boundary ||
        tier.slots() != full_slots || tier.ext_live_slots() != full_ext)
        return false;
    // Nested loan smaller than ext_: mapped_base() drops by >= segment, base stays intact, reclaim_to() restores all.
    if (!tier.lend_bytes(segment)) return false;
    if (tier.mapped_base() >= full_boundary || (uint64_t) (full_boundary - tier.mapped_base()) < segment) return false;
    if (tier.ext_live_slots() <= 0 || tier.ext_live_slots() >= full_ext) return false;
    if (full_slots - tier.slots() != full_ext - tier.ext_live_slots()) return false;
    if (!verify_resident(tier.slots())) return false;
    if (tier.reclaim_to(-1, err) || tier.reclaim_to(full_boundary + (int64_t) segment, err)) return false;
    err.clear();
    if (!tier.reclaim_to(full_boundary, err) || tier.mapped_base() != full_boundary ||
        tier.ext_live_slots() != full_ext || tier.slots() != full_slots || !verify_resident(full_slots))
        return false;
    // Intermediate external-loan boundary inside ext_: nested loan must restore only to mid_boundary.
    if (ext_bytes >= 3 * segment) {
        if (!tier.lend_bytes(segment)) return false;
        const int64_t mid_boundary = tier.mapped_base();
        const int64_t mid_ext = tier.ext_live_slots();
        const int64_t mid_slots = tier.slots();
        if (mid_boundary >= full_boundary || mid_ext <= 0 || mid_ext >= full_ext) return false;
        if (!tier.lend_bytes(segment)) return false;
        if (tier.mapped_base() >= mid_boundary || (uint64_t) (mid_boundary - tier.mapped_base()) < segment) return false;
        if (tier.ext_live_slots() <= 0 || tier.ext_live_slots() >= mid_ext || !verify_resident(tier.slots())) return false;
        err.clear();
        if (!tier.reclaim_to(mid_boundary, err) || tier.mapped_base() != mid_boundary ||
            tier.ext_live_slots() != mid_ext || tier.slots() != mid_slots || !verify_resident(mid_slots))
            return false;
        // Overflow from ext_ into base: homes-only base refuses cleanly; segmented copies base spills and restores to mid then full.
        if (!tier.reclaim_to(full_boundary, err) || tier.mapped_base() != full_boundary ||
            tier.ext_live_slots() != full_ext || tier.slots() != full_slots)
            return false;
        const uint64_t overflow = ext_bytes + segment;
        if (homes_only) {
            if (tier.lend_bytes(overflow) || tier.mapped_base() != full_boundary ||
                tier.slots() != full_slots || tier.ext_live_slots() != full_ext)
                return false;
        } else if ((uint64_t) (full_boundary - (int64_t) ext_bytes) >= 2 * segment) {
            if (!tier.lend_bytes(overflow)) return false;
            if (tier.ext_live_slots() != 0 || tier.slots() >= full_slots - full_ext) return false;
            if ((uint64_t) (full_boundary - tier.mapped_base()) < overflow || !verify_resident(tier.slots())) return false;
            err.clear();
            if (!tier.reclaim_to(mid_boundary, err) || tier.mapped_base() != mid_boundary ||
                tier.ext_live_slots() != mid_ext || tier.slots() != mid_slots || !verify_resident(mid_slots))
                return false;
            err.clear();
            if (!tier.reclaim_to(full_boundary, err) || tier.mapped_base() != full_boundary ||
                tier.ext_live_slots() != full_ext || tier.slots() != full_slots || !verify_resident(full_slots))
                return false;
        }
    }
    return true;
}

// Exercise a segment-aligned slot end in VMM-segmented ext_:
// (IQ1_M gate/up + Q4_K down at 512x512 -> exact 256 KiB blob, 8 slots == exact 2 MiB granule).
// Shrinking ext_ to an exact slot end must exclude the boundary slot so the last surviving expert
// retains at least kReadPast mapped bytes behind it, and running the real GPU expert kernel on that
// last surviving expert must stay strictly in bounds (verifiable under compute-sanitizer).
inline bool check_ext_read_past_guard(const std::string& path) {
    using namespace basalt;
    const uint64_t gran = core::vmm::granularity();
    constexpr int kLayers = 4, kIq1m = 29, kQ4K = 12, kDim = 512;
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kIq1m, kQ4K, kDim, kDim);
    const uint64_t blob = (uint64_t) L.bytes;
    if (blob != 262144 || gran < (uint64_t) kLayers * blob || (gran % ((uint64_t) kLayers * blob)) != 0 || gran > (16ull << 20))
        return true;   // skip only on exotic VMM granularities where 4 * 256 KiB does not divide gran
    const int64_t slots_per_gran = (int64_t) (gran / blob);
    const int64_t per_gran_layer = slots_per_gran / kLayers;
    const int64_t base_pl = 2 * per_gran_layer, ext_pl = 4 * per_gran_layer;
    const int n_expert = (int) (base_pl + ext_pl + 4);
    const uint64_t one_each = (uint64_t) kLayers * blob;

    std::vector<uint8_t> data((size_t) kLayers * (size_t) n_expert * (size_t) blob);
    uint64_t st = 0x51a7b3c9d1e2f304ull;
    for (uint8_t& b : data) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        b = (uint8_t) (((st >> 33) & 0x3fu) | 0x01u);   // strictly finite non-zero FP16 scales
    }
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
        if (!f) return false;
    }
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) return false;
    float* h_rows = nullptr;
    if (cudaMallocHost((void**) &h_rows, 2 * (size_t) kDim * sizeof(float)) != cudaSuccess) {
        platform::close_fd(fd);
        return false;
    }
    bool ok = true;
    for (const bool keep_homes : {true, false}) {
        core::ExpertTierSpec sp;
        sp.area = "basalt test";
        sp.name = keep_homes ? "ext-readpast-homes" : "ext-readpast-copies";
        sp.n_layers = kLayers;
        sp.n_expert = n_expert;
        sp.top_k = 2;
        sp.n_embd = kDim;
        sp.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            sp.layers.push_back({kIq1m, kQ4K, (uint64_t) l * (uint64_t) n_expert * blob, blob, 0.f});
        sp.path = path;
        sp.fd = fd;
        sp.range = core::FileRange(path, 0, data.size());
        sp.diag_tier_ram = n_expert;
        sp.diag_tier_vram = (int) (base_pl + ext_pl);
        sp.keep_homes = keep_homes;
        sp.lend_segment = gran;
        sp.gpus.mode = program::GpuMode::One;
        sp.gpus.cards.push_back({});
        sp.gpus.cards.back().device = 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why, err;
        const uint64_t base_room = (uint64_t) base_pl * one_each + one_each / 2;
        if (!core::device_memory(-1, free_b, total_b, why) ||
            free_b <= base_room + (uint64_t) (base_pl + ext_pl) * one_each + (8ull << 20)) {
            ok = false;
            break;
        }
        core::ExpertTier::Reserve res;
        if (keep_homes) res.homes = free_b - base_room;
        else res.copies = free_b - base_room;
        auto tier_p = std::make_unique<core::ExpertTier>(sp);
        auto& tier = *tier_p;
        core::LoadPlan plan;
        core::Loader ld;
        if (!tier.open(res, h_rows, plan, err) || !ld.run(plan, err) || !tier.attach(err)) { ok = false; break; }
        const int64_t full_ext = (int64_t) kLayers * ext_pl;
        const int64_t full_slots = (int64_t) kLayers * (base_pl + ext_pl);
        const int64_t full_boundary = tier.mapped_base();
        if (tier.ext_live_slots() != full_ext || tier.slots() != full_slots) { ok = false; break; }

        std::unordered_set<const uint8_t*> before_ptrs;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < n_expert; ++e)
                if (const uint8_t* p = tier.locate(l, e).dev) before_ptrs.insert(p);

        // Shrink 1: unmaps the trailing kReadPast granule so mapped_bytes lands on exact slot (full_ext - 1) end.
        // That boundary slot must be excluded so the last surviving slot retains >= kReadPast mapped bytes.
        if (!tier.lend_bytes(gran)) { ok = false; break; }
        const int64_t mid_boundary = tier.mapped_base();
        if (mid_boundary >= full_boundary || (uint64_t) (full_boundary - mid_boundary) < gran ||
            tier.ext_live_slots() != full_ext - 1 || tier.slots() != full_slots - 1) {
            ok = false;
            break;
        }
        std::unordered_set<const uint8_t*> after1_ptrs;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < n_expert; ++e)
                if (const uint8_t* p = tier.locate(l, e).dev) after1_ptrs.insert(p);
        const uint8_t* dropped = nullptr;
        int dropped_n = 0;
        for (const uint8_t* p : before_ptrs)
            if (after1_ptrs.find(p) == after1_ptrs.end()) { dropped = p; ++dropped_n; }
        if (dropped_n != 1 || !dropped) { ok = false; break; }
        const uint8_t* const ext_base = dropped - (size_t) (full_ext - 1) * (size_t) blob;
        const uint8_t* const ext_end = ext_base + (size_t) full_ext * (size_t) blob;

        // Shrink 2: unmaps one more full granule; mapped_bytes lands on exact slot (full_ext - slots_per_gran - 1) end.
        if (!tier.lend_bytes(gran)) { ok = false; break; }
        const int64_t want_ext2 = full_ext - slots_per_gran - 1;
        if (tier.mapped_base() >= mid_boundary || (uint64_t) (mid_boundary - tier.mapped_base()) < gran ||
            tier.ext_live_slots() != want_ext2 || tier.slots() != full_slots - (full_ext - want_ext2)) {
            ok = false;
            break;
        }
        const uint8_t* last_dev = nullptr;
        int last_l = -1, last_e = -1, ext_found = 0;
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < n_expert; ++e) {
                const uint8_t* p = tier.locate(l, e).dev;
                if (p && p >= ext_base && p < ext_end) {
                    ++ext_found;
                    if (!last_dev || p > last_dev) { last_dev = p; last_l = l; last_e = e; }
                }
            }
        }
        if (ext_found != want_ext2 || last_dev != ext_base + (size_t) (want_ext2 - 1) * (size_t) blob) {
            ok = false;
            break;
        }
        // Directly read blob + kReadPast bytes from the last surviving expert AND run gated_mlp_clamped on it.
        std::vector<uint8_t> probe((size_t) blob + (size_t) core::ExpertCache::kReadPast);
        const uint8_t* want_bytes = data.data() + ((size_t) last_l * (size_t) n_expert + (size_t) last_e) * (size_t) blob;
        if (cudaMemcpy(probe.data(), last_dev, probe.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            std::memcmp(probe.data(), want_bytes, (size_t) blob) != 0) {
            ok = false;
            break;
        }
        float *d_x = nullptr, *d_out = nullptr;
        void *d_xq = nullptr, *d_scr = nullptr;
        const size_t act_b = kernels::native_expert_act_bytes(tier.fmt(0));
        const size_t scr_b = kernels::gated_mlp_scratch_bytes(1, kDim);
        std::vector<float> hx((size_t) kDim, 0.25f), hout((size_t) kDim, 0.0f);
        bool kern_ok = cudaMalloc((void**) &d_x, (size_t) kDim * sizeof(float)) == cudaSuccess &&
                       cudaMalloc((void**) &d_out, (size_t) kDim * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&d_xq, act_b) == cudaSuccess &&
                       cudaMalloc(&d_scr, scr_b) == cudaSuccess &&
                       cudaMemcpy(d_x, hx.data(), (size_t) kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        if (kern_ok) {
            kernels::quantize_q8_1_rows(d_x, 1, kDim, d_xq, nullptr);
            kernels::gated_mlp_clamped(L, 7.0f, last_dev, 1, 1, d_xq, d_scr, d_out, nullptr);
            kern_ok = cudaDeviceSynchronize() == cudaSuccess &&
                      cudaMemcpy(hout.data(), d_out, (size_t) kDim * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
            for (float v : hout) kern_ok = kern_ok && std::isfinite(v);
        }
        cudaFree(d_scr);
        cudaFree(d_xq);
        cudaFree(d_out);
        cudaFree(d_x);
        if (!kern_ok) { ok = false; break; }

        // Restore to mid_boundary (exact slot-aligned boundary) then full_boundary.
        err.clear();
        if (!tier.reclaim_to(mid_boundary, err) || tier.mapped_base() != mid_boundary ||
            tier.ext_live_slots() != full_ext - 1 || tier.slots() != full_slots - 1) {
            ok = false;
            break;
        }
        err.clear();
        if (!tier.reclaim_to(full_boundary, err) || tier.mapped_base() != full_boundary ||
            tier.ext_live_slots() != full_ext || tier.slots() != full_slots) {
            ok = false;
            break;
        }
        std::vector<uint8_t> got((size_t) blob);
        int verified = 0;
        for (int l = 0; l < kLayers && ok; ++l) {
            for (int e = 0; e < n_expert && ok; ++e) {
                const uint8_t* p = tier.locate(l, e).dev;
                if (!p) continue;
                ++verified;
                const uint8_t* w = data.data() + ((size_t) l * (size_t) n_expert + (size_t) e) * (size_t) blob;
                if (cudaMemcpy(got.data(), p, (size_t) blob, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    std::memcmp(got.data(), w, (size_t) blob) != 0)
                    ok = false;
            }
        }
        if (verified != full_slots) ok = false;
        if (!ok) break;
    }
    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    return ok;
}

// Exercise two COW-sharing ElasticArray slots interacting with a segmented ExpertTier (ext_ partial lend):
// share read-only prefix -> lend part of ext_ -> privatize slot1 while slot0 owns prefix ->
// constrained-floor zero-progress & partial regrow -> injected bulk sync failure -> retry to full ->
// verify mapped_base, usable slots, ext_live_slots, resident expert bytes, and both slots against isolated refs.
template <typename VerifyFn>
inline bool check_ext_cow_constrained_regrow(basalt::core::ExpertTier& tier, uint64_t gran,
                                             std::atomic_bool* fail_sync, VerifyFn&& verify_resident) {
    using basalt::core::ElasticArray;
    const int64_t full_boundary = tier.mapped_base();
    const int64_t full_slots = tier.slots();
    const int64_t full_ext = tier.ext_live_slots();
    if (full_ext <= 0 || !tier.partial_lend()) return false;

    const uint64_t prefix_b = 4 * gran, end_b = 5 * gran, cut_b = 2 * gran;
    ElasticArray slot0, slot1;
    std::string err;
    if (!slot0.open(end_b, err, 1, /*shareable=*/true) || !slot1.open(end_b, err, 1, /*shareable=*/true)) return false;
    if (!slot0.ensure(prefix_b, 0, err)) return false;

    std::vector<uint8_t> ref0((size_t) end_b), ref1((size_t) end_b), got((size_t) end_b);
    for (size_t i = 0; i < (size_t) prefix_b; ++i) {
        const uint8_t v = (uint8_t) ((i * 37u + (i >> 12) * 19u + 7u) & 0xffu);
        ref0[i] = ref1[i] = v;
    }
    if (cudaMemcpy(slot0.data(), ref0.data(), (size_t) prefix_b, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (slot1.share_prefix_from(slot0, prefix_b, err) != prefix_b || !err.empty()) return false;
    if (slot0.read_only_end() != prefix_b || slot1.read_only_end() != prefix_b || slot1.shared_bytes() != prefix_b)
        return false;

    // Step 2: lend part of the segmented ext_ arena while both slots share the read-only prefix.
    if (!tier.lend_bytes(2 * gran)) return false;
    const int64_t lent_boundary = tier.mapped_base();
    const int64_t lent_slots = tier.slots();
    const int64_t lent_ext = tier.ext_live_slots();
    if (lent_boundary > full_boundary - (int64_t) (2 * gran) || lent_ext <= 0 || lent_ext >= full_ext ||
        full_slots - lent_slots != full_ext - lent_ext || !verify_resident(lent_slots))
        return false;

    // Step 3: privatize slot1 while slot0 still owns the read-only prefix (verify constrained keep_free refusal first).
    std::string perr;
    if (slot1.privatize_from(cut_b, 1ull << 50, perr) || slot1.read_only_end() != prefix_b ||
        slot0.read_only_end() != prefix_b)
        return false;
    if (!slot1.privatize_from(cut_b, 0, err) || slot1.read_only_end() != cut_b || slot0.read_only_end() != prefix_b)
        return false;
    if (!slot0.ensure(end_b, 0, err) || !slot1.ensure(end_b, 0, err)) return false;
    std::fill(ref1.begin() + (ptrdiff_t) cut_b, ref1.end(), (uint8_t) 0x5au);
    std::fill(ref0.begin() + (ptrdiff_t) prefix_b, ref0.end(), (uint8_t) 0xa5u);
    if (cudaMemcpy(slot1.data() + cut_b, ref1.data() + cut_b, (size_t) (end_b - cut_b), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(slot0.data() + prefix_b, ref0.data() + prefix_b, (size_t) (end_b - prefix_b), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (cudaMemcpy(got.data(), slot0.data(), (size_t) end_b, cudaMemcpyDeviceToHost) != cudaSuccess || got != ref0)
        return false;
    if (cudaMemcpy(got.data(), slot1.data(), (size_t) end_b, cudaMemcpyDeviceToHost) != cudaSuccess || got != ref1)
        return false;

    // Step 4a: constrained budget (free_floor above current free VRAM) -> zero-progress reclaim leaves state intact.
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!basalt::core::device_memory(-1, free_b, total_b, why)) return false;
    tier.set_free_floor((int64_t) ((free_b >> 20) + 128));
    if (!tier.reclaim(err, /*restore=*/true)) return false;
    if (tier.mapped_base() != lent_boundary || tier.slots() != lent_slots || tier.ext_live_slots() != lent_ext ||
        tier.closed_wanted(0) == 0 || !verify_resident(lent_slots))
        return false;

    // Step 4b: partially relaxed budget -> reclaims a strict subset of granules.
    const uint64_t partial_floor = free_b > gran ? free_b - gran : 0;
    tier.set_free_floor((int64_t) (partial_floor >> 20));
    if (!tier.reclaim(err, /*restore=*/true)) return false;
    const int64_t mid_boundary = tier.mapped_base();
    const int64_t mid_slots = tier.slots();
    const int64_t mid_ext = tier.ext_live_slots();
    if (mid_boundary <= lent_boundary || mid_boundary >= full_boundary ||
        mid_ext <= lent_ext || mid_ext >= full_ext || mid_slots <= lent_slots || mid_slots >= full_slots ||
        !verify_resident(mid_slots))
        return false;

    // Step 4c: relax budget and exercise a real failed regrow sync (when wrapped), then retry to full.
    tier.set_free_floor(-1);
    if (fail_sync != nullptr) {
        tier.grow_start();
        fail_sync->store(true);
        if (tier.grow_finish() || fail_sync->load()) return false;
        if (tier.mapped_base() != full_boundary || tier.ext_live_slots() != full_ext || tier.slots() != full_slots)
            return false;
        if (!verify_resident(mid_slots)) return false;   // rolled-back copies are not published until retry
        tier.grow_start();
        if (!tier.grow_finish()) return false;
    } else {
        if (!tier.reclaim(err, /*restore=*/true)) return false;
    }
    if (tier.mapped_base() != full_boundary || tier.slots() != full_slots || tier.ext_live_slots() != full_ext ||
        tier.closed_wanted(0) != 0 || !verify_resident(full_slots))
        return false;
    if (cudaMemcpy(got.data(), slot0.data(), (size_t) end_b, cudaMemcpyDeviceToHost) != cudaSuccess || got != ref0)
        return false;
    if (cudaMemcpy(got.data(), slot1.data(), (size_t) end_b, cudaMemcpyDeviceToHost) != cudaSuccess || got != ref1)
        return false;
    return true;
}

// During a partial reclaim, relocate mixed-size experts only within the mapped prefix. Every resident
// blob must retain its bytes, and main-card homes must keep their addresses through full regrowth.
template <typename Rng>
inline bool check_ext_mixed_relocation(const std::string& mp, float* h_rows, Rng mrng) {
    using namespace basalt;
    constexpr int kLayers = 4, kExperts = 48, kDim = 256, kQ4K = 12;
    constexpr int kQ8_0 = 8;
    const kernels::NativeExpertLayout L_big = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    const kernels::NativeExpertLayout L_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    std::vector<uint8_t> mdata;
    std::vector<core::ExpertTierSpec::Layer> mlayers;
    uint64_t foff = 0;
    for (int l = 0; l < kLayers; ++l) {
        core::ExpertTierSpec::Layer ly;
        ly.gu_type = kQ8_0;
        ly.d_type = kQ8_0;
        ly.offset = foff;
        ly.blob_bytes = L_big.bytes;
        ly.expert_gu_type.resize(kExperts);
        ly.expert_d_type.resize(kExperts);
        ly.expert_offset.resize(kExperts);
        ly.expert_bytes.resize(kExperts);
        uint64_t loff = 0;
        for (int e = 0; e < kExperts; ++e) {
            const bool big = (e >= 6 && e < 22);
            const uint64_t sz = big ? L_big.bytes : L_sm.bytes;
            ly.expert_gu_type[(size_t) e] = big ? kQ8_0 : kQ4K;
            ly.expert_d_type[(size_t) e] = big ? kQ8_0 : kQ4K;
            ly.expert_offset[(size_t) e] = loff;
            ly.expert_bytes[(size_t) e] = sz;
            const size_t base = mdata.size();
            mdata.resize(base + (size_t) sz);
            for (size_t i = 0; i < (size_t) sz; ++i)
                mdata[base + i] = (uint8_t) ((mrng.next() ^ (uint32_t) (l * 131 + e * 17 + i)) & 0xff);
            loff += sz;
        }
        mlayers.push_back(std::move(ly));
        foff += loff;
    }
    {
        std::ofstream f(mp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(mdata.data()), (std::streamsize) mdata.size());
        if (!f) return false;
    }
    const int mfd = platform::open_fd_utf8(mp);
    if (mfd < 0) return false;
    struct CloseFile {
        int fd;
        ~CloseFile() { platform::close_fd(fd); }
    } file{mfd};
    auto verify_m9 = [&](core::ExpertTier& tier, int& out_res) -> bool {
        std::vector<uint8_t> got((size_t) L_big.bytes);
        out_res = 0;
        for (int l = 0; l < kLayers; ++l) {
            const auto& ly = mlayers[(size_t) l];
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                ++out_res;
                const uint64_t sz = ly.expert_bytes[(size_t) e];
                if (cudaMemcpy(got.data(), src.dev, (size_t) sz, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                const uint8_t* want = mdata.data() + ly.offset + ly.expert_offset[(size_t) e];
                if (std::memcmp(got.data(), want, (size_t) sz) != 0) return false;
            }
        }
        return true;
    };
    core::ExpertTierSpec sp;
    sp.area = "basalt test";
    sp.name = "mc-ext-lent-reloc";
    sp.n_layers = kLayers;
    sp.n_expert = kExperts;
    sp.top_k = 4;
    sp.n_embd = kDim;
    sp.n_ff = kDim;
    sp.layers = mlayers;
    sp.path = mp;
    sp.fd = mfd;
    sp.range = core::FileRange(mp, 0, mdata.size());
    sp.diag_tier_ram = kExperts;
    sp.keep_homes = true;
    sp.expert_cache = kLayers * kExperts;
    sp.lend_segment = core::vmm::granularity();
    uint64_t free_b = 0, total_b = 0;
    std::string why, err;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    const uint64_t sm_layer = (uint64_t) kLayers * ((L_sm.bytes + 255) / 256 * 256);
    core::ExpertTier::Reserve res;
    const uint64_t base_room = 12 * sm_layer + sm_layer / 2;
    if (free_b <= base_room) return false;
    res.homes = free_b - base_room;
    res.beside_homes = 0;
    res.modules = 0;
    auto tier_p = std::make_unique<core::ExpertTier>(sp);
    auto& tier = *tier_p;
    core::LoadPlan plan;
    bool ok = tier.open(res, h_rows, plan, err);
    if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
    if (!ok) return false;
    {
        const int nh = (int) tier.main_card_homes();
        const int64_t full_slots = tier.slots(), full_ext = tier.ext_live_slots();
        if (!(nh > 0 && nh < kExperts && full_slots == kLayers * kExperts && full_ext > 0)) return false;
        std::vector<const uint8_t*> home_ptrs((size_t) kLayers * nh);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < nh; ++e) home_ptrs[(size_t) l * nh + e] = tier.locate(l, e).dev;
        int n_init = 0, n_lent = 0, n_mid = 0, n_full = 0;
        if (!(verify_m9(tier, n_init) && n_init == full_slots)) return false;
        for (int round = 0; round < 2; ++round)
            for (int l = 0; l < kLayers; ++l)
                for (int e = 22; e < kExperts; e += 4) {
                    const int32_t ids[4] = {e, std::min(e + 1, kExperts - 1), std::min(e + 2, kExperts - 1), std::min(e + 3, kExperts - 1)};
                    core::ExpertTier::Lookup lk;
                    tier.begin_token();
                    if (!tier.lookup(l, ids, 4, lk, err)) return false;
                }
        tier.settle();
        const uint64_t gran = core::vmm::granularity();
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const uint64_t want_lend = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + 6 * gran;
        if (!tier.lend(want_lend)) return false;
        const int64_t lent_ext = tier.ext_live_slots();
        if (!(lent_ext > 0 && lent_ext < full_ext && verify_m9(tier, n_lent) && n_lent == tier.slots())) return false;
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        tier.set_free_floor((int64_t) ((free_b > 2 * gran ? free_b - 2 * gran : 0) >> 20));
        if (!tier.reclaim(err, /*restore=*/true)) return false;
        const int64_t mid_ext = tier.ext_live_slots();
        if (!(mid_ext > lent_ext && mid_ext < full_ext && verify_m9(tier, n_mid) && n_mid == tier.slots())) return false;
        tier.set_free_floor(-1);
        if (!(tier.reclaim(err, /*restore=*/true) && tier.slots() == full_slots && tier.ext_live_slots() == full_ext)) return false;
        if (!(verify_m9(tier, n_full) && n_full == full_slots)) return false;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < nh; ++e) if (tier.locate(l, e).dev != home_ptrs[(size_t) l * nh + e]) return false;
    }
    return true;
}

template <class CheckFn>
inline bool check_ext_partial_lend(basalt::core::ExpertTier& tier, int n_layers, int n_experts, int base_target,
                                   int total_target, bool keep_homes, CheckFn&& check_res) {
    using namespace basalt;
    const int64_t full_slots = tier.slots();
    const int64_t full_ext = tier.ext_live_slots();
    if (full_ext != (int64_t) n_layers * (total_target - base_target) || !tier.partial_lend()) return false;
    int hot_ext[2] = {-1, -1};
    for (int e = base_target; e < n_experts && hot_ext[1] < 0; ++e) {
        if (tier.locate(0, e).dev != nullptr) {
            if (hot_ext[0] < 0) hot_ext[0] = e;
            else hot_ext[1] = e;
        }
    }
    if (hot_ext[0] < 0 || hot_ext[1] < 0) return false;
    std::string err;
    for (int l = 0; l < n_layers; ++l) {
        const int32_t ids[2] = {hot_ext[0], hot_ext[1]};
        core::ExpertTier::Lookup lk;
        tier.begin_token();
        if (!tier.lookup(l, ids, 2, lk, err)) return false;
    }
    tier.settle();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    const uint64_t gran = core::vmm::granularity();
    const uint64_t want_free = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + gran;
    if (!tier.lend(want_free)) return false;
    const int64_t after_ext = tier.ext_live_slots();
    const int64_t after_slots = tier.slots();
    if (!(after_ext < full_ext && after_ext > 0) || full_slots - after_slots != full_ext - after_ext) return false;
    for (int l = 0; l < n_layers; ++l)
        if (!tier.locate(l, hot_ext[0]).dev || !tier.locate(l, hot_ext[1]).dev) return false;
    if (!check_res(after_slots)) return false;
    tier.grow_start();
    if (!tier.grow_finish() || tier.slots() != full_slots || tier.ext_live_slots() != full_ext || !check_res(full_slots))
        return false;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    const uint64_t want2 = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + gran;
    if (!tier.lend(want2) || tier.ext_live_slots() >= full_ext || tier.closed_wanted(0) <= tier.free_floor()) return false;
    if (!tier.reclaim(err, /*restore=*/true) || tier.slots() != full_slots || tier.ext_live_slots() != full_ext ||
        !check_res(full_slots))
        return false;
    if (keep_homes) {
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const uint64_t too_much = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + (64ull << 20);
        if (tier.lend(too_much) || tier.slots() != full_slots || tier.ext_live_slots() != full_ext) return false;
        int ns = 0;
        if (tier.grow_scratch_loan(n_layers, [&](int) { return gran; }, ns) || tier.slots() != full_slots) return false;
    }
    return true;
}

// Transactional grow_scratch_loan on a copies-only cache_: declined no-op, fresh downward growth with
// incremental staging funding, extending an active scratch loan with fixed high endpoint and intact
// mandatory bytes, and mixed partially-mapped growth + ordinary scratch retry + full restore.
inline bool check_grow_scratch_loan(basalt::core::ExpertTier& tier, uint64_t blob, int layers, int experts,
                                    uint64_t segment, std::string& err) {
    const auto max_off = [&] {
        int m = 0;
        for (int l = 0; l < layers; ++l) {
            int held = 0;
            for (int e = 0; e < experts; ++e) held += tier.locate(l, e).dev != nullptr;
            m = std::max(m, experts - held);
        }
        return m;
    };
    const auto extra_stg = [&](int a, int b, uint64_t sb) -> uint64_t {
        return b > a ? ((2ull * (uint64_t) (b - a) * sb + basalt::core::ExpertCache::kReadPast + 255ull) & ~255ull) : 0;
    };
    const int64_t full = tier.slots();
    const uint64_t slot_b = (blob + 255) & ~255ull, ep0 = tier.backing_epoch(), ask = 64ull << 10;
    const auto need_fn = [&](uint64_t req, int cur) {
        return [&, req, cur](int most_off) -> uint64_t { return req + extra_stg(cur, most_off, slot_b); };
    };
    const uint64_t max_lend = (uint64_t) std::max<int64_t>(0, tier.mapped_base() - (int64_t) segment);
    const int old_stage = max_off();
    int stage1 = old_stage;
    // 1-byte-past-limit rejection mutates zero state.
    if (tier.grow_scratch_loan(layers, need_fn(max_lend + 1, old_stage), stage1)) return false;
    if (tier.lent_bytes() != 0 || tier.slots() != full || tier.backing_epoch() != ep0 || stage1 != old_stage) return false;
    if (!tier.grow_scratch_loan(layers, need_fn(ask, old_stage), stage1)) return false;
    stage1 = std::max(old_stage, stage1);
    uint8_t* const base0 = tier.lent_data();
    const uint64_t len0 = tier.lent_bytes(), ep1 = tier.backing_epoch();
    const int64_t slots1 = tier.slots();
    if (!base0 || stage1 < old_stage || stage1 < max_off() || len0 < ask + extra_stg(old_stage, stage1, slot_b) ||
        slots1 >= full || ep1 <= ep0)
        return false;
    const uint8_t* const hi0 = base0 + len0;
    const size_t canary_n = (size_t) std::min<uint64_t>(len0, 65536);
    if (cudaMemset(base0, 0xA5, canary_n) != cudaSuccess) return false;
    // Deep cut forces min-layer residency down (stage2 > stage1) and funds two-bank staging + guard.
    int stage2 = stage1;
    const uint64_t ask2 = segment + (64ull << 10);
    if (!tier.grow_scratch_loan(layers, need_fn(ask2, stage1), stage2)) return false;
    stage2 = std::max(stage1, stage2);
    const uint64_t ex2 = extra_stg(stage1, stage2, slot_b);
    if (stage2 <= stage1 || stage2 < max_off() || tier.lent_bytes() < len0 + ask2 + ex2 ||
        tier.lent_data() + tier.lent_bytes() != hi0 || tier.slots() >= slots1 || tier.backing_epoch() <= ep1)
        return false;
    std::vector<uint8_t> buf(canary_n, 0);
    if (cudaMemcpy(buf.data(), base0, canary_n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (uint8_t b : buf)
        if (b != 0xA5) return false;
    if (!tier.reclaim(err, /*restore=*/true) || tier.lent_bytes() != 0 || tier.slots() != full) return false;
    // Exact boundary check on that deep cut: net capacity succeeds, net capacity + 1 declines with zero mutation.
    int sb1 = old_stage;
    if (!tier.grow_scratch_loan(layers, need_fn(ask, old_stage), sb1) || tier.lent_bytes() != len0) return false;
    sb1 = std::max(old_stage, sb1);
    const uint64_t rem_b = (uint64_t) std::max<int64_t>(0, tier.mapped_base() - (int64_t) len0 - (int64_t) segment);
    const uint64_t exact_net = rem_b > ex2 ? rem_b - ex2 : 0;
    const uint64_t ep_b = tier.backing_epoch();
    const int64_t slots_b = tier.slots();
    int sb2 = sb1;
    if (exact_net == 0 || tier.grow_scratch_loan(layers, need_fn(exact_net + 1, sb1), sb2)) return false;
    if (tier.lent_bytes() != len0 || tier.slots() != slots_b || tier.backing_epoch() != ep_b || sb2 != sb1) return false;
    if (!tier.grow_scratch_loan(layers, need_fn(exact_net, sb1), sb2) || std::max(sb1, sb2) != stage2) return false;
    if (!tier.reclaim(err, /*restore=*/true) || tier.lent_bytes() != 0 || tier.slots() != full) return false;
    // Partially-mapped cache_ -> grow_scratch_loan -> ordinary scratch retry -> full reclaim restores both.
    if (!tier.lend_bytes(segment)) return false;
    const int64_t part_slots = tier.slots(), part_base = tier.mapped_base();
    const uint64_t part_ep = tier.backing_epoch();
    int stage_p = max_off();
    if (!tier.grow_scratch_loan(layers, need_fn(ask, stage_p), stage_p)) return false;
    uint8_t* const pbase = tier.lent_data();
    const uint64_t plen = tier.lent_bytes();
    if (!pbase || plen < ask || tier.slots() >= part_slots || tier.mapped_base() != part_base || tier.backing_epoch() <= part_ep)
        return false;
    const uint8_t* const phi = pbase + plen;
    const size_t pcan = (size_t) std::min<uint64_t>(plen, 65536);
    if (cudaMemset(pbase, 0x3C, pcan) != cudaSuccess) return false;
    if (!tier.lend_bytes(segment / 2, /*scratch=*/true)) return false;
    if (tier.mapped_base() != part_base || tier.lent_bytes() <= plen || tier.lent_data() + tier.lent_bytes() != phi)
        return false;
    std::vector<uint8_t> pbuf(pcan, 0);
    if (cudaMemcpy(pbuf.data(), pbase, pcan, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (uint8_t b : pbuf)
        if (b != 0x3C) return false;
    return tier.reclaim(err, /*restore=*/true) && tier.lent_bytes() == 0 && tier.slots() == full;
}
