// tests/core/checkpoint_transfer_test.cpp - a checkpoint's running state between the device and pooled host blocks.
//
// Many small regions plus a large one, the geometry of a model's per-layer state: copy out and in are bitwise round
// trips; a deferred save is a snapshot (the device state changes right after it is issued, in the stream's order) and
// its bytes are there only after finish(); page-locked and ordinary host bytes, the bounce buffer, a save that does not
// fit the spare and one that follows another all end with the same bytes.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "FAIL: cuda: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

struct Device {
    std::vector<void*> bufs;
    std::vector<size_t> sizes;
    ~Device() { for (void* b : bufs) cudaFree(b); }
    void add(size_t n) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, n));
        bufs.push_back(p);
        sizes.push_back(n);
    }
    std::vector<DeviceRegion> regions() const {
        std::vector<DeviceRegion> r;
        for (size_t i = 0; i < bufs.size(); ++i) r.push_back({bufs[i], sizes[i]});
        return r;
    }
    size_t bytes() const { size_t n = 0; for (size_t s : sizes) n += s; return n; }
    void fill(uint32_t seed, cudaStream_t stream = nullptr) {
        std::mt19937 rng(seed);
        for (size_t i = 0; i < bufs.size(); ++i) {
            std::vector<uint8_t> h(sizes[i]);
            for (uint8_t& b : h) b = (uint8_t) rng();
            cuda_check(cudaMemcpy(bufs[i], h.data(), h.size(), cudaMemcpyHostToDevice));
        }
        (void) stream;
    }
    std::vector<uint8_t> read() const {
        std::vector<uint8_t> out;
        for (size_t i = 0; i < bufs.size(); ++i) {
            std::vector<uint8_t> h(sizes[i]);
            cuda_check(cudaMemcpy(h.data(), bufs[i], h.size(), cudaMemcpyDeviceToHost));
            out.insert(out.end(), h.begin(), h.end());
        }
        return out;
    }
};
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::puts("no CUDA device: skipped"); return 77; }
    std::string err;

    // 130 small regions of odd sizes and a few of 600 KiB: about 12 MiB, like a deep model's rings and compressors
    Device d;
    std::mt19937 rng(7);
    for (int i = 0; i < 130; ++i) d.add(i % 9 == 0 ? 600 * 1024 : 1 + rng() % 70000);
    const size_t total = d.bytes();
    d.fill(1);
    const std::vector<uint8_t> original = d.read();

    // pooled blocks: page-locked on unbounded hosts when the driver allows it; pageable on bounded-registration hosts
    check(CheckpointBytes::allocator_type::reserve(total, 3, &kCheckpointPin), "three blocks reserved");
    const size_t pool_reserved = CheckpointBytes::allocator_type::reserved_bytes();
    const size_t pool_locked_bytes = CheckpointBytes::allocator_type::locked_bytes();
    const bool all_locked = pool_reserved > 0 && pool_locked_bytes >= pool_reserved;
    if constexpr (basalt::platform::kBoundHostRegistration)
        check(pool_locked_bytes == 0, "bounded-registration hosts keep pooled blocks pageable");
    const char* pool_kind = pool_locked_bytes == 0 ? "pageable"
                          : all_locked             ? "locked"
                                                   : "partially locked";
    std::printf("pinned pool: %s\n", pool_kind);
    CheckpointBytes a, b, c;
    a.resize(total); b.resize(total); c.resize(total);
    const bool a_pinned = host_range_pinned(a.data());
    const bool b_pinned = host_range_pinned(b.data());
    const bool c_pinned = host_range_pinned(c.data());
    check(!all_locked || (a_pinned && b_pinned && c_pinned), "all pooled blocks are page-locked when pool is fully locked");
    check(pool_locked_bytes != 0 || (!a_pinned && !b_pinned && !c_pinned), "pooled blocks are pageable when pool is unlocked");
    check(!host_range_pinned(std::vector<uint8_t>(16).data()), "an ordinary vector is not");

    {   // copy out: bitwise equal to the device bytes; copy in: the device state returns bitwise after being destroyed
        check(checkpoint_copy_out({{a.edit(), d.regions()}}, nullptr, err), "copy out");
        check(std::equal(a.begin(), a.end(), original.begin()), "copy out is bitwise the device state");
        d.fill(99);
        check(checkpoint_copy_in({{a.data(), d.regions()}}, nullptr, err), "copy in");
        cuda_check(cudaDeviceSynchronize());
        check(d.read() == original, "copy in restores the device state bitwise");
    }
    {   // map_copy_target: with an integrated GPU ordinary memory gets its pages (a zero each); the driver's memory is left alone
        std::vector<uint8_t> loose(3 << 20, 7);
        map_copy_target(loose.data(), loose.size());
        const auto kept = [](const uint8_t* p, size_t n) { return std::all_of(p, p + n, [](uint8_t v) { return v == 7; }); };
        check((loose[0] == 0) == any_integrated_device() && kept(loose.data(), loose.size()) != any_integrated_device(),
              "ordinary memory is mapped exactly when a GPU is integrated");
        if (b_pinned) {
            std::fill_n(b.edit(), b.size(), (uint8_t) 7);
            map_copy_target(b.edit(), total);
            check(kept(b.data(), total), "page-locked memory is not written");
        }
        map_copy_target(d.bufs[0], d.sizes[0]);   // a device pointer: not touched by the CPU
        map_copy_target(nullptr, 1);
        std::vector<uint8_t> fresh(total);
        check(checkpoint_copy_out({{fresh.data(), d.regions()}}, nullptr, err) && fresh == original,
              "copy out to ordinary memory is bitwise the device state");
    }
    {   // a missing buffer is refused
        check(!checkpoint_copy_out({{a.edit(), {{nullptr, 8}}}}, nullptr, err) && !err.empty(), "a region without a buffer is refused");
    }

    check(CheckpointDeferral::bounce_bytes_for(total, true) == CheckpointDeferral::kBounceBytes,
          "fully locked pool keeps floor bounce size");
    check(CheckpointDeferral::bounce_bytes_for(CheckpointDeferral::kBounceBytes / 2, false) == CheckpointDeferral::kBounceBytes,
          "small pageable checkpoint clamps bounce size to floor");
    check(CheckpointDeferral::bounce_bytes_for(total, false) == std::min(total, CheckpointDeferral::kMaxBounceBytes),
          "pageable or mixed pool sizes bounce up to checkpoint size");
    check(CheckpointDeferral::bounce_bytes_for(CheckpointDeferral::kMaxBounceBytes * 2, false) ==
              CheckpointDeferral::kMaxBounceBytes,
          "oversized pageable checkpoint caps bounce size");
    {   // aggregate multi-card bounce budgeting and RAM-floor capping (mixed pool and split near the RAM floor)
        constexpr size_t mib = size_t(1) << 20;
        const std::vector<size_t> split3 = {40 * mib, 30 * mib, 20 * mib};
        check(CheckpointDeferral::aggregate_bounce_bytes(split3, true) == 3 * CheckpointDeferral::kBounceBytes,
              "locked split aggregates one floor bounce per card");
        check(CheckpointDeferral::aggregate_bounce_bytes(split3, false) == 90 * mib,
              "pageable split aggregates per-card bounce sizes");
        const auto capped_split = CheckpointDeferral::plan_bounce_caps(split3, false, 20 * mib);
        check(capped_split.size() == 3 && capped_split[0] == 18 * mib && capped_split[1] == 1 * mib &&
                  capped_split[2] == 1 * mib &&
                  capped_split[0] + capped_split[1] + capped_split[2] == 20 * mib,
              "split close to RAM floor caps aggregate bounce to remaining budget");
        const auto tight_mixed = CheckpointDeferral::plan_bounce_caps({30 * mib}, false, 4 * mib);
        check(tight_mixed.size() == 1 && tight_mixed[0] == 4 * mib,
              "mixed pool close to RAM floor caps bounce to post-pool budget");
        const auto zero_room = CheckpointDeferral::plan_bounce_caps(split3, false, 0);
        check(zero_room.size() == 3 && zero_room[0] == CheckpointDeferral::kBounceBytes &&
                  zero_room[1] == CheckpointDeferral::kBounceBytes &&
                  zero_room[2] == CheckpointDeferral::kBounceBytes,
              "zero extra room keeps floor bounce per card");
        CheckpointDeferral capped_def;
        check(capped_def.reserve(total, err, 2 * mib) && capped_def.bounce_capacity() <= 2 * mib &&
                  capped_def.bounce_capacity() >= CheckpointDeferral::kBounceBytes,
              "reserve enforces explicit bounce cap");
    }

    cudaStream_t work = nullptr;
    cuda_check(cudaStreamCreate(&work));
    CheckpointDeferral deferral;
    check(deferral.reserve(total, err), "reserve the spare");
    const bool pool_has_pageable =
        basalt::platform::kBoundHostRegistration || (pool_reserved > 0 && pool_locked_bytes < pool_reserved);
    const size_t expected_bounce = CheckpointDeferral::bounce_bytes_for(total, !pool_has_pageable);
    check(deferral.bounce_capacity() >= CheckpointDeferral::kBounceBytes &&
              deferral.bounce_capacity() <= expected_bounce,
          "bounce buffer stays between floor and planned target (covering 1 MiB retry fallback)");
    {   // a deferred save is a snapshot: the stream's later work changes the live state, the bytes are the earlier ones
        d.fill(1);
        const size_t b_loose = b_pinned ? 0 : total;
        const bool b_fits = b_loose <= deferral.bounce_capacity();
        check(deferral.save({{b.edit(), d.regions()}}, work, b.data(), err), "deferred save");
        check(b_fits ? deferral.pending() == b.data() : deferral.pending() == nullptr,
              "save to b defers iff its loose bytes fit the bounce buffer");
        for (void* p : d.bufs) cuda_check(cudaMemsetAsync(p, 0x5a, 1, work));   // later work on the same stream
        cuda_check(cudaStreamSynchronize(work));
        check(deferral.finish(err) && deferral.pending() == nullptr, "finish the save");
        check(std::equal(b.begin(), b.end(), original.begin()), "the deferred bytes are the state at the call");
        check(deferral.finish(err), "finishing again is a no-op");
        // deferred restore via the spare (and pinned bounce buffer when pooled blocks are pageable) restores bitwise
        d.fill(77);
        check(deferral.restore({{b.data(), d.regions()}}, work, err), "deferred restore");
        cuda_check(cudaStreamSynchronize(work));
        check(d.read() == original, "deferred restore is bitwise the saved state");
    }
    {   // two saves in a row: the second waits for the first; both land
        d.fill(1);
        check(deferral.save({{b.edit(), d.regions()}}, work, b.data(), err), "first save");
        d.fill(2);
        const std::vector<uint8_t> second = d.read();
        check(deferral.save({{c.edit(), d.regions()}}, work, c.data(), err), "second save");
        check(deferral.finish(err), "finish the second");
        check(std::equal(b.begin(), b.end(), original.begin()) && std::equal(c.begin(), c.end(), second.begin()),
              "each save holds the state of its own call");
    }
    {   // several segments, one of them ordinary host memory
        d.fill(1);
        const std::vector<DeviceRegion> r = d.regions();
        const std::vector<DeviceRegion> head(r.begin(), r.begin() + 60), tail(r.begin() + 60, r.end());
        size_t head_bytes = 0;
        for (const DeviceRegion& x : head) head_bytes += x.bytes;
        std::vector<uint8_t> loose(total - head_bytes);   // not page-locked
        const size_t total_loose = (b_pinned ? 0 : head_bytes) + loose.size();
        const bool fits = total_loose <= deferral.bounce_capacity();
        check(deferral.save({{b.edit(), head}, {loose.data(), tail}}, work, b.data(), err), "save to a pooled and an ordinary segment");
        check(fits ? deferral.pending() == b.data() : deferral.pending() == nullptr,
              "ordinary bytes defer iff they fit the bounce buffer");
        check(deferral.finish(err), "finish");
        check(std::equal(b.begin(), b.begin() + (std::ptrdiff_t) head_bytes, original.begin()) &&
              std::equal(loose.begin(), loose.end(), original.begin() + (std::ptrdiff_t) head_bytes),
              "both segments hold their regions");
    }
    {   // a small ordinary segment goes through the bounce buffer
        Device small;
        for (int i = 0; i < 20; ++i) small.add(1 + (size_t) (i * 37));
        small.fill(5);
        const std::vector<uint8_t> want = small.read();
        std::vector<uint8_t> loose(small.bytes());
        check(deferral.save({{loose.data(), small.regions()}}, work, loose.data(), err) && deferral.pending() == loose.data(), "bounced save issued");
        small.fill(6);
        check(deferral.finish(err) && loose == want, "bounced bytes are the state at the call");
    }
    {   // a save larger than the spare is made at once; with no spare at all too
        Device big;
        big.add(total + 4096);
        big.fill(3);
        const std::vector<uint8_t> want = big.read();
        std::vector<uint8_t> out(big.bytes());
        check(deferral.save({{out.data(), big.regions()}}, work, out.data(), err) && deferral.pending() == nullptr && out == want,
              "a save that does not fit the spare lands at once");
        CheckpointDeferral none;
        std::fill(out.begin(), out.end(), 0);
        check(none.save({{out.data(), big.regions()}}, work, out.data(), err) && none.pending() == nullptr && out == want,
              "without a spare a save lands at once");
    }
    {   // cards after the second pack after the peer. One device stands in for every card: the offsets, not the GPUs.
        Device main_d, peer_d, a_d, b_d;
        main_d.add(16);
        peer_d.add(8);
        a_d.add(4);
        b_d.add(32);
        main_d.fill(11);
        peer_d.fill(22);
        a_d.fill(33);
        b_d.fill(44);
        RunningState rs;
        rs.head = {1, 2, 3, 4};
        rs.regions = main_d.regions();
        rs.peer_regions = peer_d.regions();
        rs.peer_device = 0;
        RunningState::LaterCard a, b;
        a.regions = a_d.regions();
        a.device = 0;
        b.regions = b_d.regions();
        b.device = 0;
        rs.further.push_back(std::move(a));
        rs.further.push_back(std::move(b));
        std::vector<uint8_t> host(rs.bytes(), 0);
        std::copy(rs.head.begin(), rs.head.end(), host.begin());   // the engine stores the head; the copy writes after it
        check(running_copy_out(rs, host.data(), err), "copy out, cards after the second");
        auto at = [&](size_t off, const std::vector<uint8_t>& want, const char* what) {
            check(off + want.size() <= host.size() && std::equal(want.begin(), want.end(), host.begin() + (std::ptrdiff_t) off), what);
        };
        at(0, rs.head, "the head stays ahead of the cards");
        size_t off = rs.head.size();
        at(off, main_d.read(), "the main card follows the head");
        off += main_d.bytes();
        at(off, peer_d.read(), "the second card follows the main card");
        off += peer_d.bytes();
        at(off, a_d.read(), "the third card follows the second");
        off += a_d.bytes();
        at(off, b_d.read(), "the fourth card follows the third");
        check(off + b_d.bytes() == host.size(), "the cards fill the buffer");
        main_d.fill(90);
        peer_d.fill(91);
        a_d.fill(92);
        b_d.fill(93);
        check(running_copy_in(rs, host.data(), err), "copy in, cards after the second");
        cuda_check(cudaDeviceSynchronize());
        check(main_d.read() == std::vector<uint8_t>(host.begin() + (std::ptrdiff_t) rs.head.size(),
                                                    host.begin() + (std::ptrdiff_t) (rs.head.size() + main_d.bytes())),
              "copy in restores the main card");
        const size_t peer_at = rs.head.size() + main_d.bytes();
        check(peer_d.read() == std::vector<uint8_t>(host.begin() + (std::ptrdiff_t) peer_at,
                                                    host.begin() + (std::ptrdiff_t) (peer_at + peer_d.bytes())),
              "copy in restores the second card");
        const size_t a_at = peer_at + peer_d.bytes();
        check(a_d.read() == std::vector<uint8_t>(host.begin() + (std::ptrdiff_t) a_at,
                                                 host.begin() + (std::ptrdiff_t) (a_at + a_d.bytes())),
              "copy in restores the third card");
        const size_t b_at = a_at + a_d.bytes();
        check(b_d.read() == std::vector<uint8_t>(host.begin() + (std::ptrdiff_t) b_at, host.end()),
              "copy in restores the fourth card");
    }
    cudaStreamDestroy(work);
    std::printf("checkpoint_transfer_test: %d checks passed\n", checks);
    return 0;
}
