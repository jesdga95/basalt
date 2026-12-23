// tests/core/loader_test_device.cpp - the loader cases that need a CUDA device or force the pinned-memory fallback.
#include "loader_test_fixture.hpp"

#include "basalt/core/loader.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/log_text.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;

namespace loader_test {

void device(const TestFile& f) {
    if (!has_device()) {
        std::printf("loader_test: no CUDA device, the device cases are not run\n");
        return;
    }
    {   // the device cases stage through device buffers; on a card another process fills, they skip instead of failing
        void* probe = nullptr;
        if (cudaMalloc(&probe, 256u << 20) == cudaSuccess) {
            cudaFree(probe);
        } else if (cudaGetLastError() == cudaErrorMemoryAllocation) {
            std::printf("loader_test: not enough device memory, the device cases are not run\n");
            (void) cudaGetLastError();
            return;
        }
    }
    {   // a valid device then the first invalid ordinal, starting on another card when available
        int count = 0, original = 0;
        void* d = nullptr;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0 || cudaGetDevice(&original) != cudaSuccess ||
            cudaMalloc(&d, 1) != cudaSuccess) {
            check(false, "invalid device: setup");
            return;
        }
        LoadPlan plan;
        LoadItem it;
        it.from = f.bytes.data();
        it.bytes = 1;
        it.dev = d;
        it.device = original;
        plan.add(it);
        it.device = count;
        plan.add(it);
        const int caller = (original + 1) % count;
        check(cudaSetDevice(caller) == cudaSuccess, "invalid device: select caller");
        Loader loader(1);
        std::string err;
        check(!loader.run(plan, err), "invalid device: load fails");
        (void) cudaGetLastError();
        check(err.find("cudaSetDevice") != std::string::npos && err.find("device " + std::to_string(count)) != std::string::npos &&
                  err.find(cudaGetErrorString(cudaErrorInvalidDevice)) != std::string::npos,
              "invalid device: the error names the call, the device and the CUDA reason");
        int after = -1;
        check(cudaGetDevice(&after) == cudaSuccess && after == caller, "invalid device: caller's device restored");
        (void) cudaSetDevice(original);
        cudaFree(d);
    }
    {   // more pieces than workers: the staging slots are reused and each copy is waited for before its slot is read into
        for (int threads : {1, 2}) {
            constexpr uint64_t kItems = 24, kLen = (5u << 20) + 123;
            void* d = nullptr;
            if (cudaMalloc(&d, kItems * kLen) != cudaSuccess) {
                check(false, "slot reuse device buffer");
                return;
            }
            LoadPlan plan;
            const int file = plan.file(f.path);
            for (uint64_t i = 0; i < kItems; ++i) {
                LoadItem it;
                it.file = file;
                it.off = 999 + i * 1000;
                it.bytes = kLen;
                it.dev = (uint8_t*) d + i * kLen;
                plan.add(it);
            }
            LoadItem big;   // one item of several pieces for the single worker
            big.file = file;
            big.off = 4096;
            big.bytes = 33u << 20;
            void* bigd = nullptr;
            if (cudaMalloc(&bigd, big.bytes) != cudaSuccess) {
                check(false, "slot reuse long item buffer");
                cudaFree(d);
                return;
            }
            big.dev = bigd;
            plan.add(big);
            Loader loader(threads);
            std::string err;
            check(loader.run(plan, err), "slot reuse run");
            std::vector<uint8_t> back(kLen), bigback(big.bytes);
            bool ok = true;
            for (uint64_t i = 0; i < kItems && ok; ++i) {
                ok = cudaMemcpy(back.data(), (uint8_t*) d + i * kLen, kLen, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     std::memcmp(back.data(), f.bytes.data() + 999 + i * 1000, kLen) == 0;
            }
            check(ok, "slot reuse bytes");
            check(cudaMemcpy(bigback.data(), bigd, big.bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      std::memcmp(bigback.data(), f.bytes.data() + 4096, big.bytes) == 0,
                  "slot reuse bytes of a long item");
            cudaFree(d);
            cudaFree(bigd);
        }
    }
    {   // blobs whose sizes and offsets are not multiples of the block size, into slots of one arena, with staging
        // that sits beside an odd-sized pinned allocation
        void* odd = nullptr;
        constexpr uint64_t kBlob = 1382401, kSlot = (kBlob + 255) / 256 * 256, kCount = 6, kBase = (2u << 20) + 777;
        void* arena = nullptr;
        if (cudaHostAlloc(&odd, 1000, cudaHostAllocPortable) != cudaSuccess ||
            cudaMalloc(&arena, kSlot * kCount) != cudaSuccess) {
            check(false, "unaligned blob buffers");
            cudaFreeHost(odd);
            return;
        }
        LoadPlan plan;
        const int file = plan.file(f.path);
        const uint64_t order[kCount] = {3, 1, 4, 0, 5, 2};
        for (uint64_t i = 0; i < kCount; ++i) {
            LoadItem it;
            it.file = file;
            it.off = kBase + order[i] * kBlob;
            it.bytes = kBlob;
            it.dev = (uint8_t*) arena + i * kSlot;
            plan.add(it);
        }
        // The host run covers the same blobs in file order, unlike the device slots.
        // A second destination for one blob and a partially covered range need their own reads.
        std::vector<uint8_t> mirror(kCount * kBlob), duplicate(kBlob), partial(kBlob + 1);
        auto host = [&](uint64_t off, std::vector<uint8_t>& dst) {
            LoadItem it;
            it.file = file;
            it.off = off;
            it.bytes = dst.size();
            it.host = dst.data();
            plan.add(it);
        };
        host(kBase, mirror);
        host(kBase, duplicate);
        host(kBase + (kCount - 1) * kBlob, partial);
        plan.after_reads([&](std::string&) {
            check(std::memcmp(mirror.data(), f.bytes.data() + kBase, mirror.size()) == 0, "host mirror before steps");
            check(std::memcmp(duplicate.data(), f.bytes.data() + kBase, duplicate.size()) == 0, "second host copy");
            check(std::memcmp(partial.data(), f.bytes.data() + kBase + (kCount - 1) * kBlob, partial.size()) == 0,
                  "partial host range");
            return true;
        });
        Loader loader(3);
        std::string err;
        check(loader.run(plan, err), "unaligned blob run");
        std::vector<uint8_t> back(kBlob);
        bool ok = true;
        for (uint64_t i = 0; i < kCount && ok; ++i)
            ok = cudaMemcpy(back.data(), (uint8_t*) arena + i * kSlot, kBlob, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::memcmp(back.data(), f.bytes.data() + kBase + order[i] * kBlob, kBlob) == 0;
        check(ok, "unaligned blob bytes");
        cudaFree(arena);
        cudaFreeHost(odd);
    }
    struct R { uint64_t off, len; };
    const R ranges[] = {{0, 4096}, {1, 5}, {12345, 3 << 20}, {777, (17 << 20) + 13}, {(5u << 20) + 3, 35u << 20},
                        {f.bytes.size() - 100, 100}};
    for (const R& r : ranges) {
        void* d = nullptr;
        if (cudaMalloc(&d, r.len) != cudaSuccess) {
            check(false, "device range buffer");
            return;
        }
        LoadPlan plan;
        LoadItem it;
        it.file = plan.file(f.path);
        it.off = r.off;
        it.bytes = r.len;
        it.dev = d;
        plan.add(it);
        Loader loader;
        std::string err;
        std::vector<uint8_t> back(r.len);
        check(loader.run(plan, err), "device range run");
        check(cudaMemcpy(back.data(), d, r.len, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  std::memcmp(back.data(), f.bytes.data() + r.off, r.len) == 0,
              "device range bytes");
        cudaFree(d);
    }
    {   // a host source to the device, and a converted range
        std::vector<uint8_t> src(1 << 20);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 31);
        void* d = nullptr;
        void* w = nullptr;
        if (cudaMalloc(&d, src.size()) != cudaSuccess || cudaMalloc(&w, 8 << 20) != cudaSuccess) {
            check(false, "host source buffers");
            cudaFree(d);
            return;
        }
        LoadPlan plan;
        LoadItem a;
        a.from = src.data();
        a.bytes = src.size();
        a.dev = d;
        a.count = 0;
        plan.add(a);
        LoadItem b;
        b.file = plan.file(f.path);
        b.off = 8192;
        b.bytes = 4 << 20;
        b.dev = w;
        b.conv = Conv::WidenF16;
        plan.add(b);
        Loader loader;
        std::string err;
        check(loader.run(plan, err), "host source and conversion run");
        std::vector<uint8_t> back(src.size()), wide(8 << 20);
        cudaMemcpy(back.data(), d, back.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(wide.data(), w, wide.size(), cudaMemcpyDeviceToHost);
        check(back == src, "host source bytes");
        bool ok = true;
        for (uint64_t i = 0; i < (4u << 20) / 2 && ok; ++i) {
            uint16_t h;
            std::memcpy(&h, f.bytes.data() + 8192 + i * 2, 2);
            const float v = basalt::kernels::f32_from_f16(h);
            ok = std::memcmp(wide.data() + i * 4, &v, 4) == 0;
        }
        check(ok, "device widened elements");
        cudaFree(d);
        cudaFree(w);
    }
    {   // a device read copied back to host memory and to a second allocation, in the same plan
        constexpr uint64_t kLen = (9u << 20) + 5;
        void* d = nullptr;
        void* d2 = nullptr;
        uint8_t* h = nullptr;
        if (cudaMalloc(&d, kLen) != cudaSuccess || cudaMalloc(&d2, kLen) != cudaSuccess ||
            cudaHostAlloc((void**) &h, kLen, cudaHostAllocPortable) != cudaSuccess) {
            check(false, "device copies buffers");
            cudaFree(d);
            cudaFree(d2);
            cudaFreeHost(h);
            return;
        }
        LoadPlan plan;
        LoadItem back;
        back.from = (const uint8_t*) d;
        back.from_device = 0;
        back.bytes = kLen;
        back.host = h;
        back.count = 0;
        plan.add(back);
        LoadItem twin = back;
        twin.host = nullptr;
        twin.dev = d2;
        twin.device = 0;
        plan.add(twin);
        LoadItem read;
        read.file = plan.file(f.path);
        read.off = 4097;
        read.bytes = kLen;
        read.dev = d;
        plan.add(read);
        Loader loader;
        std::string err;
        check(loader.run(plan, err), "device copies run");
        std::vector<uint8_t> twin_back(kLen);
        cudaMemcpy(twin_back.data(), d2, kLen, cudaMemcpyDeviceToHost);
        check(std::memcmp(h, f.bytes.data() + 4097, kLen) == 0, "a device read copied to host memory");
        check(std::memcmp(twin_back.data(), f.bytes.data() + 4097, kLen) == 0, "a device read copied to another allocation");
        cudaFree(d);
        cudaFree(d2);
        cudaFreeHost(h);
    }
}

// A start's pass reads the card's share first though the plan queued its RAM item first: one worker, so the order is the
// order the bytes land in, read back from the bar's lines (`into cuda0`, `weights`, `into ram`).  Last: it announces a
// start's total, which every later placement would count against.
void cards_first(const TestFile& f) {
    if (!has_device()) return;
    constexpr uint64_t kLen = 16u << 20;   // one staging piece each: every placement is a line of the bar
    void* d = nullptr;
    uint8_t* h = (uint8_t*) basalt::platform::alloc_aligned(kLen, 4096);
    if (cudaMalloc(&d, kLen) != cudaSuccess || h == nullptr) {
        check(false, "cards first: buffers");
        cudaFree(d);
        basalt::platform::free_aligned(h);
        return;
    }
    LoadPlan plan;
    const int file = plan.file(f.path);
    LoadItem ram;
    ram.file = file;
    ram.off = 8192;
    ram.bytes = kLen;
    ram.host = h;
    plan.add(ram);
    LoadItem card = ram;
    card.off = 4096 * 3 + 5;
    card.host = nullptr;
    card.dev = d;
    plan.add(card);
    const std::string path = (std::filesystem::current_path() / "loader_test_bar.txt").string();
    std::fflush(stderr);
    check(std::freopen(path.c_str(), "w", stderr) != nullptr, "cards first: capture the bar");
    Loader loader(1);
    std::string err;
    const bool ok = place_start(loader, plan, err);
    std::fflush(stderr);
    const std::string after = path + ".after";   // let go of the file before reading it (Windows)
    check(std::freopen(after.c_str(), "w", stderr) != nullptr, "cards first: release the bar");
    check(ok, "cards first: run");
    std::vector<uint8_t> back(kLen);
    check(cudaMemcpy(back.data(), d, kLen, cudaMemcpyDeviceToHost) == cudaSuccess &&
              std::memcmp(back.data(), f.bytes.data() + card.off, kLen) == 0 && std::memcmp(h, f.bytes.data() + ram.off, kLen) == 0,
          "cards first: bytes");
    std::ifstream in(path);
    std::vector<std::string> seq;   // "cuda0", "ram" and the weights counts, in order
    std::vector<std::string> shares;   // the share lines, as printed
    for (std::string l; std::getline(in, l);) {
        unsigned long long a = 0, b = 0;
        char into[32] = {};
        if (l.rfind("basalt load: share ", 0) == 0) shares.push_back(l.substr(19));
        else if (l == "basalt load: stages cuda0, ram") seq.push_back("stages");
        else if (std::sscanf(l.c_str(), "basalt load: into %31s", into) == 1) seq.push_back(into);
        else if (std::sscanf(l.c_str(), "basalt load: weights %llu %llu", &a, &b) == 2) seq.push_back(std::to_string(a));
    }
    in.close();
    const std::vector<std::string> want = {"0", "stages", "cuda0", std::to_string(kLen), "ram", std::to_string(2 * kLen)};
    check(seq == want, "cards first: the card's bytes land first, then the bar reads ram");
    const std::string k = std::to_string(kLen);
    check(shares == std::vector<std::string>{"cuda0 0 " + k, "ram 0 " + k, "cuda0 " + k + " " + k, "ram " + k + " " + k},
          "cards first: each share announced at 0, then once at its own total");
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(after, ec);
    cudaFree(d);
    basalt::platform::free_aligned(h);
}

// Forced pinned-memory failure exercises both fallback paths end to end:
// (1) Loader::staging falls back from pinned to aligned pageable staging, logs one warning, remembers the failure until
//     release_staging(), and delivers exact bytes (including a conversion item);
// (2) alloc_mapped_or_vram falls back to VRAM on the current device with a warning and loads cleanly via the Loader.
void pinned_fallback(const TestFile& f) {
    auto always_fail_pin = [](void**, size_t, unsigned int) { return cudaErrorMemoryAllocation; };
    {   // host-only double failure: pin fails and VRAM allocator returns null
        LoadItem it;
        it.bytes = 2u << 20;
        MappedTable out;
        std::string err;
        const bool ok = alloc_mapped_or_vram(
            it.bytes, it, "basalt test", "the token embedding", [](uint64_t) -> void* { return nullptr; }, out, err,
            always_fail_pin);
        check(!ok && !err.empty() && out.host == nullptr && out.dev == nullptr && !out.in_vram(),
              "mapped fallback: both pin and VRAM failure reports an error");
    }
    if (!has_device()) return;

    int cur_dev = 0;
    (void) cudaGetDevice(&cur_dev);
    std::string err;

    constexpr uint64_t kRawLen = (5u << 20) + 123, kConvIn = 2u << 20, kConvOut = 4u << 20, kBigLen = (9u << 20) + 77;
    void *d_raw = nullptr, *d_conv = nullptr, *d_big = nullptr;
    if (cudaMalloc(&d_raw, kRawLen) != cudaSuccess || cudaMalloc(&d_conv, kConvOut) != cudaSuccess ||
        cudaMalloc(&d_big, kBigLen) != cudaSuccess) {
        check(false, "pinned fallback: device buffers");
        cudaFree(d_raw);
        cudaFree(d_conv);
        cudaFree(d_big);
        return;
    }

    const std::string path = (std::filesystem::current_path() / "loader_test_fallback.txt").string();
    const std::string after = (std::filesystem::current_path() / "loader_test_bar.txt.after").string();
    std::fflush(stderr);
    check(std::freopen(path.c_str(), "w", stderr) != nullptr, "pinned fallback: capture warnings");

    {   // Loader pageable staging fallback, sticky until release_staging(), then recovers to pinned
        LoadPlan plan1;
        const int file1 = plan1.file(f.path);
        LoadItem raw;
        raw.file = file1;
        raw.off = 4099;
        raw.bytes = kRawLen;
        raw.dev = d_raw;
        raw.device = cur_dev;
        plan1.add(raw);
        LoadItem conv;
        conv.file = file1;
        conv.off = 8192;
        conv.bytes = kConvIn;
        conv.dev = d_conv;
        conv.device = cur_dev;
        conv.conv = Conv::WidenF16;
        plan1.add(conv);

        LoadPlan plan2;
        LoadItem big;
        big.file = plan2.file(f.path);
        big.off = 12345;
        big.bytes = kBigLen;
        big.dev = d_big;
        big.device = cur_dev;
        plan2.add(big);

        Loader loader(2);
        loader.set_fail_pinned_staging(true);
        check(loader.run(plan1, err) && !loader.staging_pinned(),
              "pinned fallback: first run completes via pageable staging");
        std::vector<uint8_t> raw_back(kRawLen), conv_back(kConvOut), big_back(kBigLen);
        check(cudaMemcpy(raw_back.data(), d_raw, kRawLen, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  std::memcmp(raw_back.data(), f.bytes.data() + raw.off, kRawLen) == 0,
              "pinned fallback: raw copy bytes match");
        bool conv_ok = cudaMemcpy(conv_back.data(), d_conv, kConvOut, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (uint64_t i = 0; i < kConvIn / 2 && conv_ok; ++i) {
            uint16_t h;
            std::memcpy(&h, f.bytes.data() + conv.off + i * 2, 2);
            const float v = basalt::kernels::f32_from_f16(h);
            conv_ok = std::memcmp(conv_back.data() + i * 4, &v, 4) == 0;
        }
        check(conv_ok, "pinned fallback: widened conversion bytes match");

        // Re-enable pinning before plan2: pinned_unavailable must stay sticky (no re-probe or second warning)
        // until release_staging() resets it.
        loader.set_fail_pinned_staging(false);
        check(loader.run(plan2, err) && !loader.staging_pinned(),
              "pinned fallback: later run stays pageable until release_staging");
        check(cudaMemcpy(big_back.data(), d_big, kBigLen, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  std::memcmp(big_back.data(), f.bytes.data() + big.off, kBigLen) == 0,
              "pinned fallback: second run bytes match");

        // release_staging() clears pinned_unavailable so a later run returns to pinned staging
        loader.release_staging();
        check(!loader.staging_pinned(), "pinned fallback: release_staging clears live staging");
        check(loader.run(plan1, err) && loader.staging_pinned(),
              "pinned fallback: returns to pinned staging after release_staging");
        cudaFree(d_raw);
        cudaFree(d_conv);
        cudaFree(d_big);
    }

    {   // Shared embedding helper: VRAM fallback stacked with pageable Loader staging, plus normal pinned path
        constexpr uint64_t kEmbdBytes = 2u << 20;
        constexpr uint64_t kOff = 16384 + 3;
        LoadPlan vram_plan;
        LoadItem it;
        it.file = vram_plan.file(f.path);
        it.off = kOff;
        it.bytes = kEmbdBytes;
        MappedTable embd;
        auto alloc_vram = [](uint64_t b) -> void* {
            void* p = nullptr;
            return cudaMalloc(&p, b) == cudaSuccess ? p : nullptr;
        };
        check(alloc_mapped_or_vram(kEmbdBytes, it, "basalt test", "the token embedding", alloc_vram, embd, err,
                                   always_fail_pin),
              "mapped fallback: VRAM fallback succeeds");
        check(embd.in_vram() && embd.host == nullptr && embd.dev != nullptr && embd.device == cur_dev &&
                  it.dev == embd.dev && it.device == cur_dev && it.host == nullptr,
              "mapped fallback: populates device destination on current card");
        if (embd.dev != nullptr) {
            vram_plan.add(it);
            Loader loader(1);
            loader.set_fail_pinned_staging(true);
            check(loader.run(vram_plan, err) && !loader.staging_pinned(),
                  "mapped fallback: VRAM embedding loads cleanly through pageable staging");
            std::vector<uint8_t> back(kEmbdBytes);
            check(cudaMemcpy(back.data(), embd.dev, kEmbdBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      std::memcmp(back.data(), f.bytes.data() + kOff, kEmbdBytes) == 0,
                  "mapped fallback: VRAM embedding bytes match");
            cudaFree(embd.dev);
        }

        // Normal pinned path
        LoadPlan pin_plan;
        LoadItem pit;
        pit.file = pin_plan.file(f.path);
        pit.off = kOff;
        pit.bytes = kEmbdBytes;
        MappedTable pinned_embd;
        check(alloc_mapped_or_vram(kEmbdBytes, pit, "basalt test", "the token embedding", alloc_vram, pinned_embd, err),
              "mapped fallback: normal pinned path succeeds");
        check(!pinned_embd.in_vram() && pinned_embd.host != nullptr && pinned_embd.dev != nullptr &&
                  pit.host == static_cast<uint8_t*>(pinned_embd.host) && pit.dev == nullptr,
              "mapped fallback: normal pinned path sets host destination");
        if (pinned_embd.host != nullptr) {
            pin_plan.add(pit);
            Loader pin_loader(1);
            check(pin_loader.run(pin_plan, err) &&
                      std::memcmp(pinned_embd.host, f.bytes.data() + kOff, kEmbdBytes) == 0,
                  "mapped fallback: normal pinned embedding bytes match");
            cudaFreeHost(pinned_embd.host);
        } else if (pinned_embd.dev != nullptr) {
            cudaFree(pinned_embd.dev);
        }
    }

    {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess) {
            check(false, "split fallback: query device count");
            (void) cudaGetLastError();
        } else if (devices < 2) {
            std::printf("loader_test: split fallback skipped (fewer than two CUDA devices)\n");
        } else {
            const int second = cur_dev == 0 ? 1 : 0;
            constexpr uint64_t kBytes = 2u << 20, kOff = 16384 + 3;
            LoadPlan plan;
            LoadItem main;
            main.file = plan.file(f.path);
            main.off = kOff;
            main.bytes = kBytes;
            MappedTable first;
            std::string split_err;
            auto alloc_vram = [](uint64_t bytes) -> void* {
                void* p = nullptr;
                return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr;
            };
            const bool needs_vram = pin_mapped_table(kBytes, "the token embedding", first, split_err, always_fail_pin) &&
                                    !first.host && !first.dev;
            check(needs_vram, "split fallback: planning knows it needs VRAM before placement");
            const bool ready = needs_vram && place_mapped_table(kBytes, main, "basalt split test", "the token embedding",
                                                                alloc_vram, first, split_err);
            check(ready && first.in_vram(), "split fallback: places embedding in first card VRAM");

            void* other = nullptr;
            bool second_ready = false;
            if (ready && first.dev != nullptr) {
                const bool selected = cudaSetDevice(second) == cudaSuccess;
                check(selected, "split fallback: select second card");
                if (selected) {
                    second_ready = cudaMalloc(&other, kBytes) == cudaSuccess;
                    check(second_ready, "split fallback: allocate embedding on second card");
                }
                check(cudaSetDevice(cur_dev) == cudaSuccess, "split fallback: restore caller card after allocation");
            }

            bool verified = false;
            if (ready && first.in_vram() && first.dev != nullptr && second_ready) {
                plan.add(main);
                LoadItem copy = main;
                copy.from = static_cast<const uint8_t*>(first.dev);
                copy.from_device = cur_dev;
                copy.dev = other;
                copy.device = second;
                copy.count = 0;
                plan.add(copy);
                const bool counted_once = plan.counted() == kBytes;
                check(counted_once, "split fallback: one file read counts both device copies once");

                Loader loader(2);
                const bool loaded = loader.run(plan, split_err);
                check(loaded, "split fallback: loader copies to second card");
                std::vector<uint8_t> back(kBytes);
                const bool first_bytes = loaded &&
                    cudaMemcpy(back.data(), first.dev, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    std::memcmp(back.data(), f.bytes.data() + kOff, kBytes) == 0;
                check(first_bytes, "split fallback: first card retains exact BF16 bytes");
                const bool selected = cudaSetDevice(second) == cudaSuccess;
                check(selected, "split fallback: select second card for verification");
                const bool second_bytes = selected && loaded &&
                    cudaMemcpy(back.data(), other, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    std::memcmp(back.data(), f.bytes.data() + kOff, kBytes) == 0;
                check(second_bytes, "split fallback: second card has exact BF16 bytes");
                const bool restored = cudaSetDevice(cur_dev) == cudaSuccess;
                check(restored, "split fallback: restore caller card after verification");
                verified = counted_once && loaded && first_bytes && second_bytes && restored;
            }
            if (other) {
                (void) cudaSetDevice(second);
                (void) cudaFree(other);
            }
            (void) cudaSetDevice(cur_dev);
            if (first.dev) (void) cudaFree(first.dev);
            if (verified) std::printf("loader_test: two-device split fallback verified\n");
        }
    }

    std::fflush(stderr);
    check(std::freopen(after.c_str(), "w", stderr) != nullptr, "pinned fallback: release warning file");
    std::ifstream in(path);
    int loader_warns = 0, embd_warns = 0;
    for (std::string line; std::getline(in, line);) {
        basalt::log::Parsed p;
        if (!basalt::log::parse(line, p) || p.level != basalt::log::Level::warning) continue;
        if (p.tag == "basalt loader" && p.text.find("cannot pin ") != std::string::npos &&
            p.text.find("falling back to pageable staging") != std::string::npos)
            ++loader_warns;
        if (p.tag == "basalt test" && p.text.find("cannot pin 2 MiB for the token embedding, kept in VRAM instead") != std::string::npos)
            ++embd_warns;
    }
    in.close();
    check(loader_warns == 2, "pinned fallback: loader warned once per fallback loader (no repeat on second run)");
    check(embd_warns == 1, "pinned fallback: mapped helper logged one VRAM fallback warning");
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void preallocated_staging(const TestFile& f) {
    const bool gpu = has_device();
    constexpr size_t kBytes = 1u << 20;
    constexpr uint64_t kOff = 8192;
    std::string err;

    // Pre-allocated pinned raw staging serves subsequent Conv::Copy loads without re-allocating.
    {
        Loader loader(2);
        check(loader.preallocate_staging(err), "preallocated staging: initial alloc");
        if (gpu) check(loader.staging_pinned(), "preallocated staging: buffers are pinned");
        loader.set_fail_pinned_staging(true);
        LoadPlan plan;
        const int file = plan.file(f.path);
        std::vector<uint8_t> host(kBytes, 0);
        LoadItem hi;
        hi.file = file;
        hi.off = kOff;
        hi.bytes = kBytes;
        hi.host = host.data();
        plan.add(hi);
        void* dev = nullptr;
        if (gpu) {
            check(cudaMalloc(&dev, kBytes) == cudaSuccess, "preallocated staging: cudaMalloc");
            LoadItem di;
            di.file = file;
            di.off = kOff + kBytes;
            di.bytes = kBytes;
            di.dev = dev;
            plan.add(di);
        }
        check(loader.run(plan, err), "preallocated staging: run after pin exhaustion");
        if (gpu) check(loader.staging_pinned(), "preallocated staging: remains pinned");
        check(std::memcmp(host.data(), f.bytes.data() + kOff, kBytes) == 0, "preallocated staging: host bytes match");
        if (dev != nullptr) {
            std::vector<uint8_t> back(kBytes, 0);
            check(cudaMemcpy(back.data(), dev, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      std::memcmp(back.data(), f.bytes.data() + kOff + kBytes, kBytes) == 0,
                  "preallocated staging: device bytes match");
            cudaFree(dev);
        }
    }

    // Growing conversion output buffers preserves pre-allocated pinned raw staging.
    {
        Loader loader(2);
        check(loader.preallocate_staging(err), "preallocated staging: alloc before conversion");
        LoadPlan plan;
        const int file = plan.file(f.path);
        const size_t n_elems = kBytes / 4;
        std::vector<uint8_t> out(n_elems * 2, 0);
        void* dev_out = nullptr;
        LoadItem it;
        it.file = file;
        it.off = kOff;
        it.bytes = kBytes;
        it.conv = Conv::Bf16High;
        if (gpu) {
            check(cudaMalloc(&dev_out, out.size()) == cudaSuccess, "preallocated staging: conv cudaMalloc");
            it.dev = dev_out;
        } else {
            it.host = out.data();
        }
        plan.add(it);
        check(loader.run(plan, err), "preallocated staging: conversion run");
        if (gpu) {
            check(loader.staging_pinned(), "preallocated staging: stays pinned across out_cap growth");
            check(cudaMemcpy(out.data(), dev_out, out.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "preallocated staging: conv readback");
            cudaFree(dev_out);
        }
        bool match = true;
        for (size_t i = 0; i < n_elems; ++i) {
            if (std::memcmp(out.data() + i * 2, f.bytes.data() + kOff + i * 4 + 2, 2) != 0) {
                match = false;
                break;
            }
        }
        check(match, "preallocated staging: Bf16High bytes match");
    }
}
}  // namespace loader_test
