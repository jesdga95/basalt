// tests/core/region_copy_test.cpp - a running state's regions packed into one device buffer and back (regions_gather,
// regions_scatter) and a checkpoint restored through the deferral's spare (CheckpointDeferral::restore).
//
// Regions of odd sizes and alignments beside 16-byte ones, more than one launch takes: the packed bytes are the regions'
// back to back, and the scatter puts every byte back (the bytes between the regions untouched). A restore through the
// spare gives the regions a direct copy in gives. --bench: GB/s of the gather and the scatter over a model's ~290
// regions of a checkpoint (window rings and convolution rings).
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// One device arena the regions sit in at the given offsets (odd ones included), filled with a pattern.
struct Arena {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    std::vector<DeviceRegion> regions;
    explicit Arena(const std::vector<std::pair<size_t, size_t>>& at_size) {
        for (const auto& [at, n] : at_size) bytes = std::max(bytes, at + n);
        bytes += 64;
        cuda_check(cudaMalloc(&base, bytes));
        for (const auto& [at, n] : at_size) regions.push_back({base + at, n});
    }
    ~Arena() { cudaFree(base); }
    std::vector<uint8_t> get() const {
        std::vector<uint8_t> h(bytes);
        cuda_check(cudaMemcpy(h.data(), base, bytes, cudaMemcpyDeviceToHost));
        return h;
    }
    void put(const std::vector<uint8_t>& h) { cuda_check(cudaMemcpy(base, h.data(), bytes, cudaMemcpyHostToDevice)); }
};

std::vector<std::pair<size_t, size_t>> layout(std::mt19937& rng, int n) {
    std::vector<std::pair<size_t, size_t>> v;
    size_t at = 0;
    std::uniform_int_distribution<int> kind(0, 3), odd(1, 999), big(1, 64);
    for (int i = 0; i < n; ++i) {
        const int k = kind(rng);
        const size_t size = k == 0 ? (size_t) odd(rng) : k == 1 ? (size_t) big(rng) * 4096 : k == 2 ? (size_t) big(rng) * 16 + 4 : 16;
        at += k == 2 ? 3 : 0;   // some regions start off 16-byte alignment
        v.push_back({at, size});
        at += size + (size_t) odd(rng) % 32;
    }
    return v;
}

void test_round_trip(int n) {
    std::mt19937 rng(7 + n);
    const auto lay = layout(rng, n);
    Arena a(lay);
    std::vector<uint8_t> h(a.bytes);
    for (auto& b : h) b = (uint8_t) rng();
    a.put(h);
    size_t total = 0;
    for (const DeviceRegion& r : a.regions) total += r.bytes;
    uint8_t* packed = nullptr;
    cuda_check(cudaMalloc(&packed, total + 16));
    cuda_check(regions_gather(a.regions, packed, nullptr));
    cuda_check(cudaDeviceSynchronize());
    std::vector<uint8_t> p(total);
    cuda_check(cudaMemcpy(p.data(), packed, total, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> want;
    for (const auto& [at, sz] : lay) want.insert(want.end(), h.begin() + (long) at, h.begin() + (long) (at + sz));
    check(p == want, "the gather packs the regions back to back");
    // scatter into an arena of zeros: the regions' bytes come back, the bytes between them stay zero
    a.put(std::vector<uint8_t>(a.bytes, 0));
    cuda_check(regions_scatter(a.regions, packed, nullptr));
    cuda_check(cudaDeviceSynchronize());
    const std::vector<uint8_t> back = a.get();
    std::vector<uint8_t> expect(a.bytes, 0);
    for (const auto& [at, sz] : lay) std::copy(h.begin() + (long) at, h.begin() + (long) (at + sz), expect.begin() + (long) at);
    check(back == expect, "the scatter puts every region back, nothing between them");
    cudaFree(packed);
    std::printf("regions_gather / regions_scatter, %d regions: bitwise round trip\n", n);
}

void test_restore() {
    std::mt19937 rng(11);
    const auto lay = layout(rng, 300);
    Arena a(lay), b(lay);
    size_t total = 0;
    for (const DeviceRegion& r : a.regions) total += r.bytes;
    std::vector<uint8_t> state(total);
    for (auto& x : state) x = (uint8_t) rng();
    std::string err;
    CheckpointDeferral d;
    check(d.reserve(total, err), "the spare");
    check(d.restore({{state.data(), a.regions}}, nullptr, err), "a restore through the spare");
    check(checkpoint_copy_in({{state.data(), b.regions}}, nullptr, err), "a direct copy in");
    std::vector<uint8_t> ha = a.get(), hb = b.get();
    bool same = true;
    for (const auto& [at, sz] : lay) same = same && !std::memcmp(ha.data() + at, hb.data() + at, sz);
    check(same, "a restore through the spare = a direct copy in");
    std::printf("CheckpointDeferral::restore, 300 regions: = checkpoint_copy_in\n");
}

void test_copy_spans_sm() {
    std::mt19937 rng(42);
    // 1. Mixed aligned, tail-byte, unaligned, and multi-batch (>256) spans: exact parity + untouched guard bytes.
    for (int count : {1, 4, 16, 300}) {
        const auto lay = layout(rng, count);
        Arena src_a(lay), dst_a(lay);
        std::vector<uint8_t> h_src(src_a.bytes);
        for (auto& b : h_src) b = (uint8_t) rng();
        src_a.put(h_src);
        dst_a.put(std::vector<uint8_t>(dst_a.bytes, 0xA5));
        std::vector<SpanCopy> copies;
        copies.reserve((size_t) count);
        for (int i = 0; i < count; ++i)
            copies.push_back({dst_a.regions[(size_t) i].dev, src_a.regions[(size_t) i].dev, lay[(size_t) i].second});
        cuda_check(copy_spans_sm(copies.data(), count, nullptr));
        cuda_check(cudaDeviceSynchronize());
        const std::vector<uint8_t> got = dst_a.get();
        std::vector<uint8_t> expect(dst_a.bytes, 0xA5);
        for (const auto& [at, sz] : lay)
            std::copy(h_src.begin() + (long) at, h_src.begin() + (long) (at + sz), expect.begin() + (long) at);
        check(got == expect, "copy_spans_sm bitwise match and guard bytes untouched");
    }
    // 2. Real expert-sized span (8 MiB + odd tail) from host VMM (when supported) or mapped host -> device VRAM.
    const uint64_t sz = (8ull << 20) + 12;
    uint64_t mapped = 0;
    uint8_t* h_src = vmm::alloc_host(sz, mapped);
    const uint8_t* d_src = h_src;
    if (!h_src) {
        void* p = nullptr;
        void* dp = nullptr;
        cuda_check(cudaHostAlloc(&p, (size_t) sz, cudaHostAllocMapped | cudaHostAllocPortable));
        cuda_check(cudaHostGetDevicePointer(&dp, p, 0));
        h_src = static_cast<uint8_t*>(p);
        d_src = static_cast<const uint8_t*>(dp);
    }
    for (uint64_t i = 0; i < sz; ++i) h_src[i] = (uint8_t) ((i * 131u + 17u) & 0xffu);
    uint8_t* d_dst = nullptr;
    cuda_check(cudaMalloc(&d_dst, (size_t) sz));
    cuda_check(cudaMemset(d_dst, 0, (size_t) sz));
    SpanCopy one{d_dst, d_src, sz};
    cuda_check(copy_spans_sm(&one, 1, nullptr));
    cuda_check(cudaDeviceSynchronize());
    std::vector<uint8_t> h_got((size_t) sz);
    cuda_check(cudaMemcpy(h_got.data(), d_dst, (size_t) sz, cudaMemcpyDeviceToHost));
    check(std::memcmp(h_got.data(), h_src, (size_t) sz) == 0, "copy_spans_sm 8 MiB+tail host->device bitwise match");
    cudaFree(d_dst);
    if (mapped > 0) vmm::free_host(h_src, mapped);
    else cudaFreeHost(h_src);
    std::printf("copy_spans_sm: bitwise round trip (1/4/16/300 spans + 8 MiB host->device)\n");
}

void bench() {
    // a checkpoint of 48 visits: 36 window rings' keys and values (~1 MiB each at a short position) and 4 convolution
    // rings a visit (two of 76 KiB, two of 171 KiB)
    std::vector<std::pair<size_t, size_t>> lay;
    size_t at = 0;
    const auto add = [&](size_t n) {
        lay.push_back({at, n});
        at += (n + 255) / 256 * 256;
    };
    for (int v = 0; v < 48; ++v) {
        if (v % 4) {
            add(8 * 640 * 128);
            add(8 * 640 * 128);
        }
        add(19 * 1024 * 4);
        add(19 * 1024 * 4);
        add(19 * 2304 * 4);
        add(19 * 2304 * 4);
    }
    Arena a(lay);
    size_t total = 0;
    for (const DeviceRegion& r : a.regions) total += r.bytes;
    uint8_t* packed = nullptr;
    cuda_check(cudaMalloc(&packed, total));
    for (int pass = 0; pass < 2; ++pass) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) cuda_check(pass ? regions_scatter(a.regions, packed, nullptr) : regions_gather(a.regions, packed, nullptr));
        cuda_check(cudaDeviceSynchronize());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
        std::printf("bench %s: %zu regions, %.1f MiB, %.1f us, %.0f GB/s\n", pass ? "regions_scatter" : "regions_gather",
                    a.regions.size(), (double) total / 1048576.0, us, 2.0 * (double) total / (us * 1e3));
    }
    cudaFree(packed);
    // Single and 4x 8 MiB host VMM (or mapped host) -> device VRAM microbench: SM copy vs cudaMemcpyAsync.
    const uint64_t blob = 8ull << 20;
    const int kBatch = 4;
    uint64_t mapped = 0;
    uint8_t* h_buf = vmm::alloc_host(blob * kBatch, mapped);
    const uint8_t* d_src = h_buf;
    if (!h_buf) {
        void* p = nullptr;
        void* dp = nullptr;
        cuda_check(cudaHostAlloc(&p, (size_t) (blob * kBatch), cudaHostAllocMapped | cudaHostAllocPortable));
        cuda_check(cudaHostGetDevicePointer(&dp, p, 0));
        h_buf = static_cast<uint8_t*>(p);
        d_src = static_cast<const uint8_t*>(dp);
    }
    std::memset(h_buf, 0x5A, (size_t) (blob * kBatch));
    uint8_t* d_dst = nullptr;
    cuda_check(cudaMalloc(&d_dst, (size_t) (blob * kBatch)));
    for (int n : {1, kBatch}) {
        SpanCopy sp[kBatch];
        for (int i = 0; i < n; ++i) sp[i] = {d_dst + (size_t) i * blob, d_src + (size_t) i * blob, blob};
        for (int w = 0; w < 5; ++w) cuda_check(copy_spans_sm(sp, n, nullptr));
        cuda_check(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) cuda_check(copy_spans_sm(sp, n, nullptr));
        cuda_check(cudaDeviceSynchronize());
        const double us_sm = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50.0;
        for (int w = 0; w < 5; ++w)
            for (int i = 0; i < n; ++i)
                cuda_check(cudaMemcpyAsync(sp[i].dst, h_buf + (size_t) i * blob, (size_t) blob, cudaMemcpyHostToDevice, nullptr));
        cuda_check(cudaDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it)
            for (int i = 0; i < n; ++i)
                cuda_check(cudaMemcpyAsync(sp[i].dst, h_buf + (size_t) i * blob, (size_t) blob, cudaMemcpyHostToDevice, nullptr));
        cuda_check(cudaDeviceSynchronize());
        const double us_ce = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 50.0;
        const double mb = (double) (n * blob) / 1048576.0;
        std::printf("bench copy_spans_sm (%s, %dx8 MiB = %.0f MiB): SM %.1f us (%.1f GB/s) vs cudaMemcpyAsync %.1f us (%.1f GB/s)\n",
                    mapped > 0 ? "host VMM" : "mapped host", n, mb,
                    us_sm, (double) (n * blob) / (us_sm * 1e3), us_ce, (double) (n * blob) / (us_ce * 1e3));
    }
    cudaFree(d_dst);
    if (mapped > 0) vmm::free_host(h_buf, mapped);
    else cudaFreeHost(h_buf);
}
}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench();
        return 0;
    }
    test_round_trip(5);
    test_round_trip(290);
    test_round_trip(700);
    test_restore();
    test_copy_spans_sm();
    // Permute 3 matrices (including Mistral 5's 768x2048 shape) using a 2-slot scratch buffer to exercise batching.
    {
        constexpr int n_embd = 768;
        constexpr int n_ff = 2048;
        constexpr int count = 3;
        constexpr int n_groups = n_ff / 32;
        constexpr size_t down_bytes = (size_t) n_embd * n_groups * 17u;
        std::vector<uint8_t> h_src(count * down_bytes);
        for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (uint8_t) ((i * 73u + 19u) & 0xffu);
        std::vector<uint8_t> ref = h_src;
        for (int b = 0; b < count; ++b) {
            std::vector<uint8_t> orig(ref.begin() + (size_t) b * down_bytes, ref.begin() + (size_t) (b + 1) * down_bytes);
            uint8_t* dst = ref.data() + (size_t) b * down_bytes;
            const size_t group_bytes = (size_t) n_embd * 17u;
            const size_t col_stride = (size_t) (n_embd >> 1);
            const size_t row_bytes = (size_t) n_groups * 17u;
            for (int cg = 0; cg < n_groups; ++cg) {
                uint8_t* g_dst = dst + (size_t) cg * group_bytes;
                uint8_t* cols = g_dst + (size_t) n_embd;
                for (int r = 0; r < n_embd; ++r) g_dst[r] = orig[(size_t) r * row_bytes + (size_t) cg * 17u];
                for (int ch = 0; ch < n_embd / 64; ++ch) {
                    for (int k = 0; k < 32; ++k) {
                        const uint8_t* b_lo = orig.data() + (size_t) (ch * 64 + k) * row_bytes + (size_t) cg * 17u + 1u;
                        const uint8_t* b_hi = orig.data() + (size_t) (ch * 64 + 32 + k) * row_bytes + (size_t) cg * 17u + 1u;
                        for (int m = 0; m < 16; ++m) {
                            cols[(size_t) m * col_stride + (size_t) ch * 32u + (size_t) k] =
                                (uint8_t) ((b_lo[m] & 0x0Fu) | ((b_hi[m] & 0x0Fu) << 4));
                            cols[(size_t) (m + 16) * col_stride + (size_t) ch * 32u + (size_t) k] =
                                (uint8_t) (((b_lo[m] >> 4) & 0x0Fu) | (b_hi[m] & 0xF0u));
                        }
                    }
                }
            }
        }
        uint8_t* d_buf = nullptr;
        uint8_t* d_scr = nullptr;
        cuda_check(cudaMalloc(&d_buf, count * down_bytes));
        cuda_check(cudaMalloc(&d_scr, 2 * down_bytes));
        cuda_check(cudaMemcpy(d_buf, h_src.data(), count * down_bytes, cudaMemcpyHostToDevice));
        uint8_t* ptrs[count] = {d_buf, d_buf + down_bytes, d_buf + 2 * down_bytes};
        cuda_check(permute_mxfp4_down_colmajor_batch(ptrs, count, n_embd, n_ff, d_scr, 2 * down_bytes, nullptr));
        cuda_check(cudaDeviceSynchronize());
        std::vector<uint8_t> got(count * down_bytes);
        cuda_check(cudaMemcpy(got.data(), d_buf, count * down_bytes, cudaMemcpyDeviceToHost));
        check(got == ref, "gpu mxfp4 down colmajor permute mismatch");
        cudaFree(d_scr);
        cudaFree(d_buf);
    }
    std::printf("region_copy_test: %d checks passed\n", checks);
    return 0;
}
