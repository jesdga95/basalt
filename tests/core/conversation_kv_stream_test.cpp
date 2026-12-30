// tests/core/conversation_kv_stream_test.cpp - the shared streamed K/V restore driver (conversation_kv_stream.hpp):
// geometry validated before the first write, page-misaligned piece delivery, strided destinations, a destination on
// each of two devices, injected mid-delivery failure, and the sink bounds that must reject a rogue store.
#include "basalt/core/conversation_kv_stream.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace basalt::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

// A read over in-memory parts delivering each in `chunk`-sized pieces (an odd chunk puts delivery offsets
// mid-page); `fail_after` injects a failure after that many delivered pieces.
class FakeKvRead final : public ConversationKvRead {
public:
    std::vector<std::array<std::vector<uint8_t>, 5>> data;
    uint64_t chunk = 37;
    long long fail_after = -1;
    bool throw_on_failure = false;
    long long pieces = 0;
    size_t layers() const override { return data.size(); }
    uint64_t bytes(size_t l, int p) const override { return data[l][p].size(); }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        for (size_t l = 0; l < data.size(); ++l)
            for (int p = 0; p < 5; ++p)
                for (uint64_t at = 0; at < data[l][p].size(); at += chunk) {
                    if (fail_after >= 0 && pieces >= fail_after) {
                        if (throw_on_failure) throw std::runtime_error("injected read exception");
                        error = "injected read failure";
                        return false;
                    }
                    const uint64_t n = std::min<uint64_t>(chunk, data[l][p].size() - at);
                    if (!sink(l, p, at, data[l][p].data() + at, n)) return false;
                    ++pieces;
                }
        return true;
    }
};

std::vector<uint8_t> pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>((i * 31 + seed * 7 + 11) & 0xff);
    return v;
}

std::vector<uint8_t> read_back(void* dev, size_t n) {
    std::vector<uint8_t> h(n);
    cuda_check(cudaMemcpy(h.data(), dev, n, cudaMemcpyDefault));
    return h;
}

ConversationKvPart part_of(void* dst, size_t bytes, int device = 0, uint64_t page = 0, uint64_t stride = 0) {
    return ConversationKvPart{dst, bytes, page, stride, device};
}

void test_contiguous() {
    FakeKvRead kv;
    kv.data = {{{pattern(1000, 1), pattern(640, 2), {}, {}, pattern(120, 3)}},
               {{pattern(512, 4), {}, {}, {}, {}}}};
    std::vector<void*> dst(4, nullptr);
    // sizes: layer0 parts 0,1,4 -> 1000,640,120; layer1 part 0 -> 512
    cuda_check(cudaMalloc(&dst[0], 1000));
    cuda_check(cudaMalloc(&dst[1], 640));
    cuda_check(cudaMalloc(&dst[2], 120));
    cuda_check(cudaMalloc(&dst[3], 512));
    std::vector<ConversationKvLayer> layers(2);
    layers[0].parts = {part_of(dst[0], 1000), part_of(dst[1], 640), part_of(nullptr, 0),
                       part_of(nullptr, 0), part_of(dst[2], 120)};
    layers[1].parts = {part_of(dst[3], 512), part_of(nullptr, 0), part_of(nullptr, 0),
                       part_of(nullptr, 0), part_of(nullptr, 0)};
    std::string error;
    check(conversation_kv_stream_restore(kv, layers, error), "contiguous restore succeeds");
    check(kv.pieces > 2, "delivery was piece-wise");
    check(read_back(dst[0], 1000) == kv.data[0][0], "k bytes landed");
    check(read_back(dst[1], 640) == kv.data[0][1], "v bytes landed");
    check(read_back(dst[2], 120) == kv.data[0][4], "pooled bytes landed");
    check(read_back(dst[3], 512) == kv.data[1][0], "second layer k landed");
    for (void* d : dst) if (d) cuda_check(cudaFree(d));
}

// One part of 8-byte pages delivered to a destination keeping them 16 bytes apart; the gaps keep their fill.
void test_strided() {
    const uint64_t page = 8, stride = 16, bytes = 64;
    FakeKvRead kv;
    kv.data = {{{pattern(bytes, 5), {}, {}, {}, {}}}};
    kv.chunk = 12;  // misaligned against the 8-byte page on purpose
    void* dst = nullptr;
    cuda_check(cudaMalloc(&dst, bytes / page * stride));
    std::vector<uint8_t> fill(bytes / page * stride, 0xA5);
    cuda_check(cudaMemcpy(dst, fill.data(), fill.size(), cudaMemcpyDefault));
    std::vector<ConversationKvLayer> layers(1);
    layers[0].parts = {part_of(dst, bytes, 0, page, stride), part_of(nullptr, 0), part_of(nullptr, 0),
                       part_of(nullptr, 0), part_of(nullptr, 0)};
    std::string error;
    check(conversation_kv_stream_restore(kv, layers, error), "strided restore succeeds");
    auto got = read_back(dst, fill.size());
    for (uint64_t pg = 0; pg < bytes / page; ++pg) {
        bool page_ok = true, gap_ok = true;
        for (uint64_t i = 0; i < page; ++i) {
            page_ok &= got[pg * stride + i] == kv.data[0][0][pg * page + i];
            gap_ok &= got[pg * stride + page + i] == 0xA5;
        }
        check(page_ok && gap_ok, "strided page landed with its gap intact");
    }
    cuda_check(cudaFree(dst));
}

void test_rejected_before_any_write() {
    FakeKvRead kv;
    kv.data = {{{pattern(64, 6), {}, {}, {}, {}}}};
    void* dst = nullptr;
    cuda_check(cudaMalloc(&dst, 64));
    cuda_check(cudaMemset(dst, 0, 64));
    auto expect_reject = [&](const std::vector<ConversationKvLayer>& layers, long long before, const char* label) {
        kv.pieces = before;
        std::string error;
        check(!conversation_kv_stream_restore(kv, layers, error), label);
        check(!error.empty(), label);
        auto got = read_back(dst, 64);
        check(std::all_of(got.begin(), got.end(), [](uint8_t b) { return b == 0; }), "rejection wrote nothing");
    };
    // size differing from the destination
    std::vector<ConversationKvLayer> wrong_size(1);
    wrong_size[0].parts = {part_of(dst, 63), part_of(nullptr, 0), part_of(nullptr, 0), part_of(nullptr, 0),
                           part_of(nullptr, 0)};
    expect_reject(wrong_size, 0, "payload size mismatch rejected");
    // bytes with no destination
    std::vector<ConversationKvLayer> no_dst(1);
    no_dst[0].parts = {part_of(nullptr, 64), part_of(nullptr, 0), part_of(nullptr, 0), part_of(nullptr, 0),
                       part_of(nullptr, 0)};
    expect_reject(no_dst, 0, "missing destination rejected");
    // stride smaller than the page
    std::vector<ConversationKvLayer> bad_stride(1);
    bad_stride[0].parts = {part_of(dst, 64, 0, 16, 8), part_of(nullptr, 0), part_of(nullptr, 0), part_of(nullptr, 0),
                           part_of(nullptr, 0)};
    expect_reject(bad_stride, 0, "stride below page rejected");
    // a device that does not exist
    int n_dev = 0;
    cuda_check(cudaGetDeviceCount(&n_dev));
    std::vector<ConversationKvLayer> bad_dev(1);
    bad_dev[0].parts = {part_of(dst, 64, n_dev + 42), part_of(nullptr, 0), part_of(nullptr, 0), part_of(nullptr, 0),
                        part_of(nullptr, 0)};
    expect_reject(bad_dev, 0, "unknown device rejected");
    // a layer count that differs from the read
    std::vector<ConversationKvLayer> two_layers(2);
    expect_reject(two_layers, 0, "layer count mismatch rejected");
    cuda_check(cudaFree(dst));
}

void test_mid_delivery_failure() {
    FakeKvRead kv;
    kv.data = {{{pattern(4096, 7), pattern(4096, 8), {}, {}, {}}}};
    kv.chunk = 256;
    kv.fail_after = 5;  // the sixth piece never arrives
    void* a = nullptr, *b = nullptr;
    cuda_check(cudaMalloc(&a, 4096));
    cuda_check(cudaMalloc(&b, 4096));
    std::vector<ConversationKvLayer> layers(1);
    layers[0].parts = {part_of(a, 4096), part_of(b, 4096), part_of(nullptr, 0), part_of(nullptr, 0),
                       part_of(nullptr, 0)};
    std::string error;
    cuda_check(cudaSetDevice(0));
    check(!conversation_kv_stream_restore(kv, layers, error), "injected mid-delivery failure reported");
    check(!error.empty(), "failure carries a reason");
    int after = -1;
    cuda_check(cudaGetDevice(&after));
    check(after == 0, "the calling thread's device is restored after a failed restore");
    kv.pieces = 0;
    kv.throw_on_failure = true;
    error.clear();
    cuda_check(cudaMemset(a, 0xa5, 4096));
    cuda_check(cudaMemset(b, 0xa5, 4096));
    check(!conversation_kv_stream_restore(kv, layers, error), "a throwing reader fails the restore");
    check(!error.empty(), "a throwing reader reports a reason");
    auto expected = kv.data[0][0];
    std::fill(expected.begin() + 5 * kv.chunk, expected.end(), 0xa5);
    check(read_back(a, 4096) == expected, "only the delivered prefix landed");
    check(read_back(b, 4096) == std::vector<uint8_t>(4096, 0xa5), "the undelivered part stayed untouched");
    cuda_check(cudaFree(a));
    cuda_check(cudaFree(b));
}

// The store calls the sink from up to kReaders threads at once, and a thread's error string must never be shared
// unsynchronized. This read drives the sink from one thread per part concurrently and then probes one byte PAST a
// destination's end: the driver must refuse it, report once, and stay crash-free.
void test_concurrent_sink_failure() {
    class ConcurrentBadRead final : public ConversationKvRead {
    public:
        std::vector<std::array<std::vector<uint8_t>, 5>> data;
        size_t layers() const override { return data.size(); }
        uint64_t bytes(size_t l, int p) const override { return data[l][p].size(); }
        bool read(const ConversationKvSink& sink, std::string& error) override {
            std::vector<std::thread> threads;
            std::atomic<bool> refused{false};
            for (size_t l = 0; l < data.size(); ++l)
                for (int p = 0; p < 5; ++p)
                    if (!data[l][p].empty())
                        threads.emplace_back([&, l, p] {
                            const auto& part = data[l][p];
                            for (uint64_t at = 0; at < part.size(); at += 64) {
                                const uint64_t n = std::min<uint64_t>(64, part.size() - at);
                                if (!sink(l, p, at, part.data() + at, n)) { refused = true; return; }
                            }
                            if (p == 0) {  // one byte past the destination's end: the sink must refuse it
                                const uint8_t one = 1;
                                if (!sink(l, p, part.size(), &one, 1)) refused = true;
                            }
                        });
            for (auto& t : threads) t.join();
            if (!refused) error = "the bad offset was not refused";
            return false;
        }
    };
    ConcurrentBadRead kv;
    kv.data.resize(1);
    kv.data[0][0] = pattern(4096, 11);
    kv.data[0][1] = pattern(2048, 12);
    void* a = nullptr;
    void* b = nullptr;
    cuda_check(cudaMalloc(&a, 4096));
    cuda_check(cudaMalloc(&b, 2048));
    std::vector<ConversationKvLayer> layers(1);
    layers[0].parts = {part_of(a, 4096), part_of(b, 2048), part_of(nullptr, 0), part_of(nullptr, 0),
                       part_of(nullptr, 0)};
    std::string error;
    check(!conversation_kv_stream_restore(kv, layers, error), "concurrent out-of-range refusal reported");
    check(!error.empty(), "the refusal carries one reason");
    cuda_check(cudaFree(a));
    cuda_check(cudaFree(b));
}

void test_two_devices() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) return;  // single-card machine: nothing to check
    FakeKvRead kv;
    kv.data = {{{pattern(2048, 9), {}, {}, {}, {}}, {pattern(2048, 10), {}, {}, {}, {}}}};
    void* a = nullptr, *b = nullptr;
    cuda_check(cudaSetDevice(0));
    cuda_check(cudaMalloc(&a, 2048));
    cuda_check(cudaSetDevice(1));
    cuda_check(cudaMalloc(&b, 2048));
    cuda_check(cudaSetDevice(0));
    std::vector<ConversationKvLayer> layers(2);
    layers[0].parts = {part_of(a, 2048, 0), part_of(nullptr, 0), part_of(nullptr, 0), part_of(nullptr, 0),
                       part_of(nullptr, 0)};
    layers[1].parts = {part_of(b, 2048, 1), part_of(nullptr, 0), part_of(nullptr, 0), part_of(nullptr, 0),
                       part_of(nullptr, 0)};
    std::string error;
    check(conversation_kv_stream_restore(kv, layers, error), "two-device restore succeeds");
    int now = -1;
    cuda_check(cudaGetDevice(&now));
    check(now == 0, "the driver restored the calling thread's device after a multi-device restore");
    auto ga = read_back(a, 2048);
    cuda_check(cudaSetDevice(1));
    auto gb = read_back(b, 2048);
    cuda_check(cudaSetDevice(0));
    check(ga == kv.data[0][0], "device 0 landed");
    check(gb == kv.data[1][0], "device 1 landed");
    cuda_check(cudaFree(a));
    cuda_check(cudaSetDevice(1));
    cuda_check(cudaFree(b));
    cuda_check(cudaSetDevice(0));
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { (void) cudaGetLastError(); return 77; }
    test_contiguous();
    test_strided();
    test_rejected_before_any_write();
    test_mid_delivery_failure();
    test_concurrent_sink_failure();
    test_two_devices();
    std::printf("conversation_kv_stream_test: %d checks passed\n", checks);
    return 0;
}
