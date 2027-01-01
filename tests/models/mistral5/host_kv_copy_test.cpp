// tests/models/mistral5/host_kv_copy_test.cpp - byte-exact host-VMM save/restore across the 8192-position parallel
// threshold and across 16 MiB ConversationBuffer segments, compared against cudaMemcpy reads.
#include <cuda_runtime.h>

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/vmm.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::mistral5;

namespace {

void fill_pattern(std::vector<uint8_t>& buf, uint8_t seed) {
    for (size_t i = 0; i < buf.size(); ++i)
        buf[i] = static_cast<uint8_t>((i * 131u + seed * 17u) & 0xffu);
}

std::vector<uint8_t> read_saved(const core::ConversationKv& kv, size_t bytes) {
    std::vector<uint8_t> out(bytes);
    const bool ok = kv.k.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
        std::memcpy(out.data() + at, p, n);
        return true;
    });
    if (!ok) std::abort();
    return out;
}

}  // namespace

struct HostKvCopyTestAccess {
static int run() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1 || cudaSetDevice(0) != cudaSuccess) {
        std::printf("SKIP  no CUDA device\n");
        return 77;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < (1ull << 30) || !core::vmm::host_granularity()) {
        std::printf("SKIP  insufficient VRAM or no host VMM granularity\n");
        return 77;
    }

    constexpr int64_t kMaxPos = 40000;   // 40000 * 528 = 21.12 MiB (> 16 MiB segment)
    constexpr int64_t kRowBytes = 528;
    constexpr int64_t kIdxBytes = 144;
    constexpr int kLayers = 2;

    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
        return ok;
    };

    Mistral5Model m;
    m.kv_pools_.push_back(std::make_unique<basalt::core::SharedKvPool>());
    m.ctx_ = kMaxPos;
    m.kv_host_vmm_ = true;
    if (cudaStreamCreateWithFlags(&m.stream_, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL  stream create\n");
        return 1;
    }
    m.kv_pool().pool.set_budget(256ull << 20);

    {
        Session s(m);
        s.cards_.resize(1);
        s.stream_ = m.stream_;
    std::string err;
    for (int i = 0; i < kLayers; ++i) {
        auto* p = static_cast<uint8_t*>(s.card_state(0).pk_.add(kRowBytes, kMaxPos, err, /*host_vmm=*/true));
        if (!p || !s.card_state(0).pk_.arrays_.back()->host_vmm()) {
            std::printf("SKIP  host VMM allocation unavailable: %s\n", err.c_str());
            return 77;
        }
        s.kv_layers_.push_back(p);
        s.kv_layer_cs_.push_back(kRowBytes);
    }
    s.cs_ = kRowBytes;
    s.card_state(0).cs_card_ = s.cs_;
        s.card_state(0).cells_ = s.kv_layers_[0];

    std::vector<void*> idx;
    s.idx_cs_ = s.card_state(0).pk_.add_cells({kIdxBytes, kIdxBytes}, kMaxPos, idx, err, /*host_vmm=*/false);
    if (s.idx_cs_ == 0 || idx.empty() || !idx[0]) {
        std::printf("FAIL  indexer allocation failed: %s\n", err.c_str());
        return 1;
    }
    s.idx_cells_ = static_cast<uint8_t*>(idx[0]);

    bool refused = false;
    if (!check(s.card_state(0).pk_.back(kMaxPos, m.kv_pool(), s.stream_, refused, err), "back 40000 positions")) {
        std::printf("%s\n", err.c_str());
        return 1;
    }
    s.backed_ = s.cells_valid_ = kMaxPos;

    check(!s.card_state(0).pk_.host_vmm(0), "host_vmm(0) is false");
    check(s.card_state(0).pk_.host_vmm(kLayers), "host_vmm(2) is true for KV layers");
    check(!s.card_state(0).pk_.host_vmm(kLayers + 1), "host_vmm(3) is false when indexer layer is VRAM");

    // Fill all layers with deterministic patterns.
    std::vector<std::vector<uint8_t>> expect_kv(kLayers);
    for (int i = 0; i < kLayers; ++i) {
        expect_kv[i].resize(static_cast<size_t>(kMaxPos * kRowBytes));
        fill_pattern(expect_kv[i], static_cast<uint8_t>(i + 1));
        check(cudaMemcpy(s.kv_layers_[i], expect_kv[i].data(), expect_kv[i].size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "seed KV layer");
    }
    std::vector<uint8_t> expect_idx(static_cast<size_t>(kMaxPos * s.idx_cs_));
    fill_pattern(expect_idx, 9);
    check(cudaMemcpy(s.idx_cells_, expect_idx.data(), expect_idx.size(), cudaMemcpyHostToDevice) == cudaSuccess,
          "seed indexer layer");

    core::ConversationSegmentPool pool;
    for (const int64_t pos : {int64_t{8191}, int64_t{8192}, int64_t{40000}}) {
        std::vector<core::ConversationKv> kv;
        if (!check(s.save_park_cells(kv, pos, &pool).ok(), "save_park_cells ok") ||
            !check(kv.size() == static_cast<size_t>(kLayers + 1), "saved layer count")) return 1;

        // Compare saved bytes directly against a cudaMemcpy DeviceToHost read.
        for (int i = 0; i < kLayers; ++i) {
            const size_t bytes = static_cast<size_t>(pos * kRowBytes);
            std::vector<uint8_t> ref(bytes);
            check(cudaMemcpy(ref.data(), s.kv_layers_[i], bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "ref read KV");
            const std::vector<uint8_t> got = read_saved(kv[i], bytes);
            check(got == ref, "saved KV layer matches cudaMemcpy byte-for-byte");
        }
        {
            const size_t bytes = static_cast<size_t>(pos * s.idx_cs_);
            std::vector<uint8_t> ref(bytes);
            check(cudaMemcpy(ref.data(), s.idx_cells_, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "ref read indexer");
            const std::vector<uint8_t> got = read_saved(kv[kLayers], bytes);
            check(got == ref, "saved indexer matches cudaMemcpy byte-for-byte");
        }

        // Zero live buffers, restore, and compare cudaMemcpy reads against the original pattern.
        for (int i = 0; i < kLayers; ++i)
            check(cudaMemset(s.kv_layers_[i], 0, static_cast<size_t>(pos * kRowBytes)) == cudaSuccess, "clear KV");
        check(cudaMemset(s.idx_cells_, 0, static_cast<size_t>(pos * s.idx_cs_)) == cudaSuccess, "clear indexer");

        check(s.restore_cells(kv, pos).ok(), "restore_cells ok");
        for (int i = 0; i < kLayers; ++i) {
            const size_t bytes = static_cast<size_t>(pos * kRowBytes);
            std::vector<uint8_t> after(bytes);
            check(cudaMemcpy(after.data(), s.kv_layers_[i], bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "read back KV");
            check(std::memcmp(after.data(), expect_kv[i].data(), bytes) == 0, "restored KV matches original bytes");
        }
        {
            const size_t bytes = static_cast<size_t>(pos * s.idx_cs_);
            std::vector<uint8_t> after(bytes);
            check(cudaMemcpy(after.data(), s.idx_cells_, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "read back indexer");
            check(std::memcmp(after.data(), expect_idx.data(), bytes) == 0, "restored indexer matches original bytes");
        }
    }

    // Verify unusable host-VMM arrays do not authorize CPU memcpy.
    s.card_state(0).pk_.arrays_[0]->unusable_ = true;
    check(!s.card_state(0).pk_.host_vmm(kLayers), "host_vmm(2) is false when an array is unusable");
    s.card_state(0).pk_.arrays_[0]->unusable_ = false;
    }

    cudaStreamDestroy(m.stream_);
    m.stream_ = nullptr;
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
};

int main() { return HostKvCopyTestAccess::run(); }
