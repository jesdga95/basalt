// src/models/gemma4/experts_test.cpp - TierExperts with experts in the pack's file: a lookup reads an expert over the RAM
// place of another one, and the CPU must go on reading each expert's own bytes.  The same windows through a tier that holds
// every expert in RAM give the same rows, bit for bit (needs a GPU).
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/gemma4/experts.hpp"
#include "models/gemma4/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace gemma4 = basalt::models::gemma4;

namespace {

constexpr int kLayers = 3, kExperts = 32, kDim = 256, kUsed = 4, kWide = 4, kWindows = 60, kQ4K = 12;
constexpr int kOnCard = 2;

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// The windows' rows with `ram` experts of each layer in RAM, kOnCard on the card and the rest in the file.
bool run_windows(const std::string& path, int fd, uint64_t blob, int ram, std::vector<float>& rows) {
    std::string err;
    float* host_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &host_rows, (size_t) gemma4::kMoePairs * kDim * sizeof(float),
                        cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    if (!host_rows) return false;
    core::ExpertTierSpec sp;
    sp.area = "basalt test";
    sp.name = "gemma4-experts";
    sp.n_layers = kLayers;
    sp.n_expert = kExperts;
    sp.top_k = kUsed;
    sp.n_embd = kDim;
    sp.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    sp.path = path;
    sp.fd = fd;
    sp.range = core::FileRange(path, 0, (uint64_t) kLayers * kExperts * blob);
    sp.diag_tier_ram = ram;
    sp.diag_tier_vram = kOnCard;
    sp.diag_tier_frozen = true;
    sp.keep_homes = true;
    core::ExpertTier tier(sp);
    core::LoadPlan plan;
    core::Loader loader;
    bool ok = tier.open({}, host_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
    if (ok) ok = tier.reads_open() == (ram + kOnCard < kExperts);
    std::unique_ptr<gemma4::TierExperts> experts;
    if (ok) {
        gemma4::Geometry g;
        g.n_layers = kLayers;
        g.n_expert = kExperts;
        g.n_used = kUsed;
        g.n_embd = kDim;
        experts = gemma4::TierExperts::make(g, false, tier, host_rows, kWide, err);
        ok = experts != nullptr;
    }
    cudaStream_t st = nullptr;
    float *x = nullptr, *w_norm = nullptr, *out = nullptr;
    int32_t* ids = nullptr;
    const size_t pairs = (size_t) kWide * kUsed, out_n = pairs * kDim;
    ok = ok && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
         cudaMalloc((void**) &x, (size_t) kWide * kDim * sizeof(float)) == cudaSuccess &&
         cudaMalloc((void**) &w_norm, kDim * sizeof(float)) == cudaSuccess &&
         cudaMalloc((void**) &ids, pairs * sizeof(int32_t)) == cudaSuccess &&
         cudaMalloc((void**) &out, out_n * sizeof(float)) == cudaSuccess;
    Lcg rng{4242};
    std::vector<float> hx((size_t) kWide * kDim);
    std::vector<int32_t> hi(pairs);
    const std::vector<float> ones(kDim, 1.f);
    ok = ok && cudaMemcpy(w_norm, ones.data(), kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    rows.assign((size_t) kWindows * kLayers * out_n, 0.f);
    for (int w = 0; ok && w < kWindows; ++w) {
        ok = experts->begin_window(st, err);
        for (int l = 0; ok && l < kLayers; ++l) {
            for (float& v : hx) v = (float) (int32_t) (rng.next() % 2001) / 1000.f - 1.f;
            for (int r = 0; r < kWide; ++r) {   // a row's experts are different ones
                const int first = (int) (rng.next() % kExperts), step = 1 + 2 * (int) (rng.next() % 4);
                for (int j = 0; j < kUsed; ++j) hi[(size_t) r * kUsed + j] = (first + j * step) % kExperts;
            }
            ok = cudaMemcpyAsync(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                 cudaMemcpyAsync(ids, hi.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                 cudaMemsetAsync(out, 0, out_n * sizeof(float), st) == cudaSuccess;
            experts->ring(l, kWide, x, w_norm, ids, st);
            experts->merge(l, kWide, ids, out, st);
            ok = ok && cudaMemcpyAsync(rows.data() + ((size_t) w * kLayers + l) * out_n, out, out_n * sizeof(float),
                                       cudaMemcpyDeviceToHost, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
        }
        experts->issue_copies();
        experts->end_window(kWide, st);
        ok = ok && cudaStreamSynchronize(st) == cudaSuccess && !experts->failed(err);
    }
    if (!ok) std::fprintf(stderr, "%d experts a layer in RAM: %s\n", ram, err.c_str());
    experts.reset();
    for (void* p : {(void*) x, (void*) w_norm, (void*) ids, (void*) out})
        if (p) cudaFree(p);
    if (st) cudaStreamDestroy(st);
    cudaFreeHost(host_rows);
    return ok;
}

void test_failed_read_latches(const std::string& full_path, uint64_t blob) {
    constexpr int ram = 2, bad_layer = kLayers - 1, bad_expert = kExperts - 1;
    const std::string short_path = std::string(BASALT_TEST_TMPDIR) + "/gemma4_experts_test_short.bin";
    {
        std::vector<uint8_t> data((size_t) (kLayers * kExperts - 1) * (size_t) blob);
        std::ifstream in(full_path, std::ios::binary);
        in.read((char*) data.data(), (std::streamsize) data.size());
        std::ofstream out(short_path, std::ios::binary | std::ios::trunc);
        out.write((const char*) data.data(), (std::streamsize) data.size());
        CHECK(in.good() && out.good());
    }
    const int short_fd = platform::open_fd_utf8(short_path);
    CHECK(short_fd >= 0);
    if (short_fd >= 0) {
        float* host_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &host_rows, (size_t) gemma4::kMoePairs * kDim * sizeof(float),
                            cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        cudaStream_t st = nullptr;
        int32_t* ids = nullptr;
        const size_t pairs = (size_t) kWide * kUsed;
        const bool cuda_ok = host_rows != nullptr &&
                             cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                             cudaMalloc((void**) &ids, pairs * sizeof(int32_t)) == cudaSuccess;
        CHECK(cuda_ok);
        if (cuda_ok) {
            std::string err;
            core::ExpertTierSpec sp;
            sp.area = "basalt test";
            sp.name = "gemma4-experts-fail";
            sp.n_layers = kLayers; sp.n_expert = kExperts; sp.top_k = kUsed; sp.n_embd = kDim; sp.n_ff = kDim;
            for (int l = 0; l < kLayers; ++l) sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
            sp.path = short_path; sp.fd = short_fd;
            sp.range = core::FileRange(short_path, 0, (uint64_t) kLayers * kExperts * blob);
            sp.diag_tier_ram = ram; sp.diag_tier_vram = kOnCard; sp.admit_uses = 1; sp.keep_homes = true;
            core::ExpertTier tier(sp);
            core::LoadPlan plan;
            core::Loader loader;
            const bool ok = tier.open({}, host_rows, plan, err) && loader.run(plan, err) && tier.attach(err) &&
                            tier.reads_open() && !tier.locate(bad_layer, bad_expert).dev &&
                            tier.ram_blob(bad_layer, bad_expert) == nullptr;
            CHECK(ok);
            gemma4::Geometry g;
            g.n_layers = kLayers; g.n_expert = kExperts; g.n_used = kUsed; g.n_embd = kDim;
            auto experts = ok ? gemma4::TierExperts::make(g, false, tier, host_rows, kWide, err) : nullptr;
            CHECK(experts != nullptr);
            if (experts) {
                std::vector<int32_t> hi(pairs);
                const int32_t pick[kUsed] = {bad_expert, kOnCard, kOnCard + 2, kOnCard + 3};
                for (int r = 0; r < kWide; ++r)
                    for (int j = 0; j < kUsed; ++j) hi[(size_t) r * kUsed + j] = pick[j];
                CHECK(cudaMemcpyAsync(ids, hi.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st) == cudaSuccess);
                CHECK(experts->begin_window(st, err));
                for (int l = 0; l < kLayers; ++l) experts->log_choices_for_test(l, kWide, ids, st);
                experts->end_window(kWide, st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                err.clear();
                CHECK(!experts->prompt_begin(st, err));
                CHECK(!err.empty());
                CHECK(!tier.locate(bad_layer, 0).dev || !tier.locate(bad_layer, 1).dev);
                CHECK(!tier.locate(bad_layer, bad_expert).dev);
                std::string latched;
                CHECK(experts->failed(latched));
                err.clear();
                CHECK(!experts->prompt_begin(st, err));
                CHECK(!err.empty());
                CHECK(!tier.locate(bad_layer, bad_expert).dev);
                err.clear();
                CHECK(!experts->begin_window(st, err));
                CHECK(!err.empty());
                CHECK(!tier.locate(bad_layer, bad_expert).dev);
            }
        }
        if (ids) cudaFree(ids);
        if (st) cudaStreamDestroy(st);
        if (host_rows) cudaFreeHost(host_rows);
        platform::close_fd(short_fd);
    }
    std::remove(short_path.c_str());
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("gemma4_experts_test: no GPU, skipped\n");
        return 77;
    }
    platform::set_ram_reserve(0);
    const uint64_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/gemma4_experts_test.bin";
    {
        std::vector<uint8_t> data((size_t) kLayers * kExperts * (size_t) blob);
        Lcg rng{777};
        for (uint8_t& b : data) b = (uint8_t) (rng.next() & 0x3b);   // no byte pair reads as an infinite or NaN FP16 scale
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;
    std::vector<float> in_ram, in_file;
    CHECK(run_windows(path, fd, blob, kExperts - kOnCard, in_ram));
    CHECK(run_windows(path, fd, blob, kExperts / 2, in_file));
    size_t differ = 0, nonzero = 0;
    for (size_t i = 0; i < in_ram.size() && i < in_file.size(); i += kDim) {
        bool any = false;
        for (size_t j = 0; j < (size_t) kDim; ++j) any = any || in_ram[i + j] != 0.f;
        nonzero += any;
        differ += std::memcmp(&in_ram[i], &in_file[i], kDim * sizeof(float)) != 0;
    }
    std::printf("%zu rows from the CPU, %zu differ with experts in the file\n", nonzero, differ);
    CHECK(nonzero > 0);
    CHECK(differ == 0);
    test_failed_read_latches(path, blob);
    platform::close_fd(fd);
    std::remove(path.c_str());
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
