// A peer card's share of a window with adapters: every routed row gets its own token's adapter, by its own expert, on the
// values its down product read; the base's rows keep their bits.  The expected rows come from the kernels themselves, one
// entry at a time.  Needs a second card of this build's architecture (exit 77 without).
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/adapter.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace basalt::core;
namespace k = basalt::kernels;
namespace ka = basalt::kernels::adapter;
constexpr int kDim = 256, kFF = 256, kExperts = 6, kTokens = 7, kUsed = 3, kRank = 5;

void check(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

template <class T> T* up(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc((void**) &p, v.size() * sizeof(T)) == cudaSuccess && cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    return p;
}

void run(int device) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::string err;
    k::cpu::NativeFmt fmt;
    check(k::cpu::native_fmt(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, kDim, kFF, fmt, err), err);
    const auto path = std::filesystem::temp_directory_path() / ("basalt-peer-adapters-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Remove { std::filesystem::path p; ~Remove() { std::error_code e; std::filesystem::remove(p, e); } } remove{path};
    {
        std::ofstream out(path, std::ios::binary);
        for (int e = 0; e < kExperts; ++e) {
            std::vector<uint8_t> blob(fmt.bytes);
            for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) (rng() % 256);
            for (size_t i = 0; i + 34 <= blob.size(); i += 34) { const uint16_t scale = (uint16_t) (0x1400 + rng() % 1024); std::memcpy(&blob[i], &scale, 2); }
            out.write((const char*) blob.data(), (std::streamsize) blob.size());
        }
        check((bool) out, "write the fixture");
    }
    check(k::cpu::expert_layout_load_text("0 " + std::to_string(GGML_TYPE_Q8_0) + " " + std::to_string(GGML_TYPE_Q8_0) + " 0 " + std::to_string(fmt.bytes) + "\n",
                                          1, kExperts, err, kDim, kFF), err);
    FileExpertSource src;
    check(src.open(FileRange(path.string()), 1, kExperts, err), err);
    PeerExperts peer;
    check(peer.prepare(device, src, 1, kExperts, kDim, kFF, err), err);
    check(peer.open_slots(std::vector<int64_t>(kExperts, (int64_t) fmt.bytes), err), err);
    for (int e = 0; e < kExperts; ++e) {
        peer.admit(0, e, e);
        peer.slot_in(e, src.blob(0, e), 0, fmt.bytes);
    }
    check(peer.read_wait(err) && peer.open_adapters(err), err);

    std::vector<float> x((size_t) kTokens * kDim);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids, kind, tokens{0, -1, 1, 1, -1, 0, 1};
    for (int i = 0; i < kTokens * kUsed; ++i) {
        ids.push_back((int32_t) ((i / kUsed * 2 + i % kUsed) % kExperts));
        kind.push_back(rng() % 4 == 0 ? 0 : 2);   // the rest is other tiers'
    }
    // two adapters, every expert's factors
    check(cudaSetDevice(device) == cudaSuccess, "device");
    std::vector<ka::Factors> table;
    std::vector<std::vector<float>> A, B;
    for (int a = 0; a < 2; ++a) {
        std::vector<float> fa((size_t) kExperts * kRank * kFF), fb((size_t) kExperts * kDim * kRank);
        for (float& v : fa) v = 0.1f * nd(rng);
        for (float& v : fb) v = 0.1f * nd(rng);
        ka::Factors f;
        f.a = up(fa);
        f.b = up(fb);
        f.scale = 0.5f + (float) a;
        f.rank = kRank;
        table.push_back(f);
        A.push_back(fa);
        B.push_back(fb);
    }
    const ka::Factors* slots = up(table);
    const auto rows = [&](bool adapted) {
        std::vector<float> out((size_t) kTokens * kUsed * kDim, 0.0f);
        peer.adapt(adapted ? PeerExperts::RowAdapters{slots, 1, tokens.data()} : PeerExperts::RowAdapters{});
        check(peer.launch(0, x.data(), ids.data(), kTokens, kUsed, kind.data(), err) && peer.finish(out.data(), err), err);
        return out;
    };
    const auto base = rows(false), got = rows(true);

    // one entry at a time on a scratch of its own
    const k::NativeExpertLayout L = k::native_expert_layout(fmt.gu_type, fmt.d_type, kDim, kFF);
    const size_t row_bytes = (size_t) (kDim / 32) * 36;
    uint8_t *q = up(std::vector<uint8_t>(row_bytes * kTokens)), *scratch = up(std::vector<uint8_t>(k::native_expert_scratch_bytes(L, 1)));
    float *dx = up(x), *y = up(std::vector<float>((size_t) kDim));
    k::quantize_q8_1_rows(dx, kTokens, kDim, q, nullptr);
    int32_t *start = up(std::vector<int32_t>{0, 1}), *one = up(std::vector<int32_t>{1}), *zero = up(std::vector<int32_t>{0});
    double worst = 0;
    int adapted_rows = 0;
    for (int i = 0; i < kTokens * kUsed; ++i) {
        const float* g = &got[(size_t) i * kDim];
        const int ad = tokens[(size_t) (i / kUsed)], e = ids[(size_t) i];
        if (kind[(size_t) i] != 2 || ad < 0) {
            check(std::memcmp(g, &base[(size_t) i * kDim], kDim * 4) == 0, "a row without an adapter changed");
            continue;
        }
        ++adapted_rows;
        std::vector<uint8_t> blob(fmt.bytes);
        std::memcpy(blob.data(), src.blob(0, e), fmt.bytes);
        uint8_t* w = up(blob);
        unsigned long long* ptr = up(std::vector<unsigned long long>{(unsigned long long) w});
        k::native_expert_grouped(L, ptr, start, one, zero, zero, 1, 1, q + (size_t) (i / kUsed) * row_bytes, scratch, y, nullptr);
        const float* h = k::native_expert_hidden(L, scratch, 1, nullptr);
        check(h != nullptr, "no hidden rows");
        std::vector<float> hv((size_t) kFF);
        check(cudaMemcpy(hv.data(), h, kFF * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "hidden");
        std::vector<double> z((size_t) kRank, 0.0);
        for (int r = 0; r < kRank; ++r)
            for (int c = 0; c < kFF; ++c) z[(size_t) r] += (double) A[(size_t) ad][((size_t) e * kRank + r) * kFF + c] * hv[(size_t) c];
        double d2 = 0, r2 = 0;
        for (int o = 0; o < kDim; ++o) {
            double add = 0;
            for (int r = 0; r < kRank; ++r) add += (double) B[(size_t) ad][((size_t) e * kRank + r) * kDim + o] * z[(size_t) r];
            add *= table[(size_t) ad].scale;
            const double have = (double) g[o] - base[(size_t) i * kDim + o];
            d2 += (have - add) * (have - add);
            r2 += add * add;
        }
        worst = std::max(worst, std::sqrt(d2 / r2));
        cudaFree(w);
        cudaFree(ptr);
    }
    check(adapted_rows > 3, "the plan has too few adapted rows");
    std::printf("CUDA%d: %d adapted rows of a peer's share, worst rms diff / rms of what they gain %.1e\n", device, adapted_rows, worst);
    check(worst < 1e-3, "a peer's row gained something else than its adapter's step");
}

void run_stq(int device) {
    std::mt19937 rng(19);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    std::string err;
    // Mixed per-expert STQ PAIR1 rates (v8) across experts 0..kExperts-1.
    std::vector<int> gu_types(kExperts), d_types(kExperts);
    std::vector<k::cpu::NativeFmt> fmts(kExperts);
    std::vector<int64_t> slot_sizes(kExperts);
    uint64_t max_bytes = 0;
    for (int e = 0; e < kExperts; ++e) {
        gu_types[(size_t) e] = k::cpu::stq_pair_type_from_n((e & 1) ? 48 : 40);
        d_types[(size_t) e] = k::cpu::stq_pair_type_from_n((e & 1) ? 40 : 48);
        check(k::cpu::native_fmt(gu_types[(size_t) e], d_types[(size_t) e], kDim, kFF, fmts[(size_t) e], err), err);
        slot_sizes[(size_t) e] = (int64_t) fmts[(size_t) e].bytes;
        max_bytes = std::max<uint64_t>(max_bytes, fmts[(size_t) e].bytes);
    }
    std::string layout_txt = "# experts v8\n0 " + std::to_string(gu_types[0]) + " " + std::to_string(d_types[0]) +
                             " 0 " + std::to_string(max_bytes) + " " + std::to_string(gu_types[0]) + "\n";
    const auto path = std::filesystem::temp_directory_path() /
                      ("basalt-peer-adapters-stq-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Remove { std::filesystem::path p; ~Remove() { std::error_code e; std::filesystem::remove(p, e); } } remove{path};
    {
        std::ofstream out(path, std::ios::binary);
        for (int e = 0; e < kExperts; ++e) {
            std::vector<uint8_t> blob(fmts[(size_t) e].bytes);
            const size_t tr = fmts[(size_t) e].bytes - fmts[(size_t) e].tail;
            for (size_t i = 0; i < tr; ++i) blob[i] = (uint8_t) (rng() & 255);
            uint8_t* vp = blob.data() + tr;
            const int vn[6] = {kDim, kFF, kDim, kFF, kFF, kDim};
            for (int m = 0; m < 6; ++m)
                for (int i = 0; i < vn[m]; ++i, vp += 2) {
                    const uint16_t h = k::f16_from_f32(((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
                    std::memcpy(vp, &h, 2);
                }
            out.write((const char*) blob.data(), (std::streamsize) blob.size());
            layout_txt += "e 0 " + std::to_string(e) + " " + std::to_string(gu_types[(size_t) e]) + " " +
                          std::to_string(d_types[(size_t) e]) + " " + std::to_string(gu_types[(size_t) e]) + " " +
                          std::to_string(fmts[(size_t) e].bytes) + "\n";
        }
        check((bool) out, "write the STQ fixture");
    }
    check(k::cpu::expert_layout_load_text(layout_txt, 1, kExperts, err, kDim, kFF), err);
    FileExpertSource src;
    check(src.open(FileRange(path.string()), 1, kExperts, err), err);
    PeerExperts peer;
    check(peer.prepare(device, src, 1, kExperts, kDim, kFF, err), err);
    check(peer.set_stq_layer(0, gu_types, d_types, err), err);
    check(peer.open_slots(slot_sizes, err), err);
    for (int e = 0; e < kExperts; ++e) {
        peer.admit(0, e, e);
        peer.slot_in(e, src.blob(0, e), 0, fmts[(size_t) e].bytes);
    }
    check(peer.read_wait(err) && peer.open_adapters(err), err);

    std::vector<float> x((size_t) kTokens * kDim);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids, kind, tokens{0, -1, 1, 1, -1, 0, 1};
    for (int i = 0; i < kTokens * kUsed; ++i) {
        ids.push_back((int32_t) ((i / kUsed * 2 + i % kUsed) % kExperts));
        kind.push_back(rng() % 4 == 0 ? 0 : 2);
    }
    check(cudaSetDevice(device) == cudaSuccess, "device");
    std::vector<ka::Factors> table;
    std::vector<std::vector<float>> A, B;
    for (int a = 0; a < 2; ++a) {
        std::vector<float> fa((size_t) kExperts * kRank * kFF), fb((size_t) kExperts * kDim * kRank);
        for (float& v : fa) v = 0.1f * nd(rng);
        for (float& v : fb) v = 0.1f * nd(rng);
        ka::Factors f;
        f.a = up(fa);
        f.b = up(fb);
        f.scale = 0.5f + (float) a;
        f.rank = kRank;
        table.push_back(f);
        A.push_back(fa);
        B.push_back(fb);
    }
    const ka::Factors* slots = up(table);
    const auto rows = [&](bool adapted, bool direct) {
        std::vector<float> out((size_t) kTokens * kUsed * kDim, 0.0f);
        float* pinned = nullptr;
        if (direct) {
            check(cudaHostAlloc((void**) &pinned, out.size() * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess, "pinned out");
            std::memset(pinned, 0, out.size() * sizeof(float));
        }
        peer.adapt(adapted ? PeerExperts::RowAdapters{slots, 1, tokens.data()} : PeerExperts::RowAdapters{});
        check(peer.launch(0, x.data(), ids.data(), kTokens, kUsed, kind.data(), err, pinned) &&
              peer.finish(direct ? pinned : out.data(), err), err);
        if (direct) {
            std::memcpy(out.data(), pinned, out.size() * sizeof(float));
            cudaFreeHost(pinned);
        }
        return out;
    };
    const auto base = rows(false, false), got = rows(true, false), got_direct = rows(true, true);
    check(std::memcmp(got.data(), got_direct.data(), got.size() * 4) == 0, "STQ direct scatter differed from D2H copy");

    float *dx = up(x), *y = up(std::vector<float>((size_t) kDim));
    void* scratch = up(std::vector<uint8_t>(k::exl3_expert_scratch_bytes(1, kDim, kFF)));
    int32_t *start = up(std::vector<int32_t>{0, 1}), *one = up(std::vector<int32_t>{1}), *zero = up(std::vector<int32_t>{0});
    double worst = 0;
    int adapted_rows = 0;
    for (int i = 0; i < kTokens * kUsed; ++i) {
        const float* g = &got[(size_t) i * kDim];
        const int ad = tokens[(size_t) (i / kUsed)], e = ids[(size_t) i];
        if (kind[(size_t) i] != 2 || ad < 0) {
            check(std::memcmp(g, &base[(size_t) i * kDim], kDim * 4) == 0, "an STQ row without an adapter changed");
            continue;
        }
        ++adapted_rows;
        const auto L = k::exl3_expert_layout(gu_types[(size_t) e], d_types[(size_t) e], kDim, kFF);
        std::vector<uint8_t> blob(fmts[(size_t) e].bytes);
        std::memcpy(blob.data(), src.blob(0, e), blob.size());
        uint8_t* w = up(blob);
        unsigned long long* ptr = up(std::vector<unsigned long long>{(unsigned long long) w});
        k::exl3_expert_grouped(L, ptr, start, one, zero, zero, 1, 1, dx + (size_t) (i / kUsed) * kDim, scratch, y, nullptr, 1);
        const float* h = k::exl3_expert_hidden(L, ptr, start, one, 1, scratch, nullptr);
        check(h != nullptr, "no STQ hidden rows");
        std::vector<float> hv((size_t) kFF);
        check(cudaMemcpy(hv.data(), h, kFF * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "STQ hidden");
        std::vector<double> z((size_t) kRank, 0.0);
        for (int r = 0; r < kRank; ++r)
            for (int c = 0; c < kFF; ++c) z[(size_t) r] += (double) A[(size_t) ad][((size_t) e * kRank + r) * kFF + c] * hv[(size_t) c];
        double d2 = 0, r2 = 0;
        for (int o = 0; o < kDim; ++o) {
            double add = 0;
            for (int r = 0; r < kRank; ++r) add += (double) B[(size_t) ad][((size_t) e * kRank + r) * kDim + o] * z[(size_t) r];
            add *= table[(size_t) ad].scale;
            const double have = (double) g[o] - base[(size_t) i * kDim + o];
            d2 += (have - add) * (have - add);
            r2 += add * add;
        }
        worst = std::max(worst, std::sqrt(d2 / r2));
        cudaFree(w);
        cudaFree(ptr);
    }
    check(adapted_rows > 3, "the STQ plan has too few adapted rows");
    std::printf("CUDA%d: %d adapted STQ v8 rows of a peer's share, worst rms diff / rms of what they gain %.1e\n", device, adapted_rows, worst);
    check(worst < 1e-3, "an STQ peer row gained something else than its adapter's step");
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 77;
    int major = 0, minor = 0;   // the engine refuses these adapters beside an older peer card, which has no kernel for them
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, n - 1) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, n - 1) != cudaSuccess || !cuda_cc_is_ours(major, minor))
        return 77;
    try {
        run(n - 1);
        run_stq(n - 1);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "peer_adapters_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
