// Compare mapped inputs and replies against a staged share, including rows left to other tiers.
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "../../src/kernels/cpu/sectors/async.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int width = 768, hidden = 4096, used = 10, limit = 32;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Mapped {
    float* data = nullptr;
    explicit Mapped(size_t count) {
        check(cudaHostAlloc((void**) &data, count * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess,
              "allocate mapped rows");
    }
    ~Mapped() { cudaFreeHost(data); }
};

void run(int device, bool sectors) {
    using basalt::core::PeerExperts;
    namespace k = basalt::kernels;
    std::string err;
    constexpr int type = GGML_TYPE_MXFP4;
    k::cpu::NativeFmt fmt;
    check(k::cpu::native_fmt(type, type, width, hidden, fmt, err), err);
    k::cpu::native_fmt_gateless(fmt, 16.f);
    auto layout = k::native_expert_layout(type, type, width, hidden);
    k::native_expert_gateless(layout, 16.f);
    Mapped x(2 * limit * width), out(limit * used * width);
    PeerExperts::set_capacity(limit * used);
    PeerExperts peer;
    peer.set_lead_quantizer(true);
    check(peer.open_plain(device, 1, used, width, hidden, sectors ? out.data : nullptr, err), err);
    check(peer.open_slots(std::vector<int64_t>(2, (int64_t) fmt.bytes), err), err);
    std::mt19937 rng(31);
    std::vector<uint8_t> blob(fmt.bytes);
    for (int e = 0; e < 2; ++e) {
        // MXFP4 blocks with small finite scales and random codes.
        for (size_t i = 0; i < blob.size(); ++i) blob[i] = i % 17 == 0 ? 120 : (uint8_t) rng();
        peer.admit(0, e, e);
        check(peer.slot_in(e, blob.data(), 0, blob.size()) == cudaSuccess, "upload expert");
        check(peer.read_wait(err), err);
    }
    if (sectors) {
        uint8_t* planes[] = {peer.slot_ptr(0) + layout.down_off, peer.slot_ptr(1) + layout.down_off};
        bool valid = false;
        check(k::resident_mxfp4(planes, 2, false, valid) && valid, "arrange sector weights");
        layout.down_sectors = true;
        check(peer.preload_layout(layout, err), err);
    }
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (int rows : {1, 2, 4, 16, limit, 3, 1}) {
        float* input = x.data + (rows % 2) * limit * width;
        for (int i = 0; i < rows * width; ++i) input[i] = dist(rng);
        std::vector<int32_t> ids(rows * used), kind(rows * used);
        for (int i = 0; i < rows * used; ++i) {
            ids[i] = (i + i / used + rows) % used;
            kind[i] = ids[i] < 2 ? 2 : 0;
        }
        const int n = rows * used * width;
        auto launch = [&](bool mapped, bool reply) {
            std::fill_n(out.data, n, -1.f);
            check(peer.launch_layout(0, layout, input, ids.data(), rows, used, kind.data(), err, out.data, mapped, reply), err);
            check(peer.launched_mapped_down() == (reply && sectors), "unexpected mapped DOWN dispatch");
            check(peer.finish(nullptr, err), err);
        };
        launch(false, false);
        std::vector<float> ref(out.data, out.data + n);
        launch(true, false);
        check(std::memcmp(out.data, ref.data(), n * sizeof(float)) == 0, "mapped input changed a row");
        for (bool mapped : {false, true}) {
            launch(mapped, true);
            check(std::memcmp(out.data, ref.data(), n * sizeof(float)) == 0, "mapped reply changed a row");
        }
        for (int i = 0; i < rows * used; ++i) {
            const float* p = out.data + i * width;
            const bool untouched = std::all_of(p, p + width, [](float v) { return v == -1.f; });
            check(untouched == (kind[i] == 0), "wrong scatter destination");
            check(std::all_of(p, p + width, [](float v) { return std::isfinite(v); }), "non-finite output");
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    const bool sectors = argc == 2 && !std::strcmp(argv[1], "--sectors");
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 77;
    bool ran = false;
    for (int d = count - 1; d >= 0; --d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess ||
            !basalt::core::cuda_cc_peer_compiled(prop.major, prop.minor)) continue;
        try {
            if (sectors && (prop.major != 12 || prop.minor != 0 ||
                            prop.sharedMemPerBlockOptin < basalt::kernels::cpu::sectors::kParity)) continue;
            check(cudaSetDevice(d) == cudaSuccess, "select device");
            run(d, sectors);
            std::printf("peer device %d, sectors %d, mapped DOWN dispatch and rows OK\n", d, int(sectors));
            ran = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "peer_mapped_input_test: %s\n", e.what());
            return 1;
        }
    }
    return ran ? 0 : 77;
}
