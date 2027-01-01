// tests/models/mistral5/vision_offload_test.cpp - a synthetic image encoder staged in page-locked RAM and resident in
// VRAM give the same rows; the resident path keeps its own stream, cuBLAS handle, region and warmup. Needs a GPU; exits
// 77 without one.
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "fail", what.c_str());
    if (!ok) ++failures;
}

uint16_t to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u = (u + 0x7fffu + lsb) >> 16;
    return (uint16_t) u;
}

struct Builder {
    std::vector<uint8_t> bytes;
    std::map<std::string, TensorRef> tensors;
    uint32_t state = 0x12345678u;

    float next() {
        state = state * 1664525u + 1013904223u;
        return (float) ((state >> 8) & 0xffffu) / 65535.f * 2.f - 1.f;
    }
    void add(const std::string& name, int type, uint64_t count, float scale, bool unit = false) {
        const uint64_t elem = type == 0 ? 4 : 2;
        TensorRef t;
        t.name = name;
        t.type = type;
        t.offset = (bytes.size() + 255) & ~uint64_t(255);
        t.bytes = count * elem;
        bytes.resize((size_t) (t.offset + t.bytes), 0);
        uint8_t* dst = bytes.data() + t.offset;
        for (uint64_t i = 0; i < count; ++i) {
            const float v = unit ? (1.f + 0.01f * next()) : scale * next();
            if (type == 0) std::memcpy(dst + i * 4, &v, 4);
            else {
                const uint16_t b = to_bf16(v);
                std::memcpy(dst + i * 2, &b, 2);
            }
        }
        tensors[name] = std::move(t);
    }
};

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("mistral5_vision_offload_test: no GPU\n");
        return 77;
    }
    (void) cudaGetLastError();

    Geometry g;
    g.vision = true;
    g.v_layers = 1;
    g.v_width = 256;
    g.v_ff = 64;
    g.v_heads = 2;   // head dim 128, the tower's width
    g.v_patch = 14;
    g.v_merge = 2;
    g.v_image = 56;
    g.v_theta = 10000.f;
    g.rms_eps = 1e-5f;
    g.n_embd = 32;

    const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd;
    const uint64_t pp = 3ull * g.v_patch * g.v_patch;
    Builder b;
    b.add("v.patch_embd", 30, W * pp, 0.02f);
    b.add("v.ln_pre", 0, W, 0.f, true);
    b.add("v.pre_proj_norm", 0, W, 0.f, true);
    b.add("v.merger", 30, W * W * 4, 0.01f);
    b.add("v.adapter_in", 30, E * W, 0.01f);
    b.add("v.adapter_out", 30, E * E, 0.01f);
    b.add("v.blk.0.attn_qkv", 30, 3 * W * W, 0.01f);
    b.add("v.blk.0.attn_out", 30, W * W, 0.01f);
    b.add("v.blk.0.ffn_gate_up", 30, 2 * F * W, 0.01f);
    b.add("v.blk.0.ffn_down", 30, W * F, 0.01f);
    b.add("v.blk.0.attn_norm", 0, W, 0.f, true);
    b.add("v.blk.0.ffn_norm", 0, W, 0.f, true);

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("basalt_mistral5_vision_test_" +
         std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    {
        std::FILE* f = basalt::platform::open_file_utf8(path.string(), "wb");
        if (!f) {
            std::printf("fail temp pack file\n");
            return 1;
        }
        const bool wrote = std::fwrite(b.bytes.data(), 1, b.bytes.size(), f) == b.bytes.size();
        std::fclose(f);
        if (!wrote) {
            std::printf("fail temp pack write\n");
            std::filesystem::remove(path);
            return 1;
        }
    }
    Pack pack;
    pack.geo = g;
    pack.tensors = std::move(b.tensors);
    const int fd = basalt::platform::open_fd_utf8(path.string());

    ImageEncoder host, resident;
    std::string err;
    const bool host_ok = host.stage(pack, fd, err, 0, false);
    check(host_ok, "host encoder stages" + (host_ok ? std::string() : ": " + err));
    const bool res_ok = resident.stage(pack, fd, err, 0, true);
    check(res_ok, "resident encoder stages with warmup" + (res_ok ? std::string() : ": " + err));
    check(host.staged() && !host.offloaded() && host.device() == 0, "host encoder reports main-card placement");
    check(resident.staged() && resident.offloaded() && resident.device() == 0, "resident encoder reports offloaded placement");

    if (host_ok && res_ok) {
        ImagePlan p;
        p.cols = 2;
        p.rows = 2;
        std::vector<float> planar((size_t) 3 * p.w() * p.h());
        for (size_t i = 0; i < planar.size(); ++i) planar[i] = 0.25f * std::sin((float) i * 0.017f);
        std::vector<float> hrows, rrows;
        std::string herr, rerr;
        const bool hrun = host.run(planar, p, hrows, herr);
        const bool rrun = resident.run(planar, p, rrows, rerr);
        check(hrun, "host encoder runs" + (hrun ? std::string() : ": " + herr));
        check(rrun, "resident encoder runs after warmup" + (rrun ? std::string() : ": " + rerr));
        if (hrun && rrun) {
            check(hrows.size() == rrows.size() && hrows.size() == (size_t) 4 * E, "same output shape");
            double max_abs = 0, max_ref = 0;
            for (size_t i = 0; i < std::min(hrows.size(), rrows.size()); ++i) {
                max_abs = std::max(max_abs, (double) std::fabs(hrows[i] - rrows[i]));
                max_ref = std::max(max_ref, (double) std::fabs(hrows[i]));
            }
            std::printf("resident vs host: max abs %.3g (max ref %.3g)\n", max_abs, max_ref);
            check(max_abs <= 1e-4, "resident encoder rows match the host-staged path");
        }
        std::vector<float> again;
        std::string aerr;
        const bool rerun = resident.run(planar, p, again, aerr);
        check(rerun && again.size() == rrows.size() && again == rrows, "resident encoder is repeatable");
    }

    basalt::platform::close_fd(fd);
    std::filesystem::remove(path);
    if (failures) std::printf("mistral5_vision_offload_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
