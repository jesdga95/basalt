// tests/models/hy4flash/vision_offload_test.cpp - Hy4-flash image encoder on a second card (--vision-gpu):
// the metadata-only resident sizing matches the resident arena, and the resident encoder's rows match the
// host-staged path. GPU test; exits 77 when no card is present.
#include "models/hy4flash/vision_encoder.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include "basalt/platform/clock.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace hy4 = basalt::models::hy4flash;
using namespace basalt;

namespace {

constexpr int E = 1152, F = 4304, LAYERS = 2, EDGE = 24, PROJ = 3072;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("%-52s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

struct Gguf {
    std::string kv, infos;
    std::vector<uint8_t> data;
    int n_kv = 0, n_t = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void kv_str(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++n_kv; }
    void kv_u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++n_kv; }
    void kv_f32(const char* k, float v) { str(kv, k); put<uint32_t>(kv, 6); put(kv, v); ++n_kv; }
    void kv_f32s(const char* k, std::vector<float> v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
        ++n_kv;
    }
    void tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type, const void* p, size_t bytes) {
        str(infos, name); put<uint32_t>(infos, (uint32_t) ne.size());
        for (uint64_t d : ne) put(infos, d);
        put(infos, type); put<uint64_t>(infos, data.size());
        data.insert(data.end(), (const uint8_t*) p, (const uint8_t*) p + bytes);
        data.resize((data.size() + 31) / 32 * 32);
        ++n_t;
    }
    std::string bytes() const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, (uint64_t) n_t); put<uint64_t>(h, (uint64_t) n_kv);
        h += kv; h += infos;
        h.resize((h.size() + 31) / 32 * 32);
        return h + std::string((const char*) data.data(), data.size());
    }
};

uint32_t g_state = 0x12345678u;
std::vector<float> randn(size_t n, float sd) {
    std::vector<float> v(n);
    for (auto& x : v) {
        g_state = g_state * 1664525u + 1013904223u;
        x = ((float) ((g_state >> 8) & 0xffffu) / 65535.f * 2.f - 1.f) * sd;
    }
    return v;
}

void add_f32(Gguf& g, const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    g.tensor(name, ne, 0, v.data(), v.size() * 4);
}
void add_bf16(Gguf& g, const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) b[i] = bf16(v[i]);
    g.tensor(name, ne, 30, b.data(), b.size() * 2);
}

std::string write_gguf(const char* path) {
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", "hy_v4_flash");
    g.kv_u32("clip.vision.image_size", 2048);
    g.kv_u32("clip.vision.patch_size", 16);
    g.kv_u32("clip.vision.embedding_length", E);
    g.kv_u32("clip.vision.feed_forward_length", F);
    g.kv_u32("clip.vision.block_count", LAYERS);
    g.kv_u32("clip.vision.attention.head_count", 16);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    g.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    add_f32(g, "v.patch_embd.weight", {16, 16, 3, E}, randn((size_t) E * 768, 0.03f));
    add_f32(g, "v.patch_embd.bias", {E}, randn(E, 0.02f));
    add_f32(g, "v.position_embd.weight", {E, EDGE * EDGE}, randn((size_t) E * EDGE * EDGE, 0.1f));
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32(g, p + "ln1.weight", {E}, randn(E, 0.1f));
        add_f32(g, p + "ln1.bias", {E}, randn(E, 0.05f));
        add_f32(g, p + "ln2.weight", {E}, randn(E, 0.1f));
        add_f32(g, p + "ln2.bias", {E}, randn(E, 0.05f));
        for (const char* n : {"attn_q", "attn_k", "attn_v"}) {
            add_bf16(g, p + n + ".weight", {E, E}, randn((size_t) E * E, 0.03f));
            add_f32(g, p + n + ".bias", {E}, randn(E, 0.02f));
        }
        add_bf16(g, p + "attn_out.weight", {E, E}, randn((size_t) E * E, 0.03f));
        add_f32(g, p + "attn_out.bias", {E}, randn(E, 0.02f));
        add_bf16(g, p + "ffn_up.weight", {E, F}, randn((size_t) E * F, 0.03f));
        add_f32(g, p + "ffn_up.bias", {F}, randn(F, 0.02f));
        add_bf16(g, p + "ffn_down.weight", {F, E}, randn((size_t) E * F, 0.03f));
        add_f32(g, p + "ffn_down.bias", {E}, randn(E, 0.02f));
    }
    add_f32(g, "mm.pre_norm.weight", {E}, randn(E, 0.1f));
    add_f32(g, "mm.0.weight", {2, 2, E, 4 * E}, randn((size_t) 4 * E * 4 * E, 0.02f));
    add_f32(g, "mm.0.bias", {4 * E}, randn(4 * E, 0.02f));
    add_f32(g, "mm.2.weight", {1, 1, 4 * E, PROJ}, randn((size_t) PROJ * 4 * E, 0.02f));
    add_f32(g, "mm.2.bias", {PROJ}, randn(PROJ, 0.02f));
    add_f32(g, "v.image_newline", {PROJ}, randn(PROJ, 0.5f));
    const std::string b = g.bytes();
    std::FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size()) { std::printf("cannot write %s\n", path); std::exit(2); }
    std::fclose(f);
    return path;
}

}  // namespace


int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("hy4flash_vision_offload_test: no GPU\n");
        return 77;
    }
    (void) cudaGetLastError();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / ("basalt_hy4flash_vision_offload_" + std::to_string((long long) stamp) + ".gguf");
    write_gguf(path.string().c_str());
    const uint64_t file_bytes = std::filesystem::file_size(path);
    const core::FileRange range(path.string(), 0, file_bytes);
    std::string err;

    vision::Mmproj meta, full;
    const bool meta_ok = meta.open_meta(range, err, hy4::kProjector);
    check(meta_ok, "metadata-only Mmproj open" + (meta_ok ? std::string() : ": " + err));
    const bool full_ok = meta_ok && full.open(range, err, hy4::kProjector);
    check(full_ok, "full Mmproj open" + (full_ok ? std::string() : ": " + err));
    if (meta_ok && full_ok) {
        const auto& a = meta.hp();
        const auto& b = full.hp();
        check(a.image_size == b.image_size && a.patch == b.patch && a.embd == b.embd && a.ffn == b.ffn &&
                  a.layers == b.layers && a.heads == b.heads && a.merge == b.merge && a.proj == b.proj,
              "metadata-only open parses the same hyper-parameters");
        const vision::TensorRef* mt = meta.find("v.position_embd.weight");
        const vision::TensorRef* ft = full.find("v.position_embd.weight");
        check(mt && ft && mt->data == nullptr && ft->data != nullptr && mt->ne == ft->ne && mt->type == ft->type,
              "metadata-only tensors carry shapes and no data");
    }

    size_t weights = 0, need = 0;
    const bool sized = hy4::ImageEncoder::resident_sizing(range, PROJ, weights, need, err);
    check(sized && weights > 0 && need > weights, "resident sizing from metadata" + (sized ? std::string() : ": " + err));
    size_t bad_weights = 0, bad_need = 0;
    check(!hy4::ImageEncoder::resident_sizing(range, PROJ + 1, bad_weights, bad_need, err),
          "resident sizing refuses a different projector width");

    hy4::ImageEncoder host, resident;
    const bool host_ok = host.stage(range, PROJ, 0, false, err);
    check(host_ok, "host-staged encoder stages" + (host_ok ? std::string() : ": " + err));
    const bool res_ok = resident.stage(range, PROJ, 0, true, err);
    check(res_ok, "resident encoder stages" + (res_ok ? std::string() : ": " + err));
    check(host.staged() && !host.offloaded() && host.device() == 0, "host encoder reports main-card placement");
    check(resident.staged() && resident.offloaded() && resident.device() == 0, "resident encoder reports offloaded placement");
    if (sized && res_ok) {
        check(resident.weights_bytes() == weights, "resident weights match the planned weights");
        check(resident.device_bytes() + (4ull << 20) == need, "resident arena plus runtime overhead matches the plan");
    }

    hy4::ImagePlan plan;
    if (host_ok && res_ok && hy4::plan_image(64, 64, plan, err)) {
        vision::Image img;
        img.w = 64;
        img.h = 64;
        img.rgb.resize((size_t) 64 * 64 * 3);
        for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = (uint8_t) ((i * 7 + 31) & 0xff);
        std::vector<float> hrows, rrows;
        int hn = 0, rn = 0;
        model::ImageGrid hg{}, rg{};
        const bool hrun = host.encode(img, plan, hrows, hn, hg, err);
        check(hrun, "host encoder runs" + (hrun ? std::string() : ": " + err));
        const bool rrun = resident.encode(img, plan, rrows, rn, rg, err);
        check(rrun, "resident encoder runs" + (rrun ? std::string() : ": " + err));
        if (hrun && rrun) {
            double max_abs = 0;
            for (size_t i = 0; i < std::min(hrows.size(), rrows.size()); ++i)
                max_abs = std::max(max_abs, (double) std::fabs(hrows[i] - rrows[i]));
            check(hn == rn && hg.nx == rg.nx && hg.ny == rg.ny && hrows.size() == rrows.size(), "same output shape");
            check(max_abs <= 1e-4, "resident rows match the host-staged path");
            std::vector<float> again;
            int an = 0;
            model::ImageGrid ag{};
            const bool rerun = resident.encode(img, plan, again, an, ag, err);
            check(rerun && an == rn && again == rrows, "resident encoder is repeatable");
            resident.release();
            check(resident.staged() && resident.offloaded(), "resident release keeps the encoder resident");
        }
    }

    host.release();
    std::filesystem::remove(path);
    if (g_fail) std::printf("hy4flash_vision_offload_test: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}

