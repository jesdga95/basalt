// The shared vision encoder's resident and two-slot streamed placements on synthetic weights at the real widths
// (Qwen, Hy4-flash, and class-token / Inkling 2 towers).
#include "basalt/core/model_file.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace basalt::vision;

namespace {

constexpr int E = 1152, F = 4304, P = 16, H = 16, PROJ = 128;
constexpr int DP = 80;
constexpr size_t kArenaAlign = 256, kBlasWorkspace = 32u << 20;

constexpr size_t arena_up(size_t n) { return (n + kArenaAlign - 1) / kArenaAlign * kArenaAlign; }

// The input and output fit in the feed-forward product and residual buffers, respectively.
constexpr size_t compact_qwen_work(size_t tokens) {
    const size_t n = 4 * tokens;
    return arena_up(n * E * 4) + arena_up(n * F * 4) + arena_up(n * F * 2) +
           arena_up(n * 36 * 2 * 4) + 3 * arena_up((size_t) H * n * DP * 2) + kBlasWorkspace;
}

int failures = 0;
std::mt19937 rng(117);

struct Gguf {
    std::string kv, infos;
    std::vector<uint8_t> data;
    int n_kv = 0, n_t = 0;
    template <class T> static void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void kv_str(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++n_kv; }
    void kv_u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++n_kv; }
    void kv_f32(const char* k, float v) { str(kv, k); put<uint32_t>(kv, 6); put(kv, v); ++n_kv; }
    void kv_f32s(const char* k, const std::vector<float>& v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
        ++n_kv;
    }
    void tensor(const std::string& name, const std::vector<uint64_t>& ne, uint32_t type, const void* p, size_t bytes) {
        str(infos, name); put<uint32_t>(infos, (uint32_t) ne.size());
        for (uint64_t d : ne) put(infos, d);
        put(infos, type); put<uint64_t>(infos, data.size());
        data.insert(data.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + bytes);
        data.resize((data.size() + 31) / 32 * 32);
        ++n_t;
    }
    std::string bytes() const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, n_t); put<uint64_t>(h, n_kv);
        h += kv; h += infos; h.resize((h.size() + 31) / 32 * 32);
        return h + std::string(reinterpret_cast<const char*>(data.data()), data.size());
    }
};

uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

std::vector<float> random_values(size_t n, float sd, float mean = 0.f) {
    std::normal_distribution<float> dist(mean, sd);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void add_f32(Gguf& g, const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    g.tensor(name, ne, 0, v.data(), v.size() * sizeof(float));
}

void add_bf16(Gguf& g, const std::string& name, std::vector<uint64_t> ne, const std::vector<float>& v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) b[i] = bf16(v[i]);
    g.tensor(name, ne, 30, b.data(), b.size() * sizeof(uint16_t));
}

void write_projector(const char* path, int layers) {
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.vision.projector_type", "qwen3vl_merger");
    g.kv_u32("clip.vision.image_size", 768);
    g.kv_u32("clip.vision.patch_size", P);
    g.kv_u32("clip.vision.embedding_length", E);
    g.kv_u32("clip.vision.feed_forward_length", F);
    g.kv_u32("clip.vision.block_count", (uint32_t) layers);
    g.kv_u32("clip.vision.attention.head_count", H);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    g.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    add_f32(g, "v.patch_embd.weight", {P, P, 3, E}, random_values((size_t) E * 768, 0.02f));
    add_f32(g, "v.patch_embd.weight.1", {P, P, 3, E}, random_values((size_t) E * 768, 0.02f));
    add_f32(g, "v.patch_embd.bias", {E}, random_values(E, 0.01f));
    add_f32(g, "v.position_embd.weight", {E, 2304}, random_values((size_t) E * 2304, 0.1f));
    add_f32(g, "v.post_ln.weight", {E}, random_values(E, 0.02f, 1.f));
    add_f32(g, "v.post_ln.bias", {E}, random_values(E, 0.01f));
    add_f32(g, "mm.0.bias", {4 * E}, random_values(4 * E, 0.01f));
    add_f32(g, "mm.2.bias", {PROJ}, random_values(PROJ, 0.01f));
    add_bf16(g, "mm.0.weight", {4 * E, 4 * E}, random_values((size_t) 4 * E * 4 * E, 0.005f));
    add_bf16(g, "mm.2.weight", {4 * E, PROJ}, random_values((size_t) 4 * E * PROJ, 0.005f));
    for (int l = 0; l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32(g, p + "ln1.weight", {E}, random_values(E, 0.02f, 1.f));
        add_f32(g, p + "ln1.bias", {E}, random_values(E, 0.01f));
        add_f32(g, p + "ln2.weight", {E}, random_values(E, 0.02f, 1.f));
        add_f32(g, p + "ln2.bias", {E}, random_values(E, 0.01f));
        add_f32(g, p + "attn_qkv.bias", {3 * E}, random_values(3 * E, 0.01f));
        add_f32(g, p + "attn_out.bias", {E}, random_values(E, 0.01f));
        add_f32(g, p + "ffn_up.bias", {F}, random_values(F, 0.01f));
        add_f32(g, p + "ffn_down.bias", {E}, random_values(E, 0.01f));
        add_bf16(g, p + "attn_qkv.weight", {E, 3 * E}, random_values((size_t) 3 * E * E, 0.005f));
        add_bf16(g, p + "attn_out.weight", {E, E}, random_values((size_t) E * E, 0.005f));
        add_bf16(g, p + "ffn_up.weight", {E, F}, random_values((size_t) F * E, 0.005f));
        add_bf16(g, p + "ffn_down.weight", {F, E}, random_values((size_t) E * F, 0.005f));
    }
    const std::string bytes = g.bytes();
    std::FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) std::exit(2);
    std::fclose(f);
}

void compare_cpu(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    if (got.size() != ref.size() || got.empty()) { ++failures; return; }
    double max_abs = 0, max_rel = 0, d2 = 0, r2 = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::abs((double) got[i] - ref[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(std::abs((double) ref[i]), 1e-6));
        d2 += d * d;
        r2 += (double) ref[i] * ref[i];
    }
    const double rel_l2 = std::sqrt(d2 / std::max(r2, 1e-300));
    std::printf("%s CPU max_abs=%.4e max_rel=%.4e rel_l2=%.4e\n", label, max_abs, max_rel, rel_l2);
    failures += !(std::isfinite(max_abs) && std::isfinite(max_rel) && rel_l2 <= 1e-1);
}

bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct TempFile {
    std::filesystem::path directory;
    std::filesystem::path path;
    TempFile() {
        std::random_device rd;
        do {
            directory = std::filesystem::temp_directory_path() /
                        ("basalt-vision-layer-" + std::to_string(rd()) + "-" + std::to_string(rd()));
        } while (!std::filesystem::create_directory(directory));
        path = directory / "fixture.gguf";
    }
    ~TempFile() { std::error_code ignored; std::filesystem::remove_all(directory, ignored); }
};

struct DeviceBuffer {
    void* p = nullptr;
    ~DeviceBuffer() { if (p) cudaFree(p); }
    bool allocate(size_t bytes) { return cudaMalloc(&p, bytes) == cudaSuccess; }
};

double time_ms(CudaEncoder& enc, const std::vector<float>& patches, Size canvas) {
    std::vector<float> out;
    if (!enc.encode(patches, canvas, out)) return -1;
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i)
        if (!enc.encode(patches, canvas, out)) return -1;
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / 3;
}

int run_case(int layers) {
    TempFile fixture;
    write_projector(fixture.path.string().c_str(), layers);
    std::string err;
    Mmproj mp;
    if (!mp.open(basalt::core::FileRange(fixture.path.string()), err)) return 2;
    CpuEncoder cpu;
    DeviceBuffer a, b, c;
    CudaEncoder resident, streamed, fallback;
    fallback.set_fail_pinned_weights(true);
    if (!cpu.init(mp, 4, true, false, err) || !resident.stage(mp, true, err) ||
        !streamed.stage(mp, true, err, true) || !fallback.stage(mp, true, err, true) ||
        !resident.create(err) || !streamed.create(err) || !fallback.create(err)) {
        std::printf("setup failed: %s\n", err.c_str());
        return 2;
    }
    if (!streamed.weights_pinned()) {
        std::printf("SKIP: page-locked memory unavailable; cannot exercise layer streaming\n");
        return 77;
    }
    constexpr int max_tokens = 64;
    const size_t full_bytes = resident.arena_bytes(max_tokens);
    const size_t minimum_bytes = streamed.arena_bytes(max_tokens);
    const size_t streamed_full_bytes = streamed.resident_arena_bytes(max_tokens);
    const size_t fallback_bytes = fallback.arena_bytes(max_tokens);
    failures += !(minimum_bytes < full_bytes && streamed_full_bytes == full_bytes);
    failures += fallback.weights_pinned() || fallback_bytes != full_bytes;
    // The full resident region is exactly its weights and the compact Qwen work image: no separate patch-input or
    // final-output block remains. This catches either alias being restored or an unrelated buffer being dropped.
    failures += full_bytes != resident.weights_bytes() + compact_qwen_work(max_tokens);
    if (!a.allocate(full_bytes) || !b.allocate(full_bytes) || !c.allocate(fallback_bytes)) return 2;
    if (streamed.attach(b.p, minimum_bytes - 1, max_tokens, err)) ++failures;
    err.clear();
    if (!resident.attach(a.p, full_bytes, max_tokens, err) || !streamed.attach(b.p, minimum_bytes, max_tokens, err) ||
        !fallback.attach(c.p, fallback_bytes, max_tokens, err)) {
        std::printf("attach failed: %s\n", err.c_str());
        return 2;
    }
    failures += !streamed.layers_streamed() || resident.layers_streamed() || fallback.layers_streamed();
    const Size exact{256, 256};   // 256 patches / 4: exactly max_tokens merged rows
    const int exact_patches = exact.w / P * (exact.h / P);
    std::vector<float> exact_input = random_values((size_t) exact_patches * 768, 0.2f), cpu_out, full, two_slot, pageable;
    if (!cpu.encode(exact_input, exact, cpu_out) || !resident.encode(exact_input, exact, full) ||
        !streamed.encode(exact_input, exact, two_slot) || !fallback.encode(exact_input, exact, pageable)) return 2;
    failures += !bitwise(full, two_slot) || !bitwise(full, pageable);
    compare_cpu(two_slot, cpu_out, "still exact-max");
    if (layers == 5) {
        bool saw_post = false, saw_out = false;
        std::vector<float> tapped;
        const TapFn tap = [&](const std::string& name, const float*, size_t n) {
            if (name == "post_ln") saw_post = n == (size_t) exact_patches * E;
            if (name == "out") saw_out = n == (size_t) max_tokens * PROJ;
        };
        if (!resident.encode(exact_input, exact, tapped, tap)) return 2;
        failures += !saw_post || !saw_out || !bitwise(full, tapped);
    }
    const Size video_canvas{128, 64};
    const int video_patches = video_canvas.w / P * (video_canvas.h / P);
    std::vector<float> video = random_values((size_t) video_patches * 1536, 0.2f), video_full, video_streamed;
    if (!resident.encode(video, video_canvas, video_full) || !streamed.encode(video, video_canvas, video_streamed)) return 2;
    failures += !bitwise(video_full, video_streamed);
    const Size bench_canvas{64, 64};
    std::vector<float> bench = random_values((size_t) 16 * 768, 0.2f);
    const double resident_ms = time_ms(resident, bench, bench_canvas);
    const double streamed_ms = time_ms(streamed, bench, bench_canvas);
    failures += !(resident_ms > 0 && streamed_ms > 0);
    std::printf("layers=%d resident=%.3f ms streamed=%.3f ms minimum=%zu resident_bytes=%zu\n",
                layers, resident_ms, streamed_ms, minimum_bytes, full_bytes);
    streamed.detach();
    // The last byte of the resident region changes weight placement only.
    if (!streamed.attach(b.p, streamed_full_bytes - 1, max_tokens, err) || !streamed.layers_streamed()) return 2;
    std::vector<float> near_resident;
    if (!streamed.encode(exact_input, exact, near_resident) || !bitwise(full, near_resident)) return 1;
    streamed.detach();
    if (!streamed.attach(b.p, streamed_full_bytes, max_tokens, err) || streamed.layers_streamed()) return 2;
    std::vector<float> reattached;
    if (!streamed.encode(exact_input, exact, reattached)) return 2;
    failures += !bitwise(full, reattached);
    streamed.detach(); fallback.detach(); resident.detach();
    return failures ? 1 : 0;
}

void write_hy4_projector(const char* path, int layers) {
    constexpr int EDGE = 24;
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", "hy_v4_flash");
    g.kv_u32("clip.vision.image_size", 2048);
    g.kv_u32("clip.vision.patch_size", P);
    g.kv_u32("clip.vision.embedding_length", E);
    g.kv_u32("clip.vision.feed_forward_length", F);
    g.kv_u32("clip.vision.block_count", (uint32_t) layers);
    g.kv_u32("clip.vision.attention.head_count", H);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    g.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    add_f32(g, "v.patch_embd.weight", {P, P, 3, E}, random_values((size_t) E * 768, 0.02f));
    add_f32(g, "v.patch_embd.bias", {E}, random_values(E, 0.01f));
    add_f32(g, "v.position_embd.weight", {E, EDGE * EDGE}, random_values((size_t) E * EDGE * EDGE, 0.1f));
    add_f32(g, "mm.pre_norm.weight", {E}, random_values(E, 0.02f, 1.f));
    add_f32(g, "mm.0.weight", {2, 2, E, 4 * E}, random_values((size_t) 4 * E * 4 * E, 0.005f));
    add_f32(g, "mm.0.bias", {4 * E}, random_values(4 * E, 0.01f));
    add_f32(g, "mm.2.weight", {1, 1, 4 * E, PROJ}, random_values((size_t) PROJ * 4 * E, 0.005f));
    add_f32(g, "mm.2.bias", {PROJ}, random_values(PROJ, 0.01f));
    add_f32(g, "v.image_newline", {PROJ}, random_values(PROJ, 0.2f));
    for (int l = 0; l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32(g, p + "ln1.weight", {E}, random_values(E, 0.02f, 1.f));
        add_f32(g, p + "ln1.bias", {E}, random_values(E, 0.01f));
        add_f32(g, p + "ln2.weight", {E}, random_values(E, 0.02f, 1.f));
        add_f32(g, p + "ln2.bias", {E}, random_values(E, 0.01f));
        for (const char* n : {"attn_q", "attn_k", "attn_v"}) {
            add_bf16(g, p + n + ".weight", {E, E}, random_values((size_t) E * E, 0.005f));
            add_f32(g, p + n + ".bias", {E}, random_values(E, 0.01f));
        }
        add_bf16(g, p + "attn_out.weight", {E, E}, random_values((size_t) E * E, 0.005f));
        add_f32(g, p + "attn_out.bias", {E}, random_values(E, 0.01f));
        add_bf16(g, p + "ffn_up.weight", {E, F}, random_values((size_t) F * E, 0.005f));
        add_f32(g, p + "ffn_up.bias", {F}, random_values(F, 0.01f));
        add_bf16(g, p + "ffn_down.weight", {F, E}, random_values((size_t) E * F, 0.005f));
        add_f32(g, p + "ffn_down.bias", {E}, random_values(E, 0.01f));
    }
    const std::string bytes = g.bytes();
    std::FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) std::exit(2);
    std::fclose(f);
}

void write_cls_projector(const char* path, int layers) {
    constexpr int CE = 1024, CF = 4096, CP = 20, EDGE = 16;
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.vision.projector_type", "class_token_test");
    g.kv_u32("clip.vision.image_size", EDGE * CP);
    g.kv_u32("clip.vision.patch_size", CP);
    g.kv_u32("clip.vision.embedding_length", CE);
    g.kv_u32("clip.vision.feed_forward_length", CF);
    g.kv_u32("clip.vision.block_count", (uint32_t) layers);
    g.kv_u32("clip.vision.attention.head_count", H);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    g.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    add_f32(g, "v.class_embd", {CE}, random_values(CE, 0.1f));
    add_f32(g, "v.class_position_embd.weight", {CE}, random_values(CE, 0.1f));
    add_f32(g, "v.patch_embd.weight", {CP, CP, 3, CE}, random_values((size_t) CE * 3 * CP * CP, 0.02f));
    add_f32(g, "v.position_embd.weight", {CE, EDGE * EDGE}, random_values((size_t) CE * EDGE * EDGE, 0.1f));
    add_f32(g, "v.pre_ln.weight", {CE}, random_values(CE, 0.02f, 1.f));
    add_f32(g, "v.pre_ln.bias", {CE}, random_values(CE, 0.01f));
    add_bf16(g, "mm.1.weight", {4 * CE, 4 * CE}, random_values((size_t) 4 * CE * 4 * CE, 0.005f));
    add_bf16(g, "mm.2.weight", {4 * CE, PROJ}, random_values((size_t) PROJ * 4 * CE, 0.005f));
    for (int l = 0; l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32(g, p + "ln1.weight", {CE}, random_values(CE, 0.02f, 1.f));
        add_f32(g, p + "ln1.bias", {CE}, random_values(CE, 0.01f));
        add_f32(g, p + "ln2.weight", {CE}, random_values(CE, 0.02f, 1.f));
        add_f32(g, p + "ln2.bias", {CE}, random_values(CE, 0.01f));
        add_f32(g, p + "ls1.weight", {CE}, random_values(CE, 0.02f, 0.1f));
        add_f32(g, p + "ls2.weight", {CE}, random_values(CE, 0.02f, 0.1f));
        for (const char* n : {"attn_q", "attn_k", "attn_v"}) {
            add_bf16(g, p + n + ".weight", {CE, CE}, random_values((size_t) CE * CE, 0.005f));
            add_f32(g, p + n + ".bias", {CE}, random_values(CE, 0.01f));
        }
        add_bf16(g, p + "attn_out.weight", {CE, CE}, random_values((size_t) CE * CE, 0.005f));
        add_f32(g, p + "attn_out.bias", {CE}, random_values(CE, 0.01f));
        add_bf16(g, p + "ffn_up.weight", {CE, CF}, random_values((size_t) CF * CE, 0.005f));
        add_f32(g, p + "ffn_up.bias", {CF}, random_values(CF, 0.01f));
        add_bf16(g, p + "ffn_down.weight", {CF, CE}, random_values((size_t) CE * CF, 0.005f));
        add_f32(g, p + "ffn_down.bias", {CE}, random_values(CE, 0.01f));
    }
    const std::string bytes = g.bytes();
    std::FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) std::exit(2);
    std::fclose(f);
}

int run_hy4_case(int layers) {
    TempFile fixture;
    write_hy4_projector(fixture.path.string().c_str(), layers);
    std::string err;
    Mmproj mp;
    if (!mp.open(basalt::core::FileRange(fixture.path.string()), err, "hy_v4_flash")) return 2;
    CpuEncoder cpu;
    DeviceBuffer a, b, c;
    CudaEncoder resident, streamed, fallback;
    fallback.set_fail_pinned_weights(true);
    if (!cpu.init(mp, 4, true, false, err) || !resident.stage(mp, true, err) ||
        !streamed.stage(mp, true, err, true) || !fallback.stage(mp, true, err, true) ||
        !resident.create(err) || !streamed.create(err) || !fallback.create(err)) {
        std::printf("hy4 setup failed: %s\n", err.c_str());
        return 2;
    }
    if (!streamed.weights_pinned()) return 77;
    constexpr int max_tokens = 36;
    const size_t full_bytes = resident.arena_bytes(max_tokens);
    const size_t minimum_bytes = streamed.arena_bytes(max_tokens);
    const size_t fallback_bytes = fallback.arena_bytes(max_tokens);
    failures += !(minimum_bytes < full_bytes && streamed.resident_arena_bytes(max_tokens) == full_bytes);
    failures += fallback.weights_pinned() || fallback_bytes != full_bytes;
    if (!a.allocate(full_bytes) || !b.allocate(full_bytes) || !c.allocate(fallback_bytes)) return 2;
    if (streamed.attach(b.p, minimum_bytes - 1, max_tokens, err)) ++failures;
    err.clear();
    if (!resident.attach(a.p, full_bytes, max_tokens, err) || !streamed.attach(b.p, minimum_bytes, max_tokens, err) ||
        !fallback.attach(c.p, fallback_bytes, max_tokens, err)) {
        std::printf("hy4 attach failed: %s\n", err.c_str());
        return 2;
    }
    failures += !streamed.layers_streamed() || resident.layers_streamed() || fallback.layers_streamed();
    const Size canvas{192, 128};   // 12 x 8 patches = 24 merged tokens
    std::vector<float> input = random_values((size_t) (canvas.w / P) * (canvas.h / P) * 768, 0.2f);
    std::vector<float> cpu_out, full, two_slot, two_slot2, pageable;
    if (!cpu.encode(input, canvas, cpu_out) || !resident.encode(input, canvas, full) ||
        !streamed.encode(input, canvas, two_slot) || !streamed.encode(input, canvas, two_slot2) ||
        !fallback.encode(input, canvas, pageable)) return 2;
    failures += !bitwise(full, two_slot) || !bitwise(full, two_slot2) || !bitwise(full, pageable);
    compare_cpu(two_slot, cpu_out, "hy4 streamed");
    streamed.detach();
    if (!streamed.attach(b.p, full_bytes - 1, max_tokens, err) || !streamed.layers_streamed()) return 2;
    std::vector<float> near_res, full_res;
    if (!streamed.encode(input, canvas, near_res) || !bitwise(full, near_res)) return 1;
    streamed.detach();
    if (!streamed.attach(b.p, full_bytes, max_tokens, err) || streamed.layers_streamed()) return 2;
    if (!streamed.encode(input, canvas, full_res) || !bitwise(full, full_res)) return 1;
    std::printf("hy4 layers=%d minimum=%zu resident=%zu\n", layers, minimum_bytes, full_bytes);
    streamed.detach(); fallback.detach(); resident.detach();
    return failures ? 1 : 0;
}

int run_cls_case(int layers) {
    TempFile fixture;
    write_cls_projector(fixture.path.string().c_str(), layers);
    std::string err;
    Mmproj mp;
    if (!mp.open(basalt::core::FileRange(fixture.path.string()), err, "class_token_test")) return 2;
    CpuEncoder cpu;
    DeviceBuffer a, b, c, d;
    CudaEncoder resident, streamed, shared, fallback;
    fallback.set_fail_pinned_weights(true);
    if (!cpu.init(mp, 4, true, false, err) || !resident.stage(mp, true, err) ||
        !streamed.stage(mp, true, err, true) || !shared.share_stage(streamed, err) ||
        !fallback.stage(mp, true, err, true) ||
        !resident.create(err) || !streamed.create(err) || !shared.create(err) || !fallback.create(err)) {
        std::printf("cls setup failed: %s\n", err.c_str());
        return 2;
    }
    if (!streamed.weights_pinned()) return 77;
    constexpr int max_tokens = 36;
    const size_t full_bytes = resident.arena_bytes(max_tokens);
    const size_t minimum_bytes = streamed.arena_bytes(max_tokens);
    const size_t fallback_bytes = fallback.arena_bytes(max_tokens);
    failures += !(minimum_bytes < full_bytes && streamed.resident_arena_bytes(max_tokens) == full_bytes);
    failures += shared.arena_bytes(max_tokens) != minimum_bytes;
    failures += fallback.weights_pinned() || fallback_bytes != full_bytes;
    if (!a.allocate(full_bytes) || !b.allocate(full_bytes) || !c.allocate(fallback_bytes) || !d.allocate(minimum_bytes)) return 2;
    if (streamed.attach(b.p, minimum_bytes - 1, max_tokens, err)) ++failures;
    err.clear();
    if (!resident.attach(a.p, full_bytes, max_tokens, err) || !streamed.attach(b.p, minimum_bytes, max_tokens, err) ||
        !shared.attach(d.p, minimum_bytes, max_tokens, err) || !fallback.attach(c.p, fallback_bytes, max_tokens, err)) {
        std::printf("cls attach failed: %s\n", err.c_str());
        return 2;
    }
    failures += !streamed.layers_streamed() || !shared.layers_streamed() || resident.layers_streamed() || fallback.layers_streamed();
    Image img;
    img.w = 197; img.h = 123;
    img.rgb.resize((size_t) img.w * img.h * 3);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (uint8_t& px : img.rgb) px = (uint8_t) byte_dist(rng);
    std::vector<float> cpu_out, full, two_slot, two_slot2, shared_out, pageable;
    if (!cpu.encode_padded(img, cpu_out) || !resident.encode_padded(img, full) ||
        !streamed.encode_padded(img, two_slot) || !streamed.encode_padded(img, two_slot2) ||
        !shared.encode_padded(img, shared_out) || !fallback.encode_padded(img, pageable)) return 2;
    failures += !bitwise(full, two_slot) || !bitwise(full, two_slot2) || !bitwise(full, shared_out) || !bitwise(full, pageable);
    compare_cpu(two_slot, cpu_out, "cls streamed");
    streamed.detach();
    if (!streamed.attach(b.p, full_bytes - 1, max_tokens, err) || !streamed.layers_streamed()) return 2;
    std::vector<float> near_res, full_res;
    if (!streamed.encode_padded(img, near_res) || !bitwise(full, near_res)) return 1;
    streamed.detach();
    if (!streamed.attach(b.p, full_bytes, max_tokens, err) || streamed.layers_streamed()) return 2;
    if (!streamed.encode_padded(img, full_res) || !bitwise(full, full_res)) return 1;
    std::printf("cls layers=%d minimum=%zu resident=%zu\n", layers, minimum_bytes, full_bytes);
    streamed.detach(); shared.detach(); fallback.detach(); resident.detach();
    return failures ? 1 : 0;
}

}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess) return 77;
    const int odd = run_case(5);
    if (odd == 77) return 77;
    if (odd != 0) return odd;
    if (const int even = run_case(4); even != 0) return even;
    if (const int hy5 = run_hy4_case(5); hy5 != 0) return hy5;
    if (const int hy4 = run_hy4_case(4); hy4 != 0) return hy4;
    if (const int cls5 = run_cls_case(5); cls5 != 0) return cls5;
    return run_cls_case(4);
}
