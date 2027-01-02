// src/models/mistral5/vision_test.cpp - a picture's plan and preprocessing against mistral_common 1.13.1's ImageEncoder
// (its cell grid, its block of tokens, and the processed array's sums and three sampled values) for three synthetic
// pictures: one upscaled to its cells, one within the limit, one shrunk to 1,540 pixels.
#include "basalt/core/cuda_error.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "models/mistral5/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

basalt::vision::Image synth(int w, int h) {
    basalt::vision::Image im;
    im.w = w;
    im.h = h;
    im.rgb.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = im.rgb.data() + ((size_t) y * w + x) * 3;
            p[0] = (uint8_t) ((x * 7 + y * 3) % 256);
            p[1] = (uint8_t) ((x * x + 5 * y) % 256);
            p[2] = (uint8_t) (((x ^ y) * 11) % 256);
        }
    return im;
}

struct Want {
    int w, h, ph, pw, tokens;
    double sum, abs, s0, s1, s2;
};

bool test_weights() {
    // Includes both halfway cases at the bottom of the scaled FP16 range, signed zeros and its largest normal binade.
    std::vector<uint16_t> w = {0, 0x8000, 0x2c00, 0xac80, 0x2cc0, 0x3f80, 0xbf80, 0x4044};
    const std::vector<uint16_t> want = {0, 0x8000, 0, 0x8001, 2, 0x7400, 0xf400, 0x7a20};
    float scale = 0.f;
    if (!stage_vision_weights(w.data(), w.size(), scale) || scale != std::ldexp(1.f, -14) || w != want) return false;
    uint16_t peak = 0xff7f;
    if (!stage_vision_weights(&peak, 1, scale) || scale != std::ldexp(1.f, 112) || peak != 0xfbf8) return false;
    uint16_t tiny = 0x3380;
    if (!stage_vision_weights(&tiny, 1, scale) || scale != std::ldexp(1.f, -24) || tiny != 0x3c00) return false;
    // Both signs, a small weight in the middle and a peak in the tail. All blocks must use the same scale.
    std::vector<uint16_t> mixed(2051, 0x3f80), converted(2051, 0x7400);
    mixed[7] = 0xbf80;
    converted[7] = 0xf400;
    mixed[1200] = 0x2cc0;
    converted[1200] = 2;
    mixed.back() = 0x4044;
    converted.back() = 0x7a20;
    if (!stage_vision_weights(mixed.data(), mixed.size(), scale) || mixed != converted) return false;
    for (uint16_t bad : {0x7f80, 0xff80, 0x7fc0}) {
        if (stage_vision_weights(&bad, 1, scale)) return false;
    }
    return true;
}

enum class FullStage { Ok, RefusedPinnedRing, RefusedPageable, Fail };

FullStage classify_full_stage(bool stage_ok, bool full_refused, bool pinned,
                              uint64_t bytes, uint64_t full_b, uint64_t ring_b) {
    if (!stage_ok) return FullStage::Fail;
    if (!full_refused && pinned && bytes == full_b) return FullStage::Ok;
    if (full_refused && bytes == ring_b) return pinned ? FullStage::RefusedPinnedRing : FullStage::RefusedPageable;
    return FullStage::Fail;
}

Geometry small_vision_geo() {
    Geometry g;
    g.vision = true;
    // The shared attention tile consumes 128 columns per head, and packs require a multiple of 256.
    g.n_embd = g.v_width = 256; g.v_ff = 128; g.v_heads = 2;
    g.v_patch = 14; g.v_merge = 2; g.v_image = 56; g.v_layers = 3;
    return g;
}

int weights_fallback_cpu_case() {
    int fail = 0;
    auto check = [&](bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); fail += !ok; };
    uint8_t* ptr = nullptr; bool pinned = true; std::string err;
    check(!alloc_staged_weights(ptr, pinned, 0, err) && !ptr && !pinned, "zero-byte staging fails cleanly");
    pinned = true;
    check(free_staged_weights(ptr, pinned) == (int) cudaSuccess && !ptr && !pinned, "free_staged_weights handles null");
    for (const int sim : {(int) cudaErrorMemoryAllocation, (int) cudaErrorOperatingSystem, (int) cudaErrorNotSupported}) {
        pinned = true; err.clear();
        bool ok = alloc_staged_weights(ptr, pinned, 8192, err, sim) && ptr && !pinned && ((uintptr_t) ptr % 4096) == 0;
        if (ok) { ptr[0] = 0x5a; ptr[8191] = 0xa5; ok = ptr[0] == 0x5a && ptr[8191] == 0xa5; }
        const bool freed = free_staged_weights(ptr, pinned) == (int) cudaSuccess && !ptr && !pinned;
        check(ok && freed, "pin refusal falls back to 4 KiB-aligned pageable RAM");
    }
    for (const int sim : {(int) cudaErrorInvalidValue, (int) cudaErrorNoDevice}) {
        pinned = true; err.clear();
        check(!alloc_staged_weights(ptr, pinned, 8192, err, sim) && !ptr && !pinned &&
              err.find(basalt::core::cuda_error_text(static_cast<cudaError_t>(sim))) != std::string::npos,
              "non-pin CUDA error propagates without fallback");
    }
    const Geometry g = small_vision_geo();
    const uint64_t fb = ImageEncoder::staged_bytes_full(g), rb = ImageEncoder::staged_bytes_ring(g);
    struct Case { bool ok, fr, pin; uint64_t b; FullStage want; };
    bool cls_ok = fb > rb;
    for (const Case& c : {Case{true, false, true, fb, FullStage::Ok}, {true, true, true, rb, FullStage::RefusedPinnedRing},
                          {true, true, false, rb, FullStage::RefusedPageable}, {true, false, true, rb, FullStage::Fail},
                          {true, false, false, rb, FullStage::Fail}, {false, true, true, rb, FullStage::Fail},
                          {true, true, true, fb, FullStage::Fail}, {true, false, false, fb, FullStage::Fail}})
        cls_ok &= classify_full_stage(c.ok, c.fr, c.pin, c.b, fb, rb) == c.want;
    check(cls_ok, "full-pin outcome classifier distinguishes refusal from skipped full attempt");
    ImageEncoder enc;
    check(!enc.staged() && !enc.weights_pinned() && !enc.full_pin_refused(), "unstaged encoder reports unpinned weights");
    return fail;
}

int pageable_fallback_gpu_case() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("mistral5_vision_fallback_gpu_test: SKIP (no CUDA GPU)\n"); return 77; }
    Pack pack;
    pack.geo = small_vision_geo();
    const Geometry& g = pack.geo;
    const uint64_t W = g.v_width, F = g.v_ff, E = g.n_embd, pp = 3ull * g.v_patch * g.v_patch;
    const uint64_t bf16 = std::max(W * pp * 2, W * W * 8) + 1024; // patch or merger, plus tensor offsets
    std::vector<uint16_t> weights(bf16 / 2);
    for (uint32_t i = 0, s = 1; i < weights.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        weights[i] = static_cast<uint16_t>(((s & 1u) ? 0xbd00u : 0x3d00u) | ((s >> 8) & 0x3fu));
    }
    const std::vector<float> norms(W, 1.f);
    struct Spec { const char* name; int type; uint64_t off, bytes; };
    for (const Spec& s : {Spec{"v.patch_embd", kTypeBF16, 0, W * pp * 2}, {"v.ln_pre", kTypeF32, bf16, W * 4},
                          {"v.pre_proj_norm", kTypeF32, bf16, W * 4}, {"v.merger", kTypeBF16, 64, W * W * 8},
                          {"v.adapter_in", kTypeBF16, 128, E * W * 2}, {"v.adapter_out", kTypeBF16, 192, E * E * 2}})
        pack.tensors[s.name] = {s.name, s.type, {}, s.off, s.bytes};
    for (int l = 0; l < g.v_layers; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        for (const Spec& s : {Spec{"attn_qkv", kTypeBF16, 0, 6 * W * W}, {"attn_out", kTypeBF16, 32, 2 * W * W},
                              {"ffn_gate_up", kTypeBF16, 64, 4 * F * W}, {"ffn_down", kTypeBF16, 96, 2 * W * F},
                              {"attn_norm", kTypeF32, bf16, 4 * W}, {"ffn_norm", kTypeF32, bf16, 4 * W}})
            pack.tensors[pfx + s.name] = {pfx + s.name, s.type, {}, s.type == kTypeF32 ? s.off : s.off + (uint64_t) l * 256, s.bytes};
    }
    struct Guard {
        int fd = -1; std::string p;
        ~Guard() { if (fd >= 0) basalt::platform::close_fd(fd); if (!p.empty()) (void) basalt::platform::remove_file(p); }
    } tmp;
    std::FILE* f = nullptr;
    for (int n = 0; n < 32 && !f; ++n) {
        const std::string cand = basalt::platform::temp_dir() + "/basalt_mistral5_vision_" + std::to_string((long long) basalt::platform::process_id()) + "_" + std::to_string(n) + ".bin";
        if ((f = basalt::platform::open_file_utf8(cand, "wbx")) != nullptr) tmp.p = cand;
    }
    bool wrote = f && std::fwrite(weights.data(), 2, weights.size(), f) == weights.size() &&
                 std::fwrite(norms.data(), 4, norms.size(), f) == norms.size();
    if (f && std::fclose(f) != 0) wrote = false;
    if (!wrote || (tmp.fd = basalt::platform::open_fd_utf8(tmp.p)) < 0) return 1;
    const ImagePlan p = plan_image(56, 56, g.v_image);
    const uint64_t fb = ImageEncoder::staged_bytes_full(g), rb = ImageEncoder::staged_bytes_ring(g);
    std::vector<float> planar, got_page;
    preprocess(synth(56, 56), p, planar);
    int fail = 0;
    bool full_refused = false, ring_refused = false;
    auto try_stage = [&](bool fail_pin, uint64_t gib, ImageEncoder& enc, std::string& err) {
        basalt::platform::HostMemory hm{};
        hm.host_available = hm.host_pinnable = hm.available = hm.pinnable = gib << 30;
        enc.set_fail_pinned_weights(fail_pin);
        const bool staged = enc.stage(pack, tmp.fd, err, 0, &hm);
        const cudaError_t cu = cudaGetLastError();
        return staged && cu == cudaSuccess;
    };
    auto report = [&](bool ok, const char* label, const std::string& err) {
        std::printf("%s %s%s\n", ok ? "ok  " : "FAIL", label, ok || err.empty() ? "" : (": " + err).c_str());
        fail += !ok;
    };
    {
        ImageEncoder enc; std::string err;
        const bool ok = try_stage(true, 16, enc, err) && !enc.full_pin_refused() && !enc.weights_pinned() &&
                        enc.weights_bytes() == rb && enc.run(planar, p, got_page, err);
        report(ok, "pageable fallback stages and encodes", err);
    }
    const bool valid = !got_page.empty() &&
                       std::all_of(got_page.begin(), got_page.end(), [](float v) { return std::isfinite(v); }) &&
                       std::any_of(got_page.begin(), got_page.end(), [](float v) { return v != 0.f; });
    report(valid, "pageable fallback produces finite non-zero output", {});
    auto encode_and_match = [&](ImageEncoder& enc, const char* label, std::string& err) {
        std::vector<float> out;
        const bool ran = enc.run(planar, p, out, err);
        const bool same = ran && valid && out.size() == got_page.size() &&
                          std::memcmp(out.data(), got_page.data(), got_page.size() * sizeof(float)) == 0;
        if (ran && !same && err.empty()) err = "output differs from pageable fallback";
        report(same, label, err);
    };
    {
        ImageEncoder enc; std::string err;
        const bool ok = try_stage(false, 1, enc, err) && !enc.full_pin_refused() && enc.weights_bytes() == rb;
        if (ok && !enc.weights_pinned()) ring_refused = true;
        else if (ok && enc.weights_pinned()) encode_and_match(enc, "pinned 2-layer ring matches pageable fallback", err);
        else report(false, "pinned 2-layer ring matches pageable fallback", err);
    }
    {
        ImageEncoder enc; std::string err;
        const bool ok = try_stage(false, 16, enc, err);
        const FullStage st = classify_full_stage(ok, enc.full_pin_refused(), enc.weights_pinned(), enc.weights_bytes(), fb, rb);
        if (st == FullStage::Ok) encode_and_match(enc, "pinned full matches pageable fallback", err);
        else if (st == FullStage::RefusedPinnedRing) {
            full_refused = true;
            encode_and_match(enc, "full-pin refusal pinned ring matches pageable fallback", err);
        } else if (st == FullStage::RefusedPageable) full_refused = true;
        else report(false, "pinned full matches pageable fallback", err);
    }
    if (fail) return 1;
    if (full_refused || ring_refused) {
        std::printf("mistral5_vision_fallback_gpu_test: SKIP (host refused %s)\n",
                    full_refused && !ring_refused ? "full pinned weights" : "pinned weights");
        return 77;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--gpu") == 0) return pageable_fallback_gpu_case();
    // python: ImageEncoder(ImageConfig(14, 1540, spatial_merge_size=2), ...)(ImageChunk(image=PIL synth(w, h)))
    const Want wants[] = {
        {61, 37, 56, 84, 8, 2087.954102, 11963.003900, -1.803921, 1.271495, -1.560959},
        {900, 300, 308, 924, 374, 159636.004689, 762272.083145, -1.793648, 0.111563, -0.686893},
        {2000, 1000, 784, 1540, 1568, 678059.727529, 3233894.769391, -1.776178, 0.143664, 1.164397},
    };
    int fail = !test_weights();
    if (fail) std::printf("FAIL vision weight scaling\n");
    for (const Want& t : wants) {
        const ImagePlan p = plan_image(t.w, t.h, 1540);
        std::vector<float> img;
        preprocess(synth(t.w, t.h), p, img);
        const int H = p.h(), W = p.w();
        double sum = 0, abs = 0;
        for (float v : img) {
            sum += v;
            abs += std::fabs(v);
        }
        const double s0 = img[0], s1 = img[(size_t) H * W + (size_t) (H / 2) * W + W / 3], s2 = img[(size_t) 3 * H * W - 1];
        const bool ok = H == t.ph && W == t.pw && p.block_rows() == t.tokens && img.size() == (size_t) 3 * H * W &&
                        std::fabs(abs - t.abs) < 1e-4 * t.abs && std::fabs(sum - t.sum) < 1e-4 * t.abs &&
                        std::fabs(s0 - t.s0) < 2e-3 && std::fabs(s1 - t.s1) < 2e-3 && std::fabs(s2 - t.s2) < 2e-3;
        std::printf("%s %dx%d: %dx%d, %d rows, sum %.4f (want %.4f), abs %.4f (want %.4f), samples %.5f %.5f %.5f\n",
                    ok ? "ok" : "FAIL", t.w, t.h, W, H, p.block_rows(), sum, t.sum, abs, t.abs, s0, s1, s2);
        fail += !ok;
    }
    // Verify shared planner/loader decision for full-pin vs. 2-layer streaming ring.
    {
        Geometry g;
        g.n_embd = 3072;
        g.v_layers = 30;
        g.v_width = 2048;
        g.v_ff = 6144;
        g.v_patch = 14;
        const uint64_t full = ImageEncoder::staged_bytes_full(g);
        const uint64_t ring = ImageEncoder::staged_bytes_ring(g);
        const uint64_t kGiB = 1ull << 30;

        basalt::platform::HostMemory ample;
        ample.host_available = ample.host_pinnable = 16 * kGiB;
        ample.cgroup_available = ample.cgroup_limit = 16 * kGiB;
        ample.available = ample.pinnable = 16 * kGiB;
        const bool ok_ample = ImageEncoder::can_pin_all(g, ample, 4 * kGiB) &&
                              ImageEncoder::staged_bytes(g, ample, 4 * kGiB) == full;

        basalt::platform::HostMemory tight_leaf;
        tight_leaf.host_available = tight_leaf.host_pinnable = 16 * kGiB;
        tight_leaf.cgroup_available = tight_leaf.cgroup_limit = 1 * kGiB;
        tight_leaf.available = tight_leaf.pinnable = 1 * kGiB;
        const bool ok_leaf = !ImageEncoder::can_pin_all(g, tight_leaf, 0) &&
                             ImageEncoder::staged_bytes(g, tight_leaf, 0) == ring;

        basalt::platform::HostMemory tight_res;
        tight_res.host_available = tight_res.host_pinnable = 10 * kGiB;
        tight_res.cgroup_available = tight_res.cgroup_limit = 10 * kGiB;
        tight_res.available = tight_res.pinnable = 10 * kGiB;
        const bool ok_res = !ImageEncoder::can_pin_all(g, tight_res, 4 * kGiB) &&
                            ImageEncoder::staged_bytes(g, tight_res, 4 * kGiB) == ring;

        const bool ok_pin = full > ring && ok_ample && ok_leaf && ok_res;
        std::printf("%s pin budget: full=%.2f MiB ring=%.2f MiB ample=%d tight_leaf=%d tight_res=%d\n",
                    ok_pin ? "ok" : "FAIL", full / 1048576.0, ring / 1048576.0, ok_ample, ok_leaf, ok_res);
        fail += !ok_pin;
    }
    // the temporary device region sized from a picture's cells, for the Mistral 5 Nano vision geometry
    Geometry g{};
    g.n_embd = 3072;
    g.v_layers = 30;
    g.v_width = 2048;
    g.v_ff = 6144;
    g.v_heads = 16;
    g.v_patch = 14;
    g.v_image = 1540;
    g.v_merge = 2;
    struct Room {
        int w, h, cols, rows;
        uint64_t bytes;
    };
    const Room rooms[] = {
        {1540, 1540, 55, 55, 916275200ull},
        {1024, 1024, 37, 37, 590692352ull},
        {1280, 720, 46, 26, 556679168ull},
        {512, 512, 19, 19, 392511488ull},
    };
    const uint64_t most = ImageEncoder::region_bytes(g);
    for (const Room& t : rooms) {
        const ImagePlan p = plan_image(t.w, t.h, g.v_image);
        const uint64_t b = ImageEncoder::region_bytes(g, p.cols, p.rows);
        const bool ok = p.cols == t.cols && p.rows == t.rows && b == t.bytes && b <= most;
        std::printf("%s %dx%d: %dx%d cells, region %llu bytes\n", ok ? "ok" : "FAIL", t.w, t.h, p.cols, p.rows,
                    (unsigned long long) b);
        fail += !ok;
    }
    if (ImageEncoder::region_bytes(g, 55, 55) != most) {
        std::printf("FAIL largest plan: region %llu != %llu\n", (unsigned long long) ImageEncoder::region_bytes(g, 55, 55),
                    (unsigned long long) most);
        ++fail;
    }
    fail += weights_fallback_cpu_case();
    return fail ? 1 : 0;
}
