// tests/models/museglimmer/vision_stream_test.cpp - the image encoder's streaming path against pinned staging on a tiny
// synthetic projector (a device, no pack): the same rows, shuffled rows and video groups bit for bit, and the globals
// filled again after the region is released.
#include "basalt/platform/file.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::museglimmer::vision;

constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeNvfp4 = 45, kTypeMxfp8 = 46;
constexpr int W = 384, F = 128, P = 128, E = 128, G = 4, kPatchRow = 2 * 3 * 14 * 14;

struct Tensor {
    int type = 0;
    uint64_t offset = 0, bytes = 0;
};

uint64_t mx8_bytes(uint64_t rows, uint64_t K) { return rows * (K / 128) * 132; }
uint64_t planes_bytes(uint64_t rows, uint64_t K) { return rows * K / 2 + rows * K / 16; }

Geometry geometry() {
    Geometry g;
    g.layers = 1;
    g.width = W;
    g.ff = F;
    g.heads = 4;
    g.patch = 14;
    g.merge = 2;
    g.temporal = 2;
    g.grid = G;
    g.eps = 1e-5f;
    g.theta = 1e4f;
    g.text_eps = 1e-5f;
    g.proj_hidden = P;
    g.text_width = E;
    g.full = {true};
    g.max_image_tokens = 4;
    g.max_frame_tokens = 4;
    g.video_pool = 1;
    g.video_fps = 2.0;
    return g;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool finite_nonzero(const std::vector<float>& a) {
    bool any = false;
    for (float v : a) {
        if (!std::isfinite(v)) return false;
        any = any || v != 0.f;
    }
    return any;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    const std::string path = "museglimmer_vision_stream_test.bin";
    struct Writer {
        std::ofstream f;
        std::map<std::string, Tensor> tensors;
        int tag = 0;
        void add(const std::string& name, int type, uint64_t bytes) {
            const uint64_t at = (uint64_t) f.tellp();
            Tensor t{type, at, bytes};
            tensors[name] = t;
            std::vector<uint8_t> data(bytes);
            if (type == kTypeF32 && bytes == 4) {
                const float one = 1.f;
                std::memcpy(data.data(), &one, 4);
            } else if (type == kTypeBF16) {
                for (size_t i = 0; i < bytes / 2; ++i) {
                    const uint16_t v = (uint16_t) (0x3c00u + ((i * 17 + (size_t) tag * 31) % 0x0600u));
                    std::memcpy(&data[i * 2], &v, 2);
                }
            } else if (type == kTypeMxfp8) {
                // Each 132-byte block: four UE8M0 scales near 1, then E4M3 codes near 1.
                for (size_t i = 0; i < data.size(); ++i) {
                    const size_t in = i % 132;
                    data[i] = in < 4 ? (uint8_t) (0x7c + ((i + (size_t) tag) % 5)) : (uint8_t) (0x30 + ((i * 7 + (size_t) tag * 5) & 0x0f));
                }
            } else {
                // NVFP4 planes: the codes half as positive E2M1 nibbles, the scale half as E4M3 values near 1.
                for (size_t i = 0; i < data.size(); ++i) {
                    if (i < bytes / 2) data[i] = (uint8_t) (((i * 5 + (size_t) tag) & 0x07) | (((i * 3 + (size_t) tag + 1) & 0x07) << 4));
                    else data[i] = (uint8_t) (0x38 + ((i * 3 + (size_t) tag) & 0x07));
                }
            }
            f.write((const char*) data.data(), (std::streamsize) data.size());
            const uint64_t pad = ((uint64_t) f.tellp() + 255) & ~255ull;
            while ((uint64_t) f.tellp() < pad) f.put('\0');
            ++tag;
        }
    } w;
    w.f.open(path, std::ios::binary);
    w.add("v.patch_embd", kTypeBF16, (uint64_t) W * kPatchRow * 2);
    w.add("v.position_embd", kTypeBF16, (uint64_t) G * G * W * 2);
    w.add("v.ln_pre.weight", kTypeBF16, (uint64_t) W * 2);
    w.add("v.ln_pre.bias", kTypeBF16, (uint64_t) W * 2);
    w.add("v.ln_post.weight", kTypeBF16, (uint64_t) W * 2);
    w.add("v.ln_post.bias", kTypeBF16, (uint64_t) W * 2);
    w.add("v.adapter_fc1", kTypeBF16, (uint64_t) P * 4 * W * 2);
    w.add("v.adapter_fc2", kTypeBF16, (uint64_t) P * P * 2);
    w.add("v.projection", kTypeBF16, (uint64_t) E * P * 2);
    const std::string p = "v.blk.0.";
    w.add(p + "ln1.weight", kTypeBF16, (uint64_t) W * 2);
    w.add(p + "ln1.bias", kTypeBF16, (uint64_t) W * 2);
    w.add(p + "ln2.weight", kTypeBF16, (uint64_t) W * 2);
    w.add(p + "ln2.bias", kTypeBF16, (uint64_t) W * 2);
    w.add(p + "attn_qkv.weight", kTypeMxfp8, mx8_bytes(3 * W, W));
    w.add(p + "attn_qkv.bias", kTypeBF16, (uint64_t) 3 * W * 2);
    w.add(p + "attn_out.weight", kTypeMxfp8, mx8_bytes(W, W));
    w.add(p + "attn_out.bias", kTypeBF16, (uint64_t) W * 2);
    w.add(p + "ffn_up.weight", kTypeNvfp4, planes_bytes(F, W));
    w.add(p + "ffn_up.scale", kTypeF32, 4);
    w.add(p + "ffn_up.bias", kTypeBF16, (uint64_t) F * 2);
    w.add(p + "ffn_down.weight", kTypeMxfp8, mx8_bytes(W, F));
    w.add(p + "ffn_down.bias", kTypeBF16, (uint64_t) W * 2);
    w.f.close();

    const int fd = basalt::platform::open_fd_utf8(path);
    const TensorFind find = [&](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
        const auto it = w.tensors.find(n);
        if (it == w.tensors.end()) return false;
        type = it->second.type;
        off = it->second.offset;
        bytes = it->second.bytes;
        return true;
    };
    const Geometry g = geometry();
    Rgb pic;
    pic.w = 56;
    pic.h = 56;
    pic.px.resize((size_t) pic.w * pic.h * 3);
    for (size_t i = 0; i < pic.px.size(); ++i) pic.px[i] = (uint8_t) ((i * 37 + 11) & 0xff);
    bool ok = true;
    {
        std::string err;
        ImageEncoder pinned, streamed;
        ok = pinned.stage(g, fd, find, err) && streamed.stage(g, fd, find, err, true);
        if (!ok) std::printf("stage: %s\n", err.c_str());
        std::vector<float> po, so, pv, sv, psh, ssh, so2;
        ok = ok && pinned.run(pic, nullptr, 1, po, err) && streamed.run(pic, nullptr, 1, so, err);
        if (ok) ok = same(po, so) && finite_nonzero(po);
        if (!ok) std::printf("picture mismatch: %s\n", err.c_str());
        ok = ok && pinned.run(pic, &pic, 1, pv, err, &psh) && streamed.run(pic, &pic, 1, sv, err, &ssh);
        if (ok) ok = same(pv, sv) && same(psh, ssh);
        if (!ok) std::printf("video mismatch: %s\n", err.c_str());
        streamed.release();
        ok = ok && streamed.run(pic, nullptr, 1, so2, err) && same(po, so2);
        if (!ok) std::printf("reopen mismatch: %s\n", err.c_str());
        pinned.release();
        streamed.release();
    }
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    std::printf("%s\n", ok ? "all ok" : "FAILED");
    return ok ? 0 : 1;
}
