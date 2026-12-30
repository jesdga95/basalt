#pragma once

#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cmath>
#include <stdexcept>

namespace basalt::vision::amd {

struct Shape {
    int op, rows, cols, inner, gx, groups;
    float eps;
};

enum Operation { linear, residual, gelu, patch, position, rotary, normalize, attention };

inline size_t scratch_bytes(size_t n) {
    return (42u << 20) + n * (1152 + 3456 + 4304 + 1152) * sizeof(float);
}

// The original F16 matrices are streamed one at a time. The only activation
// transfers are the input patches and the final merged image rows.
template<class Arena, class Dispatch>
void encode(Arena& arena, size_t alignment, Dispatch dispatch, const Mmproj& mp,
            const std::vector<float>& patches, Size size, std::vector<float>& out) {
    const auto& hp = mp.hp();
    if (size.w <= 0 || size.h <= 0 || size.w % 32 || size.h % 32 ||
        int64_t(size.w) * size.h > 8192 * 256 || hp.patch != 16 || hp.merge != 2 ||
        hp.embd != 1152 || hp.heads != 16 || hp.layers != 27 || hp.ffn != 4304 ||
        hp.proj != 2048 || !(hp.eps > 0 && std::isfinite(hp.eps)))
        throw std::invalid_argument("unsupported vision geometry");
    const int gx = size.w / 16, n = gx * (size.h / 16);
    if (patches.size() != size_t(n) * 768) throw std::invalid_argument("wrong patch count");
    using Slice = typename Arena::Slice;
    const auto rows = [&](int width) { return arena.allocate(size_t(n) * width * sizeof(float), alignment); };
    const auto x = rows(1152), a = rows(3456), b = rows(4304), c = rows(1152);
    const auto weights = arena.allocate(4608 * 4608 * 2 + 4608 * 4, alignment);
    auto load = [&](const std::string& name, uint32_t type, std::vector<int64_t> dims, size_t offset = 0) {
        int64_t count = 1;
        for (auto dim : dims) count *= dim;
        std::string error;
        const auto* tensor = mp.need(name, type, count, error);
        if (!tensor) throw std::invalid_argument(error);
        if (tensor->ne != dims) throw std::invalid_argument("invalid dimensions for " + name);
        arena.upload(weights, tensor->data, tensor->bytes, offset);
    };
    auto run = [&](Operation op, Slice src, Slice dst, int groups, int m, int cols = 0, int inner = 0) {
        dispatch(src, weights, dst, Shape{op, m, cols, inner, gx, groups, hp.eps});
    };
    auto product = [&](const std::string& name, Slice src, Slice dst, int m, int k, int width, Operation op) {
        const size_t bytes = size_t(k) * width * 2;
        if (op == patch) {
            load(name + ".weight", 1, {16, 16, 3, width});
            load(name + ".weight.1", 1, {16, 16, 3, width}, bytes);
        } else {
            load(name + ".weight", 1, {k, width});
        }
        load(name + ".bias", 0, {width}, op == patch ? 2 * bytes : bytes);
        run(op, src, dst, ((m + 15) / 16) * (width / 16), m, width, k);
    };
    auto norm = [&](const std::string& name) {
        load(name + ".weight", 0, {1152});
        load(name + ".bias", 0, {1152}, 1152 * 4);
        run(normalize, x, c, n, n);
    };
    arena.upload(c, patches.data(), patches.size() * sizeof(float));
    product("v.patch_embd", c, a, n, 768, 1152, patch);
    load("v.position_embd.weight", 0, {1152, 2304});
    run(position, a, x, (n * 1152 + 255) / 256, n);
    for (int l = 0; l < hp.layers; ++l) {
        const auto p = "v.blk." + std::to_string(l) + ".";
        norm(p + "ln1");
        product(p + "attn_qkv", c, a, n, 1152, 3456, linear);
        run(rotary, a, b, (n * 3456 + 255) / 256, n);
        run(attention, b, c, n * 16, n);
        product(p + "attn_out", c, x, n, 1152, 1152, residual);
        norm(p + "ln2");
        product(p + "ffn_up", c, b, n, 1152, 4304, gelu);
        product(p + "ffn_down", b, x, n, 4304, 1152, residual);
    }
    norm("v.post_ln");
    product("mm.0", c, a, n / 4, 4608, 4608, gelu);
    product("mm.2", a, c, n / 4, 4608, 2048, linear);
    out.resize(size_t(n / 4) * 2048);
    arena.download(c, out.data(), out.size() * sizeof(float));
    for (float value : out)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite image embedding");
}

}  // namespace basalt::vision::amd
