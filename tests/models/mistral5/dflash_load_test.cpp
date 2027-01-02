// tests/models/mistral5/dflash_load_test.cpp - the block drafter's weights from a pack's file to the card, read back: every
// projection in its stored format (Q8_0 blocks as planes), the vectors widened to fp32, the codebooks as stored; the
// allocations against the bytes the plan counts; and what a refused or cut pack leaves.
#include "dflash_fixture.hpp"

#include "basalt/core/alloc_granule.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
struct DflashTestAccess {
    static const DflashWeights& weights(const Dflash& d) { return d.w_; }
    static const std::vector<void*>& bufs(const Dflash& d) { return d.bufs_; }
};
}  // namespace basalt::models::mistral5

using namespace basalt::models::mistral5;
using Format = basalt::kernels::wgemm::Format;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<std::pair<const float*, int64_t>>;   // the fp32 runs the weights point at
namespace fx = dflash_fixture;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

Bytes on_card(const void* p, size_t n) {
    Bytes b(n);
    if (cudaMemcpy(b.data(), p, n, cudaMemcpyDeviceToHost) != cudaSuccess) check(false, "a read of the card");
    return b;
}

Bytes in_section(const fx::Drafter& d, const fx::Tensor& t) {
    return Bytes(d.section.begin() + (int64_t) t.offset, d.section.begin() + (int64_t) (t.offset + t.bytes));
}

// Q8_0 blocks (an fp16 scale, 32 codes) as planes: the codes of every row, then the scales.
Bytes planes(const Bytes& blocks) {
    const size_t n = blocks.size() / 34;
    Bytes out(blocks.size());
    for (size_t i = 0; i < n; ++i) {
        std::memcpy(&out[i * 32], &blocks[i * 34 + 2], 32);
        std::memcpy(&out[n * 32 + i * 2], &blocks[i * 34], 2);
    }
    return out;
}

// BF16 values as the bytes of the fp32 values they stand for.
Bytes widened(const Bytes& bf16) {
    Bytes out(bf16.size() * 2, 0);
    for (size_t i = 0; i < bf16.size() / 2; ++i) std::memcpy(&out[i * 4 + 2], &bf16[i * 2], 2);
    return out;
}

std::vector<std::pair<std::string, const DflashMat*>> mats(const DflashWeights& w) {
    std::vector<std::pair<std::string, const DflashMat*>> v = {{"fc.weight", &w.fc}, {"candidate_selector.hidden_projection.weight", &w.sel_h}};
    for (size_t l = 0; l < w.layers.size(); ++l) {
        const DflashLayer& L = w.layers[l];
        const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
        v.insert(v.end(), {{a + "q_proj.weight", &L.q}, {a + "k_proj.weight", &L.k}, {a + "v_proj.weight", &L.v}, {a + "o_proj.weight", &L.o},
                           {m + "gate_proj.weight", &L.gate}, {m + "up_proj.weight", &L.up}, {m + "down_proj.weight", &L.down},
                           {p + "attention_conv.kernel_projection.weight", &L.conv_a}, {p + "mlp_conv.kernel_projection.weight", &L.conv_f}});
    }
    return v;
}

std::vector<std::pair<std::string, const float*>> vecs(const DflashWeights& w) {
    std::vector<std::pair<std::string, const float*>> v = {{"hidden_norm.weight", w.hidden_norm}, {"norm.weight", w.norm}};
    for (size_t l = 0; l < w.layers.size(); ++l) {
        const basalt::spec::dflash2::LayerVecs& L = w.layers[l].vecs;
        const std::string p = "layers." + std::to_string(l) + ".";
        v.insert(v.end(), {{p + "input_layernorm.weight", L.attn_norm}, {p + "post_attention_layernorm.weight", L.ffn_norm},
                           {p + "self_attn.q_norm.weight", L.q_norm}, {p + "self_attn.k_norm.weight", L.k_norm},
                           {p + "attention_conv.base_kernel", L.base_a}, {p + "mlp_conv.base_kernel", L.base_f}});
    }
    return v;
}

void check_mat(const fx::Drafter& d, const fx::Tensor& t, const DflashMat& m, Floats& f32) {
    const Bytes stored = in_section(d, t);
    const bool q8 = t.type == "Q8_0", nvfp4 = t.type == "NVFP4_PLANES";
    const Format want = q8 ? Format::Q8 : nvfp4 ? Format::Nvfp4 : Format::Bf16;
    check(m.rows == t.rows && m.K == t.K && m.fmt == want && (m.scale != nullptr) == nvfp4, t.name + ": its shape and format, " + t.type);
    check(on_card(m.w, stored.size()) == (q8 ? planes(stored) : stored), t.name + ": its bytes");
    if (!nvfp4) return;
    float scale = 0.f;
    std::memcpy(&scale, on_card(m.scale, 4).data(), 4);
    check(scale == std::stof(t.scale), t.name + ": its scale " + t.scale);
    f32.push_back({m.scale, 1});
}

// The runs fill one allocation from its start, none over another; their values together, or -1.
int64_t packed(Floats f32, const void* start) {
    std::sort(f32.begin(), f32.end());
    const float* at = static_cast<const float*>(start);
    int64_t n = 0;
    for (const auto& [p, len] : f32) {
        if (p != at + n) return -1;
        n += len;
    }
    return n;
}

void check_loaded(fx::Drafter d, const Pack& pack, const std::string& what) {
    using basalt::core::cuda_malloc_bytes;
    Dflash drafter;
    std::string err;
    const bool ok = drafter.load(pack, err);
    check(ok, what + " loads " + err);
    if (!ok) return;
    const DflashWeights& w = DflashTestAccess::weights(drafter);
    check(drafter.geo().readouts == std::vector<int>({1, 3, 6}) && drafter.drafts() == 3 && drafter.tap_ld() == 3 * 256, "its geometry and width");
    Floats f32;
    for (const auto& [name, m] : mats(w)) check_mat(d, d.at(name), *m, f32);
    for (const auto& [name, v] : vecs(w)) {
        const fx::Tensor& t = d.at(name);
        check(on_card(v, (size_t) t.rows * 4) == widened(in_section(d, t)), name + ": its values as fp32");
        f32.push_back({v, t.rows});
    }
    for (const auto& [name, p] : {std::pair{"candidate_selector.predecessor_codebook", w.pred}, std::pair{"candidate_selector.successor_codebook", w.succ}})
        check(on_card(p, d.at(name).bytes) == in_section(d, d.at(name)), std::string(name) + ": its bytes");
    const std::vector<void*>& bufs = DflashTestAccess::bufs(drafter);
    const int64_t floats = bufs.size() == 2 ? packed(f32, bufs[1]) : -1;
    check(floats > 0 && Dflash::weight_bytes(pack) == cuda_malloc_bytes(d.section_bytes) + cuda_malloc_bytes((uint64_t) floats * 4),
          what + ": the section and " + std::to_string(floats) + " fp32 values, the bytes the plan counts");
}

void check_refused(const Pack& pack, const std::string& why, size_t held, const std::string& what) {
    Dflash drafter;
    std::string err;
    const bool refused = !drafter.load(pack, err) && err.find(why) != std::string::npos;
    check(refused && DflashTestAccess::bufs(drafter).size() == held, what + " (" + err + ")");
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const fx::TempDir dir("basalt-mistral5-dflash-load");
    std::string err;
    {
        const fx::Drafter d = fx::drafter();
        Pack pack;
        check(fx::open_pack(dir, "bf16.basalt", d, pack, err), "a pack " + err);
        check_loaded(d, pack, "a BF16 drafter");
    }
    {   // the last tensor lies across the 64 MiB the loader reads at once
        fx::Shape s;
        s.last_at = (64ull << 20) - 256;
        const fx::Drafter d = fx::drafter(fx::mixed, s);
        Pack pack;
        check(fx::open_pack(dir, "mixed.basalt", d, pack, err), "a pack " + err);
        check_loaded(d, pack, "a drafter of every format");
    }
    {
        fx::Drafter d = fx::drafter();
        d.at("fc.weight").bytes -= 2;
        Pack pack;
        check(fx::open_pack(dir, "refused.basalt", d, pack, err), "a pack " + err);
        check_refused(pack, "tensor fc.weight is missing", 0, "a record the engine refuses takes no device memory");
    }
    {
        Pack pack;
        check(fx::open_pack(dir, "cut.basalt", fx::drafter(), pack, err), "a pack " + err);
        std::error_code held;   // a platform may keep an open file from shrinking
        std::filesystem::resize_file(dir.path / "cut.basalt", 5ull << 20, held);
        if (held) std::printf("SKIP  a file cut after it was opened: %s\n", held.message().c_str());
        else check_refused(pack, "short read", 2, "a file cut after it was opened");
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
