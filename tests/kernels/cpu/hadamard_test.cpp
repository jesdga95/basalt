// tests/kernels/cpu/hadamard_test.cpp - the activation-side Hadamard transform of the Gyro packs, without a model or a GPU.
//
//   1. hadamard_rotate against an explicit Sylvester-Walsh matrix (entry (-1)^popcount(r&c) / sqrt(b)) applied to
//      the signed input, at blocks 8, 64 and 128, with explicit signs and with identity signs.
//   2. The transform matches an explicit matrix, preserves dot products, and - with the signs folded into the
//      weights - satisfies w' . (H(S x)) = w . x, the identity the whole rotation trick rests on.
//   3. hadamard_parse accepts the shape a tools/convert run writes and refuses every malformed or unusable
//      variant: a newer version, a block that is not a power of two, signs that are not +/-1, a signs line longer
//      than its width, a width that is not a whole number of blocks, a layer that folds gate but not up.
//   4. The layout and the transform must agree: a v9 layout with no transform loaded, a transform with a v6 layout,
//      per-expert lines beside a transform, and a folded layer whose input width is not a whole number of blocks
//      are all refused; the flags land on the right layers.
//   5. native_quant_act / native_quant_h quantize the *rotated* activation: bitwise the same bytes as quantizing a
//      pre-rotated copy through an unfolded format, and the caller's activation is untouched.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/hadamard.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using basalt::kernels::cpu::HadamardSpec;
using basalt::kernels::cpu::NativeFmt;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

int popcount(unsigned x) { return std::popcount(x); }

// The exact matrix: y[r] = sum_c (-1)^popcount(r&c) / sqrt(b) * x[c], natural (Sylvester) order.
void explicit_matrix(const float* x, float* y, int b, const float* signs) {
    const float scale = 1.0f / std::sqrt((float) b);
    for (int r = 0; r < b; ++r) {
        double acc = 0;
        for (int c = 0; c < b; ++c) {
            const float s = signs ? signs[c] : 1.0f;
            acc += (popcount((unsigned) (r & c)) & 1 ? -1.0 : 1.0) * (double) (s * x[c]);
        }
        y[r] = (float) (acc * scale);
    }
}

std::vector<float> random_vec(int n, uint64_t seed) {
    std::vector<float> v((size_t) n);
    uint64_t s = seed;
    for (auto& x : v) {
        s = s * 6364136223846793005ull + 1442695040888925572ull;
        // signed on purpose: (m - 32768) on a uint64_t wraps for the half below 32768
        x = (float) ((int) ((s >> 16) & 0xffff) - 32768) / 32768.0f * 3.0f;
    }
    return v;
}

// ---- 1. against the explicit matrix
void against_matrix() {
    for (int block : {8, 64, 128}) {
        const int n = block * 4;
        auto x = random_vec(n, 0x12345678u + (uint64_t) block);
        std::vector<float> signs((size_t) n);
        uint64_t s = 0xfedcba98u;
        for (auto& v : signs) {
            s = s * 6364136223846793005ull + 1442695040888925572ull;
            v = ((s >> 17) & 1) ? 1.0f : -1.0f;
        }
        std::vector<float> got(x), want(x);
        basalt::kernels::cpu::hadamard_rotate(got.data(), n, block, signs.data());
        for (int b0 = 0; b0 < n; b0 += block)
            explicit_matrix(x.data() + b0, want.data() + b0, block, signs.data() + b0);
        double worst = 0;
        for (int i = 0; i < n; ++i) worst = std::max(worst, (double) std::fabs(got[i] - want[i]));
        check(worst < 1e-4, "block " + std::to_string(block) + " with explicit signs = the matrix (worst " +
                                std::to_string(worst) + ")");

        std::vector<float> plain(x), ref(x);
        basalt::kernels::cpu::hadamard_rotate(plain.data(), n, block, nullptr);
        for (int b0 = 0; b0 < n; b0 += block) explicit_matrix(x.data() + b0, ref.data() + b0, block, nullptr);
        worst = 0;
        for (int i = 0; i < n; ++i) worst = std::max(worst, (double) std::fabs(plain[i] - ref[i]));
        check(worst < 1e-4, "block " + std::to_string(block) + " with identity signs = the matrix (worst " +
                                std::to_string(worst) + ")");
    }
}

// ---- 2. self-inverse when there are no signs, and the weight-side identity the whole trick rests on
void properties() {
    const int block = 128, n = block * 2;
    auto twice = random_vec(n, 0x99u);
    auto plain = twice;
    basalt::kernels::cpu::hadamard_rotate(twice.data(), n, block, nullptr);
    basalt::kernels::cpu::hadamard_rotate(twice.data(), n, block, nullptr);
    double worst = 0;
    for (int i = 0; i < n; ++i) worst = std::max(worst, (double) std::fabs(twice[i] - plain[i]));
    check(worst < 1e-5, "with identity signs, rotating twice returns the input (worst " + std::to_string(worst) + ")");

    // With explicit signs the transform is H(S x), which is *not* its own inverse: the signs are folded into the
    // weights, so the pair must satisfy w' . y = w . x, where w' is the weight row run through the same transform.
    auto x = random_vec(block, 0x31u);
    auto w = random_vec(block, 0x47u);
    std::vector<float> signs((size_t) block);
    uint64_t s = 0x88u;
    for (auto& v : signs) {
        s = s * 6364136223846793005ull + 1442695040888925572ull;
        v = ((s >> 17) & 1) ? 1.0f : -1.0f;
    }
    auto w_folded = w, y = x;
    basalt::kernels::cpu::hadamard_rotate(w_folded.data(), block, block, signs.data());
    basalt::kernels::cpu::hadamard_rotate(y.data(), block, block, signs.data());
    double dot_plain = 0, dot_folded = 0;
    for (int i = 0; i < block; ++i) {
        dot_plain += (double) w[i] * x[i];
        dot_folded += (double) w_folded[i] * y[i];
    }
    check(std::fabs(dot_plain - dot_folded) < 1e-3 * std::max(1.0, std::fabs(dot_plain)),
          "a folded weight row times a rotated activation = the plain dot product (" + std::to_string(dot_plain) +
              " vs " + std::to_string(dot_folded) + ")");

    // The transform itself preserves dot products within a block.
    auto u = random_vec(n, 0x55u);
    auto v = random_vec(n, 0x63u);
    auto ru = u, rv = v;
    basalt::kernels::cpu::hadamard_rotate(ru.data(), n, block, nullptr);
    basalt::kernels::cpu::hadamard_rotate(rv.data(), n, block, nullptr);
    double dot0 = 0, dot1 = 0;
    for (int i = 0; i < n; ++i) {
        dot0 += (double) u[i] * v[i];
        dot1 += (double) ru[i] * rv[i];
    }
    check(std::fabs(dot0 - dot1) < 1e-3 * std::max(1.0, std::fabs(dot0)),
          "the rotation preserves <u, v> across a block (" + std::to_string(dot0) + " vs " + std::to_string(dot1) +
              ")");

    // A block of one nonzero value gets its sign moved to every channel, with magnitude 1/sqrt(block).
    std::vector<float> one((size_t) block, 0.0f);
    one[0] = 2.0f;
    std::vector<float> sgn((size_t) block, -1.0f);
    basalt::kernels::cpu::hadamard_rotate(one.data(), block, block, sgn.data());
    bool spread = true;
    for (int i = 0; i < block; ++i) spread = spread && std::fabs(one[i] + 2.0f / std::sqrt((float) block)) < 1e-6;
    check(spread, "a single signed value spreads over the whole block");

    // A width that is not a whole number of blocks is a caller bug: the rotate leaves the input alone.
    auto partial = random_vec(300, 0x7u);
    auto copy = partial;
    basalt::kernels::cpu::hadamard_rotate(copy.data(), 300, 128, nullptr);
    check(copy == partial, "a width that is not a whole block is left alone");
}

// ---- 3. parsing
std::string gyros_text(int64_t n_layers, int block = 128) {
    std::ostringstream t;
    t << "# basalt hadamard v1: block " << block << ", normalized-sylvester-walsh-hadamard, axis input-last-dimension\n";
    t << "block " << block << "\n";
    std::ostringstream gu, dn;
    for (int i = 0; i < 2560; ++i) gu << ((i % 7 == 3) ? -1 : 1) << ' ';
    for (int i = 0; i < 640; ++i) dn << ((i % 11 == 5) ? -1 : 1) << ' ';
    t << "signs 2560 " << gu.str() << "\n";
    t << "signs 640 " << dn.str() << "\n";
    for (int64_t l = 0; l < n_layers; ++l) t << "layer " << l << " 1 1 1\n";
    return t.str();
}

void parsing() {
    HadamardSpec h;
    std::string err;
    check(basalt::kernels::cpu::hadamard_parse(gyros_text(48), 48, h, err), "the Gyro-S transform parses: " + err);
    check(h.block == 128 && h.signs.size() == 2 && h.roles.size() == 48, "block 128, two sign widths, 48 roles");
    check(h.gu(0) && h.down(0) && h.gu(47) && h.down(47), "every Gyro-S layer folds gate, up and down");
    check(h.sign_vector(2560) != nullptr && h.sign_vector(640) != nullptr && h.sign_vector(3072) == nullptr,
          "sign vectors by width; an unknown width is the identity");

    const std::string folded = gyros_text(3);
    check(basalt::kernels::cpu::hadamard_parse(folded, 3, h, err), "three layers: " + err);
    check(h.roles.size() == 3 && h.gu(2) && h.down(2), "roles only cover the model's layers");
    check(!h.gu(5), "a layer past the model is not folded");

    auto bad = [&](const std::string& text, const std::string& what) {
        HadamardSpec s;
        std::string e;
        check(!basalt::kernels::cpu::hadamard_parse(text, 3, s, e),
              what + (e.empty() ? "" : ": " + e));
    };
    bad("# basalt hadamard v2\nblock 128\nlayer 0 1 1 1\n", "a newer version is refused");
    bad("block 128\nlayer 0 1 1 1\n", "a transform with no version header is refused");
    bad("# basalt hadamard v1\nlayer 0 1 1 1\n", "a transform with no block line is refused");
    bad("# basalt hadamard v1\nblock 120\nlayer 0 1 1 1\n", "a block that is not a power of two is refused");
    bad("# basalt hadamard v1\nblock 1\nlayer 0 1 1 1\n", "a block below 2 is refused");
    bad("# basalt hadamard v1\nblock 128\nblock 128\nlayer 0 1 1 1\n", "a repeated block line is refused");
    bad("# basalt hadamard v1\nblock 128\nsigns 2560 1 2 -1\n", "a sign that is not +/-1 is refused");
    bad("# basalt hadamard v1\nblock 128\nsigns 2 1 -1 1\nlayer 0 1 1 1\n", "a signs line longer than its width is refused");
    bad("# basalt hadamard v1\nblock 128\nsigns 200 1\nlayer 0 1 1 1\n", "a sign width that is not a whole block is refused");
    bad("# basalt hadamard v1\nblock 128\nlayer 0 1 0 1\n", "a layer that folds gate but not up is refused");
    bad("# basalt hadamard v1\nblock 128\nlayer 0 1 1 1\nlayer 0 1 1 0\n", "a repeated layer line is refused");
    bad("# basalt hadamard v1\nblock 128\nlayer 3 1 1 1\n", "a layer past the model is refused");
    bad("# basalt hadamard v1\nblock 128\nrotate 0 1 1 1\n", "an unknown line is refused");
    bad("", "an empty transform is refused");

    // A layer that folds nothing is fine (an un-quantized or non-trellis layer keeps its plain basis).
    HadamardSpec mixed;
    err.clear();
    std::ostringstream ones;
    for (int i = 0; i < 2560; ++i) ones << 1 << ' ';
    std::ostringstream half;
    for (int i = 0; i < 640; ++i) half << (i < 320 ? 1 : -1) << ' ';
    const std::string text = "# basalt hadamard v1\nblock 128\nsigns 2560 " + ones.str() + "\nsigns 640 " + half.str() +
                             "\nlayer 0 1 1 1\nlayer 1 0 0 1\n";
    check(basalt::kernels::cpu::hadamard_parse(text, 2, mixed, err), "a layer that folds only down parses: " + err);
    check(mixed.gu(0) && mixed.down(0) && !mixed.gu(1) && mixed.down(1), "roles per layer, gate/up together");
    check(mixed.any(), "a spec with a block says something is folded");
    HadamardSpec none;
    check(!none.any() && !none.gu(0) && !none.down(0) && none.sign_vector(2560) == nullptr,
          "the default spec folds nothing");
}

// The owner holds the sign vectors through a layout replacement.
std::string ownership_text(int64_t n_layers, int offset) {
    std::ostringstream t;
    t << "# basalt hadamard v1: block 128\nblock 128\nsigns 2560 ";
    for (int i = 0; i < 2560; ++i) t << ((i % 7 == offset) ? -1 : 1) << ' ';
    t << "\nsigns 640 ";
    for (int i = 0; i < 640; ++i) t << ((i % 11 == offset) ? -1 : 1) << ' ';
    for (int64_t l = 0; l < n_layers; ++l) t << "\nlayer " << l << " 1 1 1";
    return t.str() + "\n";
}

std::vector<float> ownership_signs(int width, int offset) {
    std::vector<float> signs((size_t) width);
    const int period = width == 2560 ? 7 : 11;
    for (int i = 0; i < width; ++i) signs[(size_t) i] = (i % period == offset) ? -1.0f : 1.0f;
    return signs;
}

// ---- 4. the layout and the transform must agree
const int64_t H = 2560, FF = 640, NE = 4;

std::string trellis_layout(int version, int64_t n_layers) {
    NativeFmt f;
    std::string err;
    if (!basalt::kernels::cpu::native_fmt(145, 146, H, FF, f, err)) return "";
    std::ostringstream t;
    t << "# experts v" << version << ": (n_expert " << NE << ", total " << f.bytes * NE * n_layers << ")\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        t << l << " 145 146 " << off << " " << f.bytes;
        if (version >= 7) t << " 145";
        t << "\n";
        off += f.bytes * (uint64_t) NE;
    }
    return t.str();
}

void layout_agreement() {
    // The base carries the transform in the section text it hands the layout loader (which owns the spec), so every
    // case here passes it explicitly: v9 needs it and an older layout refuses it, which is the whole point -- folded
    // weights must never run on unrotated activations.
    std::string err;
    const std::string none;
    check(!basalt::kernels::cpu::expert_layout_load_text(trellis_layout(9, 3), 3, NE, err, H, FF, 0.f, none),
          "a v9 layout with no transform section is refused: " + err);

    err.clear();
    check(basalt::kernels::cpu::expert_layout_load_text(trellis_layout(6, 3), 3, NE, err, H, FF, 0.f, none),
          "a v6 layout with no transform section loads: " + err);
    const auto& plain = basalt::kernels::cpu::expert_layout();
    check(!plain.fmt[0].had_gu && !plain.fmt[0].had_d, "an unfolded layout rotates nothing");

    const std::string folded = gyros_text(3);
    err.clear();
    check(basalt::kernels::cpu::expert_layout_load_text(trellis_layout(9, 3), 3, NE, err, H, FF, 0.f, folded),
          "a v9 layout with its transform section loads: " + err);
    const auto& L = basalt::kernels::cpu::expert_layout();
    check(L.version == 9 && L.fmt[0].had_gu && L.fmt[0].had_d && L.fmt[0].had_block == 128 &&
              L.fmt[0].gu_signs != nullptr && L.fmt[0].d_signs != nullptr && L.fmt[2].had_gu && L.fmt[2].had_d,
          "v9 marks every folded layer, with its block and its signs");

    err.clear();
    check(!basalt::kernels::cpu::expert_layout_load_text(trellis_layout(6, 3), 3, NE, err, H, FF, 0.f, folded),
          "a transform section beside a v6 layout is refused: " + err);

    // A folded layer whose input is not a whole number of rotation blocks cannot be rotated.  (The trellis rows
    // themselves need multiples of 128, so 128-wide n_ff describes fine but a 256-block transform cannot fold it.)
    err.clear();
    HadamardSpec wide;
    std::ostringstream wide_line;
    for (int i = 0; i < 2560; ++i) wide_line << 1 << ' ';
    const std::string wide_text = "# basalt hadamard v1\nblock 256\nsigns 2560 " + wide_line.str() + "\nlayer 0 1 1 1\n";
    check(basalt::kernels::cpu::hadamard_parse(wide_text, 1, wide, err), "a 256-block transform parses: " + err);
    NativeFmt odd;
    err.clear();
    check(basalt::kernels::cpu::native_fmt(145, 146, 2560, 128, odd, err), "a 128-wide layer describes: " + err);
    std::ostringstream t;
    t << "# experts v9: (n_expert " << NE << ", total " << odd.bytes * NE << ")\n";
    t << "0 145 146 0 " << odd.bytes << " 145\n";
    err.clear();
    check(!basalt::kernels::cpu::expert_layout_load_text(t.str(), 1, NE, err, 2560, 128, 0.f, wide_text),
          "a folded layer whose n_ff is not a whole rotation block is refused: " + err);

    // Per-expert lines carry their own types; the fold wires the layer's format, so a pack carrying both is refused.
    err.clear();
    NativeFmt f;
    check(basalt::kernels::cpu::native_fmt(145, 146, H, FF, f, err), "the trellis format describes: " + err);
    std::ostringstream both;
    both << "# experts v9: (n_expert " << NE << ", total " << f.bytes * NE * 3 << ")\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < 3; ++l) {
        both << l << " 145 146 " << off << " " << f.bytes << " 145\n";
        for (int64_t e = 0; e < NE; ++e) both << "e " << l << " " << e << " 145 146 145 " << f.bytes << "\n";
        off += f.bytes * (uint64_t) NE;
    }
    check(!basalt::kernels::cpu::expert_layout_load_text(both.str(), 3, NE, err, H, FF, 0.f, folded),
          "per-expert lines beside a transform section are refused: " + err);
}

// A copied folded format keeps its first spec alive when a second layout replaces the global layout.
void layout_ownership() {
    std::string err;
    const std::string first_spec = ownership_text(1, 3);
    check(basalt::kernels::cpu::expert_layout_load_text(trellis_layout(9, 1), 1, NE, err, H, FF, 0.f, first_spec),
          "the first folded layout loads: " + err);
    const NativeFmt first_copy = basalt::kernels::cpu::expert_layout().fmt[0];

    const std::string second_spec = ownership_text(1, 5);
    err.clear();
    check(basalt::kernels::cpu::expert_layout_load_text(trellis_layout(9, 1), 1, NE, err, H, FF, 0.f, second_spec),
          "the second folded layout loads: " + err);
    const NativeFmt& second = basalt::kernels::cpu::expert_layout().fmt[0];
    const std::vector<float> first_values = ownership_signs((int) H, 3);
    const std::vector<float> second_values = ownership_signs((int) H, 5);
    bool first_kept = first_copy.gu_signs != nullptr;
    for (int i = 0; i < H; ++i)
        first_kept = first_kept && first_copy.gu_signs[i] == first_values[(size_t) i];
    check(first_kept, "the copied format still reads the first spec's signs");
    bool second_loaded = second.gu_signs != nullptr;
    for (int i = 0; i < H; ++i)
        second_loaded = second_loaded && second.gu_signs[i] == second_values[(size_t) i];
    check(second_loaded, "the second layout reads the second spec's signs");
    check(first_copy.had_owner && second.had_owner && first_copy.had_owner != second.had_owner,
          "the copied and current formats own different specs");
    check(basalt::kernels::cpu::expert_layout().had && basalt::kernels::cpu::expert_layout().had != first_copy.had_owner,
          "the current layout owns its own spec");
}

// ---- 5. the activation is quantized after the rotation
void quantization() {
    const int64_t H = 2560, FF = 640;
    NativeFmt folded, plain;
    std::string err;
    check(basalt::kernels::cpu::native_fmt(145, 146, H, FF, folded, err), "the folded format: " + err);
    check(basalt::kernels::cpu::native_fmt(145, 146, H, FF, plain, err), "the same format, unfolded: " + err);
    // The base folds on the format's own fields, not on a global, so the test fills them from the spec.
    folded.had_block = 128;
    folded.had_gu = folded.had_d = true;
    plain.had_gu = plain.had_d = false;

    HadamardSpec spec;
    spec.block = 128;
    std::vector<float> sg((size_t) H), sd((size_t) FF);
    for (int i = 0; i < H; ++i) sg[(size_t) i] = (i % 7 == 3) ? -1.0f : 1.0f;
    for (int i = 0; i < FF; ++i) sd[(size_t) i] = (i % 11 == 5) ? -1.0f : 1.0f;
    spec.signs.emplace((int) H, sg);
    spec.signs.emplace((int) FF, sd);
    spec.roles.assign(1, 7);
    const auto owner = std::make_shared<const HadamardSpec>(std::move(spec));
    folded.had_owner = owner;
    folded.gu_signs = owner->sign_vector((int) H);
    folded.d_signs = owner->sign_vector((int) FF);

    auto x = random_vec((int) H, 0x2024u);
    auto h = random_vec((int) FF, 0x2025u);
    auto x_rot = x;
    basalt::kernels::cpu::hadamard_rotate(x_rot.data(), (int) H, 128, folded.gu_signs);
    auto h_rot = h;
    basalt::kernels::cpu::hadamard_rotate(h_rot.data(), (int) FF, 128, folded.d_signs);

    std::vector<uint8_t> a_folded(folded.act_bytes), a_plain(folded.act_bytes);
    basalt::kernels::cpu::native_quant_act(folded, x.data(), a_folded.data());
    basalt::kernels::cpu::native_quant_act(plain, x_rot.data(), a_plain.data());
    check(a_folded == a_plain, "native_quant_act folds the activation before quantizing it");
    check(x == random_vec((int) H, 0x2024u), "the caller's activation is untouched");

    std::vector<uint8_t> d_folded(folded.h_bytes), d_plain(folded.h_bytes);
    basalt::kernels::cpu::native_quant_h(folded, h.data(), d_folded.data());
    basalt::kernels::cpu::native_quant_h(plain, h_rot.data(), d_plain.data());
    check(d_folded == d_plain, "native_quant_h folds the down input before quantizing it");

    // And the folded activation really differs from the unfolded one: the rotation is not a no-op.
    std::vector<uint8_t> a_unrot(folded.act_bytes);
    basalt::kernels::cpu::native_quant_act(plain, x.data(), a_unrot.data());
    check(a_folded != a_unrot, "a folded activation is not the plain one");
}

}  // namespace

int main() {
    std::printf("hadamard rotation (the Gyro packs)\n");
    against_matrix();
    properties();
    parsing();
    layout_agreement();
    layout_ownership();
    quantization();
    std::printf("ok: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
