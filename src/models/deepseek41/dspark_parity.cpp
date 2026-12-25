// src/models/deepseek41/dspark_parity.cpp - parity of the DSpark drafter's kernels against plain CPU references, at the
// drafter's geometry (5120 -> 2304 -> 5120 MXFP4 or IQ2_XXS experts, 512-wide latents, a 129280-row rank-256 Markov table), with
// a microbench line for the expert kernels; and a drafter that keeps some experts computes what the whole one does on them.
#include "dspark_parity_util.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/dspark_weights.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

const float kMx[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.f, -1, -2, -3, -4, -6, -8, -12};

float scale_of(unsigned e) {
    uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// One MXFP4 row dot x, in double.
double row_dot(const uint8_t* row, const float* x, int n) {
    double s = 0;
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 17;
        const double sc = scale_of(blk[0]);
        for (int j = 0; j < 16; ++j) {
            s += sc * kMx[blk[1 + j] & 15] * x[b * 32 + j];
            s += sc * kMx[blk[1 + j] >> 4] * x[b * 32 + j + 16];
        }
    }
    return s;
}

std::vector<uint8_t> random_mxfp4(std::mt19937& rng, size_t rows, int n_in) {
    std::vector<uint8_t> w(rows * mxfp4_row_bytes(n_in) + kMxfp4Pad);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) (rng() & 0xff);
    for (size_t r = 0; r < rows; ++r)
        for (int b = 0; b < n_in / 32; ++b) w[r * mxfp4_row_bytes(n_in) + (size_t) b * 17] = (uint8_t) (118 + rng() % 6);
    return w;
}

// The values q8_1 blocks (fp16 scale and sum, 32 int8) stand for.
std::vector<float> q8_1_values(const std::vector<uint8_t>& q, size_t n) {
    std::vector<float> v(n);
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = &q[b * 36];
        const float d = basalt::fp16_to_fp32(basalt::read_u16(blk));
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = d * (float) (int8_t) blk[4 + i];
    }
    return v;
}

}  // namespace

namespace dspark_parity_detail {
int failures = 0;
}

namespace {

void verdict(const char* what, const dstest::Err& e, double tol) {
    const bool ok = e.rms_rel < tol;
    std::printf("%-22s rms_rel %.2e max_abs %.2e  %s\n", what, e.rms_rel, e.max_abs, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

void expect_bits(const char* label, bool ok) {
    std::printf("%-22s %s\n", label, ok ? "bitwise" : "FAIL");
    if (!ok) ++failures;
}

void parity_dspark_ids() {
    using namespace basalt;
    MetaValue targets, mask;
    targets.type = MetaType::ARRAY;
    targets.elem = MetaType::I32;
    targets.count = 2;
    targets.items.resize(2);
    for (MetaValue& item : targets.items) item.type = targets.elem;
    targets.items[0].u = 7;
    mask.type = MetaType::U64;
    mask.u = 42;

    std::vector<int> ids;
    int32_t mask_id = -1;
    std::string err;
    const auto read = [&] { return dspark_detail::dspark_read_ids(&targets, &mask, 43, 129280, ids, mask_id, err); };
    bool ok = read() && ids == std::vector<int>{7, 0} && mask_id == 42;
    for (MetaType type : {MetaType::F32, MetaType::F64, MetaType::BOOL, MetaType::STRING}) {
        targets.elem = type;
        ok = !read() && ok;
    }
    targets.elem = MetaType::U32;
    for (MetaValue& item : targets.items) item.type = targets.elem;
    for (uint64_t bad : {uint64_t{7}, uint64_t{43}, uint64_t{1} << 32, UINT64_MAX}) {
        targets.items[1].u = bad;
        ok = !read() && ok;
    }
    targets.items[1].u = 0;
    for (uint64_t bad : {uint64_t{129280}, (uint64_t{1} << 32) + 42, UINT64_MAX}) {
        mask.u = bad;
        ok = !read() && ok;
    }
    for (MetaType type : {MetaType::F32, MetaType::BOOL, MetaType::ARRAY}) {
        mask.type = type;
        mask.u = 0;
        ok = !read() && ok;
    }
    std::printf("%-22s %s\n", "DSpark metadata IDs", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

void parity_dspark_validation() {
    using namespace dspark_detail;
    constexpr int all = kDsparkExperts;
    basalt::TensorInfo matrix{"hc_attn_fn.weight", {20480, 24}, 0, 32};
    std::string err;
    bool ok = dspark_fp32_matrix(&matrix, 20480, 24, err);
    for (const auto& shape : {std::vector<uint64_t>{24, 20480}, {20480 * 24}, {20480, 24, 1}}) {
        matrix.shape = shape;
        ok = !dspark_fp32_matrix(&matrix, 20480, 24, err) && ok;
    }
    matrix.shape = {20480, 24};
    const uint64_t end = matrix.offset + 20480 * 24 * sizeof(float);
    ok = dspark_tensor_ranges_problem({matrix}, end).empty() && ok;
    ok = dspark_tensor_ranges_problem({matrix}, end - 1).find("runs past") != std::string::npos && ok;
    matrix.offset = UINT64_MAX;
    ok = dspark_tensor_ranges_problem({matrix}, end).find("runs past") != std::string::npos && ok;
    matrix.type = GGML_TYPE_IQ2_XXS;
    ok = !dspark_fp32_matrix(&matrix, 20480, 24, err) && ok;
    matrix.shape = {20479, 24};
    ok = dspark_tensor_ranges_problem({matrix}, end).find("invalid shape") != std::string::npos && ok;
    matrix.shape = {20480, UINT64_MAX};
    ok = dspark_tensor_ranges_problem({matrix}, end).find("invalid shape") != std::string::npos && ok;

    basalt::TensorInfo gate_tensor{"blk.0.ffn_gate_exps.weight", {kIn, kFF, all}, GGML_TYPE_IQ2_XXS, 32};
    basalt::TensorInfo up_tensor{"blk.0.ffn_up_exps.weight", gate_tensor.shape, gate_tensor.type, 0};
    const uint64_t expert_tensor_bytes = basalt::tensor_payload_bytes(gate_tensor);
    up_tensor.offset = gate_tensor.offset + expert_tensor_bytes + 32;
    const uint64_t data_bytes = up_tensor.offset + expert_tensor_bytes;
    ok = dspark_tensor_ranges_problem({up_tensor, gate_tensor}, data_bytes).empty() && ok;
    up_tensor.offset -= 32;
    ok = dspark_tensor_ranges_problem({up_tensor, gate_tensor}, data_bytes).empty() && ok;
    for (const uint64_t offset : {gate_tensor.offset + 32, gate_tensor.offset}) {
        up_tensor.offset = offset;
        const auto problem = dspark_tensor_ranges_problem({up_tensor, gate_tensor}, data_bytes);
        ok = problem.find("overlaps") != std::string::npos && problem.find(gate_tensor.name) != std::string::npos &&
             problem.find(up_tensor.name) != std::string::npos && ok;
    }

    std::map<std::string, basalt::TensorInfo> tensors;
    const auto add = [&](const std::string& n, std::vector<uint64_t> shape, uint32_t type) {
        return tensors.emplace(n, basalt::TensorInfo{n, std::move(shape), type, 0}).first;
    };
    add("ffn_gate_exps.weight", {kIn, kFF, all}, GGML_TYPE_IQ2_XXS);
    auto up = add("ffn_up_exps.weight", {kIn, kFF, all}, GGML_TYPE_IQ2_XXS);
    auto down = add("ffn_down_exps.weight", {kFF, kIn, all}, GGML_TYPE_IQ2_XXS);
    auto router = add("ffn_gate_inp.weight", {kIn, all}, 0);
    add("exp_probs_b.bias", {all}, 0);
    const auto rejects = [&](const std::vector<int>& ids, const char* why) {
        const auto find = [&](const std::string& n) -> const basalt::TensorInfo* { return &tensors.at(n); };
        bool touched = false;
        const auto alloc = [&](void**, size_t) { touched = true; return false; };
        const auto queue = [&](uint64_t, size_t, void*) { touched = true; };
        RoutedWeights weights;
        err.clear();
        return !dspark_place_routed(weights, "", ids, find, alloc, queue, err) && !touched &&
               err.find(why) != std::string::npos;
    };
    up->second.type = GGML_TYPE_MXFP4;
    ok = rejects({0, 7, 127}, "must be all") && ok;
    up->second.type = GGML_TYPE_IQ2_XXS;
    down->second.shape = {kIn, kFF, all};
    ok = rejects({0, 7, 127}, "unexpected routed expert shape") && ok;
    down->second.shape = {kFF, kIn, all};
    router->second.shape = {all, kIn};
    ok = rejects({0, 7, 127}, "ffn_gate_inp.weight") && ok;
    router->second.shape = {kIn, all - 1};
    ok = rejects({0, 7, 127}, "ffn_gate_inp.weight") && ok;
    router->second.shape = {kIn, all};
    for (const auto& ids : {std::vector<int>{}, {-1}, {all}, {0, 0}, {2, 1}})
        ok = rejects(ids, "kept experts") && ok;
    std::printf("%-22s %s\n", "DSpark load validation", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

void parity_dspark_profiles() {
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() / ("ds41-dspark-" + std::to_string(std::random_device{}()) + ".prof");
    const auto resolve = [&](int count = 32) { return dspark_resolve_experts(path.string(), count); };
    const auto full = [](const auto& profile) {
        return profile.stages == dspark_kept_experts({}, kDsparkStages, kDsparkExperts, kDsparkExperts);
    };
    const auto fallback = [&] {
        const auto profile = resolve();
        return full(profile) && !profile.problem.empty();
    };
    bool ok = fallback();
    { std::ofstream out(path, std::ios::binary); }
    ok = fallback() && ok;
    const auto write = [&](uint32_t stages, uint32_t experts, bool complete, uint16_t last_id = 64) {
        const uint32_t header[] = {1, stages, experts, 32, 3};
        const uint16_t ids[] = {0, 127, 0, 77, 1, last_id};
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        if (complete) out.write(reinterpret_cast<const char*>(ids), sizeof(ids));
        return out.good();
    };
    ok = write(kDsparkStages, kDsparkExperts, false) && fallback() && ok;
    ok = write(kDsparkStages + 1, kDsparkExperts, true) && fallback() && ok;
    ok = write(kDsparkStages, kDsparkExperts + 1, true) && fallback() && ok;
    ok = write(kDsparkStages, kDsparkExperts, true, kDsparkExperts) && fallback() && ok;
    ok = write(kDsparkStages, kDsparkExperts, true) && ok;
    const auto profile = resolve();
    const auto expected = dspark_kept_experts({{0, 127}, {0, 77}, {1, 64}}, kDsparkStages, kDsparkExperts, 32);
    ok = profile.stages == expected && profile.problem.empty() && full(resolve(0)) &&
         full(resolve(kDsparkExperts)) && full(resolve(kDsparkExperts + 1)) && ok;
    fs::remove(path);
    std::printf("%-22s %s\n", "DSpark ranking fallback", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

// Use real tensor shapes and sparse fixture ranges so the test only stores the experts it keeps.
struct RoutedLoadFixture {
    struct Row {
        const uint8_t* src;
        size_t bytes;
    };
    std::map<std::string, basalt::TensorInfo> tensors;
    std::map<uint64_t, Row> rows;
    std::vector<std::unique_ptr<Dev<uint8_t>>> allocations;
    basalt::core::LoadPlan plan;
    uint64_t next_offset = 4096;

    void add(const std::string& name, std::vector<uint64_t> shape, uint32_t type, size_t row_bytes,
             const std::vector<int>& keep, const uint8_t* src, size_t stride) {
        tensors.emplace(name, basalt::TensorInfo{name, std::move(shape), type, next_offset});
        for (size_t i = 0; i < keep.size(); ++i)
            rows.emplace(next_offset + (size_t) keep[i] * row_bytes, Row{src + i * stride, row_bytes});
        next_offset += row_bytes * kDsparkExperts;
    }

    bool place(const std::string& prefix, const std::vector<int>& keep, dspark_detail::RoutedWeights& weights,
               std::string& err) {
        bool valid_ranges = true;
        const auto find = [&](const std::string& name) -> const basalt::TensorInfo* {
            const auto t = tensors.find(name);
            return t == tensors.end() ? nullptr : &t->second;
        };
        const auto alloc = [&](void** dst, size_t bytes) {
            allocations.push_back(std::make_unique<Dev<uint8_t>>(bytes));
            *dst = allocations.back()->p;
            return true;
        };
        const auto queue = [&](uint64_t offset, size_t bytes, void* dst) {
            const auto row = rows.find(offset);
            if (row == rows.end() || row->second.bytes != bytes) {
                valid_ranges = false;
                err = "unexpected selected row range at " + std::to_string(offset);
                return;
            }
            basalt::core::LoadItem item;
            item.from = row->second.src;
            item.bytes = bytes;
            item.dev = dst;
            check(cudaGetDevice(&item.device), "fixture device");
            plan.add(item);
        };
        return dspark_detail::dspark_place_routed(weights, prefix, keep, find, alloc, queue, err) && valid_ranges;
    }
};

void parity_iq2_load(cudaStream_t stream, const std::vector<uint8_t>& experts, const Dev<uint8_t>& ref_experts,
                     const basalt::kernels::NativeExpertLayout& layout, const Dev<float>& input,
                     const Dev<uint8_t>& input_q, const Dev<int32_t>& masks, int tokens,
                     const std::array<const std::vector<uint8_t>*, 3>& mx) {
    constexpr int kAll = kDsparkExperts;
    const std::vector<int> iq_ids{1, 7, 45, 122}, mx_ids{4, 17, 62, 115};
    const int kept = (int) iq_ids.size();
    std::vector<float> router_rows((size_t) kept * kIn), bias(kept);
    std::vector<float> full_rows((size_t) kAll * kIn), full_bias(kAll, -INFINITY);
    std::mt19937 rng(32);
    std::normal_distribution<float> nd(0.f, 0.02f);
    for (float& x : router_rows) x = nd(rng);
    for (int i = 0; i < kept; ++i) {
        const int e = iq_ids[i];
        bias[i] = nd(rng);
        full_bias[e] = bias[i];
        std::copy_n(router_rows.data() + (size_t) i * kIn, kIn, full_rows.data() + (size_t) e * kIn);
    }
    const std::array<const char*, 3> names{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    const std::array<size_t, 3> iq_offsets{0, layout.up_off, layout.down_off};
    const size_t mx_row = (size_t) kFF * mxfp4_row_bytes(kIn);
    RoutedLoadFixture fixture;
    for (int m = 0; m < 3; ++m) {
        const std::vector<uint64_t> shape = m == 2 ? std::vector<uint64_t>{kFF, kIn, kAll}
                                                    : std::vector<uint64_t>{kIn, kFF, kAll};
        fixture.add(std::string("blk.0.") + names[m], shape, GGML_TYPE_MXFP4, mx_row, mx_ids, mx[m]->data(), mx_row);
        fixture.add(std::string("blk.1.") + names[m], shape, GGML_TYPE_IQ2_XXS, layout.up_off, iq_ids,
                    experts.data() + iq_offsets[m], layout.bytes);
    }
    for (const auto* prefix : {"blk.0.", "blk.1."}) {
        const auto& ids = std::string(prefix) == "blk.0." ? mx_ids : iq_ids;
        fixture.add(std::string(prefix) + "ffn_gate_inp.weight", {kIn, kAll}, 0, kIn * sizeof(float), ids,
                    reinterpret_cast<const uint8_t*>(router_rows.data()), kIn * sizeof(float));
        fixture.add(std::string(prefix) + "exp_probs_b.bias", {kAll}, 0, sizeof(float), ids,
                    reinterpret_cast<const uint8_t*>(bias.data()), sizeof(float));
    }
    dspark_detail::RoutedWeights mixed_mx, mixed_iq;
    basalt::core::Loader loader(2);
    std::string err;
    if (!fixture.place("blk.0.", mx_ids, mixed_mx, err) || !fixture.place("blk.1.", iq_ids, mixed_iq, err) ||
        !loader.run(fixture.plan, err)) {
        std::printf("DSpark routed load FAIL %s\n", err.c_str());
        ++failures;
        return;
    }
    const auto matches = [](const void* dev, const void* src, size_t bytes) {
        std::vector<uint8_t> actual(bytes);
        check(basalt::core::device_copy(actual.data(), dev, bytes, cudaMemcpyDeviceToHost), "routed load download");
        return std::memcmp(actual.data(), src, bytes) == 0;
    };
    const std::array<const void*, 3> mx_loaded{mixed_mx.mx_gate, mixed_mx.mx_up, mixed_mx.mx_down};
    bool placed = mixed_mx.n_exp == kept && mixed_iq.n_exp == kept && !mixed_mx.native_experts && !mixed_iq.mx_gate;
    for (int m = 0; m < 3; ++m) placed = placed && matches(mx_loaded[m], mx[m]->data(), (size_t) kept * mx_row);
    const bool loaded = placed && matches(mixed_iq.native_experts, experts.data(), (size_t) kept * layout.bytes) &&
                matches(mixed_iq.router, router_rows.data(), router_rows.size() * sizeof(float)) &&
                matches(mixed_iq.router_bias, bias.data(), bias.size() * sizeof(float)) &&
                matches(mixed_mx.router, router_rows.data(), router_rows.size() * sizeof(float)) &&
                matches(mixed_mx.router_bias, bias.data(), bias.size() * sizeof(float));
    expect_bits("mixed routed load", loaded);
    if (!loaded) return;

    Dev<float> full_router(full_rows), full_router_bias(full_bias), logits((size_t) tokens * kAll),
        scores(tokens * kK), ref_scores(tokens * kK), out((size_t) tokens * kK * kOut);
    Dev<int32_t> routes(tokens * kK), full_routes(tokens * kK);
    Dev<uint8_t> group(dspark_moe_group_workspace_bytes()),
        scratch(basalt::kernels::native_expert_scratch_bytes(layout, tokens * kK));
    for (int width : {kT, tokens}) {
        RouterArgs args;
        args.n_embd = kIn;
        args.k = kK;
        args.weight_scale = 1.5f;
        args.n_expert = kAll;
        router(input.p, full_router.p, full_router_bias.p, width, args, logits.p, full_routes.p, ref_scores.p, stream);
        args.n_expert = mixed_iq.n_exp;
        router(input.p, mixed_iq.router, mixed_iq.router_bias, width, args, logits.p, routes.p, scores.p, stream);
        check(cudaStreamSynchronize(stream), "routed load routers");
        auto ref_ids = full_routes.down();
        const auto ids = routes.down();
        bool mapped = true;
        for (int i = 0; i < width * kK; ++i) {
            const auto slot = std::find(iq_ids.begin(), iq_ids.end(), ref_ids[i]);
            ref_ids[i] = (int32_t) (slot - iq_ids.begin());
            mapped = mapped && slot != iq_ids.end() && ids[i] == ref_ids[i];
        }
        const auto got_scores = scores.down(), want_scores = ref_scores.down();
        expect_bits(width == kT ? "IQ2 solo router" : "IQ2 batch router", mapped &&
                    std::memcmp(got_scores.data(), want_scores.data(), (size_t) width * kK * sizeof(float)) == 0);
        if (!mapped) continue;
        const int pairs = width * kK;
        const int stride = width == kT ? 0 : kT;
        const auto run = [&](const void* weights, const int32_t* ids_dev) {
            dspark_moe_group(ids_dev, width, kK, masks.p, stride, group.p, stream);
            dspark_moe_native_grouped(layout, weights, input_q.p, group.p, pairs, true, scratch.p, out.p, stream);
            check(cudaStreamSynchronize(stream), "routed load expert outputs");
            return out.down();
        };
        full_routes.up(ref_ids);
        const auto want = run(ref_experts.p, full_routes.p);
        const auto got = run(mixed_iq.native_experts, routes.p);
        expect_bits(width == kT ? "IQ2 solo loaded" : "IQ2 batch loaded",
                    std::memcmp(got.data(), want.data(), (size_t) pairs * kOut * sizeof(float)) == 0);
    }
}

void parity_iq2_experts(cudaStream_t stream, const std::array<const std::vector<uint8_t>*, 3>& mx) {
    using namespace basalt::kernels;

    constexpr int kSlots = kDsparkMaxBatchSlots, kTokens = kSlots * kT, kPairs = kTokens * kK, kExperts = 8;
    constexpr int kIq2 = GGML_TYPE_IQ2_XXS, kBlockBytes = 66;
    constexpr float kClamp = 10.f;
    const auto layout = native_expert_layout(kIq2, kIq2, kIn, kFF, kClamp, kIq2);
    const auto dequant = ggml_get_type_traits(GGML_TYPE_IQ2_XXS)->to_float;
    std::mt19937 rng(31);
    std::vector<uint8_t> experts((size_t) kExperts * layout.bytes);
    std::generate(experts.begin(), experts.end(), [&] { return (uint8_t) rng(); });
    for (size_t block = 0; block < experts.size(); block += kBlockBytes) {
        const uint16_t scale = (uint16_t) (0x1c00 + (rng() & 1023));
        experts[block] = (uint8_t) scale;
        experts[block + 1] = (uint8_t) (scale >> 8);
    }

    const auto x = dstest::randn((size_t) kTokens * kIn, 59);
    const std::vector<int32_t> live = {1, 0, kT, 2, 3, 1, 4, kT};
    std::vector<int32_t> ids(kPairs);
    for (int p = 0; p < kPairs; ++p) ids[p] = (p % kK + (p / kK)) % kExperts;
    Dev<uint8_t> dw(experts), dxq(native_q8_1_bytes(kIn, kTokens)), dgroup(dspark_moe_group_workspace_bytes()),
        scratch(native_expert_scratch_bytes(layout, kPairs));
    Dev<float> dx(x), out((size_t) kPairs * kOut);
    Dev<int32_t> droutes(ids), dlive(live);

    const auto dispatch = [&](void* st) {
        dspark_moe_group(droutes.p, kTokens, kK, dlive.p, kT, dgroup.p, st);
        dspark_moe_native_grouped(layout, dw.p, dxq.p, dgroup.p, kPairs, true, scratch.p, out.p, st);
    };
    native_quantize_q8_1(dx.p, dxq.p, kIn, kTokens, stream);
    check(cudaMemsetAsync(out.p, 0x55, out.n * sizeof(float), stream), "IQ2 output poison");
    dispatch(stream);
    check(cudaStreamSynchronize(stream), "IQ2 grouped experts");
    const auto got = out.down();
    const auto inputs = q8_1_values(dxq.down(), x.size());
    const auto active = [&](int token) { return token % kT < live[token / kT]; };

    // The grouped scratch keeps Q8_1 in live entry order and has no accessor for the clamped activation.
    // Rebuild it with the per-pair projections and clamped quantizer, in the same pair order as the output.
    const auto rounded_hidden = [&] {
        const size_t input_row_bytes = native_q8_1_bytes(kIn, 1), hidden_row_bytes = native_q8_1_bytes(kFF, 1);
        Dev<float> gate(kFF), up(kFF);
        Dev<uint8_t> hq(kPairs * hidden_row_bytes);
        check(cudaMemsetAsync(hq.p, 0, hq.n, stream), "IQ2 rounded hidden zero");
        for (int pair = 0; pair < kPairs; ++pair) {
            const int token = pair / kK;
            if (!active(token)) continue;
            const auto* input = dxq.p + (size_t) token * input_row_bytes;
            const auto* expert = dw.p + (size_t) ids[pair] * layout.bytes;
            iq_mmvq(kIq2, expert, input, gate.p, kIn, kFF, 1, stream);
            iq_mmvq(kIq2, expert + layout.up_off, input, up.p, kIn, kFF, 1, stream);
            swiglu_clamped_q8_1(gate.p, up.p, kClamp, hq.p + (size_t) pair * hidden_row_bytes, kFF, stream);
        }
        check(cudaStreamSynchronize(stream), "IQ2 rounded hidden reference");
        return q8_1_values(hq.down(), (size_t) kPairs * kFF);
    }();

    // Dequantize each weight row and accumulate in double for both hidden references.
    const auto dot = [](const float* row, const float* input, int length) {
        double value = 0;
        for (int i = 0; i < length; ++i) value += (double) row[i] * input[i];
        return value;
    };
    std::vector<float> expected(got.size()), hidden(kFF);
    std::vector<double> rounded_expected(got.size());
    float row[kIn];
    for (int pair = 0; pair < kPairs; ++pair) {
        const int token = pair / kK;
        if (!active(token)) continue;
        const auto* input = inputs.data() + (size_t) token * kIn;
        const auto* expert = experts.data() + (size_t) ids[pair] * layout.bytes;
        for (int r = 0; r < kFF; ++r) {
            dequant(expert + (size_t) r * layout.gu_row, row, kIn);
            const double gate = std::min(dot(row, input, kIn), (double) kClamp);
            dequant(expert + layout.up_off + (size_t) r * layout.up_row, row, kIn);
            const double up = std::clamp(dot(row, input, kIn), -(double) kClamp, (double) kClamp);
            hidden[r] = (float) (gate / (1.0 + std::exp(-gate)) * up);
        }
        const auto* rounded = rounded_hidden.data() + (size_t) pair * kFF;
        for (int r = 0; r < kOut; ++r) {
            const size_t index = (size_t) pair * kOut + r;
            dequant(expert + layout.down_off + (size_t) r * layout.d_row, row, kFF);
            expected[index] = (float) dot(row, hidden.data(), kFF);
            rounded_expected[index] = dot(row, rounded, kFF);
        }
    }
    const auto error = dstest::compare(got, expected, 1e-2);
    std::printf("IQ2 CPU reference      rms_rel %.2e max_abs %.2e max_rel %.2e\n",
                error.rms_rel, error.max_abs, error.max_rel);
    verdict("IQ2 Q8_1 hidden vs unrounded CPU", error, 3e-2);
    // IQ2_XXS truncates the scaled integer subtotal in each 32-value part before FP32 accumulation.
    constexpr double kDownTol = 5e-4;
    const auto rounded_error = dstest::compare(got, rounded_expected, 1e-2);
    const bool rounded_ok = rounded_error.rms_rel < kDownTol;
    std::printf("IQ2 down vs rounded-hidden CPU  rms_rel %.2e (limit %.2e) max_abs %.2e max_rel %.2e (floor 1e-2)  %s\n",
                rounded_error.rms_rel, kDownTol, rounded_error.max_abs, rounded_error.max_rel, rounded_ok ? "ok" : "FAIL");
    if (!rounded_ok) ++failures;

    // Independent routing metadata for the existing native expert kernel.
    std::vector<unsigned long long> pointers;
    std::vector<int32_t> starts{0}, dest, tokens;
    for (int e = 0; e < kExperts; ++e) {
        for (int p = 0; p < kPairs; ++p) {
            if (ids[p] != e || !active(p / kK)) continue;
            dest.push_back(p);
            tokens.push_back(p / kK);
        }
        if (dest.size() == (size_t) starts.back()) continue;
        pointers.push_back(reinterpret_cast<unsigned long long>(dw.p + (size_t) e * layout.bytes));
        starts.push_back((int32_t) dest.size());
    }
    Dev<unsigned long long> dptr(pointers);
    Dev<int32_t> dstarts(starts), dcount(std::vector<int32_t>{(int32_t) pointers.size()}), ddest(dest), dtokens(tokens);
    Dev<float> dref(out.n);
    check(cudaMemsetAsync(dref.p, 0, dref.n * sizeof(float), stream), "IQ2 native reference zero");
    native_expert_grouped(layout, dptr.p, dstarts.p, dcount.p, ddest.p, dtokens.p, pointers.size(), kPairs,
                          dxq.p, scratch.p, dref.p, stream);
    check(cudaStreamSynchronize(stream), "IQ2 native reference");
    const auto reference = dref.down();
    const auto native_err = dstest::compare(got, reference, 1e-2);
    std::printf("IQ2 native reference   max_abs %.2e max_rel %.2e\n", native_err.max_abs, native_err.max_rel);
    expect_bits("IQ2 group and live", same_bits(got, reference));

    constexpr int kRow = 2 * kT + 3;
    dspark_moe_group(droutes.p + kRow * kK, 1, kK, nullptr, 0, dgroup.p, stream);
    dspark_moe_native_grouped(layout, dw.p, dxq.p + (size_t) kRow * native_q8_1_bytes(kIn, 1), dgroup.p, kK,
                              false, scratch.p, out.p, stream);
    check(cudaStreamSynchronize(stream), "IQ2 row at width one");
    const auto solo = out.down();
    expect_bits("IQ2 width and position", std::memcmp(solo.data(), got.data() + (size_t) kRow * kK * kOut,
                                                       (size_t) kK * kOut * sizeof(float)) == 0);

    dspark_iq2_replay(layout, dw, dxq, dgroup, scratch, out, droutes, ids, live, got, stream);

    const double usec = dstest::bench_stream_us(dispatch, 100);
    std::printf("DSpark IQ2 grouped geometry: %d rows, %d potential pairs, %zu live pairs, %zu distinct experts\n",
                kTokens, kPairs, dest.size(), pointers.size());
    dstest::bench_line("DSpark IQ2 grouped experts", usec, (double) pointers.size() * layout.bytes);
    parity_iq2_load(stream, experts, dw, layout, dx, dxq, dlive, kTokens, mx);
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    // ---- routed experts
    const auto gate = random_mxfp4(rng, (size_t) kE * kFF, kIn), up = random_mxfp4(rng, (size_t) kE * kFF, kIn);
    const auto down = random_mxfp4(rng, (size_t) kE * kOut, kFF);
    std::vector<float> x((size_t) kT * kIn);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids(kT * kK);
    for (int p = 0; p < kT * kK; ++p) ids[p] = (int32_t) (rng() % kE);
    Dev<uint8_t> dg(gate), du(up), dd(down);
    Dev<float> dx(x), dout((size_t) kT * kK * kOut);
    Dev<int32_t> did(ids);
    cudaStream_t qs;
    check(cudaStreamCreate(&qs), "stream");
    Dev<uint8_t> dxq(basalt::kernels::native_q8_1_bytes(kIn, kT)), dhq(basalt::kernels::native_q8_1_bytes(kT * kK * kFF, 1));
    basalt::kernels::native_quantize_q8_1(dx.p, dxq.p, kIn, kT, qs);
    dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, did.p, kT, kK, 10.f, nullptr, dhq.p, qs);
    dspark_moe_down(dd.p, kFF, kOut, dhq.p, did.p, kT, kK, nullptr, dout.p, qs);
    check(cudaDeviceSynchronize(), "experts");
    // the references take the values the q8_1 activations stand for
    const std::vector<float> xv = q8_1_values(dxq.down(), x.size());
    std::vector<float> h_ref((size_t) kT * kK * kFF), o_ref((size_t) kT * kK * kOut);
    for (int p = 0; p < kT * kK; ++p) {
        const int t = p / kK, e = ids[p];
        for (int r = 0; r < kFF; ++r) {
            const double g = std::fmin(row_dot(&gate[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &xv[(size_t) t * kIn], kIn), 10.0);
            const double u = std::fmin(std::fmax(row_dot(&up[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &xv[(size_t) t * kIn], kIn), -10.0), 10.0);
            h_ref[(size_t) p * kFF + r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
    }
    const std::vector<uint8_t> hq_got = dhq.down();
    const std::vector<float> hv = q8_1_values(hq_got, h_ref.size());
    verdict("moe gate_up (q8_1)", dstest::compare(hv, h_ref, 1e-2), 3e-2);
    {   // against fp32 activations, what the kernels before q8_1 computed: the activations' rounding
        std::vector<float> h32(h_ref.size());
        for (int p = 0; p < kT * kK; ++p) {
            const int t = p / kK, e = ids[p];
            for (int r = 0; r < kFF; ++r) {
                const double g = std::fmin(row_dot(&gate[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &x[(size_t) t * kIn], kIn), 10.0);
                const double u = std::fmin(std::fmax(row_dot(&up[((size_t) e * kFF + r) * mxfp4_row_bytes(kIn)], &x[(size_t) t * kIn], kIn), -10.0), 10.0);
                h32[(size_t) p * kFF + r] = (float) (g / (1.0 + std::exp(-g)) * u);
            }
        }
        verdict("moe gate_up vs fp32 x", dstest::compare(hv, h32, 1e-2), 3e-2);
    }
    const std::vector<float> o_got = dout.down();
    for (int p = 0; p < kT * kK; ++p)
        for (int r = 0; r < kOut; ++r)
            o_ref[(size_t) p * kOut + r] = (float) row_dot(&down[((size_t) ids[p] * kOut + r) * mxfp4_row_bytes(kFF)], &hv[(size_t) p * kFF], kFF);
    verdict("moe down", dstest::compare(o_got, o_ref, 1e-2), 1e-4);
    {   // against the fp32 hidden rows
        std::vector<float> o32(o_ref.size());
        for (int p = 0; p < kT * kK; ++p)
            for (int r = 0; r < kOut; ++r)
                o32[(size_t) p * kOut + r] = (float) row_dot(&down[((size_t) ids[p] * kOut + r) * mxfp4_row_bytes(kFF)], &h_ref[(size_t) p * kFF], kFF);
        verdict("moe down vs fp32 h", dstest::compare(o_got, o32, 1e-2), 3e-2);
    }
    {   // frozen: the quantized hidden state and down output hash to the bits of the dp4a kernels
        constexpr uint64_t kFrozen = 0xaab7159af4b976c7ull;
        uint64_t hh = 1469598103934665603ull;
        for (uint8_t b : hq_got) hh = (hh ^ b) * 1099511628211ull;
        const uint8_t* ob = reinterpret_cast<const uint8_t*>(o_got.data());
        for (size_t i = 0; i < o_got.size() * sizeof(float); ++i) hh = (hh ^ ob[i]) * 1099511628211ull;
        const bool ok = hh == kFrozen;
        std::printf("moe frozen             %016llx (want %016llx)  %s\n", (unsigned long long) hh, (unsigned long long) kFrozen, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }
    {   // a head that reads two rows: the other rows are skipped (zeros out of down), the two keep their bits
        Dev<int32_t> dlive(std::vector<int32_t>{2});
        Dev<float> dout2((size_t) kT * kK * kOut);
        Dev<uint8_t> dhq2(basalt::kernels::native_q8_1_bytes(kT * kK * kFF, 1));
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, did.p, kT, kK, 10.f, dlive.p, dhq2.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, dhq2.p, did.p, kT, kK, dlive.p, dout2.p, qs);
        check(cudaDeviceSynchronize(), "live rows");
        const std::vector<float> b = dout2.down();
        const std::vector<uint8_t> hqb = dhq2.down();
        const size_t live_hq = basalt::kernels::native_q8_1_bytes(2 * kK * kFF, 1), live_o = (size_t) 2 * kK * kOut;
        bool same = std::memcmp(o_got.data(), b.data(), live_o * 4) == 0 && std::memcmp(hq_got.data(), hqb.data(), live_hq) == 0;
        const std::vector<float> zeros(b.size() - live_o);
        same = same && std::memcmp(b.data() + live_o, zeros.data(), zeros.size() * sizeof(float)) == 0;
        std::printf("%-22s %s\n", "moe live rows", same ? "bitwise" : "FAIL");
        if (!same) ++failures;
    }
    {   // a token's q8_1 hidden state and down output must not depend on the block width or token position
        constexpr int kRow = 2;
        const size_t xq_row = basalt::kernels::native_q8_1_bytes(kIn, 1);
        const size_t hq_row = basalt::kernels::native_q8_1_bytes(kK * kFF, 1);
        const size_t o_row = (size_t) kK * kOut;
        Dev<uint8_t> dhq1(hq_row);
        Dev<float> dout1(o_row);
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p + (size_t) kRow * xq_row, did.p + kRow * kK, 1, kK, 10.f, nullptr, dhq1.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, dhq1.p, did.p + kRow * kK, 1, kK, nullptr, dout1.p, qs);
        check(cudaDeviceSynchronize(), "width independence");
        const auto hq1 = dhq1.down();
        const auto o1 = dout1.down();
        const bool same = std::memcmp(hq1.data(), hq_got.data() + (size_t) kRow * hq_row, hq_row) == 0 &&
                          std::memcmp(o1.data(), o_got.data() + (size_t) kRow * o_row, o_row * 4) == 0;
        std::printf("%-22s %s\n", "moe width indep", same ? "bitwise" : "FAIL");
        if (!same) ++failures;
    }
    {   // grouped cp.async MoE: bitwise match on full block (kFrozen), live=2, live=0, duplicate experts, and T=1
        Dev<uint8_t> dgws(dspark_moe_group_workspace_bytes());
        Dev<uint8_t> ghq(basalt::kernels::native_q8_1_bytes(kT * kK * kFF, 1));
        Dev<float> gout((size_t) kT * kK * kOut);
        dspark_moe_group(did.p, kT, kK, nullptr, 0, dgws.p, qs);
        dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dxq.p, dgws.p, kT * kK, 10.f, ghq.p, qs);
        dspark_moe_down_grouped(dd.p, kFF, kOut, ghq.p, dgws.p, kT * kK, false, gout.p, qs);
        check(cudaStreamSynchronize(qs), "grouped moe");
        bool gok = ghq.down() == hq_got && same_bits(gout.down(), o_got);

        // live = 2 (live pairs match, dead pairs exact zero)
        Dev<int32_t> dlive2(std::vector<int32_t>{2});
        check(cudaMemset(gout.p, 0x55, gout.n * sizeof(float)), "gout poison");
        dspark_moe_group(did.p, kT, kK, dlive2.p, 0, dgws.p, qs);
        dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dxq.p, dgws.p, kT * kK, 10.f, ghq.p, qs);
        dspark_moe_down_grouped(dd.p, kFF, kOut, ghq.p, dgws.p, kT * kK, true, gout.p, qs);
        check(cudaStreamSynchronize(qs), "grouped moe live=2");
        const auto go2 = gout.down();
        const auto gh2 = ghq.down();
        const size_t live_hq = basalt::kernels::native_q8_1_bytes(2 * kK * kFF, 1), live_o = (size_t) 2 * kK * kOut;
        gok = gok && std::memcmp(o_got.data(), go2.data(), live_o * 4) == 0 &&
              std::memcmp(hq_got.data(), gh2.data(), live_hq) == 0;
        const std::vector<float> zeros(go2.size());
        gok = gok && std::memcmp(go2.data() + live_o, zeros.data(), (go2.size() - live_o) * sizeof(float)) == 0;

        // live = 0 (all dead -> all exact zero)
        Dev<int32_t> dlive0(std::vector<int32_t>{0});
        check(cudaMemset(gout.p, 0x55, gout.n * sizeof(float)), "gout poison0");
        dspark_moe_group(did.p, kT, kK, dlive0.p, 0, dgws.p, qs);
        dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dxq.p, dgws.p, kT * kK, 10.f, ghq.p, qs);
        dspark_moe_down_grouped(dd.p, kFF, kOut, ghq.p, dgws.p, kT * kK, true, gout.p, qs);
        check(cudaStreamSynchronize(qs), "grouped moe live=0");
        gok = gok && same_bits(gout.down(), zeros);

        // heavy expert sharing (all 15 pairs from 2 experts, >5 pairs in a single group)
        std::vector<int32_t> dup_ids(kT * kK);
        for (int p = 0; p < kT * kK; ++p) dup_ids[p] = (p % 2 == 0) ? 3 : 11;
        Dev<int32_t> ddup(dup_ids);
        Dev<uint8_t> rhq_d(dhq.n);
        Dev<float> rout_d(dout.n);
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, ddup.p, kT, kK, 10.f, nullptr, rhq_d.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, rhq_d.p, ddup.p, kT, kK, nullptr, rout_d.p, qs);
        dspark_moe_group(ddup.p, kT, kK, nullptr, 0, dgws.p, qs);
        dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dxq.p, dgws.p, kT * kK, 10.f, ghq.p, qs);
        dspark_moe_down_grouped(dd.p, kFF, kOut, ghq.p, dgws.p, kT * kK, false, gout.p, qs);
        check(cudaStreamSynchronize(qs), "grouped moe dup");
        gok = gok && ghq.down() == rhq_d.down() && same_bits(gout.down(), rout_d.down());

        std::printf("%-22s %s\n", "moe grouped cpasync", gok ? "bitwise" : "FAIL");
        if (!gok) ++failures;

        // PDL-chained grouped cp.async (exercises k_down_cpasync<72, true> weight preloading): full and live=2
        bool pok = true;
        {
            check(cudaMemset(gout.p, 0x55, gout.n * sizeof(float)), "gout poison pdl");
            {
                const basalt::kernels::PdlScope pdl(true, true);
                dspark_moe_group(did.p, kT, kK, nullptr, 0, dgws.p, qs);
                dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dxq.p, dgws.p, kT * kK, 10.f, ghq.p, qs);
                dspark_moe_down_grouped(dd.p, kFF, kOut, ghq.p, dgws.p, kT * kK, false, gout.p, qs);
            }
            check(cudaStreamSynchronize(qs), "grouped moe pdl");
            pok = pok && ghq.down() == hq_got && gout.down() == o_got;

            check(cudaMemset(gout.p, 0x55, gout.n * sizeof(float)), "gout poison pdl live=2");
            {
                const basalt::kernels::PdlScope pdl(true, true);
                dspark_moe_group(did.p, kT, kK, dlive2.p, 0, dgws.p, qs);
                dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dxq.p, dgws.p, kT * kK, 10.f, ghq.p, qs);
                dspark_moe_down_grouped(dd.p, kFF, kOut, ghq.p, dgws.p, kT * kK, true, gout.p, qs);
            }
            check(cudaStreamSynchronize(qs), "grouped moe pdl live=2");
            const auto gp2 = gout.down();
            const auto ghp2 = ghq.down();
            pok = pok && std::memcmp(o_got.data(), gp2.data(), live_o * 4) == 0 &&
                  std::memcmp(hq_got.data(), ghp2.data(), live_hq) == 0;
            for (size_t i = live_o; i < gp2.size(); ++i) pok = pok && gp2[i] == 0.f;
        }
        std::printf("%-22s %s\n", "moe grouped pdl", pok ? "bitwise" : "FAIL");
        if (!pok) ++failures;
    }

    parity_dspark_ids();
    parity_dspark_validation();
    parity_dspark_profiles();
    parity_iq2_experts(qs, {&gate, &up, &down});

    // ---- combine
    std::vector<float> w(kT * kK), sh((size_t) kT * kOut);
    for (float& v : w) v = nd(rng);
    for (float& v : sh) v = nd(rng);
    Dev<float> dw(w), dsh(sh), dc((size_t) kT * kOut);
    dspark_moe_combine(dout.p, dw.p, dsh.p, kT, kK, kOut, dc.p, nullptr);
    check(cudaDeviceSynchronize(), "combine");
    std::vector<float> c_ref((size_t) kT * kOut);
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < kOut; ++i) {
            double s = sh[(size_t) t * kOut + i];
            for (int k = 0; k < kK; ++k) s += (double) w[t * kK + k] * o_ref[((size_t) t * kK + k) * kOut + i];
            c_ref[(size_t) t * kOut + i] = (float) s;
        }
    verdict("moe combine", dstest::compare(dc.down(), c_ref, 1e-2), 1e-4);

    // ---- latent rotation
    std::vector<float> raw((size_t) kT * 512), nw(512), freq(32);
    for (float& v : raw) v = nd(rng);
    for (float& v : nw) v = 0.5f + std::fabs(nd(rng));
    for (int i = 0; i < 32; ++i) freq[i] = std::pow(10000.f, -(float) i / 32.f);
    std::vector<int32_t> pos = {1000, 1001, 1002, 1003, 1004};
    Dev<float> draw(raw), dnw(nw), dfreq(freq), dkv((size_t) kT * 512);
    Dev<int32_t> dpos(pos);
    Dev<uint16_t> dring((size_t) 132 * 512);
    dspark_kv_rope(draw.p, dnw.p, dpos.p, kT, 1e-20f, dfreq.p, dkv.p, dring.p, 132, nullptr);
    check(cudaDeviceSynchronize(), "kv_rope");
    std::vector<float> kv_ref((size_t) kT * 512);
    for (int t = 0; t < kT; ++t) {
        double ss = 0;
        for (int c = 0; c < 512; ++c) ss += (double) raw[(size_t) t * 512 + c] * raw[(size_t) t * 512 + c];
        const double r = 1.0 / std::sqrt(ss / 512 + 1e-20);
        std::vector<double> y(512);
        for (int c = 0; c < 512; ++c) y[c] = raw[(size_t) t * 512 + c] * r * nw[c];
        for (int c = 0; c < 448; ++c) kv_ref[(size_t) t * 512 + c] = (float) y[c];
        for (int p = 0; p < 32; ++p) {
            const double a = pos[t] * (double) freq[p], co = std::cos(a), s = std::sin(a);
            kv_ref[(size_t) t * 512 + 448 + 2 * p] = (float) (y[448 + 2 * p] * co - y[449 + 2 * p] * s);
            kv_ref[(size_t) t * 512 + 449 + 2 * p] = (float) (y[448 + 2 * p] * s + y[449 + 2 * p] * co);
        }
    }
    verdict("kv rope", dstest::compare(dkv.down(), kv_ref, 1e-2), 1e-5);

    // ---- stream mean, per row and independent of how many rows share a launch
    {
        constexpr int kR = 3, kStride = 3 * kOut;
        std::vector<float> streams((size_t) kR * 4 * kOut);
        for (float& v : streams) v = nd(rng);
        Dev<float> ds(streams), dm((size_t) kR * kStride), dm1((size_t) kStride);
        dspark_hc_mean(ds.p, kR, kOut, dm.p, kStride, nullptr);
        dspark_hc_mean(ds.p + (size_t) 4 * kOut, 1, kOut, dm1.p, kStride, nullptr);
        check(cudaDeviceSynchronize(), "hc_mean");
        std::vector<float> m_ref((size_t) kR * kStride, 0.f);
        const std::vector<float> got = dm.down();
        for (int r = 0; r < kR; ++r)
            for (int i = 0; i < kOut; ++i) {
                double acc = 0;
                for (int c = 0; c < 4; ++c) acc += streams[((size_t) r * 4 + c) * kOut + i];
                m_ref[(size_t) r * kStride + i] = (float) (acc * 0.25);
            }
        std::vector<float> got_rows, ref_rows;
        for (int r = 0; r < kR; ++r) {
            got_rows.insert(got_rows.end(), got.begin() + (size_t) r * kStride, got.begin() + (size_t) r * kStride + kOut);
            ref_rows.insert(ref_rows.end(), m_ref.begin() + (size_t) r * kStride, m_ref.begin() + (size_t) r * kStride + kOut);
        }
        verdict("stream mean", dstest::compare(got_rows, ref_rows, 1e-2), 1e-6);
        const std::vector<float> one = dm1.down();
        const bool same = std::memcmp(one.data(), got.data() + (size_t) kStride, (size_t) kOut * sizeof(float)) == 0;
        std::printf("%-22s %s\n", "stream mean width", same ? "ok" : "FAIL");
        if (!same) ++failures;
    }

    // ---- Markov bias and confidence
    constexpr int kV = 129280;
    std::vector<uint16_t> w2((size_t) kV * 256), w1((size_t) 8 * 256);
    auto bf16 = [&](float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) (b >> 16); };
    auto unbf = [&](uint16_t h) { uint32_t b = (uint32_t) h << 16; float f; std::memcpy(&f, &b, 4); return f; };
    for (uint16_t& v : w2) v = bf16(0.1f * nd(rng));
    for (uint16_t& v : w1) v = bf16(nd(rng));
    std::vector<float> logits(kV);
    for (float& v : logits) v = nd(rng);
    std::vector<int32_t> tok = {5};
    Dev<uint16_t> dw2(w2), dw1(w1);
    Dev<float> dlog(logits), dcol(kV), dp(256);
    Dev<int32_t> dtok(tok);
    dspark_markov_gather(dw1.p, dtok.p, dp.p, nullptr);
    dspark_markov_bias(dw2.p, dp.p, dlog.p, kV, dcol.p, nullptr);
    check(cudaDeviceSynchronize(), "markov");
    std::vector<float> p_ref(256), col_ref(kV);
    for (int r = 0; r < 256; ++r) p_ref[r] = unbf(w1[5 * 256 + r]);
    verdict("markov gather", dstest::compare(dp.down(), p_ref, 1e-3), 1e-7);
    for (int v = 0; v < kV; ++v) {
        double s = logits[v];
        for (int r = 0; r < 256; ++r) s += (double) unbf(w2[(size_t) v * 256 + r]) * p_ref[r];
        col_ref[v] = (float) s;
    }
    verdict("markov bias", dstest::compare(dcol.down(), col_ref, 1e-2), 1e-5);
    std::vector<float> cw(5120 + 256), hh(5120);
    for (float& v : cw) v = 0.05f * nd(rng);
    for (float& v : hh) v = nd(rng);
    Dev<float> dcw(cw), dhh(hh), dcf(1);
    dspark_conf(dcw.p, dhh.p, dp.p, 5120, dcf.p, nullptr);
    check(cudaDeviceSynchronize(), "conf");
    double s = 0;
    for (int i = 0; i < 5120; ++i) s += (double) cw[i] * hh[i];
    for (int i = 0; i < 256; ++i) s += (double) cw[5120 + i] * p_ref[i];
    verdict("confidence", dstest::compare(dcf.down(), std::vector<float>{(float) (1.0 / (1.0 + std::exp(-s)))}, 1e-3), 1e-5);
    {   // fused solo Markov + conf + argmax and bias_conf vs standalone kernels (including ties and odd vocab)
        Dev<float> dchp(256), dcol_f(kV), dcf_f(1), dcf_g(1);
        Dev<int32_t> dtok_ref(1), dtok_f(1);
        Dev<uint8_t> dam_ws(argmax_workspace_bytes()), dm_ws(dspark_markov_workspace_bytes());
        check(cudaMemset(dam_ws.p, 0, dam_ws.n), "am_ws zero");
        check(cudaMemset(dm_ws.p, 0, dm_ws.n), "m_ws zero");
        argmax_index(dcol.p, kV, dtok_ref.p, dam_ws.p, qs);
        dspark_conf_h(dcw.p, dhh.p, 1, 1, 5120, 1, 1, dchp.p, qs);
        dspark_markov_bias_conf(dw1.p, dw2.p, dlog.p, dcw.p + 5120, dchp.p, dtok.p, kV, dcol_f.p, dcf_f.p, qs);
        dspark_markov_step_greedy(dw1.p, dw2.p, dlog.p, dcw.p + 5120, dchp.p, dtok.p, kV, dtok_f.p, dcf_g.p, dm_ws.p,
                                  qs);
        check(cudaStreamSynchronize(qs), "fused markov solo");
        const auto cf_ref = dcf.down();
        bool fok = same_bits(dcol.down(), dcol_f.down()) && same_bits(cf_ref, dcf_f.down()) && same_bits(cf_ref, dcf_g.down()) &&
                   dtok_ref.down() == dtok_f.down();
        // non-multiple-of-4 vocab (1003) and tiny vocab (3) with exact ties
        for (int tv : {1003, 3}) {
            std::vector<float> tl((size_t) tv);
            for (int v = 0; v < tv; ++v) tl[(size_t) v] = -1.0f;
            tl[1] = 50.0f;
            if (tv > 2) tl[(size_t) (tv - 1)] = 50.0f;
            Dev<float> dtl(tl), dcl_r(tv), dcl_f(tv);
            dspark_markov_bias(dw2.p, dp.p, dtl.p, tv, dcl_r.p, qs);
            argmax_index(dcl_r.p, tv, dtok_ref.p, dam_ws.p, qs);
            dspark_markov_bias_conf(dw1.p, dw2.p, dtl.p, dcw.p + 5120, dchp.p, dtok.p, tv, dcl_f.p, dcf_f.p, qs);
            dspark_markov_step_greedy(dw1.p, dw2.p, dtl.p, dcw.p + 5120, dchp.p, dtok.p, tv, dtok_f.p, dcf_g.p,
                                      dm_ws.p, qs);
            check(cudaStreamSynchronize(qs), "fused markov odd v");
            fok = fok && same_bits(dcl_r.down(), dcl_f.down()) && dtok_ref.down() == dtok_f.down() && same_bits(cf_ref, dcf_g.down());
        }
        std::printf("%-22s %s\n", "markov fused solo", fok ? "bitwise" : "FAIL");
        if (!fok) ++failures;
    }

    // ---- kept experts: the ranking's first per stage, topped up in index order, ascending
    {
        std::vector<std::pair<int32_t, int32_t>> ranked;
        for (int e = 127; e >= 0; --e) ranked.push_back({0, e});                  // stage 0: most routed is the highest index
        for (int e = 0; e < 20; ++e) ranked.push_back({1, (e * 37) % 128});      // stage 1: names fewer than it keeps
        ranked.push_back({7, 3});                                               // out of range: ignored
        const auto kept = dspark_kept_experts(ranked, 3, 128, 32);
        bool ok = kept.size() == 3;
        for (const auto& k : kept) ok = ok && k.size() == 32 && std::is_sorted(k.begin(), k.end());
        ok = ok && kept[0].front() == 96 && kept[0].back() == 127;               // 96..127
        for (int e = 0; e < 20 && ok; ++e) ok = std::binary_search(kept[1].begin(), kept[1].end(), (e * 37) % 128);
        ok = ok && kept[2].front() == 0 && kept[2].back() == 31;                 // no ranking: the first 32
        std::printf("%-22s %s\n", "kept experts", ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }

    // ---- a kept subset against the whole: the experts by remapped ids, the router with the rest's bias at -inf, bit for bit
    {
        const std::vector<int> keep = {1, 4, 5, 9, 12, 13, 14, 15};
        const size_t gu_one = (size_t) kFF * mxfp4_row_bytes(kIn), d_one = (size_t) kOut * mxfp4_row_bytes(kFF);
        std::vector<uint8_t> kg(keep.size() * gu_one + kMxfp4Pad), ku(keep.size() * gu_one + kMxfp4Pad), kd(keep.size() * d_one + kMxfp4Pad);
        for (size_t i = 0; i < keep.size(); ++i) {
            std::memcpy(&kg[i * gu_one], &gate[(size_t) keep[i] * gu_one], gu_one);
            std::memcpy(&ku[i * gu_one], &up[(size_t) keep[i] * gu_one], gu_one);
            std::memcpy(&kd[i * d_one], &down[(size_t) keep[i] * d_one], d_one);
        }
        std::vector<int32_t> cid(kT * kK), fid(kT * kK);
        for (int p = 0; p < kT * kK; ++p) {
            cid[p] = (int32_t) (rng() % keep.size());
            fid[p] = keep[(size_t) cid[p]];
        }
        Dev<uint8_t> dkg(kg), dku(ku), dkd(kd);
        Dev<int32_t> dcid(cid), dfid(fid);
        Dev<float> o1((size_t) kT * kK * kOut), o2((size_t) kT * kK * kOut);
        Dev<uint8_t> hq1(dhq.n), hq2(dhq.n);
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, dfid.p, kT, kK, 10.f, nullptr, hq1.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, hq1.p, dfid.p, kT, kK, nullptr, o1.p, qs);
        dspark_moe_gate_up(dkg.p, dku.p, kIn, kFF, dxq.p, dcid.p, kT, kK, 10.f, nullptr, hq2.p, qs);
        dspark_moe_down(dkd.p, kFF, kOut, hq2.p, dcid.p, kT, kK, nullptr, o2.p, qs);
        check(cudaDeviceSynchronize(), "kept experts");
        const bool same_e = same_bits(o1.down(), o2.down()) && hq1.down() == hq2.down();

        constexpr int kAll = 128, kKeep = 32;
        std::vector<float> rw((size_t) kAll * kIn), rb(kAll);
        for (float& v : rw) v = 0.02f * nd(rng);
        for (float& v : rb) v = 0.1f * nd(rng);
        std::vector<int> rk;
        for (int e = 0; e < kAll; ++e)
            if (rng() % 4 == 0 && (int) rk.size() < kKeep) rk.push_back(e);
        for (int e = 0; (int) rk.size() < kKeep; ++e)
            if (!std::binary_search(rk.begin(), rk.end(), e)) { rk.push_back(e); std::sort(rk.begin(), rk.end()); }
        std::vector<float> masked = rb, krw((size_t) kKeep * kIn), krb(kKeep);
        for (int e = 0; e < kAll; ++e)
            if (!std::binary_search(rk.begin(), rk.end(), e)) masked[(size_t) e] = -INFINITY;
        for (int i = 0; i < kKeep; ++i) {
            std::memcpy(&krw[(size_t) i * kIn], &rw[(size_t) rk[(size_t) i] * kIn], (size_t) kIn * 4);
            krb[(size_t) i] = rb[(size_t) rk[(size_t) i]];
        }
        Dev<float> drw(rw), dmb(masked), dkrw(krw), dkrb(krb), l1((size_t) kT * kAll), l2((size_t) kT * kKeep), w1(kT * kK), w2(kT * kK);
        Dev<int32_t> i1(kT * kK), i2(kT * kK);
        RouterArgs ra;
        ra.n_embd = kIn;
        ra.k = kK;
        ra.n_expert = kAll;
        router(dx.p, drw.p, dmb.p, kT, ra, l1.p, i1.p, w1.p, nullptr);
        ra.n_expert = kKeep;
        router(dx.p, dkrw.p, dkrb.p, kT, ra, l2.p, i2.p, w2.p, nullptr);
        check(cudaDeviceSynchronize(), "kept router");
        const auto gi1 = i1.down(), gi2 = i2.down();
        bool same_r = same_bits(w1.down(), w2.down());
        for (int p = 0; p < kT * kK; ++p) same_r = same_r && gi2[p] >= 0 && gi2[p] < kKeep && gi1[p] == rk[(size_t) gi2[p]];
        std::printf("%-22s experts %s, router %s\n", "kept against whole", same_e ? "bit for bit" : "DIFFER", same_r ? "bit for bit" : "DIFFER");
        if (!same_e || !same_r) ++failures;
    }

    // ---- microbench: one layer's expert work for a 5-row block (bytes are what the kernels touch)
    float ms = 0;
    cudaEventRecord(e0, qs);
    constexpr int kReps = 20;
    for (int i = 0; i < kReps; ++i) {
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dxq.p, did.p, kT, kK, 10.f, nullptr, dhq.p, qs);
        dspark_moe_down(dd.p, kFF, kOut, dhq.p, did.p, kT, kK, nullptr, dout.p, qs);
    }
    cudaEventRecord(e1, qs);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    const double bytes = (double) kT * kK * (2.0 * kFF * mxfp4_row_bytes(kIn) + (double) kOut * mxfp4_row_bytes(kFF));
    std::printf("bench: 5 rows x top-3 expert layer %.1f us (%.0f GB/s of pair-reads)\n", 1000.0 * ms / kReps,
                bytes / (ms / kReps * 1e-3) / 1e9);
    {
        Dev<uint8_t> dgws_b(dspark_moe_group_workspace_bytes());
        float ms_g = 0;
        cudaEventRecord(e0, qs);
        for (int i = 0; i < kReps; ++i) {
            const basalt::kernels::PdlScope pdl(true, true);
            dspark_moe_group(did.p, kT, kK, nullptr, 0, dgws_b.p, qs);
            dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dxq.p, dgws_b.p, kT * kK, 10.f, dhq.p, qs);
            dspark_moe_down_grouped(dd.p, kFF, kOut, dhq.p, dgws_b.p, kT * kK, false, dout.p, qs);
        }
        cudaEventRecord(e1, qs);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms_g, e0, e1);
        std::printf("bench: 5 rows x top-3 grouped cpasync+PDL %.1f us (%.0f GB/s of pair-reads)\n",
                    1000.0 * ms_g / kReps, bytes / (ms_g / kReps * 1e-3) / 1e9);
    }

    // ---- staged latents: a verify window's rows projected together (8 slots, as DsparkDrafter::stage) and the accepted
    // ones committed into a ring hold the bits a projection of only those rows would write (as DsparkDrafter::inject)
    {
        constexpr int kFf = 3 * 5120, kLat = 512, kRing = 128, kStage = 8, kRows = 6;
        auto q80 = [&](size_t rows, int n_in) {   // Q8_0: an fp16 scale then 32 int8 per 32 values
            std::vector<uint8_t> w(rows * (size_t) (n_in / 32) * 34);
            for (size_t b = 0; b < w.size() / 34; ++b) {
                const uint16_t sc = (uint16_t) (0x2000 + rng() % 0x0400);   // about 2^-7 .. 2^-6
                std::memcpy(&w[b * 34], &sc, 2);
                for (int j = 0; j < 32; ++j) w[b * 34 + 2 + j] = (uint8_t) (rng() & 0xff);
            }
            return w;
        };
        const auto fc = q80(5120, kFf), wkv = q80(kLat, 5120);
        std::vector<float> feats((size_t) kRows * kFf), enc((size_t) 5120), kvn(kLat), freq(32);
        for (float& v : feats) v = nd(rng);
        for (float& v : enc) v = 1.0f + 0.1f * nd(rng);
        for (float& v : kvn) v = 1.0f + 0.1f * nd(rng);
        for (int i = 0; i < 32; ++i) freq[i] = std::pow(10000.0f, -2.0f * (float) i / 64.0f);
        Dev<uint8_t> dfc(fc), dwkv(wkv);
        Dev<float> dfeat(feats), denc(enc), dkvn(kvn), dfreq(freq), mx((size_t) kRows * 5120), mxn((size_t) kRows * 5120),
            kvraw((size_t) kRows * kLat);
        Dev<uint8_t> xq(basalt::kernels::native_q8_1_bytes(kFf, kRows));
        Dev<uint16_t> staged((size_t) 3 * kStage * kLat), ring0((size_t) kRing * kLat), ring1((size_t) kRing * kLat),
            ring2((size_t) kRing * kLat), ref((size_t) kRing * kLat);
        const int64_t pos0 = 1000;   // slots past the ring's end wrap
        std::vector<int32_t> pos(kRows);
        for (int j = 0; j < kRows; ++j) pos[j] = (int32_t) (pos0 + j);
        Dev<int32_t> dpos(pos);
        const auto project = [&](const float* f, int n, uint16_t* rows, int slots) {
            basalt::kernels::native_quantize_q8_1(f, xq.p, kFf, n, qs);
            basalt::kernels::native_mmvq(8, dfc.p, xq.p, mx.p, kFf, 5120, n, qs);
            rms_norm_rows(mx.p, denc.p, n, 5120, 1e-20f, mxn.p, nullptr);
            basalt::kernels::native_quantize_q8_1(mxn.p, xq.p, 5120, n, qs);
            basalt::kernels::native_mmvq(8, dwkv.p, xq.p, kvraw.p, 5120, kLat, n, qs);
            dspark_kv_rope(kvraw.p, dkvn.p, dpos.p, n, 1e-20f, dfreq.p, nullptr, rows, slots, qs);
        };
        project(dfeat.p, kRows, staged.p, kStage);   // stage 0's rows; the other two stages hold copies of them
        check(basalt::core::device_copy(staged.p + (size_t) kStage * kLat, staged.p, (size_t) kStage * kLat * 2, cudaMemcpyDeviceToDevice), "copy");
        check(basalt::core::device_copy(staged.p + (size_t) 2 * kStage * kLat, staged.p, (size_t) kStage * kLat * 2, cudaMemcpyDeviceToDevice), "copy");
        bool same = true;
        for (int q = 1; q <= kRows; ++q) {
            check(cudaMemset(ref.p, 0, ref.n * 2), "memset");
            check(cudaMemset(ring0.p, 0, ring0.n * 2), "memset");
            check(cudaMemset(ring1.p, 0, ring1.n * 2), "memset");
            check(cudaMemset(ring2.p, 0, ring2.n * 2), "memset");
            project(dfeat.p, q, ref.p, kRing);   // only the accepted rows
            dspark_commit_rows(staged.p, kStage, ring0.p, ring1.p, ring2.p, kRing, pos0, q, qs);
            check(cudaDeviceSynchronize(), "staged latents");
            const auto r = ref.down();
            same = same && r == ring0.down() && r == ring1.down() && r == ring2.down();
        }
        std::printf("%-22s %s\n", "staged latents", same ? "bitwise" : "FAIL");
        if (!same) ++failures;
    }

    // ---- stochastic draft sampling: exact CPU FP64 parity, tie-breaking, CUDA graph capture, and Leviathan/Chen losslessness
    dspark_parity_sampling(rng, nd, e0, e1, qs, kV);

    // ---- batched DSpark kernels: bitwise parity against solo kernels, graph capture, and Markov bias microbench
    dspark_parity_batch(rng, nd, e0, e1, dg, du, dd, qs, kV, dw2, dcw);

    std::printf(failures ? "FAILED\n" : "PASSED\n");
    return failures ? 1 : 0;
}
