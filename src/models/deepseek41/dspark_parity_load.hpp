// DSpark loader checks for metadata, tensor ranges and expert rankings.
#pragma once

#include "dspark_parity_util.hpp"
#include "basalt/ggml/ggml.h"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_validation.hpp"
#include "models/deepseek41/pack.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace dspark_parity_detail {
using namespace basalt::models::deepseek41;

inline void parity_dspark_ids() {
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
    targets.count = 3;
    ok = !read() && ok;
    targets.count = 2;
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
    ok = (ids == std::vector<int>{7, 0} && mask_id == 42) && ok;
    std::printf("%-22s %s\n", "DSpark metadata IDs", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

inline void parity_dspark_validation() {
    using namespace dspark_detail;
    using basalt::MetaType;
    using basalt::MetaValue;
    std::map<std::string, MetaValue> meta;
    bool ok = dspark_fixed_metadata_problem(meta).empty();
    const auto rejects_metadata = [&](const char* key) {
        return dspark_fixed_metadata_problem(meta).find(key) != std::string::npos;
    };
    const char* ff_key = "dflash.expert_feed_forward_length";
    MetaValue& ff = meta[ff_key];
    ff.type = MetaType::U32;
    ff.u = 2303;
    ok = rejects_metadata(ff_key) && ok;
    ff.u = 2304;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;

    const char* window_key = "dflash.attention.sliding_window";
    MetaValue& window = meta[window_key];
    window.type = MetaType::U32;
    window.u = 128;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;
    window.u = 127;
    ok = rejects_metadata(window_key) && ok;
    window.u = 128;
    window.type = MetaType::F32;
    window.f = 128;
    ok = rejects_metadata(window_key) && ok;
    window.type = MetaType::I32;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;

    const char* gate_key = "dflash.expert_gating_func";
    MetaValue& gate_func = meta[gate_key];
    gate_func.type = MetaType::U32;
    gate_func.u = 4;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;
    gate_func.u = 1;
    ok = rejects_metadata(gate_key) && ok;
    gate_func.u = 4;
    gate_func.type = MetaType::F32;
    gate_func.f = 4.0;
    ok = rejects_metadata(gate_key) && ok;
    gate_func.type = MetaType::I32;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;

    const char* norm_key = "dflash.expert_weights_norm";
    MetaValue& norm = meta[norm_key];
    norm.type = MetaType::BOOL;
    norm.u = 1;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;
    norm.u = 0;
    ok = rejects_metadata(norm_key) && ok;
    norm.u = 1;
    norm.type = MetaType::U32;
    ok = rejects_metadata(norm_key) && ok;
    norm.type = MetaType::BOOL;

    const char* scale_key = "dflash.expert_weights_scale";
    MetaValue& scale = meta[scale_key];
    scale.type = MetaType::F32;
    scale.f = 1.5;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;
    scale.f = 1.0;
    ok = rejects_metadata(scale_key) && ok;
    scale.f = 1.5;
    scale.type = MetaType::U32;
    ok = rejects_metadata(scale_key) && ok;
    scale.type = MetaType::F64;
    ok = dspark_fixed_metadata_problem(meta).empty() && ok;

    for (const char* key : {"dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"}) {
        MetaValue& clamp = meta[key];
        clamp.type = MetaType::ARRAY;
        clamp.elem = MetaType::F32;
        clamp.count = 3;
        clamp.items.resize(3);
        for (auto& item : clamp.items) {
            item.type = clamp.elem;
            item.f = 10.0;
        }
        ok = dspark_fixed_metadata_problem(meta).empty() && ok;
        clamp.count = 2;
        ok = rejects_metadata(key) && ok;
        clamp.count = 3;
        clamp.items.back().f = 9.0;
        ok = rejects_metadata(key) && ok;
        clamp.items.back().f = std::numeric_limits<double>::quiet_NaN();
        ok = rejects_metadata(key) && ok;
        clamp.items.back().f = 10.0;
        clamp.elem = MetaType::U32;
        ok = rejects_metadata(key) && ok;
        clamp.elem = MetaType::F64;
        for (auto& item : clamp.items) item.type = clamp.elem;
        ok = dspark_fixed_metadata_problem(meta).empty() && ok;
    }

    Pack pack;
    pack.geo.n_embd = 5120;
    pack.geo.n_vocab = 4;
    for (const char* name : {"token_embd.weight", "output.weight"})
        pack.tensors[name] = TensorRef{name, 8, {5120, 4}, 0, 160 * 34 * 4};
    ok = dspark_target_problem(pack).empty() && ok;
    for (auto& [name, t] : pack.tensors) {
        const TensorRef saved = t;
        const auto rejected = [&] { return dspark_target_problem(pack).find(name) != std::string::npos; };
        t.shape[0] = 5376;
        t.type = 30;
        t.bytes = 5376 * 4 * 2;
        ok = rejected() && ok;
        t = saved;
        t.shape[1] = 3;
        ok = rejected() && ok;
        t = saved;
        --t.bytes;
        ok = rejected() && ok;
        t = saved;
        t.type = 1;
        ok = rejected() && ok;
        t = saved;
    }
    pack.geo.n_embd = 5376;
    ok = !dspark_target_problem(pack).empty() && ok;
    pack.geo.n_embd = 5120;
    pack.tensors.erase("output.weight");
    ok = !dspark_target_problem(pack).empty() && ok;

    basalt::TensorInfo matrix{"hc_attn_fn.weight", {20480, 24}, 0, 32};
    std::string err;
    ok = dspark_fp32_matrix(&matrix, 20480, 24, err) && ok;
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
    matrix.type = GGML_TYPE_MXFP4;
    ok = !dspark_fp32_matrix(&matrix, 20480, 24, err) && ok;
    basalt::TensorInfo routed{"blk.0.ffn_gate_exps.weight", {5120, 2304, 128}, GGML_TYPE_MXFP4, 0};
    ok = dspark_routed_shape(routed, false) && !dspark_routed_shape(routed, true) && ok;
    routed.shape[1] = 2048;
    ok = !dspark_routed_shape(routed, false) && ok;
    routed.shape = {2304, 5120, 128};
    ok = dspark_routed_shape(routed, true) && !dspark_routed_shape(routed, false) && ok;
    routed.shape[2] = 127;
    ok = !dspark_routed_shape(routed, true) && ok;
    matrix.shape = {20479, 24};
    ok = dspark_tensor_ranges_problem({matrix}, end).find("invalid shape") != std::string::npos && ok;
    matrix.shape = {20480, UINT64_MAX};
    ok = dspark_tensor_ranges_problem({matrix}, end).find("invalid shape") != std::string::npos && ok;

    const basalt::TensorInfo a{"first", {16}, 0, 0};
    basalt::TensorInfo b{"second", {16}, 0, 0};
    const uint64_t bytes = basalt::tensor_payload_bytes(a);
    for (uint64_t offset : {uint64_t{0}, uint64_t{32}, bytes, bytes + 32}) {
        b.offset = offset;
        const auto problem = dspark_tensor_ranges_problem({b, a}, offset + bytes);
        ok = (offset < bytes ? problem.find("overlaps") != std::string::npos : problem.empty()) && ok;
    }

    constexpr uint32_t kBf16 = 30;
    basalt::TensorInfo projection{"attn_output_a.weight", {4096, 1024, 8}, GGML_TYPE_Q6_K, 0};
    const auto right_projection = [&] { return dspark_projection_shape(projection, 4096, 8192); };
    for (uint32_t type : {kBf16, (uint32_t) GGML_TYPE_MXFP8, (uint32_t) GGML_TYPE_Q6_K, (uint32_t) GGML_TYPE_Q8_0}) {
        projection.type = type;
        ok = right_projection() && ok;
    }
    projection.type = GGML_TYPE_MXFP4;
    ok = !right_projection() && ok;
    projection.type = GGML_TYPE_Q6_K;
    for (const auto& shape : {std::vector<uint64_t>{}, {8192, 4096}, {4096, 1024, 7}}) {
        projection.shape = shape;
        ok = !right_projection() && ok;
    }

    constexpr int vocab = 129280;
    const basalt::TensorInfo w1{"markov_w1.weight", {256, vocab}, kBf16, 0};
    basalt::TensorInfo w2{"markov_w2.weight", {256, vocab}, kBf16, 0};
    const auto right_tables = [&] { return dspark_markov_tables(w1, w2, vocab); };
    ok = right_tables() && ok;
    w2.type = 0;
    ok = !right_tables() && ok;
    w2.type = kBf16;
    for (const auto& shape : {std::vector<uint64_t>{vocab, 256}, {256, vocab + 1}, {256, vocab, 1}}) {
        w2.shape = shape;
        ok = !right_tables() && !dspark_markov_tables(w2, w1, vocab) && ok;
    }
    std::printf("%-22s %s\n", "DSpark load validation", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

inline void parity_dspark_profiles() {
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
    const auto write = [&](uint32_t stages, uint32_t experts, bool complete, uint16_t last_id = 64, uint32_t pairs = 3) {
        const uint32_t header[] = {1, stages, experts, 32, pairs};
        const uint16_t ids[] = {0, 127, 0, 77, 1, last_id};
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        if (complete) out.write(reinterpret_cast<const char*>(ids), sizeof(ids));
        return out.good();
    };
    ok = write(kDsparkStages, kDsparkExperts, false, 0, 0) && fallback() && ok;
    ok = write(kDsparkStages, kDsparkExperts, false) && fallback() && ok;
    ok = write(kDsparkStages + 1, kDsparkExperts, true) && fallback() && ok;
    ok = write(kDsparkStages, kDsparkExperts + 1, true) && fallback() && ok;
    ok = write(kDsparkStages, kDsparkExperts, true, kDsparkExperts) && fallback() && ok;
    ok = write(kDsparkStages, kDsparkExperts, true) && ok;
    const auto profile = resolve();
    const auto expected = dspark_kept_experts({{0, 127}, {0, 77}, {1, 64}}, kDsparkStages, kDsparkExperts, 32);
    ok = profile.stages == expected && profile.problem.empty() && full(resolve(0)) &&
         full(resolve(kDsparkExperts)) && full(resolve(kDsparkExperts + 1)) && ok;
    for (const int count : {32, 64, 96, 128}) {
        const auto selection = resolve(count);
        const auto keep = selection.stages.front().size();
        const basalt::TensorInfo router{"blk.0.ffn_gate_inp.weight", {5120, 128}, 0, 0};
        const basalt::TensorInfo bias{"blk.0.exp_probs_b.bias", {128}, 0, 0};
        const basalt::TensorInfo gate{"blk.0.ffn_gate_exps.weight", {5120, 2304, 128}, GGML_TYPE_MXFP4, 0};
        const basalt::TensorInfo fixed{"blk.0.attn_sinks.weight", {128}, 0, 0};
        using dspark_detail::dspark_tensor_weight_bytes;
        const uint64_t planned = dspark_tensor_weight_bytes(router, keep) + dspark_tensor_weight_bytes(bias, keep) +
                                 dspark_tensor_weight_bytes(gate, keep) + dspark_tensor_weight_bytes(fixed, keep);
        const uint64_t allocated = (uint64_t) count * (5121 * sizeof(float) + 2304 * mxfp4_row_bytes(5120)) +
                                   kMxfp4Pad + 128 * sizeof(float);
        ok = planned == allocated && ok;
    }
    std::error_code cleanup;
    fs::remove(path, cleanup);
    std::printf("%-22s %s\n", "DSpark ranking fallback", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

}  // namespace dspark_parity_detail
