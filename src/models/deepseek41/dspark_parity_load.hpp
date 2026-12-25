// DSpark loader checks for metadata, tensor ranges and expert rankings.
#pragma once

#include "dspark_parity_util.hpp"
#include "basalt/ggml/ggml.h"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_weights.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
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

inline void parity_dspark_validation() {
    using namespace dspark_detail;
    using basalt::MetaType;
    using basalt::MetaValue;
    std::map<std::string, MetaValue> meta;
    bool ok = dspark_fixed_metadata_problem(meta).empty();
    const auto rejects_metadata = [&](const char* key) {
        return dspark_fixed_metadata_problem(meta).find(key) != std::string::npos;
    };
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

    constexpr int all = kDsparkExperts;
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
    matrix.type = GGML_TYPE_IQ2_XXS;
    ok = !dspark_fp32_matrix(&matrix, 20480, 24, err) && ok;
    matrix.shape = {20479, 24};
    ok = dspark_tensor_ranges_problem({matrix}, end).find("invalid shape") != std::string::npos && ok;
    matrix.shape = {20480, UINT64_MAX};
    ok = dspark_tensor_ranges_problem({matrix}, end).find("invalid shape") != std::string::npos && ok;

    std::map<std::string, basalt::TensorInfo> tensors;
    const auto add = [&](const std::string& n, std::vector<uint64_t> shape, uint32_t type) -> basalt::TensorInfo& {
        return tensors.emplace(n, basalt::TensorInfo{n, std::move(shape), type, 0}).first->second;
    };
    const auto& gate = add("ffn_gate_exps.weight", {kIn, kFF, all}, GGML_TYPE_IQ2_XXS);
    auto& up = add("ffn_up_exps.weight", {kIn, kFF, all}, GGML_TYPE_IQ2_XXS);
    auto& down = add("ffn_down_exps.weight", {kFF, kIn, all}, GGML_TYPE_IQ2_XXS);
    auto& router = add("ffn_gate_inp.weight", {kIn, all}, 0);
    add("exp_probs_b.bias", {all}, 0);
    const uint64_t bytes = basalt::tensor_payload_bytes(gate);
    for (uint64_t offset : {uint64_t{0}, uint64_t{32}, bytes, bytes + 32}) {
        up.offset = offset;
        const auto problem = dspark_tensor_ranges_problem({up, gate}, offset + bytes);
        ok = (offset < bytes ? problem.find("overlaps") != std::string::npos : problem.empty()) && ok;
    }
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
    up.type = GGML_TYPE_MXFP4;
    ok = rejects({0, 7, 127}, "must be all") && ok;
    up.type = GGML_TYPE_IQ2_XXS;
    down.shape = {kIn, kFF, all};
    ok = rejects({0, 7, 127}, "unexpected routed expert shape") && ok;
    down.shape = {kFF, kIn, all};
    router.shape = {all, kIn};
    ok = rejects({0, 7, 127}, "ffn_gate_inp.weight") && ok;
    router.shape = {kIn, all - 1};
    ok = rejects({0, 7, 127}, "ffn_gate_inp.weight") && ok;
    router.shape = {kIn, all};
    for (const auto& ids : {std::vector<int>{}, {-1}, {all}, {0, 0}, {2, 1}})
        ok = rejects(ids, "kept experts") && ok;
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

}  // namespace dspark_parity_detail
