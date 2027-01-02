// Host checks for DSpark expert selection and routed weight placement.
#pragma once

#include "dspark_parity_util.hpp"
#include "basalt/ggml/ggml.h"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_weights.hpp"

#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dspark_parity_detail {

inline void parity_routed_validation() {
    using namespace basalt::models::deepseek41;
    constexpr int all = kDsparkExperts;
    bool ok = true;
    std::string err;
    std::map<std::string, basalt::TensorInfo> tensors;
    const auto add = [&](const std::string& n, std::vector<uint64_t> shape, uint32_t type) -> basalt::TensorInfo& {
        const uint64_t offset = (tensors.size() + 1) << 30;
        return tensors.emplace(n, basalt::TensorInfo{n, std::move(shape), type, offset}).first->second;
    };
    auto& gate = add("ffn_gate_exps.weight", {kIn, kFF, all}, GGML_TYPE_IQ2_XXS);
    auto& up = add("ffn_up_exps.weight", {kIn, kFF, all}, GGML_TYPE_IQ2_XXS);
    auto& down = add("ffn_down_exps.weight", {kFF, kIn, all}, GGML_TYPE_IQ2_XXS);
    auto& router = add("ffn_gate_inp.weight", {kIn, all}, 0);
    auto& bias = add("exp_probs_b.bias", {all}, 0);
    const auto find = [&](const std::string& n) -> const basalt::TensorInfo* { return &tensors.at(n); };
    const auto rejects = [&](const std::vector<int>& ids, const char* why) {
        bool touched = false;
        const auto alloc = [&](void**, size_t) { touched = true; return false; };
        const auto queue = [&](uint64_t, size_t, void*) { touched = true; };
        dspark_detail::RoutedWeights weights;
        err.clear();
        return !dspark_detail::dspark_place_routed(weights, "", ids, find, alloc, queue, err) && !touched &&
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
    router.type = GGML_TYPE_IQ2_XXS;
    ok = rejects({0, 7, 127}, "ffn_gate_inp.weight") && ok;
    router.type = 0;
    bias.shape = {all - 1};
    ok = rejects({0, 7, 127}, "exp_probs_b.bias") && ok;
    bias.shape = {all};
    for (const auto& ids : {std::vector<int>{}, {-1}, {all}, {0, 0}, {2, 1}})
        ok = rejects(ids, "kept experts") && ok;

    // Reserve address space for the loader's actual row offsets, without uploading or touching the rows.
    for (const int count : {32, 64, 96, all}) {
        std::vector<int> ids;
        for (int i = 0; i < count; ++i) ids.push_back((i + 1) * all / count - 1);
        for (const auto type : {GGML_TYPE_MXFP4, GGML_TYPE_IQ2_XXS}) {
            gate.type = up.type = down.type = type;
            size_t requested = 0;
            std::vector<std::unique_ptr<uint8_t[]>> storage;
            const auto alloc = [&](void** dst, size_t bytes) {
                storage.push_back(std::make_unique_for_overwrite<uint8_t[]>(bytes));
                *dst = storage.back().get();
                requested += bytes;
                return true;
            };
            dspark_detail::RoutedWeights weights;
            err.clear();
            const size_t one = type == GGML_TYPE_MXFP4 ? kFF * mxfp4_row_bytes(kIn) : (size_t) kIn * kFF / 256 * 66;
            const size_t pad = type == GGML_TYPE_MXFP4 ? kMxfp4Pad : 0;
            const size_t expected = 3 * (count * one + pad) + count * (kIn + 1) * sizeof(float);
            // The same noncontiguous selection must trim all three matrices, router rows and biases.
            std::map<uint64_t, size_t> rows;
            for (int id : ids) {
                for (const auto* matrix : {&gate, &up, &down}) rows.emplace(matrix->offset + id * one, one);
                rows.emplace(router.offset + id * kIn * sizeof(float), kIn * sizeof(float));
                rows.emplace(bias.offset + id * sizeof(float), sizeof(float));
            }
            const auto queue = [&](uint64_t at, size_t bytes, void*) {
                const auto row = rows.find(at);
                if (row == rows.end() || row->second != bytes) ok = false;
                else rows.erase(row);
            };
            ok = dspark_detail::dspark_place_routed(weights, "", ids, find, alloc, queue, err) &&
                 requested == expected && rows.empty() && ok;
        }
    }
    std::printf("%-22s %s\n", "DSpark routed validation", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

}  // namespace dspark_parity_detail
