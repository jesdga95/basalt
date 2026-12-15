// src/models/deepseek41/q8_planes_pack.cpp - in-place Q8_0 to q8_planes repacking for dense DeepSeek-V4.1 weights.
#include "models/deepseek41/q8_planes_pack.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace basalt::models::deepseek41 {

model::Result repack_q8_planes(const Geometry& g, const std::vector<int>& card_devices,
                               std::map<std::string, DevTensor>& dev) {
    constexpr int kTypeQ8_0 = 8;
    const int64_t nf = (int64_t) g.n_ff_exp * std::max(g.n_shared, 1);
    auto ok_mat = [&](const DevTensor& d, int64_t n_in, int64_t n_out) -> bool {
        return !d.q8_planes && d.type == kTypeQ8_0 && d.ptr && n_in >= 256 && (n_in % 256) == 0 && n_out >= 2 &&
               (n_out % 2) == 0 && d.bytes == (uint64_t) n_out * (uint64_t) (n_in / 32) * 34ull;
    };
    const uint64_t wo_a_group_bytes = (uint64_t) kAttnOutRank * (uint64_t) (kAttnGroupIn / 32) * 34ull;
    const uint64_t wo_a_bytes = (uint64_t) kAttnGroups * wo_a_group_bytes;
    const std::pair<const char*, std::pair<int64_t, int64_t>> standalone[] = {
        {"attn_q_b.weight", {kAttnQRank, (int64_t) kAttnHeads * kAttnHeadDim}},
        {"attn_output_b.weight", {(int64_t) kAttnGroups * kAttnOutRank, kAttnEmbd}},
        {"ffn_down_shexp.weight", {nf, kAttnEmbd}},
        {"attn_q_a.weight", {kAttnEmbd, kAttnQRank}},
        {"attn_kv.weight", {kAttnEmbd, kLatent}},
        {"ffn_gate_shexp.weight", {kAttnEmbd, nf}},
        {"ffn_up_shexp.weight", {kAttnEmbd, nf}},
    };
    for (int dev_id : card_devices) {
        uint64_t max_b = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const auto& [suf, dims] : standalone)
                if (auto it = dev.find(p + suf);
                    it != dev.end() && it->second.device == dev_id && ok_mat(it->second, dims.first, dims.second))
                    max_b = std::max(max_b, it->second.bytes);
            if (auto it = dev.find(p + "attn_output_a.weight");
                it != dev.end() && it->second.device == dev_id && !it->second.q8_planes &&
                it->second.type == kTypeQ8_0 && it->second.ptr && it->second.bytes == wo_a_bytes)
                max_b = std::max(max_b, wo_a_group_bytes);
        }
        if (max_b == 0) continue;
        core::OnDevice here(dev_id);
        void* tmp = nullptr;
        if (cudaMalloc(&tmp, (size_t) max_b) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::warn("basalt deepseek41",
                              "card %d: skipping Q8_0 planes conversion (%.1f MiB scratch unavailable); using raw Q8_0",
                              dev_id, (double) max_b / (1024.0 * 1024.0));
            continue;
        }
        auto pack_pair = [&](const std::string& na, const std::string& nb, int64_t n_in, int64_t n_a,
                             int64_t n_b) -> model::Result {
            auto ia = dev.find(na), ib = dev.find(nb);
            if (ia == dev.end() || ib == dev.end()) return {};
            DevTensor &a = ia->second, &b = ib->second;
            if (a.device != dev_id || b.device != dev_id || !ok_mat(a, n_in, n_a) || !ok_mat(b, n_in, n_b))
                return {};
            const int64_t total = n_a + n_b;
            const size_t codes_a = (size_t) n_a * (size_t) n_in, codes_b = (size_t) n_b * (size_t) n_in;
            const size_t sc_a = (size_t) n_a * (size_t) (n_in / 32) * 2,
                         sc_b = (size_t) n_b * (size_t) (n_in / 32) * 2;
            void* packed = nullptr;
            if (cudaMalloc(&packed, (size_t) (a.bytes + b.bytes)) != cudaSuccess) {
                cudaGetLastError();
                return {};   // fall back to standalone in-place conversion on tight VRAM
            }
            auto* dst = static_cast<uint8_t*>(packed);
            auto* src = static_cast<const uint8_t*>(tmp);
            kernels::wgemm::q8_planes(a.ptr, n_a, n_in, tmp, nullptr);
            bool ok = core::device_copy(dst, src, codes_a, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                      core::device_copy(dst + codes_a + codes_b, src + codes_a, sc_a, cudaMemcpyDeviceToDevice) ==
                          cudaSuccess;
            if (ok) {
                kernels::wgemm::q8_planes(b.ptr, n_b, n_in, tmp, nullptr);
                ok = core::device_copy(dst + codes_a, src, codes_b, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                     core::device_copy(dst + codes_a + codes_b + sc_a, src + codes_b, sc_b,
                                       cudaMemcpyDeviceToDevice) == cudaSuccess;
            }
            if (!ok) {
                cudaFree(packed);
                return {model::Status::Error, "deepseek41: device copy failed packing " + na + " + " + nb};
            }
            cudaDeviceSynchronize();
            cudaFree(a.ptr);
            cudaFree(b.ptr);
            a.ptr = dst;
            a.q8_planes = true;
            a.q8_planes_base = packed;
            a.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b);
            a.q8_planes_row0 = 0;
            a.q8_planes_total = (int) total;
            b.ptr = dst + codes_a;
            b.q8_planes = true;
            b.q8_planes_base = packed;
            b.q8_planes_scales = reinterpret_cast<const uint16_t*>(dst + codes_a + codes_b + sc_a);
            b.q8_planes_row0 = (int) n_a;
            b.q8_planes_total = (int) total;
            return {};
        };
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (auto r = pack_pair(p + "attn_q_a.weight", p + "attn_kv.weight", kAttnEmbd, kAttnQRank, kLatent);
                !r.ok()) {
                cudaFree(tmp);
                return r;
            }
            if (auto r = pack_pair(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight", kAttnEmbd, nf, nf);
                !r.ok()) {
                cudaFree(tmp);
                return r;
            }
            for (const auto& [suf, dims] : standalone) {
                auto it = dev.find(p + suf);
                if (it == dev.end() || it->second.device != dev_id ||
                    !ok_mat(it->second, dims.first, dims.second))
                    continue;
                DevTensor& d = it->second;
                kernels::wgemm::q8_planes(d.ptr, dims.second, dims.first, tmp, nullptr);
                if (core::device_copy(d.ptr, tmp, (size_t) d.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    cudaFree(tmp);
                    return {model::Status::Error, "deepseek41: device copy failed converting " + it->first};
                }
                d.q8_planes = true;
            }
            if (auto it = dev.find(p + "attn_output_a.weight");
                it != dev.end() && it->second.device == dev_id && !it->second.q8_planes &&
                it->second.type == kTypeQ8_0 && it->second.ptr && it->second.bytes == wo_a_bytes) {
                DevTensor& d = it->second;
                auto* base = static_cast<uint8_t*>(d.ptr);
                for (int grp = 0; grp < kAttnGroups; ++grp) {
                    uint8_t* gp = base + (size_t) grp * (size_t) wo_a_group_bytes;
                    kernels::wgemm::q8_planes(gp, kAttnOutRank, kAttnGroupIn, tmp, nullptr);
                    if (core::device_copy(gp, tmp, (size_t) wo_a_group_bytes, cudaMemcpyDeviceToDevice) !=
                        cudaSuccess) {
                        cudaFree(tmp);
                        return {model::Status::Error, "deepseek41: device copy failed converting " + it->first};
                    }
                }
                d.q8_planes = true;
            }
        }
        cudaDeviceSynchronize();
        cudaFree(tmp);
    }
    return {};
}

}  // namespace basalt::models::deepseek41
