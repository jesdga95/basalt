// src/models/qwen4exp/load/adapters.cpp - the adapters of --adapter: read before any weight moves, so that a file the model
// cannot take, or a start that cannot serve one, is refused at once.
#include "context.hpp"

#include "../cli/kv_batch.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

namespace basalt::models::qwen4exp::generate {

int read_adapters(const Options& o, bool split_same, bool tensor, bool multi_gpu, core::ModelGeometry& g, basalt::adapter::Bank& bank) {
    if (o.adapters.empty()) return 0;
    // an adapter's rows run in batch windows, which are its own; the solo windows are the base model's
    const char* off = tensor ? "--gpu-mode tensor does not take adapters"
                      : !o.cvec_files.empty() ? "it does not go with --control-vector: name the vector as an adapter"
                      : !cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident) ? "this --kv has no batch windows (fp16 in VRAM, int8, k8v5 and nvfp4 have)"
                                                                            : cli::batch_slots_off_reason(o.serve, o.batch, split_same, multi_gpu, o.kv, (int) o.kv_resident);
    if (off != nullptr) {
        basalt::log::error("basalt generate", "--adapter: %s", off);
        return 2;
    }
    std::string err;
    if (!bank.read(adapter_places(g), o.adapters, err)) {
        basalt::log::error("basalt generate", "--adapter: %s", err.c_str());
        return 2;
    }
    if (bank.experts()) {
        const auto& lay = kernels::cpu::expert_layout();
        const char* why = o.peer_devices.size() > 1 ? "factors for routed experts run on at most two cards in peer mode" : nullptr;
        for (const auto& f : lay.fmt)
            if (!lay.native || kernels::cpu::exl3_supported(f.gu_type) || kernels::cpu::stq_pair_supported(f.gu_type))
                why = "this file's experts are in a format that takes no factors for routed experts";
        for (const int d : o.peer_devices) {   // the kernels are this build's architecture's only
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess || !core::cuda_cc_is_ours(major, minor))
                why = "the peer card is of an older architecture, which takes no factors for routed experts";
        }
        if (why != nullptr) {
            basalt::log::error("basalt generate", "--adapter: %s", why);
            return 2;
        }
    }
    basalt::prefill::Prefill::set_adapted_experts(bank.experts());
    g.adapters = &bank;
    g.adapter_rank = std::max(1, bank.max_rank());
    return 0;
}

}  // namespace basalt::models::qwen4exp::generate
