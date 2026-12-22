// src/models/qwen4exp/load/adapters.cpp - the adapters of --adapter: read before any weight moves, so that a file the model
// cannot take, or a start that cannot serve one, is refused at once.
#include "context.hpp"

#include "../cli/kv_batch.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"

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
    g.adapters = &bank;
    g.adapter_rank = std::max(1, bank.max_rank());
    return 0;
}

}  // namespace basalt::models::qwen4exp::generate
