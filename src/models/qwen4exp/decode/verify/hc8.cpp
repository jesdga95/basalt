#include "common.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/hc_nf.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

bool hc8_table_has(const std::string& name, int rows, int cols) { return basalt::core::hc8_find(name, rows, cols) != nullptr; }

const void* hc8_table_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads) {
    const Hc8Copy* c = hc8_find(name, rows, cols);
    if (c == nullptr) return nullptr;
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = basalt::kernels::hc8_register(w, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) return key;
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t nq = (uint64_t) rows * cols, ns = (uint64_t) rows * c->srow * 2;
    for (const auto& [from, to, n] : {std::make_tuple((const uint8_t*) c->q(), (void*) q, nq),
                                      std::make_tuple((const uint8_t*) c->s(), (void*) s, ns)}) {
        LoadItem it;   // from the table in RAM, in the start's pass
        it.from = from;
        it.bytes = n;
        it.dev = to;
        it.device = dev;
        reads.add(it);
    }
    return key;
}

bool hc_fp8_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads) {
    const HcFp8Copy* c = hc_fp8_find(name, rows, cols);
    if (c == nullptr) return false;
    const uint64_t codes = (uint64_t) rows * cols, scales = (codes + 255) & ~255ull;
    void* p = nullptr;
    if (cudaMalloc(&p, scales + (uint64_t) rows * 2) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    LoadItem it;
    it.file = reads.file(c->path);
    it.off = c->codes;
    it.bytes = codes;
    it.dev = p;
    it.device = dev;
    reads.add(it);
    it.off = c->scales;
    it.bytes = (uint64_t) rows * 2;
    it.dev = (uint8_t*) p + scales;
    reads.add(it);
    basalt::kernels::hc_nf_register(w, (const uint8_t*) p, (const uint16_t*) ((uint8_t*) p + scales));
    return true;
}

namespace {
/// The hyper-connection matrices, by name: (name, rows, cols).
struct Hc8Tensor { std::string name; int rows, cols; };
std::vector<Hc8Tensor> hc8_tensors(const ModelGeometry& g) {
    const int LR = (int) g.hc_lr, D = (int) (g.hc * g.n_embd), HCn = (int) g.hc;
    std::vector<Hc8Tensor> v;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        for (const char* p : {"hc_attn_", "hc_ffn_"}) {
            const std::string s(p);
            v.push_back({blk + s + "down.weight", LR, D});
            v.push_back({blk + s + "up.weight", D, LR});
            v.push_back({blk + s + "inject.weight", HCn, D});
        }
    }
    v.push_back({"output_hc_down.weight", LR, D});
    v.push_back({"output_hc_up.weight", D, LR});
    return v;
}
// the copies' size: the int8 codes and one fp16 scale per 32 values
uint64_t hc8_copy_bytes(const Hc8Tensor& t) { return (uint64_t) t.rows * (uint64_t) t.cols * 9 / 8; }
// the 2048-wide shape reads its down and up matrices from the pack's hc_fp8 copies (NInfer's FP8 mix chain)
bool fp8_tensor(const Hc8Tensor& t, const ModelGeometry& g) {
    return g.n_embd == 2048 && t.name.find("inject") == std::string::npos;
}
uint64_t fp8_copy_bytes(const Hc8Tensor& t) {
    return (((uint64_t) t.rows * (uint64_t) t.cols + 255) & ~255ull) + (uint64_t) t.rows * 2;
}
}  // namespace

uint64_t Verifier::hc8_plan_bytes(const std::function<bool(const std::string&)>& has, const ModelGeometry& g) {
    if (!basalt::kernels::hc8_enabled()) return 0;
    uint64_t total = 0;
    for (const Hc8Tensor& t : hc8_tensors(g))
        if (has(t.name)) total += hc8_copy_bytes(t) + (fp8_tensor(t, g) ? fp8_copy_bytes(t) : 0);
    return total;
}

bool Verifier::prepare_hc8(const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err) {
    if (!basalt::kernels::hc8_enabled()) return true;
    const std::vector<Hc8Tensor> tensors = hc8_tensors(g);
    for (const Hc8Tensor& t : tensors) {
        const WeightRef* r = wt.find(t.name);
        if (r == nullptr || r->data == nullptr) continue;   // not held on this device
        if (hc8_table_adopt(t.name, (const uint16_t*) r->data, t.rows, t.cols, reads) == nullptr) {
            err = "hc8: no 8-bit copy of " + t.name;
            return false;
        }
        if (fp8_tensor(t, g) && !hc_fp8_adopt(t.name, (const uint16_t*) r->data, t.rows, t.cols, reads)) {
            err = "hc_fp8: no FP8 copy of " + t.name + " (the 2048-wide shape reads the pack's hc_fp8 section)";
            return false;
        }
    }
    basalt::log::info("basalt hc8", "8-bit hyper-connection copies, %.0f MiB of VRAM",
                 (double) basalt::kernels::hc8_bytes() / 1048576.0);
    return true;
}

}  // namespace basalt::core
