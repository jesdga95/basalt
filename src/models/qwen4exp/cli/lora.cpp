// src/models/qwen4exp/cli/lora.cpp - --lora: llama.cpp's adapter GGUF (general.type = adapter, adapter.type = lora,
// tensors blk.<layer>.<module>.weight.lora_a|b) into the kernels' BF16 tables.
//
// The scale is llama.cpp's: adapter.lora.alpha / rank, times the flag's own scale.  A target outside v1 is a load
// error naming the tensor: an adapter applied to some of its modules and not the rest is a silently different
// model, which is the failure this refuses to have.
#include "lora.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::cli {
namespace {

struct Pair {
    std::vector<uint16_t> a, b;   // BF16 bits, filled as the file lists them
    int64_t in = 0, out = 0, rank = 0;
    bool have_a = false, have_b = false;
};

std::string where(int64_t layer, int module) {
    if (module == basalt::kernels::kLoraOutput) return "output";
    return "blk." + std::to_string((long long) layer) + "." + basalt::kernels::lora_module_name(module);
}

bool is_qsa_only_module(int module) {
    return module == basalt::kernels::kLoraAttnQ || module == basalt::kernels::kLoraAttnK ||
           module == basalt::kernels::kLoraAttnV || module == basalt::kernels::kLoraAttnOutput;
}

bool is_gdn_only_module(int module) {
    return module == basalt::kernels::kLoraSsmOut || module == basalt::kernels::kLoraAttnQkvGate ||
           module == basalt::kernels::kLoraSsmBetaAlpha;
}

}  // namespace

bool load_lora(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err,
               int64_t n_vocab) {
    if (o.lora_files.size() != 1) {
        err = o.lora_files.empty() ? "no file"
                                   : "v1 applies ONE adapter per run, got " + std::to_string(o.lora_files.size());
        return false;
    }
    const std::string& path = o.lora_files[0].first;
    const float file_scale = o.lora_files[0].second;
    if (!std::isfinite(file_scale)) { err = path + ": the --lora scale is not finite"; return false; }
    std::map<std::pair<int64_t, int>, Pair> pairs;
    float alpha = 0.0f;
    std::string name_of;
    try {
        basalt::GgufFile f(path);
        const basalt::MetaValue* kind = f.get("general.type");
        if (kind == nullptr || kind->s != "adapter") { err = path + ": not an adapter GGUF (general.type)"; return false; }
        const basalt::MetaValue* atype = f.get("adapter.type");
        if (atype == nullptr || atype->s != "lora") { err = path + ": adapter.type is not 'lora'"; return false; }
        const basalt::MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "qwen4exp")
            { err = path + ": general.architecture is '" + (arch != nullptr ? arch->s : "?") + "', not qwen4exp"; return false; }
        const basalt::MetaValue* al = f.get("adapter.lora.alpha");
        if (al == nullptr) al = f.get("adapter.lora_alpha");
        if (al != nullptr && al->is_num()) {
            if (!std::isfinite(al->num())) { err = path + ": adapter.lora.alpha is not finite"; return false; }
            alpha = (float) al->num();
        }
        if (const basalt::MetaValue* n = f.get("general.name"); n != nullptr) name_of = n->s;
        for (const basalt::TensorInfo& t : f.tensors()) {
            int64_t layer = 0;
            int module = -1;
            bool is_a = false;
            if (!lora_parse_name(t.name, layer, module, is_a)) {
                err = path + ": " + t.name + " is not blk.<layer>.<module>.weight.lora_a|b or output.weight.lora_a|b";
                return false;
            }
            if (module < 0) {
                err = path + ": " + t.name + ": unsupported LoRA target";
                return false;
            }
            if (module != basalt::kernels::kLoraOutput) {
                if (layer < 0 || layer >= g.n_layers) {
                    err = path + ": " + t.name + ": layer outside this model's " + std::to_string((long long) g.n_layers);
                    return false;
                }
                // A GDN layer has no attention and a QSA layer has no ssm_* / attn_qkv_gate: an adapter naming the
                // wrong pair would silently apply to nothing, so it is a load error.
                const bool qsa = basalt::core::is_qsa_layer(g, layer);
                if (is_gdn_only_module(module) && qsa) {
                    err = path + ": " + t.name + ": a GDN factor on a full-attention layer";
                    return false;
                }
                if (is_qsa_only_module(module) && !qsa) {
                    err = path + ": " + t.name + ": an attention factor on a GDN layer";
                    return false;
                }
            }
            if (t.type != 0 && t.type != 1) { err = path + ": " + t.name + " must be F32 or F16"; return false; }
            if (t.shape.size() != 2) { err = path + ": " + t.name + " is not a 2-D factor"; return false; }
            const uint64_t int64_max = (uint64_t) std::numeric_limits<int64_t>::max();
            if (t.shape[0] == 0 || t.shape[1] == 0 || t.shape[0] > int64_max || t.shape[1] > int64_max ||
                t.shape[0] > int64_max / t.shape[1]) {
                err = path + ": " + t.name + " has an implausible shape";
                return false;
            }
            // tensor_data() does not bounds-check: a truncated or bogus offset would read past the mapping.
            const uint64_t payload = f.file_size() - f.data_start();
            const uint64_t bytes = basalt::tensor_payload_bytes(t);
            if (bytes == 0 || t.offset > payload || bytes > payload - t.offset) {
                err = path + ": " + t.name + " payload is truncated or not a whole number of blocks";
                return false;
            }
            // GGUF order: dim 0 varies fastest.  A is [in, rank]; B is [rank, out].  Each tensor states one
            // dimension of the pair and the rank, which both must agree on.
            const int64_t dim0 = (int64_t) t.shape[0], dim1 = (int64_t) t.shape[1];
            const int64_t rank = is_a ? dim1 : dim0;
            const int64_t side = is_a ? dim0 : dim1;
            Pair& p = pairs[{layer, module}];
            int64_t& mine = is_a ? p.in : p.out;
            if (p.rank == 0) p.rank = rank;
            if (p.rank != rank || (mine != 0 && mine != side)) {
                err = path + ": " + t.name + " does not pair with " + where(layer, module) + "'s lora_" +
                      (is_a ? "b" : "a") + " (" + std::to_string((long long) p.in) + "x" +
                      std::to_string((long long) p.out) + " r" + std::to_string((long long) p.rank) +
                      " already read)";
                return false;
            }
            mine = side;
            std::vector<uint16_t>& dst = is_a ? p.a : p.b;
            bool& have = is_a ? p.have_a : p.have_b;
            if (have) { err = path + ": " + t.name + " appears twice"; return false; }
            have = true;
            const uint64_t elements = bytes / (t.type == 0 ? 4u : 2u);
            dst.resize((size_t) elements);
            const void* src = f.tensor_data(t);
            if (t.type == 0) {
                const float* fp = reinterpret_cast<const float*>(src);
                for (size_t i = 0; i < dst.size(); ++i) {
                    if (!std::isfinite(fp[i])) { err = path + ": " + t.name + " has a non-finite value"; return false; }
                    dst[i] = basalt::kernels::bf16_from_f32(fp[i]);
                }
            } else {
                const uint16_t* hp = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < dst.size(); ++i) {
                    const float v = basalt::fp16_to_fp32(hp[i]);
                    if (!std::isfinite(v)) { err = path + ": " + t.name + " has a non-finite value"; return false; }
                    dst[i] = basalt::kernels::bf16_from_f32(v);
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (pairs.empty()) { err = path + ": no factor pairs"; return false; }
    std::vector<basalt::kernels::LoraItem> items;
    int64_t r_min = 0, r_max = 0;
    for (auto& [key, p] : pairs) {
        if (!p.have_a || !p.have_b) {
            err = path + ": " + where(key.first, key.second) + ".weight has only lora_" + (p.have_a ? "a" : "b");
            return false;
        }
        int64_t in = 0, out = 0;
        if (!lora_expected_dims(g, key.second, in, out, n_vocab)) {
            err = path + ": no supported shape on this model for module " +
                  basalt::kernels::lora_module_name(key.second);
            return false;
        }
        if (p.in != in || p.out != out) {
            err = path + ": " + where(key.first, key.second) + ".weight is " + std::to_string((long long) in) + "x" +
                  std::to_string((long long) out) + " on this model, the file's factor is " +
                  std::to_string((long long) p.in) + "x" + std::to_string((long long) p.out);
            return false;
        }
        const float item_scale = alpha > 0.0f ? alpha / (float) p.rank : 1.0f;
        if (!std::isfinite(file_scale * item_scale)) { err = path + ": adapter scale is not finite"; return false; }
        r_min = r_min == 0 ? p.rank : std::min(r_min, p.rank);
        r_max = std::max(r_max, p.rank);
        basalt::kernels::LoraItem it;
        it.layer = key.first;
        it.module = key.second;
        it.in = p.in;
        it.out = p.out;
        it.rank = p.rank;
        it.scale = item_scale;
        it.a = std::move(p.a);
        it.b = std::move(p.b);
        items.push_back(std::move(it));
    }
    if (alpha <= 0.0f)
        basalt::log::warn("basalt generate", "%s has no adapter.lora.alpha: scale is the flag's %g alone", path.c_str(),
                          file_scale);
    std::string ue;
    if (!basalt::kernels::lora_upload(std::move(items), file_scale, ue)) { err = path + ": " + ue; return false; }
    const std::string r_str = r_min == r_max ? std::to_string((long long) r_min)
                                             : std::to_string((long long) r_min) + ".." + std::to_string((long long) r_max);
    summary = (name_of.empty() ? path : name_of) + " r" + r_str + " scale " +
              std::to_string(file_scale) + " (" + std::to_string(pairs.size()) + " factors)";
    basalt::log::info("basalt generate", "lora: %s", summary.c_str());
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
