#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/decensor.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace basalt::models::qwen4exp::cli {

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports.
bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                basalt::log::warn("basalt generate", "%s was made for '%s', not qwen4exp", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!basalt::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, g.hc, err)) return false;
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    basalt::log::info("basalt generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

bool load_decensor_vector(const Options& o, const basalt::core::ModelFile& model_file,
                          const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    if (!o.decensor.active()) return true;
    if (o.decensor.strength == 0.0f) {
        summary = "0";
        basalt::log::info("basalt generate", "decensor strength is 0; leaving the model unchanged");
        return true;
    }

    basalt::core::DecensorModelInfo info;
    info.n_embd = g.n_embd;
    info.n_layer = g.n_layers;
    info.model_size = (int64_t) model_file.pack_bytes();
    info.model_path = o.model;
    if (const basalt::core::Json* kv = model_file.meta().get("gguf_kv")) {
        auto get_str = [&](const char* key) -> std::string {
            const basalt::core::Json* v = kv->get(key);
            if (v == nullptr) return {};
            if (v->is_string()) return v->s;
            if (v->type == basalt::core::Json::Type::Int) return std::to_string(v->i64());
            return {};
        };
        if (const basalt::core::Json* toks = kv->get("tokenizer.ggml.tokens")) {
            info.n_vocab = (int64_t) toks->count;
        }
        info.arch = get_str("general.architecture");
        info.name = get_str("general.name");
        info.basename = get_str("general.basename");
        info.file_type = get_str("general.file_type");
        info.quantization_version = get_str("general.quantization_version");
        info.chat_template = get_str("tokenizer.chat_template");
    }

    basalt::core::DecensorMap map;
    std::string resolved_path;
    const auto status = basalt::core::decensor_resolve_map(o.decensor, info, map, resolved_path, err);
    if (status == basalt::core::DecensorResolveStatus::Disabled) return true;
    if (status == basalt::core::DecensorResolveStatus::CacheMiss) {
        err = "no cached decensor map at '" + resolved_path +
              "' (automatic contrast-prompt extraction is not yet wired for this model; pass --decensor <file.gguf>)";
        return false;
    }
    if (status != basalt::core::DecensorResolveStatus::Loaded) return false;

    const int64_t L = g.n_layers;
    const int64_t N = g.n_embd;
    const int n_dir = map.n_dir;
    std::vector<float> dir((size_t) L * (size_t) n_dir * (size_t) N, 0.0f);
    std::vector<float> s((size_t) L, 0.0f);
    int first = (int) L;
    int last = 0;
    for (size_t idx = 0; idx < map.active_layers.size(); ++idx) {
        const int il = map.active_layers[idx];
        if (il < 1 || il >= L) continue;
        first = std::min(first, il);
        last = std::max(last, il);
        s[(size_t) il] = o.decensor.strength;
        std::copy(map.bases[idx].begin(), map.bases[idx].end(),
                  dir.begin() + (size_t) il * (size_t) n_dir * (size_t) N);
    }
    if (first > last) {
        err = "decensor map has no layers within 1.." + std::to_string((long long) (L - 1));
        return false;
    }
    if (!basalt::kernels::cvec_upload(dir, s, /*mode=*/0, first, last, N, g.hc, err, n_dir)) return false;
    summary = "decensor:" + std::to_string(first) + "-" + std::to_string(last) +
              "x" + std::to_string(n_dir);
    basalt::log::info("basalt generate", "decensor map %s (layers %d..%d, %zu active, n_dir=%d, strength=%.3f)",
                      resolved_path.c_str(), first, last, map.active_layers.size(), n_dir,
                      (double) o.decensor.strength);
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
