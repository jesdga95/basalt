#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/artifact/glp.hpp"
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
    // A direction is one stream wide (n_embd: every hyper-connection stream on its own), or all hc streams wide
    // (n_embd * hc: a token's streams as one stream-major vector, as a GLP file's residual_stream_post_layer
    // directions are).  Every file must use the same width.
    const int64_t L = g.n_layers, E = g.n_embd;
    int64_t N = 0;
    std::vector<float> data;
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, given] : o.cvec_files) {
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
            basalt::GlpInfo glp;
            if (!basalt::glp_check(f, o.cvec_mode == 0 ? "project" : "add", glp, err)) { err = path + ": " + err; return false; }
            if (glp.glp && glp.mode == "project" && o.cvec_files.size() > 1) {
                err = path + ": a GLP project file is not merged with another control vector";
                return false;
            }
            if (glp.glp && g.hc > 1 && glp.width == (uint64_t) E) {
                err = path + ": a GLP direction one stream wide means the streams' mean on this model, which is not applied here; "
                             "a direction of every stream's width (" + std::to_string((long long) (E * g.hc)) + ") is";
                return false;
            }
            // --control-vector FILE (no scale) takes a GLP file's own alpha
            const float scale = !std::isnan(given) ? given : glp.has_alpha ? (float) glp.alpha : 1.0f;
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (glp.glp && l >= L) {
                    err = path + ": " + t.name + " is past the model's " + std::to_string((long long) L) + " layers";
                    return false;
                }
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                const uint64_t n = t.elements();
                if (N == 0 && t.type == 0 && (n == (uint64_t) E || n == (uint64_t) (E * g.hc))) {
                    N = (int64_t) n;
                    data.assign((size_t) (L * N), 0.0f);
                }
                if (t.type != 0 || n != (uint64_t) N || N == 0) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) (N ? N : E)) + " f32" +
                          (N ? "" : " (or " + std::to_string((long long) (E * g.hc)) + " for all streams)");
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
    if (!basalt::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, E, g.hc, N == E * g.hc && g.hc > 1, err)) return false;
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + (N == E ? "" : ":joint") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    basalt::log::info("basalt generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
