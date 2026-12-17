// src/models/qwen4exp/cli/cvec_tables.hpp - the control vector files read into the tables `cvec_upload` takes (host
// only, no device): llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale, summed;
// layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit direction and its
// norm as the scale).  A GLP project file is the exception the spec asks for: its alpha is never folded into the
// direction, so the stored unit direction goes up as it is and alpha, with its sign, is the layer's scale.  A layer of
// zero strength (alpha 0, scale 0, a zero direction) is not steered at all, and when no layer is, nothing is applied.
#pragma once

#include "basalt/artifact/glp.hpp"
#include "basalt/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::cli {

/// What the command line asks for (Options' cvec_* fields and the model's geometry).
struct CvecRequest {
    std::vector<std::pair<std::string, float>> files;   ///< file, scale (NaN: none given, so 1 or a GLP file's alpha)
    int first = -1, last = -1;                          ///< --control-vector-layer-range (<= 0: 1, the last layer)
    int mode = 1;                                       ///< 0 = project, 1 = add
    int single = -1;                                    ///< --cvec-dir single:L (project mode), else -1
    int64_t n_layers = 0, n_embd = 0, hc = 1;
    std::string model;                                  ///< the pack's model name (empty: unnamed)
};

/// The tables, and what the loader reports.
struct CvecTables {
    std::vector<float> dir, s;           ///< n_layers * width and n_layers, as `cvec_upload` takes them
    int64_t width = 0;                   ///< n_embd, or n_embd * hc (a token's streams as one vector)
    int first = 1, last = 0;
    int steered = 0;                     ///< layers with s != 0; 0: nothing to apply, the engine runs the stock model
    std::vector<std::string> warnings;   ///< for the log
};

/// Reads the request's files into `out`.  False with `err` set when a file or the request is refused.
inline bool build_cvec_tables(const CvecRequest& q, CvecTables& out, std::string& err) {
    // A direction is one stream wide (n_embd: every hyper-connection stream on its own), or all hc streams wide
    // (n_embd * hc: a token's streams as one stream-major vector, as a GLP file's residual_stream_post_layer
    // directions are).  Every file must use the same width.
    out = CvecTables{};
    const int64_t L = q.n_layers, E = q.n_embd;
    int64_t N = 0;
    std::vector<float> data;
    std::vector<bool> have((size_t) L, false);
    bool glp_project = false;   // the one file is a GLP project file: `data` holds its directions as stored
    float alpha = 1.0f;         // then its alpha, the scale of every layer
    for (const auto& [path, given] : q.files) {
        if (!std::isnan(given) && !std::isfinite(given)) { err = path + ": the scale is not a finite number"; return false; }
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            // the file names the model it was made for: this architecture, or the pack's model (any letter case)
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            const auto lower = [](std::string s) {
                for (char& c : s) c = (char) std::tolower((unsigned char) c);
                return s;
            };
            if (hint != nullptr && hint->s != "qwen4exp" && (q.model.empty() || lower(hint->s) != lower(q.model)))
                out.warnings.push_back(path + " was made for '" + hint->s + "', not " + (q.model.empty() ? "qwen4exp" : q.model));
            basalt::GlpInfo glp;
            if (!basalt::glp_check(f, q.mode == 0 ? "project" : "add", glp, err)) { err = path + ": " + err; return false; }
            if (glp.glp && q.single >= 0) {
                err = path + ": --cvec-dir single:" + std::to_string(q.single) + " puts one layer's direction on every layer, "
                             "and a GLP file's direction.N applies at layer N only";
                return false;
            }
            if (glp.glp && glp.mode == "project" && q.files.size() > 1) {
                err = path + ": a GLP project file is not merged with another control vector";
                return false;
            }
            if (glp.glp && q.hc > 1 && glp.width == (uint64_t) E) {
                err = path + ": a GLP direction one stream wide means the streams' mean on this model, which is not applied here; "
                             "a direction of every stream's width (" + std::to_string((long long) (E * q.hc)) + ") is";
                return false;
            }
            // --control-vector FILE (no scale) takes a GLP file's own alpha
            const float scale = !std::isnan(given) ? given : glp.has_alpha ? (float) glp.alpha : 1.0f;
            if (!std::isfinite(scale)) { err = path + ": alpha " + std::to_string(glp.alpha) + " does not fit a float"; return false; }
            glp_project = glp.glp && glp.mode == "project";
            if (glp_project) alpha = scale;
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);   // a GLP file's names are canonical
                if (glp.glp && l >= L) {
                    err = path + ": " + t.name + " is past the model's " + std::to_string((long long) L) + " layers";
                    return false;
                }
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                const uint64_t n = t.elements();
                if (N == 0 && t.type == 0 && (n == (uint64_t) E || n == (uint64_t) (E * q.hc))) {
                    N = (int64_t) n;
                    data.assign((size_t) (L * N), 0.0f);
                }
                if (t.type != 0 || n != (uint64_t) N || N == 0) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) (N ? N : E)) + " f32" +
                          (N ? "" : " (or " + std::to_string((long long) (E * q.hc)) + " for all streams)");
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                if (glp_project) std::copy(src, src + N, data.begin() + (size_t) (l * N));
                else for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = q.first <= 0 ? 1 : q.first;
    const int last = (q.last <= 0 || q.last >= L) ? (int) L - 1 : q.last;
    if (q.single >= 0 && (q.single >= L || !have[(size_t) q.single])) {
        err = "--cvec-dir single:" + std::to_string(q.single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int directions = 0, steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = q.single >= 0 ? q.single : l;
        if (!have[(size_t) src]) continue;
        ++directions;
        const float* d = data.data() + (size_t) (src * N);
        float* row = dir.data() + (size_t) (l * N);
        if (glp_project) {
            // h <- h - alpha (h . d) d with the stored unit d: no renormalization, and a negative alpha keeps its sign
            if (alpha == 0.0f) continue;
            s[(size_t) l] = alpha;
            std::copy(d, d + N, row);
        } else if (q.mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) row[j] = (float) (d[j] / nrm);
        } else {
            if (std::all_of(d, d + N, [](float x) { return x == 0.0f; })) continue;   // h + 0 is no edit: none is made
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, row);
        }
        ++steered;
    }
    if (directions == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    out.dir = std::move(dir);
    out.s = std::move(s);
    out.width = N;
    out.first = first;
    out.last = last;
    out.steered = steered;
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
