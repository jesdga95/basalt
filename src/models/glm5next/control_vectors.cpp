// src/models/glm5next/control_vectors.cpp - the `--control-vector-scaled` files into the shared kernel's
// tables: the same reading as deepseek41's port (llama.cpp's control-vector load with the projection-mode
// patch), here from the LoadRequest.  The steering range stops at the model's own blocks: the pack's
// next-n drafter blocks are geometry too but were never fit, so they stay out.
#include "models/glm5next/control_vectors.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <vector>

namespace basalt::models::glm5next {

bool load_control_vectors(const model::LoadRequest& req, const Geometry& g, std::string& err) {
    if (req.cvec_files.empty()) return true;
    const int64_t L = g.n_model_layers(), N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : req.cvec_files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "glm5next")
                basalt::log::warn("basalt glm5next", "%s was made for '%s', not glm5next", path.c_str(), hint->s.c_str());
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
    const int first = req.cvec_first <= 0 ? 1 : req.cvec_first;
    const int last = (req.cvec_last <= 0 || req.cvec_last >= L) ? (int) L - 1 : req.cvec_last;
    const int single = req.cvec_mode == 0 ? req.cvec_single : -1;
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
        if (req.cvec_mode == 0) {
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
    if (!basalt::kernels::cvec_upload(dir, s, req.cvec_mode, first, last, N, basalt::kernels::kHcMult, err)) return false;
    basalt::log::info("basalt glm5next", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                      req.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}  // namespace basalt::models::glm5next
