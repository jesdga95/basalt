// src/models/museglimmer/cvec.cpp - the control vector of a Muse Glimmer model (model.hpp): llama.cpp's
// `common_control_vector_load` (every file's `direction.<l>` times its scale, summed; layer 0 has none) and its
// projection mode, applied after layer l's residual (ffn_end) on that layer's card.
#include "models/museglimmer/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>

namespace basalt::models::museglimmer {

bool MuseGlimmerModel::load_cvec(const model::CvecFlags& c, std::string& err) {
    cv_s_.clear();
    cv_dir_.clear();
    cv_on_.clear();
    if (c.files.empty()) return true;
    const Geometry& g = pack_.geo;
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : c.files) {
        try {
            GgufFile f(path);
            const MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "muse-glimmer" && hint->s != "museglimmer")
                basalt::log::warn("basalt museglimmer", "%s was made for '%s', not museglimmer", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const TensorInfo& t : f.tensors()) {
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
            if (found == 0) {
                err = path + ": no direction.<layer> tensors";
                return false;
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = c.first <= 0 ? 1 : c.first;
    const int last = (c.last <= 0 || c.last >= L) ? (int) L - 1 : c.last;
    const int single = c.project ? c.single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    // project: the unit direction and its norm as the scale; add: the summed vector itself
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t from = single >= 0 ? single : l;
        if (!have[(size_t) from]) continue;
        const float* d = data.data() + (size_t) (from * N);
        if (c.project) {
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
    if (steered == 0) {
        err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last);
        return false;
    }
    const int on = 1;
    for (int k = 0; k < cut_.cards(); ++k) {   // every card holds the table: each steers its own layers
        load_dev_ = device_of(k);
        float* dd = static_cast<float*>(device_buf(dir.size() * sizeof(float)));
        int* dn = static_cast<int*>(device_buf(sizeof(int)));
        if (dd == nullptr || dn == nullptr ||
            core::device_copy(dd, dir.data(), dir.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(dn, &on, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "out of device memory for the control vector";
            return false;
        }
        cv_dir_.push_back(dd);
        cv_on_.push_back(dn);
    }
    load_dev_ = device_;
    cv_s_ = std::move(s);
    cv_project_ = c.project;
    cv_live_ = true;
    basalt::log::info("basalt museglimmer", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                      c.project ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

void MuseGlimmerModel::cvec_into(FfnEnd& fe, int l) const {
    if (cv_s_.empty() || cv_s_[(size_t) l] == 0.0f) return;
    const int k = card_of(l);
    fe.cv_dir = cv_dir_[(size_t) k] + (size_t) l * (size_t) pack_.geo.n_embd;
    fe.cv_on = cv_on_[(size_t) k];
    fe.cv_s = cv_s_[(size_t) l];
    fe.cv_project = cv_project_;
}

void MuseGlimmerModel::cvec_set(bool on) const {
    if (cv_s_.empty() || on == cv_live_) return;
    const int v = on ? 1 : 0;
    for (int k = 0; k < (int) cv_on_.size(); ++k) {
        const core::OnDevice at(device_of(k));
        cudaDeviceSynchronize();   // nothing in flight may still read the switch
        core::device_copy(cv_on_[(size_t) k], &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cv_live_ = on;
}

}  // namespace basalt::models::museglimmer
