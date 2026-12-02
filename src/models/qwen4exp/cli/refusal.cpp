// src/models/qwen4exp/cli/refusal.cpp - the refusal-direction bank GGUF, checked against the geometry it will steer.
#include "refusal.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdint>

namespace basalt::models::qwen4exp::cli {

bool load_refusal(const std::string& path, const basalt::core::ModelGeometry& g, RefusalHost& out, std::string& err) {
    out = RefusalHost{};
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> dir((size_t) L * N, 0.0f);
    std::vector<bool> have((size_t) L, false);
    try {
        GgufFile f(path);
        const MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") {
            err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
            return false;
        }
        const MetaValue* hint = f.get("controlvector.model_hint");
        if (hint != nullptr && hint->s != "qwen4exp") {
            err = path + ": the bank was made for '" + hint->s + "', not qwen4exp";
            return false;
        }
        for (const auto& [key, _] : f.metadata()) {
            if (key.rfind("maya.ablate.", 0) == 0) {
                err = path + ": a maya.ablate bank is an Inkling 2 bank (site=stream_moe, directions tensor); "
                       "this engine takes the Flash-Next refusal-direction bank (direction.<layer> tensors)";
                return false;
            }
        }
        int found = 0;
        for (const basalt::TensorInfo& t : f.tensors()) {
            if (t.name.rfind("direction.", 0) != 0) continue;
            const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
            if (l < 1 || l >= L) continue;   // layer 0 has no direction; past the model is ignored
            if (t.type != 0 || t.elements() != (uint64_t) N) {
                err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                return false;
            }
            const uint64_t bytes = t.elements() * sizeof(float);
            const uint64_t data_bytes = f.file_size() > f.data_start() ? f.file_size() - f.data_start() : 0;
            if (t.offset > data_bytes || bytes > data_bytes - t.offset) {
                err = path + ": " + t.name + " data past the end of the file";
                return false;
            }
            const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
            for (int64_t j = 0; j < N; ++j) {
                if (!std::isfinite(src[j])) {
                    err = path + ": " + t.name + " holds a non-finite value";
                    return false;
                }
                dir[(size_t) (l * N + j)] = src[j];
            }
            have[(size_t) l] = true;
            ++found;
        }
        if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        int steered = 0;
        out.s.assign((size_t) L, 0.0f);
        for (int64_t l = 1; l < L; ++l) {
            if (!have[(size_t) l]) continue;
            float* row = dir.data() + (size_t) l * N;
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) row[j] * row[j];
            nrm = std::sqrt(nrm);
            if (!(nrm > 0.0)) continue;   // a zero direction is unsteered, as in llama.cpp's cvec loader
            for (int64_t j = 0; j < N; ++j) row[j] = (float) ((double) row[j] / nrm);
            out.s[(size_t) l] = 1.0f;
            ++steered;
        }
        if (steered == 0) {
            err = path + ": no nonzero directions in layers 1.." + std::to_string(L - 1);
            return false;
        }
        out.dir = dir;
        out.summary = std::to_string(steered) + " layers steered (1.." + std::to_string(L - 1) + "), unit directions";
        basalt::log::info("basalt generate", "refusal direction: site=stream_moe layers=1..%lld steered=%d (unit directions)",
                          (long long) L - 1, steered);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
