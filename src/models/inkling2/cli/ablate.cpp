// src/models/inkling2/cli/ablate.cpp - the external bank's GGUF, checked against the geometry it will steer.
#include "ablate.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "models/inkling2/pack.hpp"

#include <cmath>
#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

std::string text(const GgufFile& f, const char* key, bool required, std::string& err) {
    const MetaValue* v = f.get(key);
    if (v == nullptr || v->type != MetaType::STRING) {
        if (required) err = std::string(key) + ": missing string metadata";
        return {};
    }
    return v->s;
}

double number(const GgufFile& f, const char* key, bool required, std::string& err) {
    const MetaValue* v = f.get(key);
    if (v == nullptr || !v->is_num()) {
        if (required) err = std::string(key) + ": missing number metadata";
        return 0.0;
    }
    return v->num();
}

}  // namespace

bool ablate_quant_known(const std::string& quant) {
    if (quant.empty()) return false;
    for (uint32_t t = 0; t < 64; ++t) {
        const char* name = ggml_type_name(t);
        if (name != nullptr && name[0] != '?' && quant == name) return true;
    }
    return false;
}

bool ablate_quant_of_fitted(const std::string& fitted, std::string& quant) {
    const size_t dash = fitted.rfind('-');
    quant = dash == std::string::npos ? fitted : fitted.substr(dash + 1);
    return !quant.empty();
}

bool load_ablate(const std::string& path, const std::string& quant, const Geometry& g, AblateBank& out, std::string& err) {
    out = AblateBank{};
    try {
        GgufFile f(path);
        const std::string arch = text(f, "general.architecture", true, err);
        if (!err.empty()) return false;
        if (arch != "controlvector") { err = path + ": general.architecture is not 'controlvector'"; return false; }
        if (number(f, "maya.ablate.version", true, err) != 2.0 || !err.empty()) {
            if (err.empty()) err = path + ": unsupported maya.ablate.version (expected 2)";
            return false;
        }
        const std::string scope = text(f, "maya.ablate.scope", true, err);
        if (!err.empty()) return false;
        if (scope != "visit") { err = path + ": maya.ablate.scope is '" + scope + "', expected 'visit'"; return false; }
        const std::string site = text(f, "maya.ablate.site", true, err);
        if (!err.empty()) return false;
        if (site != "stream_moe") { err = path + ": maya.ablate.site is '" + site + "', expected 'stream_moe'"; return false; }
        const std::string model = text(f, "maya.ablate.model", false, err);
        if (!err.empty()) return false;
        if (!model.empty() && model != "Inkling-2-Mini") { err = path + ": bank was fitted on '" + model + "'"; return false; }
        const std::string fitted = text(f, "maya.ablate.fitted_on", true, err);
        if (!err.empty()) return false;
        std::string bank_quant;
        if (!ablate_quant_of_fitted(fitted, bank_quant) || bank_quant != quant) {
            err = path + ": fitted_on '" + fitted + "' is not the expected quant '" + quant + "'";
            return false;
        }
        const double scale = number(f, "maya.ablate.scale", true, err);
        if (!err.empty()) return false;
        if (!std::isfinite(scale) || scale <= 0.0) { err = path + ": maya.ablate.scale must be positive and finite"; return false; }

        if (f.tensors().size() != 1) { err = path + ": expected one directions tensor"; return false; }
        const TensorInfo& t = f.tensors().front();
        if (t.name != "directions") { err = path + ": expected a tensor named 'directions'"; return false; }
        if (t.type != 0) { err = path + ": directions must be F32"; return false; }
        const size_t nd = t.shape.size();
        if (nd < 1 || nd > 3) { err = path + ": directions needs 1 to 3 dimensions"; return false; }
        const uint64_t width = t.shape[0];
        uint64_t k = 1, points = 1;
        if (nd >= 2) points = t.shape[1];
        if (nd == 3) { k = t.shape[1]; points = t.shape[2]; }
        if (k < 1 || k > 16 || points < 1 || points > 4096 || width > 2304) {
            err = path + ": directions shape is outside K 1..16, P 1..4096, E 1..2304";
            return false;
        }
        if ((int64_t) width != (int64_t) g.n_embd || points != g.visits.size()) {
            err = path + ": directions shape [" + std::to_string(width) + "," + std::to_string(k) + "," +
                  std::to_string(points) + "] does not match the geometry [2304,2," + std::to_string(g.visits.size()) + "]";
            return false;
        }
        const uint64_t bytes = t.elements() * sizeof(float);
        const uint64_t data_bytes = f.file_size() > f.data_start() ? f.file_size() - f.data_start() : 0;
        if (t.offset > data_bytes || bytes > data_bytes - t.offset) { err = path + ": directions data past the end of the file"; return false; }
        const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
        for (uint64_t i = 0; i < t.elements(); ++i)
            if (!std::isfinite(src[i])) { err = path + ": directions hold a non-finite value"; return false; }

        const size_t P = (size_t) points, K = (size_t) k, E = (size_t) width;
        out.visits = (int) P;
        out.k = (int) K;
        out.width = (int) E;
        out.scale = (float) scale;
        out.fitted_on = fitted;
        out.dir.assign(P * K * E, 0.0f);
        out.steered.assign(P, 0);
        int steered = 0;
        for (size_t p = 0; p < P; ++p) {
            for (size_t j = 0; j < K; ++j) {
                const float* row = src + (p * K + j) * E;
                double norm2 = 0.0;
                for (size_t d = 0; d < E; ++d) norm2 += (double) row[d] * row[d];
                if (!(norm2 > 0.0)) continue;
                double norm = std::sqrt(norm2);
                float* dst = out.dir.data() + (p * K + j) * E;
                for (size_t d = 0; d < E; ++d) dst[d] = (float) ((double) row[d] / norm);
                out.steered[p] = 1;
            }
            if (out.steered[p]) ++steered;
        }
        if (steered == 0) { err = path + ": no nonzero directions"; return false; }
        const double want = number(f, "maya.ablate.n_steered", false, err);
        if (!err.empty()) return false;
        if (want != 0.0 && want != (double) steered) {
            err = path + ": maya.ablate.n_steered is " + std::to_string((long long) want) + ", rows say " +
                  std::to_string(steered);
            return false;
        }
        basalt::log::info("basalt inkling2", "ablate: site=%s points=%d K=%d scale=%.6g fitted_on=%s (%d steered)",
                          site.c_str(), (int) P, (int) K, scale, fitted.c_str(), steered);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

}  // namespace basalt::models::inkling2
