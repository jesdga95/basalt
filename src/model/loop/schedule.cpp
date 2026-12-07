// src/model/loop/schedule.cpp - the looped adapter's schedule and host fold.  See include/basalt/model/loop/schedule.hpp.
#include "basalt/model/loop/schedule.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::model::loop {

std::vector<int> Config::visit_counts() const {
    std::vector<int> v((size_t) std::max<int64_t>(n_layers, 0), 1);
    for (int64_t l = 0; l < n_layers; ++l) v[(size_t) l] = visits(l);
    return v;
}

int Config::slot(int idx) const {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

bool Config::has_mixer(int64_t layer) const { return std::binary_search(mixer_layers.begin(), mixer_layers.end(), layer); }

bool runs(const Config& c, int64_t lb, int64_t le) { return c.on() && lb <= c.core_lb && c.core_le <= le; }

bool check_stage(const Config& c, int64_t lb, int64_t le, std::string& err) {
    if (!c.on() || runs(c, lb, le) || le <= c.core_lb || lb >= c.core_le) return true;
    err = "--loop-adapter: a stage of layers [" + std::to_string((long long) lb) + ", " + std::to_string((long long) le) +
          ") cuts the looped core [" + std::to_string((long long) c.core_lb) + ", " + std::to_string((long long) c.core_le) +
          "); the cut must fall outside it";
    return false;
}

bool check_cuts(const Config& c, const std::vector<int>& first, int64_t n_layers, std::string& err) {
    for (size_t i = 0; i < first.size(); ++i) {
        const int64_t lb = first[i], le = i + 1 < first.size() ? first[i + 1] : n_layers;
        std::string why;
        if (check_stage(c, lb, le, why)) continue;
        const auto n = [](int64_t v) { return std::to_string((long long) v); };
        err = "layer split: the cut at layer " + n(lb > c.core_lb ? lb : le) + " lands inside the looped adapter's core (layers " +
              n(c.core_lb) + "-" + n(c.core_le - 1) + "); set gpu-share so every cut falls at or before layer " + n(c.core_lb) +
              " or at or after layer " + n(c.core_le);
        return false;
    }
    return true;
}

int core_stage(const Config& c, const std::vector<int>& first, int64_t n_layers) {
    for (size_t i = 0; i < first.size(); ++i)
        if (runs(c, first[i], i + 1 < first.size() ? first[i + 1] : n_layers)) return (int) i;
    return -1;
}

std::vector<Visit> schedule(const Config& c, int64_t lb, int64_t le) {
    std::vector<Visit> v;
    const auto coda_lora = [&](Visit& s) {
        if (c.on() && s.layer >= c.core_le && s.layer < c.core_le + c.coda)
            s.lora = (int) ((c.passes - 1) * c.core_len() + (s.layer - c.core_le));
    };
    if (!runs(c, lb, le)) {
        for (int64_t l = lb; l < le; ++l) {
            Visit s;
            s.layer = l;
            coda_lora(s);
            v.push_back(s);
        }
        return v;
    }
    const int64_t CL = c.core_len();
    for (int64_t l = lb; l < c.core_le; ++l) {   // the prelude and core pass 0
        Visit s;
        s.layer = l;
        if (c.in_core(l)) {
            s.core = (int) (l - c.core_lb);
            s.final = false;
        }
        s.save_anchor = l == c.core_lb;
        s.save_mprev = l == c.core_le - 1;
        s.materialize = s.save_mprev || l + 1 == c.core_lb;
        v.push_back(s);
    }
    for (int p = 1; p < c.passes; ++p)
        for (int64_t i = 0; i < CL; ++i) {
            Visit s;
            s.layer = c.core_lb + i;
            s.pass = p;
            s.core = (int) i;
            s.final = p + 1 == c.passes;
            s.entry = i == 0;
            s.lora = (int) ((p - 1) * CL + i);
            if (c.has_mixer(s.layer)) s.mixer = s.lora;
            s.save_mprev = i == CL - 1 && p + 1 < c.passes;
            s.materialize = s.save_mprev || (i + 1 < CL && c.has_mixer(s.layer + 1));
            v.push_back(s);
        }
    for (int64_t l = c.core_le; l < le; ++l) {
        Visit s;
        s.layer = l;
        coda_lora(s);
        v.push_back(s);
    }
    return v;
}

int extra_visits(const Config& c, int64_t lb, int64_t le, int64_t layer) {
    return runs(c, lb, le) && c.in_core(layer) ? c.passes - 1 : 0;
}

std::vector<float> fold_lora_b(const float* b, int out, int rank, const float* pd, const float* rd, double alpha) {
    std::vector<double> gate((size_t) rank, 1.0);
    for (int k = 0; k < rank; ++k) gate[(size_t) k] += (pd ? (double) pd[k] : 0.0) + (rd ? (double) rd[k] : 0.0);
    const double scale = alpha / (double) rank;
    std::vector<float> r((size_t) out * rank);
    for (int o = 0; o < out; ++o)
        for (int k = 0; k < rank; ++k)
            r[(size_t) o * rank + k] = (float) ((double) b[(size_t) o * rank + k] * gate[(size_t) k] * scale);
    return r;
}

std::vector<float> fold_gate(const float* base, const float* pass_row, const float* rem_row, int64_t n, bool tanh_it) {
    std::vector<float> r((size_t) n);
    for (int64_t j = 0; j < n; ++j) {
        const double v = (double) base[j] + (pass_row ? (double) pass_row[j] : 0.0) + (rem_row ? (double) rem_row[j] : 0.0);
        r[(size_t) j] = (float) (tanh_it ? std::tanh(v) : v);
    }
    return r;
}

}  // namespace basalt::model::loop
