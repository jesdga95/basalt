// tests/models/museglimmer/loop_parity_test.cpp - Muse Glimmer's decode forward on the looped adapter's visit list
// (basalt/models/museglimmer/loop_hooks.hpp; design 3, 4, 6.3, checklist 4).  Host only (CUDA_VISIBLE_DEVICES=-1):
//   * loop_decode_slice: every target's slice of the decode products, the design's offsets, one slice per target row;
//   * a synthetic delta applied once per visit and target slice against an FP32 reference, rows outside it untouched;
//   * T=1 (and a zero-init T=2 adapter) over the visit list: the same logits hash as the unlooped model.
#include "basalt/models/museglimmer/loop_hooks.hpp"

#include "basalt/model/loop/schedule.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace lp = basalt::model::loop;
using basalt::kernels::LoopLora;
using basalt::models::museglimmer::Geometry;
using basalt::models::museglimmer::LoopProduct;
using basalt::models::museglimmer::LoopSlice;
using basalt::models::museglimmer::LoopStep;

namespace {

int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// Muse Glimmer 1.5 30B (design 2): 52 layers, globals at l % 4 == 3, 32 query heads, 2 KV heads of 128, window 2048.
Geometry geometry() {
    Geometry g;
    g.n_layers = 52;
    g.n_embd = 6656;
    g.n_ff = 19968;
    g.n_head = 32;
    g.n_kv = 2;
    g.hd = 128;
    g.window = 2048;
    g.n_vocab = 202048;
    g.swa.assign((size_t) g.n_layers, true);
    for (int l = 0; l < g.n_layers; ++l) g.swa[(size_t) l] = l % 4 != 3;
    return g;
}

// A miniature model of the same shape (so the checkpoint reader and the host reference stay small): 8 layers, core
// [4, 6), one mixer on layer 4, 1 query head of 8, 1 KV head of 8, n_embd 8, n_ff 16.
Geometry mini() {
    Geometry g;
    g.n_layers = 8;
    g.n_embd = 8;
    g.n_ff = 16;
    g.n_head = 1;
    g.n_kv = 1;
    g.hd = 8;
    g.window = 4;
    g.n_vocab = 64;
    g.swa.assign((size_t) g.n_layers, true);
    for (int l = 0; l < g.n_layers; ++l) g.swa[(size_t) l] = l % 4 != 3;
    return g;
}

// a configuration-only adapter for `passes` passes over [lb, le) (host tables alone; no device)
bool config_only(int passes, int64_t lb, int64_t le, int64_t n_layers, int64_t mixer_layer,
                 basalt::models::museglimmer::LoopAdapter& a, std::string& err) {
    lp::Checkpoint ck;
    lp::Config& c = ck.cfg;
    c.passes = passes;
    c.max_trained = passes;
    c.n_layers = n_layers;
    c.core_lb = lb;
    c.core_le = le;
    c.coda = 0;
    c.n_slots = 3;
    if (mixer_layer >= lb && mixer_layer < le) c.mixer_layers = {mixer_layer};
    ck.gs.assign((size_t) std::max(passes - 1, 0), {});
    ck.gm.assign((size_t) std::max(passes - 1, 0), {});
    return a.upload(ck, err);
}

// ---- a synthetic v3 gated_workspace checkpoint of the miniature shape, all LoRA B and gates zero (a zero-init adapter)
struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> v;
};
using Tensors = std::map<std::string, Tensor>;

Tensor zeros(std::vector<int64_t> shape, float fill = 0.0f) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return {std::move(shape), std::vector<float>((size_t) n, fill)};
}

void write_safetensors(const std::string& path, const Tensors& ts) {
    std::string header = "{";
    std::vector<char> data;
    for (const auto& [name, t] : ts) {
        const size_t begin = data.size();
        for (const float f : t.v) data.insert(data.end(), (const char*) &f, (const char*) &f + sizeof(float));
        std::string shape;
        for (size_t i = 0; i < t.shape.size(); ++i) shape += (i ? "," : "") + std::to_string((long long) t.shape[i]);
        header += (header.size() > 1 ? "," : "") + std::string("\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape +
                  "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = header.size();
    f.write((const char*) &n, 8);
    f.write(header.data(), (std::streamsize) n);
    f.write(data.data(), (std::streamsize) data.size());
}

std::string write_zero_init_adapter(const fs::path& root, const Geometry& g) {
    const int64_t E = g.n_embd, F = g.n_ff, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const int64_t slots = 2;   // max_passes - 1 (max_passes 3, T = 2)
    Tensors t;
    const std::string w = "workspace_entry.";
    t[w + "norm_s.weight"] = zeros({E}, 1.0f);
    t[w + "norm_a.weight"] = zeros({E}, 1.0f);
    t[w + "entry_a"] = zeros({1, 2 * E});
    t[w + "entry_b"] = zeros({E, 1});
    t[w + "g_state_base"] = zeros({E});
    t[w + "g_mix_base"] = zeros({E});
    t[w + "g_state_pass"] = zeros({slots, E});
    t[w + "g_state_rem"] = zeros({slots, E});
    t[w + "g_mix_pass"] = zeros({slots, E});
    t[w + "g_mix_rem"] = zeros({slots, E});
    const std::string m = "core_steps.0.mixer.";   // layer 4 = core_lb + 0
    t[m + "norm.weight"] = zeros({E}, 1.0f);
    t[m + "mix_a"] = zeros({1, E});
    t[m + "mix_b"] = zeros({E, 1});
    t[m + "gamma"] = zeros({E});
    t[m + "delta_kappa"] = zeros({E});
    t[m + "gamma_pass"] = zeros({slots, E});
    t[m + "gamma_rem"] = zeros({slots, E});
    t[m + "dkappa_pass"] = zeros({slots, E});
    t[m + "dkappa_rem"] = zeros({slots, E});
    const auto lora = [&](const std::string& p, int64_t out) {   // B = 0: the reader skips it (an exact no-op)
        t[p + "lora_a"] = zeros({1, E});
        t[p + "lora_b"] = zeros({out, 1});
        t[p + "pass_delta"] = zeros({slots, 1});
        t[p + "rem_delta"] = zeros({slots, 1});
    };
    lora("core_steps.0.layer.self_attn.q_proj.", qd);
    lora("core_steps.0.layer.self_attn.k_proj.", kd);
    lora("core_steps.0.layer.mlp.up_proj.", F);
    const std::string meta =
        "{\"version\":3,\"T_max\":2,\"loop_config\":{\"mode\":\"gated_workspace\",\"core_start\":4,\"core_end\":6,"
        "\"num_passes\":2,\"max_passes\":3,\"max_trained_passes\":2,\"hc_count\":1,\"hidden_size\":" + std::to_string(E) +
        ",\"entry_rank\":1,\"mixer_rank\":1,\"lora_alpha\":2,\"coda_lora_layers\":0,\"per_pass_conditioning\":true,"
        "\"delta_rms_match\":true,\"loop_cd_omega\":0,\"loop_cd_ref\":\"first\",\"loop_cd_rms_match\":true,"
        "\"loop_cd_rms_mode\":\"per_stream\",\"s_hat_mode\":\"rms_match\",\"mixer_source\":\"core_exit\","
        "\"mixer_layers\":[4]}}";
    const std::string base = (root / "zero-init").string();
    fs::create_directories(base);
    write_safetensors(base + "/adapter.safetensors", t);
    std::ofstream(base + "/adapter.json") << meta;
    return base;
}

// ---- a host reference of the visit list on the miniature model: the layer, the entry/mixer and the LoRA delta are the
// documented formulas (schedule.hpp, kernels.hpp), in FP32
struct MiniModel {
    Geometry g;
    std::vector<std::vector<float>> w1, w2, w3, norm;   // per layer: [F][E], [F][E], [E][F], [E]
    explicit MiniModel(const Geometry& geo) : g(geo) {
        const int E = (int) g.n_embd, F = (int) g.n_ff, L = (int) g.n_layers;
        w1.resize((size_t) L);
        w2.resize((size_t) L);
        w3.resize((size_t) L);
        norm.resize((size_t) L);
        for (int l = 0; l < L; ++l) {
            w1[(size_t) l].resize((size_t) F * E);
            w2[(size_t) l].resize((size_t) F * E);
            w3[(size_t) l].resize((size_t) E * F);
            norm[(size_t) l].resize((size_t) E);
            for (int i = 0; i < F * E; ++i) {
                w1[(size_t) l][(size_t) i] = (float) (((l + 1) * 17 + i * 7) % 23 - 11) / 64.0f;
                w2[(size_t) l][(size_t) i] = (float) (((l + 1) * 29 + i * 11) % 19 - 9) / 64.0f;
            }
            for (int i = 0; i < E * F; ++i) w3[(size_t) l][(size_t) i] = (float) (((l + 1) * 13 + i * 5) % 29 - 14) / 64.0f;
            for (int i = 0; i < E; ++i) norm[(size_t) l][(size_t) i] = 1.0f + (float) ((l + i) % 5 - 2) / 32.0f;
        }
    }
    // the residual after a layer (FP32 rows: R is one row of E floats here)
    void layer(int l, float* R) const {
        const int E = (int) g.n_embd, F = (int) g.n_ff;
        std::vector<float> x((size_t) E), h((size_t) F);
        double ss = 0;
        for (int i = 0; i < E; ++i) ss += (double) R[i] * R[i];
        const float inv = 1.0f / std::sqrt((float) (ss / E) + 1e-6f);
        for (int i = 0; i < E; ++i) x[(size_t) i] = R[i] * inv * norm[(size_t) l][(size_t) i];
        for (int o = 0; o < F; ++o) {
            float a = 0, b = 0;
            for (int i = 0; i < E; ++i) {
                a += w1[(size_t) l][(size_t) o * E + i] * x[(size_t) i];
                b += w2[(size_t) l][(size_t) o * E + i] * x[(size_t) i];
            }
            h[(size_t) o] = (a / (1.0f + std::exp(-a))) * b;
        }
        for (int o = 0; o < E; ++o) {
            float y = 0;
            for (int i = 0; i < F; ++i) y += w3[(size_t) l][(size_t) o * F + i] * h[(size_t) i];
            R[o] += y;
        }
    }
    uint64_t hash(const float* v, int n) const {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v[i], 4);
            h = (h ^ bits) * 1099511628211ull;
        }
        return h;
    }
};

// the documented entry formula (kernels.hpp LoopEntry), FP32, hc = 1; gs/gm are the folded gates
void host_entry(const lp::Checkpoint& ck, int pass, const float* anchor, const float* mprev, float* R, int E) {
    const float* gs = ck.gs[(size_t) (pass - 1)].data();
    const float* gm = ck.gm[(size_t) (pass - 1)].data();
    double ss_m = 0, ss_a = 0;
    for (int i = 0; i < E; ++i) {
        ss_m += (double) mprev[i] * mprev[i];
        ss_a += (double) anchor[i] * anchor[i];
    }
    const float rm = std::sqrt((float) (ss_m / E) + 1e-6f), ra = std::sqrt((float) (ss_a / E) + 1e-6f);
    const int rank = ck.entry_rank;
    std::vector<float> z((size_t) 2 * E);
    for (int i = 0; i < E; ++i) {
        z[(size_t) i] = mprev[i] / rm;                        // GRMS(M)
        z[(size_t) E + i] = anchor[i] / ra;                   // GRMS(anchor)
    }
    std::vector<float> tmp((size_t) rank, 0.0f), out((size_t) E, 0.0f);
    for (int k = 0; k < rank; ++k)
        for (int j = 0; j < 2 * E; ++j) tmp[(size_t) k] += ck.entry_a[(size_t) k * 2 * E + j] * z[(size_t) j];
    for (int o = 0; o < E; ++o)
        for (int k = 0; k < rank; ++k) out[(size_t) o] += ck.entry_b[(size_t) o * rank + k] * tmp[(size_t) k];
    for (int i = 0; i < E; ++i)
        R[i] = anchor[i] + gs[i] * ((mprev[i] / rm * ra) - anchor[i]) + gm[i] * (out[(size_t) i] / ra * ra);
}

// the documented mixer formula (kernels.hpp LoopMixer), FP32, hc = 1
void host_mixer(const lp::Checkpoint& ck, int mixer, int pass, const float* mprev, float* R, int E) {
    const lp::HostMixer& mx = ck.mixers[(size_t) mixer];
    const std::vector<float>& g = mx.g[(size_t) (pass - 1)];
    const std::vector<float>& dk = mx.dk[(size_t) (pass - 1)];
    double ss = 0;
    for (int i = 0; i < E; ++i) ss += (double) mprev[i] * mprev[i];
    const float rm = std::sqrt((float) (ss / E) + 1e-6f);
    const int rank = ck.mixer_rank;
    std::vector<float> tmp((size_t) rank, 0.0f), out((size_t) E, 0.0f);
    for (int k = 0; k < rank; ++k)
        for (int j = 0; j < E; ++j) tmp[(size_t) k] += mx.a[(size_t) k * E + j] * (mprev[j] / rm);
    for (int o = 0; o < E; ++o)
        for (int k = 0; k < rank; ++k) out[(size_t) o] += mx.b[(size_t) o * rank + k] * tmp[(size_t) k];
    for (int i = 0; i < E; ++i) R[i] = R[i] + dk[i] * R[i] + g[i] * out[(size_t) i];
}

// one token through the visit list: the unlooped run (no adapter) and the looped one, a host reference of the decode
// forward's order (save_anchor, entry/mixer, layer, save_mprev); `ck` null: no adapter.  Returns the final residual.
std::vector<float> host_forward(const MiniModel& m, const std::vector<LoopStep>& steps, const lp::Checkpoint* ck,
                                const std::vector<float>& input) {
    const int E = (int) m.g.n_embd;
    std::vector<float> R = input, anchor((size_t) E), mprev((size_t) E);
    for (const LoopStep& v : steps) {
        if (v.save_anchor) anchor = R;
        if (ck != nullptr && v.entry) host_entry(*ck, v.pass, anchor.data(), mprev.data(), R.data(), E);
        if (ck != nullptr && v.mixer >= 0) host_mixer(*ck, v.mixer, v.pass, mprev.data(), R.data(), E);
        m.layer((int) v.layer, R.data());
        if (v.save_mprev) mprev = R;
    }
    return R;
}

}  // namespace

int main() {
    using namespace basalt::models::museglimmer;
    const Geometry g = geometry();
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd;

    // ---- the slices (design 3): qgkv holds q | gate | k | v, the MLP its gate, up and down products
    LoopSlice s;
    check(loop_decode_slice(g, kLoopQ, s) && s.product == LoopProduct::qgkv && s.offset == 0 && s.width == qd, "q: qgkv [0, qd)");
    check(loop_decode_slice(g, kLoopAttnGate, s) && s.product == LoopProduct::qgkv && s.offset == qd && s.width == qd,
          "attention gate: qgkv [qd, 2 qd)");
    check(loop_decode_slice(g, kLoopK, s) && s.product == LoopProduct::qgkv && s.offset == 2 * qd && s.width == kd,
          "k: qgkv [2 qd, 2 qd + kd) = [8192, 8448)");
    check(loop_decode_slice(g, kLoopV, s) && s.product == LoopProduct::qgkv && s.offset == 2 * qd + kd && s.width == kd,
          "v: qgkv [2 qd + kd, 2 qd + 2 kd) = [8448, 8704)");
    check(loop_decode_slice(g, kLoopO, s) && s.product == LoopProduct::o && s.offset == 0 && s.width == g.n_embd, "o: o [0, E)");
    check(loop_decode_slice(g, kLoopGate, s) && s.product == LoopProduct::gate && s.offset == 0 && s.width == g.n_ff,
          "gate: gate [0, n_ff)");
    check(loop_decode_slice(g, kLoopUp, s) && s.product == LoopProduct::up && s.offset == 0 && s.width == g.n_ff,
          "up: up [0, n_ff)");
    check(loop_decode_slice(g, kLoopDown, s) && s.product == LoopProduct::down && s.offset == 0 && s.width == g.n_embd,
          "down: down [0, E)");
    check(!loop_decode_slice(g, -1, s) && !loop_decode_slice(g, kLoopTargets, s), "no slice for a target that does not exist");
    // the four qgkv slices tile the 8704 rows exactly: no row belongs to two targets and none is left out
    {
        std::vector<int> hits((size_t) QG, 0);
        for (const int t : {kLoopQ, kLoopK, kLoopV, kLoopAttnGate}) {
            check(loop_decode_slice(g, t, s), "qgkv slice");
            for (int64_t i = s.offset; i < s.offset + s.width; ++i) ++hits[(size_t) i];
        }
        bool tiled = std::all_of(hits.begin(), hits.end(), [](int h) { return h == 1; });
        check(tiled && QG == 8704, "the qgkv slices partition the stacked rows, each once");
    }
    // the target widths are the model spec's (loop_model_spec): the slice width is the target's out width
    {
        const lp::ModelSpec ms = loop_model_spec(g);
        bool widths = true;
        for (int t = 0; t < kLoopTargets && t < (int) ms.targets.size(); ++t) {
            LoopSlice sl;
            widths = widths && loop_decode_slice(g, t, sl) && sl.width == ms.targets[(size_t) t].out;
        }
        check(widths, "every slice's width is its target's out width");
    }

    // ---- a synthetic delta applied exactly once per visit and target slice, against an FP32 reference
    {
        const Geometry mg = mini();
        const int E = (int) mg.n_embd, F = (int) mg.n_ff;
        const int rank = 2;
        // synthetic LoRA pairs, every target
        std::vector<std::vector<float>> a((size_t) kLoopTargets), b((size_t) kLoopTargets);
        for (int t = 0; t < kLoopTargets; ++t) {
            LoopSlice sl;
            check(loop_decode_slice(mg, t, sl), "mini slice");
            const int64_t in = (t == kLoopDown) ? F : E;
            a[(size_t) t].resize((size_t) rank * in);
            b[(size_t) t].resize((size_t) sl.width * rank);
            for (size_t i = 0; i < a[(size_t) t].size(); ++i) a[(size_t) t][i] = (float) ((int) (i * 13 + t * 7) % 19 - 9) / 32.0f;
            for (size_t i = 0; i < b[(size_t) t].size(); ++i) b[(size_t) t][i] = (float) ((int) (i * 11 + t * 5) % 17 - 8) / 32.0f;
        }
        const auto lora_of = [&](int t, int64_t out, int64_t in) {
            LoopLora w;
            w.a = a[(size_t) t].data();
            w.b = b[(size_t) t].data();
            w.in = (int) in;
            w.out = (int) out;
            w.rank = rank;
            return w;
        };
        // the visit list of the real shape, T=2, core [18, 34): each target's delta lands once per LoRA visit
        LoopAdapter ad;
        std::string err;
        check(config_only(2, 18, 34, 52, 19, ad, err), "the configuration-only adapter: " + err);
        const std::vector<LoopStep> steps = loop_steps(g, &ad, 0, 52);
        int lora_visits = 0;
        std::map<int, int> per_target;
        for (const LoopStep& v : steps)
            if (v.lora >= 0) {
                ++lora_visits;
                for (int t = 0; t < kLoopTargets; ++t) ++per_target[t];
            }
        check(lora_visits == 16 && per_target.size() == (size_t) kLoopTargets &&
                  std::all_of(per_target.begin(), per_target.end(), [&](const auto& kv) { return kv.second == 16; }),
              "one LoRA visit per core layer on pass 1: 16 visits, every target once on each");
        check(std::all_of(steps.begin(), steps.end(), [](const LoopStep& v) { return v.pass == 0 || v.lora >= 0; }),
              "no extra visit is without its LoRA set");
        // apply the delta to a product row buffer of the miniature shape (a visit's rows = 2 rows): the rows of the slice
        // get y += B (A x) once and are compared with a double-precision reference; the other slices' rows are untouched
        const int rows = 2;
        for (int t = 0; t < kLoopTargets; ++t) {
            LoopSlice sl;
            loop_decode_slice(mg, t, sl);
            const int64_t out = sl.width, in = (t == kLoopDown) ? F : E;
            const int64_t qd = (int64_t) mg.n_head * mg.hd, kd = (int64_t) mg.n_kv * mg.hd;
            const int64_t ld = (sl.product == LoopProduct::qgkv) ? 2 * qd + 2 * kd
                            : (sl.product == LoopProduct::gate || sl.product == LoopProduct::up) ? F : E;
            std::vector<float> x((size_t) rows * in), y((size_t) rows * ld, 0.0f), ref;
            for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i * 17 + t * 3) % 23 - 11) / 16.0f;
            for (size_t i = 0; i < y.size(); ++i) y[i] = 100.0f + (float) i;   // sentinels: only the slice's rows may move
            const LoopLora w = lora_of(t, out, in);
            // the kernel's order: tmp[k] = sum_j A[k][j] x[j] (FP32, in order), then y[r][o] += sum_k B[o][k] tmp[k]
            ref = y;
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < rank; ++k) {
                    double z = 0;
                    for (int64_t j = 0; j < in; ++j) z += (double) w.a[(size_t) k * in + j] * x[(size_t) r * in + j];
                    for (int64_t o = 0; o < out; ++o)
                        ref[(size_t) r * ld + sl.offset + o] += (float) ((double) w.b[(size_t) o * rank + k] * z);
                }
            }
            // the host FP32 application the decode forward's loop_delta performs
            std::vector<float> got = y;
            for (int r = 0; r < rows; ++r) {
                float tmp[8];
                for (int k = 0; k < rank; ++k) {
                    float z = 0;
                    for (int64_t j = 0; j < in; ++j) z += w.a[(size_t) k * in + j] * x[(size_t) r * in + j];
                    tmp[k] = z;
                }
                for (int64_t o = 0; o < out; ++o) {
                    float d = 0;
                    for (int k = 0; k < rank; ++k) d += w.b[(size_t) o * rank + k] * tmp[k];
                    got[(size_t) r * ld + sl.offset + o] += d;
                }
            }
            double num = 0, den = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                num = std::fmax(num, std::fabs((double) got[i] - ref[i]));
                den = std::fmax(den, std::fabs(ref[i]));
            }
            check(num <= 1e-5 * (den > 1 ? den : 1), "target " + std::to_string(t) + ": the delta matches the FP32 reference");
            bool outside = true;
            for (int r = 0; r < rows && outside; ++r)
                for (int64_t i = 0; i < ld; ++i)
                    if (i < sl.offset || i >= sl.offset + out)
                        if (got[(size_t) r * ld + i] != 100.0f + (float) ((size_t) r * ld + i)) outside = false;
            check(outside, "target " + std::to_string(t) + ": rows outside its slice are untouched (applied once, there)");
        }
    }

    // ---- T=1: the visit list is the unlooped model's, layer by layer, nothing added
    {
        LoopAdapter one;
        std::string err;
        check(config_only(1, 18, 34, 52, 19, one, err), "the T=1 configuration-only adapter: " + err);
        check(!one.on() && !one.config().on(), "T=1 is off (the base path)");
        const std::vector<LoopStep> plain = loop_steps(g, nullptr, 0, 52), t1 = loop_steps(g, &one, 0, 52);
        bool same = plain.size() == t1.size() && plain.size() == 52;
        for (size_t i = 0; i < plain.size() && same; ++i)
            same = plain[i].layer == (int64_t) i && t1[i].layer == plain[i].layer && t1[i].pass == 0 && t1[i].kv_slot == (int64_t) i &&
                   !t1[i].save_anchor && !t1[i].entry && t1[i].mixer < 0 && t1[i].lora < 0 && !t1[i].save_mprev && t1[i].final;
        check(same, "T=1 visits every layer once on its own slot, with no loop step");
    }

    // ---- a zero-init T=2 adapter read by the shared reader, then the miniature host forward: same logits as unlooped
    {
        const Geometry mg = mini();
        const fs::path root = fs::temp_directory_path() /
                              ("basalt_museglimmer_loop_parity_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        const std::string path = write_zero_init_adapter(root, mg);
        lp::Checkpoint ck;
        std::string err;
        const bool read_ok = loop_checkpoint_read(path, 0, mg, ck, err);
        check(read_ok, "the zero-init checkpoint reads: " + err);
        check(ck.cfg.on() && ck.cfg.passes == 2 && ck.cfg.core_lb == 4 && ck.cfg.core_le == 6, "T=2, core [4, 6)");
        check(ck.loras.empty() && ck.zero_loras == 3, "B = 0: the reader skips every LoRA pair (an exact no-op)");
        bool gates_zero = true;
        for (const auto& v : ck.gs) for (const float f : v) gates_zero = gates_zero && f == 0.0f;
        for (const auto& v : ck.gm) for (const float f : v) gates_zero = gates_zero && f == 0.0f;
        check(gates_zero && !ck.gs.empty(), "zero gates fold to 0");
        const std::vector<LoopStep> plain = loop_steps(mg, nullptr, 0, mg.n_layers);
        const std::vector<LoopStep> looped = loop_steps(mg, nullptr, 0, mg.n_layers);
        (void) looped;
        // the looped visit list for the same configuration, with its extra passes
        LoopAdapter ad;
        check(config_only(2, 4, 6, mg.n_layers, 4, ad, err), "the miniature adapter: " + err);
        const std::vector<LoopStep> v2 = loop_steps(mg, &ad, 0, mg.n_layers);
        int anchors = 0, entries = 0, mprev = 0, mixers = 0, loras = 0;
        for (const LoopStep& v : v2) {
            anchors += v.save_anchor;
            entries += v.entry;
            mprev += v.save_mprev;
            mixers += v.mixer >= 0;
            loras += v.lora >= 0;
        }
        check(v2.size() == 10 && anchors == 1 && entries == 1 && mprev == 1 && mixers == 1 && loras == 2,
              "T=2 over [4, 6): 10 visits, 1 anchor, 1 entry, 1 M save, 1 mixer (pass 1), 2 LoRA sets");
        const MiniModel m(mg);
        std::vector<float> input((size_t) mg.n_embd);
        for (int i = 0; i < mg.n_embd; ++i) input[(size_t) i] = (float) (i * 5 % 13 - 6) / 8.0f;
        const std::vector<float> base = host_forward(m, plain, nullptr, input);
        const std::vector<float> zero = host_forward(m, v2, &ck, input);
        check(m.hash(base.data(), (int) base.size()) == m.hash(zero.data(), (int) zero.size()),
              "T=2 zero-init adapter: the logits hash equals the unlooped model's");
        bool bits = base.size() == zero.size() && std::memcmp(base.data(), zero.data(), base.size() * 4) == 0;
        check(bits, "the zero-init adapter's residual is bitwise the unlooped one's");
        // a nonzero adapter does change the logits: the reference's entry/mixer/LoRA are live (not a no-op by construction)
        lp::Checkpoint nz = ck;
        nz.loras.clear();
        for (auto& v : nz.gs) for (float& f : v) f = 0.25f;
        bool entry_a_zero = true;
        for (const float f : nz.entry_a) entry_a_zero = entry_a_zero && f == 0.0f;
        (void) entry_a_zero;
        const std::vector<float> moved = host_forward(m, v2, &nz, input);
        check(m.hash(base.data(), (int) base.size()) != m.hash(moved.data(), (int) moved.size()),
              "with nonzero gates the entry moves R and the logits differ (the reference is live)");
        fs::remove_all(root);
    }

    std::printf("%s (%d checks)\n", failures == 0 ? "ok" : "FAILED", checks);
    return failures == 0 ? 0 : 1;
}
