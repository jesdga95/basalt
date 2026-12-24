// tests/models/museglimmer/loop_prompt_test.cpp - Muse Glimmer's prompt path against its decode path over the looped
// adapter's visit list (basalt/models/museglimmer/loop_hooks.hpp; design 6.2, checklist 5-6).  Host only
// (CUDA_VISIBLE_DEVICES=-1):
//   * the real shape's visit list at T=2 and T=3: pass 0 is the stock layer order on the base slots 0..51, the extra
//     passes revisit only the core on their own slots (the prompt path and the decode path run the same visit list);
//   * a miniature model with causal sliding-window attention, one KV cache per visit slot, the entry/mixer formulas
//     and the per-visit LoRA deltas: prefill-once (one chunk over all rows per visit) then T passes by decode == full
//     T-pass recompute via the prompt path within rounding, and a chunked prompt read == one chunk.
#include "basalt/models/museglimmer/loop_hooks.hpp"

#include "basalt/model/loop/checkpoint.hpp"
#include "basalt/model/loop/schedule.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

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
basalt::models::museglimmer::Geometry geometry() {
    basalt::models::museglimmer::Geometry g;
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

// A miniature model of the same shape: 8 layers, core [4, 6), one mixer on layer 4, 1 query head of 8, 1 KV head of
// 8, n_embd 8, n_ff 16, window 4 (layers 3 and 7 global).
basalt::models::museglimmer::Geometry mini() {
    basalt::models::museglimmer::Geometry g;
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

// A configuration-only adapter for `passes` passes over [lb, le): the host-side visit list, no device tables.
bool config_only(int passes, int64_t lb, int64_t le, int64_t n_layers, int64_t mixer_layer,
                 basalt::models::museglimmer::LoopAdapter& a, std::string& err) {
    basalt::model::loop::Checkpoint ck;
    basalt::model::loop::Config& c = ck.cfg;
    c.passes = passes;
    c.max_trained = passes;
    c.n_layers = n_layers;
    c.core_lb = lb;
    c.core_le = le;
    c.coda = 0;
    c.n_slots = 3;
    c.mixer_layers = {mixer_layer};
    return a.upload(ck, err);
}

std::vector<float> rnd(int n, int seed) {
    std::vector<float> v((size_t) n);
    uint32_t s = (uint32_t) seed * 2654435761u + 12345u;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[(size_t) i] = ((float) ((s >> 8) & 0xffff) / 65535.0f - 0.5f) * 0.8f;
    }
    return v;
}

using basalt::model::loop::Checkpoint;
using basalt::model::loop::HostLora;
using basalt::model::loop::HostMixer;
using basalt::models::museglimmer::Geometry;
using basalt::models::museglimmer::LoopStep;
using basalt::models::museglimmer::kLoopAttnGate;
using basalt::models::museglimmer::kLoopDown;
using basalt::models::museglimmer::kLoopGate;
using basalt::models::museglimmer::kLoopK;
using basalt::models::museglimmer::kLoopO;
using basalt::models::museglimmer::kLoopQ;
using basalt::models::museglimmer::kLoopTargets;
using basalt::models::museglimmer::kLoopUp;
using basalt::models::museglimmer::kLoopV;

// ---- a synthetic host checkpoint: entry rank 2, mixer rank 2 on core layer 0, a LoRA set for every extra visit set
// and every target (design 3, 4)
Checkpoint host_checkpoint(const Geometry& g, int T, int64_t lb, int64_t le) {
    Checkpoint ck;
    basalt::model::loop::Config& c = ck.cfg;
    c.passes = T;
    c.max_trained = T;
    c.n_layers = g.n_layers;
    c.core_lb = lb;
    c.core_le = le;
    c.coda = 0;
    c.n_slots = 3;
    c.mixer_layers = {lb};
    const int E = (int) g.n_embd, rank = 2, CL = (int) (le - lb);
    ck.entry_rank = rank;
    ck.mixer_rank = rank;
    ck.delta_rms_match = true;
    ck.gs.assign((size_t) (T - 1), std::vector<float>((size_t) E));
    ck.gm.assign((size_t) (T - 1), std::vector<float>((size_t) E));
    for (int p = 0; p < T - 1; ++p)
        for (int i = 0; i < E; ++i) {
            ck.gs[(size_t) p][(size_t) i] = 0.20f + 0.01f * p + 0.005f * i;
            ck.gm[(size_t) p][(size_t) i] = -0.15f + 0.01f * p - 0.004f * i;
        }
    ck.entry_a = rnd(rank * 2 * E, 7919 + T);
    ck.entry_b = rnd(E * rank, 7901 + T);
    HostMixer mx;
    mx.core = 0;
    mx.a = rnd(rank * E, 1234 + T);
    mx.b = rnd(E * rank, 4321 + T);
    mx.g.assign((size_t) (T - 1), std::vector<float>((size_t) E));
    mx.dk.assign((size_t) (T - 1), std::vector<float>((size_t) E));
    for (int p = 0; p < T - 1; ++p)
        for (int i = 0; i < E; ++i) {
            mx.g[(size_t) p][(size_t) i] = 0.10f + 0.003f * i + 0.01f * p;
            mx.dk[(size_t) p][(size_t) i] = -0.05f + 0.002f * i - 0.01f * p;
        }
    ck.mixers = {mx};
    for (int set = 0; set < (T - 1) * CL; ++set)
        for (int t = 0; t < kLoopTargets; ++t) {
            basalt::models::museglimmer::LoopSlice sl;
            if (!basalt::models::museglimmer::loop_decode_slice(g, t, sl)) continue;
            const int in = (t == kLoopDown) ? (int) g.n_ff : (int) g.n_embd;
            HostLora L;
            L.set = set;
            L.target = t;
            L.rank = rank;
            L.a = rnd(rank * in, 1000 * set + t * 31 + 17);
            L.b = rnd((int) sl.width * rank, 2000 * set + t * 37 + 29);
            ck.loras.push_back(std::move(L));
        }
    return ck;
}

const HostLora* lora_at(const std::vector<HostLora>& ls, int set, int target) {
    for (const HostLora& L : ls)
        if (L.set == set && L.target == target) return &L;
    return nullptr;
}

// the documented entry formula (kernels.hpp LoopEntry), FP32, hc = 1 (the norms unweighted)
void host_entry(const Checkpoint& ck, int pass, const float* anchor, const float* mprev, float* R, int E) {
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
        z[(size_t) i] = mprev[i] / rm;
        z[(size_t) E + i] = anchor[i] / ra;
    }
    std::vector<float> tmp((size_t) rank, 0.0f), out((size_t) E, 0.0f);
    for (int k = 0; k < rank; ++k)
        for (int j = 0; j < 2 * E; ++j) tmp[(size_t) k] += ck.entry_a[(size_t) k * 2 * E + j] * z[(size_t) j];
    for (int o = 0; o < E; ++o)
        for (int k = 0; k < rank; ++k) out[(size_t) o] += ck.entry_b[(size_t) o * rank + k] * tmp[(size_t) k];
    for (int i = 0; i < E; ++i) R[i] = anchor[i] + gs[i] * ((mprev[i] / rm * ra) - anchor[i]) + gm[i] * out[(size_t) i];
}

// the documented mixer formula (kernels.hpp LoopMixer), FP32, hc = 1 (the norm unweighted); `visit_mixer` is the
// visit's mixer index ((pass - 1) * CL + core index), its HostMixer stored by core index
void host_mixer(const Checkpoint& ck, int visit_mixer, int pass, const float* mprev, float* R, int E) {
    const int core = visit_mixer % (int) ck.cfg.core_len();
    const HostMixer* mh = nullptr;
    for (const HostMixer& hm : ck.mixers)
        if (hm.core == core) mh = &hm;
    if (mh == nullptr) return;
    const HostMixer& mx = *mh;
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

// ---- the miniature host model: the same per-row arithmetic for the prompt path (a visit's rows together) and the
// decode path (a token through the whole visit list)
struct Weights {
    std::vector<float> q, gate, k, v, o, fgate, fup, fdown, attn_norm, ffn_norm;
};

struct MiniModel {
    Geometry g;
    std::vector<Weights> w;
    explicit MiniModel(const Geometry& geo) : g(geo), w((size_t) geo.n_layers) {
        const int E = (int) g.n_embd, F = (int) g.n_ff, qd = (int) g.n_head * (int) g.hd, kd = (int) g.n_kv * (int) g.hd;
        for (int l = 0; l < g.n_layers; ++l) {
            Weights& x = w[(size_t) l];
            x.q = rnd(qd * E, l * 131 + 1);
            x.gate = rnd(qd * E, l * 131 + 2);
            x.k = rnd(kd * E, l * 131 + 3);
            x.v = rnd(kd * E, l * 131 + 4);
            x.o = rnd(E * qd, l * 131 + 5);
            x.fgate = rnd(F * E, l * 131 + 6);
            x.fup = rnd(F * E, l * 131 + 7);
            x.fdown = rnd(E * F, l * 131 + 8);
            x.attn_norm.resize((size_t) E);
            x.ffn_norm.resize((size_t) E);
            for (int i = 0; i < E; ++i) {
                x.attn_norm[(size_t) i] = 1.0f + 0.05f * (float) ((l + i) % 5 - 2);
                x.ffn_norm[(size_t) i] = 1.0f + 0.05f * (float) ((l + 2 * i) % 5 - 2);
            }
        }
    }
};

void proj(const std::vector<float>& W, int out, int in, const std::vector<float>& x, std::vector<float>& y) {
    y.assign((size_t) out, 0.0f);
    for (int o = 0; o < out; ++o) {
        float s = 0.0f;
        for (int i = 0; i < in; ++i) s += W[(size_t) o * in + i] * x[(size_t) i];
        y[(size_t) o] = s;
    }
}

void lora_add(const HostLora* L, const std::vector<float>& x, std::vector<float>& y) {
    if (L == nullptr) return;
    const int rank = L->rank, in = (int) x.size(), out = (int) y.size();
    std::vector<float> tmp((size_t) rank, 0.0f);
    for (int k = 0; k < rank; ++k)
        for (int i = 0; i < in; ++i) tmp[(size_t) k] += L->a[(size_t) k * in + i] * x[(size_t) i];
    for (int o = 0; o < out; ++o)
        for (int k = 0; k < rank; ++k) y[(size_t) o] += L->b[(size_t) o * rank + k] * tmp[(size_t) k];
}

std::vector<float> rmsnorm(const std::vector<float>& x, const std::vector<float>& w) {
    const int n = (int) x.size();
    double ss = 0;
    for (const float v : x) ss += (double) v * v;
    const float inv = 1.0f / std::sqrt((float) (ss / n) + 1e-6f);
    std::vector<float> y((size_t) n);
    for (int i = 0; i < n; ++i) y[(size_t) i] = x[(size_t) i] * inv * w[(size_t) i];
    return y;
}

// one KV cache per visit slot, holding keys and values by absolute position
struct Caches {
    int n_slots = 0, N = 0, kd = 0;
    std::vector<std::vector<float>> k, v;
    Caches(int slots, int n, int kv_dim)
        : n_slots(slots), N(n), kd(kv_dim),
          k((size_t) slots, std::vector<float>((size_t) n * (size_t) kv_dim)),
          v((size_t) slots, std::vector<float>((size_t) n * (size_t) kv_dim)) {}
};

// The slots a conversation store carries as cells (global) and in the ring checkpoint (window): the base layers, then
// the adapter's extra slots in the layout's order (pass, then core layer).
void store_slot_lists(const basalt::models::museglimmer::Geometry& g, const basalt::models::museglimmer::LoopAdapter* a,
                      std::vector<int>& globals, std::vector<int>& rings) {
    globals.clear();
    rings.clear();
    for (int l = 0; l < g.n_layers; ++l) (g.swa[(size_t) l] ? rings : globals).push_back(l);
    for (const int64_t s : basalt::models::museglimmer::loop_store_slots(g, a)) globals.push_back((int) s);
    if (a == nullptr) return;
    const basalt::model::loop::Config& c = a->config();
    for (int p = 1; p < c.passes; ++p)
        for (int64_t l = c.core_lb; l < c.core_le; ++l)
            if (g.swa[(size_t) l]) rings.push_back((int) basalt::models::museglimmer::loop_slot(g, c, l, p));
}

struct KvSnapshot {
    int pos = 0;
    std::vector<int> slots;
    std::vector<std::vector<float>> k, v;
};

void save_slots(const Caches& c, const std::vector<int>& slots, int pos, KvSnapshot& s) {
    s.pos = pos;
    s.slots = slots;
    s.k.resize(slots.size());
    s.v.resize(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        const size_t n = (size_t) pos * (size_t) c.kd;
        s.k[i].assign(c.k[(size_t) slots[i]].begin(), c.k[(size_t) slots[i]].begin() + (std::ptrdiff_t) n);
        s.v[i].assign(c.v[(size_t) slots[i]].begin(), c.v[(size_t) slots[i]].begin() + (std::ptrdiff_t) n);
    }
}

void restore_slots(Caches& c, const KvSnapshot& s) {
    for (size_t i = 0; i < s.slots.size(); ++i) {
        std::copy(s.k[i].begin(), s.k[i].end(), c.k[(size_t) s.slots[i]].begin());
        std::copy(s.v[i].begin(), s.v[i].end(), c.v[(size_t) s.slots[i]].begin());
    }
}

struct QKV {
    std::vector<float> q, gate, k, v;
};

QKV make_qkv(const MiniModel& m, int l, const LoopStep* step, const std::vector<HostLora>& loras,
             const std::vector<float>& xn) {
    const int E = (int) m.g.n_embd, qd = (int) m.g.n_head * (int) m.g.hd, kd = (int) m.g.n_kv * (int) m.g.hd;
    const Weights& w = m.w[(size_t) l];
    QKV r;
    proj(w.q, qd, E, xn, r.q);
    proj(w.gate, qd, E, xn, r.gate);
    proj(w.k, kd, E, xn, r.k);
    proj(w.v, kd, E, xn, r.v);
    if (step != nullptr && step->lora >= 0) {
        lora_add(lora_at(loras, step->lora, kLoopQ), xn, r.q);
        lora_add(lora_at(loras, step->lora, kLoopK), xn, r.k);
        lora_add(lora_at(loras, step->lora, kLoopV), xn, r.v);
        lora_add(lora_at(loras, step->lora, kLoopAttnGate), xn, r.gate);
    }
    return r;
}

void write_kv(Caches& c, int slot, int pos, const QKV& qkv) {
    for (int i = 0; i < c.kd; ++i) {
        c.k[(size_t) slot][(size_t) pos * c.kd + i] = qkv.k[(size_t) i];
        c.v[(size_t) slot][(size_t) pos * c.kd + i] = qkv.v[(size_t) i];
    }
}

void finish_row(const MiniModel& m, int l, const LoopStep* step, const std::vector<HostLora>& loras, const Caches& caches,
                int slot, int pos, const QKV& qkv, std::vector<float>& R) {
    const int E = (int) m.g.n_embd, F = (int) m.g.n_ff, qd = (int) m.g.n_head * (int) m.g.hd;
    const int hd = (int) m.g.hd, kd = (int) m.g.n_kv * (int) m.g.hd;
    const bool swa = m.g.swa[(size_t) l];
    const int lo = swa ? std::max(0, pos - (int) m.g.window + 1) : 0;
    std::vector<float> scores((size_t) (pos - lo + 1));
    float mx = -1e30f;
    for (int j = lo; j <= pos; ++j) {
        float d = 0.0f;
        const float* const kj = &caches.k[(size_t) slot][(size_t) j * kd];
        for (int i = 0; i < hd; ++i) d += qkv.q[(size_t) i] * kj[i];
        d /= std::sqrt((float) hd);
        scores[(size_t) (j - lo)] = d;
        mx = std::max(mx, d);
    }
    double sum = 0;
    for (float& s : scores) {
        s = std::exp(s - mx);
        sum += s;
    }
    std::vector<float> out((size_t) qd, 0.0f);
    for (int j = lo; j <= pos; ++j) {
        const float p = (float) (scores[(size_t) (j - lo)] / sum);
        const float* const vj = &caches.v[(size_t) slot][(size_t) j * kd];
        for (int i = 0; i < qd; ++i) out[(size_t) i] += p * vj[i];
    }
    for (int i = 0; i < qd; ++i) out[(size_t) i] *= 1.0f / (1.0f + std::exp(-qkv.gate[(size_t) i]));
    std::vector<float> y;
    proj(m.w[(size_t) l].o, E, qd, out, y);
    if (step != nullptr && step->lora >= 0) lora_add(lora_at(loras, step->lora, kLoopO), out, y);
    for (int i = 0; i < E; ++i) R[(size_t) i] += y[(size_t) i];
    const std::vector<float> xn2 = rmsnorm(R, m.w[(size_t) l].ffn_norm);
    std::vector<float> gg, uu;
    proj(m.w[(size_t) l].fgate, F, E, xn2, gg);
    proj(m.w[(size_t) l].fup, F, E, xn2, uu);
    if (step != nullptr && step->lora >= 0) {
        lora_add(lora_at(loras, step->lora, kLoopGate), xn2, gg);
        lora_add(lora_at(loras, step->lora, kLoopUp), xn2, uu);
    }
    std::vector<float> h((size_t) F);
    for (int i = 0; i < F; ++i) {
        const float s = gg[(size_t) i] / (1.0f + std::exp(-gg[(size_t) i]));
        h[(size_t) i] = s * uu[(size_t) i];
    }
    std::vector<float> d;
    proj(m.w[(size_t) l].fdown, E, F, h, d);
    if (step != nullptr && step->lora >= 0) lora_add(lora_at(loras, step->lora, kLoopDown), h, d);
    for (int i = 0; i < E; ++i) R[(size_t) i] += d[(size_t) i];
}

int slots_of(const std::vector<LoopStep>& steps) {
    int n = 0;
    for (const LoopStep& v : steps) n = std::max(n, (int) v.kv_slot + 1);
    return n;
}

// the prompt path over a chunk [p0, p1): each visit over all of the chunk's rows, the visit's own KV slot
void prompt_chunk(const MiniModel& m, const std::vector<LoopStep>& steps, const Checkpoint* ck,
                  const std::vector<HostLora>& loras, Caches& caches, std::vector<std::vector<float>>& res, int p0, int p1,
                  std::vector<std::vector<float>>& anchor, std::vector<std::vector<float>>& mprev) {
    const int E = (int) m.g.n_embd;
    for (const LoopStep& v : steps) {
        const int l = (int) v.layer;
        if (v.save_anchor)
            for (int r = p0; r < p1; ++r) anchor[(size_t) r] = res[(size_t) r];
        if (v.entry && ck != nullptr)
            for (int r = p0; r < p1; ++r)
                host_entry(*ck, v.pass, anchor[(size_t) r].data(), mprev[(size_t) r].data(), res[(size_t) r].data(), E);
        if (v.mixer >= 0 && ck != nullptr)
            for (int r = p0; r < p1; ++r) host_mixer(*ck, v.mixer, v.pass, mprev[(size_t) r].data(), res[(size_t) r].data(), E);
        // the chunk's rows: every row's projections and keys/values first (the prompt path's batched products), then
        // each row's attention against its own slot (causal, sliding window where the layer has one) and its MLP
        std::vector<QKV> qkv((size_t) (p1 - p0));
        for (int r = p0; r < p1; ++r) {
            const std::vector<float> xn = rmsnorm(res[(size_t) r], m.w[(size_t) l].attn_norm);
            qkv[(size_t) (r - p0)] = make_qkv(m, l, &v, loras, xn);
            write_kv(caches, (int) v.kv_slot, r, qkv[(size_t) (r - p0)]);
        }
        for (int r = p0; r < p1; ++r)
            finish_row(m, l, &v, loras, caches, (int) v.kv_slot, r, qkv[(size_t) (r - p0)], res[(size_t) r]);
        if (v.save_mprev)
            for (int r = p0; r < p1; ++r) mprev[(size_t) r] = res[(size_t) r];
    }
}

// the prompt path over the whole sequence, cut in chunks at `cuts` (design 6.2: prefill-once, then the extra passes on
// the same rows; chunk boundaries do not change a row's arithmetic)
std::vector<std::vector<float>> prompt_run(const MiniModel& m, const std::vector<LoopStep>& steps, const Checkpoint* ck,
                                           const std::vector<HostLora>& loras, const std::vector<std::vector<float>>& emb,
                                           const std::vector<int>& cuts) {
    const int N = (int) emb.size(), E = (int) m.g.n_embd;
    Caches caches(slots_of(steps), N, E);
    std::vector<std::vector<float>> res = emb, anchor((size_t) N), mprev((size_t) N);
    int p0 = 0;
    for (const int cut : cuts) {
        prompt_chunk(m, steps, ck, loras, caches, res, p0, cut, anchor, mprev);
        p0 = cut;
    }
    if (p0 < N) prompt_chunk(m, steps, ck, loras, caches, res, p0, N, anchor, mprev);
    return res;
}

// the decode path: every token of [from, to) through the whole visit list, each visit its own KV slot, into `caches`
std::vector<std::vector<float>> decode_into(const MiniModel& m, const std::vector<LoopStep>& steps, const Checkpoint* ck,
                                            const std::vector<HostLora>& loras, Caches& caches,
                                            const std::vector<std::vector<float>>& emb, int from, int to) {
    const int E = (int) m.g.n_embd;
    std::vector<std::vector<float>> out(emb.size());
    std::vector<float> anchor((size_t) E), mprev((size_t) E);
    for (int pos = from; pos < to; ++pos) {
        std::vector<float> R = emb[(size_t) pos];
        for (const LoopStep& v : steps) {
            const int l = (int) v.layer;
            if (v.save_anchor) anchor = R;
            if (v.entry && ck != nullptr) host_entry(*ck, v.pass, anchor.data(), mprev.data(), R.data(), E);
            if (v.mixer >= 0 && ck != nullptr) host_mixer(*ck, v.mixer, v.pass, mprev.data(), R.data(), E);
            const std::vector<float> xn = rmsnorm(R, m.w[(size_t) l].attn_norm);
            const QKV qkv = make_qkv(m, l, &v, loras, xn);
            write_kv(caches, (int) v.kv_slot, pos, qkv);
            finish_row(m, l, &v, loras, caches, (int) v.kv_slot, pos, qkv, R);
            if (v.save_mprev) mprev = R;
        }
        out[(size_t) pos] = R;
    }
    return out;
}

// the decode path: every token through the whole visit list, each visit its own KV slot
std::vector<std::vector<float>> decode_run(const MiniModel& m, const std::vector<LoopStep>& steps, const Checkpoint* ck,
                                           const std::vector<HostLora>& loras, const std::vector<std::vector<float>>& emb) {
    const int N = (int) emb.size(), E = (int) m.g.n_embd;
    Caches caches(slots_of(steps), N, E);
    return decode_into(m, steps, ck, loras, caches, emb, 0, N);
}

double max_diff(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < a[i].size(); ++j) d = std::max(d, (double) std::fabs((double) a[i][j] - (double) b[i][j]));
    return d;
}

}  // namespace

int main() {
    using namespace basalt::models::museglimmer;
    // ---- the real shape's visit list (design 6.2, checklist 5): the prompt path and the decode path run the same
    // visit list; pass 0 is the stock layer order on the base slots, the extra passes revisit only the core on their own
    {
        const Geometry g = geometry();
        for (const int T : {2, 3}) {
            const std::string at = " (T=" + std::to_string(T) + ")";
            LoopAdapter a;
            std::string err;
            check(config_only(T, 18, 34, 52, 19, a, err), "the configuration-only adapter" + at + ": " + err);
            const std::vector<LoopStep> steps = loop_steps(g, &a, 0, 52);
            check(steps.size() == (size_t) (52 + 16 * (T - 1)), "visits: 52 base and 16 per extra pass" + at);
            // pass 0: layers 0..33 (prelude + core) in order; then every extra pass of the core; then the coda 34..51
            bool prefill_once = steps.size() >= 52;
            for (int i = 0; i < 34 && prefill_once; ++i)
                prefill_once = steps[(size_t) i].layer == i && steps[(size_t) i].pass == 0 &&
                               steps[(size_t) i].kv_slot == i && steps[(size_t) i].lora < 0 &&
                               !steps[(size_t) i].entry && steps[(size_t) i].mixer < 0;
            const size_t coda0 = (size_t) (34 + 16 * (T - 1));
            for (int i = 0; i < 18 && prefill_once; ++i) {
                const LoopStep& v = steps[coda0 + (size_t) i];
                prefill_once = v.layer == 34 + i && v.pass == 0 && v.kv_slot == 34 + i && v.lora < 0 &&
                               !v.entry && v.mixer < 0;
            }
            check(prefill_once, "pass 0 visits every layer once, in order, on its base slot; the coda runs once at the end" + at);
            bool extra = steps.size() == (size_t) (52 + 16 * (T - 1));
            for (size_t i = 34; i < coda0 && extra; ++i) {
                const LoopStep& v = steps[i];
                const int p = (int) (i - 34) / 16 + 1;
                const int64_t l = 18 + (int64_t) ((i - 34) % 16);
                extra = v.pass == p && v.layer == l && v.kv_slot == 52 + (int64_t) (p - 1) * 16 + (l - 18) &&
                        v.kv_slot >= 52 && v.lora >= 0;
            }
            check(extra, "the extra passes revisit only the core, each visit on its own slot past the base 52" + at);
            // the decode path runs the same list; every extra slot is distinct from every base slot and from its peers
            std::vector<int> seen(steps.size());
            bool own = true;
            for (const LoopStep& v : steps) {
                if (v.kv_slot < 0 || v.kv_slot >= (int64_t) seen.size()) { own = false; continue; }
                own = own && seen[(size_t) v.kv_slot]++ == 0;
            }
            check(own, "every visit's slot is its own: the prompt and decode paths address the same caches" + at);
            check(loop_steps(g, &a, 0, 52).size() == steps.size(), "the prompt and decode visit lists agree" + at);
        }
    }

    // ---- the miniature model: prefill-once then the extra passes by decode == full T-pass recompute via the prompt
    // path (design 6.2, test plan 9); chunked prompt == one chunk
    {
        const Geometry mg = mini();
        const MiniModel m(mg);
        const int N = 6;   // longer than the window (4) so the sliding-window mask crosses chunk positions
        std::vector<std::vector<float>> emb((size_t) N, std::vector<float>((size_t) mg.n_embd));
        for (int r = 0; r < N; ++r)
            for (int i = 0; i < mg.n_embd; ++i) emb[(size_t) r][(size_t) i] = (float) ((r * 7 + i * 5) % 17 - 8) / 8.0f;
        for (const int T : {2, 3}) {
            const std::string at = " (T=" + std::to_string(T) + ")";
            const Checkpoint ck = host_checkpoint(mg, T, 4, 6);
            LoopAdapter a;
            std::string err;
            check(config_only(T, 4, 6, 8, 4, a, err), "the miniature adapter" + at + ": " + err);
            const std::vector<LoopStep> steps = loop_steps(mg, &a, 0, 8);
            check(steps.size() == (size_t) (8 + 2 * (T - 1)), "the miniature visit list" + at);
            int anchors = 0, entries = 0, mprev = 0, mixers = 0, loras = 0;
            for (const LoopStep& v : steps) {
                anchors += v.save_anchor;
                entries += v.entry;
                mprev += v.save_mprev;
                mixers += v.mixer >= 0;
                loras += v.lora >= 0;
            }
            check(anchors == 1 && entries == T - 1 && mprev == T - 1 && mixers == T - 1 && loras == 2 * (T - 1),
                  "anchor, entries, M saves, mixers and LoRA visits" + at);
            const std::vector<std::vector<float>> prompt =
                prompt_run(m, steps, &ck, ck.loras, emb, {N});
            const std::vector<std::vector<float>> decode = decode_run(m, steps, &ck, ck.loras, emb);
            const double d = max_diff(prompt, decode);
            check(d <= 1e-6, "prompt path == decode path within rounding" + at + " (" + std::to_string(d) + ")");
            // the loop is live: the T-pass result differs from pass 0 alone (no adapter)
            const std::vector<LoopStep> plain = loop_steps(mg, nullptr, 0, 8);
            check(max_diff(prompt, decode_run(m, plain, nullptr, {}, emb)) > 1e-4,
                  "the looped result differs from the unlooped one" + at);
            // a chunked prompt read (two chunks) gives the same rows as one chunk
            const std::vector<std::vector<float>> chunked = prompt_run(m, steps, &ck, ck.loras, emb, {3, N});
            const double dc = max_diff(prompt, chunked);
            check(dc <= 1e-6, "chunked prompt == one-chunk prompt within rounding" + at + " (" + std::to_string(dc) + ")");
        }
    }

    // ---- save/restore round-trip with loop state: a conversation's global cells and window rings saved at the cut K
    // and restored into a fresh session, then continued == the uninterrupted run.  Dropping the adapter's extra slots
    // changes the continuation, so the round-trip sees the loop state.
    {
        const Geometry mg = mini();
        const MiniModel m(mg);
        const int N = 6, K = 4;
        std::vector<std::vector<float>> emb((size_t) N, std::vector<float>((size_t) mg.n_embd));
        for (int r = 0; r < N; ++r)
            for (int i = 0; i < mg.n_embd; ++i) emb[(size_t) r][(size_t) i] = (float) ((r * 7 + i * 5) % 17 - 8) / 8.0f;
        const Checkpoint ck = host_checkpoint(mg, 2, 4, 6);
        LoopAdapter a;
        std::string err;
        check(config_only(2, 4, 6, 8, 4, a, err), "the miniature adapter (restore): " + err);
        const std::vector<LoopStep> steps = loop_steps(mg, &a, 0, 8);
        const int n_slots = slots_of(steps);
        std::vector<int> globals, rings;
        store_slot_lists(mg, &a, globals, rings);
        std::vector<int> seen((size_t) n_slots, 0);
        bool covers = (int) (globals.size() + rings.size()) == n_slots;
        for (const int s : globals) covers = covers && s >= 0 && s < n_slots && seen[(size_t) s]++ == 0;
        for (const int s : rings) covers = covers && s >= 0 && s < n_slots && seen[(size_t) s]++ == 0;
        check(covers, "the store and ring slot lists cover every slot once (base + loop extra)");
        bool has_extra = false;
        for (const int s : rings) has_extra = has_extra || s >= 8;
        check(globals.size() == 2 && rings.size() == 8 && has_extra,
              "the store is the base's 2 globals; the ring carries the base 6 + the adapter's 2 extra window slots");

        Caches full_caches(n_slots, N, (int) mg.n_embd);
        const std::vector<std::vector<float>> full = decode_into(m, steps, &ck, ck.loras, full_caches, emb, 0, N);

        Caches c1(n_slots, N, (int) mg.n_embd);
        decode_into(m, steps, &ck, ck.loras, c1, emb, 0, K);
        KvSnapshot cells, ring_snap;
        save_slots(c1, globals, K, cells);
        save_slots(c1, rings, K, ring_snap);
        Caches c2(n_slots, N, (int) mg.n_embd);
        restore_slots(c2, cells);
        restore_slots(c2, ring_snap);
        const std::vector<std::vector<float>> rest = decode_into(m, steps, &ck, ck.loras, c2, emb, K, N);
        double d = 0;
        for (int pos = K; pos < N; ++pos) d = std::max(d, max_diff({full[(size_t) pos]}, {rest[(size_t) pos]}));
        check(d == 0.0, "restored continuation == the uninterrupted run, bit for bit (" + std::to_string(d) + ")");

        // only the base slots restored: the extra pass reads zeroed slots and the continuation diverges
        std::vector<int> base_globals, base_rings;
        store_slot_lists(mg, nullptr, base_globals, base_rings);
        Caches c3(n_slots, N, (int) mg.n_embd);
        KvSnapshot cb, rb;
        save_slots(c1, base_globals, K, cb);
        save_slots(c1, base_rings, K, rb);
        restore_slots(c3, cb);
        restore_slots(c3, rb);
        const std::vector<std::vector<float>> partial = decode_into(m, steps, &ck, ck.loras, c3, emb, K, N);
        double dp = 0;
        for (int pos = K; pos < N; ++pos) dp = std::max(dp, max_diff({full[(size_t) pos]}, {partial[(size_t) pos]}));
        check(dp > 1e-4, "dropping the loop's extra slots changes the continuation (" + std::to_string(dp) + ")");
    }

    std::printf("%s (%d checks)\n", failures == 0 ? "ok" : "FAILED", checks);
    return failures == 0 ? 0 : 1;
}
