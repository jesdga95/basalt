// tests/models/museglimmer/loop_ckpt_test.cpp - Muse Glimmer's checkpoint wiring for the shared looped adapter
// (basalt/models/museglimmer/loop_hooks.hpp; design 1, 3, 6.3, 8 step 3): loop_checkpoint_read against the museglimmer
// ModelSpec, the per-pass gates the shared reader folds (workspace entry, mixer, LoRA B), the adapter hash + pass count
// in the identity words, loop_device over a split's stages, and the refusals a museglimmer checkpoint gets.  Host only:
// synthetic checkpoints of the model's shape, no pack and no device (CUDA_VISIBLE_DEVICES=-1).
#include "basalt/models/museglimmer/loop_hooks.hpp"

#include "basalt/model/loop/schedule.hpp"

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

namespace {

int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

using basalt::models::museglimmer::Geometry;

constexpr int64_t kLayers = 52, kEmbd = 6656, kQd = 4096, kKd = 256, kFf = 19968;
constexpr int64_t kSlots = 3;   // max_passes - 1
constexpr int64_t kCoreLb = 18, kCoreLe = 34, kCl = kCoreLe - kCoreLb;
constexpr double kAlpha = 2.0;

// Muse Glimmer 1.5 30B (design 2): 52 layers, globals at l % 4 == 3, 32 query heads, 2 KV heads of 128, window 2048.
Geometry geometry() {
    Geometry g;
    g.n_layers = (int) kLayers;
    g.n_embd = (int) kEmbd;
    g.n_ff = (int) kFf;
    g.n_head = 32;
    g.n_kv = 2;
    g.hd = 128;
    g.window = 2048;
    g.n_vocab = 202048;
    g.swa.assign((size_t) g.n_layers, true);
    for (int l = 0; l < g.n_layers; ++l) g.swa[(size_t) l] = l % 4 != 3;
    return g;
}

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> v;
};
using Tensors = std::map<std::string, Tensor>;

// multiples of 1/16 in [-0.5, 0.5]: exact in every dtype the reader takes
Tensor make(std::vector<int64_t> shape, int seed, float offset = 0.0f) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    Tensor t{std::move(shape), {}};
    t.v.reserve((size_t) n);
    for (int64_t i = 0; i < n; ++i) t.v.push_back(offset + (float) ((seed * 131 + i * 37) % 17 - 8) / 16.0f);
    return t;
}

// A museglimmer v3 gated_workspace checkpoint: core [18, 34), coda 0, a mixer on layer 20 (core index 2), q_proj and
// k_proj LoRAs on the first core visit.  `alpha` and the LoRA B values are parameters so the identity can be moved.
Tensors tensors(float lora_b_offset = 0.0f) {
    Tensors t;
    const std::string w = "workspace_entry.";
    t[w + "norm_s.weight"] = make({kEmbd}, 1, 1.0f);
    t[w + "norm_a.weight"] = make({kEmbd}, 2, 1.0f);
    t[w + "entry_a"] = make({1, 2 * kEmbd}, 3);
    t[w + "entry_b"] = make({kEmbd, 1}, 4);
    t[w + "g_state_base"] = make({kEmbd}, 5);
    t[w + "g_mix_base"] = make({kEmbd}, 6);
    t[w + "g_state_pass"] = make({kSlots, kEmbd}, 7);
    t[w + "g_state_rem"] = make({kSlots, kEmbd}, 8);
    t[w + "g_mix_pass"] = make({kSlots, kEmbd}, 9);
    t[w + "g_mix_rem"] = make({kSlots, kEmbd}, 10);
    const std::string m = "core_steps.2.mixer.";   // layer 20 = core_lb + 2
    t[m + "norm.weight"] = make({kEmbd}, 11, 1.0f);
    t[m + "mix_a"] = make({1, kEmbd}, 12);
    t[m + "mix_b"] = make({kEmbd, 1}, 13);
    t[m + "gamma"] = make({kEmbd}, 14);
    t[m + "delta_kappa"] = make({kEmbd}, 15);
    t[m + "gamma_pass"] = make({kSlots, kEmbd}, 16);
    t[m + "gamma_rem"] = make({kSlots, kEmbd}, 17);
    t[m + "dkappa_pass"] = make({kSlots, kEmbd}, 18);
    t[m + "dkappa_rem"] = make({kSlots, kEmbd}, 19);
    const auto lora = [&](const std::string& p, int64_t out, int seed) {
        t[p + "lora_a"] = make({1, kEmbd}, seed);
        t[p + "lora_b"] = make({out, 1}, seed + 1, lora_b_offset);
        t[p + "pass_delta"] = make({kSlots, 1}, seed + 2);
        t[p + "rem_delta"] = make({kSlots, 1}, seed + 3);
    };
    lora("core_steps.0.layer.self_attn.q_proj.", kQd, 20);
    lora("core_steps.0.layer.self_attn.k_proj.", kKd, 26);
    return t;
}

std::string metadata(int core_start = (int) kCoreLb, int core_end = (int) kCoreLe, int hidden = (int) kEmbd,
                     int lora_alpha = (int) kAlpha, const std::string& mixer_layers = "[20]") {
    return "{\"version\":3,\"T_max\":3,\"loop_config\":{\"mode\":\"gated_workspace\","
           "\"core_start\":" + std::to_string(core_start) + ",\"core_end\":" + std::to_string(core_end) +
           ",\"num_passes\":2,\"max_passes\":4,\"max_trained_passes\":3,\"hc_count\":1,"
           "\"hidden_size\":" + std::to_string(hidden) + ",\"entry_rank\":1,\"mixer_rank\":1,"
           "\"lora_alpha\":" + std::to_string(lora_alpha) + ",\"coda_lora_layers\":0,\"per_pass_conditioning\":true,"
           "\"delta_rms_match\":true,\"loop_cd_omega\":0,\"loop_cd_ref\":\"first\",\"loop_cd_rms_match\":true,"
           "\"loop_cd_rms_mode\":\"per_stream\",\"s_hat_mode\":\"rms_match\",\"mixer_source\":\"core_exit\","
           "\"mixer_layers\":" + mixer_layers + "}}";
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

struct Dir {
    fs::path root;
    Dir() {
        root = fs::temp_directory_path() /
               ("basalt_museglimmer_loop_ckpt_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::remove_all(root);
        fs::create_directories(root);
    }
    ~Dir() { fs::remove_all(root); }
    std::string single(const std::string& name, const Tensors& ts, const std::string& meta) const {
        const std::string p = (root / (name + ".safetensors")).string();
        write_safetensors(p, ts);
        std::ofstream((root / (name + ".json")).string()) << meta;
        return p;
    }
};

// A row of a [rows, width] tensor.
const float* row(const Tensors& ts, const std::string& name, int idx) {
    const Tensor& t = ts.at(name);
    return t.v.data() + (size_t) idx * (size_t) t.shape[1];
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs(a[i] - b[i]) <= 1e-6f * (1.0f + std::fabs(b[i])))) return false;
    return true;
}

}  // namespace

int main() {
    using namespace basalt;
    using namespace basalt::models::museglimmer;
    const Geometry g = geometry();
    Dir dir;
    const Tensors ts = tensors();
    const std::string path = dir.single("adapter", ts, metadata());

    // ---- the reader against the museglimmer ModelSpec: core, passes, mixers, targets
    lp::Checkpoint ck2, ck3;
    std::string err;
    check(loop_checkpoint_read(path, 0, g, ck2, err), "the museglimmer checkpoint reads: " + err);
    check(ck2.cfg.passes == 2 && ck2.cfg.max_trained == 3 && ck2.cfg.n_layers == kLayers, "num_passes 2, trained for 3, 52 layers");
    check(ck2.cfg.core_lb == kCoreLb && ck2.cfg.core_le == kCoreLe && ck2.cfg.coda == 0, "core [18, 34), no coda");
    check(ck2.cfg.mixer_layers.size() == 1 && ck2.cfg.mixer_layers[0] == 20, "a mixer on core layer 20");
    check(ck2.zero_loras == 0 && !ck2.loras.empty(), "the nonzero LoRAs are taken (spec.nonzero_lora)");
    check(ck2.summary().find("T=2") != std::string::npos && ck2.summary().find("core [18,34)") != std::string::npos,
          "the summary names T and the core: " + ck2.summary());
    check(loop_checkpoint_read(path, 3, g, ck3, err), "three passes: " + err);
    check(ck3.cfg.passes == 3 && ck3.cfg.max_trained == 3, "T=3 of the 3 trained passes");

    // ---- folded gates come from the shared reader: slot(pass - 1) of *_pass and slot(T - 1 - pass) of *_rem
    for (int T : {2, 3}) {
        const lp::Checkpoint& ck = T == 2 ? ck2 : ck3;
        const std::string at = " (T=" + std::to_string(T) + ")";
        check((int) ck.gs.size() == T - 1 && (int) ck.gm.size() == T - 1, "one folded entry gate per extra pass" + at);
        for (int pass = 1; pass < T; ++pass) {
            const int pi = pass - 1, ri = T - 1 - pass;
            const std::vector<float> gs = lp::fold_gate(ts.at("workspace_entry.g_state_base").v.data(),
                                                        row(ts, "workspace_entry.g_state_pass", pi),
                                                        row(ts, "workspace_entry.g_state_rem", ri), kEmbd, true);
            const std::vector<float> gm = lp::fold_gate(ts.at("workspace_entry.g_mix_base").v.data(),
                                                        row(ts, "workspace_entry.g_mix_pass", pi),
                                                        row(ts, "workspace_entry.g_mix_rem", ri), kEmbd, true);
            check(same(ck.gs[(size_t) pi], gs), "entry state gate pass " + std::to_string(pass) + " is the reader's fold" + at);
            check(same(ck.gm[(size_t) pi], gm), "entry mixer gate pass " + std::to_string(pass) + " is the reader's fold" + at);
        }
        check(ck.mixers.size() == 1 && ck.mixers[0].core == 2, "the mixer is core index 2" + at);
        const lp::HostMixer& mx = ck.mixers[0];
        check((int) mx.g.size() == T - 1 && (int) mx.dk.size() == T - 1, "the mixer's folded gates, one per extra pass" + at);
        for (int pass = 1; pass < T; ++pass) {
            const int pi = pass - 1, ri = T - 1 - pass;
            const std::vector<float> mg = lp::fold_gate(ts.at("core_steps.2.mixer.gamma").v.data(),
                                                        row(ts, "core_steps.2.mixer.gamma_pass", pi),
                                                        row(ts, "core_steps.2.mixer.gamma_rem", ri), kEmbd, true);
            const std::vector<float> md = lp::fold_gate(ts.at("core_steps.2.mixer.delta_kappa").v.data(),
                                                        row(ts, "core_steps.2.mixer.dkappa_pass", pi),
                                                        row(ts, "core_steps.2.mixer.dkappa_rem", ri), kEmbd, true);
            check(same(mx.g[(size_t) pi], mg), "mixer gamma gate pass " + std::to_string(pass) + " is the reader's fold" + at);
            check(same(mx.dk[(size_t) pi], md), "mixer dkappa gate pass " + std::to_string(pass) + " is the reader's fold" + at);
        }
        // the folded LoRA B: B (1 + pass_delta + rem_delta) alpha / rank, per extra pass, at set (s * CL + visit)
        int seen = 0;
        for (const lp::HostLora& h : ck.loras) {
            const bool q = h.target == (int) kLoopQ;
            if (!q && h.target != (int) kLoopK) continue;
            const std::string p = q ? "core_steps.0.layer.self_attn.q_proj." : "core_steps.0.layer.self_attn.k_proj.";
            const int64_t out = q ? kQd : kKd;
            const int s = (int) (h.set / kCl);
            const int pass = s + 1, pi = pass - 1, ri = T - 1 - pass;
            const std::vector<float> b = lp::fold_lora_b(row(ts, p + "lora_b", 0), (int) out, 1, row(ts, p + "pass_delta", pi),
                                                         row(ts, p + "rem_delta", ri), kAlpha);
            const std::vector<float> a_in = ts.at(p + "lora_a").v;
            check(h.set == s * kCl && h.rank == 1 && h.a == a_in && same(h.b, b),
                  std::string(q ? "q_proj" : "k_proj") + " LoRA set " + std::to_string(h.set) + " is the reader's fold" + at);
            ++seen;
        }
        check(seen == 2 * (T - 1), "two LoRA targets, one set per extra pass" + at);
    }

    // ---- the identity: the adapter's content hash and its pass count, so the disk cache's words move with both
    check(ck2.cfg.identity != 0 && ck3.cfg.identity != 0, "both identities are set");
    check(ck2.cfg.identity != ck3.cfg.identity, "the identity includes T (2 vs 3 differ)");
    lp::Checkpoint again;
    check(loop_checkpoint_read(path, 3, g, again, err) && again.cfg.identity == ck3.cfg.identity,
          "the same file and passes give the same identity");
    const std::string moved = dir.single("moved", tensors(0.25f), metadata());
    lp::Checkpoint ck_moved;
    check(loop_checkpoint_read(moved, 3, g, ck_moved, err), "the moved LoRA B reads: " + err);
    check(ck_moved.cfg.identity != ck3.cfg.identity, "the identity includes the adapter's content (changing a LoRA B moves it)");
    check(loop_identity_words(ck2.cfg) == "loop " + std::to_string(ck2.cfg.identity), "the disk words name the identity");
    check(loop_identity_words(ck2.cfg) != loop_identity_words(ck3.cfg), "the disk words move with T");
    check(loop_identity_words(nullptr).empty() && loop_identity_words(lp::Config{}).empty(), "no adapter, no disk words");

    // ---- one pass is the base path: no identity, an adapter that is off
    lp::Checkpoint ck1;
    check(loop_checkpoint_read(path, 1, g, ck1, err), "one pass reads: " + err);
    check(!ck1.cfg.on() && loop_identity_words(ck1.cfg).empty(), "one pass: off, no disk words");

    // ---- the upload arena: a configuration-only checkpoint (no tables) uploads without a device
    {
        LoopAdapter a;
        std::string summary, ue;
        check(loop_adapter_upload(ck1, a, summary, ue) && !a.on() && a.bytes() == 0 && summary.find("T=1") != std::string::npos,
              "T=1 uploads as the off adapter: " + summary);
        lp::Checkpoint cfg_only;
        cfg_only.cfg.passes = 2;
        cfg_only.cfg.max_trained = 2;
        cfg_only.cfg.n_layers = kLayers;
        cfg_only.cfg.core_lb = kCoreLb;
        cfg_only.cfg.core_le = kCoreLe;
        cfg_only.cfg.identity = 1234567;
        cfg_only.gs.assign(1, {});
        cfg_only.gm.assign(1, {});
        LoopAdapter b;
        check(loop_adapter_upload(cfg_only, b, summary, ue) && b.on() && b.config().identity == 1234567,
              "a two-pass adapter over the arena is on: " + summary);
        check(summary.find("MiB") != std::string::npos, "the summary carries its MiB: " + summary);
        check(loop_identity_words(&b) == "loop 1234567", "the adapter's disk words are its identity: " + loop_identity_words(&b));
    }

    // ---- loop_device over a split's stages: the card of the stage that holds the whole core, -1 otherwise
    check(loop_device(ck2.cfg, {0}, {0}, kLayers) == -1, "one card runs on the current card");
    check(loop_device(ck2.cfg, {0, 18}, {0, 1}, kLayers) == 1, "a cut at the core's start puts the adapter on the second card");
    check(loop_device(ck2.cfg, {0, 18, 40}, {0, 1, 2}, kLayers) == 1, "the stage [18, 40) holding the core is card 1");
    check(loop_device(ck2.cfg, {0, 26}, {0, 1}, kLayers) == -1, "a cut inside the core holds it on no stage");

    // ---- refusals against the museglimmer spec
    const auto refuses = [&](const std::string& what, const std::string& meta, int passes, const char* text) {
        const std::string p = dir.single("bad", ts, meta);
        lp::Checkpoint ck;
        std::string e;
        const bool ok = loop_checkpoint_read(p, passes, g, ck, e);
        check(!ok && e.find(text) != std::string::npos, std::string("refused: ") + what + " (" + e + ")");
    };
    refuses("more passes than trained", metadata(), 4, "--loop-passes");
    refuses("a core starting before layer 4", metadata(2, 40), 0, "must lie in");
    refuses("a core ending past layer 48", metadata(18, 50), 0, "must lie in");
    refuses("a hidden size that is not the model's", metadata((int) kCoreLb, (int) kCoreLe, 4096), 0, "hidden_size");
    refuses("a mixer outside the core", metadata((int) kCoreLb, (int) kCoreLe, (int) kEmbd, (int) kAlpha, "[17]"), 0, "mixer_layers");

    std::printf("loop_ckpt_test: %d checks, %s\n", checks, failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
