// The looped adapter's checkpoint reader (basalt/model/loop/checkpoint.hpp) on small synthetic checkpoints: F32, BF16 and
// F16 tensors, one file or a directory bundle, the pass folds, the identity, and the refusals.  Host only.
#include "basalt/model/loop/checkpoint.hpp"

#include <chrono>
#include <cmath>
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

constexpr int64_t kLayers = 6, kEmbd = 4, kHc = 2, kHcd = kEmbd * kHc, kSlots = 3, kRank = 2, kLoraRank = 2;
constexpr double kAlpha = 4.0;

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> v;
};
using Tensors = std::map<std::string, Tensor>;

// multiples of 1/16 in [-0.5, 0.5]: exact in BF16 and F16, so every dtype reads the same floats
Tensor make(std::vector<int64_t> shape, int seed, float offset = 0.0f) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    Tensor t{std::move(shape), {}};
    for (int64_t i = 0; i < n; ++i) t.v.push_back(offset + (float) ((seed * 131 + i * 37) % 17 - 8) / 16.0f);
    return t;
}

lp::ModelSpec spec() {
    lp::ModelSpec s;
    s.n_layers = kLayers;
    s.n_embd = kEmbd;
    s.hc = kHc;
    s.min_core_lb = 1;
    s.max_core_le = kLayers - 1;
    s.targets = {{"mlp.gate", kEmbd, 3}, {"self_attn.q_proj", kEmbd, 5}};
    s.target_at = [](int64_t layer, int target) { return target == 0 || layer % 2 == 1; };
    return s;
}

// core [2, 4), coda 1 (layer 4), a mixer on layer 3; q_proj on layers 3 and 5 only
Tensors tensors() {
    Tensors t;
    const std::string w = "workspace_entry.";
    t[w + "norm_s.weight"] = make({kHcd}, 1, 1.0f);
    t[w + "norm_a.weight"] = make({kHcd}, 2, 1.0f);
    t[w + "entry_a"] = make({kRank, 2 * kHcd}, 3);
    t[w + "entry_b"] = make({kHcd, kRank}, 4);
    t[w + "g_state_base"] = make({kHcd}, 5);
    t[w + "g_mix_base"] = make({kHcd}, 6);
    t[w + "g_state_pass"] = make({kSlots, kHcd}, 7);
    t[w + "g_state_rem"] = make({kSlots, kHcd}, 8);
    t[w + "g_mix_pass"] = make({kSlots, kHcd}, 9);
    t[w + "g_mix_rem"] = make({kSlots, kHcd}, 10);
    const std::string m = "core_steps.1.mixer.";
    t[m + "norm.weight"] = make({kHcd}, 11, 1.0f);
    t[m + "mix_a"] = make({kRank, kHcd}, 12);
    t[m + "mix_b"] = make({kHcd, kRank}, 13);
    t[m + "gamma"] = make({kHcd}, 14);
    t[m + "delta_kappa"] = make({kHcd}, 15);
    t[m + "gamma_pass"] = make({kSlots, kHcd}, 16);
    t[m + "gamma_rem"] = make({kSlots, kHcd}, 17);
    t[m + "dkappa_pass"] = make({kSlots, kHcd}, 18);
    t[m + "dkappa_rem"] = make({kSlots, kHcd}, 19);
    const auto lora = [&](const std::string& p, int64_t out, bool core, int seed) {
        t[p + "lora_a"] = make({kLoraRank, kEmbd}, seed);
        t[p + "lora_b"] = Tensor{{out, kLoraRank}, std::vector<float>((size_t) (out * kLoraRank), 0.0f)};
        if (core) {
            t[p + "pass_delta"] = make({kSlots, kLoraRank}, seed + 1);
            t[p + "rem_delta"] = make({kSlots, kLoraRank}, seed + 2);
        }
    };
    lora("core_steps.0.layer.mlp.gate.", 3, true, 20);
    lora("core_steps.1.layer.mlp.gate.", 3, true, 23);
    lora("core_steps.1.layer.self_attn.q_proj.", 5, true, 26);
    lora("coda.0.mlp.gate.", 3, false, 29);
    return t;
}

std::string metadata(int version = 3, int hidden = (int) kEmbd) {
    return "{\"version\":" + std::to_string(version) + ",\"T_max\":3,\"loop_config\":{\"mode\":\"gated_workspace\","
           "\"core_start\":2,\"core_end\":4,\"num_passes\":3,\"max_passes\":4,\"max_trained_passes\":3,\"hc_count\":2,"
           "\"hidden_size\":" + std::to_string(hidden) + ",\"entry_rank\":2,\"mixer_rank\":2,\"lora_alpha\":4,"
           "\"coda_lora_layers\":1,\"per_pass_conditioning\":true,\"delta_rms_match\":true,\"loop_cd_omega\":0,"
           "\"loop_cd_ref\":\"first\",\"loop_cd_rms_match\":true,\"loop_cd_rms_mode\":\"per_stream\","
           "\"s_hat_mode\":\"rms_match\",\"mixer_source\":\"core_exit\",\"mixer_layers\":[3]}}";
}

uint16_t to_half(float f) {
    if (f == 0.0f) return std::signbit(f) ? 0x8000 : 0;
    int e = 0;
    const float m = std::frexp(std::fabs(f), &e);   // |f| = m 2^e, m in [0.5, 1)
    const uint16_t sign = std::signbit(f) ? 0x8000 : 0;
    return (uint16_t) (sign | (uint16_t) (e - 1 + 15) << 10 | (uint16_t) std::lround((m * 2 - 1) * 1024));
}

void write_safetensors(const std::string& path, const Tensors& ts, const std::string& dtype) {
    std::string header = "{";
    std::vector<char> data;
    for (const auto& [name, t] : ts) {
        const size_t begin = data.size();
        for (float f : t.v) {
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            if (dtype == "F32") data.insert(data.end(), (const char*) &f, (const char*) &f + 4);
            else {
                const uint16_t h = dtype == "BF16" ? (uint16_t) (bits >> 16) : to_half(f);
                data.insert(data.end(), (const char*) &h, (const char*) &h + 2);
            }
        }
        std::string shape;
        for (size_t i = 0; i < t.shape.size(); ++i) shape += (i ? "," : "") + std::to_string((long long) t.shape[i]);
        header += (header.size() > 1 ? "," : "") + std::string("\"") + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + shape +
                  "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = header.size();
    f.write((const char*) &n, 8);
    f.write(header.data(), (std::streamsize) n);
    f.write(data.data(), (std::streamsize) data.size());
}

void write_text(const std::string& path, const std::string& s) { std::ofstream(path) << s; }

struct Dir {
    fs::path root;
    Dir() {
        root = fs::temp_directory_path() /
               ("basalt_loop_ckpt_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::remove_all(root);
        fs::create_directories(root);
    }
    ~Dir() { fs::remove_all(root); }
    // one file and its json; returns the safetensors path
    std::string single(const std::string& name, const Tensors& ts, const std::string& dtype, const std::string& meta = metadata()) {
        const std::string p = (root / (name + ".safetensors")).string();
        write_safetensors(p, ts, dtype);
        write_text((root / (name + ".json")).string(), meta);
        return p;
    }
};

bool read(const std::string& path, int passes, lp::Checkpoint& ck, std::string& err, const lp::ModelSpec& s = spec()) {
    return lp::read_checkpoint(path, passes, s, ck, err);
}

/// The two folded checkpoints must be the same tables, not just the same size.
bool same_checkpoint(const lp::Checkpoint& a, const lp::Checkpoint& b) {
    if (a.schema != b.schema || a.entry_rank != b.entry_rank || a.mixer_rank != b.mixer_rank ||
        a.delta_rms_match != b.delta_rms_match || a.zero_loras != b.zero_loras)
        return false;
    const lp::Config& x = a.cfg;
    const lp::Config& y = b.cfg;
    if (x.passes != y.passes || x.max_trained != y.max_trained || x.n_layers != y.n_layers || x.core_lb != y.core_lb ||
        x.core_le != y.core_le || x.coda != y.coda || x.n_slots != y.n_slots || x.max_slot != y.max_slot ||
        x.mixer_layers != y.mixer_layers)
        return false;
    if (a.norm_s != b.norm_s || a.norm_a != b.norm_a || a.entry_a != b.entry_a || a.entry_b != b.entry_b) return false;
    if (a.gs != b.gs || a.gm != b.gm) return false;
    if (a.mixers.size() != b.mixers.size()) return false;
    for (size_t i = 0; i < a.mixers.size(); ++i) {
        const lp::HostMixer& m = a.mixers[i];
        const lp::HostMixer& n = b.mixers[i];
        if (m.core != n.core || m.norm != n.norm || m.a != n.a || m.b != n.b || m.g != n.g || m.dk != n.dk) return false;
    }
    if (a.loras.size() != b.loras.size()) return false;
    for (size_t i = 0; i < a.loras.size(); ++i) {
        const lp::HostLora& l = a.loras[i];
        const lp::HostLora& n = b.loras[i];
        if (l.set != n.set || l.target != n.target || l.rank != n.rank || l.a != n.a || l.b != n.b) return false;
    }
    return true;
}

/// The published Flash-Next loop_config's key set: the keys the reader now defaults are absent, there is no
/// top-level T_max, and loop_cd_ref is "prev".  The values are the synthetic checkpoint's (core [2,4), T=3,
/// S=3, ranks 2, alpha 4, coda 1, a mixer on core index 3), not the real model's; the key set is the point.
std::string published_meta(bool with_mixer_layers, const char* ref) {
    std::string s = "{\"version\":3,\"loop_config\":{\"mode\":\"gated_workspace\",\"core_start\":2,\"core_end\":4,"
        "\"num_passes\":3,\"max_passes\":4,\"entry_rank\":2,\"mixer_rank\":2,\"lora_alpha\":4,"
        "\"coda_lora_layers\":1,\"per_pass_conditioning\":true,\"loop_cd_omega\":0,"
        "\"loop_cd_ref\":";
    s += ref;
    s += ",\"loop_cd_rms_match\":true,\"t_max\":null";
    if (with_mixer_layers) s += ",\"mixer_layers\":[3]";
    s += "}}";
    return s;
}

/// Insert one loop_config key before the first one, for a present-but-wrong case.
std::string with_loop_key(const std::string& json, const std::string& key, const std::string& value) {
    const std::string needle = "\"loop_config\":{";
    const size_t p = json.find(needle);
    check(p != std::string::npos, "the fixture has a loop_config object");
    std::string out = json;
    if (p != std::string::npos) out.insert(p + needle.size(), key + ":" + value + ",");
    return out;
}

/// Insert one top-level key, where T_max lives.
std::string with_top_key(const std::string& json, const std::string& key, const std::string& value) {
    const std::string needle = "{\"version\":3,";
    const size_t p = json.find(needle);
    check(p != std::string::npos, "the fixture has a version");
    std::string out = json;
    if (p != std::string::npos) out.insert(p + needle.size(), key + ":" + value + ",");
    return out;
}

void refuses(const std::string& json, const std::string& needle, const std::string& what) {
    Dir d;
    lp::Checkpoint ck;
    std::string err;
    const std::string path = d.single("bad", tensors(), "F32", json);
    check(!read(path, 0, ck, err) && err.find(needle) != std::string::npos,
          what + " (err: " + err + ")");
}

void test_read_f32() {
    Dir d;
    const Tensors ts = tensors();
    const std::string path = d.single("f32", ts, "F32");
    lp::Checkpoint ck;
    std::string err;
    check(read(path, 0, ck, err), "F32 reads: " + err);
    const lp::Config& c = ck.cfg;
    check(c.passes == 3 && c.max_trained == 3 && c.core_lb == 2 && c.core_le == 4 && c.coda == 1, "config from loop_config");
    check(c.n_slots == 3 && c.max_slot == 1 && c.mixer_layers == std::vector<int64_t>{3}, "slots and mixer layers");
    check(ck.gs.size() == 2 && ck.gm.size() == 2 && ck.mixers.size() == 1 && ck.mixers[0].core == 1 && ck.mixers[0].g.size() == 2,
          "a gate per extra pass");
    const std::string w = "workspace_entry.";
    // pass 1 of 3: pass row slot(0), remaining row slot(1)
    const std::vector<float> gs1 = lp::fold_gate(ts.at(w + "g_state_base").v.data(), ts.at(w + "g_state_pass").v.data(),
                                                 ts.at(w + "g_state_rem").v.data() + kHcd, kHcd, true);
    check(ck.gs[0] == gs1, "the entry's pass-1 gate reads the pass and remaining rows");
    const std::vector<float> dk2 = lp::fold_gate(ts.at("core_steps.1.mixer.delta_kappa").v.data(),
                                                 ts.at("core_steps.1.mixer.dkappa_pass").v.data() + kHcd,
                                                 ts.at("core_steps.1.mixer.dkappa_rem").v.data(), kHcd, true);
    check(ck.mixers[0].dk[1] == dk2, "the mixer's pass-2 gate reads slot 1 and slot 0");
    check(ck.zero_loras == 4 && ck.loras.empty(), "zero LoRAs are validated and skipped");
    check(c.identity != 0, "an identity");

    lp::Checkpoint two;
    check(read(path, 2, two, err) && two.cfg.passes == 2 && two.gs.size() == 1, "--loop-passes 2");
    check(two.cfg.identity != c.identity, "the identity covers the pass count");
    lp::Checkpoint one;
    check(read(path, 1, one, err) && !one.cfg.on() && one.gs.empty(), "--loop-passes 1 is the base path");
    lp::Checkpoint four;
    check(!read(path, 4, four, err) && err.find("--loop-passes") != std::string::npos, "passes above the trained count are refused");
}

void test_dtypes_and_bundles() {
    Dir d;
    const Tensors ts = tensors();
    lp::Checkpoint f32, bf16, f16, dir;
    std::string err;
    check(read(d.single("f32", ts, "F32"), 0, f32, err), "F32: " + err);
    check(read(d.single("bf16", ts, "BF16"), 0, bf16, err), "BF16: " + err);
    check(read(d.single("f16", ts, "F16"), 0, f16, err), "F16: " + err);
    check(bf16.entry_a == f32.entry_a && bf16.gs == f32.gs && f16.entry_b == f32.entry_b && f16.mixers[0].g == f32.mixers[0].g,
          "BF16 and F16 read the same values");
    check(bf16.cfg.identity != f32.cfg.identity && f16.cfg.identity != f32.cfg.identity, "the identity covers the bytes");

    const fs::path b = d.root / "bundle";
    fs::create_directories(b);
    Tensors first, second;
    for (const auto& [name, t] : ts) (name.rfind("core_steps.", 0) == 0 ? second : first)[name] = t;
    write_safetensors((b / "a.safetensors").string(), first, "BF16");
    write_safetensors((b / "b.safetensors").string(), second, "F32");
    write_text((b / "adapter.json").string(), metadata());
    check(read(b.string(), 0, dir, err), "a directory bundle reads: " + err);
    check(dir.entry_a == f32.entry_a && dir.mixers.size() == 1 && dir.zero_loras == 4, "the bundle's tensors come from every file");

    write_text((b / "other.json").string(), metadata());
    lp::Checkpoint two_json;
    check(!read(b.string(), 0, two_json, err) && err.find("more than one .json") != std::string::npos, "two JSON files are refused");
}

void test_nonzero_lora() {
    Dir d;
    Tensors ts = tensors();
    const std::string p = "core_steps.0.layer.mlp.gate.";
    ts[p + "lora_b"] = make({3, kLoraRank}, 40);
    ts["coda.0.mlp.gate.lora_b"] = make({3, kLoraRank}, 41);
    const std::string path = d.single("nz", ts, "F32");
    lp::Checkpoint ck;
    std::string err;
    check(!read(path, 0, ck, err) && err.find(p + "lora_b") != std::string::npos, "a nonzero LoRA is refused without hooks");

    lp::ModelSpec s = spec();
    s.nonzero_lora = true;
    check(read(path, 0, ck, err, s), "a nonzero LoRA reads with hooks: " + err);
    const float* b = ts[p + "lora_b"].v.data();
    const float* pd = ts[p + "pass_delta"].v.data();
    const float* rd = ts[p + "rem_delta"].v.data();
    int seen = 0;
    for (const lp::HostLora& h : ck.loras) {
        if (h.target != 0) continue;
        if (h.set == 0) {   // pass 1: pass row 0, remaining row 1
            check(h.b == lp::fold_lora_b(b, 3, kLoraRank, pd, rd + kLoraRank, kAlpha), "pass 1's LoRA fold");
            ++seen;
        } else if (h.set == 2) {   // pass 2: pass row 1, remaining row 0
            check(h.b == lp::fold_lora_b(b, 3, kLoraRank, pd + kLoraRank, rd, kAlpha), "pass 2's LoRA fold, its own rows");
            ++seen;
        } else if (h.set == 4) {   // the coda after two extra passes of a two-layer core
            check(h.b == lp::fold_lora_b(ts["coda.0.mlp.gate.lora_b"].v.data(), 3, kLoraRank, nullptr, nullptr, kAlpha), "coda fold");
            ++seen;
        }
    }
    check(seen == 3 && ck.loras.size() == 3 && ck.zero_loras == 2, "one table per extra pass and one for the coda");

    // lora_alpha scales the nonzero LoRAs only: a zero-LoRA checkpoint (the published adaptive sidecar has
    // lora_rank 0 and lora_alpha 0) reads with hooks, a nonzero LoRA without a positive alpha is refused
    std::string a0 = metadata();
    a0.replace(a0.find("\"lora_alpha\":4"), 14, "\"lora_alpha\":0");
    err.clear();
    check(read(d.single("zero_a0", tensors(), "F32", a0), 0, ck, err, s) && ck.loras.empty(),
          "zero LoRAs read with hooks and lora_alpha 0: " + err);
    err.clear();
    check(!read(d.single("nz_a0", ts, "F32", a0), 0, ck, err, s) && err.find("lora_alpha must be positive") != std::string::npos,
          "a nonzero LoRA with lora_alpha 0 is refused (err: " + err + ")");
}

void test_refusals() {
    Dir d;
    lp::Checkpoint ck;
    std::string err;
    Tensors ts = tensors();
    ts["core_steps.0.layer.self_attn.q_proj.lora_a"] = make({kLoraRank, kEmbd}, 50);
    check(!read(d.single("where", ts, "F32"), 0, ck, err) && err.find("unexpected tensor") != std::string::npos,
          "a target on a layer without it is refused");
    ts = tensors();
    ts["workspace_entry.entry_bias"] = make({kHcd}, 51);
    check(!read(d.single("extra", ts, "F32"), 0, ck, err) && err.find("entry_bias") != std::string::npos, "an unknown tensor is refused");
    ts = tensors();
    ts["workspace_entry.g_mix_base"].v[3] = std::nanf("");
    check(!read(d.single("nan", ts, "F32"), 0, ck, err) && err.find("non-finite") != std::string::npos, "non-finite values are refused");
    check(!read(d.single("v4", tensors(), "F32", metadata(4)), 0, ck, err) && err.find("not supported") != std::string::npos,
          "an unknown schema version is refused");
    check(!read(d.single("hid", tensors(), "F32", metadata(3, 8)), 0, ck, err) && err.find("hidden_size") != std::string::npos,
          "a checkpoint for another width is refused");
    lp::ModelSpec s = spec();
    s.min_core_lb = 3;
    check(!read(d.single("lb", tensors(), "F32"), 0, ck, err, s) && err.find("must lie in") != std::string::npos,
          "a core before the model's earliest start is refused");
}

void test_published_shape() {
    Dir d;
    const Tensors ts = tensors();
    lp::Checkpoint explicit_ck, published_ck, published_mixed_ck, t_only, mt_only;
    std::string err;

    const std::string explicit_path = d.single("explicit", ts, "F32", metadata());
    const std::string published_path = d.single("published", ts, "F32", published_meta(false, "\"prev\""));
    const std::string published_mixed_path = d.single("published_mixed", ts, "F32", published_meta(true, "\"prev\""));

    check(read(explicit_path, 0, explicit_ck, err), "the explicit-keys json reads: " + err);
    check(read(published_path, 0, published_ck, err),
          "published json " + published_meta(false, "\"prev\"") + " reads: " + err);
    check(read(published_mixed_path, 0, published_mixed_ck, err),
          "published mixed json " + published_meta(true, "\"prev\"") + " reads: " + err);

    check(same_checkpoint(explicit_ck, published_ck), "omitted keys fold to the same tables as the explicit json");
    check(same_checkpoint(explicit_ck, published_mixed_ck), "a present mixer_layers list folds the same when the rest is omitted");

    check(published_ck.cfg.max_trained == 3, "max_trained_passes defaults to num_passes");
    check(published_ck.cfg.passes == 3, "num_passes is the effective pass count");
    check(published_ck.cfg.mixer_layers == std::vector<int64_t>{3}, "mixer_layers is derived from the tensors");
    check(published_ck.delta_rms_match, "delta_rms_match defaults to true");

    // one of the two counts present: the other defaults, and T_max must still agree
    check(read(d.single("t_only", ts, "F32", with_top_key(published_meta(false, "\"prev\""), "\"T_max\"", "3")), 0, t_only, err),
          "T_max alone is accepted with max_trained_passes defaulting: " + err);
    check(read(d.single("mt_only", ts, "F32", with_loop_key(published_meta(false, "\"prev\""), "\"max_trained_passes\"", "3")), 0, mt_only, err),
          "max_trained_passes alone is accepted with T_max defaulting: " + err);

    // The published file also carries the DFlash2 draft taps: nine tensors, three layers, shapes
    // [2560] / [64, 2560] / [2560, 64].  They must read and fold away without touching any table.
    Tensors bridges_ts = ts;
    bridges_ts["dflash_bridges.layer_3.norm.weight"] = Tensor{{kHcd}, std::vector<float>((size_t) kHcd, 0.5f)};
    bridges_ts["dflash_bridges.layer_3.proj_a"] = Tensor{{64, kHcd}, std::vector<float>((size_t) 64 * kHcd, 0.25f)};
    bridges_ts["dflash_bridges.layer_3.proj_b"] = Tensor{{kHcd, 64}, std::vector<float>((size_t) kHcd * 64, 0.0f)};
    lp::Checkpoint bridges;
    check(read(d.single("bridges", bridges_ts, "F32", published_meta(false, "\"prev\"")), 0, bridges, err),
          "dflash_bridges tensors are accepted: " + err);
    check(same_checkpoint(explicit_ck, bridges), "dflash_bridges tensors fold to the same tables as without them");
    Tensors bad_ts = ts;
    bad_ts["dflash_bridges2.layer_3.proj_a"] = Tensor{{64, kHcd}, std::vector<float>((size_t) 64 * kHcd, 0.25f)};
    lp::Checkpoint bad;
    check(!read(d.single("bad_prefix", bad_ts, "F32", published_meta(false, "\"prev\"")), 0, bad, err) &&
          err.find("dflash_bridges2") != std::string::npos,
          "a near-miss prefix is still refused by name: " + err);
}

void test_wrong_values_refused() {
    const std::string base = published_meta(false, "\"prev\"");

    refuses(with_loop_key(base, "\"hidden_size\"", "8"), "hidden_size",
            "a present hidden_size that mismatches the model is refused");
    refuses(with_loop_key(base, "\"hc_count\"", "3"), "hc_count",
            "a present hc_count that mismatches the model is refused");
    refuses(with_loop_key(base, "\"max_trained_passes\"", "5"), "T_max, num_passes and max_trained_passes",
            "a max_trained_passes above max_passes is refused");
    refuses(with_top_key(base, "\"T_max\"", "2"), "T_max, num_passes and max_trained_passes",
            "a T_max below max_trained_passes is refused");
    refuses(with_loop_key(base, "\"delta_rms_match\"", "false"), "delta_rms_match=false",
            "delta_rms_match=false is still refused");
    refuses(with_loop_key(base, "\"s_hat_mode\"", "\"per_token\""), "s_hat_mode",
            "a wrong s_hat_mode is refused");
    refuses(with_loop_key(base, "\"mixer_source\"", "\"core_entry\""), "mixer_source",
            "a wrong mixer_source is refused");
    refuses(with_loop_key(base, "\"loop_cd_rms_mode\"", "\"global\""), "loop_cd_rms_mode",
            "a wrong loop_cd_rms_mode is refused");
    refuses(with_loop_key(base, "\"mixer_layers\"", "[4]"), "mixer_layers",
            "a mixer layer outside the core is refused");
    refuses(published_meta(false, "\"last\""), "loop_cd_ref",
            "an unknown loop_cd_ref is refused by name");
}

void test_loop_cd_ref_decision() {
    Dir d;
    const Tensors ts = tensors();
    lp::Checkpoint first, prev, last;
    std::string err;

    const std::string first_path = d.single("first", ts, "F32", metadata());   // explicit, loop_cd_ref "first"
    const std::string prev_path = d.single("prev", ts, "F32", published_meta(false, "\"prev\""));
    const std::string last_path = d.single("last", ts, "F32", published_meta(false, "\"last\""));

    check(read(first_path, 0, first, err), "loop_cd_ref first reads: " + err);
    check(read(prev_path, 0, prev, err), "loop_cd_ref prev reads: " + err);
    check(same_checkpoint(first, prev), "loop_cd_ref prev folds to the same tables as first");
    check(!read(last_path, 0, last, err) && err.find("loop_cd_ref") != std::string::npos,
          "an unknown loop_cd_ref is refused naming the key: " + err);
}

}

int main() {
    test_read_f32();
    test_dtypes_and_bundles();
    test_nonzero_lora();
    test_refusals();
    test_published_shape();
    test_wrong_values_refused();
    test_loop_cd_ref_decision();
    std::printf("loop_checkpoint_test: CHECKS %d FAILED %d\n", checks, failures);
    if (failures) {
        std::printf("loop_checkpoint_test: FAIL\n");
        return 1;
    }
    std::printf("loop checkpoint: ok\n");
    std::printf("loop_checkpoint_test: PASS\n");
    return 0;
}
