// tests/artifact/glp_test.cpp - the GLP reader (basalt/artifact/glp.hpp) on synthetic files (no model, no GPU): a file
// as the spec writes it is taken with its alpha (0 and negative too), a plain control vector passes untouched, and
// every rule a reader must hold refuses the file: version (and glp keys without one, and keys of a later version),
// mode (and absent mode = add), hook point, rank, alpha, layer 0, names (and their aliases), widths, unit length,
// layer ids and the content hash.  Real GLP files given on the command line (`glp_test FILE.gguf...`; cmake
// -DBASALT_GLP_FILES="a.gguf;b.gguf") must be taken in project mode with their content hash present and verified.
#include "basalt/artifact/glp.hpp"
#include "cvec_files.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <vector>

using namespace cvec_files;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// a file as the spec writes it: three layers, width 16, alpha 0.5
struct Spec {
    std::vector<Dir> dirs{{"direction.1", unit(16, 1)}, {"direction.2", unit(16, 2)}, {"direction.3", unit(16, 3)}};
    std::vector<Kv> kvs() const { return glp_keys(dirs, 0.5f); }
};

bool read(const std::vector<Kv>& kvs, const std::vector<Dir>& dirs, const std::string& mode, basalt::GlpInfo& info, std::string& err) {
    const auto p = write_gguf(kvs, dirs);
    bool ok = false;
    {
        basalt::GgufFile f(p.string());
        ok = basalt::glp_check(f, mode, info, err);
    }
    std::filesystem::remove(p);
    return ok;
}

void set(std::vector<Kv>& kvs, const std::string& key, const Kv& v) {
    for (Kv& k : kvs) if (k.key == key) { k = v; k.key = key; return; }
    Kv k = v;
    k.key = key;
    kvs.push_back(k);
}
void drop(std::vector<Kv>& kvs, const std::string& key) {
    for (size_t i = 0; i < kvs.size(); ++i) if (kvs[i].key == key) { kvs.erase(kvs.begin() + (long) i); return; }
}

// the spec's file with `edit` applied to its keys and tensors: refused, and the error says so
void refused(const char* what, const std::function<void(std::vector<Kv>&, std::vector<Dir>&)>& edit, const char* says,
             const std::string& mode = "project") {
    Spec s;
    auto kvs = s.kvs();
    auto dirs = s.dirs;
    edit(kvs, dirs);
    basalt::GlpInfo info;
    std::string err;
    const bool ok = read(kvs, dirs, mode, info, err);
    check(!ok && err.find(says) != std::string::npos, what);
    if (ok || err.find(says) == std::string::npos) std::printf("    error was: %s\n", err.c_str());
}
// the spec's file with `edit` applied: taken, with `alpha`
void taken(const char* what, const std::function<void(std::vector<Kv>&, std::vector<Dir>&)>& edit, double alpha) {
    Spec s;
    auto kvs = s.kvs();
    auto dirs = s.dirs;
    edit(kvs, dirs);
    basalt::GlpInfo info;
    std::string err;
    const bool ok = read(kvs, dirs, "project", info, err);
    check(ok && info.glp && info.has_alpha && info.alpha == alpha, what);
    if (!ok) std::printf("    error was: %s\n", err.c_str());
}
}  // namespace

int main(int argc, char** argv) {
    std::printf("taken\n");
    {
        Spec s;
        basalt::GlpInfo info;
        std::string err;
        check(read(s.kvs(), s.dirs, "project", info, err) && info.glp && info.mode == "project", "the spec's file is taken");
        check(info.has_alpha && info.alpha == 0.5, "its glp.alpha_default is read");
        check(read({}, s.dirs, "add", info, err) && !info.glp, "a plain control vector (no glp keys) passes as before");
        auto kvs = s.kvs();
        drop(kvs, "glp.content_sha256");
        check(read(kvs, s.dirs, "project", info, err) && info.width == 16, "no content hash: taken (verifying it is optional)");
        kvs = s.kvs();
        kvs.push_back(kv_s("glp.generator", "captain-vector 0.8.0"));
        kvs.push_back(kv_s("glp.dose_cos", "1:0.1,2:0.1,3:0.1"));
        kvs.push_back(kv_b("glp.orthonormal", true));
        check(read(kvs, s.dirs, "project", info, err), "provenance and informational keys are taken (never gated)");
    }
    taken("alpha_default 0 is taken (the reader applies it as no edit)", [](auto& k, auto&) { set(k, "glp.alpha_default", kv_f("", 0.0f)); }, 0.0);
    taken("a negative alpha_default keeps its sign", [](auto& k, auto&) { set(k, "glp.alpha_default", kv_f("", -0.75f)); }, -0.75);

    std::printf("refused\n");
    refused("spec_version 2", [](auto& k, auto&) { set(k, "glp.spec_version", kv_u("", 2)); }, "spec_version");
    refused("spec_version that is not an integer", [](auto& k, auto&) { set(k, "glp.spec_version", kv_b("", true)); }, "spec_version");
    refused("a spec_version 2 key", [](auto& k, auto&) { k.push_back(kv_s("glp.layer_scales", "1:1")); }, "spec_version 2 key");
    refused("a v1 file with glp.clamp", [](auto& k, auto&) { k.push_back(kv_s("glp.clamp", "relu")); }, "glp.clamp is a spec_version 4 key");
    refused("a v1 file with glp.clamp none", [](auto& k, auto&) { k.push_back(kv_s("glp.clamp", "none")); }, "spec_version 4 key");
    refused("a v1 file with glp.stream_convention", [](auto& k, auto&) { k.push_back(kv_s("glp.stream_convention", "concat")); },
            "glp.stream_convention is a spec_version 4 key");
    refused("a v1 file with glp.layer_biases", [](auto& k, auto&) { k.push_back(kv_s("glp.layer_biases", "1:0.5")); }, "spec_version 4 key");
    refused("a v1 file with a probe tensor", [](auto&, auto& d) { d.push_back({"probe.1", unit(16, 1)}); }, "spec_version 4 tensor");
    refused("glp keys without spec_version", [](auto& k, auto&) { drop(k, "glp.spec_version"); }, "without glp.spec_version");
    refused("only glp.alpha_default, no spec_version", [](auto& k, auto&) { k = {kv_f("glp.alpha_default", 2.0f)}; },
            "glp.alpha_default without glp.spec_version");
    refused("the engine's mode is not the file's", [](auto&, auto&) {}, "needs --cvec-mode project", "add");
    refused("an absent mode means add", [](auto& k, auto&) { drop(k, "glp.mode"); }, "needs --cvec-mode add");
    refused("a mode this reader does not know", [](auto& k, auto&) { set(k, "glp.mode", kv_s("", "ablate")); }, "unknown mode 'ablate'");
    refused("a mode that is not a string", [](auto& k, auto&) { set(k, "glp.mode", kv_u("", 0)); }, "glp.mode is not a string");
    refused("another hook point", [](auto& k, auto&) { set(k, "glp.hook_point", kv_s("", "attn_out")); }, "hook point");
    refused("no hook point", [](auto& k, auto&) { drop(k, "glp.hook_point"); }, "is not residual_stream_post_layer");
    refused("rank 2", [](auto& k, auto&) { set(k, "glp.rank", kv_u("", 2)); }, "rank");
    refused("a rank that is a bool", [](auto& k, auto&) { set(k, "glp.rank", kv_b("", true)); }, "rank other than 1");
    refused("a v1 file with glp.dir_scales", [](auto& k, auto&) { k.push_back(kv_s("glp.dir_scales", "1.0")); }, "glp.dir_scales is a spec_version 2 key");
    refused("a v1 file with glp.orientation_margin", [](auto& k, auto&) { k.push_back(kv_s("glp.orientation_margin", "1:0.5")); },
            "glp.orientation_margin is a spec_version 4 key");
    refused("an orphan glp.probe_sha256 (no probe tensors)", [](auto& k, auto&) { k.push_back(kv_s("glp.probe_sha256", "00")); },
            "glp.probe_sha256 is a spec_version 4 key");
    refused("a v1 file with glp.clamp_tau", [](auto& k, auto&) { k.push_back(kv_f("glp.clamp_tau", 0.1f)); }, "glp.clamp_tau is a spec_version 4 key");
    refused("a v1 file with glp.layer_taus", [](auto& k, auto&) { k.push_back(kv_s("glp.layer_taus", "1:0.1")); }, "glp.layer_taus is a spec_version 4 key");
    refused("alpha_default as a string", [](auto& k, auto&) { set(k, "glp.alpha_default", kv_s("", "4.0")); }, "alpha_default");
    refused("alpha_default as a bool", [](auto& k, auto&) { set(k, "glp.alpha_default", kv_b("", true)); }, "alpha_default");
    refused("alpha_default NaN", [](auto& k, auto&) { set(k, "glp.alpha_default", kv_f("", std::nanf(""))); }, "alpha_default");
    refused("alpha_default infinite", [](auto& k, auto&) {
        set(k, "glp.alpha_default", kv_f("", std::numeric_limits<float>::infinity()));
    }, "alpha_default");
    refused("a rank-2 tensor name", [](auto&, auto& d) { d[0].name = "direction.1.1"; }, "plain decimal");
    refused("direction.0", [](auto&, auto& d) { d[0].name = "direction.0"; }, "layer 0");
    refused("a tensor that is no direction", [](auto&, auto& d) { d[0].name = "bias.1"; }, "not a direction.N");
    refused("direction.01 (an alias of direction.1)", [](auto& k, auto& d) {
        d[0].name = "direction.01";
        set(k, "glp.content_sha256", kv_s("", content_hash(d)));
    }, "plain decimal");
    refused("direction.01 next to direction.1", [](auto& k, auto& d) {
        d[1].name = "direction.01";
        set(k, "glp.content_sha256", kv_s("", content_hash(d)));
        set(k, "glp.layer_ids_zero_based", kv_s("", "1,3"));
    }, "plain decimal");
    refused("direction.+1", [](auto&, auto& d) { d[0].name = "direction.+1"; }, "plain decimal");
    refused("direction.1 with a trailing space", [](auto&, auto& d) { d[0].name = "direction.1 "; }, "plain decimal");
    refused("directions of two widths", [](auto&, auto& d) { d[2].v = unit(8, 3); }, "not as wide");
    refused("a direction not of unit length", [](auto& k, auto& d) {
        for (auto& x : d[1].v) x *= 2.0f;
        set(k, "glp.content_sha256", kv_s("", content_hash(d)));
    }, "not 1");
    refused("layer ids that do not match the tensors", [](auto& k, auto&) { set(k, "glp.layer_ids_zero_based", kv_s("", "1,2,4")); }, "layer_ids_zero_based");
    refused("a content hash that does not match", [](auto&, auto& d) { d[1].v[3] = -d[1].v[3]; }, "content_sha256");

    std::printf("names\n");
    check(basalt::glp_direction_layer("direction.1") == 1 && basalt::glp_direction_layer("direction.39") == 39 &&
              basalt::glp_direction_layer("direction.0") == 0, "canonical names give their layer");
    check(basalt::glp_direction_layer("direction.01") < 0 && basalt::glp_direction_layer("direction.") < 0 &&
              basalt::glp_direction_layer("direction.-1") < 0 && basalt::glp_direction_layer("direction.1x") < 0 &&
              basalt::glp_direction_layer("direction.00") < 0, "aliases and malformed names give none");

    if (argc > 1) std::printf("real files\n");
    for (int i = 1; i < argc; ++i) {
        basalt::GlpInfo info;
        std::string err;
        bool ok = false, hashed = false;
        try {
            basalt::GgufFile f(argv[i]);
            hashed = f.get("glp.content_sha256") != nullptr;
            ok = basalt::glp_check(f, "project", info, err);
        } catch (const std::exception& e) {
            err = e.what();
        }
        const std::string what = std::filesystem::path(argv[i]).filename().string() + ": taken, content_sha256 verified";
        check(ok && info.glp && hashed, what.c_str());
        if (!ok) std::printf("    error was: %s\n", err.c_str());
    }

    std::printf(g_fail ? "glp_test: %d FAILED\n" : "glp_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
