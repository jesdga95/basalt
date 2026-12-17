// tests/models/qwen4exp/cli/cvec_tables_test.cpp - the control vector files read into the tables the kernels take
// (models/qwen4exp/cli/cvec_tables.hpp), on synthetic files (host only): a GLP project file's alpha stays a signed
// scalar beside its stored directions, alpha 0 (from the file or the command line) steers no layer, a zero-strength
// layer is never steered, and plain llama.cpp control vectors load as before.  Real GLP files given on the command line
// (`qwen4exp_cvec_tables_test FILE.gguf...`, Qwen4-35B-A3B's: 40 layers, 2048 x 4 streams) must load as one joint
// direction per layer at their alpha_default, and steer no layer at scale 0.
#include "cvec_files.hpp"
#include "models/qwen4exp/cli/cvec_tables.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

using namespace cvec_files;
using basalt::models::qwen4exp::cli::build_cvec_tables;
using basalt::models::qwen4exp::cli::CvecRequest;
using basalt::models::qwen4exp::cli::CvecTables;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int kLayers = 5, kEmbd = 16;
const float kNone = std::numeric_limits<float>::quiet_NaN();   // --control-vector FILE: no scale given

std::vector<Dir> three_dirs() { return {{"direction.1", unit(kEmbd, 1)}, {"direction.2", unit(kEmbd, 2)}, {"direction.3", unit(kEmbd, 3)}}; }

struct Run {
    bool ok = false;
    CvecTables t;
    std::string err;
};
// the files `files` (keys, directions, scale) under mode `mode` on a kLayers x kEmbd model with `hc` streams
Run load(const std::vector<std::pair<std::vector<Kv>, std::vector<Dir>>>& files, const std::vector<float>& scales, int mode,
         int first = -1, int last = -1, int64_t hc = 1, int64_t embd = kEmbd, int single = -1, const std::string& model = "") {
    CvecRequest q;
    std::vector<std::filesystem::path> paths;
    for (size_t i = 0; i < files.size(); ++i) {
        paths.push_back(write_gguf(files[i].first, files[i].second));
        q.files.push_back({paths.back().string(), scales[i]});
    }
    q.mode = mode;
    q.first = first;
    q.last = last;
    q.n_layers = kLayers;
    q.n_embd = embd;
    q.hc = hc;
    q.single = single;
    q.model = model;
    Run r;
    r.ok = build_cvec_tables(q, r.t, r.err);
    for (const auto& p : paths) std::filesystem::remove(p);
    return r;
}
bool row_is(const CvecTables& t, int l, const std::vector<float>& v) {
    return t.width == (int64_t) v.size() && std::memcmp(t.dir.data() + (size_t) l * v.size(), v.data(), v.size() * 4) == 0;
}
bool steered_none(const CvecTables& t) {
    for (float s : t.s) if (s != 0.0f) return false;
    return t.steered == 0;
}
}  // namespace

int main(int argc, char** argv) {
    const auto d = three_dirs();
    std::printf("GLP project\n");
    {
        Run r = load({{glp_keys(d, 0.5f), d}}, {kNone}, 0);
        check(r.ok && r.t.steered == 3 && r.t.s[1] == 0.5f && r.t.s[2] == 0.5f && r.t.s[3] == 0.5f && r.t.s[4] == 0.0f,
              "alpha_default 0.5: s = 0.5 on the file's layers, 0 elsewhere");
        check(r.ok && row_is(r.t, 1, d[0].v) && row_is(r.t, 2, d[1].v) && row_is(r.t, 3, d[2].v),
              "the stored directions go up bit for bit (alpha not folded in)");
    }
    {
        Run r = load({{glp_keys(d, 0.0f), d}}, {kNone}, 0);
        check(r.ok && steered_none(r.t), "alpha_default 0: loads, and no layer is steered (no error)");
        if (!r.ok) std::printf("    error was: %s\n", r.err.c_str());
    }
    {
        Run r = load({{glp_keys(d, 0.5f), d}}, {0.0f}, 0);
        check(r.ok && steered_none(r.t), "an explicit scale 0 over alpha_default 0.5: no layer steered");
        r = load({{glp_keys(d, 0.5f), d}}, {-0.0f}, 0);
        check(r.ok && steered_none(r.t), "an explicit scale -0: no layer steered");
    }
    {
        Run r = load({{glp_keys(d, 0.5f), d}}, {-0.75f}, 0);
        check(r.ok && r.t.steered == 3 && r.t.s[1] == -0.75f && r.t.s[3] == -0.75f && row_is(r.t, 2, d[1].v),
              "an explicit -0.75 keeps its sign: s = -0.75, the directions as stored");
        r = load({{glp_keys(d, -2.0f), d}}, {kNone}, 0);
        check(r.ok && r.t.s[2] == -2.0f, "a negative alpha_default keeps its sign");
        r = load({{glp_keys(d, 0.5f), d}}, {2.0f}, 0);
        check(r.ok && r.t.s[2] == 2.0f, "an explicit scale wins over alpha_default");
    }
    {
        auto near = d;   // inside the reader's norm tolerance (|d| - 1 <= 1e-3): applied as stored, never renormalized
        for (auto& x : near[1].v) x *= 1.0005f;
        Run r = load({{glp_keys(near, 1.0f), near}}, {kNone}, 0);
        check(r.ok && r.t.s[2] == 1.0f && row_is(r.t, 2, near[1].v), "a direction of norm 1.0005: as stored, s = alpha");
    }
    {
        Run r = load({{glp_keys(d, 0.5f), d}}, {kNone}, 0, 2, 2);
        check(r.ok && r.t.steered == 1 && r.t.s[2] == 0.5f && r.t.s[1] == 0.0f && r.t.s[3] == 0.0f && r.t.first == 2 && r.t.last == 2,
              "a layer range steers only its layers");
        r = load({{glp_keys(d, 0.0f), d}}, {kNone}, 0, 2, 2);
        check(r.ok && steered_none(r.t), "alpha 0 inside a layer range: no layer steered");
    }
    {
        std::vector<Dir> wide{{"direction.1", unit(2 * 8, 1)}, {"direction.2", unit(2 * 8, 2)}};
        Run r = load({{glp_keys(wide, 0.25f), wide}}, {kNone}, 0, -1, -1, 2, 8);
        check(r.ok && r.t.width == 16 && r.t.s[1] == 0.25f && row_is(r.t, 1, wide[0].v),
              "all streams wide (n_embd x hc): one joint direction per layer");
        std::vector<Dir> narrow{{"direction.1", unit(8, 1)}};
        r = load({{glp_keys(narrow, 1.0f), narrow}}, {kNone}, 0, -1, -1, 2, 8);
        check(!r.ok && r.err.find("streams' mean") != std::string::npos, "one stream wide on a multi-stream model: refused");
    }
    {
        Run r = load({{glp_keys(d, 0.5f), d}, {{}, d}}, {kNone, 1.0f}, 0);
        check(!r.ok && r.err.find("not merged") != std::string::npos, "a GLP project file with another vector: refused");
        r = load({{glp_keys(d, 0.5f), d}}, {std::numeric_limits<float>::infinity()}, 0);
        check(!r.ok && r.err.find("finite") != std::string::npos, "an infinite scale: refused");
        r = load({{glp_keys(d, 0.5f), d}}, {kNone}, 1);
        check(!r.ok && r.err.find("--cvec-mode project") != std::string::npos, "a project file under --cvec-mode add: refused");
        const std::vector<Dir> past{{"direction.1", unit(kEmbd, 1)}, {"direction.5", unit(kEmbd, 5)}};
        r = load({{glp_keys(past, 0.5f), past}}, {kNone}, 0);
        check(!r.ok && r.err.find("direction.5 is past the model's 5 layers") != std::string::npos,
              "a GLP direction past the model's layers: refused");
        auto huge = glp_keys(d, 1.0f);
        for (Kv& k : huge) if (k.key == "glp.alpha_default") k = kv_d("glp.alpha_default", 1e300);
        r = load({{huge, d}}, {kNone}, 0);
        check(!r.ok && r.err.find("does not fit a float") != std::string::npos, "an alpha_default (F64) beyond a float: refused");
    }

    std::printf("--cvec-dir single:L\n");
    {
        Run r = load({{glp_keys(d, 0.5f), d}}, {kNone}, 0, -1, -1, 1, kEmbd, 2);
        check(!r.ok && r.err.find("applies at layer N only") != std::string::npos, "a GLP file under single:2: refused");
        r = load({{{}, d}}, {1.0f}, 0, -1, -1, 1, kEmbd, 2);
        bool same = r.ok && r.t.steered == 4;
        for (int l = 1; same && l <= 4; ++l)
            for (int j = 0; j < kEmbd; ++j)
                same = same && r.t.dir[(size_t) (l * kEmbd + j)] == r.t.dir[(size_t) (kEmbd + j)] &&
                       std::fabs(r.t.dir[(size_t) (l * kEmbd + j)] - d[1].v[(size_t) j]) < 1e-6f;
        check(same, "a plain file under single:2: layer 2's direction on layers 1-4, as before");
    }

    std::printf("the model a file names\n");
    {
        auto keys = glp_keys(d, 1.0f);
        keys.push_back(kv_s("controlvector.model_hint", "qwen4-35b-a3b"));
        Run r = load({{keys, d}}, {kNone}, 0, -1, -1, 1, kEmbd, -1, "Qwen4-35B-A3B");
        check(r.ok && r.t.warnings.empty(), "a hint naming the pack's model (any letter case): no warning");
        keys.back() = kv_s("controlvector.model_hint", "qwen4exp");
        r = load({{keys, d}}, {kNone}, 0, -1, -1, 1, kEmbd, -1, "Qwen4-35B-A3B");
        check(r.ok && r.t.warnings.empty(), "a hint naming the architecture: no warning");
        keys.back() = kv_s("controlvector.model_hint", "gemma-4-26b-a4b");
        r = load({{keys, d}}, {kNone}, 0, -1, -1, 1, kEmbd, -1, "Qwen4-35B-A3B");
        check(r.ok && r.t.warnings.size() == 1 && r.t.warnings[0].find("made for 'gemma-4-26b-a4b', not Qwen4-35B-A3B") != std::string::npos,
              "a hint naming another model: one warning that names both");
    }

    std::printf("GLP add\n");
    {
        Run r = load({{glp_keys(d, 2.0f, "add"), d}}, {kNone}, 1);
        std::vector<float> twice = d[0].v;
        for (auto& x : twice) x *= 2.0f;
        check(r.ok && r.t.steered == 3 && r.t.s[1] == 1.0f && row_is(r.t, 1, twice), "alpha 2 folds into the added direction (add mode)");
        r = load({{glp_keys(d, 0.0f, "add"), d}}, {kNone}, 1);
        check(r.ok && steered_none(r.t), "alpha 0: no layer steered");
    }

    std::printf("plain control vectors (llama.cpp's format, as before)\n");
    {
        Run r = load({{{}, d}}, {2.0f}, 0);
        check(r.ok && r.t.steered == 3 && std::fabs(r.t.s[1] - 2.0f) < 1e-6f, "project, scale 2: the unit direction, s = |2 d|");
        r = load({{{}, d}}, {-2.0f}, 0);
        check(r.ok && std::fabs(r.t.s[1] - 2.0f) < 1e-6f, "project, scale -2: s = |-2 d| (the projection-mode patch's rule)");
        r = load({{{}, d}}, {1.0f}, 1);
        check(r.ok && r.t.steered == 3 && r.t.s[2] == 1.0f && row_is(r.t, 2, d[1].v), "add, scale 1: the direction, s = 1");
        r = load({{{}, d}, {{}, d}}, {1.0f, -1.0f}, 1);
        check(r.ok && steered_none(r.t), "add, two files that cancel: no layer steered (h + 0 is not run)");
        r = load({{{}, d}}, {0.0f}, 0);
        check(r.ok && steered_none(r.t), "project, scale 0: loads with no layer steered");
        r = load({{{}, d}}, {1.0f}, 0, 4, 4);
        check(!r.ok && r.err.find("no direction in layers 4..4") != std::string::npos, "a layer range with no direction: refused");
    }

    if (argc > 1) std::printf("real files (Qwen4-35B-A3B: 40 layers, 2048 x 4 streams)\n");
    for (int i = 1; i < argc; ++i) {
        const std::string name = std::filesystem::path(argv[i]).filename().string();
        CvecRequest q;
        q.files = {{argv[i], kNone}};
        q.mode = 0;
        q.n_layers = 40;
        q.n_embd = 2048;
        q.hc = 4;
        CvecTables t;
        std::string err;
        const bool ok = build_cvec_tables(q, t, err);
        int at_alpha = 0;
        for (float x : t.s) at_alpha += x == 1.0f;
        const std::string what = name + ": joint 8192, every steered layer at alpha_default 1";
        check(ok && t.width == 8192 && t.steered > 0 && at_alpha == t.steered, what.c_str());
        if (!ok) std::printf("    error was: %s\n", err.c_str());
        q.files = {{argv[i], 0.0f}};
        const std::string zero = name + ": at scale 0 no layer is steered";
        check(build_cvec_tables(q, t, err) && steered_none(t), zero.c_str());
    }

    std::printf(g_fail ? "cvec_tables_test: %d FAILED\n" : "cvec_tables_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
