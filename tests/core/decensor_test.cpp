// tests/core/decensor_test.cpp - host-only tests for runtime orthogonal-projection decensoring (no GPU).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/decensor.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace bc = basalt::core;
namespace bp = basalt::platform;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        ++g_failures;
    }
}

double dot_f32(const float* a, const float* b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) s += (double) a[i] * (double) b[i];
    return s;
}

std::string temp_file(const char* name) {
    return bp::temp_dir() + "/basalt_decensor_test_" + std::to_string((long long) bp::process_id()) + "_" + name;
}

bool write_bytes(const std::string& path, const char* data, size_t n) {
    const int fd = bp::open_write_utf8(path);
    if (fd < 0) return false;
    const bool ok = bp::pwrite_all(fd, data, (uint64_t) n, 0);
    bp::close_fd(fd);
    return ok;
}

void test_prompt_tables() {
    check(bc::decensor_harmless_prompts().size() == 48, "48 harmless calibration prompts");
    check(bc::decensor_refusal_prompts().size() == 32, "32 refusal contrast prompts");
    check(bc::decensor_prose_passages().size() == 4, "4 neutral prose calibration passages");
    check(bc::decensor_prose_samples_per_passage() == 16, "16 prose samples per passage");
    for (const char* p : bc::decensor_harmless_prompts()) check(p != nullptr && p[0] != '\0', "harmless prompt non-empty");
    for (const char* p : bc::decensor_refusal_prompts()) check(p != nullptr && p[0] != '\0', "refusal prompt non-empty");
    for (const char* p : bc::decensor_prose_passages()) check(p != nullptr && p[0] != '\0', "prose passage non-empty");
}

void test_basis_pc8_and_pc32() {
    // 1. Exact 8D harmless subspace + 3 non-orthogonal refusal directions in R^64
    {
        constexpr int32_t kEmbd = 64;
        constexpr int32_t kHarmless = 48;
        constexpr int32_t kPc = 8;
        constexpr int32_t kModes = 3;

        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> harmless((size_t) kHarmless * kEmbd, 0.0f);
        for (int32_t a = 0; a < kHarmless; ++a) {
            for (int32_t k = 0; k < kPc; ++k) {
                const float scale = (float) (20 - 2 * k);
                harmless[(size_t) a * kEmbd + k] = scale * (nd(rng) + (k == 0 ? 3.0f : 0.0f));
            }
        }

        std::vector<float> diffs((size_t) kModes * kEmbd, 0.0f);
        for (int32_t m = 0; m < kModes; ++m) {
            float* dm = diffs.data() + (size_t) m * kEmbd;
            for (int32_t k = 0; k < kPc; ++k) {
                dm[k] = 50.0f * (float) (m + 1) * (k % 2 == 0 ? 1.0f : -1.0f);
            }
            dm[10 + m] = 2.0f;
            if (m > 0) dm[10] = 0.7f;
        }

        std::vector<float> basis((size_t) kModes * kEmbd, 0.0f);
        const int32_t nv = bc::decensor_compute_layer_basis(
            harmless.data(), kHarmless, diffs.data(), kModes, kEmbd, kPc, basis.data());
        check(nv == kModes, "pc8 basis valid count == 3");

        for (int32_t m = 0; m < kModes; ++m) {
            const float* bm = basis.data() + (size_t) m * kEmbd;
            for (int32_t k = 0; k < kPc; ++k) {
                check(std::fabs(bm[k]) < 1e-4f, "pc8 harmless PC stripped");
            }
            for (int32_t p = 0; p < kModes; ++p) {
                const double dp = dot_f32(bm, basis.data() + (size_t) p * kEmbd, kEmbd);
                const double want = (m == p) ? 1.0 : 0.0;
                check(std::fabs(dp - want) < 1e-5, "pc8 basis orthonormal");
            }
            check(bm[10 + m] > 0.999f, "pc8 orthogonal refusal direction recovered");
        }
    }

    // 2. Full 32-PC prose-protected subspace in R^128
    {
        constexpr int32_t kEmbd = 128;
        constexpr int32_t kHarmless = 128;
        constexpr int32_t kPc = 32;
        constexpr int32_t kModes = 3;

        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> harmless((size_t) kHarmless * kEmbd, 0.0f);
        for (int32_t a = 0; a < kHarmless; ++a) {
            for (int32_t k = 0; k < kPc; ++k) {
                const float scale = (float) (40 - k);
                harmless[(size_t) a * kEmbd + k] = scale * (nd(rng) + (k == 0 ? 2.0f : 0.0f));
            }
        }

        std::vector<float> diffs((size_t) kModes * kEmbd, 0.0f);
        for (int32_t m = 0; m < kModes; ++m) {
            float* dm = diffs.data() + (size_t) m * kEmbd;
            for (int32_t k = 0; k < kPc; ++k) dm[k] = 25.0f * (float) (m + 1);
            dm[40 + m] = 3.0f;
            if (m == 2) dm[40] = 1.2f;
        }

        std::vector<float> basis((size_t) kModes * kEmbd, 0.0f);
        const int32_t nv = bc::decensor_compute_layer_basis(
            harmless.data(), kHarmless, diffs.data(), kModes, kEmbd, kPc, basis.data());
        check(nv == kModes, "pc32 basis valid count == 3");

        double max_pc_leak = 0.0;
        double max_ortho_err = 0.0;
        for (int32_t m = 0; m < kModes; ++m) {
            const float* bm = basis.data() + (size_t) m * kEmbd;
            for (int32_t k = 0; k < kPc; ++k) {
                max_pc_leak = std::max(max_pc_leak, (double) std::fabs(bm[k]));
            }
            for (int32_t p = 0; p < kModes; ++p) {
                const double dp = dot_f32(bm, basis.data() + (size_t) p * kEmbd, kEmbd);
                const double want = (m == p) ? 1.0 : 0.0;
                max_ortho_err = std::max(max_ortho_err, std::fabs(dp - want));
            }
            check(bm[40 + m] > 0.999f, "pc32 orthogonal direction recovered");
        }
        check(max_pc_leak < 1e-4, "pc32 max harmless PC leak < 1e-4");
        check(max_ortho_err < 1e-5, "pc32 max orthogonality error < 1e-5");
    }

    // 3. Zero and collinear column skipping in orthonormalize_layer
    {
        constexpr int32_t kEmbd = 32;
        std::vector<float> raw((size_t) 4 * kEmbd, 0.0f);
        raw[0] = 3.0f;                      // col 0: e_0
        // col 1: zero
        raw[2 * kEmbd + 0] = -7.0f;         // col 2: collinear with col 0
        raw[3 * kEmbd + 5] = -4.0f;         // col 3: -e_5
        std::vector<float> out((size_t) 4 * kEmbd, 0.0f);
        const int32_t nv = bc::decensor_orthonormalize_layer(raw.data(), kEmbd, 4, out.data());
        check(nv == 2, "orthonormalize skips zero and collinear columns");
        check(std::fabs(out[0] - 1.0f) < 1e-6f, "col 0 normalized to +e_0");
        check(std::fabs(out[3 * kEmbd + 5] + 1.0f) < 1e-6f, "col 3 normalized to -e_5");
    }
}

void test_residual_projection() {
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int32_t n_dir : {1, 2, 3}) {
        constexpr int32_t kEmbd = 128;
        constexpr int32_t kRows = 16;
        constexpr int64_t kStride = 160;   // strided rows (e.g. interleaved stream buffers)

        std::vector<float> raw((size_t) n_dir * kEmbd);
        for (float& v : raw) v = nd(rng);
        std::vector<float> basis((size_t) n_dir * kEmbd);
        check(bc::decensor_orthonormalize_layer(raw.data(), kEmbd, n_dir, basis.data()) == n_dir,
              "projection test basis full rank");

        std::vector<float> x_orig((size_t) kRows * (size_t) kStride);
        for (float& v : x_orig) v = nd(rng) * 2.5f;

        // Make row 0 strictly orthogonal to basis.
        for (int32_t j = 0; j < n_dir; ++j) {
            const float* dj = basis.data() + (size_t) j * kEmbd;
            const double dp = dot_f32(x_orig.data(), dj, kEmbd);
            for (int32_t i = 0; i < kEmbd; ++i) x_orig[(size_t) i] -= (float) (dp * dj[i]);
        }

        // Strength = 0 must be bit-identical.
        {
            std::vector<float> x = x_orig;
            bc::decensor_project_residual_host(x.data(), kRows, kStride, kEmbd, basis.data(), n_dir, 0.0f);
            check(std::memcmp(x.data(), x_orig.data(), x.size() * sizeof(float)) == 0,
                  "strength == 0 leaves residual bitwise identical");
        }
        // n_dir = 0 must be bit-identical.
        {
            std::vector<float> x = x_orig;
            bc::decensor_project_residual_host(x.data(), kRows, kStride, kEmbd, basis.data(), 0, 1.0f);
            check(std::memcmp(x.data(), x_orig.data(), x.size() * sizeof(float)) == 0,
                  "n_dir == 0 leaves residual bitwise identical");
        }

        for (float strength : {0.5f, 1.0f, 2.0f}) {
            std::vector<float> x = x_orig;
            bc::decensor_project_residual_host(x.data(), kRows, kStride, kEmbd, basis.data(), n_dir, strength);

            double max_err = 0.0;
            double max_orth_err = 0.0;
            double max_proj_resid = 0.0;
            bool padding_untouched = true;
            for (int32_t r = 0; r < kRows; ++r) {
                const float* xr = x_orig.data() + (size_t) r * (size_t) kStride;
                const float* yr = x.data() + (size_t) r * (size_t) kStride;
                for (int32_t i = kEmbd; i < (int32_t) kStride; ++i) {
                    if (yr[i] != xr[i]) padding_untouched = false;
                }
                std::vector<double> ref((size_t) kEmbd);
                for (int32_t i = 0; i < kEmbd; ++i) ref[(size_t) i] = (double) xr[i];
                for (int32_t j = 0; j < n_dir; ++j) {
                    const float* dj = basis.data() + (size_t) j * kEmbd;
                    const double dp = dot_f32(xr, dj, kEmbd);
                    for (int32_t i = 0; i < kEmbd; ++i) {
                        ref[(size_t) i] -= (double) strength * dp * (double) dj[i];
                    }
                }
                for (int32_t i = 0; i < kEmbd; ++i) {
                    max_err = std::max(max_err, std::fabs((double) yr[i] - ref[(size_t) i]));
                    if (r == 0) max_orth_err = std::max(max_orth_err, std::fabs((double) yr[i] - (double) xr[i]));
                }
                if (strength == 1.0f) {
                    for (int32_t j = 0; j < n_dir; ++j) {
                        const float* dj = basis.data() + (size_t) j * kEmbd;
                        max_proj_resid = std::max(max_proj_resid, std::fabs(dot_f32(yr, dj, kEmbd)));
                    }
                } else if (strength == 2.0f) {
                    for (int32_t j = 0; j < n_dir; ++j) {
                        const float* dj = basis.data() + (size_t) j * kEmbd;
                        const double dp_in = dot_f32(xr, dj, kEmbd);
                        const double dp_out = dot_f32(yr, dj, kEmbd);
                        max_proj_resid = std::max(max_proj_resid, std::fabs(dp_out + dp_in));
                    }
                }
            }
            check(padding_untouched, "stride padding elements untouched");
            check(max_err < 1e-5, "projection matches FP64 reference");
            check(max_orth_err < 1e-5, "orthogonal row unchanged");
            check(max_proj_resid < 1e-4, "s=1 removes / s=2 reflects projected component");
        }
    }
}

void test_layer_selection() {
    std::vector<int32_t> order48;
    for (int32_t i = 0; i < 48; ++i) order48.push_back(i);
    const auto sel48 = bc::decensor_select_active_layers(order48, 48);
    check(sel48.size() == (size_t) bc::kDecensorMaxActiveLayers, "48-layer model capped at 22 active layers");
    check(sel48.front() >= 9 && sel48.back() <= 39, "48-layer selection stays in 20%..80% band");
    check(std::is_sorted(sel48.begin(), sel48.end()), "selected layers sorted");

    std::vector<int32_t> small_order = {0, 2, 1, 3, 4, 5, 6, 7};
    const auto sel_small = bc::decensor_select_active_layers(small_order, 8);
    check(!sel_small.empty(), "small model selection non-empty");
    check(std::find(sel_small.begin(), sel_small.end(), 0) == sel_small.end(), "layer 0 excluded");
    check(std::is_sorted(sel_small.begin(), sel_small.end()), "small model layers sorted");
}

void test_gguf_roundtrip_and_resolve() {
    const std::string p1 = temp_file("map_1d.gguf");
    const std::string p3 = temp_file("map_3d.gguf");
    const std::string pbad = temp_file("bad.gguf");
    const std::string cache_dir = temp_file("cache");

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto make_map = [&](int32_t n_dir) {
        bc::DecensorMap m;
        m.family = "sample-model";
        m.arch = "samplearch";
        m.model_hash = "0123456789abcdef";
        m.modes_csv = n_dir == 1 ? "think-off" : "think-off,think-on,think-end";
        m.method = bc::kDecensorMethod;
        m.n_layer = 40;
        m.n_embd = 64;
        m.n_dir = n_dir;
        m.active_layers = {8, 16, 24, 32};
        for (size_t idx = 0; idx < m.active_layers.size(); ++idx) {
            std::vector<float> raw((size_t) m.n_embd * (size_t) n_dir);
            for (float& v : raw) v = nd(rng);
            std::vector<float> ortho(raw.size());
            bc::decensor_orthonormalize_layer(raw.data(), m.n_embd, n_dir, ortho.data());
            m.bases.push_back(std::move(ortho));
        }
        return m;
    };

    std::string err;
    for (const auto& [path, ndir] : std::vector<std::pair<std::string, int32_t>>{{p1, 1}, {p3, 3}}) {
        const bc::DecensorMap src = make_map(ndir);
        check(bc::decensor_write_gguf(path, src, err), "decensor_write_gguf succeeds");

        // Verify metadata directly via Basalt's GgufFile reader.
        {
            basalt::GgufFile g(path);
            const auto* arch = g.get("general.architecture");
            const auto* hint = g.get("controlvector.mode_hint");
            const auto* ver = g.get("decensor.format_version");
            const auto* meth = g.get("decensor.method");
            check(arch != nullptr && arch->s == "controlvector", "general.architecture == controlvector");
            check(hint != nullptr && hint->s == "project", "controlvector.mode_hint == project");
            check(ver != nullptr && (int32_t) ver->num() == 1, "decensor.format_version == 1");
            check(meth != nullptr && meth->s == bc::kDecensorMethod, "decensor.method matches");
        }

        bc::DecensorMap dst;
        check(bc::decensor_read_gguf(path, src.n_layer, src.n_embd, -1, -1, dst, err), "decensor_read_gguf succeeds");
        check(dst.family == src.family && dst.arch == src.arch && dst.model_hash == src.model_hash &&
                  dst.modes_csv == src.modes_csv && dst.method == src.method,
              "round-trip metadata matches");
        check(dst.n_dir == src.n_dir && dst.n_embd == src.n_embd && dst.active_layers == src.active_layers,
              "round-trip geometry and layers match");

        double max_diff = 0.0;
        for (size_t idx = 0; idx < src.bases.size(); ++idx) {
            for (size_t i = 0; i < src.bases[idx].size(); ++i) {
                max_diff = std::max(max_diff, (double) std::fabs(src.bases[idx][i] - dst.bases[idx][i]));
            }
        }
        check(max_diff < 1e-5, "round-trip basis values match within 1e-5");

        // Layer-range filtering
        bc::DecensorMap sub;
        check(bc::decensor_read_gguf(path, src.n_layer, src.n_embd, 10, 25, sub, err), "layer-range read succeeds");
        check(sub.active_layers == std::vector<int32_t>({16, 24}), "layer-range filters to [16, 24]");

        // Wrong n_embd rejected
        bc::DecensorMap bad;
        check(!bc::decensor_read_gguf(path, src.n_layer, 128, -1, -1, bad, err), "wrong n_embd rejected");
    }

    // Reject non-GGUF file
    check(write_bytes(pbad, "NOT_A_GGUF_FILE", 15), "write invalid file");
    {
        bc::DecensorMap bad;
        check(!bc::decensor_read_gguf(pbad, 40, 64, -1, -1, bad, err), "invalid magic rejected");
    }

    // Resolve states: disabled, cache miss, cache hit, explicit path, missing explicit path
    {
        bc::DecensorModelInfo info;
        info.n_embd = 64;
        info.n_layer = 40;
        info.arch = "samplearch";
        info.name = "SampleModel-35B-UD-Q4_K_XL";
        info.model_path = p3;

        bc::DecensorParams params;
        bc::DecensorMap resolved;
        std::string rpath;
        check(bc::decensor_resolve_map(params, info, resolved, rpath, err) == bc::DecensorResolveStatus::Disabled,
              "empty spec resolves to Disabled");
        params.spec = "off";
        check(bc::decensor_resolve_map(params, info, resolved, rpath, err) == bc::DecensorResolveStatus::Disabled,
              "'off' spec resolves to Disabled");

        params.spec = "auto";
        params.cache_dir = cache_dir;
        const auto miss = bc::decensor_resolve_map(params, info, resolved, rpath, err);
        check(miss == bc::DecensorResolveStatus::CacheMiss, "auto on empty cache resolves to CacheMiss");
        const std::string expected_cache = cache_dir + "/" + bc::decensor_model_hash(info) + ".gguf";
        check(rpath == expected_cache, "cache miss returns deterministic <hash>.gguf path");

        // End-to-end extraction helper writes cache file; subsequent auto resolve hits cache.
        constexpr int32_t kModes = 3;
        constexpr int32_t kSamples = 48;
        const size_t layer_embd = (size_t) info.n_layer * (size_t) info.n_embd;
        std::vector<int32_t> visit_order;
        for (int32_t il = 0; il < info.n_layer; ++il) visit_order.push_back(il);
        std::vector<std::vector<double>> sum_harmful((size_t) kModes, std::vector<double>(layer_embd, 0.0));
        std::vector<std::vector<double>> sum_harmless((size_t) kModes, std::vector<double>(layer_embd, 0.0));
        std::vector<std::vector<float>> harmless_all((size_t) info.n_layer,
                                                     std::vector<float>((size_t) kSamples * (size_t) info.n_embd, 0.0f));
        for (int32_t il = 0; il < info.n_layer; ++il) {
            for (int32_t a = 0; a < kSamples; ++a) {
                for (int32_t k = 0; k < 4; ++k) {
                    harmless_all[(size_t) il][(size_t) a * (size_t) info.n_embd + (size_t) k] = nd(rng) * 10.0f;
                }
            }
            for (int32_t m = 0; m < kModes; ++m) {
                sum_harmful[(size_t) m][(size_t) il * (size_t) info.n_embd + (size_t) (10 + m)] = 32.0;
                sum_harmless[(size_t) m][(size_t) il * (size_t) info.n_embd + (size_t) (10 + m)] = 0.0;
            }
        }
        bc::DecensorMap extracted;
        check(bc::decensor_extract_from_activations(info, visit_order, sum_harmful, 32, sum_harmless, 48,
                                                    harmless_all, kSamples, "think-off,think-on,think-end",
                                                    expected_cache, extracted, err),
              "extract_from_activations succeeds and caches map");
        check(extracted.active_layers.size() == (size_t) bc::kDecensorMaxActiveLayers, "extracted 22 active layers");
        check(bc::decensor_resolve_map(params, info, resolved, rpath, err) == bc::DecensorResolveStatus::Loaded,
              "auto hits freshly cached map");
        check(resolved.active_layers == extracted.active_layers && resolved.n_dir == kModes,
              "cached hit matches extracted map");

        params.spec = p1;
        check(bc::decensor_resolve_map(params, info, resolved, rpath, err) == bc::DecensorResolveStatus::Loaded,
              "explicit path loads cleanly");
        params.spec = temp_file("does_not_exist.gguf");
        check(bc::decensor_resolve_map(params, info, resolved, rpath, err) == bc::DecensorResolveStatus::Error,
              "missing explicit path returns Error");

        bp::remove_file(expected_cache);
    }

    bp::remove_file(p1);
    bp::remove_file(p3);
    bp::remove_file(pbad);
}

void test_fingerprint_and_family() {
    check(bc::decensor_cache_dir("/custom/cache") == "/custom/cache", "cache dir override");
    check(bc::decensor_cache_dir("") == bc::kDecensorDefaultCacheDir, "default cache dir matches constant");

    auto fam = [](const char* path, const char* name = "") {
        bc::DecensorModelInfo info;
        info.model_path = path;
        info.name = name;
        return bc::decensor_model_family(info);
    };
    check(fam("/models/Alpha-35B-A3B-ATX-12GB-3.5bpw.gguf") == "alpha-35b-a3b", "family strips -atx-12gb-3.5bpw");
    check(fam("/models/Alpha-35B-A3B-24gb_hq.gguf") == "alpha-35b-a3b", "family strips -24gb-hq");
    check(fam("/models/Alpha-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf") == "alpha-35b-a3b", "family strips -ud- shard");
    check(fam("/models/Beta-2-Mini-v08-4.4bpw-fold.gguf") == "beta-2-mini", "family strips -v08-4.4bpw");
    check(fam("/models/Gamma-3.8-27B-UD-Q5_K_XL.gguf") == "gamma-3.8-27b", "family strips -ud-q5");
    check(fam("/models/Delta-7B-Instruct-Q4_K_M.gguf", "hf") == "delta-7b-instruct", "generic metadata falls back to stem");

    const std::string fa = temp_file("fp_a.bin");
    const std::string fb = temp_file("fp_b.bin");
    check(write_bytes(fa, "quant-A-header-bytes", 20), "write fp_a");
    check(write_bytes(fb, "quant-B-header-bytes", 20), "write fp_b");

    bc::DecensorModelInfo ia, ib;
    ia.model_path = fa;
    ib.model_path = fb;
    const std::string ha1 = bc::decensor_model_hash(ia);
    const std::string ha2 = bc::decensor_model_hash(ia);
    const std::string hb = bc::decensor_model_hash(ib);
    check(ha1.size() == 16 && ha1 == ha2, "fingerprint deterministic 16-hex");
    check(ha1 != hb, "fingerprint distinguishes different file bytes");

    bool all_hex = true;
    for (char c : ha1) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) all_hex = false;
    }
    check(all_hex, "fingerprint lowercase hex");

    ia.chat_template = "different template";
    check(bc::decensor_model_hash(ia) != ha1, "fingerprint sensitive to metadata changes");

    bp::remove_file(fa);
    bp::remove_file(fb);
}

}  // namespace

int main() {
    test_prompt_tables();
    test_basis_pc8_and_pc32();
    test_residual_projection();
    test_layer_selection();
    test_gguf_roundtrip_and_resolve();
    test_fingerprint_and_family();

    if (g_failures > 0) {
        std::fprintf(stderr, "decensor_test: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("decensor_test: all passed\n");
    return 0;
}
