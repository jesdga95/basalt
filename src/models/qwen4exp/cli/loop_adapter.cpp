#include "basalt/models/qwen4exp/shared_names.hpp"
#include "loop_adapter.hpp"
#include "../meta.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::cli {
namespace {

using basalt::core::Json;
using basalt::kernels::LoopAdapter;

struct SafeTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

bool read_file_bytes(const std::filesystem::path& p, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open " + p.string();
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "cannot stat " + p.string();
        return false;
    }
    out.resize((size_t) sz);
    f.seekg(0);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "cannot read " + p.string();
        return false;
    }
    return true;
}

bool parse_safetensors(const std::vector<uint8_t>& buf, std::map<std::string, SafeTensorEntry>& entries,
                       uint64_t& data_base, std::string& err) {
    if (buf.size() < 8) {
        err = "safetensors file too small";
        return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, buf.data(), 8);
    if (hdr_len == 0 || hdr_len > buf.size() - 8) {
        err = "invalid safetensors header length";
        return false;
    }
    Json hdr;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(buf.data() + 8), (size_t) hdr_len, hdr, err)) {
        err = "safetensors JSON header: " + err;
        return false;
    }
    if (!hdr.is_object()) {
        err = "safetensors header is not an object";
        return false;
    }
    data_base = 8 + hdr_len;
    const uint64_t data_bytes = (uint64_t) buf.size() - data_base;
    entries.clear();
    for (const auto& [name, val] : hdr.members) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) {
            err = "safetensors entry '" + name + "' is not an object";
            return false;
        }
        const Json* dt = val.get("dtype");
        const Json* sh = val.get("shape");
        const Json* off = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->items.size() != 2) {
            err = "safetensors entry '" + name + "' missing dtype/shape/data_offsets";
            return false;
        }
        SafeTensorEntry e;
        e.dtype = dt->s;
        for (const Json& s : sh->items) e.shape.push_back(s.i64());
        e.begin = off->items[0].u64();
        e.end = off->items[1].u64();
        if (e.end < e.begin || e.end > data_bytes) {
            err = "safetensors entry '" + name + "' has out-of-range offsets";
            return false;
        }
        entries.emplace(name, std::move(e));
    }
    return true;
}

uint64_t fnv1a_step(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <typename T>
bool upload_vec(const std::vector<T>& host, T*& dev, std::string& err) {
    if (host.empty()) {
        err = "internal: empty upload buffer";
        return false;
    }
    const size_t bytes = host.size() * sizeof(T);
    if (cudaMalloc(&dev, bytes) != cudaSuccess) {
        err = "cudaMalloc failed for loop adapter tensor";
        return false;
    }
    if (cudaMemcpy(dev, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev);
        dev = nullptr;
        err = "cudaMemcpy failed for loop adapter tensor";
        return false;
    }
    return true;
}

bool get_f32_tensor(const std::vector<uint8_t>& buf, uint64_t data_base,
                    const std::map<std::string, SafeTensorEntry>& entries, const std::string& name,
                    int64_t expected_rows, int64_t expected_cols, std::vector<float>& out, std::string& err) {
    auto it = entries.find(name);
    if (it == entries.end()) {
        err = "missing tensor '" + name + "'";
        return false;
    }
    const SafeTensorEntry& e = it->second;
    if (e.dtype != "F32") {
        err = "tensor '" + name + "' must be F32, got " + e.dtype;
        return false;
    }
    if (e.shape.size() != 2 || e.shape[0] != expected_rows || e.shape[1] != expected_cols) {
        err = "tensor '" + name + "' has unexpected shape";
        return false;
    }
    const size_t n = (size_t) expected_rows * (size_t) expected_cols;
    if (e.end - e.begin != n * sizeof(float)) {
        err = "tensor '" + name + "' byte size mismatch";
        return false;
    }
    out.resize(n);
    std::memcpy(out.data(), buf.data() + data_base + e.begin, n * sizeof(float));
    return true;
}

bool get_bf16_transposed(const std::vector<uint8_t>& buf, uint64_t data_base,
                         const std::map<std::string, SafeTensorEntry>& entries, const std::string& name,
                         int64_t src_rows, int64_t src_cols, std::vector<uint16_t>& out_transposed, std::string& err) {
    auto it = entries.find(name);
    if (it == entries.end()) {
        err = "missing tensor '" + name + "'";
        return false;
    }
    const SafeTensorEntry& e = it->second;
    if (e.dtype != "BF16") {
        err = "tensor '" + name + "' must be BF16, got " + e.dtype;
        return false;
    }
    if (e.shape.size() != 2 || e.shape[0] != src_rows || e.shape[1] != src_cols) {
        err = "tensor '" + name + "' has unexpected shape";
        return false;
    }
    const size_t n = (size_t) src_rows * (size_t) src_cols;
    if (e.end - e.begin != n * sizeof(uint16_t)) {
        err = "tensor '" + name + "' byte size mismatch";
        return false;
    }
    const auto* src = reinterpret_cast<const uint16_t*>(buf.data() + data_base + e.begin);
    out_transposed.resize(n);
    // Input is [src_rows (in), src_cols (out)]; transpose to [src_cols (out), src_rows (in)] so reduction is contiguous.
    for (int64_t r = 0; r < src_rows; ++r) {
        for (int64_t c = 0; c < src_cols; ++c) {
            out_transposed[(size_t) (c * src_rows + r)] = src[(size_t) (r * src_cols + c)];
        }
    }
    return true;
}

}  // namespace

bool load_loop_adapter(const Options& o, const basalt::core::ModelGeometry& g, std::string& error) {
    LoopAdapter& la = basalt::kernels::loop_adapter();
    la.reset();
    if (o.loop_path.empty()) return true;

    if (shape_of(g) != kA3bShape || g.dense() || g.n_layers != 40 || g.qsa_interval != 4 || g.hc != 4) {
        error = "--loop requires Qwen4-35B-A3B";
        return false;
    }
    std::filesystem::path in_path(o.loop_path);
    std::filesystem::path json_path, st_path;
    std::error_code ec;
    if (std::filesystem::is_directory(in_path, ec)) {
        json_path = in_path / "loop_adapter_mlx.json";
        st_path = in_path / "loop_adapter_mlx.safetensors";
    } else {
        st_path = in_path;
        json_path = in_path.parent_path() / "loop_adapter_mlx.json";
        if (!std::filesystem::exists(json_path, ec)) {
            json_path = in_path;
            json_path.replace_extension(".json");
        }
    }

    std::vector<uint8_t> json_bytes, st_bytes;
    if (!read_file_bytes(json_path, json_bytes, error)) return false;
    if (!read_file_bytes(st_path, st_bytes, error)) return false;

    Json cfg;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(json_bytes.data()), json_bytes.size(), cfg, error)) {
        error = json_path.string() + ": " + error;
        return false;
    }
    if (!cfg.is_object()) {
        error = json_path.string() + ": root JSON must be an object";
        return false;
    }

    auto req_int = [&](const char* k, int64_t& dst) -> bool {
        const Json* v = cfg.get(k);
        if (!v || !v->is_number()) {
            error = json_path.string() + ": missing integer field '" + k + "'";
            return false;
        }
        dst = v->i64();
        return true;
    };
    auto opt_bool = [&](const char* k, bool def) -> bool {
        const Json* v = cfg.get(k);
        if (!v) return def;
        if (v->type == Json::Type::Bool) return v->b;
        return def;
    };

    auto opt_int = [&](const char* k, int64_t def) -> int64_t {
        const Json* v = cfg.get(k);
        return (v && v->is_number()) ? v->i64() : def;
    };

    int64_t num_layers = opt_int("num_layers", g.n_layers);
    int64_t hidden_size = 0, hc = 0, core_start = 0, core_end = 0, json_passes = 0,
            coda_lora_layers = opt_int("coda_lora_layers", 0), rank = opt_int("rank", 128);
    if (!req_int("hidden_size", hidden_size) || !req_int("core_start", core_start) ||
        !req_int("core_end", core_end) || !req_int("num_passes", json_passes)) {
        return false;
    }
    if (const Json* hc_v = cfg.get("hc_count"); hc_v && hc_v->is_number()) hc = hc_v->i64();
    else if (!req_int("hc", hc)) return false;

    if (num_layers != g.n_layers || hidden_size != g.n_embd || hc != g.hc) {
        error = "loop adapter geometry mismatch (expected layers=" + std::to_string(g.n_layers) +
                " hidden=" + std::to_string(g.n_embd) + " hc=" + std::to_string(g.hc) + ")";
        return false;
    }
    if (coda_lora_layers != 0) {
        error = "loop adapter with coda_lora_layers != 0 is not supported";
        return false;
    }
    if (const Json* sm = cfg.get("s_hat_mode"); sm && sm->is_string() && sm->s != "rms_match") {
        error = "unsupported s_hat_mode '" + sm->s + "' (expected 'rms_match')";
        return false;
    }
    if (const Json* ms = cfg.get("mixer_source"); ms && ms->is_string() && ms->s != "core_exit") {
        error = "unsupported mixer_source '" + ms->s + "' (expected 'core_exit')";
        return false;
    }

    if (json_passes < 2 || json_passes > 3) {
        error = "loop adapter num_passes must be 2 or 3";
        return false;
    }
    int num_passes = (int) json_passes;
    if (o.loop_depth > 0) {
        if (o.loop_depth > (int) json_passes) {
            error = "--loop-depth " + std::to_string(o.loop_depth) + " exceeds adapter num_passes (" +
                    std::to_string(json_passes) + ")";
            return false;
        }
        if (o.loop_depth < (int) json_passes) {
            basalt::log::warn("basalt loop", "--loop-depth %lld < adapter num_passes %lld; pass gates were folded for T=%lld",
                              (long long) o.loop_depth, (long long) json_passes, (long long) json_passes);
        }
        num_passes = (int) o.loop_depth;
    }

    const Json* ml = cfg.get("mixer_layers");
    if (!ml || !ml->is_array() || ml->items.empty()) {
        error = json_path.string() + ": missing mixer_layers array";
        return false;
    }
    std::vector<int64_t> mixer_layers;
    for (const Json& item : ml->items) {
        const int64_t lid = item.i64();
        if (lid < core_start || lid >= core_end) {
            error = "mixer layer " + std::to_string(lid) + " outside core [" + std::to_string(core_start) + "," +
                    std::to_string(core_end) + ")";
            return false;
        }
        if (std::find(mixer_layers.begin(), mixer_layers.end(), lid) != mixer_layers.end()) {
            error = "duplicate loop mixer layer " + std::to_string(lid);
            return false;
        }
        mixer_layers.push_back(lid);
    }

    const bool delta_rms_match = opt_bool("delta_rms_match", true);
    const bool sushi_compat = opt_bool("sushi_compat", false);

    std::map<std::string, SafeTensorEntry> entries;
    uint64_t data_base = 0;
    if (!parse_safetensors(st_bytes, entries, data_base, error)) return false;

    // Infer rank from workspace_entry.entry_a_t [2*D, rank] if not explicitly in JSON.
    if (auto it = entries.find("workspace_entry.entry_a_t"); it != entries.end() && it->second.shape.size() == 2) {
        rank = it->second.shape[1];
    }
    if (rank <= 0 || rank > hc * hidden_size || (rank % 2) != 0) {
        error = "invalid loop adapter rank " + std::to_string(rank);
        return false;
    }

    const int64_t D = hc * hidden_size;
    std::vector<basalt::kernels::LoopStep> steps;
    int64_t n_gdn_virt = 0, n_qsa_virt = 0;
    if (!LoopAdapter::build_schedule(g.n_layers, g.qsa_interval, core_start, core_end, num_passes, mixer_layers,
                                     steps, n_gdn_virt, n_qsa_virt, error)) {
        return false;
    }

    la.core_start_ = core_start;
    la.core_end_ = core_end;
    la.num_passes_ = num_passes;
    la.hc_ = hc;
    la.hidden_size_ = hidden_size;
    la.rank_ = rank;
    la.delta_rms_match_ = delta_rms_match;
    la.sushi_compat_ = sushi_compat;
    la.loopcd_omega_ = o.loopcd_omega;
    la.loopcd_ref_penult_ = (o.loopcd_ref == "penult");
    la.loopcd_outlier_thresh_ = o.loopcd_outlier_thresh;
    la.mixer_layers_ = mixer_layers;
    la.mixer_map_.assign((size_t) g.n_layers, -1);
    for (size_t i = 0; i < mixer_layers.size(); ++i) la.mixer_map_[(size_t) mixer_layers[i]] = (int) i;
    la.steps_ = std::move(steps);
    la.n_gdn_virt_ = n_gdn_virt;
    la.n_qsa_virt_ = n_qsa_virt;

    auto fail = [&](const std::string& msg) -> bool {
        la.reset();
        error = msg;
        return false;
    };

    std::vector<float> fbuf;
    std::vector<uint16_t> ubuf;

    if (!get_f32_tensor(st_bytes, data_base, entries, "workspace_entry.norm_a.weight", hc, hidden_size, fbuf, error) ||
        !upload_vec(fbuf, la.d_entry_norm_a, error)) return fail(error);
    if (!get_f32_tensor(st_bytes, data_base, entries, "workspace_entry.norm_s.weight", hc, hidden_size, fbuf, error) ||
        !upload_vec(fbuf, la.d_entry_norm_s, error)) return fail(error);
    if (!get_bf16_transposed(st_bytes, data_base, entries, "workspace_entry.entry_a_t", 2 * D, rank, ubuf, error) ||
        !upload_vec(ubuf, la.d_entry_a, error)) return fail(error);
    if (!get_bf16_transposed(st_bytes, data_base, entries, "workspace_entry.entry_b_t", rank, D, ubuf, error) ||
        !upload_vec(ubuf, la.d_entry_b, error)) return fail(error);

    la.d_entry_gs_tanh.assign((size_t) num_passes, nullptr);
    la.d_entry_gm_eff.assign((size_t) num_passes, nullptr);
    for (int p = 1; p < num_passes; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
        if (!get_f32_tensor(st_bytes, data_base, entries, pfx + "gs_tanh", hc, hidden_size, fbuf, error) ||
            !upload_vec(fbuf, la.d_entry_gs_tanh[(size_t) p], error)) return fail(error);

        const std::string gm_tanh_name = pfx + "gm_tanh";
        const std::string gm_raw_name = pfx + "gm";
        if (entries.count(gm_tanh_name)) {
            if (!get_f32_tensor(st_bytes, data_base, entries, gm_tanh_name, hc, hidden_size, fbuf, error))
                return fail(error);
        } else {
            if (!get_f32_tensor(st_bytes, data_base, entries, gm_raw_name, hc, hidden_size, fbuf, error))
                return fail(error);
            if (!sushi_compat) {
                for (float& v : fbuf) v = std::tanh(v);
            }
        }
        if (!upload_vec(fbuf, la.d_entry_gm_eff[(size_t) p], error)) return fail(error);
    }

    const size_t M = mixer_layers.size();
    la.d_mix_norm.assign(M, nullptr);
    la.d_mix_a.assign(M, nullptr);
    la.d_mix_b.assign(M, nullptr);
    la.d_mix_gamma_eff.assign((size_t) num_passes, std::vector<float*>(M, nullptr));
    la.d_mix_one_plus_dkappa_eff.assign((size_t) num_passes, std::vector<float*>(M, nullptr));

    for (size_t mi = 0; mi < M; ++mi) {
        const std::string mpfx = "mixer." + std::to_string(mixer_layers[mi]) + ".";
        if (!get_f32_tensor(st_bytes, data_base, entries, mpfx + "norm.weight", hc, hidden_size, fbuf, error) ||
            !upload_vec(fbuf, la.d_mix_norm[mi], error)) return fail(error);
        if (!get_bf16_transposed(st_bytes, data_base, entries, mpfx + "mix_a_t", D, rank, ubuf, error) ||
            !upload_vec(ubuf, la.d_mix_a[mi], error)) return fail(error);
        if (!get_bf16_transposed(st_bytes, data_base, entries, mpfx + "mix_b_t", rank, D, ubuf, error) ||
            !upload_vec(ubuf, la.d_mix_b[mi], error)) return fail(error);

        for (int p = 1; p < num_passes; ++p) {
            const std::string ppfx = "pass." + std::to_string(p) + "." + mpfx;
            const std::string g_tanh = ppfx + "gamma_tanh";
            const std::string g_raw = ppfx + "gamma";
            if (entries.count(g_tanh)) {
                if (!get_f32_tensor(st_bytes, data_base, entries, g_tanh, hc, hidden_size, fbuf, error))
                    return fail(error);
            } else {
                if (!get_f32_tensor(st_bytes, data_base, entries, g_raw, hc, hidden_size, fbuf, error))
                    return fail(error);
                if (!sushi_compat) {
                    for (float& v : fbuf) v = std::tanh(v);
                }
            }
            if (!upload_vec(fbuf, la.d_mix_gamma_eff[(size_t) p][mi], error)) return fail(error);

            const std::string k_tanh = ppfx + "one_plus_dkappa_tanh";
            const std::string k_raw = ppfx + "one_plus_dkappa";
            if (entries.count(k_tanh)) {
                if (!get_f32_tensor(st_bytes, data_base, entries, k_tanh, hc, hidden_size, fbuf, error))
                    return fail(error);
            } else {
                if (!get_f32_tensor(st_bytes, data_base, entries, k_raw, hc, hidden_size, fbuf, error))
                    return fail(error);
                if (!sushi_compat) {
                    for (float& v : fbuf) v = 1.0f + std::tanh(v);
                }
            }
            if (!upload_vec(fbuf, la.d_mix_one_plus_dkappa_eff[(size_t) p][mi], error)) return fail(error);
        }
    }

    uint64_t h = 14695981039346656037ull;
    // The same tensor bytes can run with different core bounds, mixer locations or normalization.
    h = fnv1a_step(h, json_bytes.data(), json_bytes.size());
    h = fnv1a_step(h, st_bytes.data(), st_bytes.size());
    h = fnv1a_step(h, &num_passes, sizeof(num_passes));
    h = fnv1a_step(h, &la.loopcd_omega_, sizeof(la.loopcd_omega_));
    h = fnv1a_step(h, &la.loopcd_ref_penult_, sizeof(la.loopcd_ref_penult_));
    h = fnv1a_step(h, &la.loopcd_outlier_thresh_, sizeof(la.loopcd_outlier_thresh_));
    la.digest_ = h;
    la.loaded_ = true;

    basalt::log::info("basalt loop", "loaded %s: core=[%lld,%lld) T=%d (%lld virtual steps: %lld GDN, %lld QSA), "
                      "rank=%lld delta_rms_match=%d sushi_compat=%d loopcd_omega=%.3g (%s)",
                      st_path.string().c_str(), (long long) core_start, (long long) core_end, num_passes,
                      (long long) la.n_steps(), (long long) n_gdn_virt, (long long) n_qsa_virt, (long long) rank,
                      delta_rms_match ? 1 : 0, sushi_compat ? 1 : 0, (double) la.loopcd_omega_,
                      la.loopcd_ref_penult_ ? "penult" : "first");
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
