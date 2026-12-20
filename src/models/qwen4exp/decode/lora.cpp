#include "basalt/models/qwen4exp/decode/lora.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#ifndef BASALT_LORA_CPU_ONLY
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

namespace basalt::models::qwen4exp {
namespace {

std::string join_path(const std::string& dir, const char* file) {
    if (dir.empty()) return file;
    size_t n = dir.size();
    while (n > 1 && (dir[n - 1] == '/' || dir[n - 1] == '\\')) --n;
    if (n == 1 && (dir[0] == '/' || dir[0] == '\\')) return dir.substr(0, 1) + file;
    return dir.substr(0, n) + "/" + file;
}

bool parse_u64_json(const basalt::core::Json& v, uint64_t& out) {
    if (v.type != basalt::core::Json::Type::Int || v.neg) return false;
    out = v.u;
    return true;
}

bool parse_i64_json(const basalt::core::Json& v, int64_t& out) {
    if (v.type != basalt::core::Json::Type::Int) return false;
    if (!v.neg && v.u > (uint64_t) INT64_MAX) return false;
    if (v.neg && v.u > (uint64_t) INT64_MAX + 1ull) return false;
    out = v.i64();
    return true;
}

bool parse_finite_json(const basalt::core::Json& v, double& out) {
    if (!v.is_number()) return false;
    out = v.num();
    return std::isfinite(out);
}

bool dtype_info(const std::string& name, LoraDtype& out, size_t& elem_bytes) {
    if (name == "BF16") { out = LoraDtype::BF16; elem_bytes = 2; return true; }
    if (name == "F16") { out = LoraDtype::F16; elem_bytes = 2; return true; }
    if (name == "F32") { out = LoraDtype::F32; elem_bytes = 4; return true; }
    return false;
}

template <class T, class Fn>
bool resolve_pattern(const std::map<std::string, T>& patterns, const std::string& module_path, Fn&& on_match) {
    size_t best_len = 0;
    T best{};
    bool matched = false;
    for (const auto& kv : patterns) {
        const std::string& pat = kv.first;
        if (pat.empty()) continue;
        const bool exact = module_path == pat;
        const bool suffix = module_path.size() > pat.size() &&
                            module_path[module_path.size() - pat.size() - 1] == '.' &&
                            module_path.compare(module_path.size() - pat.size(), pat.size(), pat) == 0;
        if ((exact || suffix) && pat.size() > best_len) {
            best_len = pat.size();
            best = kv.second;
            matched = true;
        }
    }
    if (matched) on_match(best);
    return matched;
}

bool permute_rows_if_needed(const float* src, int64_t rows, int64_t cols, LoraPerm perm,
                            const basalt::core::ModelGeometry& g, std::vector<float>& storage,
                            const float*& out_ptr, std::string& err) {
    if (perm != LoraPerm::VRows && perm != LoraPerm::ZRows) {
        out_ptr = src;
        return true;
    }
    const int64_t first = perm == LoraPerm::VRows ? 2 * g.ssm_k_heads * g.ssm_state_size : 0;
    if (rows - first != g.ssm_v_heads * g.ssm_state_size) {
        err = "LoRA GDN row permutation dimension mismatch";
        return false;
    }
    const std::vector<int64_t> idx = gdn_permute_index(rows, first, g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
    if (idx.empty()) {
        err = "LoRA GDN permutation requires valid head geometry";
        return false;
    }
    storage.resize((size_t) rows * (size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t s = idx[(size_t) r];
        std::memcpy(storage.data() + (size_t) r * (size_t) cols, src + (size_t) s * (size_t) cols,
                    (size_t) cols * sizeof(float));
    }
    out_ptr = storage.data();
    return true;
}

bool permute_cols_if_needed(const float* src, int64_t rows, int64_t cols, LoraPerm perm,
                            const basalt::core::ModelGeometry& g, std::vector<float>& storage,
                            const float*& out_ptr, std::string& err) {
    if (perm != LoraPerm::VCols) {
        out_ptr = src;
        return true;
    }
    if (cols != g.ssm_v_heads * g.ssm_state_size) {
        err = "LoRA GDN column permutation dimension mismatch";
        return false;
    }
    const std::vector<int64_t> idx = gdn_permute_index(cols, 0, g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
    if (idx.empty()) {
        err = "LoRA GDN permutation requires valid head geometry";
        return false;
    }
    storage.resize((size_t) rows * (size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float* sr = src + (size_t) r * (size_t) cols;
        float* dr = storage.data() + (size_t) r * (size_t) cols;
        for (int64_t c = 0; c < cols; ++c) dr[c] = sr[idx[(size_t) c]];
    }
    out_ptr = storage.data();
    return true;
}

struct SafeFile {
    std::FILE* f = nullptr;
    ~SafeFile() { if (f != nullptr) std::fclose(f); }
    SafeFile() = default;
    SafeFile(const SafeFile&) = delete;
    SafeFile& operator=(const SafeFile&) = delete;
};

bool read_slice_fp32_from(std::FILE* f, const std::string& path, const LoraSlice& s,
                          std::vector<uint8_t>& scratch, std::vector<float>& out, std::string& err) {
    if (f == nullptr) { err = "cannot read " + path; return false; }
    if (basalt::platform::fseek64(f, (int64_t) s.file_offset, SEEK_SET) != 0) {
        err = path + ": seek failed at offset " + std::to_string((unsigned long long) s.file_offset);
        return false;
    }
    scratch.resize((size_t) s.byte_size);
    if (s.byte_size > 0 && std::fread(scratch.data(), 1, (size_t) s.byte_size, f) != (size_t) s.byte_size) {
        err = path + ": short read of LoRA tensor payload";
        return false;
    }
    const size_t n = (size_t) s.rows * (size_t) s.cols;
    out.resize(n);
    const uint8_t* raw = scratch.data();
    for (size_t i = 0; i < n; ++i) {
        float val = 0.0f;
        if (s.dtype == LoraDtype::BF16) {
            val = basalt::bf16_to_fp32(basalt::read_u16(raw + i * 2));
        } else if (s.dtype == LoraDtype::F16) {
            val = basalt::fp16_to_fp32(basalt::read_u16(raw + i * 2));
        } else {
            std::memcpy(&val, raw + i * 4, 4);
        }
        if (!std::isfinite(val)) {
            err = path + ": non-finite value in LoRA weight tensor";
            return false;
        }
        out[i] = val;
    }
    return true;
}

bool read_safetensors_header(const std::string& path, uint64_t& data_base, uint64_t& payload_bytes,
                             basalt::core::Json& header_json, std::string& err) {
    uint64_t total_bytes = 0;
    if (!basalt::platform::file_size(path, total_bytes)) {
        err = "cannot stat " + path;
        return false;
    }
    if (total_bytes < 8) {
        err = path + ": truncated SafeTensors file";
        return false;
    }
    SafeFile sf;
    sf.f = basalt::platform::open_file_utf8(path, "rb");
    if (sf.f == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    uint8_t len_buf[8] = {};
    if (std::fread(len_buf, 1, 8, sf.f) != 8) {
        err = path + ": failed reading SafeTensors header size";
        return false;
    }
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= (uint64_t) len_buf[i] << (8 * i);
    constexpr uint64_t kMaxHeaderBytes = 64ull << 20;
    if (header_len == 0 || header_len > total_bytes - 8 || header_len > kMaxHeaderBytes) {
        err = path + ": invalid SafeTensors header length";
        return false;
    }
    std::string header_str((size_t) header_len, '\0');
    if (std::fread(&header_str[0], 1, (size_t) header_len, sf.f) != (size_t) header_len) {
        err = path + ": failed reading SafeTensors header JSON";
        return false;
    }
    if (!basalt::core::parse_json(header_str.data(), header_str.size(), header_json, err) ||
        !header_json.is_object()) {
        err = path + ": invalid SafeTensors header JSON" + (err.empty() ? "" : ": " + err);
        return false;
    }
    data_base = 8 + header_len;
    payload_bytes = total_bytes - data_base;
    return true;
}

}  // namespace

bool parse_lora_spec(const std::string& raw, LoraSpec& out, std::string& err) {
    if (raw.empty()) {
        err = "adapter path must not be empty";
        return false;
    }
    const size_t colon = raw.rfind(':');
    if (colon == std::string::npos) {
        out.dir = raw;
        out.scale = 1.0f;
        return true;
    }
    if (colon == 0) {
        err = "empty adapter directory in '" + raw + "'";
        return false;
    }
    // Any path separator after the last colon (or bare Windows `C:`) means the colon belongs to the path.
    const bool slash_after = raw.find('/', colon + 1) != std::string::npos ||
                             raw.find('\\', colon + 1) != std::string::npos;
    const bool bare_drive = colon == 1 && raw.size() == 2 && std::isalpha((unsigned char) raw[0]);
    if (slash_after || bare_drive) {
        out.dir = raw;
        out.scale = 1.0f;
        return true;
    }
    const std::string s = raw.substr(colon + 1);
    if (s.empty()) {
        err = "empty scale after ':' in '" + raw + "'";
        return false;
    }
    char* end = nullptr;
    const float sc = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(sc)) {
        err = "expected DIR[:SCALE], got '" + raw + "'";
        return false;
    }
    out.dir = raw.substr(0, colon);
    out.scale = sc;
    return true;
}

std::string strip_peft_prefix(const std::string& raw) {
    static const char* const kPrefixes[] = {
        "base_model.model.model.language_model.",
        "base_model.model.model.",
        "base_model.model.",
        "model.language_model.",
        "model.",
    };
    for (const char* p : kPrefixes) {
        const size_t len = std::strlen(p);
        if (raw.size() >= len && raw.compare(0, len, p) == 0) return raw.substr(len);
    }
    return raw;
}

bool parse_peft_tensor_key(const std::string& raw, std::string& module_path, bool& is_b,
                           std::string& adapter_name, std::string& err) {
    const std::string k = strip_peft_prefix(raw);
    if (k.find("lora_magnitude_vector") != std::string::npos) {
        err = "DoRA magnitude tensors are not supported: " + raw;
        return false;
    }
    if (k.find("lora_embedding") != std::string::npos) {
        err = "LoRA embedding tensors are not supported: " + raw;
        return false;
    }
    if (k.find("modules_to_save") != std::string::npos) {
        err = "modules_to_save tensors are not supported: " + raw;
        return false;
    }
    if (k.ends_with(".bias")) {
        err = "LoRA bias tensors are not supported: " + raw;
        return false;
    }
    if (!k.ends_with(".weight")) {
        err = "unrecognized tensor in adapter (expected .lora_A/.lora_B .weight): " + raw;
        return false;
    }
    size_t pos = k.find(".lora_A.");
    if (pos != std::string::npos) {
        is_b = false;
    } else {
        pos = k.find(".lora_B.");
        if (pos == std::string::npos) {
            err = "unrecognized tensor in adapter (missing .lora_A/.lora_B): " + raw;
            return false;
        }
        is_b = true;
    }
    module_path = k.substr(0, pos);
    if (module_path.empty()) {
        err = "empty module path in adapter tensor: " + raw;
        return false;
    }
    // Between `.lora_A.` (pos + 8) and `.weight` (k.size() - 7): either the dot was shared (mid_start == weight_start + 1)
    // meaning no adapter infix, or an infix `<adapter>` sits between mid_start and weight_start.
    const size_t mid_start = pos + 8;
    const size_t weight_start = k.size() - 7;
    if (mid_start == weight_start + 1) {
        adapter_name.clear();
        return true;
    }
    if (mid_start >= weight_start) {
        err = "malformed PEFT adapter infix in tensor key: " + raw;
        return false;
    }
    adapter_name = k.substr(mid_start, weight_start - mid_start);
    if (adapter_name.find('.') != std::string::npos) {
        err = "malformed PEFT adapter name in tensor key: " + raw;
        return false;
    }
    return true;
}

bool map_peft_module(const std::string& module_path, const basalt::core::ModelGeometry& g,
                     LoraTargetInfo& out, std::string& err) {
    if (module_path.rfind("layers.", 0) != 0) {
        err = "unsupported or unmapped LoRA target module (expected layers.<L>.<...>): " + module_path;
        return false;
    }
    const size_t dot = module_path.find('.', 7);
    if (dot == std::string::npos || dot == 7) {
        err = "malformed layer module path: " + module_path;
        return false;
    }
    int64_t layer = 0;
    for (size_t i = 7; i < dot; ++i) {
        const char ch = module_path[i];
        if (ch < '0' || ch > '9') {
            err = "invalid layer index in LoRA target: " + module_path;
            return false;
        }
        if (layer > (g.n_layers - 1) / 10 + 1) {
            layer = g.n_layers;
            break;
        }
        layer = layer * 10 + (ch - '0');
    }
    if (layer < 0 || layer >= g.n_layers) {
        err = "layer index out of range in LoRA target: " + module_path;
        return false;
    }
    const std::string sub = module_path.substr(dot + 1);
    const bool qsa = basalt::core::is_qsa_layer(g, layer);
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    out.layer = layer;

    auto set_target = [&](const char* gguf_suffix, int64_t ne0, int64_t ne1, LoraPerm perm) {
        out.gguf_name = prefix + gguf_suffix;
        out.ne0 = ne0;
        out.ne1 = ne1;
        out.perm = perm;
        return true;
    };

    if (sub == "self_attn.q_proj" || sub == "self_attn.k_proj" ||
        sub == "self_attn.v_proj" || sub == "self_attn.o_proj") {
        if (!qsa) {
            err = "QSA LoRA target on GDN layer " + std::to_string(layer) + ": " + module_path;
            return false;
        }
        if (sub == "self_attn.q_proj") return set_target("attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, LoraPerm::None);
        if (sub == "self_attn.k_proj") return set_target("attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, LoraPerm::None);
        if (sub == "self_attn.v_proj") return set_target("attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, LoraPerm::None);
        return set_target("attn_output.weight", g.n_head * g.head_dim, g.n_embd, LoraPerm::None);
    }
    if (sub == "linear_attn.in_proj_qkv" || sub == "linear_attn.in_proj_z" || sub == "linear_attn.out_proj") {
        if (qsa) {
            err = "GDN LoRA target on QSA layer " + std::to_string(layer) + ": " + module_path;
            return false;
        }
        if (sub == "linear_attn.in_proj_qkv") return set_target("attn_qkv.weight", g.n_embd, g.ssm_conv_channels, LoraPerm::VRows);
        if (sub == "linear_attn.in_proj_z") return set_target("attn_gate.weight", g.n_embd, g.ssm_value_dim, LoraPerm::ZRows);
        return set_target("ssm_out.weight", g.ssm_value_dim, g.n_embd, LoraPerm::VCols);
    }
    if (sub == "mlp.shared_expert.gate_proj" || sub == "mlp.shared_expert.up_proj" || sub == "mlp.shared_expert.down_proj") {
        if (g.dense()) {
            err = "shared_expert LoRA target on dense model without MoE: " + module_path;
            return false;
        }
        if (sub == "mlp.shared_expert.gate_proj") return set_target("ffn_gate_shexp.weight", g.n_embd, g.n_ff, LoraPerm::None);
        if (sub == "mlp.shared_expert.up_proj") return set_target("ffn_up_shexp.weight", g.n_embd, g.n_ff, LoraPerm::None);
        return set_target("ffn_down_shexp.weight", g.n_ff, g.n_embd, LoraPerm::None);
    }
    err = "unsupported or unmapped LoRA target module: " + module_path;
    return false;
}

std::vector<int64_t> gdn_permute_index(int64_t n, int64_t first, int64_t ssm_v_heads,
                                       int64_t ssm_k_heads, int64_t ssm_state_size) {
    std::vector<int64_t> idx((size_t) std::max<int64_t>(0, n), 0);
    if (n <= 0 || first < 0 || first > n || ssm_v_heads <= 0 || ssm_k_heads <= 0 ||
        ssm_state_size <= 0 || ssm_v_heads % ssm_k_heads != 0) {
        return {};
    }
    for (int64_t i = 0; i < first; ++i) idx[(size_t) i] = i;
    const int64_t ratio = ssm_v_heads / ssm_k_heads;
    const int64_t blocks = (n - first) / ssm_state_size;
    if ((n - first) % ssm_state_size != 0 || blocks != ssm_v_heads) return {};
    for (int64_t i = first; i < n; ++i) {
        const int64_t rel = i - first;
        const int64_t j = rel / ssm_state_size;
        const int64_t off = rel % ssm_state_size;
        const int64_t src_head = (j % ssm_k_heads) * ratio + (j / ssm_k_heads);
        idx[(size_t) i] = first + src_head * ssm_state_size + off;
    }
    return idx;
}

template<class Read, class Write>
static bool merge_rows(int64_t ne0, int64_t ne1, const std::vector<LoraMatrixInput>& matrices,
                       const basalt::core::ModelGeometry& g, Read read_row, Write write_row, std::string& err) {
    struct Prepared {
        const float* a = nullptr;
        const float* b = nullptr;
        int64_t rank = 0;
        float eff_scale = 0.0f;
        std::vector<float> a_storage;
        std::vector<float> b_storage;
    };
    std::vector<Prepared> prepped(matrices.size());
    for (size_t i = 0; i < matrices.size(); ++i) {
        const LoraMatrixInput& m = matrices[i];
        if (m.a == nullptr || m.b == nullptr || m.rank <= 0 || !std::isfinite(m.eff_scale)) {
            err = "LoRA merge: invalid LoRA matrix input";
            return false;
        }
        Prepared& p = prepped[i];
        p.rank = m.rank;
        p.eff_scale = m.eff_scale;
        if (!permute_cols_if_needed(m.a, m.rank, ne0, m.perm, g, p.a_storage, p.a, err) ||
            !permute_rows_if_needed(m.b, ne1, m.rank, m.perm, g, p.b_storage, p.b, err)) {
            return false;
        }
    }

    const unsigned hw = std::thread::hardware_concurrency();
    const int64_t n_threads = ne1 < 64 ? 1 : (int64_t) std::min<unsigned>(16u, std::max<unsigned>(1u, hw));
    std::atomic<bool> failed{false};

    auto worker = [&](int64_t row_lo, int64_t row_hi) {
        std::vector<float> w_row((size_t) ne0);
        std::vector<float> delta_row((size_t) ne0);
        for (int64_t r = row_lo; r < row_hi && !failed.load(std::memory_order_relaxed); ++r) {
            read_row(r, w_row);
            for (const Prepared& p : prepped) {
                std::fill(delta_row.begin(), delta_row.end(), 0.0f);
                const float* br = p.b + (size_t) r * (size_t) p.rank;
                for (int64_t k = 0; k < p.rank; ++k) {
                    const float bk = br[k];
                    if (bk == 0.0f) continue;
                    const float* ak = p.a + (size_t) k * (size_t) ne0;
                    for (int64_t c = 0; c < ne0; ++c) delta_row[(size_t) c] += bk * ak[c];
                }
                for (int64_t c = 0; c < ne0; ++c) {
                    w_row[(size_t) c] += p.eff_scale * delta_row[(size_t) c];
                }
            }
            for (int64_t c = 0; c < ne0; ++c) {
                if (!std::isfinite(w_row[(size_t) c])) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            write_row(r, w_row);
        }
    };

    if (n_threads <= 1) {
        worker(0, ne1);
    } else {
        std::vector<std::thread> threads;
        threads.reserve((size_t) n_threads - 1);
        for (int64_t t = 0; t < n_threads; ++t) {
            const int64_t r0 = t * ne1 / n_threads;
            const int64_t r1 = (t + 1) * ne1 / n_threads;
            if (t + 1 < n_threads) threads.emplace_back(worker, r0, r1);
            else worker(r0, r1);
        }
        for (auto& th : threads) th.join();
    }
    if (failed.load()) {
        err = "LoRA merge: non-finite merged weight value";
        return false;
    }
    return true;
}

bool merge_i8_rows(const uint8_t* src, int64_t ne0, int64_t ne1, const std::vector<LoraMatrixInput>& matrices,
                   const basalt::core::ModelGeometry& g, uint8_t* dst, std::string& err) {
    if (!src || !dst || ne0 <= 0 || ne1 <= 0 || ne0 > INT32_MAX || ne1 > INT32_MAX) {
        err = "invalid dense_i8 buffer or extent";
        return false;
    }
    const size_t codes = (size_t) ne0 * (size_t) ne1;
    auto read = [&](int64_t r, std::vector<float>& row) {
        float scale;
        std::memcpy(&scale, src + codes + sizeof(float) * r, sizeof(float));
        const auto* q = reinterpret_cast<const int8_t*>(src) + r * ne0;
        for (int64_t c = 0; c < ne0; ++c) row[c] = (float) q[c] * scale;
    };
    auto write = [&](int64_t r, const std::vector<float>& row) {
        float peak = 0.0f;
        for (float x : row) peak = std::max(peak, std::abs(x));
        const float scale = peak / 127.0f;
        std::memcpy(dst + codes + sizeof(float) * r, &scale, sizeof(float));
        auto* q = reinterpret_cast<int8_t*>(dst) + r * ne0;
        for (int64_t c = 0; c < ne0; ++c)
            q[c] = scale == 0 ? 0 : (int8_t) std::clamp(std::nearbyint(row[c] / scale), -127.0f, 127.0f);
    };
    return merge_rows(ne0, ne1, matrices, g, read, write, err);
}

bool merge_quantized_to_q8_0(int src_type, const uint8_t* src_bytes, int64_t ne0, int64_t ne1,
                              const std::vector<LoraMatrixInput>& matrices,
                              const basalt::core::ModelGeometry& g, uint8_t* dst_q8_0, std::string& err) {
    if (src_bytes == nullptr || dst_q8_0 == nullptr || ne0 <= 0 || ne1 <= 0) {
        err = "merge_quantized_to_q8_0: invalid buffer or extent";
        return false;
    }
    // GGUF BF16 (30) is a native MMVQ type without a CPU GGML trait.
    const bool bf16 = src_type == 30;
    const auto* src_tr = bf16 ? nullptr : ggml_get_type_traits((ggml_type) src_type);
    const auto* dst_tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if ((!bf16 && (!src_tr || !src_tr->to_float)) || !dst_tr || !dst_tr->from_float_ref) {
        err = "merge_quantized_to_q8_0: unsupported quantization type " + std::to_string(src_type);
        return false;
    }
    if (ne0 > INT32_MAX || ne1 > INT32_MAX || (!bf16 && ne0 % src_tr->blck_size != 0) ||
        ne0 % dst_tr->blck_size != 0) {
        err = "merge_quantized_to_q8_0: invalid dimensions or block alignment";
        return false;
    }
    const size_t src_row_bytes = bf16 ? (size_t) ne0 * 2 : ggml_row_size((ggml_type) src_type, ne0);
    const size_t dst_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, ne0);

    return merge_rows(ne0, ne1, matrices, g,
        [&](int64_t r, std::vector<float>& row) {
            const auto* data = src_bytes + r * src_row_bytes;
            if (bf16) basalt::dequantize_bf16(data, row.data(), (int) ne0);
            else src_tr->to_float(data, row.data(), ne0);
        },
        [&](int64_t r, const std::vector<float>& row) {
            dst_tr->from_float_ref(row.data(), dst_q8_0 + r * dst_row_bytes, ne0);
        }, err);
}

bool read_lora_slice_fp32(const std::string& path, const LoraSlice& s, std::vector<float>& out, std::string& err) {
    SafeFile sf;
    sf.f = basalt::platform::open_file_utf8(path, "rb");
    if (sf.f == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    std::vector<uint8_t> scratch;
    return read_slice_fp32_from(sf.f, path, s, scratch, out, err);
}

bool LoraPlan::open(const std::vector<LoraSpec>& specs, const basalt::core::ModelGeometry& g, std::string& err) {
    adapters_.clear();
    targets_.clear();
    target_names_.clear();
    geometry_ = g;
    if (specs.empty()) return true;

    for (size_t idx = 0; idx < specs.size(); ++idx) {
        const LoraSpec& spec = specs[idx];
        if (!std::isfinite(spec.scale)) {
            err = "LoRA scale is not finite for " + spec.dir;
            return false;
        }
        const std::string cfg_path = join_path(spec.dir, "adapter_config.json");
        std::vector<uint8_t> cfg_bytes;
        if (!basalt::core::read_range(basalt::core::FileRange(cfg_path), cfg_bytes, err)) {
            err = "cannot read " + cfg_path + ": " + err;
            return false;
        }
        basalt::core::Json cfg;
        if (!basalt::core::parse_json((const char*) cfg_bytes.data(), cfg_bytes.size(), cfg, err) ||
            !cfg.is_object()) {
            err = cfg_path + ": invalid adapter_config.json" + (err.empty() ? "" : ": " + err);
            return false;
        }
        const auto* j_peft = cfg.get("peft_type");
        if (j_peft == nullptr || !j_peft->is_string() || j_peft->s != "LORA") {
            err = cfg_path + ": expected peft_type \"LORA\"";
            return false;
        }
        const auto* j_dora = cfg.get("use_dora");
        if (j_dora != nullptr && j_dora->type == basalt::core::Json::Type::Bool && j_dora->b) {
            err = cfg_path + ": use_dora=true is not supported";
            return false;
        }
        const auto* j_qalora = cfg.get("use_qalora");
        if (j_qalora != nullptr && j_qalora->type == basalt::core::Json::Type::Bool && j_qalora->b) {
            err = cfg_path + ": use_qalora=true is not supported";
            return false;
        }
        const auto* j_bias = cfg.get("bias");
        if (j_bias != nullptr && j_bias->type != basalt::core::Json::Type::Null) {
            if (!j_bias->is_string() || j_bias->s != "none") {
                err = cfg_path + ": adapter bias != \"none\" is not supported";
                return false;
            }
        }
        const auto* j_lbias = cfg.get("lora_bias");
        if (j_lbias != nullptr && j_lbias->type == basalt::core::Json::Type::Bool && j_lbias->b) {
            err = cfg_path + ": lora_bias=true is not supported";
            return false;
        }
        const auto* j_fan = cfg.get("fan_in_fan_out");
        if (j_fan != nullptr && j_fan->type == basalt::core::Json::Type::Bool && j_fan->b) {
            err = cfg_path + ": fan_in_fan_out=true is not supported";
            return false;
        }
        const auto* j_mts = cfg.get("modules_to_save");
        if (j_mts != nullptr && j_mts->type != basalt::core::Json::Type::Null) {
            if (!j_mts->is_array() || j_mts->count > 0) {
                err = cfg_path + ": modules_to_save is not supported";
                return false;
            }
        }

        int64_t base_r = 0;
        const auto* j_r = cfg.get("r");
        if (j_r == nullptr || !parse_i64_json(*j_r, base_r) || base_r <= 0) {
            err = cfg_path + ": missing or non-positive LoRA rank 'r'";
            return false;
        }
        double base_alpha = 0.0;
        const auto* j_alpha = cfg.get("lora_alpha");
        if (j_alpha == nullptr || !parse_finite_json(*j_alpha, base_alpha)) {
            err = cfg_path + ": missing or non-finite 'lora_alpha'";
            return false;
        }
        bool use_rslora = false;
        const auto* j_rs = cfg.get("use_rslora");
        if (j_rs != nullptr && j_rs->type == basalt::core::Json::Type::Bool) use_rslora = j_rs->b;

        std::map<std::string, int64_t> rank_pattern;
        const auto* j_rp = cfg.get("rank_pattern");
        if (j_rp != nullptr && j_rp->type != basalt::core::Json::Type::Null) {
            if (!j_rp->is_object()) { err = cfg_path + ": rank_pattern must be an object"; return false; }
            for (const auto& kv : j_rp->members) {
                int64_t rv = 0;
                if (!parse_i64_json(kv.second, rv) || rv <= 0) {
                    err = cfg_path + ": invalid rank_pattern value for '" + kv.first + "'";
                    return false;
                }
                const auto key = strip_peft_prefix(kv.first);
                const auto [it, inserted] = rank_pattern.emplace(key, rv);
                if (key.empty() || (!inserted && it->second != rv)) {
                    err = cfg_path + ": empty or conflicting rank_pattern key '" + kv.first + "'";
                    return false;
                }
            }
        }

        std::map<std::string, double> alpha_pattern;
        const auto* j_ap = cfg.get("alpha_pattern");
        if (j_ap != nullptr && j_ap->type != basalt::core::Json::Type::Null) {
            if (!j_ap->is_object()) { err = cfg_path + ": alpha_pattern must be an object"; return false; }
            for (const auto& kv : j_ap->members) {
                double av = 0.0;
                if (!parse_finite_json(kv.second, av)) {
                    err = cfg_path + ": invalid alpha_pattern value for '" + kv.first + "'";
                    return false;
                }
                const auto key = strip_peft_prefix(kv.first);
                const auto [it, inserted] = alpha_pattern.emplace(key, av);
                if (key.empty() || (!inserted && it->second != av)) {
                    err = cfg_path + ": empty or conflicting alpha_pattern key '" + kv.first + "'";
                    return false;
                }
            }
        }

        const std::string st_path = join_path(spec.dir, "adapter_model.safetensors");
        uint64_t data_base = 0, payload_bytes = 0;
        basalt::core::Json header;
        if (!read_safetensors_header(st_path, data_base, payload_bytes, header, err)) return false;

        struct StPair {
            LoraTargetInfo target;
            bool has_a = false;
            bool has_b = false;
            LoraSlice a;
            LoraSlice b;
        };
        std::map<std::string, StPair> pairs;
        bool adapter_name_set = false;
        std::string seen_adapter_name;

        for (const auto& kv : header.members) {
            if (kv.first == "__metadata__") continue;
            std::string module_path, aname;
            bool is_b = false;
            if (!parse_peft_tensor_key(kv.first, module_path, is_b, aname, err)) return false;
            if (!adapter_name_set) {
                adapter_name_set = true;
                seen_adapter_name = aname;
            } else if (aname != seen_adapter_name) {
                err = st_path + ": mixed adapter names ('" + seen_adapter_name + "' vs '" + aname + "')";
                return false;
            }
            if (!kv.second.is_object()) {
                err = st_path + ": malformed header entry for " + kv.first;
                return false;
            }
            const auto* j_dt = kv.second.get("dtype");
            const auto* j_sh = kv.second.get("shape");
            const auto* j_off = kv.second.get("data_offsets");
            if (j_dt == nullptr || !j_dt->is_string() ||
                j_sh == nullptr || !j_sh->is_array() || j_sh->count != 2 || j_sh->items.size() != 2 ||
                j_off == nullptr || !j_off->is_array() || j_off->count != 2 || j_off->items.size() != 2) {
                err = st_path + ": invalid metadata for " + kv.first;
                return false;
            }
            LoraDtype dtype = LoraDtype::BF16;
            size_t elem_bytes = 0;
            if (!dtype_info(j_dt->s, dtype, elem_bytes)) {
                err = st_path + ": unsupported LoRA dtype '" + j_dt->s + "' on " + kv.first;
                return false;
            }
            int64_t rows = 0, cols = 0;
            uint64_t off0 = 0, off1 = 0;
            if (!parse_i64_json(j_sh->items[0], rows) || !parse_i64_json(j_sh->items[1], cols) ||
                rows <= 0 || cols <= 0 || rows > INT32_MAX || cols > INT32_MAX ||
                !parse_u64_json(j_off->items[0], off0) || !parse_u64_json(j_off->items[1], off1) ||
                off0 > off1 || off1 > payload_bytes) {
                err = st_path + ": invalid shape or data_offsets for " + kv.first;
                return false;
            }
            const uint64_t elems = (uint64_t) rows * (uint64_t) cols;
            if (off1 - off0 != elems * (uint64_t) elem_bytes) {
                err = st_path + ": payload byte count mismatch for " + kv.first;
                return false;
            }

            StPair& pair = pairs[module_path];
            if (!pair.has_a && !pair.has_b) {
                if (!map_peft_module(module_path, g, pair.target, err)) return false;
            }
            LoraSlice slice{data_base + off0, off1 - off0, dtype, rows, cols};
            if (is_b) {
                if (pair.has_b) { err = st_path + ": duplicate lora_B for " + module_path; return false; }
                pair.b = slice;
                pair.has_b = true;
            } else {
                if (pair.has_a) { err = st_path + ": duplicate lora_A for " + module_path; return false; }
                pair.a = slice;
                pair.has_a = true;
            }
        }
        if (pairs.empty()) {
            err = st_path + ": adapter contains zero LoRA tensors";
            return false;
        }

        LoraAdapterInfo info;
        info.dir = spec.dir;
        info.safetensors_path = st_path;
        info.cli_scale = spec.scale;
        info.r = base_r;
        info.lora_alpha = base_alpha;
        info.use_rslora = use_rslora;

        for (const auto& kv : pairs) {
            const std::string& mod = kv.first;
            const StPair& pair = kv.second;
            if (!pair.has_a || !pair.has_b) {
                err = st_path + ": unpaired LoRA matrix for " + mod;
                return false;
            }
            int64_t r_mod = base_r;
            double alpha_mod = base_alpha;
            resolve_pattern(rank_pattern, mod, [&](int64_t v) { r_mod = v; });
            resolve_pattern(alpha_pattern, mod, [&](double v) { alpha_mod = v; });

            if (pair.a.rows != r_mod || pair.b.cols != r_mod ||
                pair.a.cols != pair.target.ne0 || pair.b.rows != pair.target.ne1) {
                err = st_path + ": shape mismatch for " + mod + " (got A[" +
                      std::to_string((long long) pair.a.rows) + "," + std::to_string((long long) pair.a.cols) +
                      "], B[" + std::to_string((long long) pair.b.rows) + "," + std::to_string((long long) pair.b.cols) +
                      "], expected r=" + std::to_string((long long) r_mod) +
                      ", weight[" + std::to_string((long long) pair.target.ne1) + "," +
                      std::to_string((long long) pair.target.ne0) + "])";
                return false;
            }
            const double lora_scale = use_rslora ? (alpha_mod / std::sqrt((double) r_mod))
                                                 : (alpha_mod / (double) r_mod);
            const float eff_scale = (float) (lora_scale * (double) spec.scale);
            if (!std::isfinite(eff_scale)) {
                err = cfg_path + ": non-finite effective scale for " + mod;
                return false;
            }

            TargetEntry& dst = targets_[pair.target.gguf_name];
            dst.info = pair.target;
            dst.patches.push_back(LoraPatch{idx, r_mod, eff_scale, pair.target.perm, pair.a, pair.b});
            target_names_.insert(pair.target.gguf_name);

            ++info.tensor_count;
            if (mod.find(".self_attn.") != std::string::npos) ++info.qsa_count;
            else if (mod.find(".linear_attn.") != std::string::npos) ++info.gdn_count;
            else ++info.shexp_count;
        }
        adapters_.push_back(std::move(info));
    }
    return true;
}

#ifndef BASALT_LORA_CPU_ONLY
bool LoraPlan::apply_device(basalt::core::WeightTable& wt, const std::map<std::string, int>& src_types,
                            int device, int layer_lo, int layer_hi, std::string& err) const {
    if (adapters_.empty()) return true;
    const basalt::core::OnDevice on(device);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<SafeFile> files(adapters_.size());
    for (size_t i = 0; i < adapters_.size(); ++i) {
        files[i].f = basalt::platform::open_file_utf8(adapters_[i].safetensors_path, "rb");
        if (files[i].f == nullptr) {
            err = "cannot open " + adapters_[i].safetensors_path;
            return false;
        }
    }

    std::vector<size_t> matched(adapters_.size(), 0);
    std::vector<size_t> promoted(adapters_.size(), 0);
    std::vector<uint8_t> io_scratch;
    std::vector<uint8_t> src_host;
    std::vector<uint8_t> dst_host;

    struct LoadedMatrices {
        std::vector<float> a;
        std::vector<float> b;
    };

    for (const auto& kv : targets_) {
        const std::string& name = kv.first;
        const TargetEntry& entry = kv.second;
        if (layer_hi >= 0 && (entry.info.layer < layer_lo || entry.info.layer >= layer_hi)) continue;

        const basalt::core::WeightRef* ref = wt.find(name);
        const auto it_src = src_types.find(name);
        if (!ref || !ref->native_data || ref->ne0 != entry.info.ne0 || ref->ne1 != entry.info.ne1) {
            err = "LoRA target missing or wrong shape: " + name;
            return false;
        }
        const bool rows = ref->native_type == basalt::kernels::kNativeI8Row;
        const size_t codes = (size_t) ref->ne0 * ref->ne1;
        if (rows) {
            if (ref->i8 != ref->native_data || ref->i8_scales != static_cast<const uint8_t*>(ref->i8) + codes) {
                err = "unexpected dense_i8 scale layout: " + name;
                return false;
            }
        } else if (ref->native_type != 8 || it_src == src_types.end()) {
            err = "LoRA target is neither dense_i8 nor promoted Q8_0: " + name;
            return false;
        }
        const int src_type = rows ? ref->native_type : it_src->second;
        const size_t src_bytes = rows ? codes + sizeof(float) * ref->ne1 :
            basalt::kernels::native_mmvq_weight_bytes(src_type, (int) ref->ne0, (int) ref->ne1);
        const size_t dst_bytes = rows ? src_bytes :
            basalt::kernels::native_mmvq_weight_bytes(8, (int) ref->ne0, (int) ref->ne1);

        src_host.resize(src_bytes);
        if (const cudaError_t e = basalt::core::device_copy(src_host.data(), ref->native_data, src_bytes,
                                                            cudaMemcpyDeviceToHost); e != cudaSuccess) {
            err = "LoRA D2H copy failed for " + name + ": " + cudaGetErrorString(e);
            return false;
        }

        std::vector<LoadedMatrices> loaded(entry.patches.size());
        std::vector<LoraMatrixInput> inputs(entry.patches.size());
        for (size_t p = 0; p < entry.patches.size(); ++p) {
            const LoraPatch& patch = entry.patches[p];
            if (!read_slice_fp32_from(files[patch.adapter_index].f, adapters_[patch.adapter_index].safetensors_path,
                                      patch.a, io_scratch, loaded[p].a, err) ||
                !read_slice_fp32_from(files[patch.adapter_index].f, adapters_[patch.adapter_index].safetensors_path,
                                      patch.b, io_scratch, loaded[p].b, err)) {
                return false;
            }
            inputs[p] = LoraMatrixInput{loaded[p].a.data(), loaded[p].b.data(), patch.rank, patch.eff_scale, patch.perm};
        }

        dst_host.resize(dst_bytes);
        const bool ok = rows
            ? merge_i8_rows(src_host.data(), ref->ne0, ref->ne1, inputs, geometry_, dst_host.data(), err)
            : merge_quantized_to_q8_0(src_type, src_host.data(), ref->ne0, ref->ne1, inputs, geometry_, dst_host.data(), err);
        if (!ok) {
            err = name + ": " + err;
            return false;
        }

        if (const cudaError_t e = basalt::core::device_copy(const_cast<void*>(ref->native_data), dst_host.data(),
                                                            dst_bytes, cudaMemcpyHostToDevice); e != cudaSuccess) {
            err = "LoRA H2D copy failed for " + name + ": " + cudaGetErrorString(e);
            return false;
        }

        for (const LoraPatch& patch : entry.patches) {
            ++matched[patch.adapter_index];
            if (!rows && src_type != 8) ++promoted[patch.adapter_index];
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (size_t i = 0; i < adapters_.size(); ++i) {
        if (matched[i] == 0) continue;
        basalt::log::info("basalt lora", "%s (scale=%.4g, CUDA%d): merged %zu tensors (%zu promoted to Q8_0) in %.1f ms",
                          adapters_[i].dir.c_str(), (double) adapters_[i].cli_scale, device,
                          matched[i], promoted[i], ms);
    }
    return true;
}
#endif

}  // namespace basalt::models::qwen4exp
