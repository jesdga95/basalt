// src/core/mongrelkv.cpp - Engine-level MongrelKV fail-closed security, zero-copy wire staging,
// RoPE rebasing, and prefix-cache isolation salting backed by canonical <mongrelkv.h> (v1.2.1).
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"

#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {
namespace {

bool normalize_hex64(const std::string& in, std::string& out) {
    if (in.size() != MK_SHA256_HEX_LEN) return false;
    out.resize(MK_SHA256_HEX_LEN);
    for (size_t i = 0u; i < MK_SHA256_HEX_LEN; ++i) {
        unsigned char c = static_cast<unsigned char>(in[i]);
        if (c >= 'A' && c <= 'F') c = static_cast<unsigned char>(c - 'A' + 'a');
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        out[i] = static_cast<char>(c);
    }
    return true;
}

bool decode_mk_str_hex32(const mk_str_t& s, uint8_t out_dig[MK_SHA256_BYTES]) {
    if (!s.ptr || s.len == 0u) return false;
    size_t start = 0u, end = s.len;
    auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (start < end && is_ws(static_cast<unsigned char>(s.ptr[start]))) ++start;
    while (end > start && is_ws(static_cast<unsigned char>(s.ptr[end - 1u]))) --end;
    if ((end - start) != MK_SHA256_HEX_LEN) return false;
    std::string tmp(s.ptr + start, MK_SHA256_HEX_LEN);
    return mk_hex_decode_32(tmp.c_str(), out_dig) == MK_OK;
}

bool has_nul(const std::string& s) {
    return s.find('\0') != std::string::npos;
}

bool read_file_from_dir(const std::string& dir, const std::string& path, size_t max_bytes,
                        std::vector<uint8_t>& out, mk_status_t& st_out) {
    uint8_t* raw = nullptr;
    size_t raw_len = 0u;
    st_out = mk_read_file_confined(dir.c_str(), path.c_str(), max_bytes, &raw, &raw_len);
    if (st_out != MK_OK) {
        mk_free(raw);
        return false;
    }
    out.assign(raw, raw + raw_len);
    mk_free(raw);
    return true;
}

void split_parent_and_name(const std::string& path, std::string& dir, std::string& name) {
    const size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos) {
        dir.clear();
        name = path;
    } else if (slash == 0u) {
        dir = "/";
        name = path.substr(1u);
    } else {
        dir = path.substr(0u, slash);
        name = path.substr(slash + 1u);
    }
}

std::string mk_str_to_string(const mk_str_t& s) {
    return (s.ptr && s.len > 0u) ? std::string(s.ptr, s.len) : std::string();
}

bool manifest_from_mk(const mk_manifest_t& m, MongrelKvManifest& out, std::string& err) {
    out = {};
    if (m.has_enable_thinking) {
        if (m.enable_thinking != 0u) {
            err = "mongrelkv: manifest enable_thinking=true is forbidden";
            return false;
        }
        out.enable_thinking = false;
    }
    auto opt_hex64 = [&](const mk_str_t& s, const char* k, std::string& dst) -> bool {
        const std::string v = mk_str_to_string(s);
        if (!v.empty() && !normalize_hex64(v, dst)) {
            err = std::string("mongrelkv: invalid manifest.") + k;
            return false;
        }
        return true;
    };
    if (!opt_hex64(m.content_hash, "content_hash", out.content_hash) ||
        !opt_hex64(m.checksum, "checksum", out.checksum)) {
        return false;
    }
    if (m.has_system_prompt_sha256 &&
        !opt_hex64(m.system_prompt_sha256, "system_prompt_sha256", out.system_prompt_sha256)) {
        return false;
    }
    if (m.has_manifest_hmac_hex &&
        !opt_hex64(m.manifest_hmac_hex, "manifest_hmac_hex", out.manifest_hmac_hex)) {
        return false;
    }
    out.payload_reference = mk_str_to_string(m.payload_reference);
    if (m.has_captured_token_origin) out.captured_token_origin = static_cast<int64_t>(m.captured_token_origin);
    if (m.has_base_fingerprint) {
        if (!m.base_fingerprint.has_vo_basis_sha256 || !m.base_fingerprint.has_is_oscar_rv_folded ||
            !normalize_hex64(mk_str_to_string(m.base_fingerprint.vo_basis_sha256), out.vo_basis_sha256)) {
            err = "mongrelkv: invalid manifest.base_fingerprint provenance";
            return false;
        }
        out.is_oscar_rv_folded = m.base_fingerprint.is_oscar_rv_folded != 0u;
        out.has_base_fingerprint = true;
    }
    return true;
}

void secure_zero_bytes(void* ptr, size_t n) {
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0u; i < n; ++i) p[i] = 0u;
}

size_t resolve_effective_max_page_bytes() {
    size_t lim = kMongrelKvMaxPageBytes;
    if (mk_resolve_max_page_bytes(&lim) != MK_OK || lim == 0u) return kMongrelKvMaxPageBytes;
    return lim;
}

size_t resolve_effective_max_decoded_bytes() {
    size_t lim = MK_MAX_DECODED_BYTES;
    if (mk_resolve_max_decoded_bytes(&lim) != MK_OK || lim == 0u) return MK_MAX_DECODED_BYTES;
    return lim;
}

}  // namespace

bool mongrelkv_read_confined_multi(const std::vector<std::string>& allowed_dirs, const std::string& req_path,
                                   size_t max_bytes, std::vector<uint8_t>& out, std::string& err,
                                   std::string* matched_dir) {
    out.clear();
    if (matched_dir) matched_dir->clear();
    if (allowed_dirs.empty()) {
        err = "mongrelkv: disk loading is disabled (--enable-mongrel-kv-dir not configured)";
        return false;
    }
    if (req_path.empty() || has_nul(req_path)) {
        err = "mongrelkv: invalid or NUL-containing path";
        return false;
    }
    const size_t max_page = resolve_effective_max_page_bytes();
    if (max_bytes == 0u || max_bytes > max_page) {
        err = "mongrelkv: invalid confined read byte limit";
        return false;
    }
    mk_status_t last_st = MK_ERR_SECURITY;
    for (const std::string& dir : allowed_dirs) {
        if (dir.empty() || has_nul(dir)) continue;
        mk_status_t st = MK_OK;
        if (read_file_from_dir(dir, req_path, max_bytes, out, st)) {
            if (matched_dir) *matched_dir = dir;
            return true;
        }
        // Size limit or non-regular/symlink escape within a matched root must fail closed immediately.
        if (st == MK_ERR_SIZE_LIMIT) {
            err = "mongrelkv: file exceeds maximum allowed byte ceiling";
            return false;
        }
        last_st = st;
    }
    err = std::string("mongrelkv: confined read refused for '") + req_path + "' (" + mk_status_str(last_st) + ")";
    return false;
}

bool mongrelkv_parse_base_fingerprint_json(const std::string& json_text, MongrelKvBaseFingerprint& out,
                                           std::string& err) {
    out = {};
    mk_base_fingerprint_t bf{};
    const mk_status_t st = mk_base_fingerprint_parse(
        reinterpret_cast<const uint8_t*>(json_text.data()), json_text.size(), /*require_schema=*/1, &bf);
    if (st != MK_OK) {
        err = std::string("mongrelkv: invalid base_fingerprint JSON (") + mk_status_str(st) + ")";
        return false;
    }
    struct Guard {
        mk_base_fingerprint_t* p;
        ~Guard() { mk_base_fingerprint_free(p); }
    } guard{&bf};
    if (!bf.has_schema || !bf.has_vo_basis_sha256 || !bf.has_is_oscar_rv_folded) {
        err = "mongrelkv: base_fingerprint missing required schema, vo_basis_sha256, or is_oscar_rv_folded";
        return false;
    }
    std::string norm_vo;
    if (!normalize_hex64(mk_str_to_string(bf.vo_basis_sha256), norm_vo)) {
        err = "mongrelkv: invalid vo_basis_sha256 in base_fingerprint";
        return false;
    }
    out.schema = mk_str_to_string(bf.schema);
    out.vo_basis_sha256 = std::move(norm_vo);
    out.is_oscar_rv_folded = bf.is_oscar_rv_folded != 0u;
    return true;
}

bool mongrelkv_parse_manifest_json(const std::string& json_text, MongrelKvManifest& out, std::string& err) {
    out = {};
    mk_manifest_t m{};
    const mk_status_t st = mk_manifest_parse(
        reinterpret_cast<const uint8_t*>(json_text.data()), json_text.size(), &m);
    if (st != MK_OK) {
        err = std::string("mongrelkv: invalid manifest JSON (") + mk_status_str(st) + ")";
        return false;
    }
    struct Guard {
        mk_manifest_t* p;
        ~Guard() { mk_manifest_free(p); }
    } guard{&m};
    return manifest_from_mk(m, out, err);
}

bool mongrelkv_load_and_stage(const MongrelKvConfig& cfg, const MongrelKvRequest& req,
                              StagedMongrelKv& out, std::string& err) {
    out = {};
    if (!req.active()) {
        err = "mongrelkv: request carries neither page_path nor inline_b64";
        return false;
    }
    if (!req.page_path.empty() && !req.inline_b64.empty()) {
        err = "mongrelkv: specify either page_path or inline_b64, not both";
        return false;
    }
    if (req.pos_offset < 0 || req.pos_offset > static_cast<int64_t>(UINT32_MAX)) {
        err = "mongrelkv: pos_offset out of range";
        return false;
    }
    if (has_nul(req.tenant_id) || has_nul(req.expected_system_prompt_sha256) ||
        has_nul(req.expected_base_fingerprint_hex)) {
        err = "mongrelkv: embedded NUL byte forbidden in request metadata";
        return false;
    }

    // Load optional server-level base_fingerprint and HMAC key (fail closed on misconfiguration).
    std::string effective_expected_vo = cfg.expected_vo_basis_sha256;
    std::optional<bool> effective_expected_folded = cfg.expected_is_oscar_rv_folded;
    if (!cfg.base_fingerprint_file.empty()) {
        std::vector<uint8_t> bf_bytes;
        std::string bf_dir, bf_name;
        split_parent_and_name(cfg.base_fingerprint_file, bf_dir, bf_name);
        const std::vector<std::string> bf_roots = bf_dir.empty() ? cfg.allowed_dirs : std::vector<std::string>{bf_dir};
        if (!mongrelkv_read_confined_multi(bf_roots, bf_name, kMongrelKvMaxManifestBytes, bf_bytes, err)) return false;
        MongrelKvBaseFingerprint bf;
        if (!mongrelkv_parse_base_fingerprint_json(std::string(bf_bytes.begin(), bf_bytes.end()), bf, err)) return false;
        effective_expected_vo = bf.vo_basis_sha256;
        effective_expected_folded = bf.is_oscar_rv_folded;
    }

    std::string hmac_key = cfg.hmac_key_raw;
    if (!cfg.hmac_key_file.empty()) {
        std::vector<uint8_t> key_bytes;
        std::string kdir, kname;
        split_parent_and_name(cfg.hmac_key_file, kdir, kname);
        const std::vector<std::string> kroots = kdir.empty() ? cfg.allowed_dirs : std::vector<std::string>{kdir};
        if (!mongrelkv_read_confined_multi(kroots, kname, 65536u, key_bytes, err)) return false;
        hmac_key.assign(key_bytes.begin(), key_bytes.end());
        while (!hmac_key.empty() && (hmac_key.back() == '\n' || hmac_key.back() == '\r')) hmac_key.pop_back();
        if (hmac_key.empty()) {
            err = "mongrelkv: configured HMAC key file is empty";
            return false;
        }
    }

    const size_t max_page_bytes = resolve_effective_max_page_bytes();
    const size_t max_decoded_bytes = resolve_effective_max_decoded_bytes();

    // Step 1: Load page + sidecar bundle (single-pinned-dirfd POSIX bundle OR opt-in bounded inline payload).
    std::vector<uint8_t> raw, manifest_bytes, sidecar_raw;
    bool has_raw_sidecar = false;
    std::string matched_dir;
    if (!req.page_path.empty()) {
        if (cfg.allowed_dirs.empty()) { err = "mongrelkv: disk loading is disabled (--enable-mongrel-kv-dir not configured)"; return false; }
        if (has_nul(req.page_path)) { err = "mongrelkv: invalid or NUL-containing path"; return false; }
        mk_status_t last_st = MK_ERR_SECURITY;
        bool loaded_bundle = false;
        for (const std::string& dir : cfg.allowed_dirs) {
            if (dir.empty() || has_nul(dir)) continue;
            mk_confined_bundle_t bundle{};
            const mk_status_t bst = mk_read_confined_bundle(dir.c_str(), req.page_path.c_str(), max_page_bytes, &bundle);
            if (bst == MK_OK) {
                raw.assign(bundle.page_bytes, bundle.page_bytes + bundle.page_len);
                if (bundle.has_manifest && bundle.manifest_json && bundle.manifest_len > 0u)
                    manifest_bytes.assign(bundle.manifest_json, bundle.manifest_json + bundle.manifest_len);
                if (bundle.has_raw && bundle.raw_bytes) {
                    sidecar_raw.assign(bundle.raw_bytes, bundle.raw_bytes + bundle.raw_len);
                    has_raw_sidecar = true;
                }
                mk_confined_bundle_free(&bundle);
                matched_dir = dir;
                loaded_bundle = true;
                break;
            }
            mk_confined_bundle_free(&bundle);
            if (bst == MK_ERR_SIZE_LIMIT || bst == MK_ERR_SECURITY) {
                err = std::string("mongrelkv: confined bundle read refused (") + mk_status_str(bst) + ")";
                return false;
            }
            last_st = bst;
        }
        if (!loaded_bundle) {
            err = std::string("mongrelkv: confined read refused for '") + req.page_path + "' (" + mk_status_str(last_st) + ")";
            return false;
        }
    } else {
        if (!cfg.allow_inline) { err = "mongrelkv: inline page payloads are disabled (--mongrel-kv-allow-inline required)"; return false; }
        if (!mongrelkv_decode_base64(req.inline_b64, cfg.max_inline_bytes, raw, err)) return false;
    }

    if (!req.manifest_path.empty()) {
        manifest_bytes.clear();
        const std::vector<std::string> mroots = matched_dir.empty() ? cfg.allowed_dirs : std::vector<std::string>{matched_dir};
        if (!mongrelkv_read_confined_multi(mroots, req.manifest_path, kMongrelKvMaxManifestBytes, manifest_bytes, err)) return false;
    }

    // Step 2: Fast CRC32 + hardware SHA-256 and TOCTOU verification (once per blob).
    uint8_t sha_dig[MK_SHA256_BYTES] = {};
    if (raw.size() >= 1024u * 1024u) {
        std::string hash_err;
        (void) mongrelkv_parallel_for(
            2u, 2u,
            [&](size_t task, std::string&) -> bool {
                if (task == 0u) out.crc32 = mongrelkv_crc32(raw.data(), raw.size());
                else mongrelkv_sha256(raw.data(), raw.size(), sha_dig);
                return true;
            },
            hash_err);
    } else {
        out.crc32 = mongrelkv_crc32(raw.data(), raw.size());
        mongrelkv_sha256(raw.data(), raw.size(), sha_dig);
    }
    if (req.expected_crc32.has_value() && out.crc32 != *req.expected_crc32) {
        err = "mongrelkv: bundle verification failed (CRC32 mismatch)";
        return false;
    }
    char sha_hex[MK_SHA256_HEX_LEN + 1];
    mk_hex_encode(sha_dig, MK_SHA256_BYTES, sha_hex);
    out.page_sha256_hex = sha_hex;
    out.pos_offset = req.pos_offset;
    if (!req.expected_sha256_hex.empty()) {
        std::string norm_req_sha;
        uint8_t exp_sha_dig[MK_SHA256_BYTES];
        if (!normalize_hex64(req.expected_sha256_hex, norm_req_sha) ||
            mk_hex_decode_32(norm_req_sha.c_str(), exp_sha_dig) != MK_OK) {
            err = "mongrelkv: invalid expected page SHA-256";
            return false;
        }
        if (!mk_ct_eq(sha_dig, exp_sha_dig, MK_SHA256_BYTES)) {
            err = "mongrelkv: bundle verification failed (SHA-256 mismatch)";
            return false;
        }
    }

    // Step 3: Single-parse authenticated bundle verification and hybrid envelope <-> manifest cross-checks.
    const mk_format_t detected_fmt = mk_detect_format(raw.data(), raw.size());
    const bool is_hybrid_page = (detected_fmt == MK_FORMAT_MHSP || detected_fmt == MK_FORMAT_CHSP);
    mk_hybrid_envelope_t hyb_env{};
    if (is_hybrid_page) {
        const mk_status_t est = mk_hybrid_envelope_decode(raw.data(), raw.size(), &hyb_env);
        if (est != MK_OK) {
            err = std::string("mongrelkv: bundle verification failed (") + mk_status_str(est) + ")";
            return false;
        }
    }

    const bool need_sys = cfg.require_system_prompt_sha256 || !cfg.expected_system_prompt_sha256.empty() ||
                          !req.expected_system_prompt_sha256.empty();
    const bool need_bf = cfg.require_base_fingerprint || !effective_expected_vo.empty() ||
                         !req.expected_base_fingerprint_hex.empty() || effective_expected_folded.has_value() ||
                         req.expected_is_oscar_rv_folded.has_value();
    const bool need_manifest = !hmac_key.empty() || need_sys || need_bf;

    if (manifest_bytes.empty()) {
        if (need_manifest) {
            err = "mongrelkv: bundle verification failed (required sidecar manifest missing)";
            return false;
        }
    } else {
        mk_manifest_t parsed_mf{};
        const mk_status_t mst = mk_manifest_parse(manifest_bytes.data(), manifest_bytes.size(), &parsed_mf);
        if (mst != MK_OK) {
            err = std::string("mongrelkv: invalid manifest JSON (") + mk_status_str(mst) + ")";
            return false;
        }
        struct ManifestGuard {
            mk_manifest_t* p;
            ~ManifestGuard() { mk_manifest_free(p); }
        } mf_guard{&parsed_mf};

        if (parsed_mf.has_enable_thinking && parsed_mf.enable_thinking != 0u) {
            err = "mongrelkv: manifest enable_thinking=true is forbidden";
            return false;
        }
        if (is_hybrid_page && parsed_mf.has_captured_token_origin && parsed_mf.captured_token_origin != 0u) {
            err = "mongrelkv: hybrid manifest requires captured_token_origin == 0";
            return false;
        }
        if (!hmac_key.empty()) {
            uint8_t tag_d[MK_SHA256_BYTES] = {};
            uint8_t act_mac[MK_SHA256_BYTES] = {};
            if (!parsed_mf.has_manifest_hmac_hex || !decode_mk_str_hex32(parsed_mf.manifest_hmac_hex, tag_d)) {
                err = "mongrelkv: bundle verification failed (manifest HMAC missing or malformed)";
                return false;
            }
            uint8_t* canon = nullptr;
            size_t canon_len = 0u;
            const mk_status_t cst = mk_manifest_canonical_signing_json(&parsed_mf, &canon, &canon_len);
            if (cst != MK_OK) {
                secure_zero_bytes(tag_d, sizeof(tag_d));
                err = std::string("mongrelkv: manifest canonicalization failed (") + mk_status_str(cst) + ")";
                return false;
            }
            const mk_status_t hst = mk_hmac_sha256(reinterpret_cast<const uint8_t*>(hmac_key.data()),
                                                   hmac_key.size(), canon, canon_len, act_mac);
            mk_free(canon);
            const bool mac_ok = (hst == MK_OK) && (mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES) != 0);
            secure_zero_bytes(tag_d, sizeof(tag_d));
            secure_zero_bytes(act_mac, sizeof(act_mac));
            if (!mac_ok) {
                err = "mongrelkv: bundle verification failed (HMAC mismatch)";
                return false;
            }
        }

        const bool require_binding = !hmac_key.empty();
        const bool has_ch = parsed_mf.content_hash.len > 0u;
        const bool has_cs = parsed_mf.checksum.len > 0u;
        if (require_binding || has_ch || has_cs) {
            if (!has_raw_sidecar) {
                err = "mongrelkv: bundle verification failed (missing .raw sidecar for bound manifest)";
                return false;
            }
            if (require_binding || has_ch) {
                uint8_t exp_ch[MK_SHA256_BYTES] = {};
                uint8_t act_raw[MK_SHA256_BYTES] = {};
                if (!decode_mk_str_hex32(parsed_mf.content_hash, exp_ch)) {
                    err = "mongrelkv: bundle verification failed (invalid manifest.content_hash)";
                    return false;
                }
                mongrelkv_sha256(sidecar_raw.data(), sidecar_raw.size(), act_raw);
                if (!mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) {
                    err = "mongrelkv: bundle verification failed (.raw content_hash mismatch)";
                    return false;
                }
            }
            if (require_binding || has_cs) {
                uint8_t exp_cs[MK_SHA256_BYTES] = {};
                uint8_t act_comb[MK_SHA256_BYTES] = {};
                if (!decode_mk_str_hex32(parsed_mf.checksum, exp_cs)) {
                    err = "mongrelkv: bundle verification failed (invalid manifest.checksum)";
                    return false;
                }
                // Normative mk_combined_page_checksum: SHA256(raw || 0x01 || page)
                const uint8_t sep = 0x01u;
                MongrelKvSha256Ctx cctx;
                mongrelkv_sha256_init(cctx);
                if (!sidecar_raw.empty()) mongrelkv_sha256_update(cctx, sidecar_raw.data(), sidecar_raw.size());
                mongrelkv_sha256_update(cctx, &sep, 1u);
                if (!raw.empty()) mongrelkv_sha256_update(cctx, raw.data(), raw.size());
                mongrelkv_sha256_final(cctx, act_comb);
                if (!mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) {
                    err = "mongrelkv: bundle verification failed (combined checksum mismatch)";
                    return false;
                }
            }
        }

        // Cross-check manifest fields against binary hybrid envelope (spec/SECURITY.md §2).
        if (is_hybrid_page) {
            uint8_t m_d[MK_FINGERPRINT_BYTES] = {};
            if (parsed_mf.has_n_pos && parsed_mf.n_pos != hyb_env.n_pos) {
                err = "mongrelkv: hybrid manifest n_pos mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_tmax && parsed_mf.tmax != hyb_env.tmax) {
                err = "mongrelkv: hybrid manifest tmax mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_family) {
                const char* exp_fam = (std::memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
                const size_t exp_len = std::strlen(exp_fam);
                if (!parsed_mf.family.ptr || parsed_mf.family.len != exp_len ||
                    !mk_ct_eq(parsed_mf.family.ptr, exp_fam, exp_len)) {
                    err = "mongrelkv: hybrid manifest family mismatch with envelope";
                    return false;
                }
            }
            if (parsed_mf.model_fingerprint.len > 0u &&
                (!decode_mk_str_hex32(parsed_mf.model_fingerprint, m_d) ||
                 !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest model_fingerprint mismatch with envelope";
                return false;
            }
            if (parsed_mf.tokenizer_fingerprint.len > 0u &&
                (!decode_mk_str_hex32(parsed_mf.tokenizer_fingerprint, m_d) ||
                 !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest tokenizer_fingerprint mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_adapter_fingerprint && parsed_mf.adapter_fingerprint.len > 0u &&
                (!decode_mk_str_hex32(parsed_mf.adapter_fingerprint, m_d) ||
                 !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest adapter_fingerprint mismatch with envelope";
                return false;
            }
            if (parsed_mf.has_prefix_token_sha256 &&
                (!decode_mk_str_hex32(parsed_mf.prefix_token_sha256, m_d) ||
                 !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES))) {
                err = "mongrelkv: hybrid manifest prefix_token_sha256 mismatch with envelope";
                return false;
            }
        }

        MongrelKvManifest mf;
        if (!manifest_from_mk(parsed_mf, mf, err)) return false;
        out.manifest = std::move(mf);
    }

    // Step 4: Mandatory provenance checks (manifest-less bypass attempts MUST fail closed, spec/SECURITY.md §2).
    if (need_sys) {
        if (!out.manifest.has_value() || out.manifest->system_prompt_sha256.empty()) {
            err = "mongrelkv: missing verified manifest system_prompt_sha256 provenance";
            return false;
        }
        auto check_sys = [&](const std::string& exp_s) -> bool {
            if (exp_s.empty()) return true;
            std::string norm;
            if (!normalize_hex64(exp_s, norm) ||
                !mk_ct_eq_hex32(out.manifest->system_prompt_sha256.c_str(), norm.c_str())) {
                err = "mongrelkv: system_prompt_sha256 mismatch";
                return false;
            }
            return true;
        };
        if (!check_sys(cfg.expected_system_prompt_sha256) || !check_sys(req.expected_system_prompt_sha256)) {
            return false;
        }
    }

    if (need_bf) {
        if (!out.manifest.has_value() || !out.manifest->has_base_fingerprint) {
            err = "mongrelkv: missing verified manifest base_fingerprint provenance";
            return false;
        }
        auto check_vo = [&](const std::string& exp_v) -> bool {
            if (exp_v.empty()) return true;
            std::string norm;
            if (!normalize_hex64(exp_v, norm) ||
                !mk_ct_eq_hex32(out.manifest->vo_basis_sha256.c_str(), norm.c_str())) {
                err = "mongrelkv: base_fingerprint vo_basis_sha256 mismatch";
                return false;
            }
            return true;
        };
        if (!check_vo(effective_expected_vo) || !check_vo(req.expected_base_fingerprint_hex)) {
            return false;
        }
        if ((effective_expected_folded.has_value() &&
             out.manifest->is_oscar_rv_folded != effective_expected_folded) ||
            (req.expected_is_oscar_rv_folded.has_value() &&
             out.manifest->is_oscar_rv_folded != req.expected_is_oscar_rv_folded)) {
            err = "mongrelkv: base_fingerprint is_oscar_rv_folded mismatch";
            return false;
        }
    }

    // Step 5: Resolve canonical salt inputs (salt finalized once format is decoded below).
    const std::string salt_sys = !req.expected_system_prompt_sha256.empty()
                                     ? req.expected_system_prompt_sha256
                                     : (out.manifest ? out.manifest->system_prompt_sha256 : std::string());
    std::string salt_bf = !effective_expected_vo.empty()
                              ? effective_expected_vo
                              : (!req.expected_base_fingerprint_hex.empty()
                                     ? req.expected_base_fingerprint_hex
                                     : (out.manifest ? out.manifest->vo_basis_sha256 : std::string()));

    // Step 6: Detect wire magic and validate/stage strictly via canonical <mongrelkv.h> (v1.2.1).
    out.format = detected_fmt;
    if (out.format == MK_FORMAT_MKKV) {
        mk_mkkv_page_t page{};
        const mk_status_t pst = mk_mkkv_parse(raw.data(), raw.size(), /*strict_bolt_geometry=*/0, &page);
        if (pst != MK_OK) {
            err = std::string("mongrelkv: invalid MKKV page (") + mk_status_str(pst) + ")";
            return false;
        }
        struct PageGuard {
            mk_mkkv_page_t* p;
            ~PageGuard() { mk_mkkv_page_free(p); }
        } guard{&page};

        const bool is_mla = (page.scope == MK_SCOPE_GENERIC_MLA);
        const size_t planes = is_mla ? 1u : 2u;
        out.mkkv.version = page.version;
        out.mkkv.scope = page.scope;
        out.mkkv.n_kv_heads = page.n_kv_heads;
        out.mkkv.n_tokens = page.n_tokens;
        out.mkkv.captured_token_origin = out.manifest ? out.manifest->captured_token_origin : 0;
        out.mkkv.is_mla = is_mla;
        out.mkkv.layers.reserve(page.n_layers);

        const uint8_t* base_ptr = raw.data();
        bool any_local = false;
        size_t total_f32_bytes = 0u;
        for (size_t i = 0u; i < page.n_layers; ++i) {
            const mk_mkkv_layer_view_t& lv = page.layers[i];
            if (!lv.is_global) any_local = true;
            const uint64_t elems64 =
                static_cast<uint64_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
            if (elems64 == 0u || elems64 > max_decoded_bytes / (planes * sizeof(float))) {
                err = "mongrelkv: MKKV layer expanded FP32 size exceeds decoded ceiling";
                return false;
            }
            const size_t elems = static_cast<size_t>(elems64);
            const size_t layer_f32_bytes = elems * planes * sizeof(float);
            if (layer_f32_bytes > max_decoded_bytes - total_f32_bytes) {
                err = "mongrelkv: MKKV total expanded FP32 size exceeds decoded ceiling";
                return false;
            }
            total_f32_bytes += layer_f32_bytes;

            StagedMkkvLayer sl;
            sl.layer_id = lv.layer_id;
            sl.head_dim = lv.head_dim;
            sl.is_global = lv.is_global != 0u;
            sl.is_mla = is_mla;
            sl.quant = lv.quant;
            sl.k_data_off = lv.k_data ? static_cast<size_t>(lv.k_data - base_ptr) : 0u;
            sl.k_data_len = lv.k_data_len;
            sl.v_data_off = lv.v_data ? static_cast<size_t>(lv.v_data - base_ptr) : 0u;
            sl.v_data_len = lv.v_data_len;
            sl.k_scales_off = lv.k_scales_f16 ? static_cast<size_t>(lv.k_scales_f16 - base_ptr) : 0u;
            sl.k_scales_len = lv.k_scales_len;
            sl.v_scales_off = lv.v_scales_f16 ? static_cast<size_t>(lv.v_scales_f16 - base_ptr) : 0u;
            sl.v_scales_len = lv.v_scales_len;
            out.mkkv.layers.push_back(std::move(sl));
        }
        out.mkkv.has_local_swa_layers = any_local;
        out.mkkv.is_sparse_global_only = !any_local && page.n_layers > 0u;
        if (any_local && (req.pos_offset > 0 || out.mkkv.captured_token_origin != 0)) {
            err = "mongrelkv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0";
            return false;
        }
        out.mkkv.raw_wire = std::move(raw);
        out.cache_salt = mongrelkv_compute_cache_salt(
            req.tenant_id, static_cast<uint32_t>(req.pos_offset), salt_sys, salt_bf, {out.page_sha256_hex});
        return true;
    }

    if (out.format == MK_FORMAT_MHSP) {
        if (req.pos_offset != 0 || (out.manifest && out.manifest->captured_token_origin != 0)) {
            err = "mongrelkv: MHSP pages require pos_offset == 0 and captured_token_origin == 0";
            return false;
        }
        mk_mhsp_page_t page{};
        const mk_status_t mst = mk_mhsp_decode(raw.data(), raw.size(), &page);
        if (mst != MK_OK) {
            err = std::string("mongrelkv: invalid MHSP page (") + mk_status_str(mst) + ")";
            return false;
        }
        struct PageGuard {
            mk_mhsp_page_t* p;
            ~PageGuard() { mk_mhsp_page_free(p); }
        } guard{&page};

        if (req.expected_model_fp.has_value() && req.expected_tokenizer_fp.has_value()) {
            const uint8_t* exp_a = req.expected_adapter_fp ? req.expected_adapter_fp->data() : nullptr;
            const mk_status_t fst = mk_hybrid_envelope_verify_fingerprints(
                &page.envelope, req.expected_model_fp->data(), req.expected_tokenizer_fp->data(), exp_a);
            if (fst != MK_OK) {
                err = std::string("mongrelkv: MHSP envelope fingerprint mismatch (") + mk_status_str(fst) + ")";
                return false;
            }
        } else {
            if (req.expected_model_fp.has_value() &&
                !mk_ct_eq(page.envelope.model_fingerprint, req.expected_model_fp->data(), MK_FINGERPRINT_BYTES)) {
                err = "mongrelkv: MHSP envelope model_fingerprint mismatch";
                return false;
            }
            if (req.expected_tokenizer_fp.has_value() &&
                !mk_ct_eq(page.envelope.tokenizer_fingerprint, req.expected_tokenizer_fp->data(),
                          MK_FINGERPRINT_BYTES)) {
                err = "mongrelkv: MHSP envelope tokenizer_fingerprint mismatch";
                return false;
            }
            if (req.expected_adapter_fp.has_value() &&
                !mk_ct_eq(page.envelope.adapter_fingerprint, req.expected_adapter_fp->data(), MK_FINGERPRINT_BYTES)) {
                err = "mongrelkv: MHSP envelope adapter_fingerprint mismatch";
                return false;
            }
        }
        if (out.manifest && out.manifest->captured_token_origin != 0) {
            err = "mongrelkv: MHSP hybrid manifest requires captured_token_origin == 0";
            return false;
        }
        if (page.tok_hist_len != page.envelope.n_pos || (page.envelope.n_pos > 0u && page.tok_hist == nullptr)) {
            err = "mongrelkv: MHSP tok_hist length mismatch with envelope.n_pos";
            return false;
        }
        if (!req.prefix_tokens.empty()) {
            if (req.prefix_tokens.size() < page.envelope.n_pos ||
                (page.envelope.n_pos > 0u &&
                 std::memcmp(req.prefix_tokens.data(), page.tok_hist,
                             static_cast<size_t>(page.envelope.n_pos) * sizeof(int32_t)) != 0)) {
                err = "mongrelkv: MHSP prefix_token_sha256 mismatch";
                return false;
            }
        }

        out.mhsp.envelope = page.envelope;
        out.mhsp.header = page.header;
        out.mhsp.layers.reserve(page.n_layer_rows);
        for (size_t i = 0u; i < page.n_layer_rows; ++i) {
            const mk_mhsp_layer_t& src = page.layers[i];
            StagedMhspLayer dst;
            dst.row = src.row;
            if (src.k_bytes && src.kv_bytes_len) dst.k_bytes.assign(src.k_bytes, src.k_bytes + src.kv_bytes_len);
            if (src.v_bytes && src.kv_bytes_len) dst.v_bytes.assign(src.v_bytes, src.v_bytes + src.kv_bytes_len);
            if (src.indexer_ring && src.indexer_ring_len)
                dst.indexer_ring.assign(src.indexer_ring, src.indexer_ring + src.indexer_ring_len);
            if (src.indexer_pooled_keys && src.indexer_pooled_len)
                dst.indexer_pooled_keys.assign(src.indexer_pooled_keys,
                                               src.indexer_pooled_keys + src.indexer_pooled_len);
            if (src.gdn_conv_state && src.gdn_conv_len)
                dst.gdn_conv_state.assign(src.gdn_conv_state, src.gdn_conv_state + src.gdn_conv_len);
            if (src.gdn_state && src.gdn_state_len)
                dst.gdn_state.assign(src.gdn_state, src.gdn_state + src.gdn_state_len);
            out.mhsp.layers.push_back(std::move(dst));
        }
        if (page.ple_conv && page.ple_conv_len)
            out.mhsp.ple_conv.assign(page.ple_conv, page.ple_conv + page.ple_conv_len);
        if (page.tok_hist && page.tok_hist_len)
            out.mhsp.tok_hist.assign(page.tok_hist, page.tok_hist + page.tok_hist_len);
        if (page.last_h_nextn && page.last_h_nextn_len)
            out.mhsp.last_h_nextn.assign(page.last_h_nextn, page.last_h_nextn + page.last_h_nextn_len);
        if (salt_bf.empty()) {
            char mfp_hex[MK_SHA256_HEX_LEN + 1];
            mk_hex_encode(page.envelope.model_fingerprint, MK_FINGERPRINT_BYTES, mfp_hex);
            salt_bf = mfp_hex;
        }
        out.cache_salt = mongrelkv_compute_cache_salt(
            req.tenant_id, static_cast<uint32_t>(req.pos_offset), salt_sys, salt_bf, {out.page_sha256_hex});
        return true;
    }

    if (out.format == MK_FORMAT_CHSP) {
        mk_chsp_page_t page{};
        const mk_status_t cst = mk_chsp_decode(raw.data(), raw.size(), &page);
        if (cst != MK_OK) {
            err = std::string("mongrelkv: invalid CHSP page (") + mk_status_str(cst) + ")";
            return false;
        }
        mk_chsp_page_free(&page);
        err = "mongrelkv: unsupported architecture: CHSP (Cascade 3 Mamba-2) is not supported by Basalt";
        return false;
    }

    err = "mongrelkv: unknown or unsupported binary page magic";
    return false;
}

}  // namespace basalt::core
