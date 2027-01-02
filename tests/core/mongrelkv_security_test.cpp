// tests/core/mongrelkv_security_test.cpp - Adversarial path confinement, symlink, manifest, HMAC,
// TOCTOU, cache-salt escaping, large .raw sidecar, and hybrid MHSP envelope cross-check tests.
#include "mongrelkv_test_support.hpp"

#include <cstring>

namespace basalt::mongrelkv_test {

using namespace basalt::core;

void test_security_adversarial(const fs::path& conf_dir) {
    const fs::path tmp = fs::temp_directory_path() / "basalt_mongrelkv_sec_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path allowed = tmp / "allowed";
    const fs::path outside = tmp / "outside";
    fs::create_directories(allowed / "sub");
    fs::create_directories(outside);

    std::vector<uint8_t> valid_mkkv;
    MK_CHECK(read_all_bytes(conf_dir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", valid_mkkv),
             "read mkkv_v2_mixed_l23q8_restq4.mkkv");
    const fs::path good_page = allowed / "good.mkkv";
    write_all_bytes(good_page, valid_mkkv.data(), valid_mkkv.size());
    const fs::path out_page = outside / "secret.mkkv";
    write_all_bytes(out_page, valid_mkkv.data(), valid_mkkv.size());

    // 1. Disabled by default (empty allowlist)
    {
        MongrelKvConfig cfg;
        MongrelKvRequest req;
        req.page_path = "good.mkkv";
        StagedMongrelKv staged;
        std::string err;
        MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "empty allowlist must fail closed");
    }

    // 2. Inline disabled by default; opt-in bounded works
    {
        MongrelKvConfig cfg;
        MongrelKvRequest req;
        req.inline_b64 = b64_encode(valid_mkkv);
        StagedMongrelKv staged;
        std::string err;
        MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "inline must fail closed when disabled");

        cfg.allow_inline = true;
        MK_CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "opt-in inline failed: " + err);
        MK_CHECK(staged.mkkv.n_tokens > 0, "inline staged tokens");
    }

    // 3. Traversal, absolute path, NUL byte, directory
    {
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        StagedMongrelKv staged;
        std::string err;
        for (const std::string& bad : {std::string("../outside/secret.mkkv"), out_page.string(),
                                       std::string("good.mkkv\0extra", 15), std::string("sub")}) {
            MongrelKvRequest req;
            req.page_path = bad;
            MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "adversarial path must fail closed");
        }
    }

    // 4. Leaf symlink and intermediate directory symlink
    {
        const fs::path leaf_sym = allowed / "leaf_sym.mkkv";
        const fs::path dir_sym = allowed / "dir_sym";
        std::error_code leaf_ec, dir_ec;
        fs::create_symlink(out_page, leaf_sym, leaf_ec);
        fs::create_directory_symlink(outside, dir_sym, dir_ec);
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        StagedMongrelKv staged;
        std::string err;
        if (!leaf_ec) {
            MongrelKvRequest r1;
            r1.page_path = "leaf_sym.mkkv";
            MK_CHECK(!mongrelkv_load_and_stage(cfg, r1, staged, err), "leaf symlink must fail closed");
        }
        if (!dir_ec) {
            MongrelKvRequest r2;
            r2.page_path = "dir_sym/secret.mkkv";
            MK_CHECK(!mongrelkv_load_and_stage(cfg, r2, staged, err), "intermediate dir symlink must fail closed");
        }
    }

    // 5. Optional POSIX FIFO non-blocking test (when supplied via MONGRELKV_TEST_FIFO)
    if (const char* fifo_env = std::getenv("MONGRELKV_TEST_FIFO"); fifo_env != nullptr && fifo_env[0] != '\0') {
        fs::path fp(fifo_env);
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(fp.parent_path().string());
        MongrelKvRequest req;
        req.page_path = fp.filename().string();
        StagedMongrelKv staged;
        std::string err;
        MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "POSIX FIFO must fail closed non-blocking");
    }

    // 6. Manifest-less provenance bypass & strict boolean is_oscar_rv_folded & enable_thinking
    {
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "good.mkkv";
        req.expected_system_prompt_sha256 = std::string(64, 'a');
        StagedMongrelKv staged;
        std::string err;
        MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "manifest-less system_prompt_sha256 must fail closed");

        MongrelKvBaseFingerprint parsed_bfp;
        MK_CHECK(!mongrelkv_parse_base_fingerprint_json(
                     "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" +
                         std::string(64, 'b') + "\",\"is_oscar_rv_folded\":\"false\"}",
                     parsed_bfp, err),
                 "string is_oscar_rv_folded must fail closed");

        auto make_canon_mf = [](const std::string& extra_fields, const std::string& chash = "",
                                const std::string& csum = "") {
            std::string s =
                "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
                "\"valid_to_ts\":1900000000,\"content_hash\":\"" + chash + "\",\"source_byte_ranges\":[[0,1]],"
                "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
                "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
                "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
                "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
                "\"position_contract\":\"rope_delta\",\"payload_reference\":\"bigraw.mkkv\","
                "\"checksum\":\"" + csum + "\"";
            if (!extra_fields.empty()) s += "," + extra_fields;
            s += "}";
            return s;
        };

        MongrelKvManifest parsed_m;
        MK_CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":true"), parsed_m, err),
                 "enable_thinking=true must fail closed");
        MK_CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":1"), parsed_m, err),
                 "enable_thinking=1 must fail closed");
        MK_CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":\"false\""), parsed_m, err),
                 "enable_thinking=\"false\" must fail closed");
        MK_CHECK(!mongrelkv_parse_manifest_json(
                     make_canon_mf("\"enable_thinking\":false,\"enable_thinking\":false"), parsed_m, err),
                 "duplicate JSON keys must fail closed");
        MK_CHECK(!mongrelkv_parse_manifest_json(
                     make_canon_mf("\"vo_basis_sha256\":\"" + std::string(64, 'c') + "\""), parsed_m, err),
                 "unsigned top-level vo_basis_sha256 alias must fail closed");
        MK_CHECK(mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":false"), parsed_m, err),
                 "canonical enable_thinking=false should pass: " + err);
    }

    // 7. TOCTOU SHA-256 / CRC32 mismatch
    {
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "good.mkkv";
        req.expected_sha256_hex = std::string(64, '0');
        StagedMongrelKv staged;
        std::string err;
        MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "wrong expected_sha256 must fail closed");
        req.expected_sha256_hex.clear();
        req.expected_crc32 = 0xdeadbeefu;
        MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "wrong expected_crc32 must fail closed");
    }

    // 8. Prefix-cache salt formula & escaping (spec/SECURITY.md §5)
    {
        MK_CHECK(mongrelkv_escape_standard_cache_salt("tenant-a") == "tenant-a", "ordinary salt unchanged");
        MK_CHECK(mongrelkv_escape_standard_cache_salt("mongrelkv:deadbeef") == "standard:mongrelkv:deadbeef",
                 "caller mongrelkv: prefix must be escaped");
        const std::string s1 = mongrelkv_compute_cache_salt("t1", 0, std::string(64, '1'), std::string(64, '2'),
                                                            {std::string(64, '3')});
        const std::string s2 = mongrelkv_compute_cache_salt("t2", 0, std::string(64, '1'), std::string(64, '2'),
                                                            {std::string(64, '3')});
        const std::string s3 = mongrelkv_compute_cache_salt("t1", 16, std::string(64, '1'), std::string(64, '2'),
                                                            {std::string(64, '3')});
        MK_CHECK(s1.rfind("mongrelkv:", 0) == 0 && s1.size() == 74, "salt format");
        MK_CHECK(s1 != s2 && s1 != s3, "salt domain separation across tenant and pos_offset");
    }

    // 9. > 4 MiB .raw sidecar must succeed under page byte ceiling (not capped at 4 MiB manifest limit)
    {
        const fs::path big_page = allowed / "bigraw.mkkv";
        const fs::path big_raw = allowed / "bigraw.raw";
        const fs::path big_mf = allowed / "bigraw.manifest.json";
        write_all_bytes(big_page, valid_mkkv.data(), valid_mkkv.size());
        std::vector<uint8_t> raw5m(5u * 1024u * 1024u, 0x5Au);
        write_all_bytes(big_raw, raw5m.data(), raw5m.size());
        const std::string raw_sha = sha256_hex(raw5m.data(), raw5m.size());
        uint8_t comb_dig[32] = {};
        MK_CHECK(mk_combined_page_checksum(raw5m.data(), raw5m.size(), valid_mkkv.data(), valid_mkkv.size(), comb_dig) ==
                     MK_OK,
                 "combined checksum for 5 MiB .raw");
        const std::string comb_hex = to_hex_lower(comb_dig, 32);
        write_text(big_mf,
                   "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                   "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
                   "\"valid_to_ts\":1900000000,\"content_hash\":\"" + raw_sha + "\",\"source_byte_ranges\":[[0,1]],"
                   "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
                   "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
                   "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
                   "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
                   "\"position_contract\":\"rope_delta\",\"payload_reference\":\"bigraw.mkkv\","
                   "\"checksum\":\"" + comb_hex + "\",\"enable_thinking\":false}");
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "bigraw.mkkv";
        req.manifest_path = "bigraw.manifest.json";
        StagedMongrelKv staged;
        std::string err;
        MK_CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "5 MiB .raw sidecar must load: " + err);
    }

    // 10. Hybrid MHSP envelope <-> manifest cross-check
    {
        std::vector<uint8_t> mhsp_raw;
        MK_CHECK(read_all_bytes(conf_dir / "positive/mhsp_v1.mhsp", mhsp_raw), "read mhsp_v1.mhsp");
        const fs::path h_page = allowed / "hyb.mhsp";
        const fs::path h_raw = allowed / "hyb.raw";
        const fs::path h_mf = allowed / "hyb.manifest.json";
        write_all_bytes(h_page, mhsp_raw.data(), mhsp_raw.size());
        const std::string raw_txt = "hybrid-test-raw";
        write_text(h_raw, raw_txt);
        const std::string raw_sha = sha256_hex(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size());
        uint8_t comb_dig[32] = {};
        MK_CHECK(mk_combined_page_checksum(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size(),
                                           mhsp_raw.data(), mhsp_raw.size(), comb_dig) == MK_OK,
                 "hybrid combined checksum");
        const std::string comb_hex = to_hex_lower(comb_dig, 32);
        const std::string mfp = "1112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f30";
        const std::string tfp = "22232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f4041";
        const std::string afp = "333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152";
        const std::string psha = "a63d1c7c4e13a50a775009d430fbd9b87ac07fc27f933dac9395da814ce64a5a";
        auto make_hyb_mf = [&](int n_pos, const std::string& fam, const std::string& model_fp, int origin) {
            return "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                   "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
                   "\"valid_to_ts\":1900000000,\"content_hash\":\"" + raw_sha + "\",\"source_byte_ranges\":[[0,1]],"
                   "\"tokenizer_fingerprint\":\"" + tfp + "\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
                   "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"qwen4_hybrid_state\","
                   "\"model_fingerprint\":\"" + model_fp + "\",\"adapter_fingerprint\":\"" + afp + "\","
                   "\"layer_set\":[0,1],\"shape\":[1,1,1],\"dtype\":\"f16\",\"quantization\":\"fp32\","
                   "\"position_contract\":\"hybrid_prefix_v1\",\"payload_reference\":\"hyb.mhsp\","
                   "\"checksum\":\"" + comb_hex + "\",\"manifest_schema\":2,\"ordered_revisions\":[],"
                   "\"prefix_token_sha256\":\"" + psha + "\",\"n_pos\":" + std::to_string(n_pos) +
                   ",\"tmax\":64,\"enable_thinking\":false,\"separator\":\"\\n\",\"family\":\"" + fam +
                   "\",\"question_sha256\":null,\"rank0_chunk_id\":\"c0\",\"constituent_memory_ids\":[1],"
                   "\"captured_token_origin\":" + std::to_string(origin) + "}";
        };

        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "hyb.mhsp";
        req.manifest_path = "hyb.manifest.json";

        write_text(h_mf, make_hyb_mf(4, "qwen4", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            MK_CHECK(mongrelkv_load_and_stage(cfg, req, staged, err),
                     "valid canonical hybrid MHSP manifest must load: " + err);
            MK_CHECK(staged.format == MK_FORMAT_MHSP, "expected MHSP format");
        }
        write_text(h_mf, make_hyb_mf(99, "qwen4", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                     "hybrid manifest n_pos mismatch MUST fail closed");
        }
        write_text(h_mf, make_hyb_mf(4, "cascade", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                     "hybrid manifest family mismatch MUST fail closed");
        }
        write_text(h_mf, make_hyb_mf(4, "qwen4", std::string(64, 'f'), 0));
        {
            StagedMongrelKv staged;
            std::string err;
            MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                     "hybrid manifest model_fingerprint mismatch MUST fail closed");
        }
        write_text(h_mf, make_hyb_mf(4, "qwen4", mfp, 8));
        {
            StagedMongrelKv staged;
            std::string err;
            MK_CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                     "hybrid manifest non-zero captured_token_origin MUST fail closed");
        }
        write_text(h_mf, make_hyb_mf(4, "qwen4", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            MK_CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "reload valid hybrid MHSP: " + err);
            const std::vector<int32_t> good_toks = staged.mhsp.tok_hist;
            MK_CHECK(good_toks.size() == 4u, "expected 4 tok_hist tokens");

            MongrelKvRequest r_ok = req;
            r_ok.prefix_tokens = good_toks;
            r_ok.prefix_tokens.push_back(999);
            MK_CHECK(mongrelkv_load_and_stage(cfg, r_ok, staged, err), "matching MHSP prefix_tokens must succeed: " + err);

            MongrelKvRequest r_short = req;
            r_short.prefix_tokens.assign(good_toks.begin(), good_toks.begin() + 2);
            MK_CHECK(!mongrelkv_load_and_stage(cfg, r_short, staged, err), "short MHSP prefix_tokens must fail closed");

            MongrelKvRequest r_bad = req;
            r_bad.prefix_tokens = good_toks;
            r_bad.prefix_tokens[2] ^= 1;
            MK_CHECK(!mongrelkv_load_and_stage(cfg, r_bad, staged, err), "mismatched MHSP prefix_tokens must fail closed");
        }
    }

    fs::remove_all(tmp, ec);
}

}  // namespace basalt::mongrelkv_test
