// Synthetic Engram packs exercise byte geometry independently of the value width.
#include "models/hy4flash/pack.hpp"
#include "model_file_fixture.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::hy4flash;

int main() {
    basalt::core::fixture::TempDir tmp;
    const std::string geometry = R"({"block_count":1,"embedding_length":3072,"vocab_size":32,
        "expert_count":1,"expert_used_count":1,"expert_feed_forward_length":1536,
        "expert_latent_length":1536,"expert_shared_count":1,"attention.q_lora_rank":1024,
        "attention.kv_lora_rank":512,"attention.key_length_mla":256,"attention.value_length_mla":256,
        "rope.dimension_count":64,"attention.indexer.kpool":4,"attention.indexer.key_length":128,
        "attention.head_count":[8],"attention.sliding_window_pattern":[true],"attention.indexer.types":[false]})";
    const std::string meta = "{\"arch\":\"hy4flash\",\"geometry\":" + geometry + R"(,"tensors":{},
        "engram":{"type_id":6,"type":"Q5_0","rows":2,"row_values":96,"row_bytes":66,
        "bytes":132,"ple.layers":[0],"ple.layer_multipliers":[1,1,1],
        "ple.head_vocab_sizes":[1,1],"ple.head_offsets":[0,1],"ple.heads_per_ngram":1},
        "gguf_kv":{"hy_v4_flash.engram.token_map":[0,1]}})";
    int failures = 0;
    const auto test = [&](const char* name, const std::string& text, size_t bytes, bool expected, int type = 6) {
        const std::string path = basalt::core::fixture::write_model(tmp.path / "engram.basalt",
            {{"meta", text}, {"experts.layout", "0 8 8 0 1\n"}, {"experts", "x"}, {"engram", std::string(bytes, '\0')}});
        Pack pack;
        std::string err;
        const bool opened = open_pack(path, pack, err);
        const bool ok = opened == expected && (opened
            ? pack.engram.type == type && pack.engram.row_values == 96 && pack.engram.row_bytes == (type == 6 ? 66u : type == 8 ? 102u : 96u)
            : err.find("ngram") != std::string::npos);
        std::printf("%s: %s (%s)\n", name, ok ? "ok" : "FAIL", err.c_str());
        failures += !ok;
    };
    const auto replace = [](std::string s, const std::string& a, const std::string& b) {
        s.replace(s.find(a), a.size(), b);
        return s;
    };
    test("Q5_0 Engram 96 values / 66 bytes", meta, 132, true);
    std::string old = replace(meta, "\"type_id\":6", "\"type_id\":43");
    old = replace(old, "\"Q5_0\"", "\"F8_E4M3_RAW\"");
    old = replace(old, "\"row_bytes\":66", "\"row_bytes\":96");
    old = replace(old, "\"bytes\":132,", "");
    test("old E4M3 pack without optional bytes", old, 192, true, 43);
    std::string q8 = replace(meta, "\"type_id\":6", "\"type_id\":8");
    q8 = replace(q8, "\"Q5_0\"", "\"Q8_0\"");
    q8 = replace(q8, "\"row_bytes\":66", "\"row_bytes\":102");
    q8 = replace(q8, "\"bytes\":132", "\"bytes\":204");
    test("Q8_0 Engram 96 values / 102 bytes", q8, 204, true, 8);
    test("partial Q8_0 block", replace(q8, "\"row_values\":96", "\"row_values\":95"), 204, false);
    test("Q5_0 cannot be relabeled E4M3", replace(meta, "\"type_id\":6", "\"type_id\":43"), 132, false);
    test("unsupported codec", replace(meta, "\"type_id\":6", "\"type_id\":12"), 132, false);
    test("fractional codec", replace(meta, "\"type_id\":6", "\"type_id\":6.5"), 132, false);
    test("negative codec", replace(meta, "\"type_id\":6", "\"type_id\":-6"), 132, false);
    test("partial Q5_0 block", replace(meta, "\"row_values\":96", "\"row_values\":95"), 132, false);
    test("raw stride is not value width", replace(meta, "\"row_bytes\":66", "\"row_bytes\":96"), 132, false);
    test("zero row bytes", replace(meta, "\"row_bytes\":66", "\"row_bytes\":0"), 132, false);
    test("negative row bytes", replace(meta, "\"row_bytes\":66", "\"row_bytes\":-66"), 132, false);
    test("fractional row width", replace(meta, "\"row_values\":96", "\"row_values\":96.5"), 132, false);
    test("row stride narrowing overflow", replace(meta, "\"row_bytes\":66", "\"row_bytes\":4294967362"), 132, false);
    test("row width narrowing overflow", replace(meta, "\"row_values\":96", "\"row_values\":4294967392"), 132, false);
    test("zero rows", replace(meta, "\"rows\":2", "\"rows\":0"), 132, false);
    test("fractional rows", replace(meta, "\"rows\":2", "\"rows\":2.5"), 132, false);
    test("row count multiplication overflow", replace(meta, "\"rows\":2", "\"rows\":18446744073709551615"), 132, false);
    test("row ids cannot exceed uint32", replace(meta, "\"rows\":2", "\"rows\":4294967297"), 132, false);
    test("truncated section", meta, 131, false);
    test("extra section bytes", meta, 133, false);
    test("metadata byte mismatch", replace(meta, "\"bytes\":132", "\"bytes\":133"), 132, false);
    test("fractional byte count", replace(meta, "\"bytes\":132", "\"bytes\":132.5"), 132, false);
    test("head range outside table", replace(meta, "\"ple.head_offsets\":[0,1]", "\"ple.head_offsets\":[0,2]"), 132, false);
    std::printf("Engram pack failures: %d\n", failures);
    return failures ? 1 : 0;
}
