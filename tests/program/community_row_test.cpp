// tests/program/community_row_test.cpp - a community run's file: the exact row text, the id and folder, the write and its overwrite,
// and string escaping. CPU only.
//   community_row_test                    the built-in cases
//   community_row_test --apply DIR CASE [ARGS]  writes the case row, optionally overriding engine_args, and prints its path
//   community_row_test --ids FILE...      prints the id of each row file (the checker's row_id must agree); "-" reads paths from stdin
//   community_row_test --dup FILE...      prints "I J" for each row file I that has the setup of an earlier one J (the first such J),
//                                         for community_row_fix_test.py to compare with the checker; "-" reads paths from stdin
#include "basalt/program/community_row.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/host_rates.hpp"
#include "basalt_version.h"
#include "../../src/program/bench_nvml.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace basalt::program;

namespace {
int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("community_row %-56s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

CommunityRow plain_row() {
    CommunityRow r;
    r.submitter = "tester"; r.date = "2026-10-24"; r.commit = "abc1234"; r.engine_version = BASALT_VERSION; r.preset = "community-1";
    r.model = "Qwen3.8-Flash-Next"; r.kv = "int8";
    r.gpus = {{"RTX 5090", 32, 400, "5.0 x16", 55.3, 2910, 14001}, {"RTX 5060 Ti", 16, 180, "5.0 x8", 27.9, 2572, 14001}};
    r.cpu = "Test CPU 9, 16 cores";
    r.ram_gib = 64; r.ram_gbps = 78.2; r.os = "Linux"; r.quant = "NVFP4";
    r.prefill_16k_tps = 1234.5; r.prefill_64k_tps = 2345.6; r.decode_tps = 345.7;
    r.tests[0] = {400.1, 62.5, 3.2}; r.tests[1] = {500.3, 80.0, 4.1}; r.tests[2] = {300.2, 0, 0};   // prose did not draft
    r.engine_args = "--gpu 0,1 --max-context 8192 --kv int8";
    return r;
}

// quotes, a backslash, a control character, 0x7f and non-ASCII text
CommunityRow odd_row() {
    CommunityRow r = plain_row();
    r.submitter = "\xC3\x9Cn\xC3\xAF\"q\"\\\xE2\x98\x83\xE6\x97\xA5\xE6\x9C\xAC";
    r.gpus = {{"Card \"X\"\tTi", 24, 300, "", 0}};   // no link figures: the optional keys are left out
    r.cpu.clear(); r.ram_gbps = 0;
    for (CommunityTest& t : r.tests) t = CommunityTest();   // no per-test figures, no engine arguments
    r.engine_args.clear();
    r.notes = "line\nbreak \xE2\x82\xAC \x01\x7f";
    return r;
}

// the same run with some routed experts only on the file: an SSD row's placement fields
CommunityRow ssd_row() {
    CommunityRow r = plain_row();
    r.ssd_reported = true; r.ssd_experts = 5; r.ssd_experts_gib = 12.5;
    return r;
}

bool read_all(const char* path, std::string& s) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char b[4096];
    size_t n;
    while ((n = std::fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    std::fclose(f);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && (std::strcmp(argv[1], "--dup") == 0 || std::strcmp(argv[1], "--ids") == 0)) {
        std::vector<std::string> paths;
        if (argc == 3 && std::strcmp(argv[2], "-") == 0) {
            char line[4096];
            while (std::fgets(line, sizeof line, stdin)) {
                size_t len = std::strlen(line);
                while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) --len;
                if (len > 0) paths.emplace_back(line, len);
            }
        } else {
            for (int k = 2; k < argc; ++k) paths.emplace_back(argv[k]);
        }
        std::vector<CommunityRow> rows;
        for (const std::string& path : paths) {
            std::string text, err;
            rows.emplace_back();
            if (!read_all(path.c_str(), text) || !community_parse_row(text, rows.back(), err)) {
                std::printf("community_row: %s: %s\n", path.c_str(), err.c_str());
                return 1;
            }
        }
        for (size_t i = 0; i < rows.size(); ++i) {
            if (std::strcmp(argv[1], "--ids") == 0) {
                std::printf("%s\n", community_run_id(rows[i]).c_str());
                continue;
            }
            for (size_t j = 0; j < i; ++j)
                if (community_same_setup(rows[j], rows[i])) {
                    std::printf("%zu %zu\n", i, j);
                    break;
                }
        }
        return 0;
    }
    if ((argc == 4 || argc == 5) && std::strcmp(argv[1], "--apply") == 0) {
        std::string err;
        CommunityRow r = std::strcmp(argv[3], "odd") == 0   ? odd_row()
                         : std::strcmp(argv[3], "ssd") == 0 ? ssd_row()
                                                            : plain_row();
        if (argc == 5) r.engine_args = argv[4];
        CommunityEdit edit;
        if (!community_write_run(argv[2], r, err, &edit)) {
            std::printf("community_row: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s\n", edit.path.c_str());
        return 0;
    }

    {
        const std::vector<int> none;
        auto str = [](const std::vector<int>& v) { std::string t; for (int d : v) t += (t.empty() ? "" : ",") + std::to_string(d); return t; };
        check(str(engine_gpu_order(-1, none, none)) == "0", "one card");
        check(str(engine_gpu_order(1, {1}, none)) == "0,1", "two cards, one tier");
        check(str(engine_gpu_order(1, {1, 2, 3}, none)) == "0,1,2,3", "four cards, three tiers", str(engine_gpu_order(1, {1, 2, 3}, none)));
        check(str(engine_gpu_order(-1, none, {1, 2})) == "0,1,2", "layer split stages");
        check(str(engine_gpu_order(1, {1, 1, 2}, {2, 3})) == "0,1,2,3", "repeats listed once, in order");
        const auto ids = split_gpu_ids("0000:01:00.0,0000:02:00.0,0000:03:00.0,0000:04:00.0");
        check(ids.size() == 4 && ids[0] == "0000:01:00.0" && ids[3] == "0000:04:00.0", "a four-card gpus= field gives four ids");
        check(split_gpu_ids("").empty() && split_gpu_ids("a,,b,").size() == 2, "empty fields are dropped");
    }

    const std::string one =
        "{\n  \"submitter\": \"tester\",\n  \"date\": \"2026-10-24\",\n  \"commit\": \"abc1234\",\n  \"engine_version\": \"" BASALT_VERSION "\",\n"
        "  \"preset\": \"community-1\",\n  \"model\": \"Qwen3.8-Flash-Next\",\n  \"gpus\": [\n    {\n      \"name\": \"RTX 5090\",\n"
        "      \"vram_gib\": 32,\n      \"power_w\": 400,\n      \"pcie\": \"5.0 x16\",\n      \"h2d_gbps\": 55.3,\n      \"sm_mhz\": 2910,\n      \"mem_mhz\": 14001\n    },\n    {\n      \"name\": \"RTX 5060 Ti\",\n"
        "      \"vram_gib\": 16,\n      \"power_w\": 180,\n      \"pcie\": \"5.0 x8\",\n      \"h2d_gbps\": 27.9,\n      \"sm_mhz\": 2572,\n      \"mem_mhz\": 14001\n    }\n  ],\n  \"ram_gib\": 64,\n"
        "  \"cpu\": \"Test CPU 9, 16 cores\",\n  \"ram_gbps\": 78.2,\n"
        "  \"os\": \"Linux\",\n  \"quant\": \"NVFP4\",\n  \"kv\": \"int8\",\n  \"prefill_16k_tps\": 1234.5,\n"
        "  \"prefill_64k_tps\": 2345.6,\n  \"decode_tps\": 345.7,\n"
        "  \"decode_conv_tps\": 400.1,\n  \"decode_struct_tps\": 500.3,\n  \"decode_prose_tps\": 300.2,\n"
        "  \"accept_conv_pct\": 62.5,\n  \"accept_struct_pct\": 80.0,\n  \"draft_len_conv\": 3.2,\n  \"draft_len_struct\": 4.1,\n"
        "  \"engine_args\": \"--gpu 0,1 --max-context 8192 --kv int8\"\n}";
    std::string out, err;
    check(community_row_text(plain_row()) == one, "the row text", community_row_text(plain_row()));
    {
        CommunityRow r = plain_row();
        r.gpus[0].sm_mhz = 0;
        r.gpus[1].mem_mhz = -1;
        const std::string row = community_row_text(r);
        check(row.find("\"sm_mhz\"") == row.rfind("\"sm_mhz\"") && row.find("\"mem_mhz\"") == row.rfind("\"mem_mhz\"") &&
                  row.find("\"mem_mhz\": 14001") != std::string::npos && row.find("\"sm_mhz\": 2572") != std::string::npos,
              "unobserved GPU clocks omitted independently", row);
        check(community_run_id(r) == community_run_id(plain_row()), "the id ignores clock figures");
    }
    {
        CommunityRow r = plain_row();
        r.ple_io = "direct";
        const std::string row = community_row_text(r);
        check(row.find("  \"kv\": \"int8\",\n  \"ple_io\": \"direct\",\n  \"prefill_16k_tps\":") != std::string::npos,
              "ple_io is written right after kv when set", row);
        CommunityRow parsed;
        std::string perr;
        check(community_parse_row(row, parsed, perr) && parsed.ple_io == "direct", "ple_io parses back from house form", perr);
        check(community_run_id(r) == community_run_id(plain_row()) && community_same_setup(r, plain_row()),
              "ple_io does not alter the setup id");
        r.ple_io = "ram";
        check(community_row_text(r).find("  \"ple_io\": \"ram\",\n") != std::string::npos &&
                  community_run_id(r) == community_run_id(plain_row()),
              "ple_io ram serializes cleanly without altering the setup id");
    }

    check(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" &&
              sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" &&
              sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
                  "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" &&
              sha256_hex(std::string(1000, 'a')) == "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
          "sha256_hex matches the published vectors");
    {
        const CommunityRow a = plain_row();
        CommunityRow b = a, c = a, d = a;
        b.submitter = "TESTER";                    // the submitter in other case: one setup, one id
        b.kv = "fp16"; b.decode_tps = 1; b.notes = "x"; b.gpus[0].pcie = "4.0 x8";   // figures the setup does not include
        c.gpus[1].power_w = 181;                   // another power limit: another setup
        d.os = "WSL2";
        const std::string id = community_run_id(a);
        check(id.size() == 12 && id.find_first_not_of("0123456789abcdef") == std::string::npos, "the id is 12 hex digits", id);
        check(community_run_id(b) == id, "the id ignores the submitter's case and the figures");
        check(community_run_id(c) != id && community_run_id(d) != id, "another power limit or system is another id");
        check(community_model_slug("Qwen3.8-Flash-Next") == "qwen3.8-flash-next" && community_model_slug("Hy4-flash") == "hy4-flash", "model slug");
    }

    // writing a run: a file under runs/<slug>/<id>.json; the same setup again overwrites it and keeps its notes
    {
        const std::string dir = basalt::platform::temp_dir() + "/community_row_test_" + community_run_id(plain_row());
        CommunityRow r = plain_row();
        std::remove((dir + "/runs/qwen3.8-flash-next/" + community_run_id(r) + ".json").c_str());   // a leftover of an earlier run
        CommunityEdit e;
        const bool ok = community_write_run(dir, r, err, &e);
        std::string text;
        check(ok && !e.replaced && e.path == dir + "/runs/qwen3.8-flash-next/" + community_run_id(r) + ".json" && read_all(e.path.c_str(), text) &&
                  text == one + "\n", "a run is written as its own file with a final newline", err + text);
        CommunityRow back;
        check(community_parse_row(text, back, err) && back.submitter == "tester" && back.engine_version == BASALT_VERSION && back.model == "Qwen3.8-Flash-Next" && back.gpus.size() == 2 &&
                  back.gpus[1].power_w == 180 && back.ram_gib == 64 && back.cpu == "Test CPU 9, 16 cores" && back.notes.empty() &&
                  community_run_id(back) == community_run_id(r), "the file reads back to the same setup and id", err);
        r.notes = "hand \"written\"\n\x08\x0c \xE2\x82\xAC\xF0\x9F\x98\x80";
        CommunityEdit e2;
        check(community_write_run(dir, r, err, &e2) && e2.replaced && e2.notes.empty(), "overwriting a run reports it", err);
        CommunityRow again = plain_row();
        again.submitter = "TESTER"; again.decode_tps = 99.9;
        again.ram_gib = 63.8; again.gpus[0].vram_gib = 31.9;   // the file and id use whole GiB
        CommunityEdit e3;
        text.clear();
        check(community_write_run(dir, again, err, &e3) && e3.replaced && e3.notes == r.notes && e3.path == e2.path && read_all(e3.path.c_str(), text) &&
                  text.find("\"decode_tps\": 99.9") != std::string::npos && text.find("\"submitter\": \"TESTER\"") != std::string::npos &&
                  text == e3.row_text + "\n" && community_parse_row(text, back, err) && back.notes == r.notes,
              "the same setup again overwrites the file with the new figures and keeps the notes", err + text);
        again.notes = "new CLI notes";
        CommunityEdit e4;
        text.clear();
        check(community_write_run(dir, again, err, &e4) && e4.replaced && e4.notes == r.notes && read_all(e4.path.c_str(), text) &&
                  community_parse_row(text, back, err) && back.notes == "new CLI notes",
              "new notes replace earlier notes", err + text);
        std::remove(e3.path.c_str());
    }
    {
        CommunityRow x;
        const std::string bad[] = {"", "{}", "{\n  \"submitter\": \"a\"\n", "{\"submitter\": \"a\"}\n", "{\n  \"submitter\": \"a\"\n}\nextra\n",
                                   "{\n  \"submitter\": \"\\q\"\n}\n", "{\n  \"gpus\": [\n    x\n  ]\n}\n"};
        int refused = 0;
        for (const std::string& b : bad) {
            std::string e;
            refused += !community_parse_row(b, x, e) && !e.empty();
        }
        check(refused == (int) (sizeof bad / sizeof *bad), "a row not in the house form is an error with a reason");
    }

    check(json_quote("a\"b\\c\n\t\r\x01\x7f\xC3\xA9") == "\"a\\\"b\\\\c\\n\\t\\r\\u0001\x7f\xC3\xA9\"", "json_quote escapes like json.dumps",
          json_quote("a\"b\\c\n\t\r\x01\x7f\xC3\xA9"));
    check(json_quote("\b\f") == "\"\\b\\f\"", "json_quote spells backspace and form feed like json.dumps", json_quote("\b\f"));
    check(community_row_text(odd_row()).find("\"notes\": \"line\\nbreak \xE2\x82\xAC \\u0001\x7f\"\n}") != std::string::npos, "notes close the row");

    check(cpu_label("AMD Ryzen 9 9950X 16-Core Processor", 16) == "AMD Ryzen 9 9950X, 16 cores", "cpu_label: AMD name");
    check(cpu_label("13th Gen Intel(R) Core(TM) i9-13900K", 24) == "13th Gen Intel Core i9-13900K, 24 cores", "cpu_label: marks");
    check(cpu_label("Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz", 1) == "Intel Xeon Gold 6130, 1 core", "cpu_label: clock and CPU");
    check(cpu_label("AMD Ryzen Threadripper PRO 9955WX 16-Cores", 16) == "AMD Ryzen Threadripper PRO 9955WX, 16 cores",
          "cpu_label: plural cores tag");
    check(cpu_label("AMD Ryzen Threadripper PRO 7995WX 96-Cores Foo", 96) == "AMD Ryzen Threadripper PRO 7995WX Foo, 96 cores",
          "cpu_label: plural cores tag before more text");
    check(cpu_label("AMD Ryzen Threadripper PRO 7995WX 96-Cores (rev2)", 96) == "AMD Ryzen Threadripper PRO 7995WX (rev2), 96 cores",
          "cpu_label: plural cores tag before punctuation");
    check(cpu_label("Foo 16-Coresx", 16) == "Foo 16-Coresx, 16 cores", "cpu_label: tag kept when the word continues");
    check(cpu_label("Foo 16-Cores2", 16) == "Foo 16-Cores2, 16 cores", "cpu_label: tag kept when a digit follows the s");
    check(cpu_label("Intel Pentium Dual-Cores", 2) == "Intel Pentium Duals, 2 cores", "cpu_label: plural s kept without a count");
    check(cpu_label("AMD Phenom II X6 Hexa-Core", 6) == "AMD Phenom II X6 Hexa, 6 cores" &&
              cpu_label("Foo Hexa-Corex", 6) == "Foo Hexax, 6 cores", "cpu_label: tag without a count");
    check(cpu_label("", 8).empty() && cpu_label("X", 0) == "X", "cpu_label: empty name, unknown cores");

    const auto links = parse_link_rates("noise\npcie_h2d 0000:01:00.0 55.3\npcie_h2d 0000:02:00.0 bad\npcie_h2d 0000:03:00.0 27.9\n");
    check(links.size() == 2 && links[0].second == 55.3 && normalize_bus_id(links[1].first) == normalize_bus_id("00000000:03:00.0"),
          "parse_link_rates keeps the good lines, bus ids compare across domain widths");
    {
        const std::string mixed =
            "noise\n"
            "integrated 0000:0A:00.0\r\n"
            "pcie_h2d 0000:0A:00.0 59.3\n"
            "integrated 00000000:0a:00.0\n"
            "integrated 01:00.0\n"
            "integrated\n"
            "integrated   \n"
            "integrated notabus\n"
            "integrated 0000\n"
            "integrated :\n"
            "integrated ::\n"
            "integrated 0000:\n"
            "integrated :00\n"
            "integrated 0000:02:00.0 extra\n"
            "integrat 0000:03:00.0\n"
            "pcie_h2d 0000:04:00.0 27.9\n"
            "integrated 0000:04:00.0\n";
        const auto mixed_links = parse_link_rates(mixed);
        check(mixed_links.size() == 2 && mixed_links[0].second == 59.3 && mixed_links[1].second == 27.9,
              "parse_link_rates ignores integrated lines");
        const auto integ = parse_integrated_devices(mixed);
        check(integ.size() == 3 && integ[0] == normalize_bus_id("0000:0a:00.0") &&
                  integ[1] == normalize_bus_id("01:00.0") && integ[2] == normalize_bus_id("0000:04:00.0"),
              "parse_integrated_devices normalizes, deduplicates and skips malformed lines");
        check(parse_integrated_devices("pcie_h2d 0000:01:00.0 55.3\npcie_h2d 0000:02:00.0 27.9\n").empty(),
              "parse_integrated_devices is empty on discrete-only output");
        check(parse_integrated_devices("").empty(), "parse_integrated_devices is empty on empty input");
    }

    {
        struct Probe {
            bool snap_bus(const std::string& id, Nvml::Snap& gpu) const {
                if (id == "0000:03:00.0") return false;
                gpu.name = "test";
                if (id != "0000:05:00.0") gpu.vram_gib = id == "0000:04:00.0" ? 0 : 16;
                return true;
            }
        } probe;
        Hardware hw;
        check(community_power_preflight(hw, probe, 75).empty(), "an empty probe waits for the row check");
        hw.integrated = parse_integrated_devices("integrated 00000000:01:00.0\n");
        check(community_power_preflight(hw, probe, 0).find("--power-label W") != std::string::npos,
              "an integrated card needs a label even without a link rate");
        hw.h2d = {{"0000:01:00.0", 10}};
        check(community_power_preflight(hw, probe, 75).empty(), "an integrated card with a carve-out takes a label");
        hw.h2d.emplace_back("0000:02:00.0", 10);
        check(community_power_preflight(hw, probe, 75).find("0000:02:00.0") != std::string::npos,
              "a discrete second card refuses the label");
        hw.integrated.clear();
        check(community_power_preflight(hw, probe, 0).empty(), "discrete cards need no label");
        hw.h2d = {{"0000:03:00.0", 10}};
        check(community_power_preflight(hw, probe, 75).empty(), "an unread card waits for the row check");
        hw.h2d = {{"0000:04:00.0", 10}};
        check(!community_power_preflight(hw, probe, 0).empty(), "a card with no dedicated memory needs a label");
        hw.h2d = {{"0000:05:00.0", 10}};
        check(community_power_preflight(hw, probe, 0).empty(), "missing memory data waits for the row check");
    }

    // the setup rule: a row with no figure of its own matches (an old row lacks cpu), a different system does not
    {
        CommunityRow old = plain_row();
        old.submitter = "first"; old.cpu.clear();
        check(community_same_setup(old, plain_row()) == false, "same_setup: another submitter does not match");
        old.submitter = "tester";
        check(community_same_setup(old, plain_row()) && community_same_setup(plain_row(), old), "same_setup: a missing cpu matches");
        old.os = "WSL2";
        check(!community_same_setup(old, plain_row()), "same_setup: another system does not match");
    }

    // the expert placement: what community_placement_fields derives from one session's INFO words, what the writer
    // emits and how it reads back, and that placement is no part of a row's id or setup — an SSD row replaces the
    // resident row of its setup
    {
        const long long gib = 1073741824;
        auto derived = [](const std::map<std::string, std::string>& words) {
            CommunityRow r;
            community_placement_fields(words, r);
            return r;
        };
        // a tiered model with some experts on the file: the tier words give the SSD count and its GiB
        const std::map<std::string, std::string> spills = {{"expert_slots", "95"}, {"spill_experts", "8"},
                                                           {"spill_total", "100"}, {"spill_bytes", std::to_string(8 * gib)}};
        CommunityRow spill = derived(spills);
        check(spill.ssd_reported && spill.ssd_experts == 8 && spill.ssd_experts_gib == 8.0, "the tier words give the SSD count and its GiB");
        // the same model with nothing on the file; zeroed spill words a dense model emits without tier words
        const std::map<std::string, std::string> fits = {{"expert_slots", "100"}, {"spill_experts", "0"},
                                                         {"spill_total", "100"}, {"spill_bytes", "0"}};
        CommunityRow resident = derived(fits);
        check(resident.ssd_reported && resident.ssd_experts == 0 && resident.ssd_experts_gib == 0.0, "a resident run reports zero on the file");
        const std::map<std::string, std::string> dense = {{"spill_experts", "0"}, {"spill_bytes", "0"}};
        check(!derived(dense).ssd_reported, "zeroed spill words without tiers stay unreported");
        const std::map<std::string, std::string> unrelated = {{"unrelated", "1"}};
        check(!derived(unrelated).ssd_reported, "words that never appeared report nothing");

        CommunityRow r = ssd_row();
        const std::string text = community_row_text(r);
        const std::string block = ",\n  \"ssd_experts\": 5,\n  \"ssd_experts_gib\": 12.5";
        check(text.find(block) != std::string::npos && text.find(block) > text.find("\"draft_len_struct\": 4.1") &&
                  text.find("\"engine_args\"") > text.find(block),
              "the placement block follows the draft figures and precedes engine_args", text);
        CommunityRow back;
        check(community_parse_row(text, back, err) && back.ssd_experts == 5 && back.ssd_reported && back.ssd_experts_gib == 12.5 &&
                  community_run_id(back) == community_run_id(plain_row()) && community_same_setup(back, plain_row()),
              "an SSD row reads back and takes its setup's row", err);
        CommunityRow quiet = plain_row();   // resident: ssd_experts is still emitted, the gib is not
        quiet.ssd_reported = true;
        const std::string qtext = community_row_text(quiet);
        check(qtext.find("\"ssd_experts\": 0,\n  \"engine_args\"") != std::string::npos && qtext.find("ssd_experts_gib") == std::string::npos &&
                  community_run_id(quiet) == community_run_id(plain_row()),
              "a resident row says ssd_experts without gib and keeps the plain id", qtext);
        CommunityRow other = ssd_row();   // placement is no part of the id: one setup, one file, whatever the count
        other.ssd_experts = 80; other.ssd_experts_gib = 96.0;
        check(community_run_id(other) == community_run_id(r) && community_run_id(other) == community_run_id(plain_row()) &&
                  community_same_setup(other, r), "rows of one setup share an id whatever their spill counts");
        // a small spill keeps three decimals: one decimal would round 16 MiB to 0.0 and the checker refuses a
        // positive expert count without a positive GiB figure — the row must never round a real spill into silence
        CommunityRow small_spill = ssd_row();
        small_spill.ssd_experts = 1;
        small_spill.ssd_experts_gib = 16.0 / 1024.0;
        const std::string stext = community_row_text(small_spill);
        check(stext.find("\"ssd_experts_gib\": 0.016") != std::string::npos,
              "a sub-GiB spill is emitted with three decimals, never as 0.0", stext);
        CommunityRow sback;
        check(community_parse_row(stext, sback, err) && sback.ssd_experts == 1 && sback.ssd_experts_gib > 0.0 &&
                  std::abs(sback.ssd_experts_gib - 16.0 / 1024.0) < 1e-3,
              "a small spill reads back positive", err);
    }

    std::string missing;
    // a folder under a plain file can be made on no system (a path from the root can be created on Windows)
    const std::string blocker = basalt::platform::temp_dir() + "/community_row_test_blocker";
    if (FILE* f = std::fopen(blocker.c_str(), "wb")) std::fclose(f);
    check(!community_write_run(blocker + "/x", plain_row(), missing) && !missing.empty(), "an unwritable folder is an error");
    std::remove(blocker.c_str());
    return failures ? 1 : 0;
}
