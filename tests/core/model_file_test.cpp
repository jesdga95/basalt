// tests/core/model_file_test.cpp - the .basalt reader (basalt/core/model_file.hpp) on a synthetic file: the table and
// its refusals, the JSON of `meta`, the GGUF view of the `gguf` section, the expert layout read from its section's
// text, and the hc8 table round trip.  No model, no GPU.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/sha256.hpp"
#include "model_file_fixture.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

using fixture::TempDir;
using fixture::write_model;

/// An hc8 section holding one copy (the layout model_file.hpp describes).
std::string hc8_section(const Hc8Copy& c) {
    Hc8Header h{};
    std::memcpy(h.magic, "BASALTH8", 8);
    h.version = 1;
    h.n_entries = 1;
    Hc8Entry e{};
    std::memcpy(e.name, c.name.data(), c.name.size());
    e.rows = c.rows;
    e.cols = c.cols;
    e.srow = c.srow;
    e.offset = 256;
    e.bytes = c.data.size();
    std::string out(256, '\0');
    std::memcpy(out.data(), &h, sizeof h);
    std::memcpy(out.data() + sizeof h, &e, sizeof e);
    out.append(c.data.begin(), c.data.end());
    return out;
}
struct PartSec { std::string name; std::string data; uint8_t part; };

/// Writes the files of a pack of `n_parts` parts, NAME-01.basalt ... (`first` names the first): each section goes to its
/// `part`; part 1 holds the whole table and the part table, a later part its own sections.  `id` is the pack id every
/// header carries.
void write_parts(const fs::path& first, const std::vector<PartSec>& secs, unsigned n_parts, uint8_t id) {
    const std::string stem = first.string().substr(0, first.string().size() - 10);
    std::vector<std::vector<char>> files(n_parts, std::vector<char>((size_t) kHeaderBytes, 0));
    std::vector<SectionEntry> entries;
    for (const PartSec& ps : secs) {
        std::vector<char>& f = files[ps.part];
        const uint64_t off = (f.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        f.resize((size_t) off, 0);
        f.insert(f.end(), ps.data.begin(), ps.data.end());
        SectionEntry e{};
        std::memcpy(e.name, ps.name.data(), ps.name.size());
        e.offset = off;
        e.bytes = ps.data.size();
        e.part = ps.part;
        basalt::platform::sha256(ps.data.data(), ps.data.size(), e.sha256);
        entries.push_back(e);
    }
    for (unsigned k = 0; k < n_parts; ++k) {
        FileHeader h{};
        std::memcpy(h.magic, kModelMagic, 8);
        h.version = kModelVersion;
        h.part = (uint8_t) k;
        h.extra_parts = (uint8_t) (n_parts - 1);
        std::memset(h.pack_id, id, sizeof h.pack_id);
        h.file_bytes = files[k].size();
        std::vector<SectionEntry> own;
        for (const SectionEntry& e : entries)
            if (k == 0 || e.part == k) own.push_back(e);
        h.n_sections = (uint32_t) own.size();
        std::memcpy(files[k].data(), &h, sizeof h);
        for (size_t i = 0; i < own.size(); ++i) std::memcpy(files[k].data() + sizeof h + i * sizeof(SectionEntry), &own[i], sizeof(SectionEntry));
        if (k == 0)
            for (unsigned j = 1; j < n_parts; ++j) {
                PartEntry pe{};
                pe.bytes = files[j].size();
                std::memset(pe.pack_id, id, sizeof pe.pack_id);
                std::memcpy(files[0].data() + sizeof h + own.size() * sizeof(SectionEntry) + (j - 1) * sizeof pe, &pe, sizeof pe);
            }
        const std::string path = k == 0 ? first.string() : stem + (k < 9 ? "-0" : "-") + std::to_string(k + 1) + ".basalt";
        std::ofstream(path, std::ios::binary).write(files[k].data(), (std::streamsize) files[k].size());
    }
}
}  // namespace

int main() {
    TempDir d;
    // the gguf section: two tensors at kTensorAlign
    std::string gg(2 * kTensorAlign, '\0');
    for (size_t i = 0; i < 100; ++i) gg[i] = (char) i;
    for (size_t i = 0; i < 40; ++i) gg[kTensorAlign + i] = (char) (200 + i);
    const std::string meta =
        R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.expert_count":512,)"
        R"("qwen4exp.rope.freq_base":10000000.0,"tok":["a","b","c"],"neg":-3,"name":"hé"},)"
        R"("tensors":{"a.weight":{"type":"F32","type_id":0,"shape":[25],"bytes":100,"offset":0},)"
        R"("b.weight":{"type":"F32","type_id":0,"shape":[5,2],"bytes":40,"offset":4096}}})";
    basalt::core::Hc8Copy c;
    c.name = "blk.0.hc_attn_down.weight";
    c.rows = 3; c.cols = 64; c.srow = 8;
    c.data.resize(3 * 64 + 3 * 8 * 2);
    for (size_t i = 0; i < c.data.size(); ++i) c.data[i] = (uint8_t) (i * 7);
    std::string err;
    const std::string hc8_bytes = hc8_section(c);
    const std::string layout =
        "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 2, total 0)\n";

    const std::string path = write_model(d.path / "m.basalt", {{"meta", meta}, {"gguf", gg}, {"hc8", hc8_bytes},
                                                                {"experts.layout", layout}});
    std::printf("1. the table\n");
    ModelFile m;
    check(m.open(path, err), "open: " + err);
    check(m.find("gguf") != nullptr && m.find("nothing") == nullptr, "find");
    check(m.range("gguf").offset % kSectionAlign == 0 && m.range("gguf").bytes == gg.size(), "a section is aligned and sized");
    check(m.range("nothing").empty(), "an absent section is an empty range");
    std::vector<uint8_t> raw;
    check(m.read("gguf", raw, err) && raw.size() == gg.size() && raw[5] == 5, "read a section");
    {
        ModelFile bad;
        std::string e2;
        const std::string trunc = write_model(d.path / "t.basalt", {{"meta", meta}}, true);
        check(!bad.open(trunc, e2) && e2.find("truncated") != std::string::npos, "a truncated file is refused: " + e2);
        const std::string extra = write_model(d.path / "extra.basalt", {{"meta", meta}});
        {
            std::ofstream os(extra, std::ios::binary | std::ios::app);
            os.put('\x5a');
        }
        check(!bad.open(extra, e2) && e2.find("trailing bytes") != std::string::npos,
              "a file with trailing bytes is refused: " + e2);
        std::ofstream(d.path / "n.basalt") << std::string(70000, 'x');
        check(!bad.open((d.path / "n.basalt").string(), e2), "a file without the magic is refused");
        const std::string v1 = write_model(d.path / "v1.basalt", {{"meta", meta}}, false, 1);
        check(!bad.open(v1, e2) && e2.find("version 1") != std::string::npos &&
                  e2.find("tools/migrations/basalt_v1_to_v2.py") != std::string::npos,
              "a version 1 file is refused with the migration's name: " + e2);
    }

    std::printf("2. meta and the GGUF view\n");
    check(m.load_meta(err), "load_meta: " + err);
    check(m.register_gguf_view(err), "register_gguf_view: " + err);
    {
        const basalt::GgufModel g(std::vector<std::string>{path});
        const basalt::MetaValue* ec = g.meta().get("qwen4exp.expert_count");
        const basalt::MetaValue* fb = g.meta().get("qwen4exp.rope.freq_base");
        const basalt::MetaValue* nm = g.meta().get("name");
        const basalt::MetaValue* tk = g.meta().get("tok");
        check(ec && ec->u == 512 && fb && fb->num() == 1e7 && nm && nm->s == "h\xc3\xa9" && tk && tk->count == 3,
              "kv: integer, float, escaped string, array");
        size_t shard = 9;
        const basalt::TensorInfo* t = g.find("b.weight", &shard);
        check(t && shard == 0 && t->shape.size() == 2 && t->shape[1] == 2 && t->type == 0 &&
                  g.shard(0).data_start() + t->offset == m.range("gguf").offset + 4096 &&
                  g.shard(0).tensor_data(*t)[0] == (uint8_t) 200,
              "a tensor is at the section offset + its own, and its bytes are in the mapping");
        check(g.in_bounds(*t, 0), "in_bounds");
    }

    {
        const auto first = d.path / "view-lifetime-01.basalt";
        write_parts(first, {{"meta", meta, 0}, {"gguf", gg, 1}}, 2, 42);
        std::weak_ptr<const basalt::platform::OpenedFile> descriptor;
        std::unique_ptr<basalt::GgufFile> view;
        {
            ModelFile pack;
            const bool ready = pack.open(first.string(), err, true) && pack.load_meta(err) && pack.register_gguf_view(err);
            check(ready, "register a split pack for the GGUF lifetime test");
            if (ready) {
                descriptor = pack.range("gguf").file;
                view = std::make_unique<basalt::GgufFile>(first.string());
            }
        }
        const auto* tensor = view ? view->find("a.weight") : nullptr;
        check(tensor && !descriptor.expired() && view->tensor_data(*tensor)[5] == 5,
              "an open GGUF view keeps the split pack data alive");
        view.reset();
        check(descriptor.expired(), "the virtual registry releases the pack descriptor with its last reader");
    }

    // A loader can hold the original pack while its name starts referring to a replacement.
    for (bool registered : {false, true}) {
        const std::string suffix = registered ? "registered" : "header";
        const std::string active = write_model(d.path / (suffix + ".basalt"), {{"meta", meta}, {"gguf", gg}});
        auto other_gg = gg;
        other_gg[5] = 6;
        auto other_meta = meta;
        other_meta.replace(other_meta.find("512"), 3, "256");
        const std::string incoming = write_model(d.path / (suffix + "-new.basalt"),
                                                 {{"meta", other_meta}, {"gguf", other_gg}});
        ModelFile original;
        check(original.open(active, err), "open the original " + suffix + " pack");
        if (registered)
            check(original.load_meta(err) && original.register_gguf_view(err), "register the original before replacement");
        const std::string saved = (d.path / (suffix + "-original.basalt")).string();
        const bool replaced = basalt::platform::rename_replace(active, saved) &&
                              basalt::platform::rename_replace(incoming, active);
        check(replaced, "replace the pathname while holding the original " + suffix + " pack");
        if (!replaced) continue;
        if (!registered)
            check(original.load_meta(err) && original.register_gguf_view(err), "register the held pack after replacement");

        // A nested inspection may temporarily register the replacement under the same name.
        {
            ModelFile probe;
            check(probe.open(active, err) && probe.load_meta(err) && probe.register_gguf_view(err),
                  "register the replacement alongside the held pack");
            const basalt::GgufFile current(active);
            const auto* weight = current.find("a.weight");
            check(weight && current.tensor_data(*weight)[5] == 6, "the latest live registration wins");
        }
        const basalt::GgufFile view(active);
        const auto* experts = view.get("qwen4exp.expert_count");
        const auto* tensor = view.find("a.weight");
        const auto range = original.range("gguf");
        uint8_t byte = 0;
        check(experts && experts->u == 512 && tensor && view.tensor_data(*tensor)[5] == 5,
              "virtual GGUF metadata and tensors come from the original " + suffix + " pack");
        check(read_range_at(range, 5, &byte, 1, err) && byte == 5,
              "positional reads stay on the original " + suffix + " pack");
        check(view.file() == range.file && view.file() != nullptr,
              "the " + suffix + " view carries the same descriptor for bulk tensor reads");
    }

    std::printf("3. the expert layout text and the hc8 table\n");
    {
        std::vector<uint8_t> text;
        check(m.read("experts.layout", text, err), "read the layout section");
        // a header of the .basalt spelling with no rows is refused as incomplete, not for its header
        const bool ok = basalt::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 2, 2, err, 2560, 640);
        check(!ok && err.find("missing or not contiguous") != std::string::npos,
              "\"# experts v5\" is read as a layout header: " + err);
        check(!basalt::kernels::cpu::expert_layout_load_text(std::string(), 2, 2, err, 2560, 640), "empty text is refused");
    }
    {
        std::map<std::string, Hc8Copy> back;
        check(hc8_read(m.range("hc8"), back, err) && back.count(c.name) && back[c.name].data == c.data &&
                  back[c.name].rows == 3 && back[c.name].srow == 8,
              "the hc8 section reads back byte for byte: " + err);
        hc8_set_table(back);
        check(hc8_find(c.name, 3, 64) != nullptr && hc8_find(c.name, 3, 32) == nullptr && hc8_find("x", 3, 64) == nullptr,
              "hc8_find matches name and shape");
    }

    std::printf("4. integer bounds, malformed GGUF view, range and hc8 overflow guards\n");
    {
        Json j;
        std::string jerr;
        const auto keep = [](const std::string& key) { return key == "end" || key == "nested"; };
        const std::string filtered = R"({"skip":1,"end":2,"nested":{"skip":3},"e\u006ed":4})";
        check(parse_json(filtered.data(), filtered.size(), j, jerr, keep) && j.members.size() == 2 &&
                  j.get("end") && j.get("end")->u64() == 4 && j.get("nested") && j.get("nested")->get("skip"),
              "filter only top-level keys after unescaping, keeping the last duplicate");
        const std::string bad = R"({"end":2,"skip":[1,]})";
        check(!parse_json(bad.data(), bad.size(), j, jerr, keep), "filtered values still validate");
        const std::string jtxt =
            R"({"u64_max":18446744073709551615,"u64_over":18446744073709551616,)"
            R"("i64_min":-9223372036854775808,"i64_under":-9223372036854775809,"neg_zero":-0})";
        check(parse_json(jtxt.data(), jtxt.size(), j, jerr), "parse boundary integers: " + jerr);
        const Json* umax = j.get("u64_max");
        const Json* uover = j.get("u64_over");
        const Json* imin = j.get("i64_min");
        const Json* iunder = j.get("i64_under");
        const Json* nzero = j.get("neg_zero");
        check(umax && umax->type == Json::Type::Int && !umax->neg &&
                  umax->u64() == std::numeric_limits<uint64_t>::max(),
              "20-digit UINT64_MAX parses as exact Int");
        check(uover && uover->type == Json::Type::Float, "UINT64_MAX + 1 falls back to Float");
        check(imin && imin->type == Json::Type::Int && imin->neg &&
                  imin->i64() == std::numeric_limits<int64_t>::min(),
              "INT64_MIN parses as exact signed Int without UB");
        check(iunder && iunder->type == Json::Type::Float, "INT64_MIN - 1 falls back to Float");
        check(nzero && nzero->type == Json::Type::Int && !nzero->neg && nzero->u64() == 0,
              "-0 normalizes to non-negative zero");
    }
    {
        uint8_t buf[4] = {};
        std::string rerr;
        FileRange overflow_range(path, std::numeric_limits<uint64_t>::max() - 10, 0);
        check(!read_range_at(overflow_range, 20, buf, sizeof buf, rerr) &&
                  rerr.find("overflow") != std::string::npos,
              "read_range_at rejects uint64 offset overflow: " + rerr);
    }
    {
        const std::vector<std::string> bad_metas = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":-1,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":4294967296,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[-4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":-1}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":999999}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":0,"bytes":-8}}})",
        };
        for (size_t idx = 0; idx < bad_metas.size(); ++idx) {
            const std::string bp = write_model(d.path / ("bad_meta_" + std::to_string(idx) + ".basalt"),
                                               {{"meta", bad_metas[idx]}, {"gguf", gg}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && bm.load_meta(berr) && !bm.register_gguf_view(berr),
                  "malformed tensor metadata #" + std::to_string(idx) + " refused: " + berr);
        }
    }
    {
        Hc8Header hh{};
        std::memcpy(hh.magic, "BASALTH8", 8);
        hh.version = 1;
        hh.n_entries = 1;
        Hc8Entry he{};
        std::memcpy(he.name, "blk.0.overflow", 14);
        he.rows = 0x80000000u;
        he.cols = 0x80000000u;   // rows*cols (2^62) + rows*srow*2 (3*2^62) wraps to 0 mod 2^64, while cols % 32 == 0
        he.srow = 0xC0000000u;
        he.offset = 256;
        he.bytes = 0;
        std::string bad_hc8(256, '\0');
        std::memcpy(bad_hc8.data(), &hh, sizeof hh);
        std::memcpy(bad_hc8.data() + sizeof hh, &he, sizeof he);
        const std::string hp = write_model(d.path / "bad_hc8.basalt", {{"hc8", bad_hc8}});
        ModelFile hm;
        std::string herr;
        std::map<std::string, Hc8Copy> out_hc8;
        check(hm.open(hp, herr) && !hc8_read(hm.range("hc8"), out_hc8, herr),
              "hc8_read rejects rows*cols uint64 overflow: " + herr);
    }
    {
        const std::string fp8_sec(64, '\0');
        const std::string ok_meta =
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":8,"codes":0,"scales":32}}}})";
        const std::string ok_path = write_model(d.path / "ok_hcfp8.basalt", {{"meta", ok_meta}, {"hc_fp8", fp8_sec}});
        ModelFile ok_mf;
        std::string ferr;
        check(ok_mf.open(ok_path, ferr) && ok_mf.load_meta(ferr) && hc_fp8_read(ok_mf, ferr),
              "hc_fp8_read accepts valid entry: " + ferr);
        const HcFp8Copy* found = hc_fp8_find("w", 4, 8);
        check(found != nullptr && found->codes == ok_mf.range("hc_fp8").offset &&
                  found->scales == ok_mf.range("hc_fp8").offset + 32,
              "hc_fp8_find resolves section-relative offsets");

        const std::vector<std::string> bad_fp8 = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":9223372036854775808,"cols":2,"codes":0,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":4611686018427387905,"codes":0,"scales":8}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":2,"cols":2,"codes":18446744073709551615,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":2,"cols":2,"codes":0,"scales":18446744073709551615}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":-1,"cols":4,"codes":0,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":"8","codes":0,"scales":0}}}})",
        };
        for (size_t idx = 0; idx < bad_fp8.size(); ++idx) {
            const std::string bp = write_model(d.path / ("bad_fp8_" + std::to_string(idx) + ".basalt"),
                                               {{"meta", bad_fp8[idx]}, {"hc_fp8", fp8_sec}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && bm.load_meta(berr) && !hc_fp8_read(bm, berr),
                  "hc_fp8_read rejects invalid/overflow entry #" + std::to_string(idx) + ": " + berr);
        }
        check(hc_fp8_find("w", 4, 8) == nullptr, "failed hc_fp8_read clears previous table entries");
    }

    std::printf("9. a pack in parts\n");
    {
        const fs::path pd = d.path / "parts";
        fs::create_directories(pd);
        const std::string exp(3 * 4096 + 7, 'q');
        const std::vector<PartSec> secs = {{"meta", meta, 0}, {"gguf", gg, 0}, {"experts", exp, 1}};
        const std::string first = (pd / "T-01.basalt").string(), second = (pd / "T-02.basalt").string();
        write_parts(first, secs, 2, 7);
        ModelFile pm;
        std::string e2;
        const bool opened = pm.open(first, e2, true);
        check(opened, "two parts open: " + e2);
        check(pm.part_paths().size() == 2 && pm.part_paths()[1] == second, "the second part is NAME-02.basalt beside the first");
        check(pm.range("experts").path == second && pm.range("gguf").path == first, "each section's range names its own file");
        check(pm.sections().size() == 3 && pm.range("experts").bytes == exp.size(), "the table lists every section once");
        uint64_t sz0 = 0, sz1 = 0;
        (void) basalt::platform::file_size(first, sz0);
        (void) basalt::platform::file_size(second, sz1);
        check(pm.pack_bytes() == sz0 + sz1 && pm.file_bytes() == sz0, "the pack's size is every part's together");
        std::vector<uint8_t> got;
        check(pm.read("experts", got, e2) && got.size() == exp.size() && got[0] == 'q', "a section is read from its own part");
        const bool viewed = pm.load_meta(e2) && pm.register_gguf_view(e2);
        check(viewed, "the GGUF view of a pack in parts: " + e2);
        ModelSources src;
        model_sources(pm, src);
        check(src.model_path == first && src.experts.path == second, "the sources name each section's file");
        // opens `path` as a loader does and gives the error
        auto refusal = [](const std::string& path, bool allow) {
            ModelFile f;
            std::string e;
            return f.open(path, e, allow) ? std::string() : e;
        };
        check(refusal(first, false) == "T-01.basalt: this model reads one file, not parts", "a loader that reads one file refuses parts");
        check(refusal(second, true) == "T-02.basalt: not part 1", "a later part is not part 1");
        check(refusal(second, false) == "T-02.basalt: not part 1", "a later part is not part 1, whatever the loader");
        const fs::path moved = pd / "moved.basalt";
        fs::rename(second, moved);
        check(refusal(first, true) == "T-02.basalt: missing", "a missing part is named");
        fs::rename(moved, second);
        write_parts(first, secs, 2, 8);
        fs::rename(second, pd / "other-02.basalt");
        write_parts(first, secs, 2, 7);
        fs::rename(pd / "other-02.basalt", second);
        check(refusal(first, true) == "T-02.basalt: not this pack", "a part of another pack is refused");
        write_parts(first, secs, 2, 7);
        fs::resize_file(second, sz1 - 1);
        check(refusal(first, true) == "T-02.basalt: truncated", "a short part is refused");
        write_parts(first, secs, 2, 7);
        {
            std::ofstream os(second, std::ios::binary | std::ios::app);
            os.put('\x5a');
        }
        check(refusal(first, true).find("T-02.basalt: unexpected trailing bytes") != std::string::npos,
              "a part with trailing bytes is refused");
        // the gguf section in a later part: the GGUF view of the first part's path reads that part's bytes
        {
            const std::vector<PartSec> far = {{"meta", meta, 0}, {"experts", exp, 0}, {"gguf", gg, 1}};
            write_parts(first, far, 2, 9);
            ModelFile fm;
            const bool far_ok = fm.open(first, e2, true) && fm.load_meta(e2) && fm.register_gguf_view(e2);
            check(far_ok, "the GGUF view with the gguf section in part 2: " + e2);
            if (far_ok) {
                ModelSources fs_;
                model_sources(fm, fs_);
                check(fs_.model_path == first, "the GGUF view is of --model's path");
                const basalt::GgufFile g(first);
                const basalt::TensorInfo* t = g.find("b.weight");
                check(t != nullptr && g.is_virtual() && g.tensor_data(*t)[0] == (uint8_t) 200 && g.tensor_data(*t)[39] == (uint8_t) 239,
                      "its tensors are read from the part that holds the gguf section");
            }
        }
        // versions: every pack written now is version 3 (one file or parts); a version 2 pack of one file still reads
        {
            write_parts(first, secs, 2, 7);
            auto version_of = [](const std::string& path) {
                FileHeader h;
                std::ifstream(path, std::ios::binary).read((char*) &h, sizeof h);
                return h.version;
            };
            check(version_of(first) == 3 && version_of(second) == 3, "a pack in parts carries version 3 in every file");
            check(version_of(write_model(pd / "v3.basalt", {{"meta", meta}})) == 3, "a one-file pack written now is version 3");
            ModelFile v2m;
            std::string v2e;
            const std::string v2 = write_model(pd / "v2.basalt", {{"meta", meta}}, false, kModelVersionV2);
            check(version_of(v2) == 2 && v2m.open(v2, v2e), "a version 2 one-file pack still reads: " + v2e);
            // parts under version 2 are refused
            std::vector<char> raw(kHeaderBytes);
            std::ifstream(first, std::ios::binary).read(raw.data(), (std::streamsize) raw.size());
            FileHeader h;
            std::memcpy(&h, raw.data(), sizeof h);
            h.version = 2;
            std::memcpy(raw.data(), &h, sizeof h);
            std::string full;
            {
                std::ifstream in(first, std::ios::binary);
                full.assign(std::istreambuf_iterator<char>(in), {});
            }
            std::memcpy(full.data(), raw.data(), raw.size());
            const std::string bad = (pd / "bad-01.basalt").string();
            std::ofstream(bad, std::ios::binary).write(full.data(), (std::streamsize) full.size());
            check(!refusal(bad, true).empty(), "parts under version 2 are refused");
        }
        // a one-file pack (all zero in the part fields) is a one-part pack
        const std::string solo = write_model(pd / "solo.basalt", {{"meta", meta}, {"gguf", gg}});
        ModelFile sm;
        const bool solo_ok = sm.open(solo, e2);
        check(solo_ok && sm.part_paths().size() == 1 && sm.range("gguf").path == solo && sm.pack_bytes() == sm.file_bytes(),
              "a one-file pack is a one-part pack: " + e2);
    }

    std::printf("9. section digests and container size\n");
    {
        namespace bp = basalt::platform;
        const auto hex = [](const uint8_t d[32]) {
            static const char* h = "0123456789abcdef";
            std::string out;
            for (int i = 0; i < 32; ++i) {
                out += h[d[i] >> 4];
                out += h[d[i] & 15];
            }
            return out;
        };
        uint8_t dig[32];
        bp::sha256("abc", 3, dig);
        check(hex(dig) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256: the 'abc' vector");
        bp::sha256("", 0, dig);
        check(hex(dig) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256: the empty vector");
        const char* long_vec = "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        bp::sha256(long_vec, 112, dig);
        check(hex(dig) == "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
              "sha256: 112-byte vector");
        std::string million(1000000, 'a');
        bp::sha256(million.data(), million.size(), dig);
        check(hex(dig) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
              "sha256: 1,000,000 'a' vector");
        uint8_t one[32], streamed[32];
        std::string long_data;
        for (int i = 0; i < 100000; ++i) long_data += (char) (i * 31 + 7);
        bp::sha256(long_data.data(), long_data.size(), one);
        bp::Sha256 h;
        for (size_t at = 0; at < long_data.size();) {
            const size_t take = std::min<size_t>((at % 131) + 3, long_data.size() - at);
            h.update(long_data.data() + at, take);
            at += take;
        }
        h.finish(streamed);
        check(std::memcmp(one, streamed, 32) == 0, "sha256: streaming equals one-shot");
        h.update("abc", 3);
        h.finish(dig);
        check(std::memcmp(dig, streamed, 32) != 0 && hex(dig) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "sha256: finish resets the state");

        std::string e2;
        check(m.verify_sections(e2), "verify_sections: an intact pack passes: " + e2);

        auto flip = [](const fs::path& p, uint64_t off) {
            std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
            char c = 0;
            f.seekg((std::streamoff) off);
            f.read(&c, 1);
            c = (char) (c ^ 0x5a);
            f.seekp((std::streamoff) off);
            f.write(&c, 1);
        };
        auto append = [](const fs::path& p, size_t n) {
            std::ofstream f(p, std::ios::binary | std::ios::app);
            f.write(std::string(n, 'x').data(), (std::streamsize) n);
        };

        const fs::path corrupt = d.path / "corrupt-digest.basalt";
        fs::copy_file(path, corrupt, fs::copy_options::overwrite_existing);
        flip(corrupt, m.range("gguf").offset + 12);
        ModelFile cm;
        check(cm.open(corrupt.string(), e2), "open reads the table without hashing: " + e2);
        check(!cm.verify_sections(e2) && e2.find("section 'gguf'") != std::string::npos &&
                  e2.find("does not match its digest") != std::string::npos && e2.find("sha256 ") != std::string::npos &&
                  e2.find("the header holds") != std::string::npos,
              "a tampered section is refused with its name and both hashes: " + e2);

        const fs::path zero = d.path / "zero-digest.basalt";
        fs::copy_file(path, zero, fs::copy_options::overwrite_existing);
        {
            std::fstream f(zero, std::ios::in | std::ios::out | std::ios::binary);
            const char zeros[32] = {};
            f.seekp((std::streamoff) (sizeof(FileHeader) + sizeof(SectionEntry) + offsetof(SectionEntry, sha256)));
            f.write(zeros, sizeof zeros);
        }
        ModelFile zm;
        check(zm.open(zero.string(), e2), "open accepts a zero digest for metadata: " + e2);
        check(!zm.verify_sections(e2) && e2.find("section 'gguf'") != std::string::npos && e2.find("no digest") != std::string::npos,
              "a section with no digest is refused: " + e2);

        const fs::path extra = d.path / "trailing.basalt";
        fs::copy_file(path, extra, fs::copy_options::overwrite_existing);
        append(extra, 4096);
        ModelFile tm;
        check(!tm.open(extra.string(), e2) && e2.find("trailing bytes") != std::string::npos,
              "bytes appended past the container are refused: " + e2);

        const fs::path vp = d.path / "verify-parts";
        fs::create_directories(vp);
        const fs::path pf = vp / "V-01.basalt";
        const fs::path ps2 = vp / "V-02.basalt";
        write_parts(pf, {{"meta", meta, 0}, {"gguf", gg, 1}}, 2, 61);
        ModelFile vm;
        check(vm.open(pf.string(), e2, true) && vm.verify_sections(e2),
              "a multi-part pack verifies every section across its parts: " + e2);
        flip(ps2, fs::file_size(ps2) - 1);
        ModelFile badp;
        check(badp.open(pf.string(), e2, true), "open a part pack after a part byte changed: " + e2);
        check(!badp.verify_sections(e2) && e2.find("section 'gguf'") != std::string::npos &&
                  e2.find("does not match its digest") != std::string::npos,
              "a tampered section in part 2 is refused: " + e2);
        write_parts(pf, {{"meta", meta, 0}, {"gguf", gg, 1}}, 2, 61);
        append(ps2, 32);
        ModelFile tp;
        check(!tp.open(pf.string(), e2, true) && e2.find("V-02.basalt") != std::string::npos && e2.find("trailing bytes") != std::string::npos,
              "bytes appended past a part are refused: " + e2);
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
