// src/models/deepseek41/loop_adapter_test.cpp - the DeepSeek-V4.1 loop adapter: the `sushi-dsv41-loop-v1` loader
// (both LoRA layouts, F32 and BF16, strict missing-target rejection), the entry / LoopCD / LoRA / grouped `wo_a` CUDA
// kernels against double-precision CPU references, and the zero-gate identity (a zero entry and a zero LoopCD round
// their input back bit-for-bit).  The device it touches is tiny, so it is safe beside a running server.
#include "models/deepseek41/loop_adapter.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using basalt::models::deepseek41::DsLoopBundleHost;
using basalt::models::deepseek41::DsLoRAPairHost;
using basalt::models::deepseek41::DsLoopAdapter;
using basalt::models::deepseek41::DsEntryWeights;
using basalt::models::deepseek41::DsLayerLoRA;
using basalt::models::deepseek41::ds41_loop_parse_host;
using basalt::models::deepseek41::ds41_entry_apply;
using basalt::models::deepseek41::ds41_loop_cd;
using basalt::models::deepseek41::ds41_lora_add;
using basalt::models::deepseek41::ds41_grouped_wo_a_lora_add;

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// ---- deterministic random --------------------------------------------------------------------------------------

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    float next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t top = (uint32_t) (s >> 32);
        return ((int32_t) top / 2147483647.0f) * 0.75f;   // roughly [-0.75, 0.75]
    }
    double next_d() { return (double) next(); }
};

// ---- minimal safetensors writer (F32 / BF16) --------------------------------------------------------------------

struct STEntry {
    std::string name;
    std::string dtype;   // "F32" or "BF16"
    std::vector<int64_t> shape;
    std::vector<float> f32;
};

std::vector<uint8_t> encode_f32(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<uint8_t> encode_bf16(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t h = basalt::kernels::bf16_from_f32(v[i]);
        b[2 * i] = (uint8_t) (h & 0xff);
        b[2 * i + 1] = (uint8_t) (h >> 8);
    }
    return b;
}

bool write_safetensors(const std::string& path, const std::vector<STEntry>& entries) {
    std::vector<uint8_t> data;
    std::string json = "{";
    bool first = true;
    for (const STEntry& e : entries) {
        const std::vector<uint8_t> raw = e.dtype == "BF16" ? encode_bf16(e.f32) : encode_f32(e.f32);
        const uint64_t off = data.size();
        const uint64_t end = off + raw.size();
        data.insert(data.end(), raw.begin(), raw.end());
        if (!first) json += ",";
        first = false;
        json += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) json += (i ? "," : "") + std::to_string(e.shape[i]);
        json += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    }
    json += "}";
    // Pad the header so the data section starts on an 8-byte boundary (safetensors' convention).
    while ((json.size() + 8) % 8 != 0) json += " ";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const uint64_t hdr_len = json.size();
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(json.data(), (std::streamsize) json.size());
    f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
    return (bool) f;
}

bool write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::trunc);
    if (!f) return false;
    f << text;
    return (bool) f;
}

// ---- a synthetic bundle ----------------------------------------------------------------------------------------
//
// `peft` writes the HF PEFT layout (lora_A [rank, in], lora_B [out, rank]) instead of the trainer layout; `bf16`
// stores the LoRA tensors as BF16; `drop_target` names a required target to leave out; `with_wo_a` stacks the eight
// grouped wo_a pairs.
struct BundleSpec {
    bool peft = false;
    bool bf16 = false;
    bool with_wo_a = false;
    bool zero_entry = true;   // false gives a non-zero entry so DsLoopAdapter::load uploads real weights
    std::string drop_target;
};

// A target's (in_dim, out_dim). wq_a in=hidden out=q; wq_b in=q out=hq; wkv in=hidden out=kv; wo_b in=8192 out=hidden.
struct Dims { int in_dim, out_dim; };

Dims BundleDimsFor(const std::string& t, int hidden) {
    if (t == "wq_a") return Dims{hidden, 128};
    if (t == "wq_b") return Dims{128, 512};
    if (t == "wkv") return Dims{hidden, 64};
    if (t == "wo_b") return Dims{8192, hidden};
    return Dims{hidden, hidden};
}

// Emits one target's A/B tensors into `out`, in the chosen layout, at the given prefix.
void emit_pair(std::vector<STEntry>& out, const std::string& prefix, const Dims& d, int rank, Rng& rng,
               const BundleSpec& spec) {
    const std::string dtype = spec.bf16 ? "BF16" : "F32";
    const std::string a_suf = spec.peft ? ".lora_A.weight" : ".lora_a";
    const std::string b_suf = spec.peft ? ".lora_B.weight" : ".lora_b";
    // Trainer layout: A [in, rank], B [rank, out].  PEFT stores the transpose: A [rank, in], B [out, rank].
    if (spec.peft) {
        STEntry a{prefix + a_suf, dtype, {rank, d.in_dim}, {}};
        a.f32.resize((size_t) rank * d.in_dim);
        for (float& x : a.f32) x = rng.next();
        STEntry b{prefix + b_suf, dtype, {d.out_dim, rank}, {}};
        b.f32.resize((size_t) d.out_dim * rank);
        for (float& x : b.f32) x = rng.next();
        out.push_back(std::move(a));
        out.push_back(std::move(b));
    } else {
        STEntry a{prefix + a_suf, dtype, {d.in_dim, rank}, {}};
        a.f32.resize((size_t) d.in_dim * rank);
        for (float& x : a.f32) x = rng.next();
        STEntry b{prefix + b_suf, dtype, {rank, d.out_dim}, {}};
        b.f32.resize((size_t) rank * d.out_dim);
        for (float& x : b.f32) x = rng.next();
        out.push_back(std::move(a));
        out.push_back(std::move(b));
    }
}

// Builds a bundle in `root`; returns false if the spec asked to write but a step failed.
bool build_bundle(const fs::path& root, const BundleSpec& spec) {
    fs::create_directories(root);
    fs::create_directories(root / "core");
    const int hidden = 64, hc = 4, rank = 8, passes = 2;
    const int core_start = 0, core_end = 2;

    // loop.json
    write_text((root / "loop.json").string(),
               "{\"core\":[" + std::to_string(core_start) + "," + std::to_string(core_end) + "],\"passes\":" +
                   std::to_string(passes) + ",\"hidden\":" + std::to_string(hidden) + ",\"hc_mult\":" +
                   std::to_string(hc) + ",\"entry_rank\":" + std::to_string(rank) + ",\"lora_rank\":" +
                   std::to_string(rank) + ",\"lora_scale\":2.0,\"control\":false}");

    // entry.safetensors: entry.p1.* with one zero entry (q=1) so is_zero is exercised.
    Rng rng;
    std::vector<STEntry> et;
    std::vector<float> gs_v((size_t) hc * hidden, 0.0f), gm_v((size_t) hc * hidden, 0.0f);
    if (!spec.zero_entry) {
        for (float& x : gs_v) x = rng.next();
        for (float& x : gm_v) x = rng.next();
    }
    et.push_back({"entry.p1.gs", "F32", {hc, hidden}, std::move(gs_v)});
    et.push_back({"entry.p1.gm", "F32", {hc, hidden}, std::move(gm_v)});
    STEntry ea{"entry.p1.a", "F32", {2 * hidden, rank}, {}};
    ea.f32.resize((size_t) (2 * hidden) * rank);
    for (float& x : ea.f32) x = rng.next();
    STEntry eb{"entry.p1.b", "F32", {rank, hidden}, {}};
    eb.f32.resize((size_t) rank * hidden);
    for (float& x : eb.f32) x = rng.next();
    et.push_back(std::move(ea));
    et.push_back(std::move(eb));
    if (!write_safetensors((root / "entry.safetensors").string(), et)) return false;

    // core/adapter_config.json: both core layers, the eight targets (or a subset), and wo_a groups when requested.
    std::vector<std::string> targets = {"wq_a", "wq_b", "wkv", "wo_b"};
    if (!spec.drop_target.empty()) targets.push_back(spec.drop_target);
    std::string tgt = "[";
    for (size_t i = 0; i < targets.size(); ++i) tgt += (i ? "," : "") + std::string("\"") + targets[i] + "\"";
    tgt += "]";
    write_text((root / "core" / "adapter_config.json").string(),
               "{\"adapter_layers\":[0,1],\"targets\":" + tgt +
                   (spec.with_wo_a ? ",\"wo_a_groups\":8" : "") + "}");

    std::vector<STEntry> ct;
    for (int L = core_start; L < core_end; ++L) {
        const std::string p = "blocks." + std::to_string(L) + ".";
        for (const std::string& t : targets) emit_pair(ct, p + "attn.linears." + t, BundleDimsFor(t, hidden), rank, rng, spec);
        if (spec.with_wo_a) {
            for (int g = 0; g < 8; ++g)
                emit_pair(ct, p + "attn.linears.wo_a.g" + std::to_string(g), Dims{4096, 1024}, rank, rng, spec);
        }
    }
    if (!write_safetensors((root / "core" / "adapter.safetensors").string(), ct)) return false;
    return true;
}

// Numerically checks the loader's two jobs the kernel-parity tests bypass: the PEFT (lora_A.weight / lora_B.weight)
// transpose into trainer layout, and the BF16 decode.  A bundle is written with known small-integer matrices in each
// on-disk layout; the loaded trainer-layout values are compared element-for-element.  Small integers round-trip
// exactly through BF16, so a wrong decoder (e.g. reading BF16 bytes as F16) is caught.
void test_layout_parity() {
    const fs::path base = fs::temp_directory_path() / "ds41_loop_test_layout";
    fs::remove_all(base);
    const int in = 4, rank = 3, out = 5;
    const int hidden = 8, hc = 4, erank = 4;

    std::vector<float> M((size_t) in * rank), Bv((size_t) rank * out);
    for (int i = 0; i < in; ++i)
        for (int r = 0; r < rank; ++r) M[(size_t) i * rank + r] = (float) (i * 7 + r * 3 + 1);
    for (int r = 0; r < rank; ++r)
        for (int o = 0; o < out; ++o) Bv[(size_t) r * out + o] = (float) (r * 13 + o * 2 + 1);

    auto build = [&](const std::string& sub, bool peft, const std::string& dtype) {
        const fs::path dir = base / sub;
        fs::create_directories(dir / "core");
        write_text((dir / "loop.json").string(),
                   "{\"core\":[0,1],\"passes\":2,\"hidden\":" + std::to_string(hidden) + ",\"hc_mult\":" +
                       std::to_string(hc) + ",\"entry_rank\":" + std::to_string(erank) + ",\"lora_rank\":" +
                       std::to_string(rank) + ",\"lora_scale\":1.0,\"control\":false}");
        std::vector<STEntry> et;
        et.push_back({"entry.p1.gs", "F32", {hc, hidden}, std::vector<float>((size_t) hc * hidden, 0.0f)});
        et.push_back({"entry.p1.gm", "F32", {hc, hidden}, std::vector<float>((size_t) hc * hidden, 0.0f)});
        et.push_back({"entry.p1.a", "F32", {2 * hidden, erank}, std::vector<float>((size_t) 2 * hidden * erank, 0.5f)});
        et.push_back({"entry.p1.b", "F32", {erank, hidden}, std::vector<float>((size_t) erank * hidden, 0.25f)});
        write_safetensors((dir / "entry.safetensors").string(), et);
        write_text((dir / "core" / "adapter_config.json").string(), "{\"adapter_layers\":[0],\"targets\":[\"wq_a\"]}");

        const std::string pat = "blocks.0.attn.linears.wq_a";
        const std::string sufA = peft ? ".lora_A.weight" : ".lora_a";
        const std::string sufB = peft ? ".lora_B.weight" : ".lora_b";
        std::vector<STEntry> ct;
        if (peft) {   // store the transpose: A [rank, in], B [out, rank]
            std::vector<float> A((size_t) rank * in), B((size_t) out * rank);
            for (int i = 0; i < in; ++i)
                for (int r = 0; r < rank; ++r) A[(size_t) r * in + i] = M[(size_t) i * rank + r];
            for (int r = 0; r < rank; ++r)
                for (int o = 0; o < out; ++o) B[(size_t) o * rank + r] = Bv[(size_t) r * out + o];
            ct.push_back(STEntry{pat + sufA, dtype, {rank, in}, A});
            ct.push_back(STEntry{pat + sufB, dtype, {out, rank}, B});
        } else {   // trainer layout: A [in, rank], B [rank, out]
            ct.push_back(STEntry{pat + sufA, dtype, {in, rank}, M});
            ct.push_back(STEntry{pat + sufB, dtype, {rank, out}, Bv});
        }
        write_safetensors((dir / "core" / "adapter.safetensors").string(), ct);
    };

    auto check_loaded = [&](const std::string& sub, bool is_bf16) {
        DsLoopBundleHost h;
        std::string err;
        if (!ds41_loop_parse_host((base / sub).string(), 1, h, err)) {
            check(false, ("layout parse " + sub).c_str());
            std::fprintf(stderr, "  %s\n", err.c_str());
            return;
        }
        auto it = h.core_lora.find(0);
        if (it == h.core_lora.end()) { check(false, ("layout: layer 0 present (" + sub + ")").c_str()); return; }
        const DsLoRAPairHost& w = it->second.wq_a;
        check(w.present && w.in_dim == in && w.rank == rank && w.out_dim == out, ("layout wq_a dims " + sub).c_str());
        bool aok = w.a.size() == (size_t) in * rank, bok = w.b.size() == (size_t) rank * out;
        for (size_t i = 0; i < (size_t) in * rank && aok; ++i) {
            float exp = M[i];
            if (is_bf16) exp = basalt::kernels::f32_from_bf16(basalt::kernels::bf16_from_f32(exp));
            if (w.a[i] != exp) aok = false;
        }
        for (size_t i = 0; i < (size_t) rank * out && bok; ++i) {
            float exp = Bv[i];
            if (is_bf16) exp = basalt::kernels::f32_from_bf16(basalt::kernels::bf16_from_f32(exp));
            if (w.b[i] != exp) bok = false;
        }
        check(aok, ("layout a elementwise " + sub).c_str());
        check(bok, ("layout b elementwise " + sub).c_str());
    };

    build("trainer_f32", false, "F32");
    check_loaded("trainer_f32", false);
    build("peft_f32", true, "F32");
    check_loaded("peft_f32", false);
    build("trainer_bf16", false, "BF16");
    check_loaded("trainer_bf16", true);
    build("peft_bf16", true, "BF16");
    check_loaded("peft_bf16", true);

    // The two on-disk layouts must load to identical trainer-layout values.
    DsLoopBundleHost ht, hp;
    std::string e1, e2;
    if (ds41_loop_parse_host((base / "trainer_f32").string(), 1, ht, e1) &&
        ds41_loop_parse_host((base / "peft_f32").string(), 1, hp, e2)) {
        const DsLoRAPairHost& at = ht.core_lora.at(0).wq_a;
        const DsLoRAPairHost& ap = hp.core_lora.at(0).wq_a;
        check(at.a == ap.a && at.b == ap.b, "PEFT and trainer layouts load identical trainer-layout values");
    } else {
        check(false, "layout cross-check parse");
    }

    fs::remove_all(base);
}





void test_loader() {
    const fs::path base = fs::temp_directory_path() / "ds41_loop_test_loader";
    fs::remove_all(base);

    struct Variant { const char* name; BundleSpec spec; };
    std::vector<Variant> variants;
    auto add = [&](const char* name, bool peft, bool bf16, bool woa) {
        BundleSpec s;
        s.peft = peft;
        s.bf16 = bf16;
        s.with_wo_a = woa;
        variants.push_back(Variant{name, s});
    };
    add("trainer_f32", false, false, false);
    add("peft_f32", true, false, false);
    add("trainer_bf16", false, true, false);
    add("peft_bf16", true, true, false);
    add("trainer_f32_wo_a", false, false, true);
    for (const Variant& v : variants) {
        const fs::path dir = base / v.name;
        std::string err;
        if (!build_bundle(dir, v.spec)) {
            check(false, "bundle build failed");
            continue;
        }
        DsLoopBundleHost h;
        const bool ok = ds41_loop_parse_host(dir.string(), 0, h, err);
        check(ok, v.name);
        if (!ok) { std::fprintf(stderr, "  %s: %s\n", v.name, err.c_str()); continue; }
        check(h.core_start == 0 && h.core_end == 2, "core range");
        check(h.passes == 2, "passes");
        check(h.hidden == 64 && h.hc_mult == 4, "hidden / hc");
        check(h.lora_scale == 2.0f, "lora scale");
        check(h.entries.size() == 1, "one entry");
        check(h.entries.count(1) == 1 && h.entries.at(1).is_zero, "entry p1 present and is_zero (gs=gm=0)");
        check(h.core_lora.size() == 2, "two core layers");
        // wq_a loaded in trainer layout regardless of on-disk layout: A [hidden, rank], B [rank, 128].
        const auto& ll = h.core_lora.at(0);
        check(ll.wq_a.present && ll.wq_a.in_dim == 64 && ll.wq_a.rank == 8 && ll.wq_a.out_dim == 128, "wq_a dims");
        check(ll.wq_a.a.size() == (size_t) 64 * 8 && ll.wq_a.b.size() == (size_t) 8 * 128, "wq_a sizes (transposed if PEFT)");
        if (v.spec.with_wo_a) {
            check(ll.wo_a.present && ll.wo_a.n_groups == 8 && ll.wo_a.rank == 8 && ll.wo_a.group_in == 4096 &&
                      ll.wo_a.group_out == 1024,
                  "grouped wo_a dims");
            check(ll.wo_a.a.size() == (size_t) 8 * 4096 * 8 && ll.wo_a.b.size() == (size_t) 8 * 8 * 1024,
                  "grouped wo_a sizes");
        }
    }

    // Strict missing-target rejection: a required target ("wo_b") that is not written must fail the load.
    {
        const fs::path dir = base / "missing";
        // targets includes "wo_b" but we only write wq_a/wq_b/wkv (drop wo_b tensors).
        BundleSpec spec;
        spec.drop_target = "";
        build_bundle(dir, spec);
        // Rewrite core adapter.safetensors without wo_b tensors: rebuild with only wq_a present, target list asks more.
        write_text((dir / "core" / "adapter_config.json").string(),
                   "{\"adapter_layers\":[0,1],\"targets\":[\"wq_a\",\"wo_b\"]}");
        Rng rng;
        std::vector<STEntry> ct;
        for (int L = 0; L < 2; ++L) {
            const std::string p = "blocks." + std::to_string(L) + ".";
            emit_pair(ct, p + "attn.linears.wq_a", BundleDimsFor("wq_a", 64), 8, rng, spec);
        }
        write_safetensors((dir / "core" / "adapter.safetensors").string(), ct);
        DsLoopBundleHost h;
        std::string err;
        const bool ok = ds41_loop_parse_host(dir.string(), 0, h, err);
        check(!ok && !err.empty(), "strict missing-target rejection (wo_b absent but required)");
    }

    // Unknown target rejected.
    {
        const fs::path dir = base / "unknown";
        BundleSpec spec;
        build_bundle(dir, spec);
        write_text((dir / "core" / "adapter_config.json").string(),
                   "{\"adapter_layers\":[0,1],\"targets\":[\"wq_a\",\"bogus\"]}");
        DsLoopBundleHost h;
        std::string err;
        check(!ds41_loop_parse_host(dir.string(), 0, h, err), "unknown target rejected");
    }

    // Missing bundle.
    {
        DsLoopBundleHost h;
        std::string err;
        check(!ds41_loop_parse_host((base / "does_not_exist").string(), 0, h, err), "missing loop.json rejected");
    }

    // v41-000060 style metadata (format, delta_rms_match=false, lora_round=trainer, zero_gates, partial coda [2] in 4 layers).
    {
        const fs::path dir = base / "v41_style";
        BundleSpec spec;
        build_bundle(dir, spec);
        write_text((dir / "loop.json").string(),
                   "{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[0,2],\"coda\":[2],\"passes\":2,\"hidden\":64,"
                   "\"hc_mult\":4,\"entry_rank\":8,\"lora_rank\":8,\"lora_scale\":2.0,\"lora_round\":\"trainer\","
                   "\"control\":false,\"delta_rms_match\":false,\"zero_gates\":{\"p1\":true}}");
        fs::create_directories(dir / "coda");
        write_text((dir / "coda" / "adapter_config.json").string(),
                   "{\"adapter_layers\":[2],\"targets\":[\"wq_a\"]}");
        Rng rng;
        std::vector<STEntry> coda_t;
        emit_pair(coda_t, "blocks.2.attn.linears.wq_a", BundleDimsFor("wq_a", 64), 8, rng, spec);
        write_safetensors((dir / "coda" / "adapter.safetensors").string(), coda_t);
        DsLoopBundleHost h;
        std::string err;
        const bool ok = ds41_loop_parse_host(dir.string(), 4, h, err);
        check(ok, "v41-style metadata + partial coda [2] accepted");
        check(ok && h.coda_lora.size() == 1 && h.coda_lora.count(2) == 1 && h.coda_lora.count(3) == 0,
              "v41-style partial coda keeps frozen trailing layer absent");
    }

    // Strict metadata refusals: delta_rms_match=true, unknown lora_round, unknown format, bad zero_gates, bad targets.
    {
        auto check_bad_meta = [&](const char* name, const std::string& json) {
            const fs::path dir = base / name;
            BundleSpec spec;
            build_bundle(dir, spec);
            write_text((dir / "loop.json").string(), json);
            DsLoopBundleHost h;
            std::string err;
            check(!ds41_loop_parse_host(dir.string(), 0, h, err) && !err.empty(), name);
        };
        check_bad_meta("reject_delta_rms_match_true",
                       "{\"core\":[0,2],\"passes\":2,\"hidden\":64,\"hc_mult\":4,\"entry_rank\":8,\"lora_rank\":8,"
                       "\"lora_scale\":2.0,\"delta_rms_match\":true}");
        check_bad_meta("reject_delta_rms_match_nonbool",
                       "{\"core\":[0,2],\"passes\":2,\"hidden\":64,\"hc_mult\":4,\"entry_rank\":8,\"lora_rank\":8,"
                       "\"lora_scale\":2.0,\"delta_rms_match\":\"false\"}");
        check_bad_meta("reject_unknown_lora_round",
                       "{\"core\":[0,2],\"passes\":2,\"hidden\":64,\"hc_mult\":4,\"entry_rank\":8,\"lora_rank\":8,"
                       "\"lora_scale\":2.0,\"lora_round\":\"prescaled\"}");
        check_bad_meta("reject_unknown_format",
                       "{\"format\":\"sushi-dsv41-loop-v99\",\"core\":[0,2],\"passes\":2,\"hidden\":64,\"hc_mult\":4,"
                       "\"entry_rank\":8,\"lora_rank\":8,\"lora_scale\":2.0}");
        check_bad_meta("reject_bad_zero_gates",
                       "{\"core\":[0,2],\"passes\":2,\"hidden\":64,\"hc_mult\":4,\"entry_rank\":8,\"lora_rank\":8,"
                       "\"lora_scale\":2.0,\"zero_gates\":{\"p1\":1}}");

        const fs::path dir_tgt = base / "reject_bad_targets";
        BundleSpec spec;
        build_bundle(dir_tgt, spec);
        write_text((dir_tgt / "core" / "adapter_config.json").string(),
                   "{\"adapter_layers\":[0,1],\"targets\":[]}");
        DsLoopBundleHost h;
        std::string err;
        check(!ds41_loop_parse_host(dir_tgt.string(), 0, h, err) && !err.empty(), "empty targets array rejected");
    }

    fs::remove_all(base);
}

// ---- device helper ---------------------------------------------------------------------------------------------

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) {
        if (count) cudaMalloc((void**) &p, count * sizeof(T));
    }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void from(const std::vector<T>& v) { cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); }
    std::vector<T> to() const {
        std::vector<T> v(n);
        cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

// ---- reference math (double) -----------------------------------------------------------------------------------

double rms_d(const double* x, int D) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += x[i] * x[i];
    return std::sqrt(s / D + 1e-6);
}

// Reference entry_apply -> out[T,hc,D].  A [2D, r] row-major, B [r, D] row-major, gs/gm [hc, D].
std::vector<double> ref_entry(const std::vector<float>& anchor, const std::vector<float>& s,
                              const std::vector<float>& gs, const std::vector<float>& gm, const std::vector<float>& A,
                              const std::vector<float>& B, int rank, bool is_zero, int T, int hc, int D) {
    const size_t n = (size_t) T * hc * D;
    std::vector<double> out(n);
    if (is_zero) {
        for (size_t i = 0; i < n; ++i) out[i] = anchor[i];
        return out;
    }
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < hc; ++h) {
            const size_t base = ((size_t) t * hc + h) * D;
            std::vector<double> a(D), ss(D);
            for (int j = 0; j < D; ++j) { a[j] = anchor[base + j]; ss[j] = s[base + j]; }
            const double rms_a = rms_d(a.data(), D);
            const double rms_s = rms_d(ss.data(), D);
            std::vector<double> ns(D), na(D);
            for (int j = 0; j < D; ++j) { ns[j] = ss[j] / rms_s; na[j] = a[j] / rms_a; }
            const double rms_ns = rms_d(ns.data(), D);
            std::vector<double> pair(2 * D);
            for (int j = 0; j < D; ++j) { pair[j] = ns[j]; pair[D + j] = na[j]; }
            std::vector<double> mid(rank, 0.0);
            for (int r = 0; r < rank; ++r) {
                double acc = 0.0;
                for (int k = 0; k < 2 * D; ++k) acc += pair[k] * A[(size_t) k * rank + r];
                mid[r] = acc;
            }
            for (int j = 0; j < D; ++j) {
                double delta = 0.0;
                for (int r = 0; r < rank; ++r) delta += mid[r] * B[(size_t) r * D + j];
                const double s_hat = ns[j] * (rms_a / rms_ns);
                const double gsh = std::tanh((double) gs[(size_t) h * D + j]);
                out[base + j] = a[j] + gsh * (s_hat - a[j]) + (double) gm[(size_t) h * D + j] * delta;
            }
        }
    }
    return out;
}

std::vector<double> ref_loop_cd(const std::vector<float>& fin, const std::vector<float>& ref, double omega, int T,
                                int hc, int D) {
    const size_t n = (size_t) T * hc * D;
    std::vector<double> out(n);
    if (omega == 0.0) { for (size_t i = 0; i < n; ++i) out[i] = fin[i]; return out; }
    for (int t = 0; t < T; ++t) for (int h = 0; h < hc; ++h) {
        const size_t base = ((size_t) t * hc + h) * D;
        std::vector<double> f(D), r(D), push(D);
        for (int j = 0; j < D; ++j) { f[j] = fin[base + j]; r[j] = ref[base + j]; push[j] = f[j] + omega * (f[j] - r[j]); }
        const double rf = rms_d(f.data(), D), rp = rms_d(push.data(), D);
        const double sc = rf / rp;
        for (int j = 0; j < D; ++j) out[base + j] = push[j] * sc;
    }
    return out;
}

// y[T,out] = (x[T,in] @ A[in,r]) @ B[r,out]
std::vector<double> ref_lora(const std::vector<float>& x, int in_dim, const std::vector<float>& A,
                             const std::vector<float>& B, int rank, int out_dim, int T) {
    std::vector<double> y((size_t) T * out_dim, 0.0);
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int r = 0; r < rank; ++r) {
                double m = 0.0;
                for (int i = 0; i < in_dim; ++i) m += (double) x[(size_t) t * in_dim + i] * A[(size_t) i * rank + r];
                acc += m * B[(size_t) r * out_dim + o];
            }
            y[(size_t) t * out_dim + o] = acc;
        }
    return y;
}

// out[T,G,gout] = for g: (attn[:,g,:] @ A[g]) @ B[g]
std::vector<double> ref_grouped(const std::vector<float>& attn, int G, int gin, const std::vector<float>& A,
                                const std::vector<float>& B, int rank, int gout, int T) {
    std::vector<double> out((size_t) T * G * gout, 0.0);
    for (int t = 0; t < T; ++t) for (int g = 0; g < G; ++g) for (int o = 0; o < gout; ++o) {
        double acc = 0.0;
        for (int r = 0; r < rank; ++r) {
            double m = 0.0;
            for (int i = 0; i < gin; ++i)
                m += (double) attn[((size_t) t * G + g) * gin + i] * A[((size_t) g * gin + i) * rank + r];
            acc += m * B[((size_t) g * rank + r) * gout + o];
        }
        out[((size_t) t * G + g) * gout + o] = acc;
    }
    return out;
}

double max_abs_diff(const std::vector<float>& got, const std::vector<double>& ref, int T, int stride) {
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const int row = (int) (i / stride), col = (int) (i % stride);
        const double d = std::fabs((double) got[(size_t) row * stride + col] - ref[i]);
        if (d > m) m = d;
        (void) T;
    }
    return m;
}

// ---- CUDA parity tests -----------------------------------------------------------------------------------------

// The old kernels put the unbounded row count in gridDim.y/z (capped at 65535), so a large prefill chunk was silently
// rejected and left scratch in the output.  These cross 65535 rows to prove the gridDim.x placement handles it; tiny
// widths keep the footprint well under budget.
void test_large_t() {
    {   // loop_cd: T * hc = 80000 rows
        const int T = 20000, hc = 4, D = 8;
        const double omega = 0.4;
        Rng rng;
        const size_t n = (size_t) T * hc * D;
        std::vector<float> fin(n), refv(n);
        for (float& x : fin) x = rng.next();
        for (float& x : refv) x = rng.next();
        Dev<float> dfin(n), dref(n), dout(n);
        if (!dfin.p) { check(false, "cudaMalloc in large-T loop_cd"); return; }
        dfin.from(fin); dref.from(refv);
        const bool launched = ds41_loop_cd(dfin.p, dref.p, (float) omega, T, hc, D, dout.p, nullptr);
        cudaDeviceSynchronize();
        check(launched, "large-T loop_cd launch ok (rows 80000 > 65535)");
        const std::vector<double> ref = ref_loop_cd(fin, refv, omega, T, hc, D);
        check(max_abs_diff(dout.to(), ref, T, D) < 1e-4, "large-T loop_cd parity");
    }
    {   // lora_add: T = 80000 rows in gridDim.x
        const int T = 80000, in_dim = 8, rank = 8, out_dim = 8;
        Rng rng;
        std::vector<float> x((size_t) T * in_dim), A((size_t) in_dim * rank), B((size_t) rank * out_dim);
        for (float& v : x) v = rng.next();
        for (float& v : A) v = rng.next();
        for (float& v : B) v = rng.next() * 0.1f;
        Dev<float> dx(x.size()), dA(A.size()), dB(B.size()), dy((size_t) T * out_dim);
        if (!dx.p) { check(false, "cudaMalloc in large-T lora"); return; }
        dx.from(x); dA.from(A); dB.from(B);
        cudaMemset(dy.p, 0, (size_t) T * out_dim * sizeof(float));
        const bool launched = ds41_lora_add(dx.p, in_dim, dy.p, out_dim, dA.p, dB.p, in_dim, out_dim, rank, T, nullptr,
                                            nullptr);
        cudaDeviceSynchronize();
        check(launched, "large-T lora_add launch ok (rows 80000 > 65535)");
        const std::vector<double> ref = ref_lora(x, in_dim, A, B, rank, out_dim, T);
        check(max_abs_diff(dy.to(), ref, T, out_dim) < 1e-3, "large-T lora_add parity");
    }
    {   // tiled lora_add parity across non-multiple boundaries (T=137, in_dim=67, rank=20, out_dim=73, strided x_ld/y_ld)
        const int T = 137, in_dim = 67, x_ld = 72, rank = 20, out_dim = 73, y_ld = 80;
        Rng rng;
        std::vector<float> x((size_t) T * x_ld), A((size_t) in_dim * rank), B((size_t) rank * out_dim);
        std::vector<float> y0((size_t) T * y_ld);
        for (float& v : x) v = rng.next();
        for (float& v : A) v = rng.next() * 0.25f;
        for (float& v : B) v = rng.next() * 0.25f;
        for (float& v : y0) v = rng.next();
        Dev<float> dx(x.size()), dA(A.size()), dB(B.size()), dy(y0.size());
        if (!dx.p) { check(false, "cudaMalloc in tiled lora parity"); return; }
        dx.from(x); dA.from(A); dB.from(B); dy.from(y0);
        const bool launched = ds41_lora_add(dx.p, x_ld, dy.p, y_ld, dA.p, dB.p, in_dim, out_dim, rank, T, nullptr, nullptr);
        cudaDeviceSynchronize();
        check(launched, "tiled lora_add launch ok (T=137, non-multiple dims)");
        const std::vector<float> got = dy.to();
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            std::vector<double> mid((size_t) rank, 0.0);
            for (int r = 0; r < rank; ++r)
                for (int k = 0; k < in_dim; ++k) mid[(size_t) r] += (double) x[(size_t) t * x_ld + k] * (double) A[(size_t) k * rank + r];
            for (int o = 0; o < out_dim; ++o) {
                double acc = (double) y0[(size_t) t * y_ld + o];
                for (int r = 0; r < rank; ++r) acc += mid[(size_t) r] * (double) B[(size_t) r * out_dim + o];
                max_d = std::max(max_d, std::fabs((double) got[(size_t) t * y_ld + o] - acc));
            }
            for (int o = out_dim; o < y_ld; ++o)
                max_d = std::max(max_d, std::fabs((double) got[(size_t) t * y_ld + o] - (double) y0[(size_t) t * y_ld + o]));
        }
        check(max_d < 1e-4, "tiled lora_add parity (non-multiple T/in/rank/out + stride)");
    }
}

void test_entry() {
    const int D = 64, hc = 4, rank = 8;
    for (const int T : {1, 8, 257}) {
        Rng rng;
        const size_t n = (size_t) T * hc * D;
        std::vector<float> anchor(n), s(n);
        for (float& x : anchor) x = rng.next();
        for (float& x : s) x = rng.next();
        std::vector<float> gs((size_t) hc * D), gm((size_t) hc * D);
        for (float& x : gs) x = rng.next();
        for (float& x : gm) x = rng.next() * 0.3f;
        std::vector<float> A((size_t) 2 * D * rank), B((size_t) rank * D);
        for (float& x : A) x = rng.next();
        for (float& x : B) x = rng.next();

        Dev<float> danchor(n), ds(n), dgs(gs.size()), dgm(gm.size()), dA(A.size()), dB(B.size()), dout(n);
        if (!danchor.p) { check(false, "cudaMalloc in entry test"); return; }
        danchor.from(anchor); ds.from(s); dgs.from(gs); dgm.from(gm); dA.from(A); dB.from(B);
        ds41_entry_apply(danchor.p, ds.p, dgs.p, dgm.p, dA.p, dB.p, rank, false, T, hc, D, dout.p, nullptr, nullptr);
        cudaDeviceSynchronize();
        const std::vector<double> ref = ref_entry(anchor, s, gs, gm, A, B, rank, false, T, hc, D);
        const double err = max_abs_diff(dout.to(), ref, T, D);
        char msg[128];
        std::snprintf(msg, sizeof msg, "entry_apply parity T=%d (err<1e-5)", T);
        check(err < 1e-5, msg);
        if (err >= 1e-5) std::fprintf(stderr, "  T=%d err=%.3e\n", T, err);
    }
}

void test_loop_cd() {
    const int D = 64, hc = 4;
    for (const double omega : {0.0, 0.3}) {
        for (const int T : {1, 8}) {
            Rng rng;
            const size_t n = (size_t) T * hc * D;
            std::vector<float> fin(n), refv(n);
            for (float& x : fin) x = rng.next();
            for (float& x : refv) x = rng.next();
            Dev<float> dfin(n), dref(n), dout(n);
            if (!dfin.p) { check(false, "cudaMalloc in loop_cd test"); return; }
            dfin.from(fin); dref.from(refv);
            ds41_loop_cd(dfin.p, dref.p, (float) omega, T, hc, D, dout.p, nullptr);
            cudaDeviceSynchronize();
            const std::vector<double> ref = ref_loop_cd(fin, refv, omega, T, hc, D);
            const double err = max_abs_diff(dout.to(), ref, T, D);
            char msg[128];
            std::snprintf(msg, sizeof msg, "loop_cd parity omega=%.1f T=%d (err<1e-5)", omega, T);
            check(err < 1e-5, msg);
        }
    }
}

void test_lora() {
    const int rank = 8, G = 8, gin = 48, gout = 16, lin = 96, lout = 160;
    for (const int T : {1, 8, 65}) {
        Rng rng;
        // standard
        std::vector<float> x((size_t) T * lin), A((size_t) lin * rank), B((size_t) rank * lout);
        for (float& v : x) v = rng.next();
        for (float& v : A) v = rng.next();
        for (float& v : B) v = rng.next() * 0.1f;
        Dev<float> dx(x.size()), dA(A.size()), dB(B.size()), dy((size_t) T * lout);
        if (!dx.p) { check(false, "cudaMalloc in lora test"); return; }
        dx.from(x); dA.from(A); dB.from(B);
        cudaMemset(dy.p, 0, (size_t) T * lout * sizeof(float));
        float* scratch = nullptr;
        cudaMalloc((void**) &scratch, (size_t) T * rank * sizeof(float));
        ds41_lora_add(dx.p, lin, dy.p, lout, dA.p, dB.p, lin, lout, rank, T, scratch, nullptr);
        cudaDeviceSynchronize();
        const std::vector<double> ref = ref_lora(x, lin, A, B, rank, lout, T);
        const double err = max_abs_diff(dy.to(), ref, T, lout);
        char msg[128];
        std::snprintf(msg, sizeof msg, "lora_add parity T=%d (err<1e-4)", T);
        check(err < 1e-4, msg);
        if (err >= 1e-4) std::fprintf(stderr, "  lora T=%d err=%.3e\n", T, err);
        cudaFree(scratch);

        // grouped wo_a
        std::vector<float> attn((size_t) T * G * gin), gA((size_t) G * gin * rank), gB((size_t) G * rank * gout);
        for (float& v : attn) v = rng.next();
        for (float& v : gA) v = rng.next();
        for (float& v : gB) v = rng.next() * 0.1f;
        Dev<float> dattn(attn.size()), dgA(gA.size()), dgB(gB.size()), doa((size_t) T * G * gout);
        dattn.from(attn); dgA.from(gA); dgB.from(gB);
        cudaMemset(doa.p, 0, (size_t) T * G * gout * sizeof(float));
        float* gscratch = nullptr;
        cudaMalloc((void**) &gscratch, (size_t) T * G * rank * sizeof(float));
        ds41_grouped_wo_a_lora_add(dattn.p, doa.p, dgA.p, dgB.p, G, gin, gout, rank, T, gscratch, nullptr);
        cudaDeviceSynchronize();
        const std::vector<double> gref = ref_grouped(attn, G, gin, gA, gB, rank, gout, T);
        const double gerr = max_abs_diff(doa.to(), gref, T, gout);
        std::snprintf(msg, sizeof msg, "grouped_wo_a_lora_add parity T=%d (err<1e-4)", T);
        check(gerr < 1e-4, msg);
        if (gerr >= 1e-4) std::fprintf(stderr, "  grouped T=%d err=%.3e\n", T, gerr);
        cudaFree(gscratch);
    }
}

void test_zero_identity() {
    const int D = 64, hc = 4, rank = 8, T = 8;
    Rng rng;
    const size_t n = (size_t) T * hc * D;
    std::vector<float> anchor(n), s(n);
    for (float& x : anchor) x = rng.next();
    for (float& x : s) x = rng.next();
    std::vector<float> gs((size_t) hc * D, 0.0f), gm((size_t) hc * D, 0.0f);
    std::vector<float> A((size_t) 2 * D * rank), B((size_t) rank * D, 0.0f);   // B = 0 (zero-gate bundle)
    for (float& x : A) x = rng.next();

    Dev<float> danchor(n), ds(n), dgs(gs.size()), dgm(gm.size()), dA(A.size()), dB(B.size()), dout(n);
    if (!danchor.p) { check(false, "cudaMalloc in zero-identity test"); return; }
    danchor.from(anchor); ds.from(s); dgs.from(gs); dgm.from(gm); dA.from(A); dB.from(B);

    // is_zero = false: the formula with gs = gm = 0 must return the anchor bit-for-bit.
    ds41_entry_apply(danchor.p, ds.p, dgs.p, dgm.p, dA.p, dB.p, rank, false, T, hc, D, dout.p, nullptr, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got = dout.to();
    bool bitwise = got.size() == anchor.size();
    if (bitwise) bitwise = std::memcmp(got.data(), anchor.data(), anchor.size() * sizeof(float)) == 0;
    check(bitwise, "zero-gate entry (is_zero=false) returns the anchor bit-for-bit");

    // is_zero = true: the copy path returns the anchor bit-for-bit too.
    cudaMemset(dout.p, 0, n * sizeof(float));
    ds41_entry_apply(danchor.p, ds.p, dgs.p, dgm.p, dA.p, dB.p, rank, true, T, hc, D, dout.p, nullptr, nullptr);
    cudaDeviceSynchronize();
    got = dout.to();
    check(std::memcmp(got.data(), anchor.data(), anchor.size() * sizeof(float)) == 0,
          "zero-gate entry (is_zero=true) copies the anchor bit-for-bit");

    // loop_cd with omega = 0 returns its input bit-for-bit.
    Dev<float> dout2(n);
    ds41_loop_cd(danchor.p, ds.p, 0.0f, T, hc, D, dout2.p, nullptr);
    cudaDeviceSynchronize();
    got = dout2.to();
    check(std::memcmp(got.data(), anchor.data(), anchor.size() * sizeof(float)) == 0,
          "loop_cd omega=0 returns its input bit-for-bit");
}

void test_load_upload() {
    // A bundle with a non-zero entry and the grouped wo_a, to drive DsLoopAdapter::load end to end: metadata, the
    // entry upload, lora_scale folded into b_eff, lora_for() lookup, and the weight byte total.
    const fs::path dir = fs::temp_directory_path() / "ds41_loop_test_upload";
    fs::remove_all(dir);
    BundleSpec spec;
    spec.zero_entry = false;
    spec.with_wo_a = true;
    if (!build_bundle(dir, spec)) { check(false, "upload bundle build"); return; }

    // The host parse gives the ground-truth b (pre-scale) to compare the device b_eff against.
    DsLoopBundleHost h;
    std::string err;
    if (!ds41_loop_parse_host(dir.string(), 2, h, err)) {
        check(false, "upload: host parse failed");
        std::fprintf(stderr, "  %s\n", err.c_str());
        fs::remove_all(dir);
        return;
    }

    DsLoopAdapter ad;
    std::string summary;
    const bool ok = ad.load(dir.string(), 2, summary, err);
    check(ok, "DsLoopAdapter::load ok");
    if (!ok) { std::fprintf(stderr, "  load: %s\n", err.c_str()); fs::remove_all(dir); return; }
    check(ad.is_loaded() && ad.active(), "loaded and active (passes >= 2)");
    check(ad.core_start() == 0 && ad.core_end() == 2, "core range");
    check(ad.passes() == 2 && ad.entry_rank() == 8, "passes / entry rank");
    check(ad.weight_bytes() > 0, "device weight bytes accounted");

    const DsEntryWeights* e = ad.entry_for_pass(1);
    check(e != nullptr && !e->is_zero && e->gs != nullptr && e->rank == 8, "entry p1 uploaded (non-zero)");
    check(ad.entry_for_pass(2) == nullptr, "entry_for_pass past trained_passes returns nullptr (no clamping)");

    // Requesting more passes than trained must be refused (no silent extrapolation/clamping).
    {
        DsLoopAdapter ad_over;
        basalt::models::deepseek41::DsLoopRuntimeCfg cfg_over;
        std::string s_over, e_over;
        check(!ad_over.upload(h, 3, cfg_over, 2, s_over, e_over) && !e_over.empty(),
              "upload refuses run_passes > trained_passes");
    }

    const DsLayerLoRA* ll = ad.lora_for(0);
    check(ll != nullptr && ll->wq_a.valid() && ll->wo_a.valid() && ll->any_attention(), "layer 0 wq_a + wo_a valid");

    // lora_scale folded into b_eff: b_eff[i] == host_b[i] * scale for the whole wq_a b tensor.
    if (e && ll) {
        const std::vector<float>& hb = h.core_lora.at(0).wq_a.b;
        std::vector<float> db(hb.size());
        cudaMemcpy(db.data(), ll->wq_a.b_eff, hb.size() * sizeof(float), cudaMemcpyDeviceToHost);
        bool scaled = true;
        for (size_t i = 0; i < hb.size(); ++i)
            if (db[i] != hb[i] * 2.0f) { scaled = false; break; }   // lora_scale = 2.0 in loop.json
        check(scaled, "b_eff carries the pre-folded lora_scale (2.0)");
    }

    ad.free();
    check(!ad.is_loaded() && ad.weight_bytes() == 0, "free() clears the bundle");

    // Verify dynamic LoopCD schedule (decay + answer override) and lora_scale_mult.
    {
        DsLoopAdapter ad2;
        basalt::models::deepseek41::DsLoopRuntimeCfg cfg;
        cfg.cd_omega = 0.30f;
        cfg.cd_decay_start = 6000;
        cfg.cd_decay_end = 12000;
        cfg.cd_min_omega = 0.0f;
        cfg.cd_answer_omega = 0.0f;
        cfg.lora_scale_mult = 0.5f;
        cfg.think_end_id = 128009;
        std::string s2;
        const bool ok2 = ad2.upload(h, 2, cfg, 2, s2, err);
        check(ok2 && ad2.cd_active(), "upload with dynamic LoopCD schedule ok");
        check(std::fabs(ad2.effective_cd_omega(0, false) - 0.30f) < 1e-6f, "omega before decay_start == 0.30");
        check(std::fabs(ad2.effective_cd_omega(6000, false) - 0.30f) < 1e-6f, "omega at decay_start == 0.30");
        check(std::fabs(ad2.effective_cd_omega(9000, false) - 0.15f) < 1e-6f, "omega at midpoint == 0.15");
        check(std::fabs(ad2.effective_cd_omega(12000, false) - 0.0f) < 1e-6f, "omega at decay_end == 0.0");
        check(std::fabs(ad2.effective_cd_omega(20000, false) - 0.0f) < 1e-6f, "omega after decay_end == 0.0");
        check(std::fabs(ad2.effective_cd_omega(500, true) - 0.0f) < 1e-6f, "omega after </think> == answer_omega (0.0)");
        check(ad2.think_end_id() == 128009, "think_end_id preserved");
        const DsLayerLoRA* ll2 = ad2.lora_for(0);
        if (ll2) {
            const std::vector<float>& hb = h.core_lora.at(0).wq_a.b;
            std::vector<float> db(hb.size());
            cudaMemcpy(db.data(), ll2->wq_a.b_eff, hb.size() * sizeof(float), cudaMemcpyDeviceToHost);
            bool scaled = true;
            for (size_t i = 0; i < hb.size(); ++i)
                if (std::fabs(db[i] - hb[i] * 1.0f) > 1e-6f) { scaled = false; break; }   // 2.0 * 0.5 == 1.0
            check(scaled, "b_eff folds lora_scale * lora_scale_mult (2.0 * 0.5 == 1.0)");
        }
        ad2.free();
    }

    // Verify deterministic ModelDesc::state_identity isolation (T=1 == stock empty; T=2 != T=3; omega & weight-sensitive).
    {
        basalt::models::deepseek41::DsLoopRuntimeCfg cfg0, cfg_cd;
        cfg_cd.cd_omega = 0.25f;
        cfg_cd.cd_decay_start = 6000;
        cfg_cd.cd_decay_end = 14000;
        const std::string id_t1 = basalt::models::deepseek41::ds41_loop_state_identity(h, 1, cfg0);
        const std::string id_t2 = basalt::models::deepseek41::ds41_loop_state_identity(h, 2, cfg0);
        const std::string id_t3 = basalt::models::deepseek41::ds41_loop_state_identity(h, 3, cfg0);
        const std::string id_cd = basalt::models::deepseek41::ds41_loop_state_identity(h, 2, cfg_cd);
        check(h.fingerprint != 0, "bundle fingerprint non-zero");
        check(id_t1.empty(), "state_identity empty at T=1 (matches stock cache)");
        check(!id_t2.empty() && id_t2 != id_t3, "state_identity distinct for T=2 vs T=3");
        check(id_t2 != id_cd, "state_identity distinct for omega=0 vs omega=0.25");
        DsLoopBundleHost h2;
        check(ds41_loop_parse_host(dir.string(), 2, h2, err) && h2.fingerprint == h.fingerprint,
              "bundle fingerprint deterministic across re-parse");
        h2.fingerprint ^= 1ull;
        check(basalt::models::deepseek41::ds41_loop_state_identity(h2, 2, cfg0) != id_t2,
              "state_identity changes when adapter fingerprint changes");
    }
    fs::remove_all(dir);
}

}  // namespace

int main() {
    // Pure host checks run even without a CUDA device (safe in CPU-only CI or beside a busy GPU).
    test_loader();
    test_layout_parity();
    if (g_fail > 0) {
        std::fprintf(stderr, "ds41_loop_adapter_test: %d of %d CPU checks FAILED\n", g_fail, g_checks);
        return 1;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("ds41_loop_adapter_test: CPU checks ok (%d checks); no CUDA device, skipping GPU checks\n",
                    g_checks);
        return 77;
    }
    // A tiny, safe footprint beside a running server.
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("skip\n"); return 77; }

    test_entry();
    test_loop_cd();
    test_lora();
    test_large_t();
    test_zero_identity();
    test_load_upload();

    if (g_fail > 0) {
        std::fprintf(stderr, "ds41_loop_adapter_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("ds41_loop_adapter_test: ok (%d checks)\n", g_checks);
    return 0;
}
