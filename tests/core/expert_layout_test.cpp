// tests/core/expert_layout_test.cpp - the expert layout text (a .basalt's `experts.layout` section), without a model
// or a GPU.
//
//   1. The layouts of real models (tests/data/native_experts: Q2_0, IQ2_XS, IQ3_XXS, IQ3_S, IQ1_M, a second IQ2_XS)
//      parse to the fields of each line, and the totals agree with the header's.
//   2. A newer version, an empty text, a gap between layers, a malformed line and a blob size that does not match
//      the formats are refused; columns past the fifth are ignored before v7.
//   3. v7's sixth column, the up rows' type: a mixed layer's offsets and sizes, a missing column and a mix that
//      cannot share a layer refused.
//   4. Tensor mode's halves: a copy leaves the process-wide layout whole, and halving that layout gives the same copy.
//   5. Flash-Next's shipped profile follows the layout and the number of cards.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "models/qwen4exp/cli/default_profile.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using basalt::kernels::cpu::ExpertLayout;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool load(const std::string& text, int64_t n_layers, int64_t n_expert, std::string& err) {
    err.clear();
    return basalt::kernels::cpu::expert_layout_load_text(text, n_layers, n_expert, err, 2560, 640);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream buf;
    buf << in.rdbuf();
    return buf.str();
}

// ---- 5. the shipped profile a start picks
void default_profiles(const std::string& data) {
    using basalt::models::qwen4exp::cli::default_profile;
    const ExpertLayout& L = basalt::kernels::cpu::expert_layout();
    const std::string key = "qwen4exp-48x512";
    std::string err;
    check(load(read_file(data + "/coder-iq1_m.txt"), 48, 512, err) && !L.one_blob_size(), "iq1_m: the layers' sizes differ");
    check(default_profile(key, true, L) == key + "-mixed.prof", "one card, sizes differ: the mixed profile");
    check(default_profile(key, false, L) == key + ".prof", "several cards: the base profile");
    check(default_profile("qwen4exp-40x256", true, L) == "qwen4exp-40x256.prof", "another model: its own profile");
    check(load(read_file(data + "/q2_0.txt"), 48, 512, err) && L.one_blob_size(), "q2_0: one size");
    check(default_profile(key, true, L) == key + ".prof", "one card, one size: the base profile");
}

// ---- 1. the real models' layouts
void real_layouts(const std::string& data) {
    for (const char* name : {"q2_0", "iq2_xs", "iq3_xxs", "iq3_s", "coder-iq1_m", "swift-iq2_xs"}) {
        const std::string text = read_file(data + "/" + name + ".txt");
        std::string err;
        const bool ok = load(text, 48, 512, err);
        check(ok, std::string(name) + ": loads" + (ok ? "" : ": " + err));
        if (!ok) continue;
        const ExpertLayout& L = basalt::kernels::cpu::expert_layout();
        std::istringstream in(text);
        std::string line;
        long long hdr_n = -1, hdr_total = -1;
        bool same = L.native && L.n_layers == 48;
        uint64_t max_blob = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                if (line.find("(n_expert ") == std::string::npos) continue;
                std::istringstream h(line.substr(line.find("(n_expert ") + 10));
                char comma = 0;
                std::string word;
                h >> hdr_n >> comma >> word >> hdr_total;   // "(n_expert N, total T)"
                continue;
            }
            std::istringstream ss(line);
            long long l = 0, gt = 0, dt = 0;
            unsigned long long off = 0, blob = 0;
            ss >> l >> gt >> dt >> off >> blob;
            same = same && L.fmt[(size_t) l].gu_type == gt && L.fmt[(size_t) l].d_type == dt &&
                   L.offset[(size_t) l] == off && L.bytes[(size_t) l] == blob;
            if (blob > max_blob) max_blob = blob;
        }
        same = same && L.n_expert == hdr_n && (long long) L.total == hdr_total && L.max_blob == max_blob;
        check(same, std::string(name) + ": every field as its line, totals as the header (v" +
                        std::to_string(L.version) + ", n_expert " + std::to_string(L.n_expert) + ")");
    }
}

// ---- 2. the refusals
std::string layout(int version, int64_t blob, const std::string& extra_column, int n_expert = 2,
                   const std::string& types = "12 7") {
    std::string s = "# experts v" + std::to_string(version) + ": layer gu_type d_type offset blob_bytes (n_expert " +
                    std::to_string(n_expert) + ", total " + std::to_string(2 * blob * n_expert) + ")\n";
    s += "0 " + types + " 0 " + std::to_string(blob) + extra_column + "\n";
    s += "1 " + types + " " + std::to_string(blob * n_expert) + " " + std::to_string(blob) + extra_column + "\n";
    return s;
}

void refusals() {
    basalt::kernels::cpu::NativeFmt f;
    std::string err;
    if (!basalt::kernels::cpu::native_fmt(12, 7, 2560, 640, f, err)) {
        check(false, "Q4_K/Q5_1 native format: " + err);
        return;
    }
    const int64_t blob = (int64_t) f.bytes;
    check(load(layout(5, blob, ""), 2, 512, err), "a v5 layout loads" + (err.empty() ? "" : ": " + err));
    check(load(layout(3, blob, " 100 200 300 shard.gguf"), 2, 512, err),
          "columns past the fifth are ignored" + (err.empty() ? "" : ": " + err));
    check(!load(layout(9, blob, ""), 2, 512, err) && err.find("v9") != std::string::npos, "v9 is refused");
    // NVFP4: the blob carries a 16-byte FP32 scale tail after down, counted in the blob size
    basalt::kernels::cpu::NativeFmt nv;
    check(basalt::kernels::cpu::native_fmt(40, 40, 2560, 640, nv, err) && nv.tail == 16 &&
              nv.bytes == 2 * 640 * (2560 / 64 * 36) + 2560 * (640 / 64 * 36) + 16,
          "NVFP4 blob is 2,764,816 B with its scale tail" + (err.empty() ? "" : ": " + err));
    check(load(layout(6, (int64_t) nv.bytes, "", 2, "40 40"), 2, 512, err),
          "a v6 NVFP4 layout loads" + (err.empty() ? "" : ": " + err));
    check(!load(layout(6, (int64_t) nv.bytes - 16, "", 2, "40 40"), 2, 512, err),
          "an NVFP4 blob without its tail is refused");
    // Each order has a different payload size and exactly one scale tail.
    check(load(layout(6, 3584016, "", 2, "40 8"), 2, 512, err), "NVFP4 gate/up and Q8_0 down");
    check(load(layout(6, 4403216, "", 2, "8 40"), 2, 512, err), "Q8_0 gate/up and NVFP4 down");
    check(!load(layout(6, 3584000, "", 2, "40 8"), 2, 512, err), "missing NVFP4 gate/up tail");
    check(!load(layout(6, 4403200, "", 2, "8 40"), 2, 512, err), "missing NVFP4 down tail");
    check(!basalt::kernels::cpu::native_fmt(40, 8, 2560, 640, nv, err, 0.f, 8), "mixed NVFP4 gate and up are refused");
    check(!basalt::kernels::cpu::native_fmt(40, 7, 2560, 640, nv, err), "NVFP4 gate/up with a Q5_1 down is refused");
    check(!load(std::string(), 2, 512, err), "an empty layout is refused");
    check(!load(layout(5, blob, "").substr(0, layout(5, blob, "").rfind("1 12 7")), 2, 512, err),
          "a missing layer is refused");
    check(!load(layout(5, blob + 8, ""), 2, 512, err), "a blob size that does not match the formats is refused");
    check(!load("# experts v5: x\n0 12 seven 0 1\n", 1, 512, err), "a malformed line is refused");
}

// ---- 3. v7: gate and up of their own types
void mixed() {
    namespace c = basalt::kernels::cpu;
    std::string err;
    c::NativeFmt m, s, x;
    const bool ok = c::native_fmt(22, 42, 2560, 640, m, err, 0.f, 16) && c::native_fmt(22, 42, 2560, 640, s, err) &&
                    c::native_fmt(16, 42, 2560, 640, x, err);
    check(ok && m.up_type == 16 && m.gu_row == s.gu_row && m.up_row == x.gu_row && m.up_off == s.up_off &&
              m.down_off == 640 * (s.gu_row + x.gu_row) && m.bytes == m.down_off + 2560 * s.d_row && m.gu_act == x.gu_act,
          "IQ2_S gate with IQ2_XXS up: rows, offsets and blob from both types" + (err.empty() ? "" : ": " + err));
    check(s.up_type == 22 && s.up_row == s.gu_row && s.down_off == 2 * s.up_off, "a uniform layer's up is its gate's");
    const int64_t blob = (int64_t) m.bytes;
    check(load(layout(7, blob, " 16", 2, "22 42"), 2, 512, err) && c::expert_layout().fmt[1].up_type == 16 &&
              c::expert_layout().fmt[1].up_off == m.up_off && c::expert_layout().total == (uint64_t) (4 * blob),
          "a v7 layout with a mixed layer loads" + (err.empty() ? "" : ": " + err));
    check(load(layout(7, (int64_t) s.bytes, " 22", 2, "22 42"), 2, 512, err) && c::expert_layout().fmt[0].up_type == 22,
          "a v7 uniform line loads" + (err.empty() ? "" : ": " + err));
    check(!load(layout(7, blob, "", 2, "22 42"), 2, 512, err), "a v7 line without its up type is refused");
    check(!load(layout(5, blob, " 16", 2, "22 42"), 2, 512, err), "a v5 layout never reads a sixth column");
    check(!c::native_fmt(22, 42, 2560, 640, x, err, 0.f, 42) && !c::native_fmt(40, 40, 2560, 640, x, err, 0.f, 22) &&
              !c::native_fmt(22, 42, 2560, 640, x, err, 0.f, 8),
          "Q2_0, NVFP4 or another activation format beside a different type is refused");
}

// ---- 4. v8: per-expert types and sizes (STQ-Trellis mixed bitrates)
void per_expert() {
    namespace c = basalt::kernels::cpu;
    std::string err;
    c::NativeFmt f_exl3;
    std::string exl3_err;
    check(c::native_fmt(c::kExl3TypeBase + 4, c::kExl3TypeBase + 4, 2560, 640, f_exl3, exl3_err) && f_exl3.bytes > 0,
          "valid EXL3 mul1 native_fmt is accepted" + (exl3_err.empty() ? "" : ": " + exl3_err));
    const int t40 = c::kStqPairTypeBase + (40 - 24) / 2;   // n = 40 (2.5 bpw)
    const int t32 = c::kStqPairTypeBase + (32 - 24) / 2;   // n = 32 (2.0 bpw)
    const int t24 = c::kStqPairTypeBase + (24 - 24) / 2;   // n = 24 (1.5 bpw)
    c::NativeFmt f40, f32, f24, f32_24;
    const bool ok = c::native_fmt(t40, t40, 2560, 640, f40, err) && c::native_fmt(t32, t32, 2560, 640, f32, err) &&
                    c::native_fmt(t24, t24, 2560, 640, f24, err) && c::native_fmt(t32, t24, 2560, 640, f32_24, err);
    check(ok && f40.bytes > f32.bytes && f32.bytes > f32_24.bytes && f32_24.bytes > f24.bytes,
          "PAIR1 n=40/32/24/mixed native_fmt sizes strictly ordered" + (err.empty() ? "" : ": " + err));
    if (!ok) return;
    const uint64_t l0_total = f40.bytes + f32_24.bytes + f24.bytes;
    const uint64_t l1_total = 3 * f32.bytes;
    // layer 0: per-expert (out-of-order e lines); layer 1: uniform
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 3, total "
       << (l0_total + l1_total) << ")\n";
    os << "0 " << t40 << " " << t40 << " 0 " << f40.bytes << " " << t40 << "\n";
    os << "e 0 2 " << t24 << " " << t24 << " " << t24 << " " << f24.bytes << "\n";
    os << "e 0 0 " << t40 << " " << t40 << " " << t40 << " " << f40.bytes << "\n";
    os << "e 0 1 " << t32 << " " << t24 << " " << t32 << " " << f32_24.bytes << "\n";
    os << "1 " << t32 << " " << t32 << " " << l0_total << " " << f32.bytes << " " << t32 << "\n";
    check(load(os.str(), 2, 3, err), "a v8 mixed per-expert + uniform layout loads" + (err.empty() ? "" : ": " + err));
    const ExpertLayout& L = c::expert_layout();
    check(L.version == 8 && L.has_per_expert(0) && !L.has_per_expert(1) && L.total == l0_total + l1_total &&
              L.max_blob == f40.bytes && L.blob_offset(0, 0) == 0 && L.blob_offset(0, 1) == f40.bytes &&
              L.blob_offset(0, 2) == f40.bytes + f32_24.bytes && L.blob_size(0, 1) == f32_24.bytes &&
              L.gu_type(0, 1) == t32 && L.d_type(0, 1) == t24 && L.blob_offset(1, 2) == l0_total + 2 * f32.bytes,
          "v8 per-expert offsets, sizes, types and total match");
    // missing expert line refused
    std::string bad = os.str();
    bad.erase(bad.find("e 0 1"), bad.find('\n', bad.find("e 0 1")) - bad.find("e 0 1") + 1);
    check(!load(bad, 2, 3, err), "v8 layer missing an expert line is refused");
    // max_blob mismatch refused
    std::string bad_max = os.str();
    const std::string needle = "0 " + std::to_string(t40) + " " + std::to_string(t40) + " 0 " + std::to_string(f40.bytes);
    const std::string repl = "0 " + std::to_string(t40) + " " + std::to_string(t40) + " 0 " + std::to_string(f40.bytes + 16);
    bad_max.replace(bad_max.find(needle), needle.size(), repl);
    check(!load(bad_max, 2, 3, err), "v8 layer max_blob mismatch is refused");

    // Qwen4-35B-A3B geometry (2048 x 512) v8 per-expert PAIR1 layout + Exl3ExpertDesc parity across all 25 rates
    err.clear();
    const int t38 = c::kStqPairTypeBase + (38 - 24) / 2;
    const int t42 = c::kStqPairTypeBase + (42 - 24) / 2;
    const int t44 = c::kStqPairTypeBase + (44 - 24) / 2;
    c::NativeFmt q38_40, q42_44;
    const bool qok = c::native_fmt(t38, t40, 2048, 512, q38_40, err) &&
                     c::native_fmt(t42, t44, 2048, 512, q42_44, err);
    check(qok && q42_44.bytes > q38_40.bytes,
          "Qwen4-35B-A3B (2048x512) PAIR1 native_fmt mixed rates valid" + (err.empty() ? "" : ": " + err));
    if (qok) {
        std::ostringstream qos;
        const uint64_t qtot = q38_40.bytes + q42_44.bytes;
        qos << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 2, total " << qtot << ")\n";
        qos << "0 " << t42 << " " << t44 << " 0 " << q42_44.bytes << " " << t42 << "\n";
        qos << "e 0 0 " << t38 << " " << t40 << " " << t38 << " " << q38_40.bytes << "\n";
        qos << "e 0 1 " << t42 << " " << t44 << " " << t42 << " " << q42_44.bytes << "\n";
        const bool qload = c::expert_layout_load_text(qos.str(), 1, 2, err, 2048, 512);
        const ExpertLayout& QL = c::expert_layout();
        check(qload && QL.has_per_expert(0) && QL.blob_size(0, 0) == q38_40.bytes &&
                  QL.blob_size(0, 1) == q42_44.bytes && QL.layer_total_bytes(0) == qtot,
              "Qwen4-35B-A3B (2048x512) v8 per-expert layout loads cleanly" + (err.empty() ? "" : ": " + err));
    }
    bool desc_ok = true;
    for (int gn = c::kStqPairMinN; gn <= c::kStqPairMaxN; gn += 2) {
        const int dn = (gn + 2 <= c::kStqPairMaxN) ? gn + 2 : gn;
        const int gt = c::stq_pair_type_from_n(gn);
        const int dt = c::stq_pair_type_from_n(dn);
        const auto lay = basalt::kernels::exl3_expert_layout(gt, dt, 2048, 512);
        const auto desc = basalt::kernels::exl3_expert_desc_pair1(gt, dt, 2048, 512);
        desc_ok = desc_ok && desc.gu_n == gn && desc.d_n == dn && desc.up_off == lay.up_off &&
                  desc.down_off == lay.down_off &&
                  desc.vec_off == lay.bytes - c::exl3_vec_bytes(2048, 512) && desc.gu_mult != 0 &&
                  desc.d_mult != 0;
    }
    check(desc_ok, "exl3_expert_desc_pair1 matches exl3_expert_layout across all 25 PAIR1 rates (2048x512)");
}

// ---- 4. tensor mode's halves
void halves() {
    namespace c = basalt::kernels::cpu;
    std::string err;
    c::NativeFmt full, half;
    check(c::native_fmt(40, 40, 2048, 512, full, err) && c::native_fmt(40, 40, 2048, 256, half, err), "NVFP4 formats" + err);
    std::ostringstream text;
    text << "# experts v7 (n_expert 3)\n";
    for (int l = 0; l < 2; ++l) text << l << " 40 40 " << l * 3 * full.bytes << " " << full.bytes << " 40\n";
    check(c::expert_layout_load_text(text.str(), 2, 3, err, 2048, 512), "an NVFP4 2048 x 512 layout loads: " + err);
    const auto same = [](const ExpertLayout& L, const c::NativeFmt& f) {
        return L.total == 6 * f.bytes && L.max_blob == f.bytes && L.offset[1] == 3 * f.bytes && L.bytes[0] == f.bytes &&
               L.fmt[0].n_ff == f.n_ff && L.fmt[1].n_ff == f.n_ff;
    };
    ExpertLayout copy;
    check(c::expert_layout_halved(c::expert_layout(), copy, err) && same(copy, half), "the copy holds the halves");
    check(same(c::expert_layout(), full), "the process-wide layout stays whole");
    {
        const c::ExpertLayoutScope scope(copy);
        check(same(c::expert_layout(), half), "a scope holds the halves");
    }
    check(same(c::expert_layout(), full), "the end of the scope restores the whole layout");
    check(c::expert_layout_halve_ff(err) && same(c::expert_layout(), half), "halving the process-wide layout gives the same");
    check(!c::expert_layout_halve_ff(err) && same(c::expert_layout(), half), "a second halving is refused and changes nothing");
}
}  // namespace

int main(int argc, char** argv) {
    std::printf("expert_layout_test\n");
    if (argc < 2) {
        std::printf("usage: expert_layout_test <tests/data/native_experts>\n");
        return 2;
    }
    real_layouts(argv[1]);
    refusals();
    mixed();
    per_expert();
    halves();
    default_profiles(argv[1]);
    std::printf(g_fail ? "expert_layout_test: %d FAILED\n" : "expert_layout_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
