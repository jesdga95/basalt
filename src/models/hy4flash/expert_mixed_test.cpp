// Hy4 expert dtype metadata and native byte layout regression (no GPU execution).
#include "models/hy4flash/pack.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::hy4flash;

int main() {
    Geometry g;
    g.n_layers = 1;
    g.n_expert = 2;
    g.n_latent = g.n_ff_exp = 1536;
    std::vector<ExpertLayer> out;
    std::string err;
    // IQ3_S gate, IQ4_XS up/down, raw GGUF rows: 110 + 136 + 136 bytes per 256 values.
    constexpr uint64_t blob = 1536ull * 6 * (110 + 136 + 136);
    if (!parse_experts_layout("# experts v7\n0 21 23 0 " + std::to_string(blob) + " 23\n",
                              g, 2 * blob, out, err)) {
        std::printf("FAIL: v7 IQ3_S/IQ4_XS parse: %s\n", err.c_str());
        return 1;
    }
    if (out[0].blob_offset(1) != blob || out[0].total_bytes(2) != 2 * blob) return 2;
    if (out[0].up_type != 23 || out[0].up_type_of(1) != 23) return 3;
    if (parse_experts_layout("# experts v7\n0 21 23 0 " + std::to_string(blob) + " 23\n",
                             g, 2 * blob - 1, out, err)) {
        std::puts("FAIL: truncated v7 experts section accepted");
        return 4;
    }
    struct Triple { int gate, up, down, gate_block, up_block, down_block; };
    // Independent GGUF block byte counts, all at 256 values per block.
    const Triple triples[] = {
        {23, 23, 23, 136, 136, 136}, {13, 13, 23, 176, 176, 136},
        {21, 23, 23, 110, 136, 136}, {13, 13, 13, 176, 176, 176},
        {23, 13, 13, 136, 176, 176}, {13, 14, 23, 176, 210, 136},
        {14, 13, 14, 210, 176, 210}, {14, 23, 23, 210, 136, 136},
        {23, 21, 23, 136, 110, 136}, {23, 21, 21, 136, 110, 110},
    };
    for (const Triple& t : triples) {
        const uint64_t gate_bytes = 1536ull * 6 * t.gate_block;
        const uint64_t up_bytes = 1536ull * 6 * t.up_block;
        const uint64_t bytes = gate_bytes + up_bytes + 1536ull * 6 * t.down_block;
        const std::string line = "0 " + std::to_string(t.gate) + " " + std::to_string(t.down) +
                                 " 0 " + std::to_string(bytes) + " " + std::to_string(t.up) + "\n";
        if (!parse_experts_layout("# experts v7\n" + line, g, 2 * bytes, out, err) ||
            out[0].gu_type_of(0) != t.gate || out[0].up_type_of(1) != t.up ||
            out[0].d_type_of(1) != t.down) return 5;
        basalt::kernels::cpu::NativeFmt f;
        if (!basalt::kernels::cpu::native_fmt(out[0].gu_type, out[0].d_type, 1536, 1536,
                                              f, err, 10.f, out[0].up_type) ||
            f.up_type != t.up || f.up_off != gate_bytes || f.down_off != gate_bytes + up_bytes ||
            f.bytes != bytes) {
            std::printf("FAIL: CPU layout %d/%d/%d: %s\n", t.gate, t.up, t.down, err.c_str());
            return 6;
        }
        std::printf("PASS: native byte layout %d/%d/%d: up=%zu down=%zu bytes=%zu\n",
                    t.gate, t.up, t.down, f.up_off, f.down_off, f.bytes);
    }
    const std::string v8 = "# experts v8\n0 21 23 0 " + std::to_string(blob) + " 23\n" +
        "e 0 0 21 23 23 " + std::to_string(blob) + "\ne 0 1 23 21 21 " +
        std::to_string(1536ull * 6 * (136 + 110 + 110)) + "\n";
    if (!parse_experts_layout(v8, g, 2 * blob, out, err) ||
        out[0].up_type_of(0) != 23 || out[0].up_type_of(1) != 21 ||
        out[0].expert_up_type != std::vector<int>({23, 21}) || out[0].blob_offset(1) != blob) return 7;
    if (!parse_experts_layout("# experts v6\n0 23 23 0 1\n", g, 2, out, err) ||
        out[0].up_type != out[0].gu_type || out[0].up_type_of(1) != 23) return 8;
    if (parse_experts_layout("# experts v7\n0 21 23 0 1\n", g, 2, out, err) ||
        !parse_experts_layout("# experts v7\n0 192 192 0 1 194\n", g, 2, out, err) ||
        parse_experts_layout("# experts v7\n0 -1 23 0 1 23\n", g, 2, out, err) ||
        parse_experts_layout("# experts v7\n0 4294967317 23 0 1 23\n", g, 2, out, err) ||
        parse_experts_layout("# experts v7\n0 9999 23 0 1 23\n", g, 2, out, err) ||
        parse_experts_layout("# experts v7\n0 21 23 0 18446744073709551615 23\n", g, 2, out, err)) return 9;
    // Independent expected codecs and block sizes, not generated from the kernel's format list.
    const int types[] = {16, 21, 22, 23, 13, 14};
    const int blocks[] = {66, 110, 82, 136, 176, 210};
    int cases = 0;
    for (int gi = 0; gi < 6; ++gi) for (int ui = 0; ui < 6; ++ui) for (int di = 0; di < 6; ++di) {
        const int gate = types[gi], up = types[ui], down = types[di];
        const uint64_t gb = 1536ull * 6 * blocks[gi], ub = 1536ull * 6 * blocks[ui];
        const uint64_t bytes = gb + ub + 1536ull * 6 * blocks[di];
        const std::string line = "0 " + std::to_string(gate) + " " + std::to_string(down) + " 0 " +
                                 std::to_string(bytes) + " " + std::to_string(up) + "\n";
        basalt::kernels::cpu::NativeFmt fmt;
        if (!parse_experts_layout("# experts v7\n" + line, g, 2 * bytes, out, err) ||
            out[0].up_type != up || !basalt::kernels::cpu::native_fmt(gate, down, 1536, 1536, fmt, err, 10.f, up) ||
            fmt.up_off != gb || fmt.down_off != gb + ub || fmt.bytes != bytes) {
            std::printf("FAIL matrix %d/%d/%d: %s\n", gate, up, down, err.c_str());
            return 10;
        }
        ++cases;
    }
    std::printf("PASS: %d synthetic codec layouts, v6/v7/v8 and bounds\n", cases);
    return 0;
}
