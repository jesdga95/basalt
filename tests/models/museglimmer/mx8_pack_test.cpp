// tests/models/museglimmer/mx8_pack_test.cpp - text_table on tensor tables built here (CPU, no pack): an 8-bit (MXFP8)
// table is accepted and sets Pack::mx8, an NVFP4 table is left to the loader, and an 8-bit table with a matrix of
// another type, a missing matrix, a wrong byte count, or one of an NVFP4 pack's tensors is refused by that tensor's name.
#include "models/museglimmer/pack.hpp"

#include <cstdio>
#include <string>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

constexpr int kTypeBF16 = 30, kTypeNvfp4Planes = 45;

void add(mg::Pack& p, const std::string& name, int type, int64_t rows, int64_t K, uint64_t bytes) {
    mg::TensorRef t;
    t.name = name, t.type = type, t.bytes = bytes;
    t.shape = {(uint64_t) K, (uint64_t) rows};
    p.tensors[name] = t;
}

mg::Geometry geometry() {
    mg::Geometry g;
    g.n_layers = 2, g.n_embd = 256, g.n_vocab = 300, g.n_ff = 512;
    g.n_head = 2, g.n_kv = 1, g.hd = 128;
    return g;
}

// The text matrices of the small geometry in one format: MXFP8 with gate and up stacked, or NVFP4 planes with their
// tensor scales and separate gate and up. The tower's and the drafter's tensors are an NVFP4 pack's in both.
mg::Pack table(bool mx8) {
    mg::Pack p;
    p.geo = geometry();
    const mg::Geometry& g = p.geo;
    const int64_t E = g.n_embd, F = g.n_ff, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const auto mat = [&](const std::string& name, int64_t rows, int64_t K) {
        if (mx8) return add(p, name + ".weight", mg::kTypeMxfp8, rows, K, mg::mx8_bytes(rows, K));
        add(p, name + ".weight", kTypeNvfp4Planes, rows, K, (uint64_t) (rows * K / 2 + rows * K / 16));
        add(p, name + ".scale", 0, 1, 1, 4);
    };
    mat("token_embd", g.vocab_rows(), E);
    mat("output", g.vocab_rows(), E);
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        mat(b + "attn_qgkv", 2 * qd + 2 * kd, E);
        mat(b + "attn_output", E, qd);
        if (mx8) mat(b + "ffn_gate_up", 2 * F, E);
        else mat(b + "ffn_gate", F, E), mat(b + "ffn_up", F, E);
        mat(b + "ffn_down", E, F);
        add(p, b + "attn_norm.weight", kTypeBF16, 1, E, (uint64_t) E * 2);
    }
    add(p, "v.blk.0.attn_q.weight", kTypeNvfp4Planes, 128, 128, 128 * 128 / 2 + 128 * 128 / 16);
    add(p, "v.blk.0.attn_q.scale", 0, 1, 1, 4);
    add(p, "v.blk.0.attn_q.input_scale", 0, 1, 1, 4);
    add(p, "dflash.blk.0.ffn_gate.weight", kTypeNvfp4Planes, 128, 128, 128 * 128 / 2 + 128 * 128 / 16);
    add(p, "dflash.blk.0.ffn_gate.scale", 0, 1, 1, 4);
    return p;
}

// text_table refuses `p`, naming `tensor` in the error.
void refused(mg::Pack p, const std::string& tensor, const char* what) {
    std::string err;
    const bool ok = mg::text_table(p, err);
    check(!ok && err.find(tensor) != std::string::npos, what);
    if (ok || err.find(tensor) == std::string::npos) std::printf("  error: \"%s\"\n", err.c_str());
}

}  // namespace

int main() {
    std::string err;
    for (int bits : {6, 8}) {
        for (bool attention : {false, true}) {
            mg::Pack p = table(true);
            for (auto& [name, t] : p.tensors) {
                if (t.type != mg::kTypeMxfp8) continue;
                const int b = name.find(".ffn_") != std::string::npos ? bits :
                              attention && name.find(".attn_") != std::string::npos ? 8 : 0;
                t.type = b == 6 ? mg::kGroup6 : b ? mg::kGroup8 : kTypeBF16;
                t.bytes = b ? mg::grouped_bytes(b, t.shape[1], t.shape[0]) : 2 * t.shape[0] * t.shape[1];
            }
            check(mg::text_table(p, err) && !p.mx8 && p.geo.mlp_bits == bits && p.geo.attention_int8 == attention,
                  "the table selects grouped projections");
            const std::string target = "blk.1.attn_output.weight";
            --p.tensors[target].bytes;
            refused(p, target, "truncated attention");
            ++p.tensors[target].bytes;
            p.tensors[target].type = mg::kGroup6;
            refused(p, target, "unexpected attention type");
        }
    }
    {
        mg::Pack p = table(true);
        check(mg::text_table(p, err) && p.mx8, "an 8-bit table is accepted and sets mx8");
        if (!err.empty()) std::printf("  error: \"%s\"\n", err.c_str());
    }
    {
        mg::Pack p = table(false);
        p.mx8 = true;
        check(mg::text_table(p, err) && !p.mx8, "an NVFP4 table is left to the loader, mx8 cleared");
    }
    {
        mg::Pack p = table(true);
        mg::TensorRef& t = p.tensors["blk.1.attn_output.weight"];
        t.type = kTypeNvfp4Planes;
        refused(p, "blk.1.attn_output.weight", "a matrix of another type among MXFP8 ones");
    }
    {
        mg::Pack p = table(true);
        p.tensors.erase("blk.0.ffn_gate_up.weight");
        refused(p, "blk.0.ffn_gate_up.weight", "a missing matrix");
    }
    {
        mg::Pack p = table(true);
        p.tensors.erase("output.weight");
        refused(p, "output.weight", "a missing head");
    }
    {
        mg::Pack p = table(true);
        p.tensors["blk.0.ffn_down.weight"].bytes -= 132;
        refused(p, "blk.0.ffn_down.weight", "a wrong byte count");
    }
    {
        mg::Pack p = table(true);
        mg::TensorRef& t = p.tensors["blk.1.attn_qgkv.weight"];
        std::swap(t.shape[0], t.shape[1]);
        refused(p, "blk.1.attn_qgkv.weight", "a shape of [rows, K]");
    }
    const mg::Geometry g = geometry();
    {
        mg::Pack p = table(true);
        add(p, "blk.0.ffn_gate.weight", mg::kTypeMxfp8, g.n_ff, g.n_embd, mg::mx8_bytes(g.n_ff, g.n_embd));
        refused(p, "blk.0.ffn_gate.weight", "a separate gate projection");
    }
    {
        mg::Pack p = table(true);
        add(p, "blk.1.ffn_up.weight", mg::kTypeMxfp8, g.n_ff, g.n_embd, mg::mx8_bytes(g.n_ff, g.n_embd));
        refused(p, "blk.1.ffn_up.weight", "a separate up projection");
    }
    {
        mg::Pack p = table(true);
        add(p, "output.scale", 0, 1, 1, 4);
        refused(p, "output.scale", "a tensor scale");
    }
    {
        mg::Pack p = table(true);
        add(p, "blk.0.attn_qgkv.input_scale", 0, 1, 1, 4);
        refused(p, "blk.0.attn_qgkv.input_scale", "an input scale");
    }
    {
        mg::Pack p = table(true);
        add(p, "blk.0.ffn_down.stq", 200, g.n_embd, g.n_ff, mg::stq_pair_blob_bytes(g.n_embd, g.n_ff, 40));
        refused(p, "blk.0.ffn_down.stq", "an STQ tensor");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
