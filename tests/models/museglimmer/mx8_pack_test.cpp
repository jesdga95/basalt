// tests/models/museglimmer/mx8_pack_test.cpp - text_table on tensor tables built here (CPU, no pack): an 8-bit (MXFP8)
// table is accepted and sets Pack::mx8, an NVFP4 table is left to the loader, a mixed one is accepted with each layer's,
// the embedding's and the head's own format, and an 8-bit layer with a matrix of another type, a missing matrix, a wrong
// byte count, or one of an NVFP4 layer's tensors is refused by that tensor's name, as is an MXFP8 matrix in another layer.
#include "models/museglimmer/pack.hpp"

#include <cstdio>
#include <string>
#include <vector>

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

// The text matrices of the small geometry, the embedding, the head and each layer in one format each: MXFP8 with gate and
// up stacked, or NVFP4 planes with their tensor scales and separate gate and up. The tower's and the drafter's tensors are
// an NVFP4 pack's in all.
mg::Pack mixed(bool embd, bool head, const std::vector<bool>& layers) {
    mg::Pack p;
    p.geo = geometry();
    const mg::Geometry& g = p.geo;
    const int64_t E = g.n_embd, F = g.n_ff, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const auto mat = [&](bool mx8, const std::string& name, int64_t rows, int64_t K) {
        if (mx8) return add(p, name + ".weight", mg::kTypeMxfp8, rows, K, mg::mx8_bytes(rows, K));
        add(p, name + ".weight", kTypeNvfp4Planes, rows, K, (uint64_t) (rows * K / 2 + rows * K / 16));
        add(p, name + ".scale", 0, 1, 1, 4);
    };
    mat(embd, "token_embd", g.vocab_rows(), E);
    mat(head, "output", g.vocab_rows(), E);
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const bool mx8 = layers[(size_t) l];
        mat(mx8, b + "attn_qgkv", 2 * qd + 2 * kd, E);
        mat(mx8, b + "attn_output", E, qd);
        if (mx8) mat(mx8, b + "ffn_gate_up", 2 * F, E);
        else mat(mx8, b + "ffn_gate", F, E), mat(mx8, b + "ffn_up", F, E);
        mat(mx8, b + "ffn_down", E, F);
        add(p, b + "attn_norm.weight", kTypeBF16, 1, E, (uint64_t) E * 2);
    }
    add(p, "v.blk.0.attn_q.weight", kTypeNvfp4Planes, 128, 128, 128 * 128 / 2 + 128 * 128 / 16);
    add(p, "v.blk.0.attn_q.scale", 0, 1, 1, 4);
    add(p, "v.blk.0.attn_q.input_scale", 0, 1, 1, 4);
    add(p, "dflash.blk.0.ffn_gate.weight", kTypeNvfp4Planes, 128, 128, 128 * 128 / 2 + 128 * 128 / 16);
    add(p, "dflash.blk.0.ffn_gate.scale", 0, 1, 1, 4);
    return p;
}

mg::Pack table(bool mx8) { return mixed(mx8, mx8, {mx8, mx8}); }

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
    {
        mg::Pack p = table(true);
        check(mg::text_table(p, err) && p.mx8, "an 8-bit table is accepted and sets mx8");
        if (!err.empty()) std::printf("  error: \"%s\"\n", err.c_str());
        check(p.has_mx8 && !p.has_nvfp4 && p.embd_mx8 && p.head_mx8 && !p.fp4_dynamic && p.layer_mx8 == std::vector<bool>({true, true}),
              "an 8-bit table holds no NVFP4 text matrix");
        check(p.mx8_use().any && p.mx8_use().all, "an 8-bit pack sizes the MXFP8 scratch alone");
        check(mg::text_format(p) == "MXFP8", "an 8-bit pack's log name");
    }
    {
        mg::Pack p = table(false);
        p.mx8 = p.has_mx8 = p.embd_mx8 = p.head_mx8 = true;
        p.layer_mx8 = {true, true};
        check(mg::text_table(p, err) && !p.mx8, "an NVFP4 table is left to the loader, mx8 cleared");
        check(!p.has_mx8 && p.has_nvfp4 && !p.embd_mx8 && !p.head_mx8 && p.layer_mx8 == std::vector<bool>({false, false}),
              "an NVFP4 table clears every 8-bit flag");
        check(!p.mx8_use().any && !p.mx8_use().all, "an NVFP4 pack sizes the FP4 scratch alone");
        check(p.fp4_dynamic, "an NVFP4 MLP without input scales is scaled by token");
        for (const char* b : {"blk.0.", "blk.1."})
            for (const char* m : {"ffn_gate", "ffn_up", "ffn_down"}) add(p, std::string(b) + m + ".input_scale", 0, 1, 1, 4);
        check(mg::text_table(p, err) && !p.fp4_dynamic, "a release table's input scales are static");
        check(mg::text_format(p) == "NVFP4 as the release stores them", "an NVFP4 pack's log name");
    }
    for (const bool embd : {false, true})
        for (const bool head : {false, true})
            for (const bool first : {false, true}) {   // one 8-bit layer of two, beside either format of the two tables
                mg::Pack p = mixed(embd, head, {first, !first});
                err.clear();
                check(mg::text_table(p, err) && !p.mx8 && p.has_mx8 && p.has_nvfp4, "a mixed table is accepted");
                if (!err.empty()) std::printf("  error: \"%s\"\n", err.c_str());
                check(p.embd_mx8 == embd && p.head_mx8 == head && p.layer_mx8 == std::vector<bool>({first, !first}),
                      "a mixed table's formats, each on its own");
                check(p.mx8_use().any && !p.mx8_use().all, "a mixed pack sizes both kinds of scratch");
                check(mg::text_format(p) == "mixed MXFP8 + NVFP4 (1/2 8-bit)", "a mixed pack's log name");
            }
    {
        mg::Pack p = mixed(false, false, {true, true});
        check(mg::text_table(p, err) && !p.mx8 && p.has_nvfp4, "8-bit layers between an NVFP4 embedding and head are a mixed pack");
    }
    {   // half-mixed layers, in both directions
        mg::Pack p = mixed(true, true, {true, false});
        p.tensors["blk.0.ffn_down.weight"].type = kTypeNvfp4Planes;
        refused(p, "blk.0.ffn_down.weight", "an NVFP4 matrix in an 8-bit layer of a mixed pack");
        const mg::Geometry g = geometry();
        p = mixed(true, true, {true, false});
        add(p, "blk.1.ffn_down.weight", mg::kTypeMxfp8, g.n_embd, g.n_ff, mg::mx8_bytes(g.n_embd, g.n_ff));
        refused(p, "blk.1.ffn_down.weight", "an MXFP8 matrix in an NVFP4 layer");
        p = mixed(true, true, {true, false});
        add(p, "blk.1.ffn_gate_up.weight", kTypeNvfp4Planes, 2 * g.n_ff, g.n_embd, 1);
        refused(p, "blk.1.ffn_gate_up.weight", "stacked gate and up in an NVFP4 layer");
        p = mixed(true, true, {true, false});
        add(p, "blk.0.ffn_down.scale", 0, 1, 1, 4);
        refused(p, "blk.0.ffn_down.scale", "a tensor scale in an 8-bit layer");
        p = mixed(false, true, {true, false});
        add(p, "output.scale", 0, 1, 1, 4);
        refused(p, "output.scale", "a tensor scale beside an MXFP8 head");
        p = mixed(true, false, {true, false});
        p.tensors.erase("output.weight");
        refused(p, "output.weight", "a mixed pack without a head");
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
