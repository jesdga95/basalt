// tests/models/dory2/weights_test.cpp - instance order, state indices and state sizes at the real geometry. CPU only.
#include "models/dory2/weights.hpp"

#include <cstdio>

using namespace basalt::models::dory2;

static int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

static Geometry real_geometry() {
    Geometry g;
    g.n_embd = 3072;
    g.n_vocab = 131072;
    g.n_ff = 12288;
    g.n_head = 24;
    g.n_kv_head = 8;
    g.head_dim = 128;
    g.gdp_hk = 8;
    g.gdp_k = 64;
    g.gdp_hv = 96;
    g.gdp_v = 32;
    g.gdp_m = 3;
    g.conv = 4;
    g.n_in = 14;
    g.n_rec = 24;
    g.n_out = 14;
    g.cond_dim = 256;
    g.adapter_rank = 256;
    g.max_loops = 4;
    g.default_loops = 4;
    g.context = 262144;
    // layer_types of the Dory 2.0 4B config: L = linear_attention (GDP), F = full_attention, M = mlp.
    static const char types[52] = {'L', 'M', 'L', 'M', 'L', 'F', 'M', 'L', 'M', 'L', 'M', 'L', 'F', 'M',   // input
                                   'L', 'M', 'L', 'M', 'L', 'F', 'M', 'L', 'M', 'L', 'M', 'L', 'F', 'M',   // recurrent
                                   'L', 'M', 'L', 'M', 'L', 'F', 'M', 'L', 'M', 'L',                       // rec 28-37
                                   'M', 'L', 'M', 'L', 'F', 'M', 'L', 'M', 'L', 'M', 'L', 'M', 'L', 'M'};  // output
    g.kinds.clear();
    for (char t : types) g.kinds.push_back(t == 'L' ? Kind::Gdp : t == 'F' ? Kind::Attention : Kind::Mlp);
    return g;
}

static void check_geometry(const Geometry& g) {
    CHECK(g.n_layers() == 52);
    int gdp = 0, attn = 0, mlp = 0;
    for (Kind k : g.kinds) gdp += k == Kind::Gdp, attn += k == Kind::Attention, mlp += k == Kind::Mlp;
    CHECK(gdp == 23);
    CHECK(attn == 6);
    CHECK(mlp == 23);
}

static void check_run(const Geometry& g, int loops) {
    const std::vector<Instance> ins = instances(g, loops);
    CHECK((int) ins.size() == 28 + 24 * loops);

    // Execution order: 14 input layers, 24 recurrent layers per loop, 14 output layers.
    for (int i = 0; i < 14; ++i) CHECK(ins[i].layer == i && ins[i].loop == 0);
    for (int k = 0; k < loops; ++k)
        for (int l = 0; l < 24; ++l) {
            const Instance& in = ins[14 + 24 * k + l];
            CHECK(in.layer == 14 + l);
            CHECK(in.loop == k + 1);
        }
    const size_t out0 = 14 + 24 * (size_t) loops;
    for (int i = 0; i < 14; ++i) CHECK(ins[out0 + i].layer == 38 + i && ins[out0 + i].loop == 0);

    // State indices count up per kind in execution order; MLPs have none.
    int gdp = 0, attn = 0;
    for (const Instance& in : ins) {
        const Kind k = g.kinds[(size_t) in.layer];
        if (k == Kind::Gdp) CHECK(in.state == gdp++);
        else if (k == Kind::Attention) CHECK(in.state == attn++);
        else CHECK(in.state == -1);
    }
    CHECK(gdp == 12 + 11 * loops);
    CHECK(attn == 3 + 3 * loops);

    // Layer 19 (attention, recurrent) at loop 1 is the third attention instance: the input block has two.
    if (loops >= 1) {
        for (const Instance& in : ins)
            if (in.layer == 19 && in.loop == 1) CHECK(in.state == 2);
    }
    if (loops >= 2) {
        for (const Instance& in : ins)
            if (in.layer == 19 && in.loop == 2) CHECK(in.state == 5);
    }

    const StateSize s = state_size(g, loops);
    CHECK(s.gdp == gdp);
    CHECK(s.attn == attn);
    CHECK(s.gdp_floats == 96ull * 32 * 64 + 11264ull * 3);
    CHECK(s.gdp_floats * sizeof(float) == 921600ull);
    CHECK(s.kv_cell_bytes == 4096);
    CHECK(s.running_bytes() == (uint64_t) s.gdp * s.gdp_floats * sizeof(float));
    CHECK(s.position_bytes() == (uint64_t) s.attn * 4096);
}

int main() {
    const Geometry g = real_geometry();
    check_geometry(g);
    check_run(g, 1);
    check_run(g, 2);
    check_run(g, 4);

    const StateSize s2 = state_size(g, 2);
    CHECK(s2.position_bytes() == 36 * 1024);
    const StateSize s4 = state_size(g, 4);
    CHECK(s4.position_bytes() == 60 * 1024);
    CHECK(s4.gdp == 56 && s4.attn == 15);
    CHECK(instances(g, 0).empty());

    if (failures) {
        std::fprintf(stderr, "weights_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("weights_test: ok (instances 52/76/124, position bytes 36 KiB at 2 loops, 60 KiB at 4)\n");
    return 0;
}
