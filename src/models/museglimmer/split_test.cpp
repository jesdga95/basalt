// src/models/museglimmer/split_test.cpp - the split's sizing on the CPU: each layer's bytes from the pack's blk.N tensors and
// its cells (a global layer's at the context, a window layer's ring), the main card's fixed part, the rooms past the
// reserve and margin, the cut model::split_cut takes from them, and which card runs a layer.
#include "models/museglimmer/split.hpp"

#include <cstdio>

using namespace basalt::models::museglimmer;

namespace {
int fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
    fail += !ok;
}
}  // namespace

int main() {
    check(ram_layers(52, 260, 260, 16000, 16000) == 0, "exact fit needs no staging");
    check(ram_layers(52, 260, 260, 16001, 16000) == 2, "a streamed layer needs staging room");
    check(ram_layers(52, 260, 520, 16260, 16000) == 3, "overlapping prompt and decode use separate buffers");
    check(ram_layers(52, 260, 260, 16261, 16000) == 3, "round the deficit up to a whole layer");
    check(ram_layers(52, 260, 260, 16000, 1000) == 52, "never spill more layers than the model has");

    RamPlacement ram;
    ram.allocated = 260, ram.small = 1, ram.staging = 260, ram.keep = 2702;
    check(!ram.stream_next(19, 2702 + 19 + 520), "room for another layer and staging");
    check(ram.stream_next(19, 2702 + 19 + 520 - 215), "a shrinking budget moves the cut before the next layer");
    check(!ram.stream_next(1, 2702 + 261), "the last layer fits without staging");

    Pack p;
    p.geo.n_layers = 4;
    p.geo.n_kv = 2;
    p.geo.hd = 64;
    p.geo.window = 128;
    p.geo.swa = {true, true, true, false};
    for (int l = 0; l < 4; ++l) {
        TensorRef t;
        t.name = "blk." + std::to_string(l) + ".ffn_up";
        t.bytes = 1000;
        p.tensors[t.name] = t;
        t.name = "blk." + std::to_string(l) + ".attn_qgkv";
        t.bytes = 500;
        p.tensors[t.name] = t;
    }
    TensorRef head;
    head.name = "output";
    head.bytes = 7777;
    p.tensors[head.name] = head;
    basalt::model::GpuCards c;
    c.mode = basalt::program::GpuMode::Split;
    c.cards.resize(2);
    c.cards[0].free = 2 * kSplitMargin + 100000;
    c.cards[1].free = kSplitMargin + 50000;
    const uint64_t cell = (uint64_t) kv_cell_bytes(KvType::F16, 2, 64);
    const basalt::model::SplitSpec s = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, kSplitMargin);
    check(s.layer.size() == 4 && s.layer[0] == 1500 + 2 * cell * 2208, "a window layer: its tensors and its ring (128 + 2048, whole 96s)");
    check(s.layer[3] == 1500 + 2 * cell * 4096, "a global layer: its tensors and its cells at the context");
    check(s.fixed.size() == 2 && s.fixed[0] == 3200 && s.fixed[1] == 200, "the main card's fixed part and each card's own");
    check(s.room[0] == 100000 && s.room[1] == 50000, "rooms past the reserve and the margin");
    CardCut cut;
    cut.first = {0, 3};
    cut.devices = {0, 1};
    cut.n_layers = 4;
    check(cut.split() && cut.card_of(2) == 0 && cut.card_of(3) == 1 && cut.end(0) == 3 && cut.end(1) == 4, "card_of and the ranges");
    CardCut one;
    one.n_layers = 4;
    check(!one.split() && one.card_of(3) == 0 && one.end(0) == 4, "one card runs every layer");
    return fail ? 1 : 0;
}
