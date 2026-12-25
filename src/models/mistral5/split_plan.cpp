// src/models/mistral5/split_plan.cpp - see split_plan.hpp.
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include <algorithm>
#include <iterator>
#include <limits>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
// A session's pick buffer (32 int32) as lay_own's 256-byte bump lays it.
constexpr uint64_t kSessionPickBytes = 256;

uint64_t align16(uint64_t v) { return (v + 15) / 16 * 16; }
uint64_t bump_align(uint64_t v) { return (std::max<uint64_t>(v, 16) + 255) & ~255ull; }

uint64_t tensor_bytes(const Pack& pack, const char* name) {
    const TensorRef* t = pack.find(name);
    return t ? t->bytes : 0;
}

uint64_t prefix_bytes(const Pack& pack, const std::string& prefix) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.rfind(prefix, 0) == 0) n += t.bytes;
    return n;
}

int count_kind(const Geometry& g, int begin, int end, Kind kind) {
    int n = 0;
    for (int i = begin; i < end; ++i)
        n += g.blocks[(size_t) i].kind == kind;
    return n;
}

uint64_t gdp_layer_state_bytes(const Geometry& g, int slots, int rows = kRows) {
    const GdpShape& s = g.gdp;
    if (s.heads <= 0 || s.n <= 0) return 0;
    const int64_t cc = s.conv_cols(), ab = (int64_t) s.heads * (1 + s.n);
    const int64_t sf = (int64_t) s.heads * kGdpV * kGdpK;
    const int64_t conv = std::max(0, s.conv - 1);
    const int64_t floats = 2 * sf + conv * cc + (int64_t) rows * (2 * cc + ab);
    if (floats <= 0) return 0;
    return (uint64_t) floats * 4 * (uint64_t) std::max(1, slots);
}

uint64_t mtp_cell_bytes(const Geometry&, KvFmt, int64_t context) {
    if (context <= 0) return 0;
    const uint64_t cell = align16(kv_row_bytes(KvFmt::Bf16)) + align16(kIdxRowBytes);
    return cell * (uint64_t) context;
}

// The device bytes of the image encoder's largest picture, as ImageEncoder::region_bytes carves them from the geometry.
uint64_t vision_region_bytes(const Geometry& g) {
    if (!g.vision || g.v_layers <= 0 || g.v_width <= 0 || g.v_ff <= 0 || g.v_heads <= 0 || g.v_patch <= 0 || g.v_image <= 0 ||
        g.n_embd <= 0)
        return 0;
    const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd;
    const uint64_t patch = (uint64_t) g.v_patch, heads = (uint64_t) g.v_heads;
    const uint64_t pp = 3ull * patch * patch;
    uint64_t g_bytes = 0;
    g_bytes += bump_align(W * pp * 4);   // the patch embedding widened to fp32
    g_bytes += bump_align(W * 4);
    g_bytes += bump_align(W * 4);
    g_bytes += bump_align(W * W * 4 * 2);
    g_bytes += bump_align(E * W * 2);
    g_bytes += bump_align(E * E * 2);
    uint64_t layer = 0;
    for (const uint64_t b : std::vector<uint64_t>{(uint64_t) 3 * W * W * 2, W * W * 2, (uint64_t) 2 * F * W * 2, W * F * 2, W * 4,
                                                  W * 4})
        layer += bump_align(b);
    const int side = (g.v_image - 1) / 28 + 1;
    const uint64_t n = (uint64_t) side * side * 4;
    const uint64_t big = std::max({n * 3 * W * 4, heads * std::min<uint64_t>(n, 256) * n * 6, n * 3 * patch * patch * 4 * 2,
                                   n * (E + 1024) * 4});
    uint64_t r = 0;
    r += bump_align(n * W * 4);
    for (int i = 0; i < 4; ++i) r += bump_align(n * W * 2);
    r += bump_align(big);
    r += bump_align(g_bytes);
    r += bump_align(layer);
    r += bump_align(layer);
    r += bump_align(32ull << 20);   // the products' cuBLAS workspace
    return r;
}


// The shared scratch of one card's windows: the split's card Work, the batch window's Work and row tables when rows
// batch (the row tables hold `caches` local cache rows, including card 0's MTP slot when the model has MTP).
uint64_t work_scratch_bytes(const Geometry& g, int64_t ctx, int batch_rows, int card, int caches, int verify_rows = kRows,
                            bool same = false) {
    const int window_rows = batch_rows > verify_rows ? batch_rows : verify_rows;
    uint64_t sum = (!same || card == 0) ? card_window_bytes(g, card, window_rows, ctx) : 0;
    if (batch_rows > 0) sum += (same && card > 0) ? batch_card_table_bytes(g, caches) : batch_card_bytes(g, batch_rows, ctx, caches);
    return sum;
}

}  // namespace

// Card 0's fixed bytes beyond the common per-card part, split by what allocates them.
MainCardBytes main_card_bytes(const Pack& pack, const Geometry& g, KvFmt kv, int64_t ctx, bool mtp, bool vision) {
    MainCardBytes b;
    b.embedding = tensor_bytes(pack, "token_embd");
    for (const char* name : {"output", "output_norm", "readout"}) b.head += tensor_bytes(pack, name);
    if (mtp) {
        b.mtp_weights = prefix_bytes(pack, "mtp.");
        b.mtp_cell = mtp_cell_bytes(g, kv, ctx);
        // The draft head beside the head's own `output` tensor (counted once, in b.head above): a subset list's rows,
        // map and 2-bit screen, or the whole head's screen alone. A list that will not read prices as the whole head:
        // the start refuses such a list, and the plan must not crash on it.
        std::vector<int32_t> ids;
        std::string path, note;
        b.drafter = g.n_embd > 0 && g.n_vocab > 0
                        ? (read_draft_ids(g.n_vocab, ids, path, note).empty() ? draft_head_bytes(g, ids.size())
                                                                           : draft_head_bytes(g, 0))
                        : 0;
    }
    if (vision) b.vision = vision_region_bytes(g);
    return b;
}

// Card 0's fixed state outside its DeltaProduct arrays: its logits, tap and last hidden state, its pick and, with the
// MTP block, the drafter's own buffers.
uint64_t session_fixed_bytes(const Geometry& g, bool mtp, bool card0, int rows) {
    if (!card0) return 0;
    uint64_t b = kSessionPickBytes;
    const uint64_t E = (uint64_t) std::max(g.n_embd, 0), V = (uint64_t) std::max(g.n_vocab, 0);
    b += bump_align((uint64_t) rows * V * 4);
    b += bump_align((uint64_t) (rows + 1) * E * 4);
    if (mtp) {
        b += bump_align((uint64_t) kMaxDrafts * bk::kLogprobStride * 4);
        b += bump_align((uint64_t) (2 * kMaxDrafts + 1) * 4);
    }
    return b;
}

BlockRange card_block_range(const std::vector<int>& first, int blocks, int card) {
    if (card < 0 || first.empty()) return {0, 0};
    const int begin = card < (int) first.size() ? first[(size_t) card] : blocks;
    const int end = card + 1 < (int) first.size() ? first[(size_t) card + 1] : blocks;
    return {std::clamp(begin, 0, blocks), std::clamp(end, std::clamp(begin, 0, blocks), blocks)};
}

int block_owner(const std::vector<int>& first, int blocks, int block) {
    if (block < 0 || block >= blocks) return -1;
    if (first.empty()) return 0;
    for (int c = 0; c < (int) first.size(); ++c) {
        const BlockRange r = card_block_range(first, blocks, c);
        if (block >= r.begin && block < r.end) return c;
    }
    return -1;
}

int state_local_index(int lo, int n, int global) {
    const int local = global - lo;
    return local >= 0 && local < n ? local : -1;
}

int state_owner_card(const std::vector<int>& lo, const std::vector<int>& count, int global) {
    for (int c = 0; c < (int) lo.size() && c < (int) count.size(); ++c)
        if (state_local_index(lo[(size_t) c], count[(size_t) c], global) >= 0) return c;
    return -1;
}

int moe_lo_of(const Geometry& g, const std::vector<int>& first, int card) {
    const BlockRange r = card_block_range(first, (int) g.blocks.size(), card);
    int n = 0;
    for (int i = 0; i < r.begin; ++i)
        n += g.blocks[(size_t) i].moe >= 0;
    return n;
}

int tier_block_layers(const Geometry& g, const std::vector<int>& first, int card) {
    const int blocks = (int) g.blocks.size();
    const BlockRange r = card_block_range(first, blocks, card);
    int n = 0;
    for (int i = r.begin; i < r.end; ++i)
        n += g.blocks[(size_t) i].moe >= 0;
    return n;
}

int tier_layers_of(const Geometry& g, const std::vector<int>& first, int card, bool mtp) {
    return tier_block_layers(g, first, card) + (card == 0 && mtp ? 1 : 0);
}

int tier_layer_of_block(const Geometry& g, const std::vector<int>& first, int block) {
    if (block < 0 || block >= (int) g.blocks.size()) return -1;
    const Block& b = g.blocks[(size_t) block];
    if (b.moe < 0) return -1;
    const int card = block_owner(first, (int) g.blocks.size(), block);
    if (card < 0) return -1;
    const int local = b.moe - moe_lo_of(g, first, card);
    return local >= 0 && local < tier_block_layers(g, first, card) ? local : -1;
}

int moe_local(const Geometry& g, const std::vector<int>& first, int moe) {
    if (moe < 0) return -1;
    for (int i = 0; i < (int) g.blocks.size(); ++i) {
        if (g.blocks[(size_t) i].moe != moe) continue;
        const int card = block_owner(first, (int) g.blocks.size(), i);
        if (card < 0) return -1;
        const int local = moe - moe_lo_of(g, first, card);
        return local >= 0 && local < tier_block_layers(g, first, card) ? local : -1;
    }
    return -1;
}

int mtp_tier_layer(const Geometry& g, const std::vector<int>& first) {
    return tier_block_layers(g, first, 0);
}

int tier_moe_layer(const Geometry& g, const std::vector<int>& first, int card, int local, bool mtp) {
    if (local < 0) return -1;
    const int blocks = tier_block_layers(g, first, card);
    if (local < blocks) return moe_lo_of(g, first, card) + local;
    if (card == 0 && mtp && local == blocks) return g.n_moe;
    return -1;
}

int mxfp4_sector_layers_of(const Geometry& g, int layers, bool mtp, int slots, const model::LoadRequest& flags) {
    if (slots != 1 || !mtp || (int) flags.gpus.cards.size() > 1 || g.n_moe != 28 || layers != g.n_moe + 1 ||
        g.n_expert != 512 || g.n_used != 10 || (flags.expert_cache > 0 && !flags.diag_tier_frozen))
        return 0;
    return g.n_moe;
}

int gdp_lo_of(const Geometry& g, const std::vector<int>& first, int card) {
    const BlockRange r = card_block_range(first, (int) g.blocks.size(), card);
    return count_kind(g, 0, r.begin, Kind::Gdp);
}

int gdp_n_of(const Geometry& g, const std::vector<int>& first, int card) {
    const BlockRange r = card_block_range(first, (int) g.blocks.size(), card);
    return count_kind(g, r.begin, r.end, Kind::Gdp);
}

int sdsa_lo_of(const Geometry& g, const std::vector<int>& first, int card) {
    const BlockRange r = card_block_range(first, (int) g.blocks.size(), card);
    return count_kind(g, 0, r.begin, Kind::Sdsa);
}

int sdsa_n_of(const Geometry& g, const std::vector<int>& first, int card) {
    const BlockRange r = card_block_range(first, (int) g.blocks.size(), card);
    return count_kind(g, r.begin, r.end, Kind::Sdsa);
}

uint64_t block_weight_bytes(const Pack& pack, const Block& b) {
    return prefix_bytes(pack, "blk." + std::to_string(b.layer) + ".");
}

uint64_t block_kv_state_bytes(const Geometry& g, KvFmt kv, const Block& b, int64_t context, int slots, int rows) {
    if (b.kind == Kind::Sdsa) {
        const uint64_t cell = align16(kv_row_bytes(kv)) + align16(kIdxRowBytes);
        return cell * (uint64_t) std::max<int64_t>(context, 0);
    }
    if (b.kind == Kind::Gdp) return gdp_layer_state_bytes(g, slots, rows);
    return 0;
}

std::vector<uint64_t> cell_sizes_for_card(const Geometry& g, KvFmt kv, bool mtp, int block_begin, int block_end) {
    std::vector<uint64_t> per;
    const int n = (int) g.blocks.size();
    const int begin = std::clamp(block_begin, 0, n);
    const int end = std::clamp(block_end, begin, n);
    for (int i = begin; i < end; ++i)
        if (g.blocks[(size_t) i].kind == Kind::Sdsa)
            per.insert(per.end(), {(uint64_t) kv_row_bytes(kv), (uint64_t) kIdxRowBytes});
    if (mtp) per.insert(per.end(), {(uint64_t) kv_row_bytes(KvFmt::Bf16), (uint64_t) kIdxRowBytes});
    return per;
}

TierLayerSlice split_tier_slice(const Geometry& g, const std::vector<int>& first, int card, bool mtp, int n_expert_layers) {
    TierLayerSlice out;
    if (card < 0 || first.empty()) return out;
    const BlockRange r = card_block_range(first, (int) g.blocks.size(), card);
    for (int i = r.begin; i < r.end; ++i)
        if (g.blocks[(size_t) i].moe >= 0) out.layers.push_back(g.blocks[(size_t) i].moe);
    if (card == 0 && mtp) out.layers.push_back(g.n_moe);
    const int table = (int) std::size(kLayerSlotWeights);
    if (n_expert_layers == table || n_expert_layers == table - 1) {
        bool ok = true;
        for (int l : out.layers) {
            if (l < 0 || l >= table) {
                ok = false;
                break;
            }
            out.weights.push_back(kLayerSlotWeights[l]);
        }
        if (!ok) out.weights.clear();
    }
    return out;
}

namespace {
uint64_t bump_bytes(uint64_t bytes) { return (std::max<uint64_t>(bytes, 16) + 255) & ~255ull; }
}  // namespace

uint64_t fixed_state_bytes_for_card(const Geometry& g, bool mtp, bool card0, int gdp_layers, int rows) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    const int64_t ng = std::max(gdp_layers, 0);
    uint64_t bytes = 0;
    const auto add = [&](uint64_t b) { bytes += bump_bytes(b); };
    add((uint64_t) ng * (uint64_t) sf * 4);                                                   // gs
    add((uint64_t) ng * (uint64_t) sf * 4);                                                   // gs_win
    add((uint64_t) ng * (uint64_t) std::max(g.gdp.conv - 1, 0) * (uint64_t) cc * 4);          // gconv
    add((uint64_t) ng * (uint64_t) rows * (uint64_t) cc * 4);                                 // rec_in
    add((uint64_t) ng * (uint64_t) rows * (uint64_t) cc * 4);                                 // rec_conv
    add((uint64_t) ng * (uint64_t) rows * (uint64_t) ab * 4);                                 // rec_ab
    if (card0) {
        add((uint64_t) rows * (uint64_t) g.n_vocab * 4);                                      // logits
        add((uint64_t) (rows + 1) * (uint64_t) E * 4);                                        // h_last (previous state + window)
        add(4ull * 2 * (uint64_t) rows);                                                      // pick
        if (mtp) {
            add((uint64_t) kMaxDrafts * bk::kLogprobStride * 4);
            add((uint64_t) (2 * kMaxDrafts + 1) * 4);
        }
    }
    return bytes;
}

uint64_t slot_bytes_for_card(const Geometry& g, bool mtp, bool card0, int gdp_layers, int rows) {
    return fixed_state_bytes_for_card(g, mtp, card0, gdp_layers, rows) + kSlotWindowGraphBytes;   // and its windows' graphs
}
uint64_t cell_bytes_for_card(const Geometry& g, KvFmt kv, bool mtp, int block_begin, int block_end) {
    uint64_t sum = 0;
    for (const uint64_t b : cell_sizes_for_card(g, kv, mtp, block_begin, block_end)) sum += align16(b);
    return sum;
}

std::vector<CardCells> cards_cells_layout(const Geometry& g, KvFmt kv, bool mtp, const std::vector<int>& block_begin,
                                          const std::vector<int>& block_end) {
    const int n = std::min((int) block_begin.size(), (int) block_end.size());
    std::vector<CardCells> out((size_t) std::max(n, 0));
    uint64_t at = 0;
    for (int c = 0; c < n; ++c) {
        CardCells& l = out[(size_t) c];
        l.sdsa_bytes = cell_bytes_for_card(g, kv, false, block_begin[(size_t) c], block_end[(size_t) c]);
        l.image_offset = at;
        at += l.sdsa_bytes;
    }
    const uint64_t mtp_cell = align16(kv_row_bytes(KvFmt::Bf16)) + align16(kIdxRowBytes);
    for (int c = 0; c < n; ++c) {
        out[(size_t) c].mtp_image_offset = at;
        if (c == 0 && mtp) out[(size_t) c].mtp_bytes = mtp_cell;
    }
    return out;
}

std::vector<CardCellSpan> card_cell_spans(const std::vector<CardCells>& layouts, int card) {
    std::vector<CardCellSpan> out;
    if (card < 0 || card >= (int) layouts.size()) return out;
    const CardCells& l = layouts[(size_t) card];
    if (l.sdsa_bytes) out.push_back({0, l.image_offset, l.sdsa_bytes});
    if (l.mtp_bytes) out.push_back({l.sdsa_bytes, l.mtp_image_offset, l.mtp_bytes});
    return out;
}

SplitPlan split_spec_required_of(const Pack& pack, const Geometry& g, const model::LoadRequest& flags, KvFmt kv, int64_t ctx,
                        int slots, int batch_rows, bool mtp, const std::vector<uint64_t>& free_per_card,
                        const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
                        uint64_t adapter_dense) {
    SplitPlan plan;
    const int n = (int) cards.size();
    const int L = (int) g.blocks.size();
    const bool card0_has_mtp = mtp;
    const bool vision = flags.vision && g.vision;
    const bool same = diag_same || flags.gpus.diag_same;
    const int verify_rows = kRows;   // split starts keep a session window at kRows
    const bool frozen_multi = flags.diag_tier_frozen && slots > 1;
    const int state_slots = frozen_multi ? slots : 1;
    plan.spec.layer.assign((size_t) std::max(L, 0), 0);
    plan.layer_experts.assign((size_t) std::max(L, 0), 0);
    for (int i = 0; i < L; ++i)
        plan.spec.layer[(size_t) i] = block_weight_bytes(pack, g.blocks[(size_t) i]) +
                                      block_kv_state_bytes(g, kv, g.blocks[(size_t) i], ctx, state_slots, verify_rows);
    for (int c = 0; c < n; ++c) {
        const bool card0 = c == 0;
        const uint64_t keep = kSplitMargin + (card0 && reserve_mib > 0 ? (uint64_t) reserve_mib * kMiB : 0);
        const uint64_t free = c < (int) free_per_card.size() ? free_per_card[(size_t) c] : cards[(size_t) c].free;
        const uint64_t room = free > keep ? free - keep : 0;
        plan.room.push_back(room);
        plan.spec.room.push_back(room);
    }
    const auto fixed_for = [&](const std::vector<int>& caches, uint64_t expert_add) {
        std::vector<uint64_t> fixed((size_t) n, 0);
        for (int c = 0; c < n; ++c) {
            const bool card0 = c == 0;
            uint64_t bytes = PromptPath::reserve_bytes(g, ctx) +
                             work_scratch_bytes(g, ctx, batch_rows, c, caches[(size_t) c], verify_rows, same) +
                             (uint64_t) state_slots * (session_fixed_bytes(g, mtp, card0, verify_rows) + kSlotWindowGraphBytes) +
                             (uint64_t) std::max(slots, 0) * (4ull * kMiB) +   // the start's per-card KV-pool overhead: slots * 4 MiB
                             kSplitModuleRoom;
            if (card0) {
                // The embedding is pinned host memory: the single-card plan prices it at 0, so card 0's fixed part
                // leaves it out (a pin failure falls back to VRAM, unpriced either way).
                const MainCardBytes mb = main_card_bytes(pack, g, kv, ctx, card0_has_mtp, vision);
                bytes += mb.total() - mb.embedding + batch_main_bytes(g, batch_rows, ctx, card0_has_mtp) + expert_add;
            }
            const int dev_c = same ? cards[0].device : cards[(size_t) c].device;
            bool first_device = true;
            for (int p = 0; p < c; ++p) {
                const int dev_p = same ? cards[0].device : cards[(size_t) p].device;
                if (dev_p == dev_c) {
                    first_device = false;
                    break;
                }
            }
            if (first_device) bytes += adapter_dense;
            fixed[(size_t) c] = bytes;
        }
        return fixed;
    };
    std::vector<int> caches((size_t) n, 0);
    if (batch_rows > 0)
        for (int c = 0; c < n; ++c) caches[(size_t) c] = g.sdsa_layers() + ((c == 0 && card0_has_mtp) ? 1 : 0);
    plan.spec.fixed = fixed_for(caches, 0);
    plan.fixed_experts.assign((size_t) std::max(n, 0), 0);
    // With room past the mandatory bytes, a share of the spare goes to the MoE layers by the tier's copy weights.
    model::GpuCards gpus = flags.gpus;
    gpus.mode = program::GpuMode::Split;
    gpus.cards = cards;
    for (int c = 0; c < n && c < (int) free_per_card.size(); ++c) gpus.cards[(size_t) c].free = free_per_card[(size_t) c];
    plan.diag_same = same;
    gpus.diag_same = same;
    if (same) {
        if (n != 2 || gpus.diag_cut <= 0) {
            plan.cut.error = "--diag-gpu-same needs two cards and --diag-gpu-cut L, the layer the second part starts at";
            return plan;
        }
        plan.spec.room.assign((size_t) n, std::numeric_limits<uint64_t>::max());
    }

    uint64_t expert_fixed_add = 0;
    const int moe_layers = (int) pack.experts.size();
    if (gpus.diag_cut <= 0 && !same && g.n_expert > 0 && moe_layers > 0) {
        uint64_t mandatory = 0, room_total = 0;
        for (const uint64_t b : plan.spec.fixed) mandatory += b;
        for (const uint64_t b : plan.spec.layer) mandatory += b;
        for (const uint64_t b : plan.room) room_total += b;
        if (room_total > mandatory) {
            const bool weighted = moe_layers == (int) std::size(kLayerSlotWeights) ||
                                  moe_layers == (int) std::size(kLayerSlotWeights) - 1;
            auto layer_weight = [&](int moe) -> double {
                if (moe < 0 || moe >= moe_layers) return 0.0;
                double w = 1.0;
                if (weighted && moe < 28) w = kLayerSlotWeights[moe];
                else if (weighted && moe == 28) w = kLayerSlotWeights[28];
                return w * (double) pack.experts[(size_t) moe].blob_bytes;
            };
            double wsum = 0.0;
            for (const Block& b : g.blocks) wsum += layer_weight(b.moe);
            const bool mtp_experts = mtp && g.n_moe >= 0 && g.n_moe < moe_layers;
            if (mtp_experts) wsum += layer_weight(g.n_moe);
            if (wsum > 0.0) {
                const double budget = (double) (room_total - mandatory) * 3.0 / 4.0;
                for (size_t i = 0; i < g.blocks.size(); ++i) {
                    const int moe = g.blocks[i].moe;
                    if (moe < 0 || moe >= moe_layers) continue;
                    const uint64_t full = pack.experts[(size_t) moe].blob_bytes * (uint64_t) g.n_expert;
                    const uint64_t want = (uint64_t) (budget * layer_weight(moe) / wsum);
                    const uint64_t add = std::min(want, full);
                    plan.spec.layer[i] += add;
                    plan.layer_experts[i] = add;
                }
                if (mtp_experts && !plan.spec.fixed.empty()) {
                    const uint64_t full = pack.experts[(size_t) g.n_moe].blob_bytes * (uint64_t) g.n_expert;
                    const uint64_t want = (uint64_t) (budget * layer_weight(g.n_moe) / wsum);
                    expert_fixed_add = std::min(want, full);
                    if (!plan.fixed_experts.empty()) plan.fixed_experts[0] = expert_fixed_add;
                }
            }
        }
    }
    const auto finish_cut = [&](const model::SplitSpec& spec) {
        model::SplitCut cut = model::split_cut(gpus, spec);
        if (cut.error.empty() || cut.need.size() != (size_t) n || cut.first.size() != (size_t) n) return cut;
        for (int c = 0; c < n; ++c) {
            const uint64_t room_c = c < (int) plan.room.size() ? plan.room[(size_t) c] : 0;
            if (c >= (int) cut.need.size() || cut.need[(size_t) c] <= room_c) continue;
            const int begin = cut.first[(size_t) c];
            const int end = c + 1 < n ? cut.first[(size_t) c + 1] : L;
            const std::string label = c < (int) cards.size() && !cards[(size_t) c].label.empty()
                                          ? cards[(size_t) c].label
                                          : "GPU " + std::to_string(c);
            cut.error = "gpu-mode split: card " + std::to_string(c) + " (" + label + ") takes layers " +
                        std::to_string(begin) + "-" + std::to_string(end - 1) + " and needs " +
                        std::to_string(cut.need[(size_t) c] >> 20) + " MiB, " + std::to_string(room_c >> 20) +
                        " MiB free; lower --gpu-share, --max-context or --max-running";
            break;
        }
        return cut;
    };

    for (int iter = 0; iter < 16; ++iter) {
        plan.spec.fixed = fixed_for(caches, expert_fixed_add);
        plan.cut = finish_cut(plan.spec);
        if (!plan.cut.error.empty()) return plan;
        std::vector<int> next((size_t) n, 0);
        if (batch_rows > 0)
            for (int c = 0; c < n; ++c)
                next[(size_t) c] = sdsa_n_of(g, plan.cut.first, c) + ((c == 0 && card0_has_mtp) ? 1 : 0);
        if (next == caches) break;
        caches = next;
        if (iter == 15) {
            plan.spec.fixed = fixed_for(caches, expert_fixed_add);
            plan.cut = finish_cut(plan.spec);
            if (!plan.cut.error.empty()) return plan;
        }
    }
    for (int c = 0; c < n; ++c) {
        const BlockRange r = card_block_range(plan.cut.first, L, c);
        plan.block_begin.push_back(r.begin);
        plan.block_end.push_back(r.end);
        plan.moe_lo.push_back(moe_lo_of(g, plan.cut.first, c));
        plan.tier_n.push_back(tier_block_layers(g, plan.cut.first, c));
        plan.gdp_lo.push_back(gdp_lo_of(g, plan.cut.first, c));
        plan.gdp_n.push_back(gdp_n_of(g, plan.cut.first, c));
        plan.sdsa_lo.push_back(sdsa_lo_of(g, plan.cut.first, c));
        plan.sdsa_n.push_back(sdsa_n_of(g, plan.cut.first, c));
    }
    return plan;
}

SplitPlan split_spec_of(const Pack& pack, const Geometry& g, const model::LoadRequest& flags, KvFmt kv, int64_t ctx,
                        int slots, int batch_rows, bool mtp, const std::vector<uint64_t>& free_per_card,
                        const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
                        uint64_t adapter_dense) {
    return split_spec_required_of(pack, g, flags, kv, ctx, slots, batch_rows, mtp, free_per_card, cards, diag_same,
                                  reserve_mib, adapter_dense);
}

SplitHopTransport split_hop_transport(int src_dev, int dst_dev, bool same, bool src_peer, bool dst_peer) {
    if (same || src_dev == dst_dev) return SplitHopTransport::kLegacyMapped;
    return src_peer && dst_peer ? SplitHopTransport::kPeer : SplitHopTransport::kAsyncMapped;
}


uint64_t reserve_bytes_for_rows(const Geometry& g, int64_t context, int rows, int pass_count) {
    return PromptPath::reserve_bytes_for_rows(g, context, rows, pass_count);
}

SplitOptionalPlan split_optional_plan_of(const SplitPlan& required, const Pack& pack, const Geometry& g,
                                         const model::LoadRequest& flags, KvFmt kv, int64_t ctx, int slots, int batch_rows,
                                         bool mtp, const std::vector<uint64_t>& free_per_card,
                                         const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
                                         uint64_t adapter_dense, const SplitOptionalPlanInput* input) {
    (void) kv;
    (void) adapter_dense;

    SplitOptionalPlanInput defaults;
    const SplitOptionalPlanInput& in = input ? *input : defaults;
    SplitOptionalPlan out;
    const int n = (int) cards.size();
    out.cards.resize((size_t) std::max(n, 0));
    out.prompt_rows = in.prompt_rows > 0 ? in.prompt_rows : PromptPath::kHomeChunk;
    if (!in.enabled) return out;

    const bool same = diag_same || flags.gpus.diag_same || required.diag_same;
    const bool split = n > 1 && !same;
    if (!required.ok() || required.room.size() != (size_t) n || required.cut.need.size() != (size_t) n) return out;

    std::vector<bool> vram_resident((size_t) std::max(n, 0), false);
    if (in.vram_resident.size() == (size_t) n) {
        vram_resident = in.vram_resident;
    } else if (!input) {
        // Compatibility callers only have the required plan. Recover full VRAM residency from its expert bytes;
        // unknown or partial placement remains ineligible rather than enabling a pipeline speculatively.
        vram_resident.assign((size_t) std::max(n, 0), true);
        for (size_t i = 0; i < g.blocks.size(); ++i) {
            const int moe = g.blocks[i].moe;
            if (moe < 0) continue;
            const int owner = block_owner(required.cut.first, (int) g.blocks.size(), (int) i);
            const uint64_t full = moe < (int) pack.experts.size()
                                      ? pack.experts[(size_t) moe].blob_bytes * (uint64_t) g.n_expert
                                      : 0;
            const bool full_resident = owner >= 0 && i < required.layer_experts.size() && full > 0 &&
                                       required.layer_experts[i] >= full;
            if (owner >= 0 && !full_resident) vram_resident[(size_t) owner] = false;
        }
        if (mtp && g.n_moe >= 0 && g.n_moe < (int) pack.experts.size() && n > 0) {
            const uint64_t full = pack.experts[(size_t) g.n_moe].blob_bytes * (uint64_t) g.n_expert;
            if (required.fixed_experts.empty() || required.fixed_experts[0] < full) vram_resident[0] = false;
        }
    }
    const bool all_vram = n > 0 && std::all_of(vram_resident.begin(), vram_resident.end(), [](bool v) { return v; });
    const bool sector_resident = n > 0 && in.sector_resident.size() == (size_t) n &&
                                 std::all_of(in.sector_resident.begin(), in.sector_resident.end(), [](bool v) { return v; });
    const bool fixed_tier = in.fixed_tier || flags.diag_tier_ram >= 0 || flags.diag_tier_vram >= 0 ||
                            (flags.expert_cache > 0 && !flags.diag_tier_frozen);
    const bool sector_geometry = split && slots == 1 && mtp && g.n_moe == 28 && g.n_expert == 512 && g.n_used == 10 &&
                                 g.n_latent == 768 && g.n_ff_exp == 4096 && pack.experts.size() == (size_t) g.n_moe + 1;

    std::vector<SplitHopTransport> hops((size_t) std::max(n, 0), SplitHopTransport::kLegacyMapped);
    if (in.hop_transport.size() == hops.size()) hops = in.hop_transport;
    else if (in.p2p) std::fill(hops.begin(), hops.end(), SplitHopTransport::kPeer);
    const bool transport_hops = n > 0 && std::all_of(hops.begin(), hops.end(), [](SplitHopTransport t) {
        return t != SplitHopTransport::kLegacyMapped;
    });
    const int window_rows = in.window_rows > 0 ? in.window_rows : (batch_rows > 0 ? batch_rows : kRows);
    const bool batch = split && n == 2 && slots > 1 && batch_rows >= 2 * kRows && transport_hops && all_vram;
    const bool prefill = split && transport_hops && g.n_embd > 0 && out.prompt_rows > 0;
    out.batch_pipeline = batch;
    out.prefill_pipeline = prefill;
    out.prefill_pass_count = prefill ? 3 : 1;
    out.sector_packing = sector_geometry && sector_resident && in.sector_capable && !in.shared_pool && !in.shared_cluster &&
                         !fixed_tier;
    out.automatic_copies = split && flags.expert_cache <= 0 && !flags.resident_budget && !flags.diag_tier_frozen &&
                           flags.diag_tier_vram < 0 && flags.diag_tier_ram < 0 && !flags.reproducible;

    const uint64_t window_b = (uint64_t) std::max(window_rows, 0) * (uint64_t) kStreams * (uint64_t) g.n_embd * sizeof(float);
    const uint64_t batch_b = (uint64_t) std::max(batch_rows, 0) * (uint64_t) kStreams * (uint64_t) g.n_embd * sizeof(float);
    const uint64_t prompt_b = (uint64_t) out.prompt_rows * (uint64_t) kStreams * (uint64_t) g.n_embd * sizeof(float);
    const uint64_t base_prompt = PromptPath::reserve_bytes(g, ctx);
    const uint64_t multi_prompt = PromptPath::reserve_bytes_for_rows(g, ctx, out.prompt_rows, 3);
    const uint64_t extra_prefill = multi_prompt > base_prompt ? multi_prompt - base_prompt : 0;
    const bool vhead = split && basalt::kernels::mx_vhead_supported((int) g.n_embd, (int) g.n_vocab, kRows);
    const uint64_t vhead_proxy = vhead ? basalt::kernels::mx_vproxy_bytes((int) g.n_embd, g.n_vocab) : 0;
    const uint64_t vhead_scratch = vhead ? basalt::kernels::mx_vhead_scratch_bytes() : 0;

    for (int c = 0; c < n; ++c) {
        SplitOptionalCardPlan& card = out.cards[(size_t) c];
        if (split && c < (int) hops.size() && hops[(size_t) c] != SplitHopTransport::kLegacyMapped)
            card.window_transport = 4 * window_b;
        if (prefill) {
            if (c < (int) hops.size() && hops[(size_t) c] != SplitHopTransport::kLegacyMapped)
                card.prompt_transport = 4 * prompt_b;
            card.prefill_pass_bytes = extra_prefill;
        }
        if (batch) {
            int caches = c < (int) required.sdsa_n.size() ? required.sdsa_n[(size_t) c] : 0;
            if (c == 0 && mtp) ++caches;
            // Each of the two stage contexts owns its own per-card hop rings.
            card.batch_scratch = batch_card_bytes(g, batch_rows, ctx, caches) + 8 * batch_b;
            if (c == 0) card.batch_scratch += batch_main_bytes(g, batch_rows, ctx, mtp);
        }
        if (c == 0 && vhead) {
            card.vhead_proxy = vhead_proxy;
            card.vhead_scratch = vhead_scratch * (batch ? 2 : 1);
        }
    }

    const auto card_bytes = [](const SplitOptionalCardPlan& c) {
        return c.vhead_proxy + c.vhead_scratch + c.window_transport + c.prompt_transport + c.batch_scratch +
               c.prefill_pass_bytes;
    };
    const auto fits = [&] {
        if (out.cards.size() != required.room.size() || out.cards.size() != required.cut.need.size()) return false;
        for (size_t c = 0; c < out.cards.size(); ++c) {
            uint64_t room = required.room[c];
            if (!same && c < free_per_card.size()) {
                const uint64_t keep = kSplitMargin + (c == 0 && reserve_mib > 0 ? (uint64_t) reserve_mib * kMiB : 0);
                room = free_per_card[c] > keep ? free_per_card[c] - keep : 0;
            }
            const uint64_t need = required.cut.need[c];
            if (need > room || card_bytes(out.cards[c]) > room - need) return false;
        }
        return true;
    };
    const auto shed_batch = [&] {
        if (!out.batch_pipeline) return;
        out.batch_pipeline = false;
        for (SplitOptionalCardPlan& c : out.cards) c.batch_scratch = 0;
        if (!out.cards.empty()) out.cards[0].vhead_scratch = vhead ? vhead_scratch : 0;
    };
    const auto shed_prefill = [&] {
        if (!out.prefill_pipeline) return;
        out.prefill_pipeline = false;
        out.prefill_pass_count = 1;
        for (SplitOptionalCardPlan& c : out.cards) {
            c.prefill_pass_bytes = 0;
            c.prompt_transport = 0;
        }
    };
    const auto shed_window = [&] {
        for (SplitOptionalCardPlan& c : out.cards) c.window_transport = 0;
    };
    const auto shed_vhead = [&] {
        for (SplitOptionalCardPlan& c : out.cards) {
            c.vhead_proxy = 0;
            c.vhead_scratch = 0;
        }
    };

    if (fits()) return out;
    shed_batch();
    if (fits()) return out;
    shed_prefill();
    if (fits()) return out;
    shed_window();
    if (fits()) return out;
    shed_vhead();
    if (fits()) return out;
    out.sector_packing = false;
    if (fits()) return out;
    out.automatic_copies = false;
    return out;
}


std::string split_part_text(size_t card, uint64_t need, bool drafter, bool vision) {
    std::string s = "with their experts and caches (" + model::gib(need) + ")";
    if (card == 0) {
        s += ", embedding, head";
        if (drafter) s += ", drafter";
        if (vision) s += ", vision";
    }
    return s;
}

}  // namespace basalt::models::mistral5
