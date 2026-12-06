// include/basalt/dense/model.hpp - a dense decoder of hybrid layers: each layer a token mixer (gated delta-net or
// gated grouped-query attention) and a dense SwiGLU FFN, with offset RMS norms, an fp32 residual and an untied head.
//
// Shared code: a model folder reads its pack into `Geometry` and `Weights` (device pointers it owns) and gets
// sessions from `make_session`, which the shared session engine serves (parallel slots, conversation cache,
// drafting, grammar, logprobs, images).  Nothing here names a model; every width comes from the geometry.
//
// Products: decode windows (up to 8 rows) on q8_1 activations through the shared MMVQ (Q8_0, NVFP4); prompt chunks
// through llama.cpp's MMQ on int8 tensor cores.  An NVFP4 matrix's fp32 tensor scale is applied after its product.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;   // basalt/core/expert_tier.hpp: held by pointer here, so the header stays free of it
}  // namespace basalt::core

namespace basalt::dense {

// rows a batch window (several sessions' windows) holds: two of the window products' groups (wgemm::kRows), so many sessions'
// windows share one read of the weights
constexpr int kBatch = 128;

enum class Mixer { Gdn, Attention };

/// One projection: `rows` outputs of `cols` inputs, ggml blocks of `type` (Q8_0 8, NVFP4 40, F8_E4M3 44: one E4M3 code
/// per value, rows of `cols` bytes) on the device; `scale` an NVFP4 or F8 matrix's fp32 tensor scale (device), null for 1.
/// An NVFP4 product leaves the scale to the step after it; an F8 product applies it itself.  The head alone may be F8
/// with a scale per row (`row_scales`, fp32 [rows] on the device, `scale` then null): it runs on the window gemm only.
struct Linear {
    int type = -1;
    const void* w = nullptr;
    int64_t rows = 0, cols = 0;
    const float* scale = nullptr;
    const float* row_scales = nullptr;
};

struct Layer {
    Mixer kind = Mixer::Gdn;
    const float* attn_norm = nullptr;   ///< the mixer's input norm, offset folded (1 + w)
    const float* ffn_norm = nullptr;    ///< the FFN's
    // gated delta-net: value heads in the order where value head h meets key head h % k_heads
    Linear qkv, z, out;
    const uint16_t* w_ab = nullptr;     ///< bf16 [2 v_heads][n_embd]: the alpha rows, then the beta rows
    const float *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *gamma = nullptr;
    // attention: q gives [query | gate] per head
    Linear q, k, v, o;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // FFN (for a routed-expert layer, Geometry::moe_experts > 0, the shared expert: n_ff wide)
    Linear gate, up, down;
    // routed experts: the router's rows then the shared expert's gate row (bf16 [moe_experts + 1][n_embd]), and the experts'
    // blobs (kernels/moe_ffn.hpp)
    const uint16_t* router = nullptr;
    const uint8_t* experts = nullptr;
    const unsigned long long* expert_blobs = nullptr;   ///< device [moe_experts]: each expert's blob address (moe_plan's)
    int tier_layer = -1;   ///< the layer's place in the expert tier (Options::tier: its experts' tables and staging), -1: none
};

/// The drafter layer a pack may carry (multi-token prediction): fc(concat(norm_e(embed(next)), norm_h(hidden))),
/// one attention layer with its FFN, a final norm, the main head.
struct Mtp {
    bool present = false;
    Linear fc;
    const float *norm_e = nullptr, *norm_h = nullptr, *norm = nullptr;
    Layer layer;
};

/// A block drafter (DFlash 2): the target's rows at a few layers, projected and normed, are the context (K/V in a
/// sliding window) of a few non-causal attention layers that read a block [anchor, mask, ...] and give every slot's
/// candidates at once; a selector walks one path through them.  The head is the target's.
struct BlockDrafter {
    struct Layer {
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *base_a = nullptr, *base_f = nullptr;   // the two convolutions' base kernels [2][2][n_embd]
        Linear q, k, v, o, gate, up, down, conv_a, conv_f;
    };
    bool present = false;
    int block = 0, mask_id = 0, conv_group = 0, rank = 0, top_k = 0, window = 0;
    int n_head = 0, n_kv = 0, head_dim = 0;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> target_layers;          ///< the target layers whose outputs it reads, in order
    std::vector<Linear> fc;                  ///< per target layer, its block of the feature projection
    const float *hidden_norm = nullptr, *norm = nullptr;
    std::vector<Layer> layers;
    const uint16_t *sel_h = nullptr, *pred = nullptr, *succ = nullptr;   // bf16 [rank][n_embd], [vocab][rank] x 2
    const float *sel_u_scale = nullptr, *sel_c_scale = nullptr;          // optional fp32 [block - 1] depth scales (UBTree)
};

struct Geometry {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_vocab = 0;
    int moe_experts = 0, moe_used = 0, moe_ff = 0;   ///< routed experts a layer holds, those a token uses, their width (0: dense FFN)
    int n_head = 0, n_kv = 0, head_dim = 0;
    kernels::RopeSpec rope;
    int gdn_state = 0, gdn_k_heads = 0, gdn_v_heads = 0, gdn_conv = 0;
    kernels::GdnGate gdn_gate = kernels::GdnGate::Silu;
    float eps = 1e-6f;
    std::vector<Mixer> kinds;
    int64_t context_length = 0;          ///< the longest context the model supports
    int gdn_layers() const;
    int attn_layers() const;
    int conv_channels() const { return 2 * gdn_k_heads * gdn_state + gdn_v_heads * gdn_state; }
    int value_width() const { return gdn_v_heads * gdn_state; }
    /// Empty when the shared kernels take this geometry, else why not.
    std::string check() const;
};

struct Weights {
    std::vector<Layer> layers;
    const uint16_t* embd = nullptr;     ///< bf16 [n_vocab][n_embd], device-visible (may be mapped host memory)
    const float* out_norm = nullptr;
    Linear head;
    Mtp mtp;
    BlockDrafter dflash;
};

/// Which drafter a model's sessions run.
enum class Drafter { None, Mtp, Block };

struct Options {
    int64_t max_context = 0;            ///< cells each session holds
    int sessions = 1;
    int spec = 0;                       ///< rows a decode window may hold (0 or 1: one)
    bool draft = false;                 ///< run the pack's drafter
    Drafter drafter = Drafter::None;    ///< which one
    uint64_t host_embedding_bytes = 0;  ///< the token embedding the adapter keeps in page-locked RAM (a row lookup per token)
    uint64_t gpu_weight_bytes = 0;      ///< the weights the adapter put on the main card (its "GiB on the GPU" load figure, no KV cache)
    bool vision = false;                ///< requests may carry images
    bool kv_int8 = false;               ///< the attention layers' K/V as int8 codes with a scale per 64 values
    bool kv_fp4 = false;                ///< with kv_int8: NVFP4 codes in those buffers instead (kernels::KvInt8::fp4)
    bool kv_k8v5 = false;               ///< rotated Q8_0 K + rotated Q5_1 V blocks (kernels::KvInt8::k8v5)
    /// The attention cache is quantized (int8, NVFP4 or K8V5) instead of fp16.
    bool kv_quantized() const { return kv_int8 || kv_k8v5; }
    /// The cache format the size helpers take: 0 fp16, 1 int8, 2 NVFP4, 3 K8V5.
    int kv_format() const { return kv_k8v5 ? 3 : kv_fp4 ? 2 : kv_int8 ? 1 : 0; }
    /// K/V streaming: each attention layer keeps its first kv_resident cells on the card and the rest in page-locked RAM,
    /// read over the bus by every decode window and staged to the card for each prompt chunk (0, or at least max_context:
    /// all on the card)
    int64_t kv_resident = 0;
    /// The KV pool: every session's per-position cells (the attention layers' and the MTP drafter's) are backed from one
    /// pool on the card as its conversation grows (core::ElasticArray over the whole context, core::KvPool), so a session
    /// costs its recurrent state and small buffers alone until it holds cells. One card, every cell on it.
    bool kv_pool = false;
    /// The layers this card holds and runs, [layer_begin, layer_end) (layer_end 0: to the last); its sessions keep the cells
    /// and recurrent state of those layers only.
    int layer_begin = 0, layer_end = 0;
    core::FileRange mmproj;             ///< the vision projector (vision/mmproj)
    std::string arch;                   ///< the architecture name, for messages
    /// The routed experts where an expert tier keeps them (the adapter's, opened in the start's plan): the card holds some
    /// of each layer's, the others are in RAM.  A decode window hands the pairs off the card to the CPU pool
    /// (core/tier_experts.hpp) and a prompt chunk stages them on the card (core/expert_staging.hpp).  Null: every expert in
    /// the layers' own blobs.
    core::ExpertTier* tier = nullptr;
    float* tier_rows = nullptr;         ///< mapped [kernels::kBellPairs][n_embd]: the CPU pool's rows of a window's pairs
    int stage_experts = 0;              ///< the most experts a layer may have off the card in a prompt's staging
    uint64_t stage_slot = 0;            ///< a staging place's bytes
};

class Model;
void destroy(Model* m);
struct ModelDeleter {
    void operator()(Model* m) const { destroy(m); }
};
using ModelPtr = std::unique_ptr<Model, ModelDeleter>;

/// The model's shared state: geometry, weights, and what its sessions use one at a time (scratch, the image encoder).
/// Sessions run one after another on the serving thread; each call leaves its stream idle. The decode windows of several
/// sessions (at most kWindow rows in all) run as one batch through `ModelSession::decode_batch`.
ModelPtr make_model(const Geometry& g, const Weights& w, const Options& o, std::string& err);
/// Once the weights have landed (make_model takes them still to be read): the forms decode windows read made from them
/// (the block drafter's planes and copies).
bool attach_drafter(Model& m, std::string& err);
/// With Options::tier, once the start's reads have run: the tier's placement into the decode windows' tables and the
/// prompts' staging.
bool attach_tier(Model& m, std::string& err);
std::unique_ptr<model::ModelSession> make_session(Model& m, std::string& err);
/// With the KV pool, once every session is made: the prompt workspaces placed, then the pool sized from the device memory
/// left past `reserve` bytes and the spare the batch windows' graphs take; it holds one session of the whole context or
/// fails. Without it nothing.
bool size_kv_pool(Model& m, uint64_t reserve, std::string& err);
/// With the KV pool: whether one more session (its device memory outside the pool) still leaves the pool one conversation
/// of the whole context (true without). Sessions cost the pool nothing idle: running ones are admitted by its pages, and the
/// newest give way to a conversation the pool cannot otherwise hold (preemption).
bool room_for_session(Model& m, uint64_t reserve);
/// Layers a prompt split's card may hold (the last ones): the most its share's cut puts there.
constexpr int kPromptSplitLayers = 20;
/// The prompt split: CUDA device `dev` reads layers [l_min, n_layers) of long prompts' chunks while the main card reads the
/// next chunk's first layers.  `w` holds the weights of those layers on `dev` (the others empty), still to be read.
/// Allocates the stage (its session, buffers and hand-off memory); called with the main card current, before any session
/// is made.  True with no stage when the context is too short for one.
bool plan_prompt_split(Model& m, int dev, int l_min, const Weights& w, std::string& err);
/// Once the stage's weights have landed: one chunk of zero rows through its layers, so that its kernels are loaded before the first
/// prompt reads them (a lazily loaded kernel stalls the main card's queue).  Its state is left empty.  True with no stage.
bool warm_prompt_split(Model& m, std::string& err);
/// The layer split: CUDA device `dev` holds layers [cut, end) of `w` (their weights already on `dev`, the others empty) with
/// their cells and recurrent state, and runs them in every decode window and prompt chunk of `m`, which holds the layers
/// before `cut`.  `end` 0 runs through the last layer.  A card that already forwards to another keeps that hand-off; the
/// card attached here takes the new one.  Called with the parent card current (the main card, for the first stage), before
/// any session is made.  Products are planned as the card that holds layer 0, so every stage matches that card to the bit.
bool attach_split(Model& m, int dev, int cut, const Weights& w, std::string& err, int layer_end = 0);
/// Layers across `n_cards` (3 or more). `bounds` has `n_cards + 1` entries (0 .. n_layers), `devs[c]` is the CUDA device of
/// card c (`devs[0]` is the main card), and `ws[c]` holds that card's layers. Card 0 is `m`, already built.
bool attach_split_chain(Model& m, const int* devs, const int* bounds, const Weights* ws, int n_cards, std::string& err);
/// Main-card bytes a second card's stage keeps (its hand-off buffers and the drafter features it holds back).
uint64_t stage_main_bytes(const Geometry& g, const BlockDrafter& drafter);
/// Main-card bytes a prompt split keeps (its hand-off buffers and the drafter features it holds back); 0 when a context of
/// `max_context` cells is too short for one.
uint64_t prompt_split_main_bytes(const Geometry& g, const BlockDrafter& drafter, int64_t max_context);
/// The cells of each attention layer a session keeps on the card (kv_resident's rule).
int64_t resident_cells(int64_t max_context, int64_t kv_resident);
/// Device bytes one session takes (its KV cells on the card, recurrent states and window rows) on a card that holds layers
/// [lb, le) (le 0: to the last); the logits and the drafter's state on the card that holds layer 0.
uint64_t session_bytes(const Geometry& g, int64_t max_context, bool mtp, int kv = 0, int64_t kv_resident = 0, int lb = 0,
                       int le = 0);
/// Device bytes one session's cells and recurrent state take in layer `il`.
uint64_t session_layer_bytes(const Geometry& g, int il, int64_t max_context, int kv, int64_t kv_resident);
/// Page-locked host bytes one session's streamed K/V takes (0 without streaming).
uint64_t session_host_bytes(const Geometry& g, int64_t max_context, int kv, int64_t kv_resident);
/// Device bytes the model's shared scratch takes (with streaming, the VRAM copy a prompt chunk reads one layer's far cells from).
uint64_t shared_bytes(const Geometry& g, int64_t max_context, int kv = 0, int64_t kv_resident = 0);
/// The routed experts' scratch a model allocates (a prompt chunk's and the decode windows'), beside its weights.
uint64_t moe_bytes(const Geometry& g);
/// The device memory the KV pool leaves free beside its reserve, for what the engine allocates after it (the batch
/// windows' graphs, the image encoder's per-request buffers).
uint64_t pool_spare(const Options& o);
/// The prompt workspaces of a full chunk (ensure_chunk's, before the KV pool takes what is left).
uint64_t prompt_bytes(const Geometry& g);
/// Device bytes a session's block drafter keeps (its context ring and its window rows); 0 without one.
uint64_t block_session_bytes(const Geometry& g, const BlockDrafter& bd);
/// What a two-card layer split divides for `o` (its sessions, context and drafter): per layer its weights (`layer_weights`)
/// and every slot's cells and state there; per card what it holds whatever its layers: the main card `main_weights` (head,
/// norms, drafter), the shared scratch, each slot's rest and the hand-off buffers, the second card its scratch and landing
/// residuals. The rooms are the caller's.
model::SplitSpec split_spec(const Geometry& g, const Options& o, const BlockDrafter& bd, const std::vector<uint64_t>& layer_weights,
                            uint64_t main_weights, int n_cards = 2);

}  // namespace basalt::dense
