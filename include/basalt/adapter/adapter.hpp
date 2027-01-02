// include/basalt/adapter/adapter.hpp - an adapter file as low-rank steps at a model's places: y += s B (A x) + b.
//
// A model lists its places once: each one's widths and the names a file calls it by. The readers take PEFT directories
// (adapter_config.json beside adapter_model.safetensors), llama.cpp LoRA GGUF files and llama.cpp control vectors, and refuse
// a file whole when any part of it has no place or is not a plain low-rank step. Files are untrusted: every count, size and
// offset is checked against the file and the place before memory is taken for it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::adapter {

/// How a file orders the values of one side of a product, when a pack orders them in other blocks: value `first + b width + i`
/// of the pack is value `first + from[b] width + i` of the file. Empty `from`: the same order.
struct Blocks {
    int first = 0, width = 0;
    std::vector<int> from;
    int source(int i) const {
        if (from.empty() || i < first) return i;
        return first + from[(size_t) ((i - first) / width)] * width + (i - first) % width;
    }
};

/// A file's name for (part of) a place. The file's tensor has `rows` outputs, of which `take` from `row` on are the place's
/// outputs from `at` on; 0 rows: the place's own.
struct Source {
    std::string name;
    int rows = 0, row = 0, take = 0, at = 0;
    Blocks in, out;           ///< `out` counts in the file tensor's outputs
};

struct Place {
    enum class Kind { Product, Embedding, Residual };   ///< Embedding: x is a token id, `in` the vocabulary
    Kind kind = Kind::Product;
    int layer = -1;                ///< -1: outside the layers
    int in = 0, out = 0;
    int experts = 0;               ///< > 0: the factors of every routed expert, by its number in the checkpoint
    std::vector<Source> gguf;      ///< full tensor names: "blk.3.attn_q.weight"
    std::vector<Source> peft;      ///< module paths below the text model: "layers.3.self_attn.q_proj"
};

struct Places {
    std::vector<std::string> archs;    ///< the general.architecture spellings a GGUF adapter of this model may have
    std::vector<Place> list;
};

/// One file as the user gave it.
struct File {
    std::string path;              ///< a GGUF file, a PEFT directory, or its adapter_model.safetensors
    float scale = 1.0f;
    int first_layer = -1, last_layer = -1;   ///< inclusive; -1: every place
    std::string mode = {};         ///< a control vector's: "add" or "project"
};

enum class Num : int32_t { F32, F16, BF16 };

/// The factors at one place: A [experts][rank][in], B [experts][rank][out], in `type`.
struct Factors {
    int place = 0;
    int rank = 0;
    float scale = 1.0f;
    Num type = Num::F32;
    std::vector<uint8_t> a, b;
    std::vector<float> bias;       ///< [out], scaled; empty: none
};

inline constexpr int kMaxRank = 256;   ///< at one place, stacked files together

struct Adapter {
    /// A plain hash of the factors, their scales and places; never 0, which is the base model. The conversation caches keep
    /// states apart by it and take two that match for the same adapter. The model is not part of it: a cache in RAM serves
    /// one engine, a store on disk has the pack in its identity.
    uint64_t id = 0;
    bool decode_only = false;      ///< prompts stay on the base model (shared caches); applies only during decode
    std::vector<Factors> at;       ///< by place, each place once
    uint64_t bytes() const;
};

/// What factors take, from the files' headers.
struct Cost {
    uint64_t dense = 0, experts = 0;   ///< bytes: the routed experts' factors apart, which a card holds for what it runs
    int rank = 0;                      ///< the highest at one place that is no routed expert's
};
/// The most raw payload bytes the factors of `files` take, from their headers alone (a fused tensor's ranks that are
/// another place's are dropped as they are read). `cost()` adds slab alignment, device-table and allocation granularity
/// for memory planning. False with one line naming the file and what is wrong.
bool measure(const std::vector<File>& files, const Places& places, Cost& cost, std::string& err);

/// Reads `files` and sums them at each place; no files: the base model, id 0, nothing read or logged. `max_bytes`: the most memory the factors may take.
bool read(const std::vector<File>& files, const Places& places, uint64_t max_bytes, Adapter& out, std::string& err);

/// The files that make one adapter, and the name a request asks for it by. No name: every request that names none.
struct Named {
    std::string name;
    std::vector<File> files;
    bool decode_only = false;      ///< control vectors only: prompts stay neutral on base, adapter steers decode only
};

/// One `--adapter` value, `FILE[,scale=S][,layers=A-B][,mode=add|project][,decode-only=1|0][,name=NAME]`, added to `out`:
/// files of one name are summed. A comma in a path is part of it as long as no known key follows.
bool parse(const std::string& value, std::vector<Named>& out, std::string& err);

/// Checks that a `decode_only` adapter touches only residual-stream places (`Place::Kind::Residual`, i.e. control vectors).
bool validate_decode_only(const Adapter& adapter, const Places& places, const std::string& name, std::string& err);

/// Distinct non-zero cache/bank id for a `decode_only` adapter so the same control vector loaded both normally and
/// decode-only gets distinct identities in `Bank::by_id()`.
uint64_t decode_only_id(uint64_t base_id);

bool cost(const Places& places, const std::vector<Named>& named, Cost& out, std::string& err);

struct CardRange;  ///< cuts.hpp: one card's [first, last) layers

/// Per-card adapter factor bytes for a layer cut: `out[c]` is what the bank uploads on card `c` — its dense slab
/// (places `place_on_card` puts there: its layers, the embedding on card 0, a head on the last card), its experts
/// slab (places whose layer it runs), and the Factors table every card holds. The sum over cards is `cost()`'s
/// dense + experts, plus one table per card past the first. Empty when `named` is empty.
bool cost_for_cuts(const Places& places, const std::vector<Named>& named, const std::vector<CardRange>& cuts,
                   std::vector<uint64_t>& out, std::string& err);

/// y += what `f` adds to one expert's output for its down input h (FP32), on the CPU: `f` is the factors at `p`, `expert` its number.
void add_expert(const Factors& f, const Place& p, int expert, const float* h, float* y);

}  // namespace basalt::adapter
