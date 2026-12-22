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
    std::vector<Factors> at;       ///< by place, each place once
    uint64_t bytes() const;
};

/// The most bytes the factors of `files` take, from their headers alone: what a plan and a start both charge (a fused
/// tensor's ranks that are another place's are dropped as they are read). False with one
/// line naming the file and what is wrong.
/// `rank`: also the most at one place.
bool measure(const std::vector<File>& files, const Places& places, uint64_t& bytes, std::string& err, int* rank = nullptr);

/// Reads `files` and sums them at each place; no files: the base model, id 0, nothing read or logged. `max_bytes`: the most memory the factors may take.
bool read(const std::vector<File>& files, const Places& places, uint64_t max_bytes, Adapter& out, std::string& err);

/// The files that make one adapter, and the name a request asks for it by. No name: every request that names none.
struct Named {
    std::string name;
    std::vector<File> files;
};

/// One `--adapter` value, `FILE[,scale=S][,layers=A-B][,mode=add|project][,name=NAME]`, added to `out`: files of one name are
/// summed. A comma in a path is part of it as long as no known key follows.
bool parse(const std::string& value, std::vector<Named>& out, std::string& err);

/// What a set of adapters takes, from the files' headers.
struct Cost {
    uint64_t factors = 0;      ///< bytes on each card, the table aside
    int rank = 0;              ///< the highest at one place
};
bool cost(const Places& places, const std::vector<Named>& named, Cost& out, std::string& err);

}  // namespace basalt::adapter
