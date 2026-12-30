// include/basalt/artifact/gguf_reader.hpp - the GGUF v3 reader, without a ggml dependency: it maps a file and parses its
// header, its metadata (every value type, arrays included) and its tensor directory. Shards are resolved by
// gguf_split.hpp. It exposes general.architecture; the model adapter registry (basalt/model/adapter.hpp) decides which
// architectures are accepted. `basalt-gguf <file.gguf> [--check]` prints and validates what it reads.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "basalt/platform/mapped_file.hpp"

namespace basalt::platform { class OpenedFile; }

namespace basalt {

// ---- ggml type ids we care about. 42 = Q2_0, the PrismML ternary 2-bit encoding this engine targets.
const char* ggml_type_name(uint32_t t);

// Block geometry: (elements per block, bytes per block). Q2_0 is 64/18, from the file's own offset brackets.
bool block_geometry(uint32_t t, int& elems, int& bytes);

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape; // GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    const char* type_name() const { return ggml_type_name(type); }
};

// A tensor's block geometry: its type's, except that an EXL3 n-gram row (types 181 .. 188) is one block of the tensor's
// own row width ne0, a multiple of 16 and at most 65536: an fp16 scale and ne0 steps of K bits, 2 + ne0 K / 8 bytes.
bool block_geometry(const TensorInfo& t, int& elems, int& bytes);

// A bounds-checked cursor over the mmapped header region. Every read is checked, so a truncated or
// corrupt file produces a precise error rather than a segfault.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const;
    void skip(uint64_t n);
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str();
    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

struct MetaValue {
    MetaType type = MetaType::U32;
    uint64_t u = 0;                // integer payloads
    double f = 0;                  // float payloads
    std::string s;                 // string payloads
    MetaType elem = MetaType::U32; // arrays
    uint64_t count = 0;
    std::vector<MetaValue> items;
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    double num() const {
        if (type == MetaType::F32 || type == MetaType::F64) return f;
        if (type == MetaType::I8 || type == MetaType::I16 || type == MetaType::I32 || type == MetaType::I64)
            return (double) (int64_t) u;
        return (double) u;
    }
};

void skip_value(Cursor& c, MetaType t, int depth = 0);

MetaValue read_value(Cursor& c, MetaType t, int depth = 0);

// A GGUF-shaped view of a file that is not a GGUF: the metadata and the tensor directory come from elsewhere
// (a .basalt model file's `meta` section) and every tensor offset is an absolute file offset.  Registered under the
// file's path, so everything that opens `GgufFile(path)` reads the tensors in place from it.  A pack in parts is
// registered under its first part's path, and `data_path` names the part whose bytes the offsets index (the one that
// holds the `gguf` section).
struct VirtualGguf {
    std::map<std::string, MetaValue> meta;
    std::vector<TensorInfo> tensors;   // offset: absolute, from the start of the data file
    std::string data_path;             // the file the offsets index; empty: the path it is registered under
    std::shared_ptr<const platform::OpenedFile> file;   // the open data file whose offsets were validated
};

void gguf_register_virtual(const std::string& path, const std::shared_ptr<const VirtualGguf>& v);

class GgufFile {
public:
    explicit GgufFile(const std::string& path);
    /// A GGUF stored whole inside a larger file: `bytes` bytes at `offset`.
    GgufFile(const std::string& path, uint64_t offset, uint64_t bytes);
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, MetaValue>& metadata() const { return meta_; }
    uint32_t version() const { return version_; }
    uint64_t data_start() const { return data_start_; }
    uint64_t file_size() const { return size_; }
    uint64_t alignment() const { return alignment_; }
    const std::string& path() const { return path_; }
    /// The pack part that backs a registered view's absolute tensor offsets.
    const std::shared_ptr<const platform::OpenedFile>& file() const { return file_; }
    /// A view over a registered non-GGUF file (see VirtualGguf): tensor offsets are absolute, data_start() is 0.
    bool is_virtual() const { return virtual_; }

    const TensorInfo* find(const std::string& name) const;
    uint64_t count_type(const char* tn) const;
    const MetaValue* get(const std::string& key) const;
    // Stream complete arrays on demand without retaining large vocabularies in the metadata sample.
    template<class Visitor> void visit_array(const std::string& key, MetaType elem, Visitor visit) const {
        const auto pos = arrays_.find(key);
        const auto* value = get(key);
        if (pos == arrays_.end() || !value || value->type != MetaType::ARRAY || value->elem != elem)
            throw std::runtime_error("GGUF: missing or incompatible array " + key);
        Cursor c(base_ + pos->second, size_ - pos->second);
        for (uint64_t i = 0; i < value->count; ++i) visit(read_value(c, elem, 1));
    }

    const uint8_t* tensor_data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }

private:
    void open();
    void close();
    void parse();

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0, alignment_ = 32;
    uint64_t range_off_ = 0, range_bytes_ = 0;
    uint32_t version_ = 0;
    platform::MappedFile map_;
    std::shared_ptr<const platform::OpenedFile> file_;
    bool virtual_ = false;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, MetaValue> meta_;
    std::map<std::string, size_t> arrays_;
};

// Bytes of a tensor's payload from its shape and block geometry; 0 when the type is unknown, a row is not whole
// blocks, or the count overflows.
uint64_t tensor_payload_bytes(const TensorInfo& t);

// The shards of one model (basalt::gguf_split_paths), opened together; tensors are looked up across all of them.
// Split-key validation is a property of the
// model rather than of one loader: a split GGUF carries the model's metadata (general.architecture and the
// model keys) in its FIRST shard only, and the later shards just declare split.count / split.no /
// split.tensors.count.  Unsloth's UD-Q4_K_XL is the extreme case: shard 1 holds the metadata and no tensor at
// all, and output.weight, token_embd.weight and the PLE table live in shard 2.  So the architecture is checked
// on `meta()` and a tensor is read from the shard that holds it.
//
// Refused at construction: a later shard whose split keys disagree with shard 1's (another model's shard, or a
// shard renamed into the family), a split model whose tensor directories do not add up to split.tensors.count,
// and a tensor name present in two shards (GGUF has no index to say which one is meant).
class GgufModel {
public:
    explicit GgufModel(const std::vector<std::string>& paths);
    /// Opens every shard of the model that `any_shard` belongs to (throws when one is missing).
    static GgufModel open(const std::string& any_shard);

    size_t size() const { return shards_.size(); }
    const GgufFile& shard(size_t i) const { return *shards_[i]; }
    /// The metadata shard: general.architecture and the model's keys.
    const GgufFile& meta() const { return *shards_[0]; }
    /// The tensor named `name` (its shard index in `*shard`), or nullptr.
    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const;
    /// Whether `t` (a tensor of shard `s`) has a known byte count that lies inside its file.
    bool in_bounds(const TensorInfo& t, size_t s) const;

private:
    void validate_split() const;

    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::map<std::string, std::pair<size_t, const TensorInfo*>> index_;
};

} // namespace basalt
