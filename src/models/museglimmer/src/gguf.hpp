// Compact GGUF v3 reader for the Muse-Glimmer TP2 engine (metadata, tokenizer-independent).
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gl {

struct TypeInfo { int block; int bytes; };
TypeInfo type_info(uint32_t t);

struct Tensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    uint64_t offset = 0;          // absolute offset in the mapped file
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t row_bytes() const { return (size_t) (ne[0] / type_info(type).block) * type_info(type).bytes; }
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
    int64_t ncols() const { return ne[0]; }
};

struct Value {
    uint32_t type = 0;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    bool is_array = false;
    uint32_t elem_type = 0;
    uint64_t count = 0;
    std::vector<int64_t> ia;
    std::vector<double> fa;
    std::vector<std::string> sa;
};

class Gguf {
public:
    explicit Gguf(const std::string& path);
    virtual ~Gguf();
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;

    /// True for a Muse-Glimmer .basalt pack (the Pack subclass); false for a plain GGUF file.
    virtual bool is_pack() const { return false; }

    bool has(const std::string& key) const;
    int64_t get_i(const std::string& key, int64_t def) const;
    int64_t need_i(const std::string& key) const;
    double get_f(const std::string& key, double def) const;
    double need_f(const std::string& key) const;
    std::string get_s(const std::string& key, const std::string& def = "") const;
    std::vector<int64_t> get_ia(const std::string& key) const;
    const std::vector<std::string>& tokens() const;
    const std::vector<int64_t>& token_types() const;

    const Tensor& t(const std::string& name) const;
    const Tensor* find(const std::string& name) const;
    const std::map<std::string, Tensor>& all() const { return tensors_; }
    const std::string& path() const { return path_; }

protected:
    Gguf() = default;
    /// Opens `path` read-only and maps it whole into map_/size_/fd_ (throws on failure).
    void map_file(const std::string& path);
    void parse();
    std::string path_;
    void* map_ = nullptr;
    size_t size_ = 0;
    int fd_ = -1;
    std::map<std::string, Value> kv_;
    std::map<std::string, Tensor> tensors_;
    uint64_t data_start_ = 0;
};

}  // namespace gl
