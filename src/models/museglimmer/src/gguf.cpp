#include "gguf.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gl {

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case 0: return {1, 4};       // F32
        case 1: return {1, 2};       // F16
        case 2: return {32, 18};     // Q4_0
        case 3: return {32, 20};     // Q4_1
        case 6: return {32, 22};     // Q5_0
        case 7: return {32, 24};     // Q5_1
        case 8: return {32, 34};     // Q8_0
        case 9: return {32, 36};     // Q8_1
        case 10: return {256, 84};   // Q2_K
        case 11: return {256, 110};  // Q3_K
        case 12: return {256, 144};  // Q4_K
        case 13: return {256, 176};  // Q5_K
        case 14: return {256, 210};  // Q6_K
        case 15: return {256, 292};  // Q8_K
        case 16: return {256, 66};   // IQ2_XXS
        case 17: return {256, 74};   // IQ2_XS
        case 18: return {256, 98};   // IQ3_XXS
        case 19: return {256, 50};   // IQ1_S
        case 20: return {32, 18};    // IQ4_NL
        case 21: return {256, 110};  // IQ3_S
        case 22: return {256, 82};   // IQ2_S
        case 23: return {256, 136};  // IQ4_XS
        case 29: return {256, 56};   // IQ1_M
        case 30: return {1, 2};      // BF16
        case 42: return {64, 18};    // Q2_0 (Strata)
        case 45: return {64, 36};    // NVFP4_PLANES: Basalt pack type; as long as ggml's NVFP4 block, read by the NVF4 path
        case 46: return {128, 132};  // MXFP8: Basalt pack type (vision tower), 4 UE8M0 scale bytes + 128 E4M3 codes per 128 values
    }
    throw std::runtime_error("gguf: unsupported ggml type " + std::to_string(t));
}

namespace {
struct Cursor {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;
    bool ok() const { return p <= end; }
    void need(size_t n) { if ((size_t) (end - p) < n) throw std::runtime_error("gguf: truncated file"); }
    template <typename T> T get() { need(sizeof(T)); T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    std::string str() { uint64_t n = get<uint64_t>(); need((size_t) n); std::string s((const char*) p, (size_t) n); p += n; return s; }
    void skip(uint64_t n) { need((size_t) n); p += n; }
};

int64_t read_int(Cursor& c, uint32_t t) {
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 7: return c.get<uint8_t>() != 0;
        case 10: return (int64_t) c.get<uint64_t>();
        case 11: return c.get<int64_t>();
        default: throw std::runtime_error("gguf: not an integer type " + std::to_string(t));
    }
}

void skip_value(Cursor& c, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: c.skip(1); break;
        case 2: case 3: c.skip(2); break;
        case 4: case 5: case 6: c.skip(4); break;
        case 8: { uint64_t n = c.get<uint64_t>(); c.skip(n); break; }
        case 9: {
            uint32_t et = c.get<uint32_t>();
            uint64_t n = c.get<uint64_t>();
            if (et == 8) { for (uint64_t k = 0; k < n; ++k) { uint64_t m = c.get<uint64_t>(); c.skip(m); } }
            else if (et >= 0 && et <= 7) {
                size_t sz = et == 0 || et == 1 || et == 7 ? 1 : (et == 2 || et == 3 ? 2 : 4);
                c.skip(n * sz);
            } else if (et >= 10 && et <= 12) { c.skip(n * 8); }
            else throw std::runtime_error("gguf: bad array element type " + std::to_string(et));
            break;
        }
        case 10: case 11: case 12: c.skip(8); break;
        default: throw std::runtime_error("gguf: bad value type " + std::to_string(t));
    }
}
}  // namespace

void Gguf::map_file(const std::string& path) {
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("gguf: cannot open " + path + ": " + std::strerror(errno));
    struct stat st;
    if (fstat(fd_, &st) != 0) throw std::runtime_error("gguf: cannot stat " + path);
    size_ = (size_t) st.st_size;
    map_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        throw std::runtime_error("gguf: mmap failed for " + path);
    }
}

Gguf::Gguf(const std::string& path) {
    try {
        map_file(path);
        parse();
    } catch (...) {
        if (map_) ::munmap(map_, size_);
        map_ = nullptr;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        throw;
    }
}

Gguf::~Gguf() {
    if (map_) ::munmap(map_, size_);
    if (fd_ >= 0) ::close(fd_);
}

void Gguf::parse() {
    Cursor c{(const uint8_t*) map_, (const uint8_t*) map_ + size_};
    if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path_);
    uint32_t ver = c.get<uint32_t>();
    if (ver != 3) throw std::runtime_error("gguf: only v3 is read (got v" + std::to_string(ver) + ")");
    uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        uint32_t vt = c.get<uint32_t>();
        Value v;
        v.type = vt;
        if (vt == 8) {
            v.s = c.str();
        } else if (vt == 9) {
            v.is_array = true;
            v.elem_type = c.get<uint32_t>();
            v.count = c.get<uint64_t>();
            if (v.elem_type == 8) {
                bool keep = v.count <= 8192 || key == "tokenizer.ggml.tokens";
                if (keep) v.sa.reserve((size_t) v.count);
                for (uint64_t k = 0; k < v.count; ++k) {
                    if (keep) v.sa.push_back(c.str());
                    else { uint64_t n = c.get<uint64_t>(); c.skip(n); }
                }
            } else if (v.elem_type >= 0 && v.elem_type <= 7) {
                bool keep = v.count <= 8192 || key == "tokenizer.ggml.token_type";
                for (uint64_t k = 0; k < v.count; ++k) {
                    int64_t x = read_int(c, v.elem_type);
                    if (keep) v.ia.push_back(x);
                }
            } else if (v.elem_type == 10 || v.elem_type == 11) {
                bool keep = v.count <= 8192;
                for (uint64_t k = 0; k < v.count; ++k) {
                    int64_t x = c.get<int64_t>();
                    if (keep) v.ia.push_back(x);
                }
            } else if (v.elem_type == 6 || v.elem_type == 12) {
                bool keep = v.count <= 8192;
                for (uint64_t k = 0; k < v.count; ++k) {
                    double x = v.elem_type == 6 ? (double) c.get<float>() : c.get<double>();
                    if (keep) v.fa.push_back(x);
                }
            } else {
                throw std::runtime_error("gguf: bad array element type in " + key);
            }
        } else if (vt == 6) {
            v.f = (double) c.get<float>();
        } else if (vt == 12) {
            v.f = c.get<double>();
        } else {
            v.i = read_int(c, vt);
            if (key == "general.alignment") align = (uint64_t) v.i;
        }
        kv_[key] = std::move(v);
    }

    std::vector<Tensor> ts;
    ts.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = c.str();
        uint32_t nd = c.get<uint32_t>();
        if (nd < 1 || nd > 4) throw std::runtime_error("gguf: bad dims for " + t.name);
        t.n_dims = (int) nd;
        for (uint32_t d = 0; d < nd; ++d) t.ne[d] = (int64_t) c.get<uint64_t>();
        t.type = c.get<uint32_t>();
        t.offset = c.get<uint64_t>();
        ts.push_back(std::move(t));
    }
    uint64_t pos = (uint64_t) (c.p - (const uint8_t*) map_);
    data_start_ = (pos + align - 1) / align * align;
    for (auto& t : ts) {
        TypeInfo ti = type_info(t.type);
        uint64_t nel = 1;
        for (int d = 0; d < 4; ++d) nel *= (uint64_t) t.ne[d];
        if (nel % (uint64_t) ti.block) throw std::runtime_error("gguf: tensor " + t.name + " misaligned to its block");
        uint64_t nbytes = nel / (uint64_t) ti.block * (uint64_t) ti.bytes;
        if (data_start_ + t.offset + nbytes > size_)
            throw std::runtime_error("gguf: tensor " + t.name + " runs past end of " + path_);
        t.data = (const uint8_t*) map_ + data_start_ + t.offset;
        t.nbytes = (size_t) nbytes;
        t.offset = data_start_ + t.offset;
        tensors_[t.name] = std::move(t);
    }
}

bool Gguf::has(const std::string& key) const { return kv_.count(key) != 0; }
int64_t Gguf::get_i(const std::string& key, int64_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (it->second.type == 6 || it->second.type == 12) return (int64_t) it->second.f;
    return it->second.i;
}
int64_t Gguf::need_i(const std::string& key) const {
    if (!kv_.count(key)) throw std::runtime_error("gguf: missing key " + key);
    return get_i(key, 0);
}
double Gguf::get_f(const std::string& key, double def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (it->second.type == 6 || it->second.type == 12) return it->second.f;
    return (double) it->second.i;
}
double Gguf::need_f(const std::string& key) const {
    if (!kv_.count(key)) throw std::runtime_error("gguf: missing key " + key);
    return get_f(key, 0.0);
}
std::string Gguf::get_s(const std::string& key, const std::string& def) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? def : it->second.s;
}
std::vector<int64_t> Gguf::get_ia(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || !it->second.is_array) throw std::runtime_error("gguf: missing array " + key);
    return it->second.ia;
}
const std::vector<std::string>& Gguf::tokens() const {
    auto it = kv_.find("tokenizer.ggml.tokens");
    if (it == kv_.end()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens");
    return it->second.sa;
}
const std::vector<int64_t>& Gguf::token_types() const {
    auto it = kv_.find("tokenizer.ggml.token_type");
    if (it == kv_.end()) throw std::runtime_error("gguf: no tokenizer.ggml.token_type");
    return it->second.ia;
}
const Tensor* Gguf::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::t(const std::string& name) const {
    const Tensor* p = find(name);
    if (!p) throw std::runtime_error("gguf: missing tensor " + name);
    return *p;
}

}  // namespace gl
