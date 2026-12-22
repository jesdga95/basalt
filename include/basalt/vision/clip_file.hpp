// basalt/vision/clip_file.hpp - a projector file (GGUF, architecture "clip"), whatever it projects: its metadata and tensors.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::vision {

struct TensorRef {
    std::string name;
    uint32_t type = 0;               ///< ggml type id: 0 F32, 1 F16, 30 BF16
    std::vector<int64_t> ne;         ///< ggml order: ne[0] is the contiguous axis
    const void* data = nullptr;
    size_t bytes = 0;
    int64_t elems() const { int64_t n = 1; for (int64_t d : ne) n *= d; return n; }
};

/// A metadata value: a number (kept as a double), a string, or an array of numbers; other arrays are skipped.
struct MetaValue {
    bool num = false;
    double d = 0;
    std::string s;
    std::vector<double> arr;
};
using Metadata = std::map<std::string, MetaValue>;

class ClipFile {
public:
    ClipFile() = default;
    ~ClipFile() { release(); }
    ClipFile(const ClipFile&) = delete;
    ClipFile& operator=(const ClipFile&) = delete;

    /// Drops the file's bytes: tensor pointers are invalid afterwards.  For callers that copied the weights.
    void release();

    /// A tensor by name; null when absent.
    const TensorRef* find(const std::string& name) const;
    /// A required tensor of the given type and element count (ne product); null with `err` set otherwise.
    const TensorRef* need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const;

protected:
    /// Reads the GGUF at `range` in place (a whole file, or a section of a .basalt; mapped when the file system refuses
    /// unbuffered reads) into `kv` and the tensors.  False with `err` for a file that is not a well-formed one.
    bool read(const core::FileRange& range, Metadata& kv, std::string& err);

private:
    void* map_ = nullptr;
    platform::MappedFile mapping_;   ///< the file's view, when `map_` is one
    bool mapped_ = false;   ///< `map_` is a file mapping (else allocated memory the file was read into)
    size_t size_ = 0;
    std::map<std::string, TensorRef> tensors_;
};

}  // namespace basalt::vision
