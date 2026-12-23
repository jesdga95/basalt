// Optional external DeepSeek Engram: validate adjacent GGUF table views against pack metadata.
#pragma once
#include "basalt/artifact/gguf_reader.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

// External table views must agree with the pack's global head offsets at every layer boundary.
inline bool external_layer_span(uint64_t begin, uint64_t rows, const std::vector<uint64_t>& offsets,
                                const std::vector<uint64_t>& primes, size_t layer, size_t cols) {
    if (!cols || offsets.size() != primes.size() || layer >= offsets.size() / cols) return false;
    for (size_t j = layer * cols; j < (layer + 1) * cols; ++j) {
        if (offsets[j] != begin || !primes[j] || primes[j] > rows) return false;
        begin += primes[j];
        rows -= primes[j];
    }
    return rows == 0;
}

inline bool external_engram_offset(const std::string& path, uint64_t rows, uint32_t row_bytes,
                                   int row_values, int type, const std::vector<int>& layers,
                                   const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& primes,
                                   size_t cols, uint64_t& offset, std::string& err) {
    try {
        GgufFile file(path);
        if (rows == 0 || row_bytes == 0 || row_values != 256 ||
            engram_row_bytes(type, row_values) != row_bytes ||
            file.tensors().size() != layers.size() || layers.empty()) {
            err = "external Engram: incompatible table geometry";
            return false;
        }
        uint64_t covered = 0, bytes = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& t = file.tensors()[i];
            if (t.name != "blk." + std::to_string(layers[i]) + ".engram_embd.weight" ||
                t.type != static_cast<uint32_t>(type) || t.shape.size() != 2 ||
                t.shape[0] != static_cast<uint64_t>(row_values) || t.shape[1] == 0 ||
                covered > rows || t.shape[1] > rows - covered || t.offset != bytes ||
                !external_layer_span(covered, t.shape[1], offsets, primes, i, cols) ||
                t.shape[1] > (std::numeric_limits<uint64_t>::max() - bytes) / row_bytes) {
                err = "external Engram: wrong layers, type, rows or nonadjacent table offsets";
                return false;
            }
            covered += t.shape[1];
            bytes += t.shape[1] * row_bytes;
        }
        const uint64_t payload = file.data_start() <= file.file_size() ? file.file_size() - file.data_start() : 0;
        const uint64_t align = file.alignment() ? file.alignment() : 1;
        const uint64_t pad = (align - (bytes % align)) % align;
        if (covered != rows || file.data_start() > file.file_size() ||
            payload < bytes || (payload != bytes && (pad == 0 || payload - bytes != pad))) {
            err = "external Engram: incomplete table or unexpected trailing payload";
            return false;
        }
        offset = file.data_start();
        return true;
    } catch (const std::exception& e) {
        err = std::string("external Engram: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::deepseek41
