// tests/models/mistral5/tiny_pack.hpp - a .basalt file with one section of zeros, for what a start decides by a section's name.
#pragma once

#include "basalt/core/model_format.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <string>

/// Writes a one-section pack to `path`; false when the file cannot be written.
inline bool write_tiny_pack(const std::string& path, const std::string& section) {
    using namespace basalt::core;
    constexpr uint64_t bytes = 16;
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof h.magic);
    h.version = kModelVersion;
    h.n_sections = 1;
    h.file_bytes = kSectionAlign + bytes;
    SectionEntry e{};
    std::copy_n(section.data(), std::min(section.size(), sizeof e.name - 1), e.name);
    e.offset = kSectionAlign;
    e.bytes = bytes;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&h), sizeof h);
    f.write(reinterpret_cast<const char*>(&e), sizeof e);
    f.seekp((std::streamoff) h.file_bytes - 1);
    f.put('\0');
    f.close();
    return f.good();
}
