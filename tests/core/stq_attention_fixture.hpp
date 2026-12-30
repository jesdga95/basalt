#pragma once

#include <fstream>
#include <stdexcept>

template<class Matrix>
void read_stq_attention(Matrix& m, const char* path) {
    std::ifstream file(path, std::ios::binary);
    auto read = [&](auto& vec) {
        if (!file.read(reinterpret_cast<char*>(vec.data()), vec.size() * sizeof(vec[0])))
            throw std::runtime_error("missing or truncated attention projection");
    };
    read(m.packed);
    read(m.in);
    read(m.out);
    if (file.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error("oversized attention projection");
}
