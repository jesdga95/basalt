// src/models/nemotronh/session_scratch.hpp - what session.cpp and session_head.cpp share: the CUDA error check and the window's
// device buffers.
#pragma once

#include "models/nemotronh/session.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("nemotronh: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

/// The window's device buffers, each [T][width].
struct NemotronSession::Scratch {
    float* x = nullptr;         // the residual stream [T][E]
    float* normed = nullptr;    // [T][E]
    float* mix = nullptr;       // a mixer's output [T][E]
    float* aux = nullptr;       // a second [T][E]: the shared expert's output
    float* zxbcdt = nullptr;    // [T][in_proj rows]
    float* xbc = nullptr;       // [T][conv_dim]
    float* y = nullptr;         // [T][inner]
    float* yn = nullptr;        // [T][inner]
    float* q = nullptr;         // [T][n_head * hd]
    float* k = nullptr;         // [T][n_kv * hd]
    float* v = nullptr;
    float* ao = nullptr;        // [T][n_head * hd]
    float* up = nullptr;        // [T][max(n_ff, shared ff)]
    float* latent = nullptr;    // [T][width]
    float* esum = nullptr;      // [T][width]
    float* rlogits = nullptr;   // [T][n_expert]
    float* rweights = nullptr;  // [T][n_used]
    int32_t* rids = nullptr;    // [T][n_used]
    std::vector<void*> blocks;
};

}  // namespace basalt::models::nemotronh
