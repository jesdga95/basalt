// src/vision/encoder_cuda_stream.hpp - the host-side streaming weight recipe and arena fill of CudaEncoder.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::vision::enc_stream {

struct Seg {
    size_t dst;
    uint64_t src;
    size_t bytes;
    int layer = -1;   // >= 0: a pooled-tower layer's slice, with `dst` relative to the slot start
};
struct PatchOp {
    bool valid = false;
    size_t dst_sum = 0, dst_inter = 0;
    uint64_t sum0 = 0, sum1 = 0, inter0 = 0, inter1 = 0;
    size_t each_bytes = 0;
};
struct F32ToBf16Op {
    size_t dst = 0;
    uint64_t src = 0;
    size_t count = 0;
};
struct F32SumOp {
    size_t dst = 0;
    uint64_t a = 0, b = 0;
    size_t count = 0;
};
struct Hy4MergeOp {
    bool valid = false;
    size_t dst = 0;
    uint64_t src = 0;
    int e = 0;
};
struct Hy4OutOp {
    bool valid = false;
    size_t dst = 0;
    uint64_t src = 0;
    size_t count = 0;
};

struct Recipe {
    core::FileRange range;
    int fd = -1;
    std::vector<Seg> segs;
    PatchOp patch;
    std::vector<F32ToBf16Op> to_bf16;
    std::vector<F32SumOp> f32_sums;
    Hy4MergeOp hy4_merge;
    Hy4OutOp hy4_out;

    void reset();
    bool open(const Mmproj& m, std::string& e);
    // Validate a tensor and either copy it into the pinned host image or record its file span.
    bool add_raw(const Mmproj& m, uint8_t* image, bool streaming, size_t dst, const std::string& n, uint32_t type, int64_t count,
                 size_t esize, std::string& er, int layer = -1);
    bool add_f32_bf16(const Mmproj& m, uint8_t* image, bool streaming, size_t dst, const std::string& n, int64_t count,
                      std::string& er);
    bool add_f32_sum(const Mmproj& m, uint8_t* image, bool streaming, size_t dst, const std::string& a, const std::string& b,
                     int64_t count, std::string& er);
    // Fill the device weight image from the source file through transient pinned staging.
    bool fill(uint8_t* arena, size_t dev_weights, int E, cudaStream_t stream, std::string& e) const;
};

// Allocate the encoder weight image in page-locked host memory when `pinned` and the driver allows it, else pageable.
bool alloc_weight_image(bool pinned, bool fail_pinned, size_t wbytes, uint8_t*& image, bool& image_pinned, int& image_device,
                        std::string& e);

// Weight-image transforms shared by pinned staging and the streaming fill.
void f32_to_bf16_convert(const float* s, uint16_t* d, size_t n);
void add_f32_vectors(const float* a, const float* b, float* d, size_t n);
void patch_sum_interleave(const float* w0, const float* w1, int E, float* sum, float* inter);
void hy4_merge_rows(const float* s, uint16_t* d, int E, size_t rows);
void hy4_out_convert(const float* s, uint16_t* d, size_t n);

// Transient pinned layer staging for the pooled tower when its weights stream from the file.
struct PoolLayerStaging {
    cudaStream_t stream = nullptr, copy_stream = nullptr;
    uint8_t* buf[2] = {nullptr, nullptr};
    cudaEvent_t host_done[2] = {nullptr, nullptr};
    bool pending[2] = {false, false};
    bool open(size_t layer_bytes, std::string& err);
    bool issue(int layer, int slot, void* dst_slot, const Recipe& recipe, size_t layer_bytes, uint8_t* image, size_t o_layers,
               bool streaming, cudaEvent_t* copied, cudaEvent_t* done, std::string& err);
    ~PoolLayerStaging();
};

}  // namespace basalt::vision::enc_stream
