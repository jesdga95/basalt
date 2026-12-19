// src/vision/encoder_cuda_stream.cpp - see encoder_cuda_stream.hpp.
#include "encoder_cuda_stream.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "hy4_weights.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::vision::enc_stream {

bool alloc_weight_image(bool pinned, bool fail_pinned, size_t wbytes, uint8_t*& image, bool& image_pinned, int& image_device,
                        std::string& e) {
    if (pinned) {
        int img_dev = -1;
        if (cudaGetDevice(&img_dev) == cudaSuccess) image_device = img_dev;
        else { (void) cudaGetLastError(); image_device = -1; }
        const cudaError_t ce = fail_pinned ? cudaErrorMemoryAllocation
                                           : cudaHostAlloc((void**) &image, wbytes, cudaHostAllocDefault);
        if (ce == cudaSuccess) {
            image_pinned = true;
            return true;
        }
        (void) cudaGetLastError();
        image = nullptr;
        image_device = -1;
        basalt::log::warn("basalt vision",
                          "cannot pin %.0f MiB for the image encoder weights (%s), falling back to pageable memory",
                          (double) wbytes / 1048576.0, cudaGetErrorString(ce));
    }
    image = (uint8_t*) std::malloc(wbytes);
    image_pinned = false;
    image_device = -1;
    if (!image) { e = "out of memory"; return false; }
    return true;
}

namespace {
template <class T>
void zero_op(T& op) { op = T{}; }
}  // namespace

void Recipe::reset() {
    segs.clear();
    to_bf16.clear();
    f32_sums.clear();
    zero_op(patch);
    zero_op(hy4_merge);
    zero_op(hy4_out);
    if (fd >= 0) {
        platform::close_fd(fd);
        fd = -1;
    }
    range = {};
}

bool Recipe::open(const Mmproj& m, std::string& e) {
    range = m.range();
    fd = platform::open_fd_utf8(range.path);
    if (fd < 0) {
        e = "cannot open " + range.path;
        range = {};
        return false;
    }
    return true;
}

bool Recipe::add_raw(const Mmproj& m, uint8_t* image, bool streaming, size_t dst, const std::string& n, uint32_t type,
                     int64_t count, size_t esize, std::string& er, int layer) {
    const auto* t = m.need(n, type, count, er);
    if (!t) return false;
    const size_t bytes = (size_t) count * esize;
    if (streaming) segs.push_back(Seg{dst, t->file_offset, bytes, layer});
    else std::memcpy(image + dst, t->data, bytes);
    return true;
}

bool Recipe::add_f32_bf16(const Mmproj& m, uint8_t* image, bool streaming, size_t dst, const std::string& n, int64_t count,
                          std::string& er) {
    const auto* t = m.need(n, 0, count, er);
    if (!t) return false;
    if (streaming) to_bf16.push_back(F32ToBf16Op{dst, t->file_offset, (size_t) count});
    else f32_to_bf16_convert((const float*) t->data, (uint16_t*) (image + dst), (size_t) count);
    return true;
}

bool Recipe::add_f32_sum(const Mmproj& m, uint8_t* image, bool streaming, size_t dst, const std::string& a,
                         const std::string& b, int64_t count, std::string& er) {
    const auto* ta = m.need(a, 0, count, er);
    if (!ta) return false;
    const auto* tb = m.need(b, 0, count, er);
    if (!tb) return false;
    if (streaming) f32_sums.push_back(F32SumOp{dst, ta->file_offset, tb->file_offset, (size_t) count});
    else add_f32_vectors((const float*) ta->data, (const float*) tb->data, (float*) (image + dst), (size_t) count);
    return true;
}

void f32_to_bf16_convert(const float* s, uint16_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = hy4::bf16_of(s[i]);
}
void add_f32_vectors(const float* a, const float* b, float* d, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = a[i] + b[i];
}
void patch_sum_interleave(const float* w0, const float* w1, int E, float* sum, float* inter) {
    for (size_t i = 0; i < (size_t) E * 768; ++i) sum[i] = w0[i] + w1[i];
    // a video group's taps apart: per channel, tap 0's 256 weights then tap 1's
    for (size_t e = 0; e < (size_t) E; ++e)
        for (size_t c = 0; c < 3; ++c) {
            std::memcpy(inter + e * 1536 + c * 512, w0 + e * 768 + c * 256, 256 * sizeof(float));
            std::memcpy(inter + e * 1536 + c * 512 + 256, w1 + e * 768 + c * 256, 256 * sizeof(float));
        }
}
void hy4_merge_rows(const float* s, uint16_t* d, int E, size_t rows) {
    for (size_t o = 0; o < rows; ++o)
        for (size_t c = 0; c < (size_t) E; ++c)
            for (size_t p = 0; p < 4; ++p)
                d[o * 4 * (size_t) E + p * (size_t) E + c] = hy4::bf16_of(s[(o * (size_t) E + c) * 4 + p]);
}
void hy4_out_convert(const float* s, uint16_t* d, size_t n) { f32_to_bf16_convert(s, d, n); }

PoolLayerStaging::~PoolLayerStaging() {
    if (stream) (void) cudaStreamSynchronize(stream);
    if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
    (void) cudaGetLastError();
    for (int i = 0; i < 2; ++i) {
        if (host_done[i]) (void) cudaEventDestroy(host_done[i]);
        if (buf[i]) (void) cudaFreeHost(buf[i]);
    }
}

bool PoolLayerStaging::open(size_t layer_bytes, std::string& err) {
    for (int b = 0; b < 2; ++b) {
        if (cudaHostAlloc((void**) &buf[b], layer_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&host_done[b], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "cannot stage the image encoder's streamed layers in pinned memory";
            return false;
        }
        std::memset(buf[b], 0, layer_bytes);
    }
    return true;
}

bool PoolLayerStaging::issue(int layer, int slot, void* dst_slot, const Recipe& recipe, size_t layer_bytes, uint8_t* image,
                             size_t o_layers, bool streaming, cudaEvent_t* copied, cudaEvent_t* done, std::string& err) {
    auto cu = [&](cudaError_t r, const char* what) {
        if (r == cudaSuccess) return true;
        (void) cudaGetLastError();
        err = std::string(what) + ": " + cudaGetErrorString(r);
        return false;
    };
    if (streaming) {
        // Wait for the previous copy out of this host buffer before overwriting it. Copies precede their layers'
        // work on the encoder stream, so this normally completes long before the slot is needed again.
        if (pending[slot]) {
            if (!cu(cudaEventSynchronize(host_done[slot]), "cudaEventSynchronize")) return false;
            pending[slot] = false;
        }
        for (const Seg& seg : recipe.segs) {
            if (seg.layer != layer) continue;
            if (!platform::pread_all(recipe.fd, buf[slot] + seg.dst, seg.bytes, seg.src)) {
                err = "cannot read the image encoder weights at offset " + std::to_string(seg.src) + " from " + recipe.range.path;
                return false;
            }
        }
    }
    if (!cu(cudaStreamWaitEvent(copy_stream, done[slot], 0), "cudaStreamWaitEvent")) return false;
    if (streaming) {
        if (!cu(cudaMemcpyAsync(dst_slot, buf[slot], layer_bytes, cudaMemcpyHostToDevice, copy_stream), "cudaMemcpyAsync"))
            return false;
        if (!cu(cudaEventRecord(host_done[slot], copy_stream), "cudaEventRecord")) return false;
        pending[slot] = true;
    } else if (!cu(cudaMemcpyAsync(dst_slot, image + o_layers + (size_t) layer * layer_bytes, layer_bytes,
                                   cudaMemcpyHostToDevice, copy_stream), "cudaMemcpyAsync"))
        return false;
    return cu(cudaEventRecord(copied[slot], copy_stream), "cudaEventRecord");
}

bool Recipe::fill(uint8_t* arena, size_t dev_weights, int E, cudaStream_t stream, std::string& e) const {
    if (fd < 0 || !arena) {
        e = "the encoder weights are not staged";
        return false;
    }
    constexpr size_t kChunk = 16ull << 20;
    struct Staging {
        cudaStream_t stream;
        uint8_t* buf[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        ~Staging() {
            if (stream) {
                (void) cudaStreamSynchronize(stream);
                (void) cudaGetLastError();
            }
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) (void) cudaEventDestroy(ev[i]);
                if (buf[i]) (void) cudaFreeHost(buf[i]);
            }
        }
    } st{stream};
    auto cu = [&](cudaError_t r, const char* what) -> bool {
        if (r == cudaSuccess) return true;
        e = std::string(what) + ": " + cudaGetErrorString(r);
        return false;
    };
    for (int b = 0; b < 2; ++b)
        if (!cu(cudaHostAlloc((void**) &st.buf[b], kChunk, cudaHostAllocDefault), "cudaHostAlloc")) return false;
    for (int b = 0; b < 2; ++b)
        if (!cu(cudaEventCreateWithFlags(&st.ev[b], cudaEventDisableTiming), "cudaEventCreateWithFlags")) return false;
    if (!cu(cudaMemsetAsync(arena, 0, dev_weights, stream), "cudaMemsetAsync")) return false;
    auto read_failed = [&](uint64_t off) {
        e = "cannot read the encoder weights at offset " + std::to_string(off) + " from " + range.path;
        return false;
    };
    auto read_host = [&](uint64_t off, void* dst, size_t bytes) -> bool {
        if (!platform::pread_all(fd, dst, bytes, off)) return read_failed(off);
        return true;
    };
    // A transform's host staging is a std::vector (pageable): wait for its copy before the vector goes away.
    auto upload = [&](size_t dst, const void* src, size_t bytes) -> bool {
        if (!cu(cudaMemcpyAsync(arena + dst, src, bytes, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync")) return false;
        return cu(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    };
    // The pooled tower's layer slices are streamed during its encode, not here.
    bool pending[2] = {false, false};
    int b = 0;
    for (const Seg& seg : segs) {
        if (seg.layer >= 0) continue;
        for (size_t off = 0; off < seg.bytes; off += kChunk) {
            const size_t n = std::min(kChunk, seg.bytes - off);
            if (pending[b]) {
                if (!cu(cudaEventSynchronize(st.ev[b]), "cudaEventSynchronize")) return false;
                pending[b] = false;
            }
            if (!platform::pread_all(fd, st.buf[b], n, seg.src + off)) return read_failed(seg.src + off);
            if (!cu(cudaMemcpyAsync(arena + seg.dst + off, st.buf[b], n, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync"))
                return false;
            if (!cu(cudaEventRecord(st.ev[b], stream), "cudaEventRecord")) return false;
            pending[b] = true;
            b ^= 1;
        }
    }
    if (patch.valid) {
        const size_t each = patch.each_bytes;
        if (each == 0 || each != (size_t) E * 768 * sizeof(float)) {
            e = "invalid patch-embedding transform size";
            return false;
        }
        const size_t nfloat = each / sizeof(float);
        std::vector<float> w0(nfloat), w1(nfloat), sumv(nfloat), interv(nfloat * 2);
        if (!read_host(patch.sum0, w0.data(), each) || !read_host(patch.sum1, w1.data(), each)) return false;
        for (size_t i = 0; i < nfloat; ++i) sumv[i] = w0[i] + w1[i];
        if (patch.inter0 != patch.sum0 && !read_host(patch.inter0, w0.data(), each)) return false;
        if (patch.inter1 != patch.sum1 && !read_host(patch.inter1, w1.data(), each)) return false;
        // a video group's taps apart: per channel, tap 0's 256 weights then tap 1's
        for (size_t e_i = 0; e_i < (size_t) E; ++e_i)
            for (size_t c = 0; c < 3; ++c) {
                std::memcpy(interv.data() + e_i * 1536 + c * 512, w0.data() + e_i * 768 + c * 256, 256 * sizeof(float));
                std::memcpy(interv.data() + e_i * 1536 + c * 512 + 256, w1.data() + e_i * 768 + c * 256, 256 * sizeof(float));
            }
        if (!upload(patch.dst_sum, sumv.data(), each) || !upload(patch.dst_inter, interv.data(), each * 2)) return false;
    }
    for (const F32ToBf16Op& op : to_bf16) {
        if (op.count == 0 || op.count > SIZE_MAX / sizeof(float)) {
            e = "invalid bf16 transform size";
            return false;
        }
        std::vector<float> src(op.count);
        std::vector<uint16_t> dst(op.count);
        if (!read_host(op.src, src.data(), op.count * sizeof(float))) return false;
        f32_to_bf16_convert(src.data(), dst.data(), op.count);
        if (!upload(op.dst, dst.data(), op.count * sizeof(uint16_t))) return false;
    }
    for (const F32SumOp& op : f32_sums) {
        if (op.count == 0 || op.count > SIZE_MAX / sizeof(float)) {
            e = "invalid f32 sum transform size";
            return false;
        }
        std::vector<float> a(op.count), bv(op.count), sumv(op.count);
        if (!read_host(op.a, a.data(), op.count * sizeof(float)) || !read_host(op.b, bv.data(), op.count * sizeof(float))) return false;
        add_f32_vectors(a.data(), bv.data(), sumv.data(), op.count);
        if (!upload(op.dst, sumv.data(), op.count * sizeof(float))) return false;
    }
    if (hy4_merge.valid) {
        const int Er = hy4_merge.e;
        if (Er <= 0) {
            e = "invalid merge transform size";
            return false;
        }
        const size_t rows = (size_t) 4 * Er;
        const size_t row_in = (size_t) Er * 16;     // bytes of one output row's F32 source: E * 4 floats
        const size_t row_out = (size_t) 4 * Er * 2;  // bytes of one output row: 4E bf16 values
        size_t block = kChunk / std::max<size_t>(row_in, 1);
        if (block == 0) block = 1;
        if (block > rows) block = rows;
        for (size_t o0 = 0; o0 < rows; o0 += block) {
            const size_t n = std::min(block, rows - o0);
            std::vector<float> src(n * (size_t) Er * 4);
            std::vector<uint16_t> dst(n * (size_t) 4 * Er);
            if (!read_host(hy4_merge.src + (uint64_t) o0 * row_in, src.data(), src.size() * sizeof(float))) return false;
            hy4_merge_rows(src.data(), dst.data(), Er, n);
            if (!upload(hy4_merge.dst + o0 * row_out, dst.data(), n * row_out)) return false;
        }
    }
    if (hy4_out.valid) {
        constexpr size_t kOutElems = 4ull << 20;
        for (size_t done = 0; done < hy4_out.count;) {
            const size_t n = std::min(kOutElems, hy4_out.count - done);
            std::vector<float> src(n);
            std::vector<uint16_t> dst(n);
            if (!read_host(hy4_out.src + done * sizeof(float), src.data(), n * sizeof(float))) return false;
            hy4_out_convert(src.data(), dst.data(), n);
            if (!upload(hy4_out.dst + done * sizeof(uint16_t), dst.data(), n * sizeof(uint16_t))) return false;
            done += n;
        }
    }
    if (!cu(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) return false;
    if (!cu(cudaGetLastError(), "cudaGetLastError")) return false;
    return true;
}

}  // namespace basalt::vision::enc_stream
