// Muse-Glimmer 1.5 sm_75 vision sidecar: reads the model pack's v.* tensors directly (BF16 / MXFP8 / NVFP4 as the
// release stores them), keeps the tower's matrices as Q8_0 on the card (dequantizing one into F16 per GEMM), and can
// also read a clip mmproj GGUF or a pack's vision/mmproj section.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "pack.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
inline void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cublas " + std::to_string((int) s));
}

// ------------------------------------------------------------------ mmap + Basalt/GGUF parser
struct MemMap {
    void* base = nullptr;
    size_t size = 0;
    int fd = -1;
    explicit MemMap(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st;
        fstat(fd, &st);
        size = (size_t) st.st_size;
        base = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; ::close(fd); throw std::runtime_error("mmap failed: " + path); }
    }
    ~MemMap() {
        if (base) ::munmap(base, size);
        if (fd >= 0) ::close(fd);
    }
};

struct MmTensor {
    std::string name;
    uint32_t type = 0;   // 0=F32, 1=F16, 8=Q8_0, 30=BF16, 45=NVFP4_PLANES, 46=MXFP8
    int64_t ne[4] = {1, 1, 1, 1};
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    float scale = 1.0f;  // an NVFP4 matrix's weight_scale_2
};

// A Q8_0 matrix on the card: ggml blocks of 34 bytes (one fp16 scale, 32 int8), one row-major [rows][cols] matrix.
struct Q8Weight {
    const uint8_t* data = nullptr;
    int rows = 0, cols = 0;
};

bool find_pack_section(const uint8_t* base, size_t size, const char* want, const uint8_t*& out_ptr, size_t& out_size) {
    if (size < 64 || std::memcmp(base, "BASALTMF", 8) != 0) return false;
    uint32_t n_sec = 0;
    std::memcpy(&n_sec, base + 12, 4);
    if ((size_t) n_sec > (size - 64) / 128) throw std::runtime_error("pack section table is truncated");
    for (uint32_t i = 0; i < n_sec; ++i) {
        const uint8_t* ent = base + 64 + (size_t) i * 128;
        char name[65] = {};
        std::memcpy(name, ent, 64);
        if (std::strcmp(name, want) == 0) {
            uint64_t off = 0, bytes = 0;
            std::memcpy(&off, ent + 64, 8);
            std::memcpy(&bytes, ent + 72, 8);
            if (off + bytes > size) throw std::runtime_error(std::string("truncated ") + want + " section");
            out_ptr = base + off;
            out_size = (size_t) bytes;
            return true;
        }
    }
    return false;
}

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    void need(size_t n) { if ((size_t) (end - p) < n) throw std::runtime_error("truncated GGUF"); }
    template <typename T> T get() { need(sizeof(T)); T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    std::string str() { uint64_t n = get<uint64_t>(); need((size_t) n); std::string s((const char*) p, (size_t) n); p += n; return s; }
    void skip(uint64_t n) { need((size_t) n); p += n; }
};

void skip_gguf_val(Cursor& c, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: c.skip(1); break;
        case 2: case 3: c.skip(2); break;
        case 4: case 5: case 6: c.skip(4); break;
        case 8: { uint64_t n = c.get<uint64_t>(); c.skip(n); break; }
        case 9: {
            uint32_t et = c.get<uint32_t>(); uint64_t n = c.get<uint64_t>();
            for (uint64_t i = 0; i < n; ++i) skip_gguf_val(c, et);
            break;
        }
        case 10: case 11: case 12: c.skip(8); break;
        default: throw std::runtime_error("bad GGUF kv type");
    }
}

std::map<std::string, MmTensor> parse_mmproj(const uint8_t* base, size_t size) {
    Cursor c{base, base + size};
    if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("mmproj is not GGUF");
    if (c.get<uint32_t>() != 3) throw std::runtime_error("mmproj must be GGUF v3");
    uint64_t nt = c.get<uint64_t>(), nkv = c.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = c.str();
        uint32_t vt = c.get<uint32_t>();
        if (k == "general.alignment" && (vt == 4 || vt == 5)) align = (uint64_t) c.get<uint32_t>();
        else skip_gguf_val(c, vt);
    }
    struct RawT { MmTensor t; uint64_t off; };
    std::vector<RawT> raw((size_t) nt);
    for (uint64_t i = 0; i < nt; ++i) {
        raw[i].t.name = c.str();
        uint32_t nd = c.get<uint32_t>();
        for (uint32_t d = 0; d < nd; ++d) raw[i].t.ne[d] = (int64_t) c.get<uint64_t>();
        raw[i].t.type = c.get<uint32_t>();
        raw[i].off = c.get<uint64_t>();
    }
    uint64_t pos = (uint64_t) (c.p - base);
    uint64_t data0 = (pos + align - 1) / align * align;
    std::map<std::string, MmTensor> out;
    for (auto& r : raw) {
        uint64_t nel = (uint64_t) r.t.ne[0] * r.t.ne[1] * r.t.ne[2] * r.t.ne[3];
        if (r.t.type == 8) r.t.nbytes = (size_t) (nel / 32) * 34;
        else r.t.nbytes = (size_t) nel * ((r.t.type == 0) ? 4 : 2);
        r.t.data = base + data0 + r.off;
        out[r.t.name] = r.t;
    }
    return out;
}

// ------------------------------------------------------------------ Pack tensors decoded while loading
// The release stores the vision tower's matrices as MXFP8 blocks (4 UE8M0 scale bytes then 128 E4M3 codes per 128
// values) and NVFP4 planes (code nibbles, then UE4M3 scales in 128-row x 4-group tiles), on the card as fp16.
__device__ __forceinline__ float e4m3_val(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return __int_as_float(0x7fc00000);   // NaN code, never in weights
    float v;
    if (e == 0) v = (float) m * 0.001953125f;                   // 2^-6 * m / 8
    else v = __uint_as_float(((uint32_t) (e + 120) << 23) | ((uint32_t) m << 20));
    return (b & 128) ? -v : v;
}
__device__ __forceinline__ float ue4m3_val(uint8_t b) {
    b &= 0x7F;
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 0) return (float) m * 0.001953125f;
    return __uint_as_float(((uint32_t) (e + 120) << 23) | ((uint32_t) m << 20));
}
__device__ __forceinline__ float e2m1_val(int nib) {
    const int e = (nib >> 1) & 3, m = nib & 1;
    const float v = e == 0 ? (m ? 0.5f : 0.0f) : (float) ((2 + m) << (e - 1)) * 0.5f;
    return (nib & 8) ? -v : v;
}

__global__ void k_mxfp8_to_f16(const uint8_t* __restrict__ src, int rows, int K, __half* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int groups = K >> 5;
    const uint8_t* srow = src + (size_t) r * (K >> 7) * 132;
    __half* drow = dst + (size_t) r * K;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        const uint8_t* blk = srow + (size_t) (g >> 2) * 132;
        const float scale = exp2f((float) blk[g & 3] - 127.0f);
        const uint8_t* codes = blk + 4 + (g & 3) * 32;
        const int c0 = g << 5;
#pragma unroll
        for (int j = 0; j < 32; ++j) drow[c0 + j] = __float2half(e4m3_val(codes[j]) * scale);
    }
}

__global__ void k_nvfp4_to_f16(const uint8_t* __restrict__ planes, int rows, int K, float S, __half* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int groups = K >> 4;
    const int nb64 = K >> 6;
    const uint8_t* crow = planes + (size_t) r * (K >> 1);
    const uint8_t* scales = planes + (size_t) rows * (K >> 1);
    __half* drow = dst + (size_t) r * K;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        const size_t si = ((size_t) (r >> 7) * nb64 + (g >> 2)) * 512 + (r & 31) * 16 +
                          ((r & 127) >> 5) * 4 + (g & 3);
        const float scale = ue4m3_val(scales[si]) * S;
        const uint8_t* cb = crow + (size_t) g * 8;
        const int c0 = g << 4;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = cb[j];
            drow[c0 + 2 * j] = __float2half(e2m1_val(b & 15) * scale);
            drow[c0 + 2 * j + 1] = __float2half(e2m1_val(b >> 4) * scale);
        }
    }
}

// Q8_0 weights: keep the matrices at 1.0625 bytes per value on the card and expand one matrix at a time into the F16
// scratch the tensor-core GEMMs read.
__global__ void k_quantize_f16_to_q8_0(const __half* __restrict__ src, uint8_t* __restrict__ dst, int nblocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (size_t) nblocks) return;
    const __half* x = src + b * 32;
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(__half2float(x[j])));
    const float d = amax / 127.0f;
    uint8_t* blk = dst + b * 34;
    const __half h = __float2half(d);
    uint16_t d16;
    std::memcpy(&d16, &h, 2);
    std::memcpy(blk, &d16, 2);
    int8_t* qs = (int8_t*) (blk + 2);
    const float inv = amax == 0.f ? 0.f : 1.0f / d;
    for (int j = 0; j < 32; ++j) {
        int q = (int) lrintf(__half2float(x[j]) * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        qs[j] = (int8_t) q;
    }
}

__global__ void k_dequant_q8_0_to_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, int nblocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (size_t) nblocks) return;
    const uint8_t* blk = src + b * 34;
    uint16_t d16;
    std::memcpy(&d16, blk, 2);
    const __half dh = *reinterpret_cast<const __half*>(&d16);
    const float d = __half2float(dh);
    const int8_t* qs = (const int8_t*) (blk + 2);
    __half* out = dst + b * 32;
    for (int j = 0; j < 32; ++j) out[j] = __float2half(d * (float) qs[j]);
}

// The sidecar's names and shapes over the pack's v.* tensors; patch_embd is split into its two 588-wide halves.
std::map<std::string, MmTensor> pack_tensors(gl::Pack& pack, std::vector<std::vector<uint8_t>>& owned) {
    std::map<std::string, MmTensor> out;
    auto add = [&](const std::string& name, uint32_t type, int64_t ne0, int64_t ne1, const uint8_t* data,
                   size_t nbytes, float scale = 1.0f) {
        MmTensor t;
        t.name = name;
        t.type = type;
        t.ne[0] = ne0;
        t.ne[1] = ne1;
        t.data = data;
        t.nbytes = nbytes;
        t.scale = scale;
        out[name] = std::move(t);
    };
    auto add_same = [&](const std::string& src, const std::string& dst) {
        const gl::Tensor& t = pack.t(src);
        add(dst, t.type, t.ne[0], t.ne[1], t.data, t.nbytes);
    };

    const gl::Tensor& pt = pack.t("v.patch_embd");
    if (pt.type != 30 || pt.ne[0] != 1176 || pt.ne[1] != 1536)
        throw std::runtime_error("v.patch_embd: unexpected type or shape");
    owned.resize(2);
    owned[0].resize((size_t) 1536 * 588 * 2);
    owned[1].resize((size_t) 1536 * 588 * 2);
    const uint16_t* psrc = (const uint16_t*) pt.data;
    uint16_t* pdst0 = (uint16_t*) owned[0].data();
    uint16_t* pdst1 = (uint16_t*) owned[1].data();
    for (int r = 0; r < 1536; ++r) {
        for (int c = 0; c < 1176; ++c) {
            const uint32_t u = (uint32_t) psrc[(size_t) r * 1176 + c] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            const uint16_t h = __half_as_ushort(__float2half(f));
            if (c < 588) pdst0[(size_t) r * 588 + c] = h;
            else pdst1[(size_t) r * 588 + (c - 588)] = h;
        }
    }
    add("v.patch_embd.weight", 1, 588, 1536, owned[0].data(), owned[0].size());
    add("v.patch_embd.weight.1", 1, 588, 1536, owned[1].data(), owned[1].size());

    add_same("v.position_embd", "v.position_embd.weight");
    add_same("v.ln_pre.weight", "v.pre_ln.weight");
    add_same("v.ln_pre.bias", "v.pre_ln.bias");
    add_same("v.ln_post.weight", "v.post_ln.weight");
    add_same("v.ln_post.bias", "v.post_ln.bias");
    add_same("v.adapter_fc1", "mm.0.weight");
    add_same("v.adapter_fc2", "mm.1.weight");
    add_same("v.projection", "mm.2.weight");

    const int n_layers = (int) pack.get_i("museglimmer.vision.block_count", 50);
    static const char* qkv_names[3] = {"attn_q", "attn_k", "attn_v"};
    for (int l = 0; l < n_layers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        const gl::Tensor& qkv = pack.t(b + "attn_qkv.weight");
        if (qkv.type != 46 || qkv.ne[0] != 1536 || qkv.ne[1] % 3)
            throw std::runtime_error(b + "attn_qkv.weight: unexpected type or shape");
        const int64_t third = qkv.ne[1] / 3;
        const size_t row_bytes = (size_t) (qkv.nbytes / (size_t) qkv.ne[1]);
        for (int i = 0; i < 3; ++i)
            add(b + qkv_names[i] + ".weight", qkv.type, qkv.ne[0], third,
                qkv.data + (size_t) i * (size_t) third * row_bytes, (size_t) third * row_bytes);
        const gl::Tensor& bq = pack.t(b + "attn_qkv.bias");
        if (bq.type != 30 || bq.ne[0] != 3 * 1536)
            throw std::runtime_error(b + "attn_qkv.bias: unexpected type or shape");
        for (int i = 0; i < 3; ++i)
            add(b + qkv_names[i] + ".bias", bq.type, 1536, 1,
                bq.data + (size_t) i * 1536 * 2, (size_t) 1536 * 2);

        add_same(b + "attn_out.weight", b + "attn_out.weight");
        add_same(b + "attn_out.bias", b + "attn_out.bias");

        const gl::Tensor& up = pack.t(b + "ffn_up.weight");
        const gl::Tensor& ups = pack.t(b + "ffn_up.scale");
        if (up.type != 45 || ups.type != 0 || ups.nbytes < 4)
            throw std::runtime_error(b + "ffn_up.weight: expected NVFP4_PLANES and a scalar scale");
        float S;
        std::memcpy(&S, ups.data, 4);
        add(b + "ffn_up.weight", up.type, up.ne[0], up.ne[1], up.data, up.nbytes, S);
        add_same(b + "ffn_up.bias", b + "ffn_up.bias");
        add_same(b + "ffn_down.weight", b + "ffn_down.weight");
        add_same(b + "ffn_down.bias", b + "ffn_down.bias");
        add_same(b + "ln1.weight", b + "ln1.weight");
        add_same(b + "ln1.bias", b + "ln1.bias");
        add_same(b + "ln2.weight", b + "ln2.weight");
        add_same(b + "ln2.bias", b + "ln2.bias");
    }
    return out;
}

// ------------------------------------------------------------------ Preprocessing (Muse-Glimmer smart_resize + Lanczos3)
struct Rgb { int w = 0, h = 0; std::vector<uint8_t> px; };

uint64_t tuple_hash(int64_t a, int64_t b) {
    const uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P5 = 2870177450012600261ull;
    uint64_t acc = P5;
    for (uint64_t lane : {(uint64_t) a, (uint64_t) b}) {
        acc += lane * P2; acc = (acc << 31) | (acc >> 33); acc *= P1;
    }
    acc += 2ull ^ (P5 ^ 3527539ull);
    return acc == ~0ull ? 1546275796ull : acc;
}

struct Cand { int h = 0, w = 0; };
std::vector<Cand> python_set(const std::vector<Cand>& items) {
    Cand slot[8]; bool used[8] = {};
    for (const Cand& c : items) {
        uint64_t hash = tuple_hash(c.h, c.w), perturb = hash, i = hash & 7;
        while (true) {
            if (!used[i]) { used[i] = true; slot[i] = c; break; }
            if (slot[i].h == c.h && slot[i].w == c.w) break;
            perturb >>= 5; i = (i * 5 + 1 + perturb) & 7;
        }
    }
    std::vector<Cand> out;
    for (int i = 0; i < 8; ++i) if (used[i]) out.push_back(slot[i]);
    return out;
}

void smart_resize(int h, int w, int& out_h, int& out_w) {
    constexpr int cell = 28, max_tok = 4096;
    double ih = (double) h / cell, iw = (double) w / cell;
    double ratio = ih > 0 ? iw / ih : 1.0;
    if (ih * iw > max_tok) {
        ih = std::sqrt((double) max_tok / ratio);
        iw = ih * ratio;
    }
    int fh = std::max(1, (int) std::floor(ih)), ch = std::max(1, (int) std::ceil(ih));
    int fw = std::max(1, (int) std::floor(iw)), cw = std::max(1, (int) std::ceil(iw));
    auto cands = python_set({{fh, fw}, {fh, cw}, {ch, fw}, {ch, cw}});
    Cand best = cands[0];
    double best_d = 1e30;
    bool found = false;
    for (const Cand& c : cands) {
        if ((int64_t) c.h * c.w > max_tok) continue;
        double d = std::abs((double) c.w / (double) c.h - ratio);
        if (!found || d < best_d) { best_d = d; best = c; found = true; }
    }
    if (!found) best = {fh, fw};
    out_h = best.h * cell;
    out_w = best.w * cell;
}

double sinc(double x) {
    if (x == 0.0) return 1.0;
    x *= 3.14159265358979323846;
    return std::sin(x) / x;
}
double lanczos(double x) { return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; }

struct Axis { std::vector<int> start, size; std::vector<int32_t> w; int taps = 0; unsigned prec = 0; };
Axis make_axis(int in, int out) {
    Axis a;
    double scale = (double) in / (double) out, support = scale >= 1.0 ? 3.0 * scale : 3.0;
    double inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    a.taps = (int) std::ceil(support) * 2 + 1;
    std::vector<double> wd((size_t) out * a.taps, 0.0);
    a.start.resize(out); a.size.resize(out);
    double wmax = 0.0;
    for (int i = 0; i < out; ++i) {
        double c = scale * (i + 0.5);
        int xmin = std::max((int) (c - support + 0.5), 0), xmax = std::min((int) (c + support + 0.5), in);
        int n = std::min(xmax - xmin, a.taps);
        double tot = 0.0; double* w = &wd[(size_t) i * a.taps];
        for (int j = 0; j < n; ++j) { w[j] = lanczos((j + xmin - c + 0.5) * inv); tot += w[j]; }
        for (int j = 0; j < n; ++j) { if (tot != 0.0) w[j] /= tot; wmax = std::max(wmax, w[j]); }
        a.start[i] = xmin; a.size[i] = n;
    }
    for (a.prec = 0; a.prec < 22; ++a.prec)
        if ((int) (0.5 + wmax * (double) (1 << (a.prec + 1))) >= (1 << 15)) break;
    a.w.resize(wd.size());
    double one = (double) (1u << a.prec);
    for (size_t i = 0; i < wd.size(); ++i) a.w[i] = (int32_t) (wd[i] < 0 ? -0.5 + wd[i] * one : 0.5 + wd[i] * one);
    return a;
}

Rgb resize_lanczos(const Rgb& src, int oh, int ow) {
    Rgb cur = src;
    if (ow != cur.w) {
        Axis ax = make_axis(cur.w, ow);
        Rgb t; t.w = ow; t.h = cur.h; t.px.resize((size_t) ow * cur.h * 3);
        for (int y = 0; y < cur.h; ++y)
            for (int x = 0; x < ow; ++x)
                for (int c = 0; c < 3; ++c) {
                    int64_t s = (int64_t) 1 << (ax.prec - 1);
                    const int32_t* w = &ax.w[(size_t) x * ax.taps];
                    for (int k = 0; k < ax.size[x]; ++k) s += (int64_t) cur.px[((size_t) y * cur.w + ax.start[x] + k) * 3 + c] * w[k];
                    s >>= ax.prec;
                    t.px[((size_t) y * ow + x) * 3 + c] = (uint8_t) std::clamp<int64_t>(s, 0, 255);
                }
        cur = std::move(t);
    }
    if (oh != cur.h) {
        Axis ax = make_axis(cur.h, oh);
        Rgb t; t.w = cur.w; t.h = oh; t.px.resize((size_t) cur.w * oh * 3);
        for (int y = 0; y < oh; ++y) {
            const int32_t* w = &ax.w[(size_t) y * ax.taps];
            for (int x = 0; x < cur.w; ++x)
                for (int c = 0; c < 3; ++c) {
                    int64_t s = (int64_t) 1 << (ax.prec - 1);
                    for (int k = 0; k < ax.size[y]; ++k) s += (int64_t) cur.px[((size_t) (ax.start[y] + k) * cur.w + x) * 3 + c] * w[k];
                    s >>= ax.prec;
                    t.px[((size_t) y * cur.w + x) * 3 + c] = (uint8_t) std::clamp<int64_t>(s, 0, 255);
                }
        }
        cur = std::move(t);
    }
    return cur;
}

Rgb load_rgb_white(const std::string& path) {
    int w = 0, h = 0, ch = 0;
    uint8_t* p = stbi_load(path.c_str(), &w, &h, &ch, 4);
    if (!p) throw std::runtime_error("cannot decode image " + path);
    Rgb out; out.w = w; out.h = h; out.px.resize((size_t) w * h * 3);
    for (int i = 0; i < w * h; ++i) {
        uint8_t r = p[i * 4 + 0], g = p[i * 4 + 1], b = p[i * 4 + 2], a = p[i * 4 + 3];
        out.px[i * 3 + 0] = (uint8_t) ((r * a + 255 * (255 - a) + 127) / 255);
        out.px[i * 3 + 1] = (uint8_t) ((g * a + 255 * (255 - a) + 127) / 255);
        out.px[i * 3 + 2] = (uint8_t) ((b * a + 255 * (255 - a) + 127) / 255);
    }
    stbi_image_free(p);
    return out;
}

// ------------------------------------------------------------------ CUDA kernels
constexpr int kW = 1536, kFF = 8960, kH = 16, kHD = 96, kGrid = 32, kOutW = 6656;
constexpr float kEps = 1e-5f, kTheta = 10000.0f;

__device__ __forceinline__ float block_sum(float v, float* sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = -INFINITY;
    for (int i = 0; i < nw; ++i) s = fmaxf(s, sh[i]);
    return s;
}

__device__ __forceinline__ void taps(int i, int size, int side, int t[2], float w[2]) {
    const float src = ((float) i + 0.5f) * (float) side / (float) size - 0.5f;
    const float fl = floorf(src);
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) fl + o;
        const float d = fabsf(src - fl - (float) o);
        w[o] = fmaxf(1.0f - d, 0.0f) * (raw >= 0 && raw <= side - 1 ? 1.0f : 0.0f);
        t[o] = min(max(raw, 0), side - 1);
    }
}

__global__ void k_embed_pos_ln(const float* e, const float* pos_tab, const float* w, const float* b,
                               float* out, int gh, int gw) {
    __shared__ float sh[8];
    const int r = blockIdx.x;
    int ta[2], tb[2]; float wa[2], wb[2];
    taps(r / gh, gw, kGrid, ta, wa);
    taps(r % gh, gh, kGrid, tb, wb);
    float* dst = out + (size_t) r * kW;
    float s = 0.f;
    for (int c = threadIdx.x; c < kW; c += blockDim.x) {
        float p = 0.f;
        for (int u = 0; u < 2; ++u)
            for (int v = 0; v < 2; ++v) p += pos_tab[((size_t) ta[u] * kGrid + tb[v]) * kW + c] * (wa[u] * wb[v]);
        const float val = e[(size_t) r * kW + c] + p;
        dst[c] = val;
        s += val;
    }
    const float mean = block_sum(s, sh) / (float) kW;
    float q = 0.f;
    for (int c = threadIdx.x; c < kW; c += blockDim.x) { const float d = dst[c] - mean; q += d * d; }
    const float inv = rsqrtf(block_sum(q, sh) / (float) kW + kEps);
    for (int c = threadIdx.x; c < kW; c += blockDim.x) dst[c] = (dst[c] - mean) * inv * w[c] + b[c];
}

__global__ void k_layernorm_f16(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                __half* __restrict__ out, int width) {
    __shared__ float sh[8];
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * width;
    float s = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) s += xr[c];
    const float mean = block_sum(s, sh) / (float) width;
    float q = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) { const float d = xr[c] - mean; q += d * d; }
    const float inv = rsqrtf(block_sum(q, sh) / (float) width + kEps);
    __half* yr = out + (size_t) r * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) yr[c] = __float2half((xr[c] - mean) * inv * w[c] + b[c]);
}

__global__ void k_layernorm_f32(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                float* __restrict__ out, int width) {
    __shared__ float sh[8];
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * width;
    float s = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) s += xr[c];
    const float mean = block_sum(s, sh) / (float) width;
    float q = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) { const float d = xr[c] - mean; q += d * d; }
    const float inv = rsqrtf(block_sum(q, sh) / (float) width + kEps);
    float* yr = out + (size_t) r * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
}

__global__ void k_add_bias_rope(float* q, float* k, float* v, const float* bq, const float* bk, const float* bv,
                                  const float* inv_freq, int gw, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int prow = i / gw, pcol = i % gw;
    float* qr = q + (size_t) i * kW;
    float* kr = k + (size_t) i * kW;
    float* vr = v + (size_t) i * kW;
    for (int c = threadIdx.x; c < kW; c += blockDim.x) vr[c] += bv[c];
    for (int j = threadIdx.x; j < kH * 48; j += blockDim.x) {
        const int h = j / 48, p = j % 48, off = h * kHD;
        const float ang = (float) (p < 24 ? pcol + 1 : prow + 1) * inv_freq[p % 24];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        {
            const float a = qr[off + p] + bq[off + p], b = qr[off + p + 48] + bq[off + p + 48];
            qr[off + p] = a * cs - b * sn;
            qr[off + p + 48] = b * cs + a * sn;
        }
        {
            const float a = kr[off + p] + bk[off + p], b = kr[off + p + 48] + bk[off + p + 48];
            kr[off + p] = a * cs - b * sn;
            kr[off + p + 48] = b * cs + a * sn;
        }
    }
}

// Reorder [n, kH, kHD] -> [kH, n_win, win_sz, kHD] or compute attention directly over window/full lists.
// Actually simplest & fastest on sm_75: permute [n, kH, kHD] -> [kH, n, kHD], then for each window run batched/per-window gemm + softmax!
__global__ void k_reorder_to_heads(const float* src, __half* dst, const int32_t* order, int n) {
    const int i = blockIdx.x;   // position in window order
    const int r = order ? order[i] : i;
    const float* sr = src + (size_t) r * kW;
    for (int c = threadIdx.x; c < kW; c += blockDim.x) {
        const int h = c / kHD, d = c % kHD;
        dst[((size_t) h * n + i) * kHD + d] = __float2half(sr[c]);
    }
}
__global__ void k_reorder_from_heads(const float* src, __half* dst, const int32_t* order, int n) {
    const int i = blockIdx.x;
    const int r = order ? order[i] : i;
    __half* dr = dst + (size_t) r * kW;
    for (int c = threadIdx.x; c < kW; c += blockDim.x) {
        const int h = c / kHD, d = c % kHD;
        dr[c] = __float2half(src[((size_t) h * n + i) * kHD + d]);
    }
}

__global__ void k_softmax_scale(float* s, __half* sh_out, int rows, int cols, float scale) {
    __shared__ float sh[8];
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* row = s + (size_t) r * cols;
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = row[c] * scale;
        row[c] = v;
        mx = fmaxf(mx, v);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = expf(row[c] - mx);
        row[c] = e;
        sum += e;
    }
    const float inv = 1.0f / block_sum(sum, sh);
    __half* dst = sh_out + (size_t) r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = __float2half(row[c] * inv);
}

__global__ void k_add_bias_res(float* dst, const float* src, const float* bias, int rows, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    dst[i] += src[i] + bias[i % width];
}

__global__ void k_bias_gelu_f16(const float* src, const float* bias, __half* dst, int rows, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const float v = src[i] + bias[i % width];
    const float g = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    dst[i] = __float2half(g);
}

__global__ void k_gelu_f16(const float* src, __half* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = src[i];
    dst[i] = __float2half(0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)));
}

__global__ void k_merge_2x2(const float* x, __half* out, int gh, int gw) {
    // cells = (gh/2)*(gw/2), each merged token has 4*kW = 6144 dims: y[m][c*4 + dy*2 + dx] = x[(2*bi+dy)*gw + (2*bj+dx)][c]
    const int mw = gw / 2, mh = gh / 2;
    const int m = blockIdx.x;
    if (m >= mw * mh) return;
    const int bi = m / mw, bj = m % mw;
    __half* y = out + (size_t) m * (4 * kW);
    for (int i = threadIdx.x; i < 4 * kW; i += blockDim.x) {
        const int c = i / 4, sub = i % 4, dy = sub / 2, dx = sub % 2;
        const int r = (2 * bi + dy) * gw + (2 * bj + dx);
        y[i] = __float2half(x[(size_t) r * kW + c]);
    }
}

__global__ void k_rmsnorm_rows(float* x, int rows, int width, float eps) {
    __shared__ float sh[8];
    const int r = blockIdx.x;
    float* xr = x + (size_t) r * width;
    float ss = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) { const float v = xr[c]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) width + eps);
    for (int c = threadIdx.x; c < width; c += blockDim.x) xr[c] *= inv;
}

// ------------------------------------------------------------------ Encoder state
struct VitLayer {
    Q8Weight wq, wk, wv, wo, wup, wdown;
    float *bq, *bk, *bv, *bo, *bup, *bdown;
    float *ln1w, *ln1b, *ln2w, *ln2b;
    bool full_attn = false;
};

struct MuseVision {
    cublasHandle_t blas = nullptr;
    __half *wpatch = nullptr;
    Q8Weight mm0, mm1, mm2;
    float *pos_tab = nullptr, *pre_w = nullptr, *pre_b = nullptr, *post_w = nullptr, *post_b = nullptr;
    float *inv_freq = nullptr;
    std::vector<VitLayer> layers;
    std::vector<void*> allocs;
    __half* w_scratch = nullptr;      // one Q8_0 matrix expanded to F16 for a tensor-core GEMM
    size_t w_scratch_elems = 0;

    // workspace for up to 16384 patches
    __half *patches_h = nullptr, *act_h = nullptr, *qh = nullptr, *kh = nullptr, *vh = nullptr, *aoh = nullptr;
    __half *ff_h = nullptr, *m_h = nullptr, *m1_h = nullptr, *m2_h = nullptr;
    float *x = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr, *scores = nullptr;
    __half *scores_h = nullptr;
    float *tmp_f = nullptr, *ff_f = nullptr, *m1_f = nullptr, *m2_f = nullptr, *out_f = nullptr;
    int32_t *d_order = nullptr;

    void* dev_alloc(size_t bytes) {
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes), "cudaMalloc");
        allocs.push_back(p);
        return p;
    }
    // Decode a projector matrix (F16 / F32 / BF16 / Q8_0 / MXFP8 / NVFP4 planes) into `dst`, a device F16 buffer.
    void decode_f16_to(const MmTensor& t, __half* dst) {
        const uint64_t nel = (uint64_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        if (t.type == 1) {
            ck(cudaMemcpy(dst, t.data, t.nbytes, cudaMemcpyHostToDevice), "upload f16");
            return;
        }
        if (t.type == 0 || t.type == 30 || t.type == 8) {
            std::vector<__half> h((size_t) nel);
            if (t.type == 0) {
                const float* src = (const float*) t.data;
                for (size_t i = 0; i < (size_t) nel; ++i) h[i] = __float2half(src[i]);
            } else if (t.type == 30) {
                const uint16_t* src = (const uint16_t*) t.data;
                for (size_t i = 0; i < (size_t) nel; ++i) {
                    const uint32_t u = (uint32_t) src[i] << 16;
                    float f;
                    std::memcpy(&f, &u, 4);
                    h[i] = __float2half(f);
                }
            } else {
                const size_t nb = (size_t) nel / 32;
                for (size_t b = 0; b < nb; ++b) {
                    const uint8_t* bp = t.data + b * 34;
                    uint16_t d16;
                    std::memcpy(&d16, bp, 2);
                    const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
                    const int8_t* qs = (const int8_t*) (bp + 2);
                    for (int j = 0; j < 32; ++j) h[b * 32 + j] = __float2half(d * (float) qs[j]);
                }
            }
            ck(cudaMemcpy(dst, h.data(), (size_t) nel * 2, cudaMemcpyHostToDevice), "upload f16");
            return;
        }
        if (t.type == 46) {   // MXFP8: four UE8M0 scales then 128 E4M3 codes per 128 values
            const int rows = (int) t.ne[1], K = (int) t.ne[0];
            if (t.nbytes != (size_t) rows * (K / 128) * 132)
                throw std::runtime_error(t.name + ": unexpected MXFP8 size");
            void* raw = nullptr;
            ck(cudaMalloc(&raw, t.nbytes), "mmproj mxfp8 raw");
            ck(cudaMemcpy(raw, t.data, t.nbytes, cudaMemcpyHostToDevice), "upload mxfp8");
            k_mxfp8_to_f16<<<rows, 128>>>((const uint8_t*) raw, rows, K, dst);
            ck(cudaGetLastError(), "mxfp8 to f16");
            ck(cudaFree(raw), "free mxfp8 raw");
            return;
        }
        if (t.type == 45) {   // NVFP4 planes with the matrix's tensor scale
            const int rows = (int) t.ne[1], K = (int) t.ne[0];
            if (t.nbytes != (size_t) rows * (K / 64) * 36)
                throw std::runtime_error(t.name + ": unexpected NVFP4 planes size");
            void* raw = nullptr;
            ck(cudaMalloc(&raw, t.nbytes), "mmproj nvfp4 raw");
            ck(cudaMemcpy(raw, t.data, t.nbytes, cudaMemcpyHostToDevice), "upload nvfp4");
            k_nvfp4_to_f16<<<rows, 128>>>((const uint8_t*) raw, rows, K, t.scale, dst);
            ck(cudaGetLastError(), "nvfp4 to f16");
            ck(cudaFree(raw), "free nvfp4 raw");
            return;
        }
        throw std::runtime_error(t.name + ": unsupported type " + std::to_string(t.type));
    }

    // A matrix weight kept on the card as Q8_0 (the vision tower's matrices are the bulk of its VRAM).
    Q8Weight up_q8(const MmTensor& t) {
        const int rows = (int) t.ne[1], K = (int) t.ne[0];
        const size_t nel = (size_t) rows * (size_t) K;
        if (nel == 0 || nel % 32) throw std::runtime_error(t.name + ": Q8_0 needs a multiple of 32 values");
        if (nel > w_scratch_elems) throw std::runtime_error(t.name + ": F16 scratch too small");
        decode_f16_to(t, w_scratch);
        const size_t nb = nel / 32;
        void* p = dev_alloc(nb * 34);
        k_quantize_f16_to_q8_0<<<(unsigned)((nb + 255) / 256), 256>>>(w_scratch, (uint8_t*) p, (int) nb);
        ck(cudaGetLastError(), "quantize q8_0");
        Q8Weight w;
        w.data = (const uint8_t*) p;
        w.rows = rows;
        w.cols = K;
        return w;
    }

    float* up_f32(const MmTensor& t) {
        const uint64_t nel = (uint64_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        if (t.type == 0) {
            void* p = dev_alloc(t.nbytes);
            ck(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice), "upload f32");
            return (float*) p;
        }
        if (t.type == 30 || t.type == 1) {
            std::vector<float> h((size_t) nel);
            if (t.type == 30) {
                const uint16_t* src = (const uint16_t*) t.data;
                for (size_t i = 0; i < (size_t) nel; ++i) {
                    const uint32_t u = (uint32_t) src[i] << 16;
                    std::memcpy(&h[i], &u, 4);
                }
            } else {
                const __half* src = (const __half*) t.data;
                for (size_t i = 0; i < (size_t) nel; ++i) h[i] = __half2float(src[i]);
            }
            void* p = dev_alloc((size_t) nel * 4);
            ck(cudaMemcpy(p, h.data(), (size_t) nel * 4, cudaMemcpyHostToDevice), "upload bf16->f32");
            return (float*) p;
        }
        throw std::runtime_error(t.name + ": expected F32/BF16");
    }

    void init(const std::map<std::string, MmTensor>& m) {
        ckb(cublasCreate(&blas), "cublasCreate");
        // The largest matrix is the adapter's projection (6656 x 4096); one such matrix is dequantized at a time into
        // this F16 scratch for the tensor-core GEMMs.
        w_scratch_elems = (size_t) kOutW * 4096;
        w_scratch = (__half*) dev_alloc(w_scratch_elems * 2);
        auto get = [&](const std::string& n) -> const MmTensor& {
            auto it = m.find(n);
            if (it == m.end()) throw std::runtime_error("missing mmproj tensor " + n);
            return it->second;
        };
        // patch_embd: combine [1536, 588] and .1 [1536, 588] -> [1536, 1176] F16
        const MmTensor& p0 = get("v.patch_embd.weight");
        const MmTensor& p1 = get("v.patch_embd.weight.1");
        std::vector<uint16_t> pbuf((size_t) kW * 1176);
        auto copy_patch = [&](const MmTensor& pt, int col_off) {
            if (pt.type == 1) {
                for (int r = 0; r < kW; ++r)
                    std::memcpy(pbuf.data() + (size_t) r * 1176 + col_off, pt.data + (size_t) r * 588 * 2, 588 * 2);
            } else if (pt.type == 0) {
                const float* src = (const float*) pt.data;
                for (int r = 0; r < kW; ++r) {
                    for (int c = 0; c < 588; ++c) {
                        __half h = __float2half(src[(size_t) r * 588 + c]);
                        std::memcpy(&pbuf[(size_t) r * 1176 + col_off + c], &h, 2);
                    }
                }
            } else {
                throw std::runtime_error(pt.name + ": expected F16 or F32");
            }
        };
        copy_patch(p0, 0);
        copy_patch(p1, 588);
        wpatch = (__half*) dev_alloc(pbuf.size() * 2);
        ck(cudaMemcpy(wpatch, pbuf.data(), pbuf.size() * 2, cudaMemcpyHostToDevice), "upload patch");

        pos_tab = up_f32(get("v.position_embd.weight"));
        pre_w = up_f32(get("v.pre_ln.weight")); pre_b = up_f32(get("v.pre_ln.bias"));
        post_w = up_f32(get("v.post_ln.weight")); post_b = up_f32(get("v.post_ln.bias"));
        mm0 = up_q8(get("mm.0.weight")); mm1 = up_q8(get("mm.1.weight")); mm2 = up_q8(get("mm.2.weight"));

        std::vector<float> inv(24);
        for (int i = 0; i < 24; ++i) inv[i] = (float) std::pow((double) kTheta, -(double) i / 24.0);
        inv_freq = (float*) dev_alloc(24 * 4);
        ck(cudaMemcpy(inv_freq, inv.data(), 24 * 4, cudaMemcpyHostToDevice), "upload inv_freq");

        layers.resize(50);
        for (int l = 0; l < 50; ++l) {
            const std::string b = "v.blk." + std::to_string(l) + ".";
            VitLayer& L = layers[(size_t) l];
            L.wq = up_q8(get(b + "attn_q.weight")); L.bq = up_f32(get(b + "attn_q.bias"));
            L.wk = up_q8(get(b + "attn_k.weight")); L.bk = up_f32(get(b + "attn_k.bias"));
            L.wv = up_q8(get(b + "attn_v.weight")); L.bv = up_f32(get(b + "attn_v.bias"));
            L.wo = up_q8(get(b + "attn_out.weight")); L.bo = up_f32(get(b + "attn_out.bias"));
            L.wup = up_q8(get(b + "ffn_up.weight")); L.bup = up_f32(get(b + "ffn_up.bias"));
            L.wdown = up_q8(get(b + "ffn_down.weight")); L.bdown = up_f32(get(b + "ffn_down.bias"));
            L.ln1w = up_f32(get(b + "ln1.weight")); L.ln1b = up_f32(get(b + "ln1.bias"));
            L.ln2w = up_f32(get(b + "ln2.weight")); L.ln2b = up_f32(get(b + "ln2.bias"));
            L.full_attn = ((l + 1) % 4 == 0) || (l == 49);
        }

        // preallocate workspace for max 16384 patches (4096 cells: smart_resize's 4096 28-pixel cells are 16384 patches)
        const size_t maxN = 16384;
        patches_h = (__half*) dev_alloc(maxN * 1176 * 2);
        act_h = (__half*) dev_alloc(maxN * kW * 2);
        qh = (__half*) dev_alloc(maxN * kW * 2);
        kh = (__half*) dev_alloc(maxN * kW * 2);
        vh = (__half*) dev_alloc(maxN * kW * 2);
        aoh = (__half*) dev_alloc(maxN * kW * 2);
        ff_h = (__half*) dev_alloc(maxN * kFF * 2);
        m_h = (__half*) dev_alloc(4096 * 6144 * 2);
        m1_h = (__half*) dev_alloc(4096 * 4096 * 2);
        m2_h = (__half*) dev_alloc(4096 * 4096 * 2);
        x = (float*) dev_alloc(maxN * kW * 4);
        q = (float*) dev_alloc(maxN * kW * 4);
        k = (float*) dev_alloc(maxN * kW * 4);
        v = (float*) dev_alloc(maxN * kW * 4);
        ao = (float*) dev_alloc(maxN * kW * 4);
        scores = (float*) dev_alloc(4ull * 1024 * 1024 * 4);
        scores_h = (__half*) dev_alloc(4ull * 1024 * 1024 * 2); // enough for max window or chunked full attn
        tmp_f = (float*) dev_alloc(maxN * kW * 4);
        ff_f = (float*) dev_alloc(maxN * kFF * 4);
        m1_f = (float*) dev_alloc(4096 * 4096 * 4);
        m2_f = (float*) dev_alloc(4096 * 4096 * 4);
        out_f = (float*) dev_alloc(4096 * kOutW * 4);
        d_order = (int32_t*) dev_alloc(maxN * 4);
    }

    void gemm_f16_f32(int M, int N, int K, const __half* A, const __half* B, float* C) {
        // Row-major C[M, N] = A[M, K] @ B[N, K]^T
        const float alpha = 1.f, beta = 0.f;
        ckb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, K, A, CUDA_R_16F, K,
                         &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_f16_f32");
    }
    void gemm_q8_f16(int M, int N, int K, const __half* A, const Q8Weight& W, float* C) {
        if (W.rows != N || W.cols != K) throw std::runtime_error("gemm_q8_f16: weight shape mismatch");
        if ((size_t) N * (size_t) K > w_scratch_elems) throw std::runtime_error("gemm_q8_f16: F16 scratch too small");
        const size_t nb = (size_t) N * (size_t) K / 32;
        k_dequant_q8_0_to_f16<<<(unsigned)((nb + 255) / 256), 256>>>(W.data, w_scratch, (int) nb);
        ck(cudaGetLastError(), "dequant q8_0");
        gemm_f16_f32(M, N, K, A, w_scratch, C);
    }

    void encode(const std::vector<float>& patch_f32, int gh, int gw, std::vector<float>& out) {
        const int n = gh * gw;
        const int cells = (gh / 2) * (gw / 2);
        std::vector<__half> ph((size_t) n * 1176);
        for (size_t i = 0; i < ph.size(); ++i) ph[i] = __float2half(patch_f32[i]);
        ck(cudaMemcpy(patches_h, ph.data(), ph.size() * 2, cudaMemcpyHostToDevice), "patches h2d");
        gemm_f16_f32(n, kW, 1176, patches_h, wpatch, tmp_f);
        k_embed_pos_ln<<<n, 256>>>(tmp_f, pos_tab, pre_w, pre_b, x, gh, gw);
        ck(cudaGetLastError(), "embed_pos_ln");

        // build window order (32x32 patches)
        std::vector<int32_t> order;
        std::vector<int> win_sizes;
        const int W = 32;
        int nh = (gh + W - gh % W) / W, nw = (gw + W - gw % W) / W;
        for (int wy = 0; wy < nh; ++wy)
            for (int wx = 0; wx < nw; ++wx) {
                int cnt = 0;
                for (int y0 = wy * W; y0 < std::min(gh, (wy + 1) * W); ++y0)
                    for (int x0 = wx * W; x0 < std::min(gw, (wx + 1) * W); ++x0) {
                        order.push_back(y0 * gw + x0);
                        cnt++;
                    }
                if (cnt) win_sizes.push_back(cnt);
            }
        ck(cudaMemcpy(d_order, order.data(), order.size() * 4, cudaMemcpyHostToDevice), "order h2d");

        const float attn_scale = 1.0f / std::sqrt((float) kHD);
        const float alpha = 1.f, beta = 0.f;

        for (int l = 0; l < 50; ++l) {
            const VitLayer& L = layers[(size_t) l];
            k_layernorm_f16<<<n, 256>>>(x, L.ln1w, L.ln1b, act_h, kW);
            gemm_q8_f16(n, kW, kW, act_h, L.wq, q);
            gemm_q8_f16(n, kW, kW, act_h, L.wk, k);
            gemm_q8_f16(n, kW, kW, act_h, L.wv, v);
            k_add_bias_rope<<<n, 256>>>(q, k, v, L.bq, L.bk, L.bv, inv_freq, gw, n);

            if (!L.full_attn) {
                k_reorder_to_heads<<<n, 256>>>(q, qh, d_order, n);
                k_reorder_to_heads<<<n, 256>>>(k, kh, d_order, n);
                k_reorder_to_heads<<<n, 256>>>(v, vh, d_order, n);
                int off = 0;
                for (int wsz : win_sizes) {
                    for (int h = 0; h < kH; ++h) {
                        const __half* Qh = qh + ((size_t) h * n + off) * kHD;
                        const __half* Kh = kh + ((size_t) h * n + off) * kHD;
                        const __half* Vh = vh + ((size_t) h * n + off) * kHD;
                        float* Oh = ao + ((size_t) h * n + off) * kHD;
                        ckb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, wsz, wsz, kHD, &alpha, Kh, CUDA_R_16F, kHD,
                                         Qh, CUDA_R_16F, kHD, &beta, scores, CUDA_R_32F, wsz, CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP), "win qk");
                        k_softmax_scale<<<wsz, 256>>>(scores, scores_h, wsz, wsz, attn_scale);
                        ckb(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, kHD, wsz, wsz, &alpha, Vh, CUDA_R_16F, kHD,
                                         scores_h, CUDA_R_16F, wsz, &beta, Oh, CUDA_R_32F, kHD, CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP), "win pv");
                    }
                    off += wsz;
                }
                k_reorder_from_heads<<<n, 256>>>(ao, aoh, d_order, n);
            } else {
                k_reorder_to_heads<<<n, 256>>>(q, qh, nullptr, n);
                k_reorder_to_heads<<<n, 256>>>(k, kh, nullptr, n);
                k_reorder_to_heads<<<n, 256>>>(v, vh, nullptr, n);
                const int qchunk = std::max(1, (int) ((4ull * 1024 * 1024) / (size_t) n));
                for (int h = 0; h < kH; ++h) {
                    const __half* Qh = qh + (size_t) h * n * kHD;
                    const __half* Kh = kh + (size_t) h * n * kHD;
                    const __half* Vh = vh + (size_t) h * n * kHD;
                    float* Oh = ao + (size_t) h * n * kHD;
                    for (int q0 = 0; q0 < n; q0 += qchunk) {
                        const int qr = std::min(qchunk, n - q0);
                        ckb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qr, kHD, &alpha, Kh, CUDA_R_16F, kHD,
                                         Qh + (size_t) q0 * kHD, CUDA_R_16F, kHD, &beta, scores, CUDA_R_32F, n,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "full qk");
                        k_softmax_scale<<<qr, 256>>>(scores, scores_h, qr, n, attn_scale);
                        ckb(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, kHD, qr, n, &alpha, Vh, CUDA_R_16F, kHD,
                                         scores_h, CUDA_R_16F, n, &beta, Oh + (size_t) q0 * kHD, CUDA_R_32F, kHD,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "full pv");
                    }
                }
                k_reorder_from_heads<<<n, 256>>>(ao, aoh, nullptr, n);
            }
            gemm_q8_f16(n, kW, kW, aoh, L.wo, tmp_f);
            k_add_bias_res<<<(n * kW + 255) / 256, 256>>>(x, tmp_f, L.bo, n, kW);

            k_layernorm_f16<<<n, 256>>>(x, L.ln2w, L.ln2b, act_h, kW);
            gemm_q8_f16(n, kFF, kW, act_h, L.wup, ff_f);
            k_bias_gelu_f16<<<(n * kFF + 255) / 256, 256>>>(ff_f, L.bup, ff_h, n, kFF);
            gemm_q8_f16(n, kW, kFF, ff_h, L.wdown, tmp_f);
            k_add_bias_res<<<(n * kW + 255) / 256, 256>>>(x, tmp_f, L.bdown, n, kW);
        }

        k_layernorm_f32<<<n, 256>>>(x, post_w, post_b, x, kW);
        k_merge_2x2<<<cells, 256>>>(x, m_h, gh, gw);
        gemm_q8_f16(cells, 4096, 6144, m_h, mm0, m1_f);
        k_gelu_f16<<<(cells * 4096 + 255) / 256, 256>>>(m1_f, m1_h, cells * 4096);
        gemm_q8_f16(cells, 4096, 4096, m1_h, mm1, m2_f);
        k_gelu_f16<<<(cells * 4096 + 255) / 256, 256>>>(m2_f, m2_h, cells * 4096);
        gemm_q8_f16(cells, kOutW, 4096, m2_h, mm2, out_f);
        k_rmsnorm_rows<<<cells, 256>>>(out_f, cells, kOutW, kEps);
        out.resize((size_t) cells * kOutW);
        ck(cudaMemcpy(out.data(), out_f, out.size() * 4, cudaMemcpyDeviceToHost), "vision out d2h");
    }

    ~MuseVision() {
        for (void* p : allocs) cudaFree(p);
        if (blas) cublasDestroy(blas);
    }
};

// Parse `ENC "path with spaces" out` or `ENC path out` (matches tools/vision/vision.cpp)
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    size_t i = 3;
    auto skip_ws = [&]() { while (i < line.size() && line[i] == ' ') ++i; };
    auto read_arg = [&](std::string& dst) -> bool {
        skip_ws();
        if (i >= line.size()) return false;
        dst.clear();
        if (line[i] == '"') {
            ++i;
            while (i < line.size() && line[i] != '"') {
                if (line[i] == '\\' && i + 1 < line.size()) ++i;
                dst += line[i++];
            }
            if (i >= line.size() || line[i] != '"') return false;
            ++i;
        } else {
            while (i < line.size() && line[i] != ' ') dst += line[i++];
        }
        return true;
    };
    if (!read_arg(img) || !read_arg(out)) return false;
    skip_ws();
    return i == line.size();
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    bool gpu = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads" || a == "--max-tokens") { if (i + 1 < argc) ++i; }
    }
    if (model.empty()) { std::fprintf(stderr, "usage: basalt-vision-tp2-museglimmer --model PATH [--gpu]\n"); return 2; }
    try {
        (void) gpu;
        MemMap mm((model));
        std::vector<std::vector<uint8_t>> owned;
        std::unique_ptr<gl::Pack> source_pack;
        std::map<std::string, MmTensor> tensors;
        const bool is_pack = mm.size >= 8 && std::memcmp(mm.base, "BASALTMF", 8) == 0;
        const uint8_t* slice = nullptr;
        size_t slice_bytes = 0;
        if (is_pack && find_pack_section((const uint8_t*) mm.base, mm.size, "vision/mmproj", slice, slice_bytes)) {
            tensors = parse_mmproj(slice, slice_bytes);
        } else {
            std::string source;
            if (is_pack && find_pack_section((const uint8_t*) mm.base, mm.size, "vision/source", slice, slice_bytes)) {
                source.assign((const char*) slice, slice_bytes);
                while (!source.empty() && (source.back() == '\n' || source.back() == '\r' || source.back() == '\0' ||
                                           source.back() == ' '))
                    source.pop_back();
            }
            if (source.empty()) {
                if (!is_pack) {   // a plain clip mmproj GGUF
                    tensors = parse_mmproj((const uint8_t*) mm.base, mm.size);
                } else {
                    source = model;   // the pack itself carries the tower's v.* tensors
                }
            }
            if (tensors.empty()) {
                source_pack.reset(new gl::Pack(source));
                tensors = pack_tensors(*source_pack, owned);
            }
        }
        MuseVision vis;
        vis.init(tensors);
        std::printf("VIDEO off\nREADY %d\n", kOutW);
        std::fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line == "QUIT") break;
            std::string img_path, out_path;
            if (line.rfind("ENC ", 0) != 0 || !parse_enc(line, img_path, out_path)) {
                std::printf("ERR expected ENC <image> <output>\n"); std::fflush(stdout); continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            try {
                Rgb raw = load_rgb_white(img_path);
                int th = 0, tw = 0;
                smart_resize(raw.h, raw.w, th, tw);
                Rgb rs = resize_lanczos(raw, th, tw);
                const int gh = th / 14, gw = tw / 14, n = gh * gw, nx = gw / 2, ny = gh / 2, cells = nx * ny;
                std::vector<float> patches((size_t) n * 1176);
                for (int py = 0; py < gh; ++py)
                    for (int px = 0; px < gw; ++px) {
                        float* o = &patches[((size_t) py * gw + px) * 1176];
                        for (int t = 0; t < 2; ++t)
                            for (int c = 0; c < 3; ++c)
                                for (int y = 0; y < 14; ++y)
                                    for (int x = 0; x < 14; ++x) {
                                        float v = rs.px[((size_t) (py * 14 + y) * rs.w + px * 14 + x) * 3 + c];
                                        o[((t * 3 + c) * 14 + y) * 14 + x] = (v - 127.5f) / 127.5f;
                                    }
                    }
                std::vector<float> emb;
                vis.encode(patches, gh, gw, emb);
                FILE* f = std::fopen(out_path.c_str(), "wb");
                if (!f) throw std::runtime_error("cannot write " + out_path);
                const int32_t hdr[5] = {0x31455653, cells, nx, ny, kOutW};
                std::fwrite(hdr, sizeof hdr, 1, f);
                std::fwrite(emb.data(), sizeof(float), emb.size(), f);
                std::fclose(f);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("OK %d %d %d %.0f\n", cells, nx, ny, ms);
                std::fflush(stdout);
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what()); std::fflush(stdout);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::printf("ERR %s\n", e.what()); std::fflush(stdout);
        return 1;
    }
}
