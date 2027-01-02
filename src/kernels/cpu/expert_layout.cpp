// src/kernels/cpu/expert_layout.cpp - the per-layer expert table.  See the header.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/neon.hpp"
#include "basalt/platform/cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "basalt/platform/compiler.hpp"
#include <sstream>
#if defined(BASALT_ARCH_X86)
#include <emmintrin.h>
#endif

namespace basalt::kernels::cpu {
namespace {
ExpertLayout g_layout;

// Only signatures with a hardware PDEP implementation are accepted. Unknown signatures stay on the base rung.
bool intel_fast_pdep_signature(unsigned family, unsigned model) {
    if (family == 6) {
        switch (model) {
            case 0x3c: case 0x3d: case 0x3f: case 0x45: case 0x46: case 0x47:
            case 0x4e: case 0x4f: case 0x55: case 0x56: case 0x5e: case 0x66:
            case 0x6a: case 0x6c: case 0x7d: case 0x7e: case 0x8c: case 0x8d:
            case 0x8e: case 0x8f: case 0x97: case 0x9a: case 0x9d: case 0x9e: case 0xa5:
            case 0xa6: case 0xa7: case 0xaa: case 0xac: case 0xad: case 0xae:
            case 0xb5: case 0xb7: case 0xba: case 0xbf: case 0xc5: case 0xc6:
            case 0xcc: case 0xcf: case 0xd5: case 0xd7: case 0xe5:
                return true;
            default:
                return false;
        }
    }
    if (family == 18) return model == 0x01 || model == 0x03 || model == 0x06 || model == 0x07 || model == 0x09 ||
                             model == 0x0a;
    if (family == 19) return model == 0x01 || model == 0x08;
    return false;
}
}  // namespace

const ExpertLayout& expert_layout() { return g_layout; }

void expert_layout_none(int64_t n_layers) {
    ExpertLayout L;
    L.n_layers = n_layers;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, 0);
    L.bytes.assign((size_t) n_layers, 0);
    g_layout = std::move(L);
}

int cpu_isa_cap() { return 3; }   // no cap

bool cpu_avx512_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 3 || !cpu_avx2_ok()) return false;   // also requires FMA and F16C
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u)) return false;             // OSXSAVE
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0xE6) != 0xE6) return false;          // the OS saves the AVX-512 state
        cpuid(7, 0);
        const unsigned ebx = r[1], ecx = r[2];
#if defined(BASALT_REQUIRE_AVX512CD)
        if (!(ebx & (1u << 28))) return false;   // /arch:AVX512 also permits AVX512CD
#endif
        // F, DQ, BW, VL, VNNI, VBMI, and BMI2 (the i-quant rows' sign masks)
        return ((ebx >> 16) & 1u) && ((ebx >> 17) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) &&
               ((ecx >> 11) & 1u) && ((ecx >> 1) & 1u) && ((ebx >> 8) & 1u);
    }();
    return ok;
}

bool cpu_avx2_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 2) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0x6) != 0x6) return false;            // the OS saves the SSE and AVX state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;                    // AVX2
    }();
    return ok;
}

bool cpu_avx512_novbmi_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 3 || !cpu_avx2_ok()) return false;
        if ((platform::xgetbv0() & 0xE6) != 0xE6) return false;
        unsigned r[4] = {};
        platform::cpuid(7, 0, r);
        // F, DQ, CD, BW, VL, VNNI and BMI2; CD also covers MSVC's /arch:AVX512.
        constexpr unsigned ebx_required = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31) | (1u << 8);
        return (r[1] & ebx_required) == ebx_required && (r[2] & (1u << 11)) != 0;
    }();
    return ok;
}

bool cpu_gfni_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {};
        platform::cpuid(7, 0, r);
        return (r[2] & (1u << 8)) != 0;
    }();
    return ok;
}

bool cpu_avxvnni_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        if (!((r[1] >> 8) & 1u)) return false;             // BMI2 (the i-quant rows' grid indices)
        platform::cpuid(7, 1, r);
        return ((r[0] >> 4) & 1u) != 0;                    // AVX-VNNI
    }();
    return ok;
}

bool cpu_bmi2_fast_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        const bool intel = r[1] == 0x756e6547u && r[3] == 0x49656e69u && r[2] == 0x6c65746eu;
        const bool amd = r[1] == 0x68747541u && r[3] == 0x69746e65u && r[2] == 0x444d4163u;
        if (!intel && !amd) return false;
        platform::cpuid(7, 0, r);
        if (!((r[1] >> 8) & 1u)) return false;             // BMI2
        platform::cpuid(1, 0, r);
        const unsigned eax = r[0];
        // Display family adds the extended family; display model shifts the extended model by four.
        const unsigned base_family = (eax >> 8) & 0xfu;
        const unsigned family = base_family + (base_family == 0xfu ? ((eax >> 20) & 0xffu) : 0u);
        const unsigned model = ((eax >> 4) & 0xfu) +
                               ((base_family == 0x6u || base_family == 0xfu ? ((eax >> 16) & 0xfu) << 4 : 0u));
        if (amd) {
            if (family == 0x17u || family == 0x18u) return false;  // microcoded PDEP/PEXT
            return family >= 0x19u;
        }
        return intel_fast_pdep_signature(family, model);
    }();
    return ok;
}

bool cpu_iq4nl_signed_ok() {
    return cpu_avxvnni_int8_ok() && cpu_gfni_ok() && cpu_avxneconvert_ok();
}

bool cpu_avxvnni_int8_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        platform::cpuid(7, 1, r);
        return ((r[3] >> 4) & 1u) != 0;                    // AVX-VNNI-INT8
    }();
    return ok;
}

bool cpu_avxneconvert_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {};
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;
        platform::cpuid(7, 1, r);
        return (r[3] & (1u << 5)) != 0;
    }();
    return ok;
}

bool cpu_avx1_ok() {
    // AVX (Sandy Bridge, 2011): AVX + OSXSAVE with the OS saving the YMM state; FMA, F16C and AVX2 not needed.
    // From rwkeyes' Strata fork.
    static const bool ok = [] {
        if (cpu_isa_cap() < 1) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(1, 0, r);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return false;   // OSXSAVE, AVX
        const unsigned long long xcr0 = platform::xgetbv0();
        return (xcr0 & 0x6) == 0x6;
    }();
    return ok;
}

bool cpu_neon_ok() {
    static const bool ok = platform::kArm64 && platform::cpu_has_arm_dotprod();
    return ok;
}

std::string cpu_name() {
    if constexpr (platform::kArm64) {   // no CPUID: the OS's name for the processor
        const std::string name = platform::cpu_info().name;
        return name.empty() ? std::string("Arm64") : name;
    }
    unsigned r[12] = {};
    {
        unsigned x[4];
        platform::cpuid(0x80000000u, 0, x);
        if (x[0] < 0x80000004u) return "unknown";
    }
    for (unsigned i = 0; i < 3; ++i) {
        unsigned x[4];
        platform::cpuid(0x80000002u + i, 0, x);
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = x[j];
    }
    char s[49] = {};
    std::memcpy(s, r, 48);
    std::string name(s);
    const size_t b0 = name.find_first_not_of(' '), b1 = name.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("unknown") : name.substr(b0, b1 - b0 + 1);
}

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) {
    if constexpr (platform::kArm64) {
        q2_0_gguf_rows_multi_neon(w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_any(const float* x, int n, ActQ& a) {
    if constexpr (platform::kArm64) {
        act_quant_q8_1_neon(x, n, a);
        return;
    }
    if (cpu_avx512_ok()) act_quant_q8_1(x, n, a);
    else act_quant_q8_1_avx2(x, n, a);
}


bool expert_layout_load_text(const std::string& text, int64_t n_layers, int64_t n_expert, std::string& err,
                             int64_t n_embd, int64_t n_ff, float swiglu_limit) {
    if (n_layers <= 0 || n_expert <= 0) {
        err = "expert layout: invalid layer or expert count";
        return false;
    }
    ExpertLayout L;
    L.n_layers = n_layers;
    L.n_expert = n_expert;
    if (text.empty()) {
        err = "the expert layout is empty";
        return false;
    }
    std::istringstream in(text);
    L.native = true;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, ~0ull);
    L.bytes.assign((size_t) n_layers, 0);
    L.max_blob = 0;
    // v8: per-expert lines, collected first and associated with their layer below
    struct ELine {
        int64_t layer, expert, gu, d, up;
        uint64_t blob;
    };
    std::vector<std::vector<ELine>> by_layer((size_t) n_layers);
    bool has_elines = false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            if (!line.empty() && line[0] == '#') {
                // "# experts vN: ...".  A version this engine does not know may mean columns it would misread,
                // so it is refused rather than parsed as far as the known columns go.
                static const char kHeader[] = "# experts v";
                if (line.compare(0, sizeof kHeader - 1, kHeader) == 0) {
                    L.version = std::atoi(line.c_str() + sizeof kHeader - 1);
                    if (L.version > kExpertLayoutVersion) {
                        err = "the expert layout is v" + std::to_string(L.version) + "; this engine reads up to v" +
                              std::to_string(kExpertLayoutVersion) + " (the model was converted by a newer "
                              "tools/convert/convert.py: update the engine)";
                        return false;
                    }
                }
                // the header records the expert count; a pruned model ships fewer experts than the geometry the
                // caller passes, which is a compile-time default, so the header wins.
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) {
                    if (has_elines) {
                        err = "expert layout: (n_expert ...) header after per-expert line";
                        return false;
                    }
                    L.n_expert = std::atoll(line.c_str() + at + 10);
                }
            }
            continue;
        }
        std::istringstream ss(line);
        // v8's per-expert line starts with the literal `e`; every other line starts with the layer number
        if (L.version >= 8 && line.size() > 1 && line[0] == 'e' && (line[1] == ' ' || line[1] == '\t')) {
            char tag = 0;
            long long l = -1, e = -1, gt = -1, dt = -1, ut = -1;
            unsigned long long blob = 0;
            if (!(ss >> tag >> l >> e >> gt >> dt >> ut >> blob) || tag != 'e') {
                err = "expert layout: a malformed per-expert line: " + line;
                return false;
            }
            if (l < 0 || l >= n_layers || e < 0 || e >= L.n_expert || gt != (int) gt || dt != (int) dt ||
                ut != (int) ut) {
                err = "expert layout: a per-expert line out of range: " + line;
                return false;
            }
            by_layer[(size_t) l].push_back({l, e, (int) gt, (int) dt, (int) ut, blob});
            has_elines = true;
            continue;
        }
        long long l = -1, gt = -1, dt = -1, ut = -1;
        unsigned long long off = 0, blob = 0;
        // v7 adds the up rows' type as a sixth column
        if (!(ss >> l >> gt >> dt >> off >> blob) || l < 0 || l >= n_layers || (L.version >= 7 && !(ss >> ut))) {
            err = "expert layout: a malformed line: " + line;
            return false;
        }
        if (L.offset[(size_t) l] != ~0ull) {
            err = "expert layout: duplicate layer " + std::to_string(l);
            return false;
        }
        // a type id past int would wrap onto a real one (160 + 2 K, an EXL3 type) in the narrowing below
        if (gt != (int) gt || dt != (int) dt || ut != (int) ut) {
            err = "expert layout: a type id out of range: " + line;
            return false;
        }
        NativeFmt f;
        if (!native_fmt((int) gt, (int) dt, n_embd, n_ff, f, err, swiglu_limit, (int) ut)) return false;
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = off;
        L.bytes[(size_t) l] = blob;
        if (blob > L.max_blob) L.max_blob = blob;
    }
    if (L.n_expert <= 0) {
        err = "expert layout: invalid expert count";
        return false;
    }
    const uint64_t ne = (uint64_t) L.n_expert;
    // v8: each layer's per-expert types and sizes; a layer without e lines stays uniform
    if (has_elines) {
        // only a v8 pack pays for the per-layer vectors; every uniform model keeps them empty
        L.expert_off.resize((size_t) n_layers);
        L.expert_bytes.resize((size_t) n_layers);
        L.expert_gu_type.resize((size_t) n_layers);
        L.expert_d_type.resize((size_t) n_layers);
        L.expert_up_type.resize((size_t) n_layers);
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        const auto& el = by_layer[(size_t) l];
        if (el.empty()) {
            if (L.offset[(size_t) l] != ~0ull && L.fmt[(size_t) l].bytes != L.bytes[(size_t) l]) {
                err = "expert layout: layer " + std::to_string(l) + " blob is " + std::to_string(L.bytes[(size_t) l]) +
                      " B but its formats make " + std::to_string(L.fmt[(size_t) l].bytes);
                return false;
            }
            if (L.bytes[(size_t) l] > UINT64_MAX / ne) {
                err = "expert layout: layer size overflow";
                return false;
            }
            continue;
        }
        std::vector<uint64_t> off((size_t) ne, 0), size((size_t) ne, 0);
        std::vector<int> gu((size_t) ne, 0), d((size_t) ne, 0), up((size_t) ne, 0);
        std::vector<uint8_t> seen((size_t) ne, 0);
        uint64_t max_seen = 0;
        for (const ELine& x : el) {
            if (x.expert < 0 || x.expert >= L.n_expert) {
                err = "expert layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) +
                      " out of range";
                return false;
            }
            if (seen[(size_t) x.expert]) {
                err = "expert layout: duplicate expert " + std::to_string(x.expert) + " in layer " + std::to_string(l);
                return false;
            }
            seen[(size_t) x.expert] = 1;
            if (x.blob > L.bytes[(size_t) l]) {
                err = "expert layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) + " is " +
                      std::to_string(x.blob) + " B, past its " + std::to_string(L.bytes[(size_t) l]) + " B slot";
                return false;
            }
            NativeFmt f;
            if (!native_fmt(x.gu, x.d, n_embd, n_ff, f, err, swiglu_limit, x.up)) return false;
            if (f.bytes != x.blob) {
                err = "expert layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) + " blob is " +
                      std::to_string(x.blob) + " B but its formats make " + std::to_string(f.bytes);
                return false;
            }
            size[(size_t) x.expert] = x.blob;
            gu[(size_t) x.expert] = x.gu;
            d[(size_t) x.expert] = x.d;
            up[(size_t) x.expert] = x.up;
            if (x.blob > max_seen) max_seen = x.blob;
        }
        for (int64_t e = 0; e < L.n_expert; ++e) {
            if (!seen[(size_t) e]) {
                err = "expert layout: layer " + std::to_string(l) + " has no line for expert " + std::to_string(e);
                return false;
            }
        }
        if (max_seen != L.bytes[(size_t) l]) {
            err = "expert layout: layer " + std::to_string(l) + " slot is " + std::to_string(L.bytes[(size_t) l]) +
                  " B but its widest expert is " + std::to_string(max_seen) + " B";
            return false;
        }
        uint64_t sum = 0;
        for (int64_t e = 0; e < L.n_expert; ++e) {
            off[(size_t) e] = sum;
            if (size[(size_t) e] > UINT64_MAX - sum) {
                err = "expert layout: layer size overflow";
                return false;
            }
            sum += size[(size_t) e];
        }
        L.expert_off[(size_t) l] = std::move(off);
        L.expert_bytes[(size_t) l] = std::move(size);
        L.expert_gu_type[(size_t) l] = std::move(gu);
        L.expert_d_type[(size_t) l] = std::move(d);
        L.expert_up_type[(size_t) l] = std::move(up);
    }
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (L.offset[(size_t) l] != at) {
            err = "expert layout: layer " + std::to_string(l) + " is missing or not contiguous";
            return false;
        }
        const uint64_t layer_bytes = L.layer_total_bytes(l);
        if (layer_bytes > UINT64_MAX - at) {
            err = "expert layout: total size overflow";
            return false;
        }
        at += layer_bytes;
    }
    L.total = at;
    g_layout = L;
    return true;
}

static bool can_halve_ff(const ExpertLayout& full) {
    if (!full.native || full.fmt.empty()) return false;
    for (const auto& f : full.fmt) {
        if (f.gu_type != 40 || f.up_type != 40 || f.d_type != 40) return false;
        if (f.n_embd != 2048 || f.n_ff != 512) return false;
        if (f.tail != 16) return false;
    }
    return true;
}

bool expert_layout_halved(const ExpertLayout& full, ExpertLayout& half, std::string& err) {
    if (!can_halve_ff(full)) {
        err = "the experts are not all NVFP4 2048 x 512, the only experts it splits";
        return false;
    }
    ExpertLayout L = full;
    L.max_blob = 0;
    uint64_t at = 0;
    const uint64_t ne = (uint64_t) L.n_expert;
    for (int64_t l = 0; l < L.n_layers; ++l) {
        const auto& old = full.fmt[(size_t) l];
        NativeFmt f;
        if (!native_fmt(old.gu_type, old.d_type, old.n_embd, old.n_ff / 2, f, err, old.swiglu_limit, old.up_type))
            return false;
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = at;
        L.bytes[(size_t) l] = f.bytes;
        if (f.bytes > L.max_blob) L.max_blob = f.bytes;
        at += f.bytes * ne;
    }
    L.total = at;
    half = std::move(L);
    return true;
}

bool expert_layout_halve_ff(std::string& err) { return expert_layout_halved(g_layout, g_layout, err); }

ExpertLayoutScope::ExpertLayoutScope(ExpertLayout layout) : before_(std::move(layout)) { std::swap(g_layout, before_); }
ExpertLayoutScope::~ExpertLayoutScope() { std::swap(g_layout, before_); }

// ---- the column-major MXFP4 W_down (mxfp4_avx512.hpp): plain bytes, so every build has it ----
bool mxfp4_sparse_down_fits(int n_embd, int n_ff) noexcept {
    constexpr int kMaxN = 16384;   // the sparse rows' per-token column masks
    return n_embd > 0 && n_ff > 0 && n_embd % 64 == 0 && n_ff % 32 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

namespace {
#if defined(BASALT_ARCH_X86)
BASALT_FORCEINLINE void transpose_16x16_u8(__m128i r[16]) {
    __m128i a[16], b[16], c[16];
    for (int i = 0; i < 8; ++i) {
        a[2 * i + 0] = _mm_unpacklo_epi8(r[2 * i + 0], r[2 * i + 1]);
        a[2 * i + 1] = _mm_unpackhi_epi8(r[2 * i + 0], r[2 * i + 1]);
    }
    for (int g = 0; g < 4; ++g) {
        b[4 * g + 0] = _mm_unpacklo_epi16(a[4 * g + 0], a[4 * g + 2]);
        b[4 * g + 1] = _mm_unpackhi_epi16(a[4 * g + 0], a[4 * g + 2]);
        b[4 * g + 2] = _mm_unpacklo_epi16(a[4 * g + 1], a[4 * g + 3]);
        b[4 * g + 3] = _mm_unpackhi_epi16(a[4 * g + 1], a[4 * g + 3]);
    }
    for (int g = 0; g < 2; ++g) {
        for (int j = 0; j < 4; ++j) {
            c[8 * g + 2 * j + 0] = _mm_unpacklo_epi32(b[8 * g + j], b[8 * g + 4 + j]);
            c[8 * g + 2 * j + 1] = _mm_unpackhi_epi32(b[8 * g + j], b[8 * g + 4 + j]);
        }
    }
    for (int j = 0; j < 8; ++j) {
        r[2 * j + 0] = _mm_unpacklo_epi64(c[j], c[8 + j]);
        r[2 * j + 1] = _mm_unpackhi_epi64(c[j], c[8 + j]);
    }
}
#endif

BASALT_FORCEINLINE void permute_chunk_group(const uint8_t* src, uint8_t* g_dst, int n_embd, size_t row_bytes,
                                            size_t col_stride, int ch, int cg) {
    const int r_lo_base = ch * 64;
    const int r_hi_base = r_lo_base + 32;
    const size_t ch_off = (size_t) ch * 32u;
    const size_t cg_off = (size_t) cg * 17u;
    uint8_t* cols = g_dst + (size_t) n_embd;
    const uint8_t* p_lo = src + (size_t) r_lo_base * row_bytes + cg_off;
    const uint8_t* p_hi = src + (size_t) r_hi_base * row_bytes + cg_off;
    for (int k = 0; k < 32; ++k) {
        g_dst[r_lo_base + k] = p_lo[(size_t) k * row_bytes];
        g_dst[r_hi_base + k] = p_hi[(size_t) k * row_bytes];
    }
#if defined(BASALT_ARCH_X86)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
    for (int half = 0; half < 2; ++half) {
        __m128i lo[16], hi[16];
        const size_t base_k = (size_t) half * 16u;
        for (int i = 0; i < 16; ++i) {
            const size_t roff = (base_k + (size_t) i) * row_bytes + 1u;
            const __m128i vlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_lo + roff));
            const __m128i vhi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_hi + roff));
            lo[i] = _mm_or_si128(_mm_and_si128(vlo, m0f), _mm_slli_epi16(_mm_and_si128(vhi, m0f), 4));
            hi[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(vlo, 4), m0f), _mm_and_si128(vhi, mf0));
        }
        transpose_16x16_u8(lo);
        transpose_16x16_u8(hi);
        const size_t dst_off = ch_off + base_k;
        for (int m = 0; m < 16; ++m) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(cols + (size_t) m * col_stride + dst_off), lo[m]);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(cols + (size_t) (m + 16) * col_stride + dst_off), hi[m]);
        }
    }
#else
    uint8_t t_lo[16][32], t_hi[16][32];
    for (int k = 0; k < 32; ++k) {
        const uint8_t* b_lo = p_lo + (size_t) k * row_bytes + 1u;
        const uint8_t* b_hi = p_hi + (size_t) k * row_bytes + 1u;
        for (int m = 0; m < 16; ++m) {
            const uint8_t vlo = b_lo[m];
            const uint8_t vhi = b_hi[m];
            t_lo[m][k] = (uint8_t) ((vlo & 0x0Fu) | ((vhi & 0x0Fu) << 4));
            t_hi[m][k] = (uint8_t) (((vlo >> 4) & 0x0Fu) | (vhi & 0xF0u));
        }
    }
    for (int m = 0; m < 16; ++m) {
        std::memcpy(cols + (size_t) m * col_stride + ch_off, t_lo[m], 32);
        std::memcpy(cols + (size_t) (m + 16) * col_stride + ch_off, t_hi[m], 32);
    }
#endif
}
}  // namespace

void mxfp4_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff) {
    if (!down_blob || !mxfp4_sparse_down_fits(n_embd, n_ff)) return;
    const int n_groups = n_ff / 32;
    const int n_chunks = n_embd / 64;
    const size_t total = (size_t) n_embd * (size_t) n_groups * 17u;
    thread_local std::vector<uint8_t> tmp;
    if (tmp.size() < total) tmp.resize(total);

    uint8_t* dst = tmp.data();
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const size_t row_bytes = (size_t) n_groups * 17u;
    // Process source row chunks in L2-resident pairs (128 rows) so each column writes a full 64B cache line into TLS tmp,
    // then stream the finished column-major plane back into down_blob with one contiguous copy.
    for (int ch0 = 0; ch0 < n_chunks; ch0 += 2) {
        const bool has_pair = ch0 + 1 < n_chunks;
        for (int cg = 0; cg < n_groups; ++cg) {
            uint8_t* g_dst = dst + (size_t) cg * group_bytes;
            permute_chunk_group(down_blob, g_dst, n_embd, row_bytes, col_stride, ch0, cg);
            if (has_pair) permute_chunk_group(down_blob, g_dst, n_embd, row_bytes, col_stride, ch0 + 1, cg);
        }
    }
    std::memcpy(down_blob, dst, total);
}

}  // namespace basalt::kernels::cpu
