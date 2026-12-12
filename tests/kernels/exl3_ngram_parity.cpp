// EXL3 n-gram rows (ExLlamaV3 exl3_ngram_trellis), K = 1 .. 8 bits per value: the row decoder and PleTable's EXL3
// path against an independent decode written from the format.
//
// A row is 1 + hd K / 16 little-endian uint16: an fp16 scale, then a tail-biting ring of hd steps of K bits (step i in
// stream bits [i K, (i + 1) K), least significant bit first).  Step i's 16-bit state is its own K bits lowest and the
// earlier steps' above them; out[i] = fp16(mul1(state)) * scale + head_bias[head][i], in fp32.
// The oracle here builds the stream bit by bit from logical symbols, forms each state from the symbols directly,
// and tabulates mul1 for all 65536 states with its own fp16 rounding, so a mistake in the decoder's windowed bit
// reads, ring wrap or codebook shows as a mismatch bit for bit.
//
// Every check after (1) runs at Flash-Next's row width hd = 160 and Qwen4-35B-A3B's 128.
// Checks: (1) byte geometry 2 + hd K / 8 against gguf_reader's block_geometry for types 181 .. 188; (2) decoder vs the
// oracle for every K, hand-built and random rows, with and without bias; (3) PleTable on a synthetic GGUF per K
// through read_row, issue/collect, gather_rows and gather_batch, in the mapped, Direct and in-RAM modes, with rows at every
// head's boundaries (the bias follows the head, and the rows after the last head's vocabulary take the last head's bias), on
// a table of a few dozen rows whose head ranges come in through PleIoOptions::consts; (4) the decoder against checksums computed by tools/convert/exl3.py.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;

constexpr uint32_t kExl3TypeBase = 180;
constexpr uint32_t kMul1 = 0x83DCD12Du;

int g_bad = 0;
void fail(const char* fmt, int a = 0, int b = 0) {
    if (g_bad < 12) { std::fprintf(stderr, fmt, a, b); std::fprintf(stderr, "\n"); }
    ++g_bad;
}

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// fp16 -> float with the fields taken by hand
float half_value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float sign = (h & 0x8000) ? -1.0f : 1.0f;
    return e == 0 ? sign * std::ldexp((float) m, -24) : sign * std::ldexp((float) (m + 1024), e - 25);
}

// double -> fp16, round to nearest even; finite results within the fp16 range only
uint16_t half_from_double(double x) {
    const uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    const double a = std::fabs(x);
    if (a == 0.0) return sign;
    if (a < std::ldexp(1.0, -14)) return (uint16_t) (sign | (uint16_t) std::nearbyint(std::ldexp(a, 24)));
    int e;
    const double m = std::frexp(a, &e);                   // a = m 2^e, m in [0.5, 1)
    int exp = e - 1;
    int mant = (int) std::nearbyint(std::ldexp(m, 11));   // 1024 .. 2048
    if (mant == 2048) { mant = 1024; ++exp; }
    return (uint16_t) (sign | ((exp + 15) << 10) | (mant - 1024));
}

// mul1 for every 16-bit state: fp16(fma(1024 + bytesum(state * 0x83DCD12D mod 2^32), 0x1eee, 0xc931)), exact in double
std::vector<float> mul1_table() {
    std::vector<float> t(65536);
    const double k_inv = half_value(0x1eee), k_bias = half_value(0xc931);
    for (uint32_t s = 0; s < 65536; ++s) {
        const uint32_t p = s * kMul1;
        const int sum = (int) (p & 255) + (int) ((p >> 8) & 255) + (int) ((p >> 16) & 255) + (int) (p >> 24);
        t[s] = half_value(half_from_double((double) (1024 + sum) * k_inv + k_bias));
    }
    return t;
}

// the logical row: scale bits and hd K-bit symbols
struct Row {
    uint16_t scale;
    int hd;
    uint32_t sym[k::PLE_HEAD_DIM];
};

// the stored bytes: stream bit i K + b of the row is bit b of symbol i, in uint16 words, little endian
std::vector<uint8_t> pack(const Row& r, int K) {
    const int words = r.hd * K / 16;
    std::vector<uint16_t> w((size_t) 1 + words, 0);
    w[0] = r.scale;
    for (int i = 0; i < r.hd; ++i)
        for (int b = 0; b < K; ++b)
            if ((r.sym[i] >> b) & 1) w[1 + (i * K + b) / 16] |= (uint16_t) (1u << ((i * K + b) % 16));
    std::vector<uint8_t> out;
    for (uint16_t v : w) { out.push_back((uint8_t) (v & 255)); out.push_back((uint8_t) (v >> 8)); }
    return out;
}

// out[i] = mul1[state_i] * scale + bias[i]; state i stacks symbols i, i - 1, ... (mod hd) from bit 0 up
void oracle(const Row& r, int K, const std::vector<float>& cb, const float* bias, float* out, std::vector<uint8_t>* seen) {
    const float scale = half_value(r.scale);
    for (int i = 0; i < r.hd; ++i) {
        uint32_t state = 0;
        for (int j = 0; j < (15 + K) / K; ++j)
            state |= r.sym[(i - j + r.hd) % r.hd] << (j * K);
        state &= 0xffff;
        if (seen) (*seen)[state] = 1;
        volatile float v = cb[state] * scale;   // the product is rounded before the bias is added
        out[i] = bias ? v + bias[i] : v;
    }
}

uint16_t pick_scale(std::mt19937& rng) {
    // a finite normal scale of either sign, 2^-2 .. 2^2
    return (uint16_t) ((rng() & 1 ? 0x8000 : 0) | (0x3400 + (rng() % 0x0800)));
}

Row random_row(std::mt19937& rng, int K, int hd) {
    Row r{};
    r.scale = pick_scale(rng);
    r.hd = hd;
    for (int i = 0; i < hd; ++i) r.sym[i] = rng() & ((1u << K) - 1);
    return r;
}

Row pattern_row(int n, int K, int hd) {
    Row r{};
    const uint32_t mask = (1u << K) - 1;
    r.scale = 0x3C00;
    r.hd = hd;
    for (int i = 0; i < hd; ++i) {
        switch (n) {
        case 0: r.sym[i] = 0; break;
        case 1: r.sym[i] = mask; break;
        case 2: r.sym[i] = (uint32_t) i & mask; break;
        case 3: r.sym[i] = (i == 0 || i == hd - 1) ? mask : 0; break;   // the ring seam
        case 4: r.sym[i] = i == 0 ? 1 : 0; break;                                    // one bit in word 1
        default: r.sym[i] = (i & 1) ? mask : 0; break;
        }
    }
    if (n == 5) r.scale = 0x8000;      // -0
    if (n == 4) r.scale = 0xBC00;      // -1
    return r;
}

// bit-for-bit compare of one row; on a difference, the first element and the row's max abs and relative error
void same_bits(const char* what, int K, int row, const float* got, const float* want, int hd) {
    int first = -1, n_diff = 0;
    double max_abs = 0, max_rel = 0;
    for (int i = 0; i < hd; ++i) {
        if (bits_of(got[i]) == bits_of(want[i])) continue;
        if (first < 0) first = i;
        ++n_diff;
        const double a = std::fabs((double) got[i] - (double) want[i]);
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / (std::fabs((double) want[i]) + 1e-30));
    }
    if (first < 0) return;
    if (g_bad < 12)
        std::fprintf(stderr, "%s K=%d row %d: %d of %d differ, first elem %d got %.9g (%08x) want %.9g (%08x), max abs %.3g, max rel %.3g\n",
                     what, K, row, n_diff, hd, first, (double) got[first], bits_of(got[first]), (double) want[first],
                     bits_of(want[first]), max_abs, max_rel);
    ++g_bad;
}

// (1)
void check_geometry() {
    for (int K = 1; K <= 8; ++K) {
        int elems = 0, bytes = 0;
        const uint32_t type = kExl3TypeBase + (uint32_t) K;
        if (!basalt::block_geometry(type, elems, bytes) || elems != k::PLE_HEAD_DIM || bytes != 2 + 20 * K ||
            bytes != k::ple_exl3_row_bytes(K) || bytes != (int) (sizeof(uint16_t) * (1 + k::PLE_HEAD_DIM * K / 16)))
            fail("geometry K=%d: block_geometry disagrees", K);
        char name[16];
        std::snprintf(name, sizeof name, "EXL3R_%d", K);
        if (std::strcmp(basalt::ggml_type_name(type), name) != 0) fail("type name K=%d", K);
    }
    int e, b;
    if (basalt::block_geometry(180, e, b) || basalt::block_geometry(189, e, b)) fail("geometry: 180 or 189 is a row type");
    // a tensor's rows are its own width: 160, 128, any multiple of 16
    for (int hd : {160, 128, 16}) {
        for (int K = 1; K <= 8; ++K) {
            basalt::TensorInfo t;
            t.shape = {(uint64_t) hd, 5};
            t.type = kExl3TypeBase + (uint32_t) K;
            if (!basalt::block_geometry(t, e, b) || e != hd || b != k::ple_exl3_row_bytes(K, hd) ||
                b != (int) (sizeof(uint16_t) * (1 + hd * K / 16)) || basalt::tensor_payload_bytes(t) != 5 * (uint64_t) b)
                fail("tensor geometry hd=%d K=%d: block_geometry disagrees", hd, K);
        }
    }
    for (uint64_t hd : {0ull, 8ull, 120ull}) {   // not a row of whole 16-value groups
        basalt::TensorInfo t;
        t.shape = {hd, 5};
        t.type = kExl3TypeBase + 8;
        if (basalt::block_geometry(t, e, b) || basalt::tensor_payload_bytes(t) != 0) fail("tensor geometry hd=%d: accepted", (int) hd);
    }
}

// (2)
void check_decoder(const std::vector<float>& cb, int hd) {
    std::mt19937 rng(0xE713u);
    float bias[k::PLE_HEAD_DIM];
    for (int i = 0; i < hd; ++i) bias[i] = 0.0007f * (float) (i - 80) + (i & 1 ? 0.25f : -0.125f);
    for (int K = 1; K <= 8; ++K) {
        const int before = g_bad;
        std::vector<uint8_t> seen(65536, 0);
        const int n_random = K == 8 ? 8192 : 512;
        long rows = 0;
        for (int n = 0; n < 6 + n_random; ++n) {
            const Row r = n < 6 ? pattern_row(n, K, hd) : random_row(rng, K, hd);
            const std::vector<uint8_t> bytes = pack(r, K);
            if ((int) bytes.size() != k::ple_exl3_row_bytes(K, hd)) fail("packed size K=%d", K);
            float want[k::PLE_HEAD_DIM], wantb[k::PLE_HEAD_DIM], got[k::PLE_HEAD_DIM];
            oracle(r, K, cb, nullptr, want, &seen);
            oracle(r, K, cb, bias, wantb, nullptr);
            k::exl3_ring_dequant_row(bytes.data(), K, nullptr, got, hd);
            same_bits("decode", K, n, got, want, hd);
            k::exl3_ring_dequant_row(bytes.data(), K, bias, got, hd);
            same_bits("decode+bias", K, n, got, wantb, hd);
            ++rows;
        }
        long states = 0;
        for (uint8_t s : seen) states += s;
        std::printf("  hd=%d K=%d (%3d B/row): %ld rows, %ld of 65536 mul1 states exercised: %s\n", hd, K, k::ple_exl3_row_bytes(K, hd), rows,
                    states, g_bad == before ? "bit-identical" : "FAILED");
        if (K == 8 && states != 65536) fail("K=8: only %d of 65536 states exercised", (int) states);
    }
}

// (3) a synthetic GGUF: head_bias (F16, hd x 16) at data offset 0, then the table with only selected rows written
template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

void put_name(std::vector<uint8_t>& b, const char* n) {
    put<uint64_t>(b, std::strlen(n));
    b.insert(b.end(), n, n + std::strlen(n));
}

// a unique temp file, removed on every exit path
struct TempFile {
    std::string path;
    explicit TempFile(const std::string& dir) {
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "exl3_ngram_parity_%08x%08x.gguf", rd(), rd());
        path = (std::filesystem::path(dir) / name).string();
    }
    ~TempFile() { std::error_code ec; std::filesystem::remove(path, ec); }
};

// the PleTable's request counter, from its io report ("ple io: N rows, ..."); -1 when there is none
long long io_requests(const k::PleTable& t) {
    long long n = -1;
    const std::string r = t.io_report();
    if (std::sscanf(r.c_str(), "ple io: %lld rows", &n) != 1) return -1;
    return n;
}

// The table is tiny: head h holds 2 + h % 3 rows (PleIoOptions::consts carries the head ranges, which pick the bias), and
// kPad rows past the last head's vocabulary end the table.  Every row is written.
constexpr int kPad = 3;

k::PleConsts tiny_consts(uint64_t& rows_total) {
    k::PleConsts c = k::ple_artifact_consts();   // the multipliers are not used here
    rows_total = 0;
    for (int h = 0; h < k::PLE_N_HEADS; ++h) {
        c.vocab[h] = (uint64_t) (2 + h % 3);
        c.offset[h] = rows_total;
        rows_total += c.vocab[h];
    }
    return c;
}

int head_of(const k::PleConsts& c, uint64_t row) {
    int h = k::PLE_N_HEADS - 1;
    while (h > 0 && row < c.offset[h]) --h;
    return h;
}

void check_table(const std::vector<float>& cb, const char* dir, int K, int hd) {
    uint64_t rows_total = 0;   // the sum of the head vocabularies
    const k::PleConsts c = tiny_consts(rows_total);
    const uint64_t n_rows = rows_total + kPad;
    const uint64_t bias_bytes = (uint64_t) k::PLE_N_HEADS * hd * 2;   // 5120 or 4096, 32-aligned

    std::mt19937 rng(0x5EEDu + (uint32_t) K);
    std::vector<uint16_t> bias_bits((size_t) k::PLE_N_HEADS * hd);
    std::vector<float> bias(bias_bits.size());
    for (size_t i = 0; i < bias_bits.size(); ++i) {
        bias_bits[i] = (uint16_t) ((rng() & 1 ? 0x8000 : 0) | (0x1800 + rng() % 0x2000));
        bias[i] = half_value(bias_bits[i]);
    }
    // the first, second and last row of every head
    std::vector<uint32_t> idx;
    for (int h = 0; h < k::PLE_N_HEADS; ++h) {
        idx.push_back((uint32_t) c.offset[h]);
        idx.push_back((uint32_t) c.offset[h] + 1);
        idx.push_back((uint32_t) (c.offset[h] + c.vocab[h] - 1));
    }
    std::vector<Row> rowspec((size_t) n_rows);
    for (size_t j = 0; j < rowspec.size(); ++j) rowspec[j] = j % 5 == 0 ? pattern_row((int) (j / 5) % 6, K, hd) : random_row(rng, K, hd);

    std::vector<uint8_t> hdr;
    put<uint32_t>(hdr, 0x46554747u);
    put<uint32_t>(hdr, 3);
    put<uint64_t>(hdr, 2);   // tensors
    put<uint64_t>(hdr, 0);   // metadata
    put_name(hdr, "per_layer_token_embd.head_bias");
    put<uint32_t>(hdr, 2);
    put<uint64_t>(hdr, hd);
    put<uint64_t>(hdr, k::PLE_N_HEADS);
    put<uint32_t>(hdr, 1);   // F16
    put<uint64_t>(hdr, 0);
    put_name(hdr, "per_layer_token_embd.weight");
    put<uint32_t>(hdr, 2);
    put<uint64_t>(hdr, hd);
    put<uint64_t>(hdr, n_rows);
    put<uint32_t>(hdr, kExl3TypeBase + (uint32_t) K);
    put<uint64_t>(hdr, bias_bytes);
    hdr.resize((hdr.size() + 31) / 32 * 32);

    const TempFile tmp(dir);
    const std::string& path = tmp.path;
    {
        std::ofstream out(path, std::ios::binary);
        out.write((const char*) hdr.data(), (std::streamsize) hdr.size());
        out.write((const char*) bias_bits.data(), (std::streamsize) bias_bytes);
        for (const Row& r : rowspec) {
            const std::vector<uint8_t> b = pack(r, K);
            out.write((const char*) b.data(), (std::streamsize) b.size());
        }
        out.flush();
        if (!out.good()) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); ++g_bad; return; }
    }

    // every row's expected values, with the bias of its head (the last head's for a padding row)
    std::vector<float> all((size_t) n_rows * hd);
    for (uint64_t r = 0; r < n_rows; ++r)
        oracle(rowspec[(size_t) r], K, cb, bias.data() + (size_t) head_of(c, r) * hd, all.data() + (size_t) r * hd, nullptr);
    std::vector<float> want(idx.size() * hd);
    for (size_t j = 0; j < idx.size(); ++j) {
        if (head_of(c, idx[j]) != (int) (j / 3)) fail("head_of: row %d is not in its head", (int) idx[j]);   // idx is three rows per head
        std::memcpy(want.data() + j * hd, all.data() + (size_t) idx[j] * hd, sizeof(float) * hd);
    }

    for (int pass = 0; pass < 3; ++pass) {   // mapped, Direct, and the whole table in RAM (`--ple-io ram`)
        const bool direct = pass == 1, ram = pass == 2;
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = direct ? k::PleIo::Direct : k::PleIo::Mmap;
        io.lock = ram;
        io.cache_rows = 1u << 12;
        io.consts = c;
        std::string err;
        if (!t.open(path, err, io)) { std::fprintf(stderr, "K=%d %s open: %s\n", K, direct ? "direct" : ram ? "ram" : "mapped", err.c_str()); ++g_bad; continue; }
        char name[16];
        std::snprintf(name, sizeof name, "EXL3R_%d", K);
        if (std::strcmp(t.format(), name) != 0 || t.rows() != n_rows) { fail("K=%d: table format or rows wrong", K); continue; }
        if (t.ram_staged() != ram) fail("K=%d: the table is staged in RAM in the wrong pass", K);
        for (size_t j = 0; j < idx.size(); ++j) {
            float got[k::PLE_HEAD_DIM];
            t.read_row(idx[j], got);
            same_bits("read_row", K, (int) j, got, want.data() + j * hd, hd);
        }
        // the padding rows past the last head's vocabulary decode with the last head's bias, by every route
        {
            std::vector<uint32_t> pad;
            for (int p = 0; p < kPad; ++p) pad.push_back((uint32_t) rows_total + (uint32_t) p);
            uint32_t r16[k::PLE_N_HEADS];
            for (int h = 0; h < k::PLE_N_HEADS; ++h) r16[h] = pad[(size_t) h % pad.size()];
            float got[k::PLE_HEAD_DIM];
            for (uint32_t r : pad) {
                t.read_row(r, got);
                same_bits("padding read_row", K, (int) r, got, all.data() + (size_t) r * hd, hd);
            }
            std::vector<float> out((size_t) k::PLE_N_HEADS * hd, 1.0f);
            if (!t.gather_rows(r16, 1, out.data(), err)) { std::fprintf(stderr, "padding gather_rows: %s\n", err.c_str()); ++g_bad; }
            else for (int h = 0; h < k::PLE_N_HEADS; ++h)
                same_bits("padding gather_rows", K, h, out.data() + (size_t) h * hd, all.data() + (size_t) r16[h] * hd, hd);
        }
        // a row past the table reads as zeros, with no bias, in both modes and by every route
        {
            std::vector<float> zeros((size_t) k::PLE_N_HEADS * hd, 0.0f);
            uint32_t oob[k::PLE_N_HEADS];
            for (int h = 0; h < k::PLE_N_HEADS; ++h) oob[h] = (uint32_t) n_rows + (uint32_t) (h & 1);
            float got[k::PLE_HEAD_DIM];
            t.read_row(oob[0], got);
            same_bits("out-of-range read_row", K, 0, got, zeros.data(), hd);
            std::vector<float> out(zeros.size(), 1.0f);
            if (!t.issue(oob) || !t.collect(out.data(), err)) { std::fprintf(stderr, "oob issue/collect: %s\n", err.c_str()); ++g_bad; }
            else for (int h = 0; h < k::PLE_N_HEADS; ++h) same_bits("out-of-range issue/collect", K, h, out.data() + (size_t) h * hd, zeros.data(), hd);
            std::fill(out.begin(), out.end(), 1.0f);
            if (!t.gather_rows(oob, 1, out.data(), err)) { std::fprintf(stderr, "oob gather_rows: %s\n", err.c_str()); ++g_bad; }
            else for (int h = 0; h < k::PLE_N_HEADS; ++h) same_bits("out-of-range gather_rows", K, h, out.data() + (size_t) h * hd, zeros.data(), hd);
        }
        // a second issue while one is in flight is refused and leaves the first request's rows (and heads) alone
        if (direct) {
            uint32_t a[k::PLE_N_HEADS], b[k::PLE_N_HEADS];
            for (int h = 0; h < k::PLE_N_HEADS; ++h) { a[h] = idx[(size_t) h * 3]; b[h] = idx[(size_t) (15 - h) * 3 + 2]; }
            std::vector<float> out((size_t) k::PLE_N_HEADS * hd);
            if (!t.issue(a) || t.issue(b)) fail("K=%d: second issue was not refused", K);
            if (!t.collect(out.data(), err)) { std::fprintf(stderr, "collect: %s\n", err.c_str()); ++g_bad; }
            else for (int h = 0; h < k::PLE_N_HEADS; ++h)
                same_bits("refused issue", K, h, out.data() + (size_t) h * hd, want.data() + (size_t) (h * 3) * hd, hd);
        }
        // sixteen-row paths over the index list, sixteen at a time (the last group wraps)
        for (size_t g0 = 0; g0 < idx.size(); g0 += k::PLE_N_HEADS) {
            uint32_t r16[k::PLE_N_HEADS];
            size_t j16[k::PLE_N_HEADS];
            for (int h = 0; h < k::PLE_N_HEADS; ++h) { j16[h] = (g0 + (size_t) h) % idx.size(); r16[h] = idx[j16[h]]; }
            std::vector<float> out((size_t) k::PLE_N_HEADS * hd);
            if (!t.issue(r16) || !t.collect(out.data(), err)) { std::fprintf(stderr, "issue/collect: %s\n", err.c_str()); ++g_bad; continue; }
            for (int h = 0; h < k::PLE_N_HEADS; ++h)
                same_bits("issue/collect", K, (int) j16[h], out.data() + (size_t) h * hd, want.data() + j16[h] * hd, hd);
            std::fill(out.begin(), out.end(), 0.0f);
            if (!t.gather_rows(r16, 1, out.data(), err)) { std::fprintf(stderr, "gather_rows: %s\n", err.c_str()); ++g_bad; continue; }
            for (int h = 0; h < k::PLE_N_HEADS; ++h)
                same_bits("gather_rows", K, (int) j16[h], out.data() + (size_t) h * hd, want.data() + j16[h] * hd, hd);
        }
        // gather_batch: two distinct tokens of sixteen rows.  In Direct mode they are prefetched first; the rows are
        // then served by the in-flight tickets when the batch matches the prefetch order (no new row requests) and
        // by a fresh gather when it does not (a request per row), which the io report's request count tells apart.
        uint32_t r32[2 * k::PLE_N_HEADS];
        size_t j32[2 * k::PLE_N_HEADS];
        for (int i = 0; i < 2 * k::PLE_N_HEADS; ++i) {
            const int tok = i / k::PLE_N_HEADS, h = i % k::PLE_N_HEADS;
            j32[i] = (size_t) (h * 3 + 1 + tok) % idx.size();
            r32[i] = idx[j32[i]];
        }
        if (std::memcmp(r32, r32 + k::PLE_N_HEADS, sizeof(uint32_t) * k::PLE_N_HEADS) == 0) fail("K=%d: batch tokens are not distinct", K);
        for (int order = 0; order < (direct ? 2 : 1); ++order) {
            uint32_t rb32[2 * k::PLE_N_HEADS];
            size_t jb32[2 * k::PLE_N_HEADS];
            for (int tok = 0; tok < 2; ++tok)
                for (int h = 0; h < k::PLE_N_HEADS; ++h) {
                    const int from = (order == 0 ? tok : 1 - tok) * k::PLE_N_HEADS + h;
                    rb32[tok * k::PLE_N_HEADS + h] = r32[from];
                    jb32[tok * k::PLE_N_HEADS + h] = j32[from];
                }
            if (direct) { t.prefetch_rows(r32); t.prefetch_rows(r32 + k::PLE_N_HEADS); }
            const long long before = io_requests(t);
            std::vector<float> out((size_t) 2 * k::PLE_N_HEADS * hd);
            if (!t.gather_batch(rb32, 2, out.data(), err)) { std::fprintf(stderr, "gather_batch: %s\n", err.c_str()); ++g_bad; continue; }
            for (int i = 0; i < 2 * k::PLE_N_HEADS; ++i)
                same_bits("gather_batch", K, (int) jb32[i], out.data() + (size_t) i * hd, want.data() + jb32[i] * hd, hd);
            if (direct) {
                const long long added = io_requests(t) - before;
                const long long expect = order == 0 ? 0 : 2 * k::PLE_N_HEADS;   // prefetched path: none; reordered: all rows again
                if (before < 0 || added != expect) {
                    std::fprintf(stderr, "K=%d gather_batch order %d: %lld new row requests, expected %lld\n", K, order, added, expect);
                    ++g_bad;
                }
            }
        }
        t.close();
    }
}

// head_bias past the end of the file is refused at open
void check_bias_range(const char* dir) {
    std::vector<uint8_t> f;
    put<uint32_t>(f, 0x46554747u);
    put<uint32_t>(f, 3);
    put<uint64_t>(f, 2);
    put<uint64_t>(f, 0);
    put_name(f, "per_layer_token_embd.head_bias");
    put<uint32_t>(f, 2);
    put<uint64_t>(f, k::PLE_HEAD_DIM);
    put<uint64_t>(f, k::PLE_N_HEADS);
    put<uint32_t>(f, 1);
    put<uint64_t>(f, 0);
    put_name(f, "per_layer_token_embd.weight");
    put<uint32_t>(f, 2);
    put<uint64_t>(f, k::PLE_HEAD_DIM);
    put<uint64_t>(f, 4);
    put<uint32_t>(f, kExl3TypeBase + 1);
    put<uint64_t>(f, 0);
    f.resize((f.size() + 31) / 32 * 32);
    f.resize(f.size() + 4 * (size_t) k::ple_exl3_row_bytes(1));   // 88 bytes of data: the 5120-byte bias does not fit
    const TempFile tmp(dir);
    { std::ofstream o(tmp.path, std::ios::binary); o.write((const char*) f.data(), (std::streamsize) f.size()); }
    for (int mode = 0; mode < 2; ++mode) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = mode ? k::PleIo::Direct : k::PleIo::Mmap;
        std::string err;
        if (t.open(tmp.path, err, io) || err.find("head_bias") == std::string::npos) fail("head_bias past EOF was not refused (mode %d)", mode);
    }
}

// (4) checksums computed by tools/convert/exl3.py (ngram_rows, tested against the format in test_exl3.py): a fixed byte
// pattern read as a row of K bits, sum of (i + 1) * bits(value i) mod 2^32, and the bias added in fp32
void check_checksums(int hd) {
    static const uint32_t want160[8] = {0x65c72248u, 0xe38af004u, 0xc013affcu, 0x01541584u,
                                        0x116b08d8u, 0xbc7c6740u, 0xe1eb33f8u, 0xeb39dcc8u};
    static const uint32_t want128[8] = {0xb706e768u, 0xb01a1984u, 0x492923d4u, 0x5b27ff6cu,
                                        0x58533f84u, 0xd17d4de0u, 0x41488468u, 0x2356dc08u};
    const uint32_t* want = hd == 160 ? want160 : hd == 128 ? want128 : nullptr;
    if (want == nullptr) { fail("checksums: no sums for hd=%d", hd); return; }
    float bias[k::PLE_HEAD_DIM];
    for (int i = 0; i < hd; ++i) bias[i] = 0.001f * (float) (i - 80);
    for (int K = 1; K <= 8; ++K) {
        uint8_t row[k::PLE_ROW_BYTES_MAX];
        for (int i = 0; i < k::ple_exl3_row_bytes(K, hd); ++i) row[i] = (uint8_t) (((i * 37 + 11) & 0xff) ^ (((i * i) >> 3) & 0xff));
        float v[k::PLE_HEAD_DIM], vb[k::PLE_HEAD_DIM];
        k::exl3_ring_dequant_row(row, K, nullptr, v, hd);
        k::exl3_ring_dequant_row(row, K, bias, vb, hd);
        uint32_t sum = 0;
        for (int i = 0; i < hd; ++i) {
            sum += (uint32_t) (i + 1) * bits_of(v[i]);
            if (vb[i] != v[i] + bias[i]) fail("checksum rows K=%d: bias not added in fp32", K);
        }
        if (sum != want[K - 1]) {
            std::fprintf(stderr, "hd=%d K=%d: checksum %08x, exl3.py has %08x\n", hd, K, sum, want[K - 1]);
            ++g_bad;
        }
    }
}

}  // namespace

int main() {
    const std::vector<float> cb = mul1_table();
    check_geometry();
    {
        const k::PleConsts d = k::PleIoOptions{}.consts, a = k::ple_artifact_consts();
        // field by field: the struct has padding after eos, which memcmp would read
        const bool same = std::memcmp(d.mult, a.mult, sizeof d.mult) == 0 && std::memcmp(d.vocab, a.vocab, sizeof d.vocab) == 0 &&
                          std::memcmp(d.offset, a.offset, sizeof d.offset) == 0 && d.eos == a.eos;
        if (!same) fail("PleIoOptions::consts defaults to something else than the artifact's", 0);
    }
    std::printf("row geometry 2 + hd K / 8 bytes vs gguf_reader block_geometry (types 181 .. 188, hd 160, 128, 16): %s\n",
                g_bad ? "DIFFER" : "equal");
    const std::string dir = std::filesystem::temp_directory_path().string();
    for (int hd : {160, 128}) {
        std::printf("row decoder vs the format oracle (fp32, bit for bit), rows of %d:\n", hd);
        check_decoder(cb, hd);
        for (int K = 1; K <= 8; ++K) {
            const int before = g_bad;
            check_table(cb, dir.c_str(), K, hd);
            std::printf("PleTable EXL3R_%d, rows of %d (mapped, Direct and in RAM; read_row, issue/collect, gather_rows, gather_batch, padding and out-of-range rows): %s\n",
                        K, hd, g_bad != before ? "FAILED" : "OK");
        }
        const int before = g_bad;
        check_checksums(hd);
        std::printf("row decoder vs tools/convert/exl3.py (8 bitrates, rows of %d): %s\n", hd, g_bad != before ? "DIFFER" : "equal");
    }
    check_bias_range(dir.c_str());
    std::printf("head_bias outside the file is refused at open: %s\n", g_bad ? "see above" : "OK");
    std::printf("EXL3 n-gram parity: %s\n", g_bad ? "FAILED" : "OK");
    return g_bad ? 1 : 0;
}
