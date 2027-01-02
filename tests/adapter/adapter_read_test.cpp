// tests/adapter/adapter_read_test.cpp - the adapter readers on files written here (no model, no GPU).
//   1. one adapter as PEFT and as GGUF: the products B A of both equal the ones it was made from, through fused tensors that
//      feed several places, another order of heads, every expert's own factors, one-hot inputs, 16-bit and Q8_0 types;
//   2. several files at one place, scales, layer ranges, control vectors in both modes;
//   3. what is refused, and the line it is refused with;
//   4. damaged files: every truncation of the headers and random changes to them end in an error or a sound adapter.
#include "basalt/adapter/adapter.hpp"

#include "basalt/artifact/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace ad = basalt::adapter;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++g_fail;
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
}

std::mt19937 rng(7);
using Mat = std::vector<double>;   // row major

Mat random(int rows, int cols) {
    Mat m((size_t) rows * cols);
    // eighths: exact in every type a file may use
    for (double& v : m) v = (double) ((int) (rng() % 65) - 32) / 8.0;
    return m;
}

fs::path dir() {
    static const fs::path d = [] {
        const fs::path p = fs::temp_directory_path() / ("adapter_read_test_" + std::to_string(std::random_device{}()));
        fs::create_directories(p);
        return p;
    }();
    return d;
}
void write(const fs::path& p, const std::string& bytes) { std::ofstream(p, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size()); }

template <class V> void put(std::string& b, V v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); }
void put_str(std::string& b, const std::string& s) { put<uint64_t>(b, s.size()); b += s; }

uint16_t half(float v) {   // of an eighth between -4 and 4
    if (v == 0) return 0;
    int e;
    const float m = std::frexp(std::fabs(v), &e);
    return (uint16_t) ((v < 0 ? 0x8000 : 0) | ((e + 14) << 10) | (int) ((m * 2 - 1) * 1024));
}
enum : int { F32 = 0, F16 = 1, Q8 = 8, BF16 = 30 };   // ggml's numbers
std::string values(const std::vector<double>& v, int type) {
    std::string b;
    if (type == Q8) {   // blocks of 32: the scale 1/8 holds an eighth exactly
        for (size_t i = 0; i < v.size(); i += 32) {
            put<uint16_t>(b, half(0.125f));
            for (size_t k = 0; k < 32; ++k) b += (char) (int8_t) std::lround(v[i + k] * 8);
        }
        return b;
    }
    for (double x : v) {
        const float f = (float) x;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if (type == F32) put(b, f);
        else put<uint16_t>(b, type == F16 ? half(f) : (uint16_t) (u >> 16));
    }
    return b;
}

struct T {
    std::string name;
    std::vector<uint64_t> dims;   // GGUF order for a GGUF file, outermost first for safetensors
    std::vector<double> v;
    int type = F32;
};
using Meta = std::vector<std::pair<std::string, std::string>>;

std::string gguf(const std::vector<T>& ts, const Meta& text, double alpha = 0, size_t* header = nullptr, const std::string& alpha_key = "adapter.lora.alpha") {
    std::string b, data;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, text.size() + (alpha != 0));
    for (const auto& [k, v] : text) { put_str(b, k); put<uint32_t>(b, 8); put_str(b, v); }
    if (alpha != 0) { put_str(b, alpha_key); put<uint32_t>(b, 6); put<float>(b, (float) alpha); }
    for (const T& t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, (uint32_t) t.dims.size());
        for (uint64_t d : t.dims) put<uint64_t>(b, d);
        put<uint32_t>(b, (uint32_t) t.type);
        put<uint64_t>(b, data.size());
        data += values(t.v, t.type);
        data.resize((data.size() + 31) / 32 * 32);
    }
    if (header) *header = b.size();
    b.resize((b.size() + 31) / 32 * 32);
    return b + data;
}
std::string safetensors(const std::vector<T>& ts, size_t* header = nullptr) {
    std::string h = "{\"__metadata__\":{\"format\":\"pt\"}", data;
    for (const T& t : ts) {
        const std::string raw = values(t.v, t.type);
        h += ",\"" + t.name + "\":{\"dtype\":\"" + (t.type == F32 ? "F32" : t.type == F16 ? "F16" : "BF16") + "\",\"shape\":[";
        for (size_t i = 0; i < t.dims.size(); ++i) h += (i ? "," : "") + std::to_string(t.dims[i]);
        h += "],\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + raw.size()) + "]}";
        data += raw;
    }
    h += "}";
    std::string b;
    put<uint64_t>(b, h.size());
    if (header) *header = 8 + h.size();
    return b + h + data;
}

const Meta kLora = {{"general.architecture", "toy"}, {"general.type", "adapter"}, {"adapter.type", "lora"}};

// ---- a toy model: two products read from one fused GGUF tensor, the second with its blocks in another order; experts; an
// embedding; a head outside the layers; a residual stream
constexpr int H = 24, Q = 16, Z = 12, F = 8, E = 5, V = 64;
enum { kQkv, kZ, kDown, kEmbed, kHead, kResidual, kOut, kPlaces };
ad::Places toy() {
    ad::Places p;
    p.archs = {"toy"};
    p.list.resize(kPlaces);
    const std::vector<int> order{0, 2, 1, 3};
    using K = ad::Place::Kind;
    p.list[kQkv] = {K::Product, 1, H, Q, 0, {{"blk.1.fused.weight", Q + Z, 0, Q, 0, {}, {}}}, {{"layers.1.attn.q", 0, 0, 0, 0, {}, {}}}};
    p.list[kZ] = {K::Product, 1, H, Z, 0, {{"blk.1.fused.weight", Q + Z, Q, Z, 0, {}, {}}}, {{"layers.1.attn.z", 0, 0, 0, 0, {}, {0, Z / 4, order}}}};
    p.list[kDown] = {K::Product, 2, F, H, E, {{"blk.2.down_exps.weight", 0, 0, 0, 0, {}, {}}}, {{"layers.2.mlp.experts.down_proj", 0, 0, 0, 0, {}, {}}}};
    p.list[kEmbed] = {K::Embedding, -1, V, H, 0, {{"token_embd.weight", 0, 0, 0, 0, {}, {}}}, {{"embed_tokens", 0, 0, 0, 0, {}, {}}}};
    p.list[kHead] = {K::Product, -1, H, V, 0, {{"output.weight", 0, 0, 0, 0, {}, {}}}, {{"lm_head", 0, 0, 0, 0, {}, {}}}};
    p.list[kResidual] = {K::Residual, 2, H, H, 0, {}, {}};
    p.list[kOut] = {K::Product, 1, Z, H, 0, {{"blk.1.out.weight", 0, 0, 0, 0, {}, {}}}, {{"layers.1.attn.out", 0, 0, 0, 0, {0, Z / 4, order}, {}}}};
    return p;
}

double at(const std::vector<uint8_t>& raw, ad::Num type, size_t i) {
    if (type == ad::Num::F32) { float v; std::memcpy(&v, raw.data() + i * 4, 4); return v; }
    uint16_t v;
    std::memcpy(&v, raw.data() + i * 2, 2);
    return type == ad::Num::F16 ? basalt::fp16_to_fp32(v) : basalt::bf16_to_fp32(v);
}
/// scale B A of one place (of one expert), [out][in].
Mat product(const ad::Factors& f, const ad::Place& p, int e = 0) {
    Mat m((size_t) p.out * p.in);
    for (int r = 0; r < f.rank; ++r)
        for (int j = 0; j < p.out; ++j)
            for (int i = 0; i < p.in; ++i)
                m[(size_t) j * p.in + i] += (double) f.scale * at(f.b, f.type, ((size_t) e * f.rank + r) * p.out + j) *
                                            at(f.a, f.type, ((size_t) e * f.rank + r) * p.in + i);
    return m;
}
/// scale B [out][r] times A [r][in].
Mat times(const Mat& b, const Mat& a, int out, int r, int in, double scale) {
    Mat m((size_t) out * in);
    for (int j = 0; j < out; ++j)
        for (int k = 0; k < r; ++k)
            for (int i = 0; i < in; ++i) m[(size_t) j * in + i] += scale * b[(size_t) j * r + k] * a[(size_t) k * in + i];
    return m;
}
bool close_to(const Mat& a, const Mat& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs(a[i] - b[i]) <= 1e-5 * (1 + std::fabs(b[i])))) return false;
    return true;
}
Mat transposed(const Mat& m, int rows, int cols) {
    Mat t(m.size());
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) t[(size_t) j * rows + i] = m[(size_t) i * cols + j];
    return t;
}
std::vector<int> z_order() {   // the PEFT file's index of each of the pack's Z values
    std::vector<int> o;
    for (int b : {0, 2, 1, 3})
        for (int i = 0; i < Z / 4; ++i) o.push_back(b * (Z / 4) + i);
    return o;
}

std::vector<ad::File> files(const std::string& path, float scale = 1.0f, int first = -1, int last = -1, const std::string& mode = "") {
    std::vector<ad::File> v(1);
    v[0].path = path;
    v[0].scale = scale;
    v[0].first_layer = first;
    v[0].last_layer = last;
    v[0].mode = mode;
    return v;
}
std::vector<ad::File> joined(const std::vector<std::vector<ad::File>>& lists) {
    std::vector<ad::File> v;
    for (const auto& l : lists) v.insert(v.end(), l.begin(), l.end());
    return v;
}

void refused(const std::string& what, const std::vector<ad::File>& from, const std::string& why, uint64_t room = 1 << 20) {
    ad::Adapter a;
    std::string err;
    if (ad::read(from, toy(), room, a, err)) err = "(read)";
    const bool ok = err.find(why) != std::string::npos && err.find('\n') == std::string::npos;
    check(ok, "refused: " + what);
    if (!ok) std::printf("      got: %s\n", err.c_str());
}

const std::string kConfig = R"({"peft_type":"LORA","r":2,"lora_alpha":6,"bias":"none","target_modules":["q"],"init_lora_weights":true,
 "use_dora":false,"use_rslora":false,"target_parameters":["model.layers.2.mlp.experts.down_proj"]})";
fs::path peft(const std::string& name, const std::vector<T>& ts, const std::string& config = kConfig) {
    const fs::path d = dir() / name;
    fs::create_directories(d);
    write(d / "adapter_model.safetensors", safetensors(ts));
    write(d / "adapter_config.json", config);
    return d;
}

/// Reads damaged copies of `whole`: each must end in an error or in an adapter whose sizes agree with its places.
void damage(const char* what, const std::string& whole, size_t header, const std::function<std::string(const std::string&)>& store) {
    const ad::Places places = toy();
    size_t read = 0, tried = 0;
    bool sound = true;
    const auto run = [&](const std::string& bytes) {
        const std::string path = store(bytes);
        ad::Adapter a;
        std::string err, merr;
        ad::Cost n;
        ++tried;
        const bool ok = ad::read(files(path), places, 1 << 20, a, err);
        if (ad::measure(files(path), places, n, merr) && ok) sound &= n.dense + n.experts >= a.bytes();
        if (!ok) { sound &= !err.empty(); return; }
        ++read;
        for (const ad::Factors& f : a.at) {
            const ad::Place& p = places.list[(size_t) f.place];
            const size_t u = f.type == ad::Num::F32 ? 4 : 2, e = (size_t) std::max(p.experts, 1);
            sound &= f.rank <= ad::kMaxRank && f.a.size() == e * f.rank * p.in * u && f.b.size() == e * f.rank * p.out * u;
        }
    };
    for (size_t n = 0; n < header; ++n) run(whole.substr(0, n));
    const size_t cut = read;
    for (int i = 0; i < 4000; ++i) {
        std::string b = whole;
        for (int k = 1 + (int) (rng() % 3); k > 0; --k) {
            const size_t p = rng() % header;
            switch (rng() % 4) {
                case 0: b[p] = (char) rng(); break;
                case 1: b[p] = (char) (b[p] ^ (1 << (rng() % 8))); break;
                case 2: b[p] = (char) 0xff; break;
                default: for (size_t q = p; q < std::min(p + 8, header); ++q) b[q] = (char) (rng() % 2 ? 0xff : 0); break;
            }
        }
        run(b);
    }
    check(cut == 0, std::string(what) + ": no truncated header is read");
    check(sound, std::string(what) + ": " + std::to_string(tried) + " damaged files, " + std::to_string(read) + " still sound");
}

}  // namespace

int main() {
    std::printf("adapter_read_test\n");
    const ad::Places places = toy();
    std::string err;

    // ---- 1. one adapter, two formats
    constexpr int R = 2;
    const double scale = 6.0 / R;
    const Mat aq = random(R, H), bq = random(Q, R), az = random(R, H), bz = random(Z, R), ao = random(R, Z), bo = random(H, R),
              ah = random(R, H), bh = random(V, R), av = random(R, V), bv = random(H, R);
    std::vector<Mat> ae, be;
    for (int e = 0; e < E; ++e) { ae.push_back(random(R, F)); be.push_back(random(H, R)); }
    Mat peft_ae((size_t) E * R * F), peft_be((size_t) H * R * E), gg_ae, gg_be;
    for (int e = 0; e < E; ++e) {
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < F; ++i) peft_ae[((size_t) e * R + r) * F + i] = ae[e][(size_t) r * F + i];
            for (int j = 0; j < H; ++j) peft_be[((size_t) j * R + r) * E + e] = be[e][(size_t) j * R + r];
        }
        gg_ae.insert(gg_ae.end(), ae[e].begin(), ae[e].end());
        gg_be.insert(gg_be.end(), be[e].begin(), be[e].end());
    }
    const std::string m = "base_model.model.model.", lm = "base_model.model.model.language_model.";
    const std::vector<T> st = {
        {lm + "layers.1.attn.q.lora_A.weight", {R, H}, aq}, {lm + "layers.1.attn.q.lora_B.weight", {Q, R}, bq, BF16},
        {lm + "layers.1.attn.z.lora_A.weight", {R, H}, az, F16}, {lm + "layers.1.attn.z.lora_B.default.weight", {Z, R}, bz},
        {m + "layers.1.attn.out.lora_A.weight", {R, Z}, ao}, {m + "layers.1.attn.out.lora_B.weight", {H, R}, bo},
        {lm + "layers.2.mlp.experts.lora_A.weight", {E * R, F}, peft_ae, BF16}, {lm + "layers.2.mlp.experts.lora_B.weight", {H, R * E}, peft_be, BF16},
        {lm + "embed_tokens.lora_embedding_A", {R, V}, av}, {lm + "embed_tokens.lora_embedding_B", {H, R}, bv},
        {"base_model.model.lm_head.lora_A.weight", {R, H}, ah}, {"base_model.model.lm_head.lora_B.weight", {V, R}, bh}};
    const fs::path pdir = peft("whole", st);

    // the GGUF: both products in one tensor of twice the rank, the second one's and the output's heads in the pack's order
    const std::vector<int> zo = z_order();
    Mat fa = aq, fb((size_t) (Q + Z) * 2 * R), ao_pack((size_t) R * Z);
    fa.insert(fa.end(), az.begin(), az.end());
    for (int j = 0; j < Q; ++j) for (int r = 0; r < R; ++r) fb[(size_t) j * 2 * R + r] = bq[(size_t) j * R + r];
    for (int j = 0; j < Z; ++j) for (int r = 0; r < R; ++r) fb[(size_t) (Q + j) * 2 * R + R + r] = bz[(size_t) zo[(size_t) j] * R + r];
    for (int i = 0; i < Z; ++i) for (int r = 0; r < R; ++r) ao_pack[(size_t) r * Z + i] = ao[(size_t) r * Z + zo[(size_t) i]];
    for (double& v : fb) v *= 2;   // alpha / rank halves with the doubled rank
    const std::vector<T> gg = {
        {"blk.1.fused.weight.lora_a", {H, 2 * R}, fa}, {"blk.1.fused.weight.lora_b", {2 * R, Q + Z}, fb, BF16},
        {"blk.1.out.weight.lora_a", {Z, R}, ao_pack, F16}, {"blk.1.out.weight.lora_b", {R, H}, bo},
        {"blk.2.down_exps.weight.lora_a", {F, R, E}, gg_ae, F16}, {"blk.2.down_exps.weight.lora_b", {R, H, E}, gg_be, F16},
        {"token_embd.weight.lora_a", {R, V}, transposed(av, R, V)}, {"token_embd.weight.lora_b", {R, H}, bv},
        {"output.weight.lora_a", {H, R}, ah}, {"output.weight.lora_b", {R, V}, bh, BF16}};
    write(dir() / "whole.gguf", gguf(gg, kLora, 6.0));

    std::map<int, Mat> want;
    want[kQkv] = times(bq, aq, Q, R, H, scale);
    Mat bz_pack((size_t) Z * R);
    for (int j = 0; j < Z; ++j) for (int r = 0; r < R; ++r) bz_pack[(size_t) j * R + r] = bz[(size_t) zo[(size_t) j] * R + r];
    want[kZ] = times(bz_pack, az, Z, R, H, scale);
    want[kOut] = times(bo, ao_pack, H, R, Z, scale);
    want[kHead] = times(bh, ah, V, R, H, scale);
    want[kEmbed] = times(bv, av, H, R, V, scale);
    for (const auto& [what, path] : std::vector<std::pair<std::string, fs::path>>{
             {"PEFT", pdir}, {"PEFT by its file", pdir / "adapter_model.safetensors"}, {"GGUF", dir() / "whole.gguf"}}) {
        ad::Adapter a;
        ad::Cost bytes;
        const bool ok = ad::read(files(path.string()), places, 1 << 20, a, err);
        check(ok, what + ": read");
        if (!ok) { std::printf("      %s\n", err.c_str()); continue; }
        check(a.at.size() == 6 && a.id != 0, what + ": every place once, an id");
        const bool fused = what == "GGUF";
        check(ad::measure(files(path.string()), places, bytes, err) && (fused ? bytes.dense + bytes.experts > a.bytes() : bytes.dense + bytes.experts == a.bytes()),
              what + (fused ? ": less than its headers give, without the ranks of the other part" : ": the size its headers give is the size it takes"));
        check(std::all_of(a.at.begin(), a.at.end(), [](const ad::Factors& f) { return f.rank == 2; }), what + ": rank 2 everywhere");
        for (const ad::Factors& f : a.at) {
            if (f.place == kDown) {
                bool all = f.type != ad::Num::F32;
                for (int e = 0; e < E; ++e) all &= close_to(product(f, places.list[kDown], e), times(be[(size_t) e], ae[(size_t) e], H, R, F, scale));
                check(all, what + ": every expert's product, in the file's 16 bits");
                bool cpu = true;
                for (int e = 0; e < E; ++e) {
                    const Mat m = product(f, places.list[kDown], e), h = random(1, F);
                    std::vector<float> hf(h.begin(), h.end()), y((size_t) H, 1.0f);
                    ad::add_expert(f, places.list[kDown], e, hf.data(), y.data());
                    for (int j = 0; j < H; ++j) {
                        double exact = 1.0, size = 1.0;
                        for (int i = 0; i < F; ++i) {
                            exact += m[(size_t) j * F + i] * hf[(size_t) i];
                            size += std::fabs(m[(size_t) j * F + i] * hf[(size_t) i]);
                        }
                        cpu &= std::fabs(y[(size_t) j] - exact) <= 1e-5 * size;
                    }
                }
                check(cpu, what + ": the CPU's step for an expert");
            } else {
                check(f.type == ad::Num::F32 && close_to(product(f, places.list[(size_t) f.place]), want[f.place]),
                      what + ": place " + std::to_string(f.place) + "'s product");
            }
        }
    }
    {   // Q8_0, and a file that states no alpha
        ad::Places wide = toy();
        wide.list[kHead].in = 32;
        const Mat a32 = random(R, 32), b32 = random(V, 32);
        const Mat a_r32 = random(32, 32);
        write(dir() / "q8.gguf", gguf({{"output.weight.lora_a", {32, 32}, a_r32, Q8}, {"output.weight.lora_b", {32, V}, b32, Q8}}, kLora));
        ad::Adapter a;
        ad::Cost bytes;
        const std::string p = (dir() / "q8.gguf").string();
        const bool ok = ad::read(files(p), wide, 1 << 20, a, err) && a.at.size() == 1;
        check(ok && a.at[0].type == ad::Num::F32 && a.at[0].scale == 1.0f && close_to(product(a.at[0], wide.list[kHead]), times(b32, a_r32, V, 32, 32, 1.0)),
              "Q8_0 factors, widened; no alpha: the user's scale alone");
        check(ad::measure(files(p), wide, bytes, err) && bytes.dense + bytes.experts == a.bytes(), "Q8_0: the size its headers give is the size it takes");
        write(dir() / "other_key.gguf", gguf({{"output.weight.lora_a", {32, R}, a32}, {"output.weight.lora_b", {R, V}, bh}}, kLora, 6.0, nullptr, "adapter.lora_alpha"));
        check(ad::read(files((dir() / "other_key.gguf").string()), wide, 1 << 20, a, err) && a.at[0].scale == 1.0f, "alpha under another key is not read, as in llama.cpp");
    }
    {   // 16-bit dense factors stay 16-bit when both sides share the type; FP32 and mixed types widen to FP32; sums widen to FP32
        const std::vector<T> bf_st = {
            {lm + "layers.1.attn.q.lora_A.weight", {R, H}, aq, BF16}, {lm + "layers.1.attn.q.lora_B.weight", {Q, R}, bq, BF16},
            {m + "layers.1.attn.out.lora_A.weight", {R, Z}, ao, F16}, {m + "layers.1.attn.out.lora_B.weight", {H, R}, bo, F16},
            {"base_model.model.lm_head.lora_A.weight", {R, H}, ah, F32}, {"base_model.model.lm_head.lora_B.weight", {V, R}, bh, F32}};
        const fs::path bdir = peft("dense16", bf_st);
        ad::Adapter a, sum;
        ad::Cost c, slab_c;
        const bool ok = ad::read(files(bdir.string()), places, 1 << 20, a, err) && a.at.size() == 3;
        bool types_ok = ok;
        for (const ad::Factors& f : a.at) {
            const ad::Num want_t = f.place == kQkv ? ad::Num::BF16 : f.place == kOut ? ad::Num::F16 : ad::Num::F32;
            types_ok &= f.type == want_t && close_to(product(f, places.list[(size_t) f.place]), want[f.place]);
        }
        check(types_ok, "dense PEFT: BF16 and F16 stay 16-bit, F32 stays F32");
        check(ad::measure(files(bdir.string()), places, c, err) && c.dense == a.bytes() && c.experts == 0,
              "dense PEFT 16-bit: measure matches stored bytes");
        const std::vector<ad::Named> one_named = {{"", files(bdir.string())}};
        check(ad::cost(places, one_named, slab_c, err) && slab_c.dense == 2560 && slab_c.experts == 0 && slab_c.rank == R,
              "dense PEFT 16-bit: planner cost matches aligned slab and table");
        const std::vector<T> bf_f32_st = {
            {lm + "layers.1.attn.q.lora_A.weight", {R, H}, aq, F32}, {lm + "layers.1.attn.q.lora_B.weight", {Q, R}, bq, F32},
            {m + "layers.1.attn.out.lora_A.weight", {R, Z}, ao, F32}, {m + "layers.1.attn.out.lora_B.weight", {H, R}, bo, F32},
            {"base_model.model.lm_head.lora_A.weight", {R, H}, ah, F32}, {"base_model.model.lm_head.lora_B.weight", {V, R}, bh, F32}};
        ad::Adapter a32;
        check(ad::read(files(peft("dense32", bf_f32_st).string()), places, 1 << 20, a32, err) && a32.id != a.id,
              "dense PEFT: 16-bit and F32 storage get distinct ids");
        const std::vector<T> mix_st = {
            {lm + "layers.1.attn.q.lora_A.weight", {R, H}, aq, BF16}, {lm + "layers.1.attn.q.lora_B.weight", {Q, R}, bq, F16},
            {m + "layers.1.attn.out.lora_A.weight", {R, Z}, ao, BF16}, {m + "layers.1.attn.out.lora_B.weight", {H, R}, bo, F32}};
        ad::Adapter mix;
        bool mix_ok = ad::read(files(peft("dense_mix", mix_st).string()), places, 1 << 20, mix, err) && mix.at.size() == 2;
        for (const ad::Factors& f : mix.at) mix_ok &= f.type == ad::Num::F32 && close_to(product(f, places.list[(size_t) f.place]), want[f.place]);
        check(mix_ok, "dense PEFT mixed A/B types (BF16/F16, BF16/F32) widen to F32");
        Mat fb_neg0 = fb;
        for (double& v : fb_neg0)
            if (v == 0.0) v = -0.0;
        const std::vector<T> bf_gg = {
            {"blk.1.fused.weight.lora_a", {H, 2 * R}, fa, BF16}, {"blk.1.fused.weight.lora_b", {2 * R, Q + Z}, fb_neg0, BF16}};
        write(dir() / "fused_bf16.gguf", gguf(bf_gg, kLora, 6.0));
        ad::Adapter g16;
        const bool gok = ad::read(files((dir() / "fused_bf16.gguf").string()), places, 1 << 20, g16, err) && g16.at.size() == 2 &&
                         std::all_of(g16.at.begin(), g16.at.end(), [&](const ad::Factors& f) {
                             return f.type == ad::Num::BF16 && f.rank == R && close_to(product(f, places.list[(size_t) f.place]), want[f.place]);
                         });
        check(gok, "dense GGUF fused BF16: keeps BF16 and drops idle +/-0 ranks");
        bool sum_ok = ad::read(joined({files(bdir.string(), 1.5f), files(bdir.string(), -0.5f)}), places, 1 << 20, sum, err) &&
                      sum.at.size() == 3;
        for (const ad::Factors& f : sum.at)
            sum_ok &= f.type == ad::Num::F32 && f.rank == 2 * R && close_to(product(f, places.list[(size_t) f.place]), want[f.place]);
        check(sum_ok, "summed 16-bit dense steps widen to F32 with signed scales");
    }

    // Both readers preserve high-rank factors and their alpha/rank scaling, including the limit.
    for (int rank : {257, 280, 304, ad::kMaxRank}) {
        const Mat ha = random(rank, H), hb = random(V, rank);
        const double alpha = 2.0 * rank;
        const std::string stem = "high_" + std::to_string(rank);
        const auto gg = dir() / (stem + ".gguf");
        write(gg, gguf({{"output.weight.lora_a", {H, (uint64_t) rank}, ha, BF16},
                       {"output.weight.lora_b", {(uint64_t) rank, V}, hb, BF16}}, kLora, alpha));
        const auto pf = peft(stem, {{"base_model.model.lm_head.lora_A.weight", {(uint64_t) rank, H}, ha, BF16},
                                    {"base_model.model.lm_head.lora_B.weight", {V, (uint64_t) rank}, hb, BF16}},
                             "{\"peft_type\":\"LORA\",\"r\":" + std::to_string(rank) +
                             ",\"lora_alpha\":" + std::to_string(alpha) + "}");
        for (const auto& path : {gg, pf}) {
            ad::Adapter a;
            ad::Cost measured;
            const bool ok = ad::read(files(path.string()), places, 1 << 24, a, err) && a.at.size() == 1;
            check(ok && a.at[0].rank == rank && a.at[0].type == ad::Num::BF16 &&
                  close_to(product(a.at[0], places.list[kHead]), times(hb, ha, V, rank, H, 2.0)),
                  stem + " " + path.extension().string() + ": exact product and scale");
            check(ok && ad::measure(files(path.string()), places, measured, err) && measured.dense == a.bytes(),
                  stem + ": measure matches payload");
        }
        if (rank == 280) {
            ad::Adapter sum;
            check(!ad::read(joined({files(gg.string()), files(gg.string())}), places, 1 << 24, sum, err) &&
                  err.find("at most " + std::to_string(ad::kMaxRank)) != std::string::npos,
                  "stacked high ranks still respect the combined limit");
        }
    }

    // ---- 2. sums, scales, layers, vectors
    {
        ad::Adapter none;
        ad::Cost held{1, 1, 1};
        none.id = 7;
        check(ad::read({}, places, 0, none, err) && none.id == 0 && none.at.empty() && ad::measure({}, places, held, err) && held.dense + held.experts == 0,
              "no files: the base model, and not a byte");
        ad::Adapter one, again, two, range;
        const std::string g = (dir() / "whole.gguf").string();
        check(ad::read(files(g), places, 1 << 20, one, err) && ad::read(files(g), places, 1 << 20, again, err) && one.id == again.id, "the same file, the same id");
        check(ad::read(files(g, 0.5f), places, 1 << 20, again, err) && one.id != again.id, "another scale, another id");
        check(ad::read(joined({files(g, 0.5f), files(pdir.string(), 2.0f)}), places, 1 << 20, two, err), "a GGUF and a PEFT file together");
        bool sum = two.at.size() == 6;
        for (const ad::Factors& f : two.at)
            for (int e = 0; e < std::max(places.list[(size_t) f.place].experts, 1); ++e) {
                Mat w = f.place == kDown ? times(be[(size_t) e], ae[(size_t) e], H, R, F, scale) : want[f.place];
                for (double& v : w) v *= 2.5;
                sum &= close_to(product(f, places.list[(size_t) f.place], e), w);
            }
        check(sum, "their sum at every place, each by its scale");
        ad::Adapter cancelled;
        bool zero = ad::read(joined({files(g), files(pdir.string(), -1.0f)}), places, 1 << 20, cancelled, err) &&
                    cancelled.at.size() == 6;
        for (const ad::Factors& f : cancelled.at) {
            const auto& place = places.list[(size_t) f.place];
            for (int e = 0; e < std::max(place.experts, 1); ++e) {
                const Mat delta = product(f, place, e);
                zero &= !delta.empty() && close_to(delta, Mat(delta.size(), 0.0));
            }
        }
        check(zero, "equal GGUF and PEFT updates with opposite scales cancel at every place");
        check(ad::read(files(g, 1.0f, 2, 2), places, 1 << 20, range, err) && range.at.size() == 1 && range.at[0].place == kDown, "layers 2-2 keeps layer 2");

        Mat d = random(1, H);
        double len = 0;
        for (double v : d) len += v * v;
        for (double& v : d) v = (float) (v / std::sqrt(len) * 2.0);   // a direction of length 2
        write(dir() / "v.gguf", gguf({{"direction.2", {H}, d}}, {{"general.architecture", "controlvector"}}));
        const std::string v = (dir() / "v.gguf").string();
        ad::Adapter p, add;
        bool ok = ad::read(files(v, 0.5f, -1, -1, "project"), places, 1 << 20, p, err) && p.at.size() == 1 && p.at[0].rank == 1;
        if (ok) {
            const Mat got = product(p.at[0], places.list[kResidual]);
            for (size_t j = 0; j < H; ++j) for (size_t i = 0; i < H; ++i) ok &= std::fabs(got[j * H + i] + d[j] * d[i] / 4.0) < 1e-6;
        }
        check(ok, "project: -s v v^T, v at length 1, s its length by the scale");
        ok = ad::read(files(v, 0.5f, -1, -1, "add"), places, 1 << 20, add, err) && add.at.size() == 1 && add.at[0].rank == 0 && add.at[0].bias.size() == H;
        for (size_t j = 0; ok && j < H; ++j) ok = add.at[0].bias[j] == (float) (0.5 * d[j]);
        check(ok, "add: the direction by the scale, no factors");
        check(ad::read(joined({files(v, 0.5f, -1, -1, "add"), files(v, 1.0f, -1, -1, "project"), files(g)}), places, 1 << 20, add, err) && add.at.size() == 7, "vectors and a LoRA together");
        write(dir() / "hint.gguf", gguf({{"direction.2", {H}, d}}, {{"general.architecture", "controlvector"}, {"controlvector.mode_hint", "project"}}));
        check(ad::read(files((dir() / "hint.gguf").string()), places, 1 << 20, p, err) && p.at[0].rank == 1, "a vector that states its mode");
        write(dir() / "toy.gguf", gguf({{"direction.2", {H}, d}}, {{"general.architecture", "controlvector"}, {"controlvector.model_hint", "toy"}}));
        check(ad::read(files((dir() / "toy.gguf").string(), 1.0f, -1, -1, "add"), places, 1 << 20, p, err), "a vector that names this model");
        write(dir() / "other.gguf", gguf({{"direction.2", {H}, d}}, {{"general.architecture", "controlvector"}, {"controlvector.model_hint", "other"}}));
        refused("a vector that names another model", files((dir() / "other.gguf").string(), 1.0f, -1, -1, "add"), "made for another model (other)");
        write(dir() / "pad.gguf", gguf({{"direction.2", {H, 1, 1, 1}, d}}, {{"general.architecture", "controlvector"}}));
        ok = ad::read(files((dir() / "pad.gguf").string(), 0.5f, -1, -1, "add"), places, 1 << 20, add, err) && add.at.size() == 1 && add.at[0].bias.size() == H;
        for (size_t j = 0; ok && j < H; ++j) ok = add.at[0].bias[j] == (float) (0.5 * d[j]);
        check(ok, "a direction stored with unit dims after its width reads as one direction");

        refused("a vector without a mode", files(v), "needs mode=add or mode=project");
        refused("a mode on a LoRA", files(g, 1.0f, -1, -1, "add"), "mode is for control vectors");
        refused("a projection of strength 20", files(v, 10.0f, -1, -1, "project"), "has strength 20");
        refused("a scale of 0", files(g, 0.0f), "a scale of 0");
        refused("layers it does not touch", files(g, 1.0f, 7, 9), "nothing in it for the layers");
        refused("more memory than there is", files(g), "MiB there is room for", 100);
        write(dir() / "zero.gguf", gguf({{"direction.2", {H}, Mat(H, 0.0)}}, {{"general.architecture", "controlvector"}}));
        refused("a direction of zeros", files((dir() / "zero.gguf").string(), 1.0f, -1, -1, "project"), "direction.2 is zero");
        Mat across = d;   // a second one across the first, half as long
        across.resize(2 * H, 0.0);
        across[H] = (float) (d[1] / 2), across[H + 1] = (float) (-d[0] / 2);
        const double l2 = across[H] * across[H] + across[H + 1] * across[H + 1];
        write(dir() / "two.gguf", gguf({{"direction.2", {H, 2}, across}}, {{"general.architecture", "controlvector"}}));
        ok = ad::read(files((dir() / "two.gguf").string(), 1.0f, -1, -1, "project"), places, 1 << 20, p, err) && p.at.size() == 1 && p.at[0].rank == 2;
        if (ok) {
            const Mat got = product(p.at[0], places.list[kResidual]);
            for (size_t j = 0; j < H; ++j)
                for (size_t i = 0; i < H; ++i) ok &= std::fabs(got[j * H + i] + d[j] * d[i] / 2.0 + across[H + j] * across[H + i] / std::sqrt(l2)) < 1e-6;
        }
        check(ok, "project: two directions, each by its own length");
        {
            auto wide = places;
            wide.list[kResidual] = {ad::Place::Kind::Residual, 2, 257, 257, 0, {}, {}};
            const auto path = dir() / "directions.gguf";
            const auto projection = files(path.string(), 1.0f, -1, -1, "project");
            for (int count : {256, 257}) {
                Mat axes(257 * count, 0.0);
                for (int i = 0; i < count; ++i) axes[i * 258] = 1.0;
                write(path, gguf({{"direction.2", {257, (uint64_t) count}, axes}}, {{"general.architecture", "controlvector"}}));
                const bool read = ad::read(projection, wide, 4 << 20, p, err);
                if (count == 256) {
                    check(read && p.at.size() == 1 && p.at[0].rank == 256, "project: 256 directions");
                    check(!ad::read(joined({projection, projection}), wide, 4 << 20, p, err) &&
                          err.find("at most 256") != std::string::npos, "project: cap stacked directions at 256");
                } else check(!read && err.find("257 directions") != std::string::npos, "project: refuse 257 directions");
            }
        }
        refused("two directions to add", files((dir() / "two.gguf").string(), 1.0f, -1, -1, "add"), "take mode=project");
        write(dir() / "skew.gguf", gguf({{"direction.2", {H, 4}, random(4, H)}}, {{"general.architecture", "controlvector"}}));
        refused("directions that lean on each other", files((dir() / "skew.gguf").string(), 0.1f, -1, -1, "project"), "not at right angles");
        write(dir() / "cube.gguf", gguf({{"direction.2", {H, 2, 2}, random(4, H)}}, {{"general.architecture", "controlvector"}}));
        refused("a direction of three dims", files((dir() / "cube.gguf").string(), 0.1f, -1, -1, "project"), "3 dims, a direction has 1 or 2");

        // coexisting narrow (H) and joint (4*H) residual places on the same layer
        ad::Places joint_places = places;
        const int kJointResidual = (int) joint_places.list.size();
        joint_places.list.push_back({ad::Place::Kind::Residual, 2, 4 * H, 4 * H, 0, {}, {}});
        Mat j0(4 * H, 0.0), j1(4 * H, 0.0);
        j0[0] = 1.0;
        j1[4 * H - 1] = 1.0;
        Mat jboth = j0;
        jboth.insert(jboth.end(), j1.begin(), j1.end());
        const std::string jpath = (dir() / "joint.gguf").string();
        write(jpath, gguf({{"direction.2", {4 * H, 2}, jboth}}, {{"general.architecture", "controlvector"}, {"controlvector.mode_hint", "project"}}));
        ad::Adapter nar, jnt, both;
        check(ad::read(files(v, 0.5f, -1, -1, "add"), joint_places, 1 << 20, nar, err) && nar.at.size() == 1 && nar.at[0].place == kResidual,
              "coexisting residual places: narrow vector targets narrow place");
        check(ad::read(files(jpath), joint_places, 1 << 20, jnt, err) && jnt.at.size() == 1 && jnt.at[0].place == kJointResidual && jnt.at[0].rank == 2,
              "coexisting residual places: joint vector targets joint place");
        check(ad::read(joined({files(v, 0.5f, -1, -1, "add"), files(jpath)}), joint_places, 1 << 20, both, err) && both.at.size() == 2 &&
                  both.at[0].place == kResidual && both.at[1].place == kJointResidual,
              "coexisting residual places: narrow and joint vectors coexist in one adapter");
        const std::string badw = (dir() / "badw.gguf").string();
        write(badw, gguf({{"direction.2", {2 * H}, Mat(2 * H, 1.0)}}, {{"general.architecture", "controlvector"}}));
        check(!ad::read(files(badw, 1.0f, -1, -1, "add"), joint_places, 1 << 20, jnt, err) &&
                  err.find("made for another model") != std::string::npos,
              "coexisting residual places: mismatched width still refused");
    }

    // ---- 3. refusals
    refused("no such file", files((dir() / "none.gguf").string()), "cannot open");
    refused("a pickle", files((dir() / "adapter_model.bin").string()), "neither a .gguf file nor a directory");
    write(dir() / "m.gguf", "not a gguf file, but long enough");
    refused("another file by the name", files((dir() / "m.gguf").string()), "not a GGUF file");
    const auto bad = [&](const std::string& what, const std::vector<T>& ts, const std::string& why, const Meta& meta = kLora) {
        write(dir() / "bad.gguf", gguf(ts, meta, 1.0));
        refused(what, files((dir() / "bad.gguf").string()), why);
    };
    const T la{"output.weight.lora_a", {H, R}, ah}, lb{"output.weight.lora_b", {R, V}, bh};
    bad("another model's architecture", {la, lb}, "made for another model (other)", {{"general.architecture", "other"}, {"general.type", "adapter"}, {"adapter.type", "lora"}});
    bad("a model file", {la, lb}, "neither a LoRA adapter", {{"general.architecture", "toy"}});
    bad("one factor alone", {la}, "one factor of two");
    bad("a target without a place", {{"blk.1.hc_attn_up.weight.lora_a", {H, R}, ah}, {"blk.1.hc_attn_up.weight.lora_b", {R, V}, bh}}, "blk.1.hc_attn_up.weight is not supported");
    bad("another width", {{"output.weight.lora_a", {Q, R}, bq}, lb}, "made for another model (16 wide, this model's is 24)");
    bad("ranks that differ", {la, {"output.weight.lora_b", {1, V}, random(1, V)}}, "do not fit each other");
    bad("rank above the limit", {{"output.weight.lora_a", {H, ad::kMaxRank + 1}, random(ad::kMaxRank + 1, H)},
        {"output.weight.lora_b", {ad::kMaxRank + 1, V}, random(ad::kMaxRank + 1, V)}},
        "rank " + std::to_string(ad::kMaxRank + 1) + ", at most " + std::to_string(ad::kMaxRank));
    bad("a tensor that is no factor", {la, lb, {"output.bias", {V}, random(1, V)}}, "output.bias is not supported");
    bad("a name with control characters", {{"a\nb\x1b.lora_a", {H, R}, ah}, {"a\nb\x1b.lora_b", {R, V}, bh}}, "a?b? is not supported");
    {
        Mat inf = ah;
        inf[3] = HUGE_VAL;
        bad("an infinite factor", {{"output.weight.lora_a", {H, R}, inf}, lb}, "not finite");
    }
    const std::vector<T> head = {st[10], st[11]};
    const auto option = [&](const std::string& what, const std::string& json, const std::string& why, const std::vector<T>& ts) {
        refused(what, files(peft("bad", ts, json).string()), why);
    };
    const std::string base = R"({"peft_type":"LORA","r":2,"lora_alpha":6)";
    option("DoRA", base + R"(,"use_dora":true})", "use_dora is not supported", head);
    option("a new use_ option", base + R"(,"use_magic":true})", "use_magic is not supported", head);
    option("a bias", base + R"(,"bias":"all"})", "bias is not supported", head);
    option("PiSSA", base + R"(,"init_lora_weights":"pissa_niter_4"})", "init_lora_weights pissa_niter_4", head);
    option("whole modules beside the factors", base + R"(,"modules_to_save":["lm_head"]})", "modules_to_save is not supported", head);
    option("a pattern that is no path", base + R"(,"alpha_pattern":{".*head":4}})", "is not a plain module path", head);
    option("another rank than its configuration", R"({"peft_type":"LORA","r":4,"lora_alpha":6})", "differs from the r", head);
    option("another PEFT method", R"({"peft_type":"IA3"})", "peft_type is not LORA", head);
    option("the vision tower's layers", base + "}", "visual.layers.1.attn.q is not supported",
           {{"base_model.model.model.visual.layers.1.attn.q.lora_A.weight", {R, H}, aq}, {"base_model.model.model.visual.layers.1.attn.q.lora_B.weight", {Q, R}, bq}});
    option("two parameters of the experts", base + R"(,"target_parameters":["mlp.experts.down_proj","mlp.experts.up_proj"]})", "several parameters", {st[6], st[7]});
    option("experts without their parameter's name", base + "}", "mlp.experts is not supported", {st[6], st[7]});
    {
        ad::Adapter a;
        const fs::path d = peft("rs", head, base + R"(,"use_rslora":true,"alpha_pattern":{"^lm_head$":3}})");
        check(ad::read(files(d.string()), places, 1 << 20, a, err) && std::fabs(a.at[0].scale - 3.0 / std::sqrt(2.0)) < 1e-6, "rank-stabilized scale, a module's own alpha");
    }

    {   // --adapter's values
        std::vector<ad::Named> n;
        check(ad::parse("/a,b/x.gguf,scale=0.5,layers=4-44,mode=project,decode-only=1,name=tone", n, err) &&
                  ad::parse("y,decode-only=true,name=tone", n, err) &&
                  ad::parse("C:\\z=1,decode-only=0", n, err) &&
                  ad::parse("w,decode-only=false,name=plain", n, err) && n.size() == 3 &&
                  n[0].name == "tone" && n[0].decode_only && n[0].files.size() == 2 &&
                  n[0].files[0].path == "/a,b/x.gguf" && n[0].files[0].scale == 0.5f && n[0].files[0].first_layer == 4 &&
                  n[0].files[0].last_layer == 44 && n[0].files[0].mode == "project" &&
                  n[1].name.empty() && !n[1].decode_only && n[1].files[0].path == "C:\\z=1" &&
                  n[2].name == "plain" && !n[2].decode_only,
              "a file with its options, decode-only, a comma in a path, two files of one name");
        for (const char* bad : {"x,scale=", "x,scale=0", "x,scale=nan", "x,scale=1,scale=2", "x,layers=4", "x,layers=5-4",
                                "x,mode=mul", "x,decode-only=", "x,decode-only=yes", "x,decode-only=2",
                                "x,decode-only=1,decode-only=0", "x,name=", "x,name=a b", ""}) {
            std::vector<ad::Named> m;
            check(!ad::parse(bad, m, err) && m.empty(), std::string("refused: --adapter ") + bad);
        }
        std::vector<ad::Named> mismatch;
        check(ad::parse("a.gguf,decode-only=1,name=s", mismatch, err) && !ad::parse("b.gguf,name=s", mismatch, err) &&
                  err.find("decode-only must match") != std::string::npos,
              "refused: mismatched decode-only across files of one adapter");

        // decode-only residual-only validation and distinct ID derivation
        const std::string vpath = (dir() / "v.gguf").string();
        const std::string gpath = (dir() / "whole.gguf").string();
        ad::Adapter cv_add, cv_proj, lora, mixed, empty_ad;
        check(ad::read(files(vpath, 0.5f, -1, -1, "add"), places, 1 << 20, cv_add, err) &&
                  ad::validate_decode_only(cv_add, places, "cv_add", err),
              "decode-only accepts residual control vector (add)");
        check(ad::read(files(vpath, 0.5f, -1, -1, "project"), places, 1 << 20, cv_proj, err) &&
                  ad::validate_decode_only(cv_proj, places, "cv_proj", err),
              "decode-only accepts residual control vector (project)");
        const uint64_t did = ad::decode_only_id(cv_proj.id);
        check(did != 0 && did != cv_proj.id && ad::decode_only_id(cv_proj.id) == did,
              "decode-only id is non-zero, deterministic, and distinct from full adapter id");
        check(ad::read(files(gpath), places, 1 << 20, lora, err) &&
                  !ad::validate_decode_only(lora, places, "lora", err) &&
                  err.find("decode-only applies only to control vectors") != std::string::npos,
              "decode-only refuses weight/embedding LoRA");
        check(ad::read(joined({files(vpath, 0.5f, -1, -1, "add"), files(gpath)}), places, 1 << 20, mixed, err) &&
                  !ad::validate_decode_only(mixed, places, "mixed", err) &&
                  err.find("decode-only applies only to control vectors") != std::string::npos,
              "decode-only refuses mixed control vector + LoRA");
        check(!ad::validate_decode_only(empty_ad, places, "", err) &&
                  err.find("no residual factors") != std::string::npos,
              "decode-only refuses empty adapter");
        ad::Cost c_out;
        const std::vector<ad::Named> cost_ok = {{"cv", files(vpath, 0.5f, -1, -1, "project"), true}};
        const std::vector<ad::Named> cost_bad = {{"lora", files(gpath), true}};
        check(ad::cost(places, cost_ok, c_out, err) && c_out.dense > 0,
              "cost accepts decode-only control vector");
        check(!ad::cost(places, cost_bad, c_out, err) &&
                  err.find("decode-only applies only to control vectors") != std::string::npos,
              "cost refuses decode-only LoRA");
    }

    // ---- 4. damaged files; the start's lines for the few that are still sound would fill the log
    std::fflush(stderr);
    {
        const fs::path d = peft("fuzz", st);
        size_t n = 0;
        const std::string s = safetensors(st, &n);
        damage("safetensors", s, n, [&](const std::string& b) { write(d / "adapter_model.safetensors", b); return d.string(); });
        write(d / "adapter_model.safetensors", s);
        damage("adapter_config.json", kConfig, kConfig.size(), [&](const std::string& b) { write(d / "adapter_config.json", b); return d.string(); });
        const std::string g = gguf(gg, kLora, 6.0, &n);
        damage("GGUF", g, n, [&](const std::string& b) { write(dir() / "fuzz.gguf", b); return (dir() / "fuzz.gguf").string(); });
    }
    std::error_code ec;
    fs::remove_all(dir(), ec);
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
