// src/models/hy4flash/dfly_real.cpp - the drafter's block pass on the real weights against a reference's outputs: the target's last
// hidden state, the target's KV rows of layers 25, 29, .. and the expected block (vLLM's forward
// in fp32). usage: hy4flash_dfly_real DIR DFLY.safetensors HEAD.safetensors [EMBED.safetensors] [stream]
//        hy4flash_dfly_real --pack PACK.basalt DFLY.safetensors|DFLY.gguf: compare every loaded tensor with its source
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/models/hy4flash/dfly_kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "models/hy4flash/dfly_internal.hpp"
#include "models/hy4flash/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::models::hy4flash;
using basalt::core::Json;

namespace {

struct St {
    std::string path;
    std::map<std::string, DflyTensor> t;   // absolute offsets
};

bool open_st(const std::string& path, St& s, const std::string& prefix) {
    std::ifstream f(path, std::ios::binary);
    uint64_t n = 0;
    f.read((char*) &n, 8);
    std::string h(n, 0);
    f.read(h.data(), (std::streamsize) n);
    Json j;
    std::string err;
    if (!basalt::core::parse_json(h.data(), h.size(), j, err)) return false;
    s.path = path;
    for (const auto& [name, v] : j.members) {
        if (name == "__metadata__" || name.rfind(prefix, 0) != 0) continue;
        DflyTensor t;
        const Json* off = v.get("data_offsets");
        t.offset = 8 + n + off->items[0].u64();
        t.bytes = off->items[1].u64() - off->items[0].u64();
        for (const Json& d : v.get("shape")->items) t.shape.push_back(d.u64());
        s.t[name.substr(prefix.size())] = std::move(t);
    }
    return true;
}

std::vector<uint8_t> read_at(const std::string& path, uint64_t off, uint64_t n) {
    std::vector<uint8_t> b(n);
    std::ifstream f(path, std::ios::binary);
    if (!f.seekg((std::streamoff) off).read((char*) b.data(), (std::streamsize) n)) b.clear();
    return b;
}

std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

float bf(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

// The drafter as the engine loads it against the original safetensors or GGUF file.
static int check_pack(const std::string& pack_path, const std::string& dfly_path) {
    basalt::models::hy4flash::Pack pack;
    std::string err;
    DflyPack dp;
    if (!open_pack(pack_path, pack, err) || !read_dfly_pack(pack, dp, err)) {
        basalt::log::error("hy4flash_dfly_real", "%s", err.c_str());
        return 1;
    }
    if (!dp.present) {
        basalt::log::error("hy4flash_dfly_real", "the pack has no drafter");
        return 1;
    }
    cudaFree(nullptr);
    basalt::core::LoadPlan plan;
    const int fd = basalt::platform::open_fd_utf8(pack_path);
    std::unique_ptr<DflyWeights> w;
    const basalt::model::Result r = dfly_plan(dp, plan, plan.file_fd(fd), 0, w);
    if (!r.ok() || !w) { std::fprintf(stderr, "dfly_plan: %s\n", r.message.c_str()); return 1; }
    basalt::core::Loader loader(8);
    if (!loader.prepare({0}, err) || !loader.run(plan, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    cudaDeviceSynchronize();
    St dfly;
    if (!dp.dims.gguf_q8 && !open_st(dfly_path, dfly, "model.dfly_layers.")) return 1;
    int bad = 0;
    for (const DflySpec& s : dfly_specs(w->dims)) {
        if (dp.dims.gguf_q8) {
            const DflyTensor& t = dp.tensors.at(s.name);
            const auto raw = read_at(dfly_path, t.offset - pack.file.range("dfly").offset, t.bytes);
            std::vector<uint8_t> got(s.bytes());
            basalt::core::device_copy(got.data(), w->slot(s.name), got.size(), cudaMemcpyDeviceToHost);
            if (got != raw) { std::printf("MISMATCH %s\n", s.name.c_str()); ++bad; }
            continue;
        }
        const DflyTensor& t = dfly.t.at(s.name);
        const std::vector<uint8_t> raw = read_at(dfly_path, t.offset, t.bytes);
        size_t diff = 0, n = (size_t) s.elems();
        if (s.type == kTypeF32) {
            std::vector<float> got(n);
            basalt::core::device_copy(got.data(), w->slot(s.name), n * 4, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < n; ++i) diff += got[i] != bf(((const uint16_t*) raw.data())[i]);
        } else {   // as stored, or a projection as the loader rounds it to Q8_0
            std::vector<uint8_t> want = raw;
            if (s.type == kTypeQ4_0) {
                want.resize(s.bytes());
                basalt::core::quantize_bf16_q4_0((const uint16_t*) raw.data(), n, want.data());
            } else if (s.type == GGML_TYPE_Q8_0) {
                want.resize(s.bytes());
                basalt::core::quantize_bf16_q8_0((const uint16_t*) raw.data(), n, want.data());
            }
            std::vector<uint8_t> got(want.size());
            basalt::core::device_copy(got.data(), w->slot(s.name), got.size(), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < got.size(); ++i) diff += got[i] != want[i];
        }
        if (diff) { std::printf("MISMATCH %s: %zu of %zu differ\n", s.name.c_str(), diff, n); ++bad; }
    }
    std::printf("%s: %d of %zu tensors differ from %s\n", pack_path.c_str(), bad, dfly_specs(w->dims).size(), dfly_path.c_str());
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s DIR DFLY.safetensors HEAD.safetensors [EMBED.safetensors] [stream]\n"
                             "       %s --pack PACK DFLY.safetensors|DFLY.gguf\n", argv[0], argv[0]);
        return 2;
    }
    if (std::string(argv[1]) == "--pack") return check_pack(argv[2], argv[3]);
    const std::string dir = argv[1];
    const std::string dfly_path = argv[2];
    const std::string dense_path = argv[3];
    St dfly, dense, embeddings;
    if (!open_st(dfly_path, dfly, "model.dfly_layers.") || !open_st(dense_path, dense, "")) return 1;
    const bool stream = std::string(argv[argc - 1]) == "stream";
    const bool split = argc - (int) stream > 4;
    if (split && !open_st(argv[4], embeddings, "")) return 1;
    const St& embed = split ? embeddings : dense;
    DflyDims d;
    d.layers = 5; d.vocab = 120832; d.mask_id = 120009; d.rms_eps = 1e-5f; d.rope_base = 1e7f; d.topk = 2048;
    if (dfly.t.count("logit_correction.slot_scale")) d.lc_rank = 128;
    d.kv_layers = d.idx_layers = {25, 29, 33, 37, 41};
    std::string err;
    if (!dfly_check_shapes(dfly.t, d, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const std::vector<uint64_t> shape = {(uint64_t) d.vocab, (uint64_t) d.E};
    const auto matrix = [&](const St& file, const char* key) {
        const auto it = file.t.find(key);
        return it != file.t.end() && it->second.shape == shape && it->second.bytes == shape[0] * shape[1] * 2;
    };
    if (!matrix(dense, "lm_head.weight") || !matrix(embed, "model.embed_tokens.weight")) {
        basalt::log::error("hy4flash_dfly_real", "expected the target's head and embedding weights in HEAD and optional EMBED");
        return 1;
    }
    DflyWeights w;
    if (!w.allocate(d, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    for (const DflySpec& s : dfly_specs(d)) {
        const DflyTensor& t = dfly.t.at(s.name);
        const std::vector<uint8_t> raw = read_at(dfly_path, t.offset, t.bytes);
        if (raw.size() != t.bytes) return 1;
        if (s.type == kTypeF32) {
            std::vector<float> v(raw.size() / 2);
            for (size_t i = 0; i < v.size(); ++i) v[i] = bf(((const uint16_t*) raw.data())[i]);
            basalt::core::device_copy(w.slot(s.name), v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        } else if (s.type == GGML_TYPE_Q8_0 || s.type == kTypeQ4_0) {
            std::vector<uint8_t> q(s.bytes());
            if (s.type == kTypeQ4_0) basalt::core::quantize_bf16_q4_0((const uint16_t*) raw.data(), s.elems(), q.data());
            else basalt::core::quantize_bf16_q8_0((const uint16_t*) raw.data(), s.elems(), q.data());
            basalt::core::device_copy(w.slot(s.name), q.data(), q.size(), cudaMemcpyHostToDevice);
        } else basalt::core::device_copy(w.slot(s.name), raw.data(), raw.size(), cudaMemcpyHostToDevice);
    }
    const DflyTensor& hw = dense.t.at("lm_head.weight");
    void* head = nullptr;   // the head as the engine loads it: BF16 rounded to Q8_0
    {
        const std::vector<uint8_t> raw = read_at(dense_path, hw.offset, hw.bytes);
        if (raw.size() != hw.bytes) return 1;
        std::vector<uint8_t> q(raw.size() / 2 / 32 * 34);
        basalt::core::quantize_bf16_q8_0((const uint16_t*) raw.data(), raw.size() / 2, q.data());
        cudaMalloc(&head, q.size());
        basalt::core::device_copy(head, q.data(), q.size(), cudaMemcpyHostToDevice);
    }
    w.head = head;
    if (!w.pack_screen(nullptr, err)) { std::printf("%s\n", err.c_str()); return 1; }
    const DflyTensor& ew = embed.t.at("model.embed_tokens.weight");
    const int E = d.E;

    const std::vector<uint8_t> hidb = slurp(dir + "/hid.f32");
    std::vector<uint8_t> anc = slurp(dir + "/anchor.npy");
    if (anc.size() < 136 || hidb.size() != (size_t) E * 4) return 1;
    const int32_t anchor = (int32_t) *(const int64_t*) (anc.data() + anc.size() - 8);
    std::vector<uint8_t> ids = slurp(dir + "/ids.npy");
    if (ids.size() < 136 || ids.size() > 128 + 2048 * 8) return 1;
    const int T = (int) ((ids.size() - 128) / 8);
    std::vector<uint8_t> et = slurp(dir + "/exp_tok.npy"), ec = slurp(dir + "/exp_conf.npy");
    if (et.size() < 136 || et.size() > 128 + (size_t) d.max_drafts() * 8 || ec.size() != et.size()) return 1;
    const int n = (int) (et.size() - 128) / 8;
    std::vector<int64_t> expected(n);
    std::memcpy(expected.data(), et.data() + 128, n * sizeof(int64_t));
    for (auto id : expected) if (id < 0 || id >= d.vocab) return 1;
    std::vector<float> ez((size_t) d.query_rows(n) * E);
    {
        const std::vector<uint8_t> b = slurp(dir + "/exp_z.f32");
        if (b.size() != ez.size() * sizeof(float)) return 1;
        std::memcpy(ez.data(), b.data(), b.size());
    }

    float* dhid = nullptr;
    cudaMalloc(&dhid, (size_t) E * 4);
    basalt::core::device_copy(dhid, hidb.data(), (size_t) E * 4, cudaMemcpyHostToDevice);
    auto tap = DflyTap::create(d, 2056, err);
    tap->begin_window(T - 1);
    tap->hidden(0, dhid, nullptr);
    for (int l : d.idx_layers) tap->selection(l, 0, nullptr, -1, nullptr);   // below 2,048 positions the indexer keeps every one
    std::vector<uint16_t*> dkv;
    for (int i = 0; i < 5; ++i) {
        const std::vector<uint8_t> b = slurp(dir + "/kv" + std::to_string(i) + ".u16");
        if (b.size() < (size_t) T * kDflyRowWidth * 2) return 1;
        uint16_t* p = nullptr;
        cudaMalloc(&p, b.size());
        basalt::core::device_copy(p, b.data(), b.size(), cudaMemcpyHostToDevice);
        dkv.push_back(p);
    }
    DflyRunner::Env env;
    env.w = &w;
    int reference_slot = -1;
    env.embed = [&](int32_t t, float* o) {
        if (reference_slot >= 0) {
            if (reference_slot >= n - 1) return false;
            t = (int32_t) expected[reference_slot++];
        }
        if (t < 0 || t >= d.vocab) return false;
        const std::vector<uint8_t> raw = read_at(embed.path, ew.offset + (uint64_t) t * E * 2, (uint64_t) E * 2);
        if (raw.empty()) return false;
        for (int i = 0; i < E; ++i) o[i] = bf(((const uint16_t*) raw.data())[i]);
        return true;
    };
    auto run = DflyRunner::create(env, err);
    if (!run) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<const void*> caches(dkv.begin(), dkv.end());
    int bad = 0;
    cudaStream_t st = nullptr;
    if (stream) cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);   // as the session's
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!run->begin(anchor, T, n, *tap, 0, caches.data(), st, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const auto t1 = std::chrono::steady_clock::now();
        int32_t tok[8];
        float conf[8];
        int made = 0;
        if (!run->finish(tok, conf, made, st, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (made != n) return 1;
        const auto t2 = std::chrono::steady_clock::now();
        if (rep < 2) continue;
        std::printf("block %.2f ms (enqueue), block wait and heads %.2f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count());
        std::vector<float> z((size_t) d.query_rows(n) * E);
        run->copy_block(z.data(), d.query_rows(n), st);
        for (int r = 0; r < d.query_rows(n); ++r) {
            double num = 0, den = 0, mx = 0;
            for (int i = 0; i < E; ++i) {
                const double a = z[(size_t) r * E + i], b = ez[(size_t) r * E + i];
                num += (a - b) * (a - b);
                den += b * b;
                mx = std::max(mx, std::fabs(a - b));
            }
            if (!std::isfinite(num) || !std::isfinite(den)) return 1;
            if (den == 0)
                std::printf("z row %d: zero reference, max abs %.3e\n", r, mx);
            else
                std::printf("z row %d: relative rms error %.3e, max abs %.3e\n", r, std::sqrt(num / den), mx);
        }
        for (int j = 0; j < n; ++j) {
            const int64_t want = expected[j];
            const double wc = ((const double*) (ec.data() + 128))[j];
            if (!std::isfinite(conf[j]) || !std::isfinite(wc)) return 1;
            std::printf("draft %d: token %d (reference %lld) confidence %.4f (reference %.4f)%s\n", j, tok[j], (long long) want, conf[j], wc,
                        tok[j] == want ? "" : "  DIFFERS");
            bad += tok[j] != want;
        }
        // Replay the same block with a policy stop at each slot. Shortening the input block
        // would change its attention. Drain begin separately so its work is not charged to the head.
        if (d.lc_rank) for (int stop = 0; stop <= n; ++stop) {
            int32_t picks[kDflyMaxDrafts];
            float chances[kDflyMaxDrafts];
            int count = 0;
            const auto need = [stop](const float*, int j) { return j < stop; };
            const auto start = std::chrono::steady_clock::now();
            if (!run->begin(anchor, T, n, *tap, 0, caches.data(), st, err)) {
                basalt::log::error("hy4flash_dfly_real", "draft block failed at stop %d: %s", stop, err.c_str());
                return 1;
            }
            if (const auto rc = cudaStreamSynchronize(st); rc != cudaSuccess) {
                basalt::log::error("hy4flash_dfly_real", "draft block wait at stop %d: %s", stop, cudaGetErrorString(rc));
                return 1;
            }
            const auto ready = std::chrono::steady_clock::now();
            if (!run->finish(picks, chances, count, st, err, {}, need) || count != stop) {
                basalt::log::error("hy4flash_dfly_real", "draft stop %d made %d: %s", stop, count, err.c_str());
                return 1;
            }
            const auto done = std::chrono::steady_clock::now();
            if (!std::equal(picks, picks + count, tok) || !std::equal(chances, chances + std::min(stop + 1, n), conf)) {
                basalt::log::error("hy4flash_dfly_real", "draft stop %d changed the prefix or its stopping confidence", stop);
                return 1;
            }
            std::printf("policy stop %d/%d: block %.3f ms, heads %.3f ms\n", stop, n,
                        std::chrono::duration<double, std::milli>(ready - start).count(),
                        std::chrono::duration<double, std::milli>(done - ready).count());
        }
    }
    // One wrong pick changes the next correction's embedding. Replay with the reference history to
    // separate local disagreements from cascades, keeping the original greedy failure.
    if (bad && d.lc_rank && n > 1) {
        int32_t tok[kDflyMaxDrafts];
        float conf[kDflyMaxDrafts];
        int made = 0;
        if (!run->begin(anchor, T, n, *tap, 0, caches.data(), st, err)) return 1;
        reference_slot = 0;  // begin supplied the anchor. finish reads one previous embedding per later slot.
        if (!run->finish(tok, conf, made, st, err) || made != n || reference_slot != n - 1) return 1;
        int mismatches = 0;
        for (int j = 0; j < n; ++j) {
            if (tok[j] != expected[j]) {
                std::printf("reference history slot %d: token %d (reference %lld)\n", j, tok[j], (long long) expected[j]);
                ++mismatches;
            }
        }
        std::printf("mismatches in %d slots: greedy %d, reference history %d\n", n, bad, mismatches);
    }
    return bad ? 1 : 0;
}
