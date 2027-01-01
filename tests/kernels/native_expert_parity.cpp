// tests/kernels/native_expert_parity.cpp - one native expert three ways.
//
//     build/native_expert_parity <shard.gguf> [layer ...]     real rows (a split model's shards are found by name)
//     build/native_expert_parity --synthetic GU/DOWN ...      random weights quantized by ggml (e.g. q4_K/q5_1)
//       `GU/DOWN@H:FF` runs it at another geometry (a pack's true expert shape, e.g. iq2_xxs/iq3_xxs@4096:2048),
//       `#cL` appends the model's SwiGLU limit (gate capped at L, up clamped to +-L): the CPU and GPU limited paths.
//     build/native_expert_parity --q5_1-min                   the Q5_1 min term on crafted activations
//     build/native_expert_parity --synthetic nvfp4/nvfp4      NVFP4: the CPU tier and the GPU's generic kernels
//     build/native_expert_parity --experts FILE [layer ...]   NVFP4 experts of a pack's experts.bin or a .basalt
//     build/native_expert_parity --gemma4                     Gemma 4's NVFP4 and MXFP8 GELU experts, CPU and GPU
//     build/native_expert_parity --gateless                   a gateless squared-ReLU MXFP4 expert, CPU and GPU
//     build/native_expert_parity --gu                         the gateless MXFP4 gate/up microbench, fused off and on
//     build/native_expert_parity --gateless --down-sparse     also the column-major sparse W_down microbench (alone:
//                                                             --down-sparse)
//
// (a) float reference: ggml's own dequantizer (`to_float`) and a float SwiGLU expert, (b) the CPU path
// (ggml-cpu vec_dot with its quantized activations), (c) the GPU path (`native_expert_grouped`, q8_1
// activations).  (b) and (c) each differ from (a) by their activation rounding only (a few 1e-3 relative).  (c) runs
// twice, with the kernels that decode a weight part once for all entries and with the per-entry ones: bitwise equal.
// (d) the GPU dequantizers of the prompt path and the embedding against `to_float` (Q8_0: bit for bit).
#include "native_expert_parity.hpp"

#include "basalt/artifact/gguf_split.hpp"

using namespace native_expert_parity_test;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);   // keep the trail on a crash
    if (argc < 2) {
        std::fprintf(stderr, "usage: native_expert_parity <shard.gguf> [layer ...]\n"
                             "       native_expert_parity --synthetic GU/DOWN ...   (ggml type names, e.g. q4_K/q5_1; a"
                             " pack's own shape with GU/DOWN@n_embd:n_ff)\n"
                             "       native_expert_parity --cpu-synthetic GU/DOWN ...   (CPU tier only, e.g. q6_K/q8_0)\n"
                             "       native_expert_parity --mxfp4 [GU]   (MXFP4 down at the deepseek41 geometry, CPU tier only)\n"
                             "       native_expert_parity --experts experts.bin|MODEL.basalt [layer ...]   (NVFP4)\n"
                             "       native_expert_parity --gemma4   (NVFP4 and MXFP8 GELU experts at Gemma 4's geometry)\n"
                             "       native_expert_parity --q5_1-min\n"
                             "       native_expert_parity --q8k-quant\n"
                             "       native_expert_parity --bf16-embd\n"
                             "       native_expert_parity --q6k-embd\n"
                             "       native_expert_parity --q8-embd-hot\n");
        return 2;
    }
    int failures = 0;
    cudaStream_t s = nullptr;   // created on first use
    auto gpu = [&]() {
        if (s == nullptr) cudaStreamCreate(&s);
        return s;
    };
    const std::string mode = argv[1];
    if (mode == "--q8k-quant") {
        failures += check_q8k_quant();
    } else if (mode == "--gemma4") {
        failures += check_gemma4(gpu());
    } else if (mode == "--gateless") {
        failures += check_gateless(gpu());
        failures += check_down_colmajor(gpu());
        for (int i = 2; i < argc; ++i)
            if (std::string(argv[i]) == "--down-sparse") failures += bench_down_sparse(gpu());
    } else if (mode == "--down-sparse") {
        failures += bench_down_sparse(gpu());
    } else if (mode == "--gu") {
        failures += bench_gu(gpu());
    } else if (mode == "--lead-peer") {
        failures += check_lead_peer(gpu());
    } else if (mode == "--mxfp4") {
        const int gu = argc > 2 ? type_of(argv[2]) : type_of("iq2_XXS");
        if (gu < 0) { std::printf("%s: not a gate type name\n", argc > 2 ? argv[2] : "?"); return 2; }
        failures += check_mxfp4(gu, 1);
    } else if (mode == "--q5_1-min") {
        failures += check_q5_1_min(gpu());
    } else if (mode == "--bf16-embd") {
        failures += check_bf16_embd(gpu());
    } else if (mode == "--q6k-embd") {
        failures += check_q6k_embd(gpu());
    } else if (mode == "--q8-embd-hot") {
        failures += check_q8_embd_hot(gpu());
    } else if (mode == "--cpu-synthetic") {
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            const size_t slash = arg.find('/');
            const int gu = slash == std::string::npos ? -1 : type_of(arg.substr(0, slash));
            const int dn = slash == std::string::npos ? -1 : type_of(arg.substr(slash + 1));
            if (gu < 0 || dn < 0) { std::printf("%s: not GU/DOWN type names\n", arg.c_str()); ++failures; continue; }
            failures += check_cpu_pair(gu, dn, i);
        }
    } else if (mode == "--synthetic") {
        // Several cases in one run: `iq2_xxs/iq3_xxs@4096:2048,iq2_s/iq4_xs@4096:2048#c10`
        std::vector<std::string> toks;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            size_t p = 0;
            while (p <= a.size()) {
                const size_t q = a.find(',', p);
                toks.push_back(a.substr(p, q == std::string::npos ? std::string::npos : q - p));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
        for (int i = 0; i < (int) toks.size(); ++i) {
            std::string arg = toks[i];
            // A pack's own expert geometry, when the file's default is not the one to ask about: `iq2_xxs/iq3_xxs@4096:2048`
            int64_t hs = H, fs = FF;
            float clamp = 0.f;
            if (const size_t hash = arg.find('#'); hash != std::string::npos) {
                clamp = (float) std::atof(arg.c_str() + hash + 2);   // `#c10`
                arg = arg.substr(0, hash);
            }
            if (const size_t at = arg.find('@'); at != std::string::npos) {
                hs = std::atoll(arg.c_str() + at + 1);
                const size_t colon = arg.find(':', at);
                fs = colon == std::string::npos ? 0 : std::atoll(arg.c_str() + colon + 1);
                arg = arg.substr(0, at);
            }
            const size_t slash = arg.find('/');
            const int gu = slash == std::string::npos ? -1 : type_of(arg.substr(0, slash));
            const int dn = slash == std::string::npos ? -1 : type_of(arg.substr(slash + 1));
            cpu::NativeFmt f;
            std::string err;
            if (gu == GGML_TYPE_NVFP4 && dn == GGML_TYPE_NVFP4 && cpu::native_fmt(gu, dn, hs, fs, f, err)) {
                failures += check_nvfp4_cpu(f, synthetic_nvfp4_blob(f, i), i, "synthetic", gpu());
                continue;
            }
            if (gu < 0 || dn < 0 || hs <= 0 || fs <= 0 || !cpu::native_fmt(gu, dn, hs, fs, f, err, clamp) ||
                !basalt::kernels::native_expert_supported(gu, dn, hs, fs)) {
                std::printf("%s: %s\n", arg.c_str(), err.empty() ? "not a pair the GPU expert kernels take" : err.c_str());
                ++failures;
                continue;
            }
            failures += check_blob(f, synthetic_blob(f, i), i, "synthetic", gpu());
        }
    } else if (mode == "--experts") {
        if (argc < 3) { std::fprintf(stderr, "--experts FILE [layer ...]\n"); return 2; }
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, H, FF, f, err)) {
            std::printf("%s\n", err.c_str());
            return 1;
        }
        std::vector<int> layers;
        for (int i = 3; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
        if (layers.empty()) layers = {0, 1, 2, 3, 20, 47};
        for (int l : layers) {
            std::vector<uint8_t> blob;
            if (!read_pack_expert(argv[2], l, E, f, blob)) {
                std::printf("layer %d: cannot read expert %d from %s\n", l, E, argv[2]);
                ++failures;
                continue;
            }
            failures += check_nvfp4_cpu(f, blob, l, "layer " + std::to_string(l), gpu());
        }
    } else if (mode == "--pack-expert") {
        // Real weights from a pack, with the layer's own types from `experts.layout`: `--pack-expert F 11@4096:2048#c10`
        if (argc < 4) { std::fprintf(stderr, "--pack-expert FILE LAYER[@H:FF][#cCLAMP]\n"); return 2; }
        PackExpertLayout L;
        if (!read_pack_expert_layout(argv[2], L)) {
            std::printf("no experts.layout in %s\n", argv[2]);
            return 1;
        }
        for (int i = 3; i < argc; ++i) {
            std::string arg = argv[i];
            int64_t hs = H, fs = FF;
            float clamp = 0.f;
            if (const size_t hash = arg.find('#'); hash != std::string::npos) {
                clamp = (float) std::atof(arg.c_str() + hash + 2);   // `#c10`
                arg = arg.substr(0, hash);
            }
            if (const size_t at = arg.find('@'); at != std::string::npos) {
                hs = std::atoll(arg.c_str() + at + 1);
                const size_t colon = arg.find(':', at);
                fs = colon == std::string::npos ? 0 : std::atoll(arg.c_str() + colon + 1);
                arg = arg.substr(0, at);
            }
            const int l = std::atoi(arg.c_str());
            PackExpertLayout::Layer ly;
            if (!L.find(l, ly)) {
                std::printf("layer %d: not in %s's experts.layout\n", l, argv[2]);
                ++failures;
                continue;
            }
            cpu::NativeFmt f;
            std::string err;
            if (!cpu::native_fmt((int) ly.gu, (int) ly.dn, hs, fs, f, err, clamp) ||
                !basalt::kernels::native_expert_supported((int) ly.gu, (int) ly.dn, hs, fs)) {
                std::printf("layer %d (gu %llu dn %llu): %s\n", l, (unsigned long long) ly.gu,
                            (unsigned long long) ly.dn, err.empty() ? "not a pair the GPU expert kernels take" : err.c_str());
                ++failures;
                continue;
            }
            std::vector<uint8_t> blob;
            if (!read_pack_expert(argv[2], l, E, f, blob)) {
                std::printf("layer %d: cannot read expert %d of %llu B from %s\n", l, E,
                            (unsigned long long) ly.blob, argv[2]);
                ++failures;
                continue;
            }
            failures += check_blob(f, blob, 100 + l, "layer " + std::to_string(l) + " real", gpu());
        }
    } else {
        const basalt::GgufModel model(basalt::gguf_split_paths(argv[1]));
        std::vector<int> layers;
        for (int i = 2; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
        if (layers.empty()) layers = {0, 1, 2, 3, 20, 47};
        for (int l : layers) {
            const basalt::TensorInfo* t[3] = {};
            const uint8_t* data[3] = {};
            const char* roles[3] = {"gate", "up", "down"};
            for (int r = 0; r < 3; ++r) {   // each role from the shard that holds it
                size_t at = 0;
                t[r] = model.find("blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight", &at);
                if (t[r]) data[r] = model.shard(at).tensor_data(*t[r]);
            }
            if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
            cpu::NativeFmt f;
            std::string err;
            if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, f, err)) {
                std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
            }
            // Raw GGUF tensors have no packed scale tail. Including it in the stride shifts every later expert.
            if (f.tail) {
                std::printf("layer %d: use packed experts for layouts with scale tails\n", l);
                ++failures;
                continue;
            }
            std::vector<uint8_t> blob(f.bytes);
            std::memcpy(blob.data(), data[0] + (size_t) E * f.up_off, f.up_off);
            std::memcpy(blob.data() + f.up_off, data[1] + (size_t) E * f.up_off, f.up_off);
            std::memcpy(blob.data() + f.down_off, data[2] + (size_t) E * (f.bytes - f.down_off),
                        f.bytes - f.down_off);
            failures += check_blob(f, blob, l, "layer " + std::to_string(l), gpu());
        }
    }
    std::printf("native_expert_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
