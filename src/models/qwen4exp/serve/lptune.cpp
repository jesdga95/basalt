#include "session.hpp"
#include "../decode/session_internal.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/lptune.hpp"
#include "basalt/program/community_row.hpp"

#include <filesystem>
#include <fstream>

namespace basalt::models::qwen4exp::serve {

bool Engine::load_lptune(std::string& error) {
    if (g.n_layers != 40 || g.n_embd != 2048 || g.qsa_interval != 4 || g.ssm_v_heads != 32 ||
        g.ssm_k_heads != 16 || g.ssm_state_size != 128 || g.n_expert != 256 || g.n_gdn_layers() != 30) {
        error = "LPTune requires Qwen4-35B-A3B with 30 recurrent layers";
        return false;
    }
    if (multi_gpu || tp.active || !stages.empty() || peer.valid() || !xpeers.empty()) {
        error = "LPTune requires one model GPU";
        return false;
    }
    if (o.lptune_strength == 0.f) {
        basalt::log::info("basalt lptune", "strength=0, bypassed");
        return true;
    }
    namespace fs = std::filesystem;
    const auto path = o.lptune_file.empty() ? fs::u8path(o.model).parent_path() / "lptune.safetensors" : fs::u8path(o.lptune_file);
    // A digest over the complete published file pins the header, dtype, offsets,
    // head order, B/G shapes and values before a single byte reaches CUDA.
    constexpr size_t header = 288, payload = 30 * 32 * 128 * (128 + 1) * sizeof(float);
    constexpr auto digest = "8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        error = "cannot open lptune.safetensors, supply --lptune-file or use lptune serve basalt";
        return false;
    }
    std::string bytes(header + payload, '\0');
    if (!f.read(bytes.data(), (std::streamsize) bytes.size()) || f.peek() != std::ifstream::traits_type::eof() ||
        basalt::program::sha256_hex(bytes) != digest) {
        error = "LPTune-Qwen4-35b-Efficient file size or SHA-256 mismatch";
        return false;
    }
    const basalt::core::OnDevice on(0);
    cudaError_t rc = cudaMalloc((void**) &lptune_weights_, payload);
    if (rc == cudaSuccess) rc = cudaMemcpy(lptune_weights_, bytes.data() + header, payload, cudaMemcpyHostToDevice);
    if (rc != cudaSuccess) {
        error = std::string("LPTune upload: ") + cudaGetErrorString(rc);
        return false;
    }
    basalt::log::info("basalt lptune", "LPTune-Qwen4-35b-Efficient verified, strength=%.8g, prefill checkpoints only",
                      (double) o.lptune_strength);
    return true;
}

bool Engine::edit_response(int b, const basalt::model::DecodeRequest& r, std::string& error) {
    if (r.pos <= 0 || r.n_tokens < 1 || !r.tokens) {
        error = "LPTune requires a populated prompt and a continuation";
        return false;
    }
    const basalt::core::OnDevice on(0);
    if (!commit_settle(error) || !ver.wait_commit(error)) return false;
    auto& state = slot_state(b);
    if (!state.gdn_state || state.gdn_ord0 != 0) {
        error = "LPTune requires the slot's complete recurrent state";
        return false;
    }
    // The prompt's last verification can commit asynchronously. Fence once
    // before this slot's first real continuation, outside any graph replay.
    const auto stream = ver.stream();
    auto rc = lptune_apply(state.gdn_state, basalt::core::gdn_state_floats(g), lptune_weights_, o.lptune_strength, stream);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(stream);
    if (rc != cudaSuccess) {
        error = std::string("LPTune CUDA edit: ") + cudaGetErrorString(rc);
        return false;
    }
    basalt::log::info("basalt lptune", "applied slot=%d position=%lld layers=30 strength=%.8g",
                      b, (long long) r.pos, (double) o.lptune_strength);
    return true;
}
}  // namespace basalt::models::qwen4exp::serve
