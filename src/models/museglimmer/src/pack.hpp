// The Muse-Glimmer .basalt pack as the engine's model source: the BASALTMF container's `meta` section feeds the same
// metadata accessors a GGUF's KV does (gguf_kv), `meta.tensors` indexes the weight blobs of the pack's `gguf` section,
// and the tokenizer sections build the token list and types. NVFP4_PLANES (type 45) tensors are read by the engine's
// NVF4 path; BF16/F32 tensors are plain rows.
#pragma once
#include "gguf.hpp"

namespace gl {

class Pack : public Gguf {
public:
    explicit Pack(const std::string& path);
    bool is_pack() const override { return true; }

    /// True when `path` opens as a BASALTMF container (reads its first eight bytes).
    static bool is_pack_file(const std::string& path);

private:
    void parse_pack();
};

}  // namespace gl