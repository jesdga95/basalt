#include "basalt/models/qwen4exp/kernels/ngram.hpp"

namespace basalt::kernels {

std::string ple_consts_from_meta(const GgufFile& g, PleConsts& out) {
    auto array = [&](const char* key, int want, uint64_t* into) -> std::string {
        const MetaValue* v = g.get(key);
        if (!v || v->type != MetaType::ARRAY) return std::string("missing ") + key;
        if (v->items.size() != (size_t) want)
            return std::string(key) + " has " + std::to_string(v->items.size()) + " values, the engine hashes " + std::to_string(want);
        for (int i = 0; i < want; ++i) into[i] = v->items[(size_t) i].u;
        return {};
    };
    PleConsts c{};
    for (const std::string& e : {array("qwen4exp.ple.layer_multipliers", NGRAM_SIZE, c.mult),
                                array("qwen4exp.ple.head_vocab_sizes", PLE_N_HEADS, c.vocab),
                                array("qwen4exp.ple.head_offsets", PLE_N_HEADS, c.offset)})
        if (!e.empty()) return e;
    if (const MetaValue* v = g.get("qwen4exp.ple.eos_token_id")) c.eos = (int32_t) v->u;
    out = c;
    return {};
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

}  // namespace basalt::kernels
