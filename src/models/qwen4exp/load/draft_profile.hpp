// src/models/qwen4exp/load/draft_profile.hpp - the native values of --draft-vocab on the Qwen4-35B-A3B pack (host
// only): the pack's own list with every Russian token promoted into the base tier, built once in memory at start.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/program/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::models::qwen4exp {

/// True when the token's bytes hold one Russian letter, А-Яа-яЁё: a whole two-byte UTF-8 sequence - D0 81 (Ё),
/// D0 90..BF (А-Яа-п), D1 80..8F (р-я), D1 91 (ё).  A sequence cut at the token's end is not a letter, and no
/// other Cyrillic letter matches.
inline bool draft_profile_has_ru(std::string_view bytes) {
    for (size_t i = 0; i + 1 < bytes.size(); ++i) {
        const uint8_t lead = (uint8_t) bytes[i];
        if (lead != 0xD0 && lead != 0xD1) continue;
        const uint8_t tail = (uint8_t) bytes[i + 1];
        if (lead == 0xD0 && (tail == 0x81 || (tail >= 0x90 && tail <= 0xBF))) return true;
        if (lead == 0xD1 && ((tail >= 0x80 && tail <= 0x8F) || tail == 0x91)) return true;
    }
    return false;
}

/// The native `ru` list from the pack's own list (`stock`, its bytes) and its tokenizer tables: the base tier keeps
/// every id of the stock list's base tier and every ordinary token whose bytes hold a Russian letter, ascending; the
/// added tier keeps the stock list's added ids the base does not take, in their order.  False with `err` on any
/// refusal.  Host only.
inline bool draft_profile_ru(const std::vector<uint8_t>& stock, std::string_view vocab_json, std::string_view types_json,
                             int64_t n_vocab, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    err.clear();
    if (n_vocab <= 0) { err = "the pack has no vocabulary to size the list"; return false; }
    if (const std::string why = basalt::core::draft_list_check(stock, n_vocab); !why.empty()) { err = "the pack's own draft vocabulary " + why; return false; }
    basalt::program::Tokenizer tok;
    if (!tok.load(vocab_json, {}, types_json, err)) { err = "the pack's tokenizer tables: " + err; return false; }
    // the tables must cover exactly the vocabulary: the byte scan answers for every id only then
    if ((int64_t) tok.vocab_size() != n_vocab) {
        err = "the tokenizer tables hold " + std::to_string(tok.vocab_size()) + " tokens, the vocabulary " + std::to_string(n_vocab);
        return false;
    }
    const int64_t n = (int64_t) (stock.size() / 4);
    std::vector<int32_t> ids((size_t) n);
    std::memcpy(ids.data(), stock.data(), stock.size());
    std::string why;
    const int64_t old_cut = basalt::core::dflash2_list_base(ids.data(), n, n_vocab, 1, why);
    if (old_cut == 0) { err = "the pack's own draft vocabulary " + why; return false; }
    // the merged list: the stock base tier's ids and every ordinary Russian token, ascending, then the stock added
    // ids the base does not take, in their order; the mask marks the base tier's ids as they are built
    std::vector<uint8_t> mask((size_t) n_vocab, 0);
    for (int64_t i = 0; i < old_cut; ++i) mask[(size_t) ids[(size_t) i]] = 1;
    std::vector<int32_t> merged;
    int64_t n_ru = 0;
    for (int64_t id = 0; id < n_vocab; ++id) {
        const bool russian = !tok.is_special((int32_t) id) && draft_profile_has_ru(tok.token_bytes((int32_t) id));
        if (russian) ++n_ru;
        if (mask[(size_t) id] == 0 && !russian) continue;
        mask[(size_t) id] = 1;
        merged.push_back((int32_t) id);
    }
    if (n_ru == 0) { err = "no ordinary token holds a Russian letter: the list would be the pack's own without promotion"; return false; }
    const int64_t n_base = (int64_t) merged.size();
    for (int64_t i = old_cut; i < n; ++i)
        if (mask[(size_t) ids[(size_t) i]] == 0) merged.push_back(ids[(size_t) i]);
    // the added tier must part from the base at a descent, or the tiers run together and the boundary is lost
    if ((int64_t) merged.size() > n_base && merged[(size_t) n_base] > merged[(size_t) (n_base - 1)]) {
        err = "the tiers run together: the added tokens start above the base's last id, so the boundary is lost";
        return false;
    }
    out.resize(merged.size() * 4);
    if (!merged.empty()) std::memcpy(out.data(), merged.data(), out.size());
    if (const std::string why2 = basalt::core::draft_list_check(out, n_vocab); !why2.empty()) { out.clear(); err = "the draft vocabulary " + why2; return false; }
    return true;
}

/// Reads the pack's own list and tokenizer tables, builds the `ru` list (draft_profile_ru), and returns it as a
/// FileRange whose bytes are held in memory.  False with `err` on any refusal.  Host only.
inline bool draft_profile_load_ru(const basalt::core::ModelFile& model_file, int64_t n_vocab,
                                  basalt::core::FileRange& out, std::string& err) {
    err.clear();
    // the pack's own list: a compact size limit before the read; draft_list_check inside draft_profile_ru checks it whole
    const basalt::core::FileRange stock_src = model_file.range("mtp/draft_vocab");
    const uint64_t sz = stock_src.size();
    const uint64_t most = (uint64_t) std::max<int64_t>(n_vocab - basalt::core::Dflash2CtxRows::kRows, 0) * 4;
    if (sz == 0) { err = "the pack has no mtp/draft_vocab section"; return false; }
    if (sz > most) {
        err = std::to_string(sz) + " bytes: more than the " + std::to_string(most) +
              " a list for a vocabulary of " + std::to_string(n_vocab) + " can take";
        return false;
    }
    std::vector<uint8_t> stock;
    if (!basalt::core::read_range(stock_src, stock, err)) return false;
    const basalt::core::FileRange vjr = model_file.range("tokenizer/vocab.json");
    const basalt::core::FileRange tjr = model_file.range("tokenizer/token_type.json");
    if (vjr.empty() || tjr.empty()) { err = "the pack has no tokenizer files"; return false; }
    std::vector<uint8_t> vj, tj;
    if (!basalt::core::read_range(vjr, vj, err) || !basalt::core::read_range(tjr, tj, err) || vj.empty() || tj.empty()) {
        if (err.empty()) err = "the tokenizer files cannot be read";
        return false;
    }
    std::vector<uint8_t> list;
    const std::string_view vjs((const char*) vj.data(), vj.size()), tjs((const char*) tj.data(), tj.size());
    if (!draft_profile_ru(stock, vjs, tjs, n_vocab, list, err)) return false;
    basalt::core::FileRange r("ru", 0, list.size());
    r.held = std::make_shared<std::vector<uint8_t>>(std::move(list));
    out = std::move(r);
    return true;
}

}  // namespace basalt::models::qwen4exp
