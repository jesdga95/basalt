// src/models/qwen4exp/decode/dflash2_vocab.cpp - the block drafter's vocabulary list and its context rows (dflash2_vocab.hpp).
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"

namespace basalt::core {

int64_t dflash2_list_base(const int32_t* ids, int64_t n, int64_t n_vocab, int top_k, std::string& why) {
    if (n < 1 || n > n_vocab) { why = "holds no ids or more ids than the vocabulary"; return 0; }
    int64_t n_base = n;
    for (int64_t i = 1; i < n; ++i)
        if (ids[i] <= ids[i - 1]) {
            if (ids[i] == ids[i - 1]) { why = "repeats a token id"; return 0; }
            n_base = i;
            break;
        }
    if (ids[0] < 0 || ids[n_base - 1] >= n_vocab) { why = "holds a token id outside the vocabulary"; return 0; }
    if (n_base < top_k) { why = "lists fewer tokens than the head's candidates"; return 0; }
    return n_base;
}

bool dflash2_read_list(const FileRange& r, int64_t n_vocab, int top_k, std::vector<int32_t>& base, std::string& err,
                       const char* tag) {
    const uint64_t bytes = r.size();
    if (bytes == 0 || bytes % 4 != 0 || bytes / 4 > (uint64_t) n_vocab) {
        err = std::string(tag) + ": the draft vocabulary is not 1 .. n_vocab int32 token ids";
        return false;
    }
    std::vector<int32_t> ids((size_t) (bytes / 4));
    if (!read_range_at(r, 0, ids.data(), bytes, err)) return false;
    std::string why;
    const int64_t n_base = dflash2_list_base(ids.data(), (int64_t) ids.size(), n_vocab, top_k, why);
    if (n_base == 0) { err = std::string(tag) + ": the draft vocabulary " + why; return false; }
    ids.resize((size_t) n_base);
    base = std::move(ids);
    return true;
}

void Dflash2CtxRows::note_prompt(const int32_t* ids, int64_t n) {
    const int64_t nv = (int64_t) scored_.size();
    int64_t from = 0, distinct = 0;
    for (int64_t i = n - 1; i >= 0; --i) {
        const int32_t t = ids[i];
        if (t < 0 || t >= nv || scored_[(size_t) t] != 0) continue;
        if (distinct == kPromptRows) { from = i + 1; break; }
        scored_[(size_t) t] = 3;
        ++distinct;
    }
    for (int64_t i = from; i < n; ++i) {
        const int32_t t = ids[i];
        if (t < 0 || t >= nv || scored_[(size_t) t] != 3) continue;
        scored_[(size_t) t] = 0;
        note(t);
    }
}

Dflash2CtxRows::Upload Dflash2CtxRows::stage(int32_t* stage) {
    Upload u;
    const int64_t n = std::min(at_ - sent_, kRows);
    if (busy_ || n == 0) return u;
    const int64_t first = (at_ - n) % kRows, n1 = std::min(n, kRows - first);
    u.first[0] = first;
    u.n[0] = n1;
    u.spans = 1;
    if (n > n1) {
        u.n[1] = n - n1;
        u.spans = 2;
    }
    for (int k = 0; k < u.spans; ++k)
        std::copy(ring_.begin() + u.first[k], ring_.begin() + u.first[k] + u.n[k], stage + u.first[k]);
    u.upto = at_;
    busy_ = true;
    return u;
}

std::string draft_list_check(const std::vector<uint8_t>& bytes, int64_t n_vocab) {
    if (bytes.empty() || bytes.size() % 4 != 0) return "not a file of int32 token ids";
    const int64_t n = (int64_t) (bytes.size() / 4);
    if (n > n_vocab - Dflash2CtxRows::kRows)
        return std::to_string(n) + " ids: more than the " + std::to_string(n_vocab - Dflash2CtxRows::kRows) +
               " a vocabulary of " + std::to_string(n_vocab) + " leaves beside the context rows";
    std::vector<int32_t> ids((size_t) n);
    std::memcpy(ids.data(), bytes.data(), bytes.size());
    std::vector<uint8_t> seen((size_t) n_vocab, 0);
    int descents = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t t = ids[(size_t) i];
        if (t < 0 || t >= n_vocab) return "token id " + std::to_string(t) + " is outside the vocabulary";
        if (seen[(size_t) t] != 0) return "token id " + std::to_string(t) + " is listed twice";
        seen[(size_t) t] = 1;
        if (i > 0 && t < ids[(size_t) i - 1] && ++descents > 1) return "the ids are not one or two ascending runs";
    }
    return "";
}

bool draft_list_read(const std::string& path, int64_t n_vocab, FileRange& out, std::string& err) {
    FileRange file(path);
    uint64_t sz = 0;
    if (!platform::file_size(path, sz)) { err = "cannot open " + path; return false; }
    const uint64_t most = (uint64_t) std::max<int64_t>(n_vocab - Dflash2CtxRows::kRows, 0) * 4;
    if (sz == 0 || sz % 4 != 0) { err = "not a file of int32 token ids"; return false; }
    if (sz > most) {
        err = std::to_string(sz) + " bytes: more than the " + std::to_string(most) + " a list for a vocabulary of " +
              std::to_string(n_vocab) + " can take";
        return false;
    }
    file.bytes = sz;   // read the size checked, not what the file holds by then
    auto bytes = std::make_shared<std::vector<uint8_t>>();
    if (!read_range(file, *bytes, err)) return false;
    err = draft_list_check(*bytes, n_vocab);
    if (!err.empty()) return false;
    file.held = std::move(bytes);
    out = std::move(file);
    return true;
}

}  // namespace basalt::core
