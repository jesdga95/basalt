// src/program/tokenizer/pretok_llama.cpp - the plain-llama pre-tokenizer: the text split into the pieces BPE merges.
//
// The pack's tokenizer.json names the Metaspace pre-tokenizer (tokenizers' Metaspace: replacement U+2581,
// prepend_scheme "first", split false), and the checkpoint's own pattern is `(?s).+`: the whole text is one piece.
// The Metaspace rewrite over that piece is not a split -- every space becomes U+2581, and the piece that opens the
// sequence gets one in front when it is neither empty nor already open -- so the tokenizer runs it over the piece
// (bpe.cpp). This file hands back only the split: a single piece covering the whole text, and none when the text is
// empty. The symbols a piece merges from are the vocabulary's characters (the raw-Unicode vocabulary spells the
// delimiter U+2581), with the byte-fallback tokens (<0xNN>, type 6) for the characters it has none of.
#include "basalt/program/qwen_forms.hpp"

namespace basalt::program::tokenizer {

void pretok_llama(const char* text, size_t size, std::vector<size_t>& ends) {
    (void) text;
    ends.clear();
    if (size > 0) ends.push_back(size);
}

}  // namespace basalt::program::tokenizer