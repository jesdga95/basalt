// include/basalt/artifact/gguf_split.hpp - the shards of a split model.  Separate from gguf_reader.hpp, so
// any translation unit can resolve a model's shards.
//
// A missing shard is an error that names it: skipping a shard that cannot be opened would
// leave a model with some layers missing and an error much later, or none.
#pragma once

#include <string>
#include <vector>

namespace basalt {

// Split models: `<name>-00001-of-0000N.gguf` ... `<name>-0000N-of-0000N.gguf`, as llama.cpp's gguf-split names
// them.  Given ANY shard's path, the shards in split order (the metadata shard, 00001, first); a file without that
// suffix is a model of one shard.  Only the five digits of the shard number are rewritten, so the directory and
// the stem are the caller's own spelling (a symlinked Hugging Face snapshot keeps its split names).  Throws when
// a shard is missing.
std::vector<std::string> gguf_split_paths(const std::string& any);

}  // namespace basalt
