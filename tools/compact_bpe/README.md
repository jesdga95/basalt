# Compact Qwen4 BPE for the Python server

The server can use this optional extension for the `qwen4` pre-tokenizer. It handles the Qwen4 split, byte mapping, merge table and word-level merges. The Python tokenizer still handles special tokens, templates, cuts, incremental prefixes, piece caching and UTF-8 error handling. The native inference engine and model files are unchanged.

## Build and check

From the checkout root, activate the server's Python environment. Use Rust 1.88 or later and CPython 3.12 or later. These commands build the extension for a Linux release and put the ABI-compatible module beside the tokenizer.

```sh
cd tools/compact_bpe
PYO3_BUILD_EXTENSION_MODULE=1 PYO3_PYTHON="$(command -v python3)" cargo build --release --locked
cp target/release/lib_basalt_compact_bpe.so ../_basalt_compact_bpe.abi3.so
cd ../..
PYTHONPATH=tools:. python3 -m unittest serve.tests.test_compact_bpe serve.tests.test_compact_split serve.tests.test_compact_rows serve.tests.test_compact_vocabulary
```

The Python server uses the ordinary implementation without the extension. It also falls back on a loader error, an API version mismatch, an incomplete merge vocabulary or an unsupported table size. Invalid inputs still go through the ordinary validation. Memory exhaustion is propagated. A successful construction logs `compact Rust BPE loaded` when the tokenizer is first needed. To roll back, omit the extension from the next installation and restart the server.

## Representation

An immutable table packs a pair and its result into a 64-bit row. A side table preserves explicit ranks for duplicate rules and high bits for large result IDs. Open addressing compares the full pair on a tag match. A direct index handles the first 256 IDs in larger vocabularies. The first insertion establishes pair iteration order and later duplicate entries update the rank. Every merged result must belong to the vocabulary. The short-piece scan and the priority queue for long pieces use the same rank and leftmost tie break. For byte-mapped words of at least 4096 UTF-8 bytes the numeric work runs outside the Python GIL. No Python references are held by the native table.


## Splitting and repeated records

The splitter follows `QWEN35_PATTERN` and builds a deduplicated Unicode page table once from the installed regex library. The scan for large runs is detached in bounded chunks. A string with isolated surrogates follows the Python path.

Within a plain run, each ASCII digit is an independent piece. Repeated literals between numeric fields can therefore be encoded once and replayed with the original digits. A temporary digit keeps the whitespace lookahead identical at the end of each literal. The plan stays within one run. It cannot cross cuts or special-token boundaries. Its limits are 512 distinct literals, 65,536 operations and 1 MiB of input. The ordinary split handles other runs. This creates no cross-request cache of additional text.

## Model settings

The optional `serving_meta` function projects large Qwen4 metadata onto the settings used by the server before Python parses them. If all tokenizer sections are present, it can omit the three GGUF arrays for tokens, types and merges. It preserves the other fields, including sampling defaults and the vision configuration. It never writes to the model file. The ordinary JSON loader handles small metadata, incomplete layouts, other models, older modules and parsing errors.


## Packed vocabulary

For a complete Qwen4 byte alphabet the server reads the vocabulary JSON directly into a byte pool. Each ID selects a range. A separate index resolves the full byte string to the original ID. The same bytes back the merge loader, whole-piece lookup and detokenizer. An ordinary piece cannot select a control or user-defined token by direct lookup. The server exposes spellings and IDs through read-only sequence and mapping views in ID order. The converter keeps the original Python data structures.

The pool accepts reversible byte-alphabet spellings up to 256 bytes with unique contiguous IDs and a matching type array. Other inputs take the existing loading path. Batch decoding joins raw bytes before applying the Python UTF-8 error policy, so a character can span multiple tokens. Cached pieces refer to shared integer objects created on demand, with one slot per vocabulary entry. The native vocabulary contains no prompt text.

## Token arrays over HTTP

The optional extension accepts a flat `/detokenize` request containing a sequence of unsigned 32-bit IDs and optionally a model name. The request keeps the numeric array while the normal router selects the model. The selected packed vocabulary concatenates the raw bytes before UTF-8 decoding. Other tokenizers can request the IDs as a list.

The server uses the ordinary reader for small bodies, duplicate keys, additional fields, unusual number forms and invalid input. Authorization, request limits, model selection and error handling stay in the HTTP server. The `/tokenize` reply can format large arrays directly with the same spelling and spacing as the Python encoder. The Python-only installation needs no new packages.

Run `PYTHONPATH=tools:. python3 -m unittest serve.tests.test_token_json serve.tests.test_tokenize` to check both routes.
