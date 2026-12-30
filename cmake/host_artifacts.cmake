# Host dependencies for the experimental AMD builds.
add_library(json STATIC src/program/json_scan.cpp src/program/grammar/json_value.cpp)
target_include_directories(json PUBLIC include)
target_link_libraries(json PRIVATE warnings)

# LoRA adapters and control vectors read from their files (host only)
add_library(adapter_files STATIC src/adapter/adapter.cpp src/adapter/read_gguf.cpp src/adapter/read_peft.cpp)
target_link_libraries(adapter_files PUBLIC artifact json platform warnings)

add_executable(basalt-dequant src/artifact/dequant.cpp)
target_link_libraries(basalt-dequant PRIVATE artifact)
basalt_embed_manifest(basalt-dequant)
# this file is nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(basalt-dequant PRIVATE DEQUANT_SELFTEST)
if(BUILD_TESTING)
  add_executable(buffer_arena_test tests/core/buffer_arena_test.cpp)
  target_include_directories(buffer_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(buffer_arena_test PRIVATE warnings)
  basalt_cpu_test(NAME buffer_arena_test COMMAND buffer_arena_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE artifact)
  basalt_embed_manifest(gguf_reader_test)
  basalt_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # adapter files: PEFT and GGUF against each other, sums, refusals, damaged headers (synthetic)
  add_executable(adapter_read_test tests/adapter/adapter_read_test.cpp)
  target_link_libraries(adapter_read_test PRIVATE adapter_files)
  basalt_embed_manifest(adapter_read_test)
  basalt_cpu_test(NAME adapter_read_test COMMAND adapter_read_test)
endif()

# Shared scalar GGUF row decoders.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The reference quantizers round with nearest_int(), a float add of 1.5 * 2^23 to the scaled value. GNU C contracts
# that product and add into one FMA (-ffp-contract=fast) wherever the compile flags carry FMA (-march=native, x86-64-v3),
# and the single rounding gives other ties than the build without it: the Q8_K reference then differs from the AVX2
# quantizer it is the parity reference for (native_expert_parity_q8k_quant). Keep the rounding of the baseline build.
target_compile_options(ggml_quants PRIVATE $<$<C_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)

add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp src/program/tokenizer/bpe_merge.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_glm4.cpp src/program/tokenizer/pretok_cased.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PUBLIC json platform PRIVATE warnings)
