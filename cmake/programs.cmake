# cmake/programs.cmake - the programs: the engine (basalt), its server and session libraries, the grammar and tokenizer, basalt-bench and the image encoder sidecar.
# Included from the top-level CMakeLists.txt at its place in the order.

# `basalt` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

# which slots decode together, and what a slow window is blamed on (no GPU, no model)
add_library(serve_policy STATIC src/program/serve/batch_plan.cpp src/program/serve/decode_gaps.cpp)
target_include_directories(serve_policy PUBLIC include)
target_link_libraries(serve_policy PUBLIC platform warnings)

add_library(serve_shared STATIC src/program/serve/commands.cpp
            src/program/serve/runtime_state.cpp
            src/program/serve/batch_round.cpp
            src/program/serve/slot_window.cpp
            src/program/serve/protocol.cpp
            src/program/serve/runtime.cpp
            src/program/serve/request.cpp
            src/program/serve/request_finish.cpp
            src/program/serve/request_image.cpp
            src/program/serve/request_parse.cpp
            src/program/serve/request_prefill.cpp
            src/program/serve/request_restore.cpp
            src/program/serve/prompt_handles.cpp
            src/program/serve/shared_prompt.cpp
            src/program/serve/session_engine.cpp
            src/program/serve/session_copy.cpp
            src/program/serve/session_park.cpp
            src/program/serve/session_pool.cpp
            src/program/serve/session_request.cpp
            src/program/serve/session_request_read.cpp
            src/program/serve/session_swap.cpp
            src/program/serve/session_write.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC serve_policy adapter_files tiers model engine_session grammar tokenizer spec trace_recorder ${_gpu_runtime_target})

add_executable(basalt src/program/generate.cpp
                       src/program/generate/adapter.cpp
                       src/program/generate/configure.cpp
                       src/program/cli/arguments.cpp
                       src/program/cli/serve.cpp
                       src/program/cli/startup.cpp
                       src/program/cli/gpu.cpp)
basalt_ship_to_bin(basalt)
# the executable links cuBLAS, whose runtime DLL the hosted Windows runner lacks (only the development files are installed),
# so it cannot start there; the Linux run covers the flag for every platform
if(BUILD_TESTING AND NOT WIN32)
  string(REPLACE "." "\\." _version_regex "${PROJECT_VERSION}")
  add_executable(flag_rules_test src/program/cli/flag_rules_test.cpp)
  target_include_directories(flag_rules_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME flag_rules_test COMMAND flag_rules_test)
  # what an argument list parses to on a named model, so two builds of the parser can be compared
  add_executable(flag_dump tests/program/flag_dump.cpp src/program/cli/arguments.cpp)
  target_include_directories(flag_dump PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/cli)
  target_link_libraries(flag_dump PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
  add_executable(vram_reserve_test tests/models/vram_reserve_test.cpp)
  target_include_directories(vram_reserve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME vram_reserve_test COMMAND vram_reserve_test ${CMAKE_CURRENT_SOURCE_DIR}/docs/configuration/index.md)
  basalt_cpu_test(NAME version_flag_test COMMAND basalt --version)
  set_tests_properties(version_flag_test PROPERTIES PASS_REGULAR_EXPRESSION "^v${_version_regex}( \\([0-9a-f]+(-dirty)?\\))?\r?\n$")
  # the server asks the binary for its flags; the list is one flag a line, with its own name among them
  basalt_cpu_test(NAME list_flags_test COMMAND basalt --list-flags)
  set_tests_properties(list_flags_test PROPERTIES PASS_REGULAR_EXPRESSION "(^|\n)--list-flags\r?\n")
  if(BASALT_MODELS STREQUAL "qwen4exp" AND _qwen4exp_cuobjdump)
    basalt_cpu_test(NAME qwen4exp_kernel_stack COMMAND ${CMAKE_COMMAND}
      "-DCUOBJDUMP=${_qwen4exp_cuobjdump}" "-DBINARY=$<TARGET_FILE:basalt>"
      "-DHEADER=${_qwen4exp_stack_header}" -P "${_qwen4exp_stack_script}")
  endif()
endif()
target_include_directories(basalt PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(basalt PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
basalt_embed_manifest(basalt)
if(BASALT_BOLT)
  target_link_options(basalt PRIVATE LINKER:--emit-relocs,--no-relax)
  set(_instrumented "$<TARGET_FILE_DIR:basalt>/basalt-instrument")
  set(_fdata "${CMAKE_BINARY_DIR}/basalt.fdata")
  add_custom_target(bolt-instrument
    COMMAND "${BASALT_LLVM_BOLT}" "$<TARGET_FILE:basalt>" --instrument "--instrumentation-file=${_fdata}"
            "--instrumentation-binpath=${_instrumented}" -o "${_instrumented}"
    DEPENDS basalt VERBATIM)
  add_custom_target(bolt-optimize
    COMMAND "${BASALT_LLVM_BOLT}" "$<TARGET_FILE:basalt>" "--data=${_fdata}" --reorder-blocks=ext-tsp
            --reorder-functions=cdsort --split-functions --split-all-cold -o "$<TARGET_FILE_DIR:basalt>/basalt-bolt"
    DEPENDS basalt "${_fdata}" VERBATIM)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/doctor.cmake)   # `basalt doctor` and its tests
# `basalt serve` runs the Python server from the directory above bin/; the engine reads its expert profiles from data/profiles

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
# The commit stamp is refreshed on every build (not only at configure time), by a target that rewrites the header
# only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/basalt_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
# the engine driven as a child process and the report logic, used by basalt-bench
add_library(engine_session STATIC src/program/ppl_gate.cpp src/program/engine_session.cpp src/program/load_summary.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/model_registry.cpp src/program/host_rates.cpp
            src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC core_host platform model_file kernels_cpu Threads::Threads)   # the pool's sizing rule (auto_pool_workers)
# the flight recorder over the trace rings (trace_recorder.hpp): its thread and its JSON dumps (CPU only)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PUBLIC trace PRIVATE warnings platform Threads::Threads)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
# JSON text read and written in place (host only)
add_library(json STATIC src/program/json_scan.cpp src/program/grammar/json_value.cpp)
target_include_directories(json PUBLIC include)
target_link_libraries(json PRIVATE warnings)

add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/grammar_mask.cpp src/program/grammar/grammar_parse.cpp
            src/program/grammar/schema.cpp src/program/grammar/schema_tools.cpp src/program/grammar/schema_tool_params.cpp
            src/program/grammar/schema_free_text.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/schema_convert_rules.cpp
            src/program/grammar/schema_convert_pattern.cpp src/program/grammar/schema_convert_charset.cpp
            src/program/grammar/schema_convert_visit.cpp
            src/program/grammar/guard.cpp src/program/grammar/json_key_guard.cpp src/program/script_guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PUBLIC json platform PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp src/program/tokenizer/bpe_merge.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_glm4.cpp src/program/tokenizer/pretok_cased.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PUBLIC json platform PRIVATE warnings)
if(BUILD_TESTING)
  # built from the tokenizer sources with the standard library range checks on, so an out-of-range index aborts the test
  add_executable(tokenizer_test tests/program/tokenizer_test.cpp src/program/tokenizer/bpe.cpp src/program/tokenizer/bpe_merge.cpp
                 src/program/tokenizer/pretok_qwen35.cpp src/program/tokenizer/pretok_glm4.cpp
                 src/program/tokenizer/pretok_cased.cpp src/program/tokenizer/unicode_flags.cpp)
  if(BASALT_MODEL_DEEPSEEK41)
    target_sources(tokenizer_test PRIVATE src/models/deepseek41/tokenizer/pretok_joyai.cpp)
    target_compile_definitions(tokenizer_test PRIVATE BASALT_MODEL_DEEPSEEK41)
  endif()
  target_include_directories(tokenizer_test PRIVATE include src src/program/tokenizer)
  target_compile_definitions(tokenizer_test PRIVATE _GLIBCXX_ASSERTIONS)
  target_link_libraries(tokenizer_test PRIVATE json platform warnings)
  basalt_embed_manifest(tokenizer_test)
  if(BASALT_BUILD_BENCH)
    add_executable(tokenizer_bench tests/program/tokenizer_bench.cpp)
    target_link_libraries(tokenizer_bench PRIVATE tokenizer warnings)
    basalt_embed_manifest(tokenizer_bench)
  endif()
  basalt_cpu_test(NAME tokenizer_test COMMAND tokenizer_test)
  set_tests_properties(tokenizer_test PROPERTIES TIMEOUT 60)
endif()
# basalt-bench starts the engine, so it waits for it (add_dependencies below). Its sources are
# an object library, which does not wait: on a clean build they compile beside the engine's, not after its link.
add_library(basalt_bench_objects OBJECT src/program/bench_main.cpp src/program/bench_options.cpp src/program/bench_report.cpp
            src/program/bench_sessions.cpp src/program/quality_suite.cpp)
add_executable(basalt-bench)
target_link_libraries(basalt-bench PRIVATE basalt_bench_objects)
basalt_ship_to_bin(basalt-bench)
# host audio frontend (log-mel spectrogram + WAV/FFmpeg decoder)
add_library(audio_core STATIC
  src/audio/mel.cpp
  src/audio/ffmpeg_audio.cpp
  src/audio/decode.cpp
  src/audio/amproj.cpp)
target_include_directories(audio_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(audio_core PUBLIC vision_core model_file platform warnings)

add_library(audio_cuda STATIC
  src/audio/audio_kernels.cu
  src/audio/encoder_cuda.cu)
target_include_directories(audio_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/audio)
target_link_libraries(audio_cuda PUBLIC audio_core core CUDA::cudart_static cublas_library)

# the image encoder sidecar, bin/basalt-vision (its own project, built with this one)
add_subdirectory(tools/vision)
if(BASALT_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp PUBLIC vision_cuda)
endif()
target_link_libraries(serve_shared PUBLIC vision_core)
if(BASALT_MODEL_QWEN35 OR BASALT_MODEL_QWEN35MOE)
  target_link_libraries(dense PUBLIC vision_cuda)
endif()
if(BUILD_TESTING)
  # the host half of the vision library needs no GPU: the decode guard is checked here
  add_executable(vision_preprocess_test tests/vision/preprocess_limit_test.cpp)
  target_link_libraries(vision_preprocess_test PRIVATE vision_core)
  basalt_cpu_test(NAME vision_preprocess_test COMMAND vision_preprocess_test)
  # the image grid and canvas against the reference processor's sizes and Pillow's pixels (host only)
  add_executable(vision_resize_test tests/vision/preprocess_test.cpp)
  target_include_directories(vision_resize_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/vision)
  target_link_libraries(vision_resize_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME vision_resize_test COMMAND vision_resize_test)
  # the CPU vision encoder GEMM (bf16 and fp32 weights): bit-exact 8-lane reference, edge shapes, and invariants
  add_executable(vision_gemm_cpu_test tests/vision/gemm_cpu_test.cpp)
  target_include_directories(vision_gemm_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/vision)
  target_link_libraries(vision_gemm_cpu_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME vision_gemm_cpu_test COMMAND vision_gemm_cpu_test)
  if(BASALT_MODEL_HY4FLASH)
    basalt_gpu_test(NAME hy4_encoder_parity COMMAND hy4_encoder_parity)
  endif()
  basalt_gpu_test(NAME cls_encoder_parity COMMAND cls_encoder_parity)
  basalt_gpu_test(NAME pool_encoder_parity COMMAND pool_encoder_parity)
  add_executable(vision_layer_stream_test tests/vision/layer_stream_test.cpp)
  target_link_libraries(vision_layer_stream_test PRIVATE vision_cuda warnings)
  basalt_gpu_test(NAME vision_layer_stream_test COMMAND vision_layer_stream_test)
  set_tests_properties(vision_layer_stream_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL ON)
  # FFmpeg found at run time, or the reason it is not (any machine: CI has no FFmpeg)
  add_executable(ffmpeg_load_test tests/vision/ffmpeg_load_test.cpp)
  target_link_libraries(ffmpeg_load_test PRIVATE vision_core warnings)
  basalt_embed_manifest(ffmpeg_load_test)
  basalt_cpu_test(NAME ffmpeg_load_test COMMAND ffmpeg_load_test)
  # video sampling, canvas, timestamps and patches against the reference processor; the committed clip is decoded
  # where this machine has FFmpeg
  add_executable(video_test tests/vision/video_test.cpp)
  target_link_libraries(video_test PRIVATE vision_core warnings)
  basalt_embed_manifest(video_test)
  basalt_cpu_test(NAME video_test COMMAND video_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/video/synth.mp4)
  # a prompt's rotary positions with pictures and video groups against the reference's get_rope_index
  add_executable(mrope_positions_test tests/vision/mrope_positions_test.cpp)
  target_link_libraries(mrope_positions_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME mrope_positions_test COMMAND mrope_positions_test)
  add_executable(audio_mel_test tests/audio/mel_test.cpp)
  target_link_libraries(audio_mel_test PRIVATE audio_core warnings)
  basalt_embed_manifest(audio_mel_test)
  basalt_cpu_test(NAME audio_mel_test COMMAND audio_mel_test)
  add_executable(audio_encoder_parity tests/audio/audio_encoder_parity.cpp)
  target_link_libraries(audio_encoder_parity PRIVATE audio_cuda)
  add_executable(audio_kernels_parity tests/audio/audio_kernels_parity.cpp)
  target_link_libraries(audio_kernels_parity PRIVATE audio_cuda warnings)
  basalt_gpu_test(NAME audio_kernels_parity COMMAND audio_kernels_parity)
  # the hand-declared FFmpeg ABI against FFmpeg's own headers, where this machine has them (nothing is linked)
  find_path(BASALT_FFMPEG_HEADERS libavformat/avformat.h)
  if(BASALT_FFMPEG_HEADERS)
    add_executable(ffmpeg_abi_test tests/vision/ffmpeg_abi_test.cpp)
    target_include_directories(ffmpeg_abi_test PRIVATE include ${BASALT_FFMPEG_HEADERS})
    basalt_cpu_test(NAME ffmpeg_abi_test COMMAND ffmpeg_abi_test)
    set_tests_properties(ffmpeg_abi_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
add_dependencies(basalt-bench basalt basalt-device)
add_dependencies(basalt_bench_objects git_stamp)
add_dependencies(serve_shared git_stamp)   # the engine's INFO commit=
target_include_directories(serve_shared PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
add_dependencies(basalt git_stamp)          # `basalt --version` names the commit
target_include_directories(basalt PRIVATE ${CMAKE_BINARY_DIR}/stamp)
target_include_directories(basalt_bench_objects PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(basalt_bench_objects PUBLIC engine_session json platform warnings ${CMAKE_DL_LIBS})
basalt_embed_manifest(basalt-bench)
target_compile_definitions(basalt_bench_objects PRIVATE
  BASALT_BENCH_ENGINE="$<TARGET_FILE:basalt>"
  BASALT_BENCH_DEVICE="$<TARGET_FILE:basalt-device>"
  BASALT_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
  BASALT_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  BASALT_BENCH_BUILD_TYPE="$<CONFIG>"
  BASALT_BENCH_CUDA="${CMAKE_CUDA_COMPILER_VERSION}")
