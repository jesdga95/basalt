# basalt: a local inference engine for one NVIDIA GPU.
cmake_minimum_required(VERSION 3.24)
# The compute capability defaults by target architecture (120 on x86-64, 121 on Arm64), which is known only after
# project(): cmake/target_arch.cmake sets it there when the caller named none.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_basalt_cuda_arch_default ON)
endif()
# The generator, its build tool and nvcc, before project() runs any of them (cmake/requirements.cmake).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/requirements.cmake)
basalt_check_build_tools()
# Set the default after reading the toolchain and before enabling the languages.
list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
project(basalt VERSION 0.7.3 LANGUAGES C CXX CUDA)
list(REMOVE_ITEM CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if("${CMAKE_PROJECT_TOP_LEVEL_INCLUDES}" STREQUAL "")
  unset(CMAKE_PROJECT_TOP_LEVEL_INCLUDES)
endif()
basalt_check_host_compiler()
include(cmake/target_arch.cmake)
# The version reaches the sources that print it as a header (on the include path of the targets that hold them), not
# as a definition on every compile command: a new version recompiles those sources alone.
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/basalt_version.h
     CONTENT "#define BASALT_VERSION \"@PROJECT_VERSION@\"\n" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build the tests and parity programs" OFF)
option(BASALT_BUILD_BENCH "Build microbenchmark executables when BUILD_TESTING is ON" OFF)
# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
# Optional peer architectures: building the peer-tier kernels for sm_89 (Ada) in addition to sm_120
# allows a non-Blackwell card to serve as the expert tier, but adds build time.
option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)
option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)
option(BASALT_NVTX "NVTX ranges and marks in domain basalt (header-only, no cost without a tool attached)" ON)
# The define and the include stay global on purpose: trace.hpp's inline Scope/mark must compile the same in every
# translation unit. A CUDA toolkit installed without its nvtx3 headers builds with NVTX off.
if(BASALT_NVTX)
  find_path(BASALT_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH)
  if(BASALT_NVTX_INCLUDE_DIR)
    add_compile_definitions(BASALT_NVTX=1)
    include_directories(SYSTEM ${BASALT_NVTX_INCLUDE_DIR})
    # The NVTX headers include <windows.h>, so trace.hpp carries it into engine code: the two defines of
    # platform/win.hpp keep its min and max macros from breaking std::min and std::max there.
    if(WIN32)
      add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
  else()
    message(STATUS "basalt: NVTX off, the CUDA toolkit has no nvtx3/nvToolsExt.h")
  endif()
endif()
if(BUILD_TESTING)
  enable_testing()
endif()

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
function(_basalt_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(basalt_cpu_test)
  _basalt_labelled_test(cpu ${ARGN})
endfunction()
function(basalt_gpu_test)
  _basalt_labelled_test(gpu ${ARGN})
endfunction()

# the toolkit libraries (cudart, cuBLAS) come from the CUDA compiler's own toolkit: without a root, FindCUDAToolkit can take
# them from a distribution package's library root instead (Debian's nvidia-cuda-toolkit), an older cuBLAS beside a newer nvcc
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
  set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
endif()
# the CUDA language gives the .cu compile rules but not the imported targets, so the runtime is brought in explicitly
# for the host-side programs that call it themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# When PEER_ADA or PEER_AMPERE is enabled, peer kernels (Q8_1/Q2_0 expert rows, standard CUDA) additionally
# compile for sm_89 (Ada) or sm_86 / sm_80 (Ampere) so a non-Blackwell card can serve as the expert tier.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: one capability, 12.0 or 12.1 (BASALT_CUDA_CC).
message(STATUS "basalt: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
# The CUDA runtime is linked statically everywhere (CUDA code takes it so by default, CMAKE_CUDA_RUNTIME_LIBRARY), so a
# program never needs a cudart library at run time; only the driver's own library loads. cuBLAS is reached through
# `cublas_library` (cmake/cublas.cmake), never linked.
set(_gpu_runtime_target CUDA::cudart_static)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# MSVC reports __cplusplus as 199711L unless /Zc:__cplusplus is given. cuda.h applies alignas(TENSOR_MAP_ALIGN) to
# CUtensorMap only when __cplusplus says C++11 or later, so without the option the type keeps the 8-byte alignment
# of its single array member and the TMA descriptors inside a __grid_constant__ kernel-argument struct fault on a
# misaligned address. The option has to be global: the alignment is decided in the translation unit that reads the
# header, which is not necessarily one that links the target carrying a compile option.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:C>:/Zc:__cplusplus>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
  # nvcc takes host-compiler options through -Xcompiler, and this reaches every CUDA target.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:__cplusplus")
endif()
# CCCL in CUDA 13.2 and later rejects cl.exe's traditional preprocessor (C1189); nvcc's default Windows host is cl.exe.
if(WIN32)
  file(TO_CMAKE_PATH "${CMAKE_CUDA_HOST_COMPILER}" _cuda_host)
  get_filename_component(_cuda_host "${_cuda_host}" NAME)
  string(TOLOWER "${_cuda_host}" _cuda_host)
  if(_cuda_host STREQUAL "" OR _cuda_host MATCHES "^cl(\\.exe)?$")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
  endif()
endif()

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cublas.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/python_env.cmake)

# BASALT_MODELS: which models this build contains (all by default).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/engine_flags.cmake)

# The application manifest, for every program that names a file path in its command line. Windows decodes argv and
# the CRT's narrow opens in the machine's ANSI code page unless the image says otherwise, so the same pack path
# opens at one call site and fails at another. The manifest says the process code page is UTF-8 and that long paths
# are in use; `link.exe` merges the file into the RT_MANIFEST resource it already writes, so there is no mt.exe step
# and no external .manifest beside the exe. Nothing changes on Linux, where a path is bytes.
set(_basalt_manifest ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/basalt.exe.manifest)
function(basalt_embed_manifest target)
  if(MSVC)
    target_link_options(${target} PRIVATE "/MANIFEST:EMBED" "/MANIFESTINPUT:${_basalt_manifest}")
    # a manifest edit has to relink the program, and the link command is the only thing that reads the file
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_basalt_manifest})
  endif()
endfunction()

# The vector-extension flags per file, in each compiler's spelling. MSVC has no per-feature ISA switches: /arch:
# turns on the whole rung (and a TU built with it may use those instructions anywhere in itself, exactly as the
# GNU flags do), so the run-time probe still decides which of these objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avx1_flags "/arch:AVX")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
  # -mno-avx512f keeps the file below EVEX under a global -march=native: there vpdpbssd lands on ymm16+, which
  # only its AVX10.2 form encodes, so the assembler refuses it or emits an instruction AVX-512 CPUs do not run.
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx")
endif()

# ---- artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/rope_flags.cpp src/model/route_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE BASALT_KNOWN_MODELS="${_basalt_known}" BASALT_BUILT_MODELS="${_basalt_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC artifact warnings)

if(BASALT_MODEL_QWEN4EXP)
add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/peers.cpp
  src/models/qwen4exp/load/split.cpp
  src/models/qwen4exp/load/dense_i8.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/prompt_split.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/commands.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_split.cpp
  src/models/qwen4exp/serve/session.cpp
  src/models/qwen4exp/serve/slots.cpp
  src/models/qwen4exp/serve/prompt_read.cpp
  src/models/qwen4exp/serve/serve.cpp
  src/models/qwen4exp/serve/solo.cpp
  src/models/qwen4exp/serve/vision.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/control_vectors.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/engine_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_qwen4exp PUBLIC model tokenizer serve_shared model_qwen4exp_engine engine_session grammar model_qwen4exp_prefill spec ${_gpu_runtime_target})
find_program(_qwen4exp_cuobjdump NAMES cuobjdump
  HINTS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH NO_CACHE)
if(_qwen4exp_cuobjdump)
  # qwen4exp and the shared CUDA archives it links into basalt. The linked-binary test checks coverage.
  set(_qwen4exp_kernel_archives
    core kernels kernels_tile window_gemm fp8_tma mmq
    prefill_i8 prefill_q8 prefill_fp4 prefill_mxfp8 vision_cuda
    model_qwen4exp_kernels model_qwen4exp_hc_fp8_mix model_qwen4exp_prefill model_qwen4exp_moe_fused)
  set(_qwen4exp_stack_inputs)
  foreach(_archive IN LISTS _qwen4exp_kernel_archives)
    list(APPEND _qwen4exp_stack_inputs "$<TARGET_FILE:${_archive}>")
  endforeach()
  set(_qwen4exp_stack_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/qwen4exp/$<CONFIG>")
  set(_qwen4exp_stack_header "${_qwen4exp_stack_dir}/qwen4exp_kernel_stack.hpp")
  set(_qwen4exp_stack_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_kernel_stack.cmake")
  add_custom_command(OUTPUT "${_qwen4exp_stack_header}"
    COMMAND "${CMAKE_COMMAND}" "-DCUOBJDUMP=${_qwen4exp_cuobjdump}"
      "-DINPUTS=${_qwen4exp_stack_inputs}" "-DOUTPUT=${_qwen4exp_stack_header}" -P "${_qwen4exp_stack_script}"
    DEPENDS ${_qwen4exp_kernel_archives} "${_qwen4exp_stack_script}" "${_qwen4exp_cuobjdump}"
    COMMENT "Measuring qwen4exp kernel stack sizes"
    VERBATIM)
  target_sources(model_qwen4exp PRIVATE "${_qwen4exp_stack_header}")
  target_include_directories(model_qwen4exp PRIVATE "${_qwen4exp_stack_dir}")
  target_compile_definitions(model_qwen4exp PRIVATE BASALT_QWEN4EXP_HAS_KERNEL_STACK)
endif()
if(BUILD_TESTING)
  # a peer's deal: the experts the main card lacks, then copies of its coldest in the room left (CPU only)
  add_executable(qwen4exp_peer_deal_test tests/models/qwen4exp/load/peer_deal_test.cpp src/model/multi_gpu.cpp
                 src/model/peer_hooks.cpp src/model/split_hooks.cpp)
  target_include_directories(qwen4exp_peer_deal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_peer_deal_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_peer_deal_test COMMAND qwen4exp_peer_deal_test)
  add_executable(qwen4exp_tier_rank_test tests/models/qwen4exp/serve/tier_rank_test.cpp)
  target_include_directories(qwen4exp_tier_rank_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_tier_rank_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_tier_rank_test COMMAND qwen4exp_tier_rank_test)
  add_executable(qwen4exp_verify_table_puts_test tests/models/qwen4exp/verify_table_puts_test.cpp)
  target_include_directories(qwen4exp_verify_table_puts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_verify_table_puts_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_verify_table_puts_test COMMAND qwen4exp_verify_table_puts_test)
  add_executable(qwen4exp_slot_read_test tests/models/qwen4exp/serve/slot_read_test.cpp)
  target_include_directories(qwen4exp_slot_read_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_slot_read_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_slot_read_test COMMAND qwen4exp_slot_read_test)
  # the reading_ claim protocol: a read's claim gates the serving round's reclaim of the kept buffers (host only)
  add_executable(qwen4exp_reading_claims_test tests/models/qwen4exp/serve/reading_claims_test.cpp)
  target_include_directories(qwen4exp_reading_claims_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_reading_claims_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_reading_claims_test COMMAND qwen4exp_reading_claims_test)
  # the drafter's last-layer tap is the model's end, not a prompt split's stage end (#2082; host only)
  add_executable(qwen4exp_prefill_tap_slot_test tests/models/qwen4exp/prefill/prefill_tap_slot_test.cpp)
  target_include_directories(qwen4exp_prefill_tap_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_prefill_tap_slot_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_prefill_tap_slot_test COMMAND qwen4exp_prefill_tap_slot_test)
  # the elastic KV line's text: the one-card line, then a part per later card (host only)
  add_executable(qwen4exp_kv_line_test tests/models/qwen4exp/serve/kv_line_test.cpp)
  target_include_directories(qwen4exp_kv_line_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_kv_line_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_kv_line_test COMMAND qwen4exp_kv_line_test)
  # which --kv formats run with batch slots, and the refusal for the rest (host only)
  add_executable(qwen4exp_kv_batch_test tests/models/qwen4exp/cli/kv_batch_test.cpp)
  target_include_directories(qwen4exp_kv_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_kv_batch_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_kv_batch_test COMMAND qwen4exp_kv_batch_test)
  # auto-sized batch window row bounds (full-resident vs partial-resident cards, host only)
  add_executable(qwen4exp_window_rows_test tests/models/qwen4exp/load/window_rows_test.cpp)
  target_include_directories(qwen4exp_window_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_window_rows_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_window_rows_test COMMAND qwen4exp_window_rows_test)
  # layer-split post-cache VRAM budget, slot clamping, min borrowable cache and prompt OOM advice (host only)
  add_executable(qwen4exp_split_budget_test tests/models/qwen4exp/load/split_budget_test.cpp)
  target_include_directories(qwen4exp_split_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_split_budget_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_split_budget_test COMMAND qwen4exp_split_budget_test)
  # the geometry a pack's metadata states: the two shapes, the refusals and the knobs (host only)
  add_executable(qwen4exp_meta_test tests/models/qwen4exp/meta_test.cpp)
  target_include_directories(qwen4exp_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_meta_test PRIVATE artifact warnings)
  basalt_cpu_test(NAME qwen4exp_meta_test COMMAND qwen4exp_meta_test)

  # which card holds each int8 projection (meta.dense_i8) and where in its block (host only)
  add_executable(qwen4exp_dense_i8_test tests/models/qwen4exp/dense_i8_test.cpp)
  target_include_directories(qwen4exp_dense_i8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dense_i8_test PRIVATE model_file artifact warnings)
  basalt_cpu_test(NAME qwen4exp_dense_i8_test COMMAND qwen4exp_dense_i8_test)
  # what the DFlash 2 loader accepts from a pack: tensor spans and the shapes it rounds (host only)
  add_executable(qwen4exp_dflash2_checks_test tests/models/qwen4exp/dflash2_checks_test.cpp)
  target_include_directories(qwen4exp_dflash2_checks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dflash2_checks_test PRIVATE model_file artifact warnings)
  basalt_cpu_test(NAME qwen4exp_dflash2_checks_test COMMAND qwen4exp_dflash2_checks_test)
  add_executable(qwen4exp_dflash2_proposal_test tests/models/qwen4exp/dflash2_proposal_test.cpp)
  target_include_directories(qwen4exp_dflash2_proposal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(qwen4exp_dflash2_proposal_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_dflash2_proposal_test COMMAND qwen4exp_dflash2_proposal_test)
  # the host bytes a server locks after the expert cache is sized: the experts' RAM copy and the checkpoint pool (host only)
  add_executable(qwen4exp_pin_plan_test tests/models/qwen4exp/pin_plan_test.cpp)
  target_include_directories(qwen4exp_pin_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_pin_plan_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_pin_plan_test COMMAND qwen4exp_pin_plan_test)
  # what the draft layer's load() allocates from VRAM: the dense section plus the routed experts' blobs (host only)
  add_executable(mtp_plan_bytes_test tests/models/qwen4exp/mtp_plan_bytes_test.cpp)
  target_include_directories(mtp_plan_bytes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_plan_bytes_test PRIVATE model_qwen4exp warnings)
  basalt_cpu_test(NAME mtp_plan_bytes_test COMMAND mtp_plan_bytes_test)
  # the draft pages a slot copy takes from a sequence that ran on past its end (host only)
  add_executable(mtp_store_span_test tests/models/qwen4exp/mtp_store_span_test.cpp)
  target_include_directories(mtp_store_span_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_store_span_test PRIVATE model_qwen4exp warnings)
  basalt_cpu_test(NAME mtp_store_span_test COMMAND mtp_store_span_test)
  # the dmtp section's kernels: the tap layouts, the positions and the selector's mix (a GPU check)
  add_executable(qwen4exp_dmtp_ops_test tests/models/qwen4exp/dmtp_ops_test.cpp src/models/qwen4exp/kernels/dmtp_ops.cu)
  target_include_directories(qwen4exp_dmtp_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_dmtp_ops_test PRIVATE ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen4exp_dmtp_ops_test COMMAND qwen4exp_dmtp_ops_test)
  add_executable(qwen4exp_dmtp_forward_test tests/models/qwen4exp/dmtp_forward_test.cpp src/models/qwen4exp/decode/dmtp.cpp src/models/qwen4exp/decode/dmtp_load.cpp
    src/models/qwen4exp/decode/native_head.cpp)
  target_include_directories(qwen4exp_dmtp_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_dmtp_forward_test PRIVATE model_qwen4exp_kernels window_gemm core model ${_gpu_runtime_target})
# per-phase sampling (thinking temperature until the closing token), host only
  add_executable(qwen4exp_phase_sampler_test tests/models/qwen4exp/phase_sampler_test.cpp)
  target_include_directories(qwen4exp_phase_sampler_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_phase_sampler_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_phase_sampler_test COMMAND qwen4exp_phase_sampler_test)

endif()
endif()

if(BASALT_MODEL_HY4FLASH)
add_library(hy4flash_kernels STATIC src/models/hy4flash/kernels/mla.cu src/models/hy4flash/kernels/ops.cu
  src/models/hy4flash/kernels/indexer.cu)
target_include_directories(hy4flash_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hy4flash_kernels PUBLIC prefill_q8 ${_gpu_runtime_target})
add_library(model_hy4flash STATIC src/models/hy4flash/adapter.cpp src/models/hy4flash/pretok_hy4.cpp src/models/hy4flash/pack.cpp
  src/models/hy4flash/model.cpp src/models/hy4flash/session.cpp src/models/hy4flash/session_attention.cpp src/models/hy4flash/session_batch.cpp src/models/hy4flash/session_bufs.cpp
  src/models/hy4flash/session_decode.cpp src/models/hy4flash/session_engram.cpp src/models/hy4flash/session_moe.cpp src/models/hy4flash/session_moe_prompt.cpp src/models/hy4flash/session_ops.cpp
  src/models/hy4flash/session_prompt.cpp src/models/hy4flash/session_ring.cpp src/models/hy4flash/session_run.cpp src/models/hy4flash/session_state.cpp
  src/models/hy4flash/vision.cpp src/models/hy4flash/vision_encoder.cpp)
target_include_directories(model_hy4flash PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_hy4flash PUBLIC model tokenizer hy4flash_kernels expert_tier tiers window_gemm mmq prefill_fp4 prefill_q8 peer_share kernels core vision_cuda ${_gpu_runtime_target})
# the DFly2 drafter (src/models/hy4flash/dfly*)
add_library(hy4flash_dfly_kernels STATIC src/models/hy4flash/dfly_kernels.cu)
target_include_directories(hy4flash_dfly_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hy4flash_dfly_kernels PUBLIC ${_gpu_runtime_target})
target_sources(model_hy4flash PRIVATE src/models/hy4flash/dfly.cpp src/models/hy4flash/dfly_meta.cpp)
target_link_libraries(model_hy4flash PUBLIC hy4flash_dfly_kernels)
if(BUILD_TESTING)
  add_executable(hy4flash_dfly_test src/models/hy4flash/dfly_test.cpp src/models/hy4flash/dfly_meta.cpp)
  target_include_directories(hy4flash_dfly_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_dfly_test PRIVATE core)
  basalt_cpu_test(NAME hy4flash_dfly_test COMMAND hy4flash_dfly_test)
  add_executable(hy4flash_dfly_parity src/models/hy4flash/dfly_parity.cpp)
  target_include_directories(hy4flash_dfly_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_dfly_parity PRIVATE model_hy4flash hy4flash_dfly_kernels hy4flash_kernels kernels core ${_gpu_runtime_target})
  basalt_gpu_test(NAME hy4flash_dfly_parity COMMAND hy4flash_dfly_parity)
  add_executable(hy4flash_dfly_real src/models/hy4flash/dfly_real.cpp)
  target_include_directories(hy4flash_dfly_real PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_dfly_real PRIVATE model_hy4flash hy4flash_dfly_kernels hy4flash_kernels kernels core ${_gpu_runtime_target})
endif()
if(BUILD_TESTING)
  add_executable(hy4flash_kernels_parity src/models/hy4flash/kernels/kernels_parity.cpp
                 src/models/hy4flash/kernels/kernels_parity_mla.cpp
                 src/models/hy4flash/kernels/kernels_parity_indexer.cpp
                 src/models/hy4flash/kernels/kernels_parity_experts.cpp)
  target_include_directories(hy4flash_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(hy4flash_kernels_parity PRIVATE hy4flash_kernels window_gemm mmq prefill_fp4 prefill_q8 kernels ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME hy4flash_kernels_parity COMMAND hy4flash_kernels_parity)
  add_executable(hy4flash_context_policy_test src/models/hy4flash/context_policy_test.cpp)
  target_include_directories(hy4flash_context_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME hy4flash_context_policy_test COMMAND hy4flash_context_policy_test)
  add_executable(hy4flash_vision_test src/models/hy4flash/vision_test.cpp src/models/hy4flash/vision.cpp)
  target_include_directories(hy4flash_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_vision_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME hy4flash_vision_test COMMAND hy4flash_vision_test ${CMAKE_CURRENT_SOURCE_DIR}/assets/basalt-lockup-light.png)
  add_executable(hy4flash_pretok_test src/models/hy4flash/pretok_test.cpp src/models/hy4flash/pretok_hy4.cpp)
  target_include_directories(hy4flash_pretok_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(hy4flash_pretok_test PRIVATE tokenizer)
  basalt_cpu_test(NAME hy4flash_pretok_test COMMAND hy4flash_pretok_test)
endif()
endif()

if(BASALT_MODEL_GEMMA4)
add_library(gemma4_kernels STATIC src/models/gemma4/kernels/attn.cu src/models/gemma4/kernels/attn_mma.cu
  src/models/gemma4/kernels/glue.cu)
target_include_directories(gemma4_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gemma4_kernels PUBLIC ${_gpu_runtime_target})
add_library(model_gemma4 STATIC src/models/gemma4/adapter.cpp src/models/gemma4/pack.cpp src/models/gemma4/model.cpp
  src/models/gemma4/prompt.cpp src/models/gemma4/session.cpp src/models/gemma4/session_decode.cpp src/models/gemma4/session_forward.cpp
  src/models/gemma4/session_prompt.cpp src/models/gemma4/session_state.cpp src/models/gemma4/vision.cpp src/models/gemma4/vision_encoder.cpp
  src/models/gemma4/experts.cpp)
target_include_directories(model_gemma4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_gemma4 PUBLIC model engine_session gemma4_kernels expert_tier tiers kernels kernels_cpu window_gemm prefill_fp8 prefill_fp4 prefill_mxfp8 core
  vision_cuda ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(gemma4_kernels_parity src/models/gemma4/kernels/kernels_parity.cpp
                 src/models/gemma4/kernels/kernels_parity_experts.cpp)
  target_include_directories(gemma4_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(gemma4_kernels_parity PRIVATE gemma4_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME gemma4_kernels_parity COMMAND gemma4_kernels_parity)
  add_executable(gemma4_vision_test src/models/gemma4/vision_test.cpp src/models/gemma4/vision.cpp)
  target_include_directories(gemma4_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(gemma4_vision_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME gemma4_vision_test COMMAND gemma4_vision_test)
  # the encoder on the real projector: plans, times and the rows for an outside reference (not a ctest: needs the pack)
  add_executable(gemma4_vision_parity src/models/gemma4/vision_parity.cpp src/models/gemma4/vision.cpp)
  target_include_directories(gemma4_vision_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(gemma4_vision_parity PRIVATE vision_cuda)
endif()
endif()

if(BASALT_MODEL_ERNIE55)
  include(src/models/ernie55/ernie55.cmake)
endif()

if(BASALT_MODEL_INKLING2)
add_library(inkling2_kernels STATIC src/models/inkling2/kernels/ops.cu src/models/inkling2/kernels/attn.cu
  src/models/inkling2/kernels/glue.cu src/models/inkling2/kernels/dspark.cu src/models/inkling2/kernels/dflash2.cu
  src/models/inkling2/kernels/attn_prompt.cu src/models/inkling2/kernels/prompt_ops.cu)
target_include_directories(inkling2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# the routed experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(inkling2_experts STATIC src/models/inkling2/kernels/experts.cu)
set_target_properties(inkling2_experts PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(inkling2_experts PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(inkling2_experts PUBLIC ${_gpu_runtime_target})
target_link_libraries(inkling2_kernels PUBLIC inkling2_experts ${_gpu_runtime_target})
add_library(model_inkling2 STATIC src/models/inkling2/adapter.cpp src/models/inkling2/pretok_inkling2.cpp
  src/models/inkling2/pack.cpp src/models/inkling2/model.cpp src/models/inkling2/model_experts.cpp src/models/inkling2/model_loans.cpp src/models/inkling2/session.cpp src/models/inkling2/session_decode.cpp src/models/inkling2/session_forward.cpp src/models/inkling2/session_prompt.cpp src/models/inkling2/session_state.cpp src/models/inkling2/walk.cpp
  src/models/inkling2/prompt.cpp src/models/inkling2/prompt_layer.cpp src/models/inkling2/vision.cpp src/models/inkling2/vision_encoder.cpp
  src/models/inkling2/dspark.cpp src/models/inkling2/dspark_batch.cpp src/models/inkling2/dspark_hook.cpp src/models/inkling2/dflash2.cpp src/models/inkling2/dflash2_hook.cpp src/models/inkling2/draft_vocab.cpp src/models/inkling2/spill.cpp
  src/models/inkling2/cpu_experts.cpp)
target_include_directories(model_inkling2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_inkling2 PUBLIC model tokenizer engine_session inkling2_kernels tiers kernels kernels_cpu window_gemm mmq prefill_fp4 prefill_mxfp8 prefill_q8 core vision_cuda ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(inkling2_kernels_parity src/models/inkling2/kernels/kernels_parity.cpp
                 src/models/inkling2/kernels/kernels_parity_batch.cpp
                 src/models/inkling2/kernels/kernels_parity_cpu_abort.cpp
                 src/models/inkling2/kernels/kernels_parity_cpu_ring.cpp
                 src/models/inkling2/kernels/kernels_parity_decode.cpp)
  target_include_directories(inkling2_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_kernels_parity PRIVATE inkling2_kernels kernels ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_kernels_parity COMMAND inkling2_kernels_parity)
  # the tensor-core routed experts and their finish (CPU reference, the replaced kernels, bits alone and batched); --bench
  add_executable(inkling2_experts_parity src/models/inkling2/kernels/experts_parity.cpp)
  target_include_directories(inkling2_experts_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_experts_parity PRIVATE inkling2_kernels kernels ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_experts_parity COMMAND inkling2_experts_parity)
  add_executable(inkling2_kv_int8_parity src/models/inkling2/kernels/kv_int8_parity.cu
                 src/models/inkling2/kernels/kv_int8_parity_bench.cu)
  target_include_directories(inkling2_kv_int8_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(inkling2_kv_int8_parity PRIVATE inkling2_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_kv_int8_parity COMMAND inkling2_kv_int8_parity)
  add_executable(inkling2_kv_nvfp4_parity src/models/inkling2/kernels/kv_nvfp4_parity.cu)
  target_include_directories(inkling2_kv_nvfp4_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(inkling2_kv_nvfp4_parity PRIVATE inkling2_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_kv_nvfp4_parity COMMAND inkling2_kv_nvfp4_parity)
  add_executable(inkling2_dspark_parity src/models/inkling2/kernels/dspark_parity.cpp
                 src/models/inkling2/kernels/dspark_parity_head.cpp)
  target_include_directories(inkling2_dspark_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_dspark_parity PRIVATE inkling2_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_dspark_parity COMMAND inkling2_dspark_parity)
  add_executable(inkling2_dflash2_parity src/models/inkling2/kernels/dflash2_parity.cpp
                 src/models/inkling2/kernels/dflash2_parity_top16.cpp)
  target_include_directories(inkling2_dflash2_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_dflash2_parity PRIVATE inkling2_kernels kernels window_gemm prefill_fp4 ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_dflash2_parity COMMAND inkling2_dflash2_parity)
  add_executable(inkling2_prompt_parity src/models/inkling2/kernels/prompt_parity.cpp
                 src/models/inkling2/kernels/prompt_parity_attention.cpp
                 src/models/inkling2/kernels/prompt_parity_experts.cpp)
  target_include_directories(inkling2_prompt_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_prompt_parity PRIVATE inkling2_kernels kernels mmq prefill_q8 window_gemm prefill_fp4 ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_prompt_parity COMMAND inkling2_prompt_parity)
  add_executable(inkling2_pretok_test src/models/inkling2/pretok_test.cpp src/models/inkling2/pretok_inkling2.cpp)
  target_include_directories(inkling2_pretok_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(inkling2_pretok_test PRIVATE tokenizer)
  basalt_cpu_test(NAME inkling2_pretok_test COMMAND inkling2_pretok_test)
  # the 337 entries only ignore_merges reaches, against the official tokenizer (skipped without the pack)
  add_executable(inkling2_tokenizer_test src/models/inkling2/tokenizer_test.cpp src/models/inkling2/pretok_inkling2.cpp)
  target_include_directories(inkling2_tokenizer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(inkling2_tokenizer_test PRIVATE tokenizer core)
  basalt_cpu_test(NAME inkling2_tokenizer_test COMMAND inkling2_tokenizer_test
                  ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/inkling2/ignore_merges.tsv
                  ${CMAKE_CURRENT_SOURCE_DIR}/models/Inkling-2-Mini-NVFP4-DQ8.basalt)
  set_tests_properties(inkling2_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(inkling2_walk_test src/models/inkling2/walk_test.cpp src/models/inkling2/walk.cpp src/models/inkling2/pack.cpp)
  target_include_directories(inkling2_walk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(inkling2_walk_test PRIVATE core)
  basalt_cpu_test(NAME inkling2_walk_test COMMAND inkling2_walk_test)
  add_executable(inkling2_draft_vocab_test src/models/inkling2/draft_vocab_test.cpp src/models/inkling2/draft_vocab.cpp)
  target_include_directories(inkling2_draft_vocab_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(inkling2_draft_vocab_test PRIVATE core)
  basalt_cpu_test(NAME inkling2_draft_vocab_test COMMAND inkling2_draft_vocab_test)
  add_executable(inkling2_spill_test src/models/inkling2/spill_test.cpp src/models/inkling2/spill.cpp)
  target_include_directories(inkling2_spill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_spill_test COMMAND inkling2_spill_test)
  add_executable(inkling2_peer_prefill_arena_test src/models/inkling2/peer_prefill_arena_test.cpp)
  target_include_directories(inkling2_peer_prefill_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_peer_prefill_arena_test COMMAND inkling2_peer_prefill_arena_test)
  add_executable(inkling2_loan_layout_test src/models/inkling2/loan_layout_test.cpp)
  target_include_directories(inkling2_loan_layout_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_loan_layout_test COMMAND inkling2_loan_layout_test)
  add_executable(inkling2_copy_heat_test src/models/inkling2/copy_heat_test.cpp)
  target_include_directories(inkling2_copy_heat_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_copy_heat_test COMMAND inkling2_copy_heat_test)
  add_executable(inkling2_wide_chunk_test src/models/inkling2/wide_chunk_test.cpp)
  target_include_directories(inkling2_wide_chunk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_wide_chunk_test COMMAND inkling2_wide_chunk_test)
  add_executable(inkling2_fill_drain_test src/models/inkling2/fill_drain_test.cpp)
  target_include_directories(inkling2_fill_drain_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_fill_drain_test COMMAND inkling2_fill_drain_test)
  add_executable(inkling2_window_plan_test src/models/inkling2/kernels/window_plan_test.cpp)
  target_include_directories(inkling2_window_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_window_plan_test COMMAND inkling2_window_plan_test)
  add_executable(inkling2_slices_test src/models/inkling2/kernels/slices_test.cpp)
  target_include_directories(inkling2_slices_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_slices_test COMMAND inkling2_slices_test)
  add_executable(inkling2_expert_map_test src/models/inkling2/expert_map_test.cpp)
  target_include_directories(inkling2_expert_map_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_expert_map_test COMMAND inkling2_expert_map_test)
  add_executable(inkling2_vision_test src/models/inkling2/vision_test.cpp src/models/inkling2/vision.cpp)
  target_include_directories(inkling2_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(inkling2_vision_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME inkling2_vision_test COMMAND inkling2_vision_test ${CMAKE_CURRENT_SOURCE_DIR}/assets/basalt-lockup-light.png
                  ${CMAKE_CURRENT_SOURCE_DIR}/docs/assets/basalt-format.png)
  # the image encoder on the real projector: CUDA against CPU per stage, the encode time, rows for an outside reference
  add_executable(inkling2_vision_parity src/models/inkling2/vision_parity.cpp src/models/inkling2/vision.cpp)
  target_include_directories(inkling2_vision_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(inkling2_vision_parity PRIVATE vision_cuda)
  # parked conversation round-trip: save_cells / restore_cells + running_state / running_restored + drafter window
  # (Inkling 2 pack: argument or BASALT_INKLING2_PACK; skipped without one)
  add_executable(inkling2_checkpoint_round_trip tests/models/inkling2/checkpoint_round_trip.cpp)
  target_link_libraries(inkling2_checkpoint_round_trip PRIVATE model_inkling2 ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_checkpoint_round_trip COMMAND inkling2_checkpoint_round_trip)
  set_tests_properties(inkling2_checkpoint_round_trip PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
endif()

if(BASALT_MODEL_DEEPSEEK41)
add_library(model_deepseek41 STATIC src/models/deepseek41/adapter.cpp src/models/deepseek41/tokenizer/pretok_joyai.cpp src/models/deepseek41/pack.cpp
  src/models/deepseek41/model.cpp src/models/deepseek41/session.cpp src/models/deepseek41/session_batch.cpp src/models/deepseek41/session_decode.cpp src/models/deepseek41/session_prompt.cpp
  src/models/deepseek41/session_state.cpp src/models/deepseek41/session_step.cpp src/models/deepseek41/layer_ops.cpp
  src/models/deepseek41/ops_kernels.cpp src/models/deepseek41/ops_kernels_attn.cpp src/models/deepseek41/ops_kernels_routed.cpp src/models/deepseek41/prompt_host.cpp src/models/deepseek41/ops.cu
  src/models/deepseek41/prefill.cpp src/models/deepseek41/prefill_ffn.cpp src/models/deepseek41/prefill_ffn_ahead.cpp src/models/deepseek41/prefill_ffn_stq.cpp src/models/deepseek41/stq_peer_prefill.cpp src/models/deepseek41/prefill_ffn.cu src/models/deepseek41/attn_batch.cpp src/models/deepseek41/attn_dense.cu
  src/models/deepseek41/dspark.cpp src/models/deepseek41/dspark_load.cpp src/models/deepseek41/dspark_run.cpp src/models/deepseek41/dspark_kernels.cu)
target_include_directories(model_deepseek41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_deepseek41 PUBLIC model tokenizer serve_shared deepseek41_kernels deepseek41_attn deepseek41_vision expert_tier tiers mmq peer_share kernels core ${_gpu_runtime_target})
endif()

if(BASALT_MODEL_QWEN35 OR BASALT_MODEL_QWEN35MOE)
# The shared dense stack (hybrid GDN / gated attention layers, dense FFN) and the model built on it; qwen35 is its
# only model, so the stack is built with it
add_library(dense STATIC src/dense/model.cpp src/dense/model_planes.cpp src/dense/forward.cpp
  src/dense/forward_batch.cpp src/dense/forward_chunk.cpp src/dense/forward_draft.cpp src/dense/session.cpp
  src/dense/session_decode.cpp src/dense/session_draft.cpp src/dense/session_prompt.cpp src/dense/session_state.cpp
  src/dense/stage.cpp src/dense/stage_chain.cpp src/dense/stage_prompt_split.cpp)
target_include_directories(dense PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(dense PUBLIC model kernels window_gemm mmq prefill_fp4 prefill_fp8 core warnings ${_gpu_runtime_target})
add_library(model_qwen35 STATIC src/models/qwen35/adapter.cpp src/models/qwen35/loaded.cpp)
target_include_directories(model_qwen35 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_qwen35 PUBLIC model tokenizer dense core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the session's running state through the shared checkpoint transfer and back (a 27B pack: argument or
  # BASALT_QWEN35_PACK; skipped without one)
  add_executable(qwen35_checkpoint_round_trip tests/models/qwen35/checkpoint_round_trip.cpp)
  target_link_libraries(qwen35_checkpoint_round_trip PRIVATE model_qwen35 ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen35_checkpoint_round_trip COMMAND qwen35_checkpoint_round_trip)
  set_tests_properties(qwen35_checkpoint_round_trip PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a second card's prompt split leaves the session as a read on one card does (27B pack and two GPUs; skipped without)
  add_executable(qwen35_prompt_split_test tests/models/qwen35/prompt_split_test.cpp)
  target_link_libraries(qwen35_prompt_split_test PRIVATE model_qwen35 ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen35_prompt_split_test COMMAND qwen35_prompt_split_test)
  set_tests_properties(qwen35_prompt_split_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  # the layer split across two cards gives the main card's output to the bit (27B pack and two GPUs; skipped without)
  add_executable(qwen35_split_test tests/models/qwen35/split_test.cpp)
  target_link_libraries(qwen35_split_test PRIVATE model_qwen35 ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen35_split_test COMMAND qwen35_split_test)
  set_tests_properties(qwen35_split_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 2400)
  # the matrix types and shapes the 27B reads, and the re-convert refusal for a pack older than NVFP4_PLANES (host only)
  add_executable(qwen35_linear_types_test tests/models/qwen35/linear_types_test.cpp)
  target_include_directories(qwen35_linear_types_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen35_linear_types_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen35_linear_types_test COMMAND qwen35_linear_types_test)
  # a qwen35moe pack's routed experts: the per-pair INT8 kernels against the grouped FP4 products and a host reference (a pack:
  # argument; skipped without)
  add_executable(qwen35_moe_parity_test tests/models/qwen35/moe_parity_test.cpp)
  target_link_libraries(qwen35_moe_parity_test PRIVATE dense ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen35_moe_parity_test COMMAND qwen35_moe_parity_test)
  set_tests_properties(qwen35_moe_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # where the 27B's layers go on two cards: the cut by the shares over its bytes, and the refusals (host only)
  add_executable(qwen35_split_plan_test tests/models/qwen35/split_plan_test.cpp src/model/multi_gpu.cpp)
  target_include_directories(qwen35_split_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen35_split_plan_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen35_split_plan_test COMMAND qwen35_split_plan_test)
endif()
endif()

if(BASALT_MODEL_GLM5NEXT)
# GLM-5.3-Flash (glm5next): the model directory, ported bottom-up. The registry answers the architecture: the adapter
# validates and describes the file and loads it into a GlmModel; the experts are resident, so the model runs on one card.
add_library(model_glm5next STATIC src/models/glm5next/adapter.cpp src/models/glm5next/pack.cpp
                                  src/models/glm5next/model.cpp src/models/glm5next/cache.cpp
                                  src/models/glm5next/cache_buf.cpp
                                  src/models/glm5next/session.cpp
                                  src/models/glm5next/prompt_moe.cpp
                                  src/models/glm5next/forward.cpp
                                  src/models/glm5next/forward_attn.cpp
                                  src/models/glm5next/forward_mlp.cpp
                                  src/models/glm5next/forward_proj.cpp
                                  src/models/glm5next/kernels/kda.cu
                                  src/models/glm5next/kernels/kda_front.cu src/models/glm5next/kernels/kda_norm.cu
                                  src/models/glm5next/kernels/kpool.cu src/models/glm5next/kernels/idx_score.cu
                                  src/models/glm5next/kernels/idx_select.cu src/models/glm5next/kernels/mla_sparse.cu
                                  src/models/glm5next/kernels/cell_expand.cu
                                  src/models/glm5next/kernels/head_transpose.cu
                                  src/models/glm5next/kernels/expert_sum.cu)
target_include_directories(model_glm5next PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_glm5next PUBLIC model tokenizer core kernels expert_tier ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the recurrent KDA step against a CPU oracle at the model's head geometry (GPU)
  add_executable(kda_parity tests/models/glm5next/kernels/kda_parity.cpp)
  target_include_directories(kda_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kda_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kda_parity COMMAND kda_parity)
  # the KDA front (conv+SiLU, L2 norm, decay, beta) against an operation-identical CPU oracle (GPU)
  add_executable(kda_front_parity tests/models/glm5next/kernels/kda_front_parity.cpp)
  target_include_directories(kda_front_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kda_front_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kda_front_parity COMMAND kda_front_parity)
  # the KDA gated output norm (sigmoid-gated RMS norm) against the same oracle discipline (GPU)
  add_executable(kda_norm_parity tests/models/glm5next/kernels/kda_norm_parity.cpp)
  target_include_directories(kda_norm_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kda_norm_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kda_norm_parity COMMAND kda_norm_parity)
  # the DSA key pooling (softmax-pooled indexer keys) against the same oracle discipline (GPU)
  add_executable(kpool_parity tests/models/glm5next/kernels/kpool_parity.cpp)
  target_include_directories(kpool_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kpool_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kpool_parity COMMAND kpool_parity)
  # the DSA indexer pool scores (relu over heads, weighted) against the same oracle discipline (GPU)
  add_executable(idx_score_parity tests/models/glm5next/kernels/idx_score_parity.cpp)
  target_include_directories(idx_score_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(idx_score_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME idx_score_parity COMMAND idx_score_parity)
  # top-K pool selection (ties to lower index, ids ascending) against the same oracle discipline (GPU)
  add_executable(idx_select_parity tests/models/glm5next/kernels/idx_select_parity.cpp)
  target_include_directories(idx_select_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(idx_select_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME idx_select_parity COMMAND idx_select_parity)
  # nope sparse MQA (64 heads over a shared 512 latent, gathered by ids) vs a double full-softmax reference (GPU)
  add_executable(mla_sparse_parity tests/models/glm5next/kernels/mla_sparse_parity.cpp)
  target_include_directories(mla_sparse_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(mla_sparse_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME mla_sparse_parity COMMAND mla_sparse_parity)
  # selected pools -> token-cell ids (pool member gather, tail append, sentinel -> -1) against an order-mirroring oracle (GPU)
  add_executable(cell_expand_parity tests/models/glm5next/kernels/cell_expand_parity.cpp)
  target_include_directories(cell_expand_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(cell_expand_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME cell_expand_parity COMMAND cell_expand_parity)
  # [token][head][width] <-> [head][token][width], exact, and one token alone against its row in a window (GPU)
  add_executable(head_transpose_parity tests/models/glm5next/kernels/head_transpose_parity.cpp)
  target_include_directories(head_transpose_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(head_transpose_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME head_transpose_parity COMMAND head_transpose_parity)
  # the tier's weighted expert-row sum against a double reference, and the plan-word upload against its copy (GPU)
  add_executable(expert_sum_parity tests/models/glm5next/kernels/expert_sum_parity.cpp)
  target_include_directories(expert_sum_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(expert_sum_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME expert_sum_parity COMMAND expert_sum_parity)
  # the kernels' own cost at the model's geometry: us per call and GB/s over the bytes each moves (GPU)
  if(BASALT_BUILD_BENCH)
    add_executable(glm5next_kernel_bench tests/models/glm5next/kernels/bench.cpp)
    target_include_directories(glm5next_kernel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(glm5next_kernel_bench PRIVATE model_glm5next ${_gpu_runtime_target})
    basalt_gpu_test(NAME glm5next_kernel_bench COMMAND glm5next_kernel_bench)
  endif()
  # the pack reader against a tiny generated pack - geometry, tensors and experts layout (no GPU)
  add_executable(glm5next_pack_test tests/models/glm5next/pack_test.cpp)
  target_include_directories(glm5next_pack_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_pack_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_pack_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_cpu_test(NAME glm5next_pack COMMAND glm5next_pack_test)
  # GlmModel plan/attach against the tiny pack: geometry to ModelDesc, dense tensors to the device (needs a GPU)
  add_executable(glm5next_model_load_test tests/models/glm5next/model_load_test.cpp)
  target_include_directories(glm5next_model_load_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_model_load_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_model_load_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_model_load COMMAND glm5next_model_load_test)
  # the whole forward pass over the runnable tiny pack (needs a device)
  add_executable(glm5next_forward_test tests/models/glm5next/forward_test.cpp)
  target_include_directories(glm5next_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_forward_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_forward_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_forward COMMAND glm5next_forward_test)
  # prompt MoE zero-copy, gather_q8, and fused clamped SwiGLU-MMQ parity at real geometry (needs a device)
  add_executable(glm5next_prompt_moe_parity tests/models/glm5next/prompt_moe_parity.cpp)
  target_include_directories(glm5next_prompt_moe_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_prompt_moe_parity PRIVATE model_glm5next ${_gpu_runtime_target} warnings)
  basalt_gpu_test(NAME glm5next_prompt_moe_parity COMMAND glm5next_prompt_moe_parity)
  # the prefill plan's arithmetic (no GPU)
  add_executable(glm5next_prefill_plan_test src/models/glm5next/prefill_plan_test.cpp)
  target_include_directories(glm5next_prefill_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME glm5next_prefill_plan_test COMMAND glm5next_prefill_plan_test)
  # cache sizing from geometry (pure arithmetic, no GPU)
  add_executable(glm5next_cache_test tests/models/glm5next/cache_test.cpp)
  target_include_directories(glm5next_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_cache_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_cache_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_cpu_test(NAME glm5next_cache COMMAND glm5next_cache_test)
  # the load pipeline: plan placed by the loader lands each weight's bytes exactly on the device (needs a GPU)
  add_executable(glm5next_place_test tests/models/glm5next/place_test.cpp)
  target_include_directories(glm5next_place_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_place_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_place_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_place COMMAND glm5next_place_test)
  # the three cache buffers: alloc, (sequence,layer) layout, zero-init (needs a GPU)
  add_executable(glm5next_cache_buf_test tests/models/glm5next/cache_buf_test.cpp)
  target_include_directories(glm5next_cache_buf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_cache_buf_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_cache_buf_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_cache_buf COMMAND glm5next_cache_buf_test)
  # what the adapter answers, through the registry and the tool grammar built from it (no GPU)
  add_executable(glm5next_adapter_test tests/models/glm5next/adapter_test.cpp)
  target_include_directories(glm5next_adapter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_adapter_test PRIVATE model_glm5next model_file grammar ${_gpu_runtime_target})
  basalt_cpu_test(NAME glm5next_adapter COMMAND glm5next_adapter_test)
endif()
endif()

if(BASALT_MODEL_QWEN35MOE)
# qwen35moe: the dense stack's routed-expert layers, registered from the qwen35 library (one adapter, two architecture ids)
add_library(model_qwen35moe INTERFACE)
target_link_libraries(model_qwen35moe INTERFACE model_qwen35)
endif()

# The composition root links the built models and sees their ids (BASALT_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp src/models/registry_table.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models PUBLIC engine_session)   # registry_table.cpp registers with the model registry
foreach(_m IN LISTS BASALT_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC BASALT_MODEL_${_up}=1)
endforeach()

if(BASALT_MODEL_DEEPSEEK41)
# DeepSeek-V4.1 kernels and their tests (own file)
include(src/models/deepseek41/kernels/kernels.cmake)
if(BUILD_TESTING)
  # the DSpark drafter's kernels against CPU references (GPU)
  add_executable(ds41_dspark_parity src/models/deepseek41/dspark_parity.cpp src/models/deepseek41/dspark_parity_sampling.cpp
                 src/models/deepseek41/dspark_parity_batch.cpp)
  target_include_directories(ds41_dspark_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_dspark_parity PRIVATE model_deepseek41 ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_dspark_parity COMMAND ds41_dspark_parity)
  # the layer loop's copy kernels across the bus against the source bytes (GPU)
  add_executable(ds41_ops_parity src/models/deepseek41/ops_parity.cpp)
  target_include_directories(ds41_ops_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_ops_parity PRIVATE model_deepseek41 ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_ops_parity COMMAND ds41_ops_parity)
  # the prompt path's NVFP4 experts (MMQ products, the SwiGLU with the scale tails) against double and the decode path (GPU)
  add_executable(ds41_prefill_ffn_parity src/models/deepseek41/prefill_ffn_parity.cpp)
  target_include_directories(ds41_prefill_ffn_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_prefill_ffn_parity PRIVATE model_deepseek41 ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_prefill_ffn_parity COMMAND ds41_prefill_ffn_parity)
  set_tests_properties(ds41_prefill_ffn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
include(src/models/deepseek41/vision/vision.cmake)
endif()

add_executable(basalt-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(basalt-gguf PRIVATE artifact models)
basalt_embed_manifest(basalt-gguf)

add_executable(basalt-dequant src/artifact/dequant.cpp)
target_link_libraries(basalt-dequant PRIVATE artifact)
basalt_embed_manifest(basalt-dequant)
# this file is nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(basalt-dequant PRIVATE DEQUANT_SELFTEST)
if(BUILD_TESTING)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE artifact)
  basalt_embed_manifest(gguf_reader_test)
  basalt_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_include_directories(gguf_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(gguf_split_test PRIVATE artifact model)
  basalt_embed_manifest(gguf_split_test)
  basalt_cpu_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the adapter registry: lookup by architecture, geometry from metadata, the DeepSeek skeleton (synthetic)
  add_executable(adapter_registry_test tests/model/adapter_registry_test.cpp)
  target_include_directories(adapter_registry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(adapter_registry_test PRIVATE model)
  basalt_embed_manifest(adapter_registry_test)
  basalt_cpu_test(NAME adapter_registry_test COMMAND adapter_registry_test)
  # the batch check on a fake session: sound, a late commit, and a late commit only the control pass sees (CPU)
  add_executable(batch_check_test tests/model/batch_check_test.cpp)
  target_include_directories(batch_check_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(batch_check_test PRIVATE model)
  basalt_embed_manifest(batch_check_test)
  basalt_cpu_test(NAME batch_check_test COMMAND batch_check_test)
  # several sessions' windows as one window of segments, and the composition graphs' eviction (header-only, CPU)
  add_executable(batch_window_test tests/model/batch_window_test.cpp)
  target_include_directories(batch_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(batch_window_test PRIVATE warnings)
  basalt_cpu_test(NAME batch_window_test COMMAND batch_window_test)
  # a composition's graph that finds no device memory: the batch goes on without it (GPU)
  add_executable(batch_graph_memory_test tests/model/batch_graph_memory_test.cu)
  target_include_directories(batch_graph_memory_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(batch_graph_memory_test PRIVATE core ${_gpu_runtime_target})
  basalt_gpu_test(NAME batch_graph_memory_test COMMAND batch_graph_memory_test)
  set_tests_properties(batch_graph_memory_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the real adapters, through the program's registration (needs the CUDA runtime, not a GPU's work)
  add_executable(adapter_builtin_test tests/model/adapter_builtin_test.cpp)
  target_link_libraries(adapter_builtin_test PRIVATE models grammar tiers platform)
  basalt_embed_manifest(adapter_builtin_test)
  basalt_gpu_test(NAME adapter_builtin_test COMMAND adapter_builtin_test ${CMAKE_CURRENT_SOURCE_DIR}/data/profiles)
  if(BASALT_MODEL_DEEPSEEK41)
  # the RAM tier's file reads land every blob byte for byte (no GPU)
  # the DeepSeek context: the refusals, the warning and the cache sizes (no GPU)
  add_executable(context_policy_test src/models/deepseek41/context_policy_test.cpp)
  target_include_directories(context_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_embed_manifest(context_policy_test)
  basalt_cpu_test(NAME context_policy_test COMMAND context_policy_test)
  # the Engram table rows (IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8) against the formats' definitions (no GPU)
  add_executable(engram_rows_test src/models/deepseek41/engram_rows_test.cpp)
  target_include_directories(engram_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_embed_manifest(engram_rows_test)
  basalt_cpu_test(NAME engram_rows_test COMMAND engram_rows_test)
  # DeepSeek pack metadata, tensor table, experts.layout and Engram bounds validation (no GPU)
  add_executable(ds41_pack_test src/models/deepseek41/pack_test.cpp src/models/deepseek41/pack.cpp)
  target_include_directories(ds41_pack_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ds41_pack_test PRIVATE model_file warnings)
  basalt_embed_manifest(ds41_pack_test)
  basalt_cpu_test(NAME ds41_pack_test COMMAND ds41_pack_test)
  # the grouped expert kernels take every published pack's quantization pair (no GPU)
  add_executable(expert_support_test src/models/deepseek41/expert_support_test.cpp)
  target_include_directories(expert_support_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(expert_support_test PRIVATE kernels ${_gpu_runtime_target})
  basalt_embed_manifest(expert_support_test)
  basalt_cpu_test(NAME expert_support_test COMMAND expert_support_test)
  # the DeepSeek prompt chunk choice and the cache give-back rule (no GPU)
  add_executable(prefill_plan_test src/models/deepseek41/prefill_plan_test.cpp)
  target_include_directories(prefill_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_embed_manifest(prefill_plan_test)
  basalt_cpu_test(NAME prefill_plan_test COMMAND prefill_plan_test)
  endif()
  # the split of a layer's RAM experts between the cards (no GPU)
  add_executable(peer_take_test tests/prefill/peer_take_test.cpp)
  target_include_directories(peer_take_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_embed_manifest(peer_take_test)
  basalt_cpu_test(NAME peer_take_test COMMAND peer_take_test)
  # the layer's share rates from two cards' rates and the geometry (no GPU)
  add_executable(share_rates_test tests/prefill/share_rates_test.cpp)
  target_include_directories(share_rates_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_embed_manifest(share_rates_test)
  basalt_cpu_test(NAME share_rates_test COMMAND share_rates_test)
  # the two-pass QSA scorer's bound and cut-off rule (no GPU)
  add_executable(qsa_two_pass_test tests/models/qwen4exp/kernels/qsa_two_pass_test.cpp)
  target_include_directories(qsa_two_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_embed_manifest(qsa_two_pass_test)
  basalt_cpu_test(NAME qsa_two_pass_test COMMAND qsa_two_pass_test)
  # shared code must not include a model; models must not include each other
  # a check of the tree's text, in bash and python3: Linux's run covers it for every platform
  if(NOT WIN32)
    add_test(NAME model_layering COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_model_layering.sh)
    set_property(TEST model_layering APPEND PROPERTY LABELS cpu)
    # no load before a programmatic dependent's grid dependency wait reads more than the audited data: the shared
    # and Qwen4 kernels' SASS against tools/pdl_order.allow (no GPU)
    if(BASALT_MODEL_QWEN4EXP)
      add_test(NAME pdl_order COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_pdl_order.py
               --cuobjdump ${CUDAToolkit_BIN_DIR}/cuobjdump
               $<TARGET_OBJECTS:kernels> $<TARGET_OBJECTS:kernels_tile> $<TARGET_OBJECTS:model_qwen4exp_kernels>
               COMMAND_EXPAND_LISTS)
      set_property(TEST pdl_order APPEND PROPERTY LABELS cpu)
    endif()
  endif()
  # the logit_bias protocol key: what parses and what is refused (host only)
  add_executable(logit_bias_test tests/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME logit_bias_test COMMAND logit_bias_test)
  # every model that batches sizes its batch windows from --max-running through core::batch_window_rows (host only)
  add_executable(batch_rows_test tests/model/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${_gpu_include_directories})
  target_link_libraries(batch_rows_test PRIVATE warnings)
  basalt_cpu_test(NAME batch_rows_test COMMAND batch_rows_test)
endif()

# ---- plan ----------------------------------------------------------
# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-plan src/models/qwen4exp/plan/plan_main.cpp)
target_link_libraries(basalt-plan PRIVATE plan)
endif()

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/ram_table.cpp src/core/vmm.cpp src/core/kv_reservoir.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/file_reads.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/host_range_lock.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

add_executable(basalt-device src/models/qwen4exp/plan/device_main.cpp)
target_link_libraries(basalt-device PRIVATE core)
basalt_ship_to_bin(basalt-device)   # basalt-bench measures host-to-device speed through it; an unpacked release needs it beside the bench

if(BASALT_MODEL_QWEN4EXP)
add_executable(basalt-load src/models/qwen4exp/plan/load_main.cpp)
target_link_libraries(basalt-load PRIVATE core kernels)
basalt_embed_manifest(basalt-load)
endif()

# Peer-tier compilation: the expert-window decode kernels, the peer prefill mmq/iota kernels and the
# small utility kernels that run on the peer card additionally compile for sm_89 (Ada) or sm_86/sm_80 (Ampere),
# so a non-Blackwell card can serve as the expert tier. Both options may be on at once. Must be set
# BEFORE the targets that compile these files are defined.
set(BASALT_PEER_ARCH_FLAGS "")
if(PEER_ADA)
  add_compile_definitions(BASALT_PEER_ADA=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_89,code=sm_89")
endif()
if(PEER_AMPERE)
  add_compile_definitions(BASALT_PEER_AMPERE=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")
endif()
if(BASALT_PEER_ARCH_FLAGS)
  set_source_files_properties(
    src/models/qwen4exp/kernels/dec_moe.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q0_m1.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q1_m0.cu
    src/models/qwen4exp/kernels/dec_moe_peer_q1_m1.cu
    src/models/qwen4exp/kernels/dec_moe_vram.cu
    src/models/qwen4exp/kernels/pk_moe.cu
    src/prefill/moe_mmq.cu
    src/prefill/mmq/mmq_host.cu
    src/prefill/mmq/quantize.cu
    src/prefill/mmq/instances/mmq_q2_0.cu
    src/prefill/mmq/instances/mmq_iq1_s.cu
    src/prefill/mmq/instances/mmq_iq1_m.cu
    src/prefill/mmq/instances/mmq_iq2_xxs.cu
    src/prefill/mmq/instances/mmq_iq2_xs.cu
    src/prefill/mmq/instances/mmq_iq2_s.cu
    src/prefill/mmq/instances/mmq_iq3_xxs.cu
    src/prefill/mmq/instances/mmq_iq3_s.cu
    src/prefill/mmq/instances/mmq_iq4_nl.cu
    src/prefill/mmq/instances/mmq_mxfp4.cu
    src/prefill/mmq/instances/mmq_nvfp4.cu
    src/prefill/mmq/instances/mmq_iq4_xs.cu
    src/prefill/mmq/instances/mmq_q8_0.cu
    src/prefill/mmq/instances/mmq_q5_0.cu
    src/prefill/mmq/instances/mmq_q5_1.cu
    src/prefill/mmq/instances/mmq_q2_k.cu
    src/prefill/mmq/instances/mmq_q3_k.cu
    src/prefill/mmq/instances/mmq_q4_k.cu
    src/prefill/mmq/instances/mmq_q5_k.cu
    src/prefill/mmq/instances/mmq_q6_k.cu
    src/prefill/mmq/instances/mmq_nvfp4.cu   # NVFP4 experts on the peer (integer per-16-scale dot, no FP4 tensor cores)
    src/kernels/cuda/iq_kernels.cu
    src/kernels/cuda/exl3_kernels.cu
    src/kernels/cuda/quantize_act.cu
    src/kernels/cuda/wait_abort.cu
    src/kernels/cuda/sampler.cu
    src/kernels/cuda/elementwise.cu
    src/models/deepseek41/prefill_ffn.cu   # swiglu_split_clamped: the activation of DeepSeek's peer prompt share
    src/models/hy4flash/kernels/ops.cu     # swiglu_split_clamped: the activation of Hy4-flash's peer prompt share
    PROPERTIES COMPILE_OPTIONS "${BASALT_PEER_ARCH_FLAGS}")
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/expert_plan.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_mmvq_wide_q80.cu
                        src/kernels/cuda/native_mmvq_wide_kquant.cu
                        src/kernels/cuda/q6k_vhead.cu
                        src/kernels/cuda/q80_screen.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/moe_ffn.cu
                        src/kernels/cuda/gqa_attn.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/mhc.cu
                        src/kernels/cuda/mhc_plain.cu
                        src/kernels/cuda/router.cu
                        src/kernels/cuda/route_tail_skip.cu
                        src/kernels/cuda/row_norm.cu
                        src/kernels/cuda/exl3_kernels.cu
                        src/ngram/ple_reader.cpp)
# the dense stack's decode-window experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(kernels_tile STATIC src/kernels/cuda/moe_tile.cu src/kernels/cuda/head_topk.cu src/kernels/cuda/q8_mma.cu)
set_target_properties(kernels_tile PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core artifact kernels_tile)
if(BASALT_MODEL_QWEN4EXP)
# the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
if(BUILD_TESTING)
  add_executable(qsa_prompt_attn_parity tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp)
  target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_attn_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity 32768 2048 1)
  set_tests_properties(qsa_prompt_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the block-union prompt attention's union and split-D tiles vs FP64 (GPU, synthetic); --dump --bench: the microbench
  add_executable(qsa_prompt_union_parity tests/models/qwen4exp/kernels/qsa_prompt_union_parity.cpp)
  target_include_directories(qsa_prompt_union_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_union_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_prompt_union_parity COMMAND qsa_prompt_union_parity)
  set_tests_properties(qsa_prompt_union_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# the top-k's active-block bound against
# the capacity rule, selected ids bitwise
if(BUILD_TESTING)
  add_executable(qsa_topk_active_parity tests/models/qwen4exp/kernels/qsa_topk_active_parity.cpp)
  target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_topk_active_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
  set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
endif()
# Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu
    src/kernels/cuda/native_mmvq_wide_q80.cu
    src/kernels/cuda/native_mmvq_wide_kquant.cu
    src/kernels/cuda/native_bf16.cu
    src/kernels/cuda/q6k_vhead.cu
    src/kernels/cuda/q80_screen.cu
    src/models/qwen4exp/kernels/native_gr_norm.cu
    src/models/qwen4exp/kernels/native_moe.cu
    src/models/qwen4exp/kernels/native_gdn.cu
    src/models/qwen4exp/kernels/native_gr_postops.cu
    src/models/qwen4exp/kernels/native_router.cu
    src/models/qwen4exp/kernels/native_gdn_preprocess.cu
    src/models/qwen4exp/kernels/native_qsa.cu
    src/models/qwen4exp/kernels/native_rope.cu
    src/models/qwen4exp/kernels/native_ple_postops.cu
    src/models/qwen4exp/kernels/native_qsa_indexer.cu
    src/models/qwen4exp/kernels/qsa_dec_fused.cu
    src/models/qwen4exp/kernels/q5k_head.cu
    src/models/qwen4exp/kernels/q6k_head.cu
    src/models/qwen4exp/kernels/q80_proxy.cu
    src/models/qwen4exp/kernels/q80_vhead.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# The peer serves its share of the LM head: with two cards the head is split by vocabulary
# (src/models/qwen4exp/decode/verify/head_split.cpp) whenever the peer bandwidth earns a share - in the
# expert-tier mechanism too, not only a layer split - so these kernels need the peer architecture as
# well.  APPEND, and after the block above: COMPILE_OPTIONS is a single property, and a second
# set_source_files_properties on the same source replaces whatever the first one set.
if(BASALT_PEER_ARCH_FLAGS)
  set_property(SOURCE
      src/models/qwen4exp/kernels/q5k_head.cu
      src/models/qwen4exp/kernels/q80_vhead.cu
      src/models/qwen4exp/kernels/cvec.cu
      src/kernels/cuda/native_mmvq.cu
      APPEND PROPERTY COMPILE_OPTIONS ${BASALT_PEER_ARCH_FLAGS})
endif()

# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_source_complement.cpp src/core/expert_source_homes.cpp src/core/arena_expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/peer_experts_run.cpp src/core/conversation_store.cpp src/core/conversation_store_format.cpp src/core/conversation_store_load.cpp src/core/conversation_store_write.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
# the routed-expert tier: slots, per-layer LRU, RAM tier with CPU compute, file reads, second cards
add_library(expert_tier STATIC src/core/expert_tier.cpp src/core/expert_tier_lookup.cpp src/core/expert_tier_plan.cpp
  src/core/expert_tier_ram.cpp)
target_include_directories(expert_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(expert_tier PUBLIC model tiers peer_share mmq core kernels kernels_cpu platform ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
include(src/models/qwen4exp/qwen4exp.cmake)
endif()
if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
  target_link_libraries(file_expert_source_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(file_expert_source_test)
  basalt_cpu_test(NAME file_expert_source_test COMMAND file_expert_source_test)
  set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()

  add_executable(peer_reassign_test tests/core/peer_reassign_test.cpp)
  target_link_libraries(peer_reassign_test PRIVATE tiers)
  basalt_embed_manifest(peer_reassign_test)
  basalt_gpu_test(NAME peer_reassign_test COMMAND peer_reassign_test)
  set_tests_properties(peer_reassign_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

  add_executable(host_registration_test tests/core/host_registration_test.cpp)
  target_link_libraries(host_registration_test PRIVATE tiers)
  basalt_embed_manifest(host_registration_test)
  basalt_gpu_test(NAME host_registration_test COMMAND host_registration_test)
  set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(BASALT_MODEL_QWEN4EXP)
# the learned expert profile (--expert-profile-save): its order and file format (CPU only)
if(BUILD_TESTING)
  add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
  target_link_libraries(expert_profile_save_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(expert_profile_save_test)
  basalt_cpu_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
  set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
endif()
endif()
if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  # the shape check over a synthetic weight table: the canonical shapes pass, one wrong dimension or form fails
  add_executable(layout_check_test tests/core/layout_check_test.cpp)
  target_link_libraries(layout_check_test PRIVATE model_qwen4exp_engine core)
  basalt_cpu_test(NAME layout_check_test COMMAND layout_check_test)
  # the expert layout text: real models' layouts and the refusals
  add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
  target_link_libraries(expert_layout_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
  set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
  endif()
  # core sizing/retention tests (CPU, no GPU, no file)
  add_executable(core_header_tests
    tests/core/core_header_suite_main.cpp
    tests/core/conversation_cache_test.cpp
    tests/core/conversation_cache_slots_test.cpp
    tests/core/resident_pack_room_test.cpp)
  target_link_libraries(core_header_tests PRIVATE platform)
  basalt_cpu_test(NAME core_header_tests COMMAND core_header_tests)
  # conversation_memory.cpp asks the platform layer for the free RAM, so the probe comes along; it needs the system
  # allocator and the OS memory query, and nothing from the GPU runtime.
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  target_link_libraries(conversation_memory_test PRIVATE platform)
  basalt_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
  target_link_libraries(checkpoint_transfer_test PRIVATE core)
  basalt_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
  set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(region_copy_test tests/core/region_copy_test.cpp)
  target_link_libraries(region_copy_test PRIVATE core)
  basalt_gpu_test(NAME region_copy_test COMMAND region_copy_test)
  set_tests_properties(region_copy_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(conversation_validation_test tests/core/conversation_validation_test.cpp)
  target_link_libraries(conversation_validation_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME conversation_validation_test COMMAND conversation_validation_test)
  set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # the disk tier: write, match, cut reads (queued and from the file, in a fresh store), corruption, identity, budget
  add_executable(conversation_store_test
    tests/core/conversation_store_test.cpp
    tests/core/conversation_store_write_cases.cpp
    tests/core/conversation_store_tier_cases.cpp)
  target_link_libraries(conversation_store_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME conversation_store_test COMMAND conversation_store_test)
  set_tests_properties(conversation_store_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # The transfer-failure paths are reached by GNU ld's --wrap, which symbolizes the runtime calls. The Windows
  # linker has no equivalent, so that one program is not built here; the same source builds the ordinary snapshot
  # test above, which does port.
  if(NOT WIN32)
    add_executable(conversation_transfer_test tests/core/conversation_validation_test.cpp)
    target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
    target_link_options(conversation_transfer_test PRIVATE
      -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
      -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
    target_link_libraries(conversation_transfer_test PRIVATE model_qwen4exp_engine)
    basalt_cpu_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
    set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  endif()
  add_executable(conversation_snapshot_test tests/core/conversation_snapshot_test.cpp)
  target_link_libraries(conversation_snapshot_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
  set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt-time layer split's state moves (a layer range into a prompt session, back, into a checkpoint)
  add_executable(prompt_split_state_test tests/core/prompt_split_state_test.cpp)
  target_link_libraries(prompt_split_state_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME prompt_split_state_test COMMAND prompt_split_state_test)
  set_tests_properties(prompt_split_state_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the .basalt reader: table, meta JSON, the GGUF view of the source tensors, the layout text, the hc8 table
  add_executable(model_file_test tests/core/model_file_test.cpp)
  target_link_libraries(model_file_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(model_file_test)
  basalt_cpu_test(NAME model_file_test COMMAND model_file_test)
  set_tests_properties(model_file_test PROPERTIES TIMEOUT 60)
  # a PLE key held unquantized in the dense index stays in the arena; a quantized key row loads as before
  add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
  target_link_libraries(native_dense_ple_key_test PRIVATE model_qwen4exp_engine models)
  basalt_embed_manifest(native_dense_ple_key_test)
  basalt_gpu_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
  set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # per-layer admission on a sized cache starts each layer in its own range
  add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
  target_link_libraries(expert_cache_per_layer_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
  set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
  target_link_libraries(expert_cache_segmented_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
  set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # the window dispatch's exit hygiene: job_of reset on every return, and a plan branch without a residency table
  add_executable(expert_dispatch_test tests/core/expert_dispatch_test.cpp)
  target_link_libraries(expert_dispatch_test PRIVATE model_qwen4exp_engine)
  basalt_cpu_test(NAME expert_dispatch_test COMMAND expert_dispatch_test)
  set_tests_properties(expert_dispatch_test PROPERTIES TIMEOUT 60)
  # seg_start_below: the boundary kv_fit's retry shrinks to, pinned against shrink and slots_after_shrink
  add_executable(expert_cache_seg_start_test tests/core/expert_cache_seg_start_test.cpp)
  target_link_libraries(expert_cache_seg_start_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME expert_cache_seg_start_test COMMAND expert_cache_seg_start_test)
  set_tests_properties(expert_cache_seg_start_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(file_expert_homes_test tests/core/file_expert_homes_test.cpp)
  target_link_libraries(file_expert_homes_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(file_expert_homes_test)
  basalt_gpu_test(NAME file_expert_homes_test COMMAND file_expert_homes_test)
  set_tests_properties(file_expert_homes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(file_expert_repin_test tests/core/file_expert_repin_test.cpp)
  target_link_libraries(file_expert_repin_test PRIVATE model_qwen4exp_engine)
  basalt_embed_manifest(file_expert_repin_test)
  basalt_gpu_test(NAME file_expert_repin_test COMMAND file_expert_repin_test)
  set_tests_properties(file_expert_repin_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(kv_arena_test tests/core/kv_arena_test.cpp)
  target_link_libraries(kv_arena_test PRIVATE model_qwen4exp_engine)
  basalt_gpu_test(NAME kv_arena_test COMMAND kv_arena_test)
  set_tests_properties(kv_arena_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
endif()

# `basalt` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

add_library(serve_shared STATIC src/program/serve/commands.cpp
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
            src/program/serve/session_engine.cpp
            src/program/serve/session_park.cpp
            src/program/serve/session_pool.cpp
            src/program/serve/session_request.cpp
            src/program/serve/session_request_read.cpp
            src/program/serve/session_swap.cpp
            src/program/serve/session_write.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec trace_recorder ${_gpu_runtime_target})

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
  add_executable(vram_reserve_test tests/models/vram_reserve_test.cpp)
  target_include_directories(vram_reserve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME vram_reserve_test COMMAND vram_reserve_test ${CMAKE_CURRENT_SOURCE_DIR}/docs/configuration/index.md)
  basalt_cpu_test(NAME version_flag_test COMMAND basalt --version)
  set_tests_properties(version_flag_test PROPERTIES PASS_REGULAR_EXPRESSION "^v${_version_regex}\r?\n$")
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
include(${CMAKE_CURRENT_LIST_DIR}/cmake/doctor.cmake)   # `basalt doctor` and its tests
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
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/model_registry.cpp src/program/host_rates.cpp
            src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC platform model_file kernels_cpu Threads::Threads)   # the pool's sizing rule (auto_pool_workers)
# the flight recorder over the trace rings (trace_recorder.hpp): its thread and its JSON dumps (CPU only)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PRIVATE warnings platform Threads::Threads)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/grammar_mask.cpp src/program/grammar/grammar_parse.cpp
            src/program/grammar/schema.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/schema_convert_rules.cpp
            src/program/grammar/schema_convert_pattern.cpp src/program/grammar/schema_convert_visit.cpp
            src/program/grammar/guard.cpp src/program/script_guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_glm4.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)
if(BUILD_TESTING)
  # built from the tokenizer sources with the standard library range checks on, so an out-of-range index aborts the test
  add_executable(tokenizer_test tests/program/tokenizer_test.cpp src/program/tokenizer/bpe.cpp
                 src/program/tokenizer/pretok_qwen35.cpp src/program/tokenizer/pretok_glm4.cpp
                 src/program/tokenizer/unicode_flags.cpp)
  if(BASALT_MODEL_DEEPSEEK41)
    target_sources(tokenizer_test PRIVATE src/models/deepseek41/tokenizer/pretok_joyai.cpp)
    target_compile_definitions(tokenizer_test PRIVATE BASALT_MODEL_DEEPSEEK41)
  endif()
  target_include_directories(tokenizer_test PRIVATE include src src/program/tokenizer)
  target_compile_definitions(tokenizer_test PRIVATE _GLIBCXX_ASSERTIONS)
  target_link_libraries(tokenizer_test PRIVATE warnings)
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
target_include_directories(basalt_bench_objects PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(basalt_bench_objects PUBLIC engine_session platform warnings ${CMAKE_DL_LIBS})
basalt_embed_manifest(basalt-bench)
target_compile_definitions(basalt_bench_objects PRIVATE
  BASALT_BENCH_ENGINE="$<TARGET_FILE:basalt>"
  BASALT_BENCH_DEVICE="$<TARGET_FILE:basalt-device>"
  BASALT_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
  BASALT_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  BASALT_BENCH_BUILD_TYPE="$<CONFIG>"
  BASALT_BENCH_CUDA="${CMAKE_CUDA_COMPILER_VERSION}")

if(BUILD_TESTING)
find_package(Python3 3.12 COMPONENTS Interpreter QUIET)

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DBASALT_STDIN_STOP_MODEL=<pack>, with python3)
if(BASALT_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME stdin_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                          $<TARGET_FILE:basalt> ${BASALT_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/conv.ids
                          ${BASALT_STDIN_STOP_ARGS})
  set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# a conversation's next turn after a sleep gives the tokens it gave before it, its state held by the driver's process
# checkpoint meanwhile (runs the real engine on a model pack: -DBASALT_SLEEP_WAKE_MODEL=<pack>, with python3; on a
# card that holds only a part of the experts, -DBASALT_SLEEP_WAKE_ARGS="--expert-cache;N;--adapt-swaps;0")
if(BASALT_SLEEP_WAKE_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME sleep_wake_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/sleep_wake_test.py
                          $<TARGET_FILE:basalt> ${BASALT_SLEEP_WAKE_MODEL} ${BASALT_SLEEP_WAKE_ARGS})
  set_tests_properties(sleep_wake_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DBASALT_GRAMMAR_MODEL=<pack>, with python3)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME grammar_engine_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                          $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_ARGS})
  set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DBASALT_GRAMMAR_MODEL, with python3; -DBASALT_GRAMMAR_BATCH_ARGS=<server args>)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME grammar_batch_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                          $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_BATCH_ARGS})
  set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

# speculative multi-slot batch identity (`--serve --batch 2..64 --spec 8` vs `--batch 1`, cold + warm replay;
# configure with -DBASALT_BATCH_IDENTITY_MODEL=/path/to/model.basalt and optional -DBASALT_BATCH_IDENTITY_ARGS=...)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME batch_spec_identity_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_spec_identity_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_spec_identity_test PROPERTIES TIMEOUT 1500)
endif()

# where batch invariance ends for a model with experts in RAM: a short request alone, then beside a conversation whose cache
# grow evicts card copies (configure with -DBASALT_COPY_EVICTION_MODEL=/path/to/inkling2.basalt and optional
# -DBASALT_COPY_EVICTION_ARGS=...)
if(BASALT_COPY_EVICTION_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME copy_eviction_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/copy_eviction_test.py
                          $<TARGET_FILE:basalt> ${BASALT_COPY_EVICTION_MODEL} -- ${BASALT_COPY_EVICTION_ARGS})
  set_tests_properties(copy_eviction_test PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)
endif()

# a batch slot stopped by its client holds what the client saw, so the conversation continues without a re-read (same model
# variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME batch_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_stop_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_stop_test PROPERTIES TIMEOUT 600)
endif()

# a pass that continues a reply takes no turn checkpoint inside it (same model variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME reply_checkpoint_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_checkpoint_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_checkpoint_test PROPERTIES TIMEOUT 600)
endif()

# a conversation restored into a slot that served another continues as it did in place (same model variable as above;
# its args may hold a layer split's --gpu and --gpu-mode)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME conversation_restore_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/conversation_restore_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(conversation_restore_test PROPERTIES TIMEOUT 600)
endif()

# images on a layer split: the in-engine encoder lends the main card's expert-cache slots and gives them back, and the
# picture's rows go through the split prompt path (two cards; a pack with --vision dynamic, e.g. Qwen4-35B-A3B)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME split_vision_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/split_vision_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} -- ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(split_vision_test PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)
endif()

# a seeded reply continued in a new run (solo, batch slot, a pass after a thinking budget) draws what one run draws
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME reply_seed_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_seed_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_seed_test PROPERTIES TIMEOUT 600)
endif()

# the route tail skip against a plain CPU rule: which entries it drops over random windows, tables and ranks at each MoE
# model's geometry (GPU, synthetic, no model; --bench times the window kernel)
add_executable(route_tail_skip_parity tests/kernels/route_tail_skip_parity.cpp)
target_include_directories(route_tail_skip_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_tail_skip_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME route_tail_skip_parity COMMAND route_tail_skip_parity)
set_tests_properties(route_tail_skip_parity PROPERTIES SKIP_RETURN_CODE 77)
if(BASALT_BUILD_BENCH)
  add_executable(dense_window_bench tests/kernels/dense_window_bench.cpp)
  target_link_libraries(dense_window_bench PRIVATE kernels mmq ${_gpu_runtime_target})
endif()
add_executable(dense_ops_parity tests/kernels/dense_ops_parity.cpp)
target_link_libraries(dense_ops_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME dense_ops_parity COMMAND dense_ops_parity)
set_tests_properties(dense_ops_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(nvfp4_planes_test tests/kernels/nvfp4_planes_test.cpp)
target_link_libraries(nvfp4_planes_test PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME nvfp4_planes_test COMMAND nvfp4_planes_test)
set_tests_properties(nvfp4_planes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gdn_seg_split_parity tests/kernels/gdn_seg_split_parity.cpp)
target_link_libraries(gdn_seg_split_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gdn_seg_split_parity COMMAND gdn_seg_split_parity)
set_tests_properties(gdn_seg_split_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(moe_ffn_parity tests/kernels/moe_ffn_parity.cpp)
target_link_libraries(moe_ffn_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME moe_ffn_parity COMMAND moe_ffn_parity)
add_executable(moe_mxfp8_tile_parity tests/kernels/moe_mxfp8_tile_parity.cpp)
target_link_libraries(moe_mxfp8_tile_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME moe_mxfp8_tile_parity COMMAND moe_mxfp8_tile_parity)
set_tests_properties(moe_mxfp8_tile_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(peer_tile_parity tests/kernels/peer_tile_parity.cpp)
target_link_libraries(peer_tile_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME peer_tile_parity COMMAND peer_tile_parity)
set_tests_properties(peer_tile_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(q8_wide_window_test tests/kernels/q8_wide_window_test.cpp)
target_link_libraries(q8_wide_window_test PRIVATE window_gemm kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q8_wide_window_test COMMAND q8_wide_window_test)
add_executable(window_gemm_parity tests/kernels/window_gemm_parity.cpp)
target_link_libraries(window_gemm_parity PRIVATE window_gemm kernels core ${_gpu_runtime_target})
basalt_gpu_test(NAME window_gemm_parity COMMAND window_gemm_parity)
set_tests_properties(window_gemm_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
# a second card planned as the main card gives its window products bit for bit (two GPUs; skipped without)
add_executable(window_gemm_two_gpu tests/kernels/window_gemm_two_gpu.cpp)
target_link_libraries(window_gemm_two_gpu PRIVATE window_gemm kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME window_gemm_two_gpu COMMAND window_gemm_two_gpu)
set_tests_properties(window_gemm_two_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the FP8 and FP4 codes as bf16x2 (narrow_bf16.cuh): the direct cvt (CUDA 13.2+) and the f16 route, every input
add_executable(narrow_bf16_parity tests/kernels/narrow_bf16_parity.cu)
set_target_properties(narrow_bf16_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(narrow_bf16_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(narrow_bf16_parity PRIVATE ${_gpu_runtime_target})
basalt_gpu_test(NAME narrow_bf16_parity COMMAND narrow_bf16_parity)
set_tests_properties(narrow_bf16_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gqa_attn_parity
    tests/kernels/gqa_attn_parity.cpp
    tests/kernels/gqa_attn_parity_window.cpp)
target_link_libraries(gqa_attn_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gqa_attn_parity COMMAND gqa_attn_parity)
set_tests_properties(gqa_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# a cache split in two places (K/V streaming): every attention kernel and the cache writes bitwise their one-buffer launches
add_executable(gqa_far_parity tests/kernels/gqa_far_parity.cpp)
target_link_libraries(gqa_far_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gqa_far_parity COMMAND gqa_far_parity)
set_tests_properties(gqa_far_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the block drafters' window attention at the DSpark geometry (--bench times the full layer's call at 4K..160K cells)
add_executable(gqa_window_parity tests/kernels/gqa_window_parity.cpp)
target_link_libraries(gqa_window_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gqa_window_parity COMMAND gqa_window_parity)
set_tests_properties(gqa_window_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(iq_parity tests/kernels/iq_parity.cpp)
target_include_directories(iq_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_embed_manifest(iq_parity)
# the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
# and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
# BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
# explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.

# the model registry: models by shape, quants by tensor format (CPU)
add_executable(model_registry_test tests/program/model_registry_test.cpp)
target_link_libraries(model_registry_test PRIVATE models engine_session platform warnings)
basalt_embed_manifest(model_registry_test)
basalt_cpu_test(NAME model_registry_test COMMAND model_registry_test)
set_tests_properties(model_registry_test PROPERTIES TIMEOUT 60)

# writing a community run file under docs/community/runs: formatting cases, and a byte comparison with
# tools/check_benchmarks.py (python3)
add_executable(community_row_test tests/program/community_row_test.cpp)
target_link_libraries(community_row_test PRIVATE engine_session platform warnings)
target_include_directories(community_row_test PRIVATE ${CMAKE_BINARY_DIR}/generated)
basalt_embed_manifest(community_row_test)
basalt_cpu_test(NAME community_row_test COMMAND community_row_test)
set_tests_properties(community_row_test PROPERTIES TIMEOUT 60)
if(Python3_Interpreter_FOUND)
  if(BASALT_MODEL_QWEN4EXP)
  basalt_gpu_test(NAME generate_prompt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/generate_prompt_test.py
                          --engine $<TARGET_FILE:basalt>
                          --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Qwen3.8-FN-NVFP4.basalt)
  set_tests_properties(generate_prompt_test PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
  endif()
  if(BASALT_MODEL_HY4FLASH)
  # a long prompt's last-row logits in one chunk and in chunks of one attention step each
  basalt_gpu_test(NAME hy4flash_prompt_steps_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/hy4flash/prompt_steps_test.py
                          --engine $<TARGET_FILE:basalt>
                          --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Hy4-flash-NVFP4.basalt)
  set_tests_properties(hy4flash_prompt_steps_test PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)
  endif()
  basalt_cpu_test(NAME community_row_fix_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/community_row_fix_test.py
                          $<TARGET_FILE:community_row_test> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(community_row_fix_test PROPERTIES TIMEOUT 60)
  # a name a program test imports from a sibling module exists: the model-gated tests import only at run time
  basalt_cpu_test(NAME program_import_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/program_import_test.py)
  set_tests_properties(program_import_test PROPERTIES TIMEOUT 60)
  # protocol lines written from several threads each arrive whole on stdout
  add_executable(protocol_test tests/core/protocol_test.cpp)
  target_include_directories(protocol_test PRIVATE include)
  target_link_libraries(protocol_test PRIVATE warnings Threads::Threads)
  basalt_embed_manifest(protocol_test)
  basalt_cpu_test(NAME protocol_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/protocol_test.py
                          $<TARGET_FILE:protocol_test>)
  set_tests_properties(protocol_test PROPERTIES TIMEOUT 60)
  # the two flag tests start the executable, which cannot start on the hosted Windows runner (no cuBLAS runtime DLL,
  # as for version_flag_test); the Linux run covers the flags for every platform
  if(NOT WIN32)
    # --gap-warnings: its value is consumed and checked while parsing, with no model and no GPU
    basalt_cpu_test(NAME gap_warnings_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gap_warnings_flag_test.py
                            $<TARGET_FILE:basalt>)
    set_tests_properties(gap_warnings_flag_test PROPERTIES TIMEOUT 60)
    # --trace-ring: the bare flag means 10 s, a bad value is refused while parsing, with no model and no GPU
    basalt_cpu_test(NAME trace_ring_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/trace_ring_flag_test.py
                            $<TARGET_FILE:basalt>)
    set_tests_properties(trace_ring_flag_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# the C++ tokenizer's ids against tools/tokenizer.py over a corpus
# (-DBASALT_TOKENIZER_DIR=<a pack's extracted tokenizer/ directory>, with python3 and the regex package)
if(BASALT_TOKENIZER_DIR AND Python3_Interpreter_FOUND)
  basalt_cpu_test(NAME tokenizer_parity
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/tokenizer_parity.py
                          $<TARGET_FILE:tokenizer_test> ${BASALT_TOKENIZER_DIR} ${BASALT_TOKENIZER_BIG})
  set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
# the generator needs an interpreter WITH numpy: probe the configured one, a .venv, and the
# system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
set(_iq_python "")
set(_iq_candidates "")
if(IQ_FIXTURE_PYTHON)
  list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
else()
  if(Python3_Interpreter_FOUND)
    list(APPEND _iq_candidates ${Python3_EXECUTABLE})
  endif()
  if(WIN32)
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                python)
  else()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                /usr/bin/python3
                                python3)
  endif()
endif()
foreach(_cand IN LISTS _iq_candidates)
  if(_cand STREQUAL "")
    continue()
  endif()
  execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
  if(_iq_probe EQUAL 0)
    set(_iq_python "${_cand}")
    break()
  endif()
endforeach()
if(NOT _iq_python STREQUAL "")
  basalt_cpu_test(NAME iq_parity_fixtures
           COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                   --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  # exit 3: numpy or the vendored gguf-py is missing (a trimmed checkout) - a skip, not a failure
  set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
  basalt_gpu_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  # the converter's own tests (the checkpoint repack, the pack sections, the requantizers): plain unittest, host only
  basalt_cpu_test(NAME convert_tests COMMAND ${_iq_python} -m unittest discover -s tools/convert -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(convert_tests PROPERTIES TIMEOUT 300)
  # the v1 -> v2 file migration on a tiny file
  basalt_cpu_test(NAME migration_tests COMMAND ${_iq_python} -m unittest discover -s tools/migrations -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
else()
  message(STATUS "basalt tests: no python3 with numpy was found (the configured interpreter and .venv "
                 "were probed) - the iq_parity fixtures and its test and the converter tests are not registered; "
                 "they need python3 with numpy and gguf-py")
endif()
# native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
# bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
add_executable(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
target_include_directories(mmvq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
# native_mmvq wide exact MMA path (ncols > 8) for Q8_0, Q6_K, Q5_K, Q4_K: bitwise vs T single-column calls,
# position/width invariance, CUDA Graph capture, and L2-cold microbench (--bench)
add_executable(mmvq_wide_parity tests/kernels/mmvq_wide_parity.cpp)
target_include_directories(mmvq_wide_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_wide_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mmvq_wide_parity COMMAND mmvq_wide_parity)
# the draft head screen (q80_screen) against native_mmvq's one-column logits and their argmax, and against a CPU reference
# (synthetic at the real width, GPU, no model; --bench adds the microbench)
add_executable(q80_screen_parity tests/kernels/q80_screen_parity.cpp)
target_include_directories(q80_screen_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_screen_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q80_screen_parity COMMAND q80_screen_parity)
add_executable(q6k_vhead_parity tests/kernels/q6k_vhead_parity.cpp)
target_include_directories(q6k_vhead_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q6k_vhead_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q6k_vhead_parity COMMAND q6k_vhead_parity 65536 5 2560)
basalt_gpu_test(NAME q6k_vhead_5120_parity COMMAND q6k_vhead_parity 65536 5 5120)
if(BASALT_MODEL_QWEN4EXP)
# the decode GDN block against the per-stage verify kernels, bitwise (synthetic, GPU, no model; --bench)
add_executable(dec_gdn_parity
    tests/models/qwen4exp/kernels/dec_gdn_parity.cpp
    tests/models/qwen4exp/kernels/dec_gdn_parity_wide.cpp)
target_include_directories(dec_gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME dec_gdn_parity COMMAND dec_gdn_parity)
set_tests_properties(dec_gdn_parity PROPERTIES SKIP_RETURN_CODE 77)
# a GDN layer split by key-head group across two cards against the whole layer and a CPU reference (synthetic, GPU,
# no model; --bench)
add_executable(gdn_head_split_parity tests/models/qwen4exp/kernels/gdn_head_split_parity.cpp)
target_include_directories(gdn_head_split_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gdn_head_split_parity PRIVATE model_qwen4exp_kernels artifact ${_gpu_runtime_target})
basalt_gpu_test(NAME gdn_head_split_parity COMMAND gdn_head_split_parity)
set_tests_properties(gdn_head_split_parity PROPERTIES SKIP_RETURN_CODE 77)
# the peer table update by kernel and the counter zeroing against the span copy and memset they replace, bitwise
# (GPU, synthetic, no model; --bench times each behind a burst of expert copies on another stream)
add_executable(dm_table_put_parity tests/models/qwen4exp/kernels/dm_table_put_parity.cpp)
target_include_directories(dm_table_put_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dm_table_put_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME dm_table_put_parity COMMAND dm_table_put_parity)
set_tests_properties(dm_table_put_parity PROPERTIES SKIP_RETURN_CODE 77)
# the residency-biased router against native_router (lambda 0, bitwise) and a double-precision CPU rule (GPU, synthetic,
# no model; --bench times it beside the native router)
add_executable(route_prior_parity tests/models/qwen4exp/kernels/route_prior_parity.cpp)
target_include_directories(route_prior_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_prior_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME route_prior_parity COMMAND route_prior_parity)
set_tests_properties(route_prior_parity PROPERTIES SKIP_RETURN_CODE 77)
# the router that plans its rows itself against the router and resident_plan, bitwise (GPU, synthetic, no model)
add_executable(route_plan_parity tests/models/qwen4exp/kernels/route_plan_parity.cpp)
target_include_directories(route_plan_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_plan_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME route_plan_parity COMMAND route_plan_parity)
set_tests_properties(route_plan_parity PROPERTIES SKIP_RETURN_CODE 77)
# the overlapped windows kernels: the list copy of a stage snapshot against a CPU copy, and the flag raised behind a
# stream writes (GPU, synthetic, no model; --bench)
add_executable(pair_snapshot_parity tests/models/qwen4exp/kernels/pair_snapshot_parity.cpp)
target_include_directories(pair_snapshot_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(pair_snapshot_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME pair_snapshot_parity COMMAND pair_snapshot_parity)
set_tests_properties(pair_snapshot_parity PROPERTIES SKIP_RETURN_CODE 77)
# dense_tc (DEC_DTC) against native_mmvq: its columns' T contract bitwise, its error vs the dp4a kernels
add_executable(dense_tc_parity tests/models/qwen4exp/kernels/dense_tc_parity.cpp)
target_include_directories(dense_tc_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_tc_parity PRIVATE model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target})
basalt_gpu_test(NAME dense_tc_parity COMMAND dense_tc_parity)
set_tests_properties(dense_tc_parity PROPERTIES SKIP_RETURN_CODE 77)
# the DEC_COMMIT launches against the commit graph's per-layer calls, bitwise (synthetic, GPU; --bench)
add_executable(dec_commit_parity
    tests/models/qwen4exp/kernels/dec_commit_parity.cpp
    tests/models/qwen4exp/kernels/dec_commit_parity_finisher.cpp)
target_include_directories(dec_commit_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_commit_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME dec_commit_parity COMMAND dec_commit_parity)
basalt_gpu_test(NAME dec_commit_finisher COMMAND dec_commit_parity --finisher)
basalt_gpu_test(NAME dec_commit_lazy COMMAND dec_commit_parity --lazy)
endif()
# the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
# (GPU, synthetic, no model; --bench adds timings)
add_executable(iq_multi_parity tests/kernels/iq_multi_parity.cpp)
target_include_directories(iq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME iq_multi_parity COMMAND iq_multi_parity)
if(BASALT_MODEL_QWEN4EXP)
# the prompt path's chunked DeltaNet recurrence against the token-serial kernel before it and a double-precision
# CPU reference, output and state (GPU, synthetic, no model; --bench adds timings)
add_executable(gdn_chunk_parity tests/models/qwen4exp/prefill/gdn_chunk_parity.cu)
target_link_libraries(gdn_chunk_parity PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
target_include_directories(gdn_chunk_parity PRIVATE ${CMAKE_SOURCE_DIR}/include)
basalt_gpu_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity)
# the hyper-connection reads and prompt-path products on matrices held only as 8-bit copies
# against the bf16 ones (GPU, synthetic, no model; --bench adds timings)
add_executable(hc8_parity tests/models/qwen4exp/kernels/hc8_parity.cpp)
target_include_directories(hc8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc8_parity PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME hc8_parity COMMAND hc8_parity)
# native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the separate launches (GPU, synthetic,
# no model; --bench adds timings of a window's calls in a graph)
add_executable(native_grouped_parity tests/models/qwen4exp/kernels/native_grouped_parity.cpp)
target_include_directories(native_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(native_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME native_grouped_parity COMMAND native_grouped_parity)
# dec_moe_glue (plan built inside, gate/up pair kernel, SwiGLU, down) bitwise vs native_expert_grouped, every covered pair
basalt_gpu_test(NAME native_grouped_parity_glue COMMAND native_grouped_parity --glue)
set_tests_properties(native_grouped_parity_glue PROPERTIES TIMEOUT 300)
# a layer whose gate and up rows differ in type: the decode kernels per half bitwise vs the uniform ones, the persistent
# kernel vs grouped, the CPU tier vs its row kernels, all against a double reference
add_executable(mixed_gu_parity tests/models/qwen4exp/kernels/mixed_gu_parity.cpp)
target_include_directories(mixed_gu_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mixed_gu_parity PRIVATE model_qwen4exp_kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME mixed_gu_parity COMMAND mixed_gu_parity)
set_tests_properties(mixed_gu_parity PROPERTIES TIMEOUT 300)
add_executable(shared_expert_parity tests/models/qwen4exp/kernels/shared_expert_parity.cpp)
target_include_directories(shared_expert_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(shared_expert_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

# the MoE half of a decode layer: the engine's launch sequence against the persistent experts kernel (GPU, synthetic)
if(BASALT_BUILD_BENCH)
  add_executable(pk_moe_bench tests/models/qwen4exp/kernels/pk_moe_bench.cpp)
  target_include_directories(pk_moe_bench PRIVATE ${_gpu_include_directories})
  target_link_libraries(pk_moe_bench PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
endif()

add_executable(hc_fused_parity tests/models/qwen4exp/kernels/hc_fused_parity.cpp)
target_include_directories(hc_fused_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME hc_fused_parity COMMAND hc_fused_parity 20 1 8 --check-only --stress 200)
add_executable(hc_fp8_mix_parity tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp)
target_include_directories(hc_fp8_mix_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fp8_mix_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME hc_fp8_mix_parity COMMAND hc_fp8_mix_parity)
# the 2048-wide hc read (hc_fp8_mix.cu, its engine library) against a CPU reference, width invariance bitwise (GPU,
# synthetic, no model; --bench adds timings)
add_executable(hc_fp8_mix_ref_parity tests/models/qwen4exp/kernels/hc_fp8_mix_ref_parity.cu)
set_target_properties(hc_fp8_mix_ref_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(hc_fp8_mix_ref_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fp8_mix_ref_parity PRIVATE model_qwen4exp_hc_fp8_mix $<LINK_ONLY:kernels> ${_gpu_runtime_target})
basalt_gpu_test(NAME hc_fp8_mix_ref_parity COMMAND hc_fp8_mix_ref_parity)
set_tests_properties(hc_fp8_mix_ref_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(mid_chain_parity tests/models/qwen4exp/kernels/mid_chain_parity.cpp)
target_include_directories(mid_chain_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mid_chain_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mid_chain_parity COMMAND mid_chain_parity 20)
set_tests_properties(mid_chain_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
basalt_gpu_test(NAME mid_chain_parity_a3b COMMAND mid_chain_parity --a3b-parity)
set_tests_properties(mid_chain_parity_a3b PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
# mid_chain with one SM held (mid_chain_parity --hold), built with a short wait bound: below it the launch waits for the
# release and is bitwise, past it the waits give up through the abort word instead of trapping
add_executable(mid_chain_hold tests/models/qwen4exp/kernels/mid_chain_parity.cpp src/models/qwen4exp/kernels/mid_chain.cu)
target_include_directories(mid_chain_hold PRIVATE ${_gpu_include_directories})
target_compile_definitions(mid_chain_hold PRIVATE MKB_NS=200000000ull)
target_link_libraries(mid_chain_hold PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mid_chain_hold COMMAND mid_chain_hold 1 --hold 50)
basalt_gpu_test(NAME mid_chain_hold_abort COMMAND mid_chain_hold 1 --hold 600)
set_tests_properties(mid_chain_hold mid_chain_hold_abort PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
add_executable(qsa_mid_parity tests/models/qwen4exp/kernels/qsa_mid_parity.cpp)
target_include_directories(qsa_mid_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_mid_parity PRIVATE model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_mid_parity COMMAND qsa_mid_parity)
set_tests_properties(qsa_mid_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(gr_parity tests/models/qwen4exp/kernels/gr_parity.cpp)
target_include_directories(gr_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gr_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gr_parity COMMAND gr_parity --selftest)

add_executable(gdn_parity tests/models/qwen4exp/kernels/gdn_parity.cpp)
target_include_directories(gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gdn_parity COMMAND gdn_parity --selftest)

add_executable(s2_gemv_q8_parity tests/models/qwen4exp/kernels/s2_gemv_q8_parity.cpp)
target_include_directories(s2_gemv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_gemv_q8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)
endif()

add_executable(sampler_parity
    tests/kernels/sampler_parity.cpp
    tests/kernels/sampler_parity_ref.cpp
    tests/kernels/sampler_parity_selftest_a.cpp
    tests/kernels/sampler_parity_selftest_b.cpp
    tests/kernels/sampler_parity_split.cpp)
target_include_directories(sampler_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME sampler_parity COMMAND sampler_parity --selftest)
basalt_gpu_test(NAME sampler_split_parity COMMAND sampler_parity --split)
basalt_gpu_test(NAME sampler_drawn_parity COMMAND sampler_parity --drawn)
# a pick's log probability and the row's likeliest tokens (row_logprobs) against a double CPU reference
add_executable(logprobs_parity tests/kernels/logprobs_parity.cpp)
target_include_directories(logprobs_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(logprobs_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME logprobs_parity COMMAND logprobs_parity)
if(BASALT_MODEL_QWEN4EXP)
# the decode QSA top-k and the greedy argmax on thread-block clusters vs the one-CTA kernels, bitwise,
# captured in a graph too (GPU, synthetic, no model; skips without cluster support); --bench: per-call times
add_executable(decode_cluster_parity tests/models/qwen4exp/kernels/decode_cluster_parity.cpp)
target_include_directories(decode_cluster_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(decode_cluster_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
# the two-pass QSA block scores vs the 3xTF32 prompt scorer (the same ids, scored-again blocks bitwise) and vs a
# CPU reference (GPU, synthetic, no model); --bench: per-call times
add_executable(qsa_two_pass_parity tests/models/qwen4exp/kernels/qsa_two_pass_parity.cpp)
target_include_directories(qsa_two_pass_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_two_pass_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_two_pass_parity COMMAND qsa_two_pass_parity --selftest)

add_executable(rope_parity tests/models/qwen4exp/kernels/rope_parity.cpp)
target_include_directories(rope_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(rope_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME rope_parity COMMAND rope_parity --selftest)
endif()

add_executable(quantize_act_parity tests/kernels/quantize_act_parity.cpp)
target_include_directories(quantize_act_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(quantize_act_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

if(BASALT_MODEL_QWEN4EXP)
# the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
add_executable(route_window_parity tests/models/qwen4exp/kernels/route_window_parity.cpp)
target_include_directories(route_window_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_window_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME route_window_parity COMMAND route_window_parity)

add_executable(router_top10_parity tests/models/qwen4exp/kernels/router_top10_parity.cpp)
target_include_directories(router_top10_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(router_top10_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

add_executable(s_gemv_parity tests/models/qwen4exp/kernels/s_gemv_parity.cpp)
target_include_directories(s_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)
endif()

add_executable(elementwise_parity tests/kernels/elementwise_parity.cpp)
target_include_directories(elementwise_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(elementwise_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

# the device layernorm of a row, and the fused rms_norm_rows + q8_1, against the host loop and the two calls they
# replace (bitwise; a one-ULP layernorm difference is reported with its distance)
add_executable(row_norm_parity tests/kernels/row_norm_parity.cpp)
target_include_directories(row_norm_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(row_norm_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME row_norm_parity COMMAND row_norm_parity)

if(BUILD_TESTING)
  add_executable(doorbell_abort_test tests/kernels/doorbell_abort_test.cu)
  target_link_libraries(doorbell_abort_test PRIVATE kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME doorbell_abort_test COMMAND doorbell_abort_test)
  set_tests_properties(doorbell_abort_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# The red-control of the compute-sanitizer tail check: it plants a one-byte over-read past a 17-byte allocation, so a
# sanitizer run that cannot see the over-read is caught before a green parity run is believed.  The plain run reads
# inside the allocation and must stay clean.  tools/run_sanitizer.sh runs both under `--padding 65536`.
add_executable(red_control tests/kernels/red_control.cu)
target_include_directories(red_control PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels)
# `warnings` carries the project's warning policy, which under -DWERROR=ON turns a CUDA warning into an error.
target_link_libraries(red_control PRIVATE warnings ${_gpu_runtime_target})
basalt_gpu_test(NAME red_control COMMAND red_control)
set_tests_properties(red_control PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(bf16_gemv_parity tests/kernels/bf16_gemv_parity.cpp)
target_include_directories(bf16_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(bf16_gemv_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

if(BASALT_MODEL_QWEN4EXP)
add_executable(s_gemv_q8k_parity tests/models/qwen4exp/kernels/s_gemv_q8k_parity.cpp)
target_include_directories(s_gemv_q8k_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_q8k_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

add_executable(qsa_parity
    tests/models/qwen4exp/kernels/qsa_parity.cpp
    tests/models/qwen4exp/kernels/qsa_parity_decode.cpp
    tests/models/qwen4exp/kernels/qsa_parity_select.cpp)
target_include_directories(qsa_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_parity COMMAND qsa_parity --selftest)

# the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
# kernel's reach, with tied and with equal scores (synthetic, no model)
add_executable(qsa_scores_parity tests/models/qwen4exp/kernels/qsa_scores_parity.cpp)
target_include_directories(qsa_scores_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_scores_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_scores_parity COMMAND qsa_scores_parity 20)
endif()
add_executable(dequant_f16_parity tests/kernels/dequant_f16_parity.cpp)
target_include_directories(dequant_f16_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dequant_f16_parity PRIVATE kernels artifact ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
add_executable(qsa_topk_parity tests/models/qwen4exp/kernels/qsa_topk_parity.cpp)
target_include_directories(qsa_topk_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_topk_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)

# ---- the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
# `ngram.cpp` is host-only but lives in `kernels` because `ple.cu` shares its geometry constants, and
# splitting them across two libraries would only add a layer.
#
# The dense section (extracted to a file), the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
# artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
# INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
# re-learning.
add_executable(ple_parity
    tests/models/qwen4exp/kernels/ple_parity.cpp
    tests/models/qwen4exp/kernels/ple_parity_table.cpp)
target_include_directories(ple_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
set(PLE_FIXTURE_DIR "" CACHE PATH "Directory containing the ple_in.bin and ple_out.bin parity fixtures")
if(PLE_FIXTURE_DIR)
  basalt_gpu_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${PLE_FIXTURE_DIR}/ple_in.bin" --out "${PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
add_executable(kv_q8_parity tests/models/qwen4exp/kernels/kv_q8_parity.cpp)
target_include_directories(kv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q8_parity PRIVATE model_qwen4exp_kernels model_qwen4exp_prefill ${_gpu_runtime_target})
basalt_gpu_test(NAME kv_q8_parity COMMAND kv_q8_parity)

# Decode attention for a few queries vs qsa_decode_attn_batch + the gate, bitwise (GPU, synthetic, no model).
add_executable(qsa_dec_attn_parity tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp)
target_include_directories(qsa_dec_attn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_dec_attn_parity COMMAND qsa_dec_attn_parity 20)
add_executable(qsa_dec_fused_parity tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp)
target_include_directories(qsa_dec_fused_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_dec_fused_parity COMMAND qsa_dec_fused_parity 20)
basalt_gpu_test(NAME qsa_dec_fused_q4_parity COMMAND qsa_dec_fused_parity 20 0 1)
basalt_gpu_test(NAME qsa_dec_fused_q4_split_parity COMMAND qsa_dec_fused_parity 20 1 1)
basalt_gpu_test(NAME qsa_dec_fused_fp4_parity COMMAND qsa_dec_fused_parity 20 0 1 1)
basalt_gpu_test(NAME qsa_dec_fused_fp4_split_parity COMMAND qsa_dec_fused_parity 20 1 1 1)
add_executable(qsa_seg_parity tests/models/qwen4exp/kernels/qsa_seg_parity.cpp)
target_include_directories(qsa_seg_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_seg_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_seg_parity COMMAND qsa_seg_parity 20)
add_executable(qsa_verify_attn_parity tests/models/qwen4exp/kernels/qsa_verify_attn_parity.cpp)
target_include_directories(qsa_verify_attn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_verify_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME qsa_verify_attn_parity COMMAND qsa_verify_attn_parity 0)
# the device PLE gather against the host's (needs a pack: not in ctest)
add_executable(ple_dev_parity tests/models/qwen4exp/kernels/ple_dev_parity.cpp)
target_include_directories(ple_dev_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_dev_parity PRIVATE model_qwen4exp_kernels model_file ${_gpu_runtime_target})
add_executable(ple_win_parity tests/models/qwen4exp/kernels/ple_win_parity.cpp)
target_include_directories(ple_win_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_win_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME ple_win_parity COMMAND ple_win_parity 20)
add_executable(ple_key_rows_parity tests/models/qwen4exp/kernels/ple_key_rows_parity.cpp)
target_include_directories(ple_key_rows_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_key_rows_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME ple_key_rows_parity COMMAND ple_key_rows_parity 20)
add_executable(mmvf_multi_parity tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp)
target_include_directories(mmvf_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvf_multi_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mmvf_multi_parity COMMAND mmvf_multi_parity 20)
add_executable(q5k_head_parity tests/models/qwen4exp/kernels/q5k_head_parity.cpp)
target_include_directories(q5k_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q5k_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q5k_head_parity COMMAND q5k_head_parity 20000 5)
add_executable(q80_proxy_parity tests/models/qwen4exp/kernels/q80_proxy_parity.cpp)
target_include_directories(q80_proxy_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_proxy_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q80_proxy_parity COMMAND q80_proxy_parity 100000 200)
add_executable(head_topk_parity tests/models/qwen4exp/kernels/head_topk_parity.cpp)
target_include_directories(head_topk_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(head_topk_parity PRIVATE model_qwen4exp_kernels kernels_tile ${_gpu_runtime_target})
basalt_gpu_test(NAME head_topk_parity COMMAND head_topk_parity)
add_executable(i8p_head_parity tests/models/qwen4exp/kernels/i8p_head_parity.cpp)
target_include_directories(i8p_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(i8p_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME i8p_head_parity COMMAND i8p_head_parity 20096 2)
add_executable(q80_vhead_parity tests/models/qwen4exp/kernels/q80_vhead_parity.cpp)
target_include_directories(q80_vhead_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_vhead_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q80_vhead_parity COMMAND q80_vhead_parity 20000 3)
add_executable(q6k_head_parity tests/models/qwen4exp/kernels/q6k_head_parity.cpp)
target_include_directories(q6k_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q6k_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q6k_head_parity COMMAND q6k_head_parity 20000 5)

# KV streaming: streamed vs resident attention, bitwise (GPU, synthetic, no model).
add_executable(kv_stream_parity tests/models/qwen4exp/kernels/kv_stream_parity.cpp)
target_include_directories(kv_stream_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_stream_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME kv_stream_parity COMMAND kv_stream_parity)

# the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
add_executable(kv_hybrid_parity tests/models/qwen4exp/kernels/kv_hybrid_parity.cpp)
target_include_directories(kv_hybrid_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_hybrid_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
# the dense stack's K8V5 cache: prepare writes, decode/prompt readers and the output un-rotation (GPU, synthetic).
add_executable(dense_kv_k8v5_parity tests/kernels/dense_kv_k8v5_parity.cpp)
target_include_directories(dense_kv_k8v5_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_kv_k8v5_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME dense_kv_k8v5_parity COMMAND dense_kv_k8v5_parity)
# the K8V5 KV (rotated Q8_0 K + rotated Q5_1 V) vs host references (GPU, synthetic, no model).
add_executable(kv_k8v5_parity tests/models/qwen4exp/kernels/kv_k8v5_parity.cpp)
target_include_directories(kv_k8v5_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_k8v5_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME kv_k8v5_parity COMMAND kv_k8v5_parity)
# Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
add_executable(kv_q4_parity tests/models/qwen4exp/kernels/kv_q4_parity.cpp)
target_include_directories(kv_q4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q4_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME kv_q4_parity COMMAND kv_q4_parity)
# NVFP4 KV (E2M1 + E4M3/16) in the Q4_0 slots: the append, prompt batch, staging and gather against the CPU
# block reference (GPU, synthetic, no model).
add_executable(kv_nvfp4_parity tests/models/qwen4exp/kernels/kv_nvfp4_parity.cpp)
target_include_directories(kv_nvfp4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_nvfp4_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME kv_nvfp4_parity COMMAND kv_nvfp4_parity)
# The fused decode attention on a q4_0 cache against int8: us per call and the GB/s over the bytes each reads.
if(BASALT_BUILD_BENCH)
  add_executable(q4_attn_bench tests/models/qwen4exp/kernels/q4_attn_bench.cpp)
  target_include_directories(q4_attn_bench PRIVATE ${_gpu_include_directories})
  target_link_libraries(q4_attn_bench PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME q4_attn_bench COMMAND q4_attn_bench)
endif()
add_executable(cvec_parity tests/models/qwen4exp/kernels/cvec_parity.cpp)
target_include_directories(cvec_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(cvec_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME cvec_parity COMMAND cvec_parity)

# The per-hit and grouped expert kernels vs the reference ones, bitwise (GPU, synthetic, no model).
# `--bench` adds timings on engine-like shapes.
add_executable(s2_expert_grouped_parity tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp)
target_include_directories(s2_expert_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_expert_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)
endif()

# working-set lock of a host region (CPU only).
add_executable(platform_memory_test
  tests/platform/memory_test.cpp
  tests/platform/memory_thp_test.cpp)
target_link_libraries(platform_memory_test PRIVATE core ${_gpu_runtime_target})
basalt_embed_manifest(platform_memory_test)
basalt_cpu_test(NAME platform_memory_test COMMAND platform_memory_test)
# an integrated GPU's free memory from the host's available memory (CPU only).
add_executable(gpu_mem_info_test tests/core/gpu_mem_info_test.cpp)
target_link_libraries(gpu_mem_info_test PRIVATE core ${_gpu_runtime_target})
basalt_cpu_test(NAME gpu_mem_info_test COMMAND gpu_mem_info_test)

# A path carried as UTF-8 reaching the OS intact: the seam in both directions, and a path past 260 chars
# (longPathAware). The program also runs itself as a child with a non-ASCII name as one argument, which is how a
# pack path typed by a user arrives; on Windows argv is decoded with the process code page, so that case only
# passes because this executable carries the application manifest.
add_executable(path_utf8_test tests/platform/path_utf8_test.cpp)
target_link_libraries(path_utf8_test PRIVATE platform)
basalt_embed_manifest(path_utf8_test)
basalt_cpu_test(NAME path_utf8_test COMMAND path_utf8_test)
set_tests_properties(path_utf8_test PROPERTIES TIMEOUT 60)

# platform::MappedFile, file_size and pread_all on a scratch file (CPU only).
add_executable(mapped_file_test tests/platform/mapped_file_test.cpp)
target_link_libraries(mapped_file_test PRIVATE platform)
basalt_embed_manifest(mapped_file_test)
basalt_cpu_test(NAME mapped_file_test COMMAND mapped_file_test)
set_tests_properties(mapped_file_test PROPERTIES TIMEOUT 60)
if(NOT WIN32)
  add_executable(mapped_file_large_test tests/platform/mapped_file_large_test.cpp)
  target_link_libraries(mapped_file_large_test PRIVATE platform)
  basalt_cpu_test(NAME mapped_file_large_test COMMAND mapped_file_large_test)
  set_tests_properties(mapped_file_large_test PROPERTIES TIMEOUT 60)
endif()

# the platform seams below the engine: thread placement and topology, the compiler helpers, large host regions, the
# piped child, the system questions, the dynamic loader and the file writes and directory calls (CPU only, both platforms).
foreach(_t cpu_test compiler_test region_test process_pipe_test system_test file_write_test)
  add_executable(platform_${_t} tests/platform/${_t}.cpp)
  target_link_libraries(platform_${_t} PRIVATE platform Threads::Threads)
  target_include_directories(platform_${_t} PRIVATE include)
  basalt_embed_manifest(platform_${_t})
  basalt_cpu_test(NAME platform_${_t} COMMAND platform_${_t})
  set_tests_properties(platform_${_t} PROPERTIES TIMEOUT 120)
endforeach()

if(Python3_Interpreter_FOUND)
  basalt_cpu_test(NAME platform_exec_interrupt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/platform/exec_interrupt_test.py
                          $<TARGET_FILE:platform_process_pipe_test>)
  set_tests_properties(platform_exec_interrupt_test PROPERTIES TIMEOUT 30)
endif()

# the engine's load lines condensed for basalt-bench: lines, throttling, terminal mode (CPU only)
add_executable(load_summary_test tests/program/load_summary_test.cpp)
target_link_libraries(load_summary_test PRIVATE engine_session warnings)
basalt_embed_manifest(load_summary_test)
basalt_cpu_test(NAME load_summary_test COMMAND load_summary_test)
set_tests_properties(load_summary_test PROPERTIES TIMEOUT 60)

# the engine as a child process: an error line in a healthy start does not fail it, an exit before READY does (CPU only)
add_executable(engine_session_test tests/program/engine_session_test.cpp)
target_link_libraries(engine_session_test PRIVATE engine_session warnings)
basalt_embed_manifest(engine_session_test)
basalt_cpu_test(NAME engine_session_test COMMAND engine_session_test)
set_tests_properties(engine_session_test PROPERTIES TIMEOUT 60)

# the engine log helper: the line each level renders (CPU only)
add_executable(log_test tests/core/log_test.cpp)
target_include_directories(log_test PRIVATE include)
target_link_libraries(log_test PRIVATE warnings)
basalt_embed_manifest(log_test)
basalt_cpu_test(NAME log_test COMMAND log_test)
set_tests_properties(log_test PROPERTIES TIMEOUT 60)
# the expert tiers' admission and placement rules on synthetic id streams (no GPU)
add_executable(tier_policy_test tests/core/tier_policy_test.cpp)
target_include_directories(tier_policy_test PRIVATE include)
basalt_embed_manifest(tier_policy_test)
basalt_cpu_test(NAME tier_policy_test COMMAND tier_policy_test)
add_executable(file_reads_test tests/core/file_reads_test.cpp src/core/file_reads.cpp)
target_include_directories(file_reads_test PRIVATE include)
target_compile_definitions(file_reads_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(file_reads_test PRIVATE platform Threads::Threads)
basalt_embed_manifest(file_reads_test)
basalt_cpu_test(NAME file_reads_test COMMAND file_reads_test)
# the shared expert tier on a synthetic pack: slots follow a routing stream with an admission threshold (needs a GPU)
add_executable(expert_tier_test tests/core/expert_tier_test.cpp)
target_include_directories(expert_tier_test PRIVATE include ${_gpu_include_directories})
target_compile_definitions(expert_tier_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(expert_tier_test PRIVATE expert_tier ${_gpu_runtime_target})
basalt_embed_manifest(expert_tier_test)
basalt_gpu_test(NAME expert_tier_test COMMAND expert_tier_test)
set_tests_properties(expert_tier_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(exact_slots_test tests/core/exact_slots_test.cpp)
target_include_directories(exact_slots_test PRIVATE include)
target_link_libraries(exact_slots_test PRIVATE warnings)
basalt_embed_manifest(exact_slots_test)
basalt_cpu_test(NAME exact_slots_test COMMAND exact_slots_test)
set_tests_properties(exact_slots_test PROPERTIES TIMEOUT 60)
# the per-lane SPSC trace rings: order, drop-newest, wrap, a producer thread against the draining main thread (CPU only)
add_executable(trace_ring_test tests/core/trace_ring_test.cpp)
target_include_directories(trace_ring_test PRIVATE include)
target_link_libraries(trace_ring_test PRIVATE warnings Threads::Threads)
basalt_cpu_test(NAME trace_ring_test COMMAND trace_ring_test)
set_tests_properties(trace_ring_test PROPERTIES TIMEOUT 120)
# the last-look hook of core/progress.hpp: once per process, a null hook does nothing, racing exits (CPU only)
add_executable(last_look_test tests/core/last_look_test.cpp)
target_include_directories(last_look_test PRIVATE include)
target_link_libraries(last_look_test PRIVATE platform warnings Threads::Threads)
basalt_cpu_test(NAME last_look_test COMMAND last_look_test)
set_tests_properties(last_look_test PROPERTIES TIMEOUT 60)
# the shared window timers: owner vs side totals, Owner nesting, a Timer's span, the ms conversion (CPU only)
add_executable(window_clock_test tests/core/window_clock_test.cpp)
target_include_directories(window_clock_test PRIVATE include)
target_link_libraries(window_clock_test PRIVATE warnings Threads::Threads)
basalt_cpu_test(NAME window_clock_test COMMAND window_clock_test)
set_tests_properties(window_clock_test PROPERTIES TIMEOUT 60)
# the flight recorder: chrome_json's exact text and a Recorder end to end - dump, window, pruning (CPU only)
add_executable(trace_recorder_test tests/core/trace_recorder_test.cpp)
target_include_directories(trace_recorder_test PRIVATE include)
target_link_libraries(trace_recorder_test PRIVATE trace_recorder warnings Threads::Threads)
target_compile_definitions(trace_recorder_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
basalt_cpu_test(NAME trace_recorder_test COMMAND trace_recorder_test)
set_tests_properties(trace_recorder_test PROPERTIES TIMEOUT 120)
# the TRACE command's reply line: trace_reply.hpp's pure state machine (CPU only)
add_executable(trace_reply_test tests/program/trace_reply_test.cpp)
target_include_directories(trace_reply_test PRIVATE src/program/serve include)
target_link_libraries(trace_reply_test PRIVATE warnings)
basalt_cpu_test(NAME trace_reply_test COMMAND trace_reply_test)
set_tests_properties(trace_reply_test PROPERTIES TIMEOUT 60)
# how far a request's KV may take the expert cache down: admission.hpp (CPU only)
add_executable(admission_floor_test tests/program/admission_floor_test.cpp)
target_include_directories(admission_floor_test PRIVATE src/models/qwen4exp/serve)
target_link_libraries(admission_floor_test PRIVATE warnings)
basalt_cpu_test(NAME admission_floor_test COMMAND admission_floor_test)
set_tests_properties(admission_floor_test PROPERTIES TIMEOUT 60)
# the order of a SLEEP's and a WAKE's steps: sleep_order.hpp over recording steps (CPU only)
add_executable(sleep_order_test tests/program/sleep_order_test.cpp)
target_include_directories(sleep_order_test PRIVATE src/program/serve include)
target_link_libraries(sleep_order_test PRIVATE warnings)
basalt_cpu_test(NAME sleep_order_test COMMAND sleep_order_test)
set_tests_properties(sleep_order_test PROPERTIES TIMEOUT 60)

# the gpu setting: parsing, the card choice and the roles, over fake card tables (CPU only)
add_executable(gpu_select_test tests/program/gpu_select_test.cpp)
target_link_libraries(gpu_select_test PRIVATE engine_session warnings)
basalt_embed_manifest(gpu_select_test)
basalt_cpu_test(NAME gpu_select_test COMMAND gpu_select_test)
set_tests_properties(gpu_select_test PROPERTIES TIMEOUT 60)
add_executable(ppl_gate_test tests/program/ppl_gate_test.cpp)
target_link_libraries(ppl_gate_test PRIVATE engine_session warnings)
basalt_embed_manifest(ppl_gate_test)
basalt_cpu_test(NAME ppl_gate_test COMMAND ppl_gate_test)
set_tests_properties(ppl_gate_test PROPERTIES TIMEOUT 60)

# quality suite safetensors reader, Basalt row parser, KLD / top-1 / PPL / bootstrap math (CPU only)
add_executable(quality_suite_test tests/program/quality_suite_test.cpp src/program/quality_suite.cpp)
target_include_directories(quality_suite_test PRIVATE src/program include)
target_link_libraries(quality_suite_test PRIVATE platform warnings)
basalt_embed_manifest(quality_suite_test)
basalt_cpu_test(NAME quality_suite_test COMMAND quality_suite_test)
set_tests_properties(quality_suite_test PROPERTIES TIMEOUT 60)
add_executable(multi_gpu_test tests/model/multi_gpu_test.cpp src/model/multi_gpu.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_include_directories(multi_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(multi_gpu_test PRIVATE warnings)
basalt_cpu_test(NAME multi_gpu_test COMMAND multi_gpu_test)
set_tests_properties(multi_gpu_test PROPERTIES TIMEOUT 60)

add_executable(stage_tuner_test tests/model/stage_tuner_test.cpp src/model/stage_tuner.cpp)
target_include_directories(stage_tuner_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(stage_tuner_test PRIVATE warnings)
basalt_cpu_test(NAME stage_tuner_test COMMAND stage_tuner_test)
set_tests_properties(stage_tuner_test PROPERTIES TIMEOUT 60)
add_executable(gpu_check_test tests/model/gpu_check_test.cpp src/model/gpu_check.cpp)
target_include_directories(gpu_check_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gpu_check_test PRIVATE warnings)
basalt_cpu_test(NAME gpu_check_test COMMAND gpu_check_test)
set_tests_properties(gpu_check_test PROPERTIES TIMEOUT 60)
add_executable(chunk_plan_test tests/prefill/chunk_plan_test.cpp)
target_include_directories(chunk_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(chunk_plan_test PRIVATE warnings)
basalt_cpu_test(NAME chunk_plan_test COMMAND chunk_plan_test)
set_tests_properties(chunk_plan_test PROPERTIES TIMEOUT 60)

# the start-up picks for settings left out: the rules and the printed line (CPU only)
add_executable(image_loan_test tests/program/image_loan_test.cpp)
target_link_libraries(image_loan_test PRIVATE engine_session warnings)
basalt_embed_manifest(image_loan_test)
basalt_cpu_test(NAME image_loan_test COMMAND image_loan_test)
set_tests_properties(image_loan_test PROPERTIES TIMEOUT 60)
if(BASALT_MODEL_QWEN4EXP)
# a prompt loan's table work: the re-lend split and the routed experts' trades, on a model of the cache (CPU only)
add_executable(loan_moves_test tests/program/loan_moves_test.cpp src/models/qwen4exp/serve/loan_moves.cpp)
target_include_directories(loan_moves_test PRIVATE include src/models/qwen4exp/serve)
target_link_libraries(loan_moves_test PRIVATE warnings)
basalt_embed_manifest(loan_moves_test)
basalt_cpu_test(NAME loan_moves_test COMMAND loan_moves_test)
set_tests_properties(loan_moves_test PROPERTIES TIMEOUT 60)
# the gate between a staged batch window and the KV moves (CPU only, header only)
add_executable(pipe_gate_test tests/program/pipe_gate_test.cpp)
target_include_directories(pipe_gate_test PRIVATE src/models/qwen4exp/serve)
target_link_libraries(pipe_gate_test PRIVATE warnings Threads::Threads)
basalt_embed_manifest(pipe_gate_test)
basalt_cpu_test(NAME pipe_gate_test COMMAND pipe_gate_test)
set_tests_properties(pipe_gate_test PROPERTIES TIMEOUT 60)
endif()
# the rows a verify window keeps when it ends the reply or not (CPU only)
add_executable(reply_rows_test tests/program/reply_rows_test.cpp)
target_include_directories(reply_rows_test PRIVATE src/program/serve)
target_link_libraries(reply_rows_test PRIVATE warnings)
basalt_embed_manifest(reply_rows_test)
basalt_cpu_test(NAME reply_rows_test COMMAND reply_rows_test)
set_tests_properties(reply_rows_test PROPERTIES TIMEOUT 60)
# the console's per-slot counts and the expert map's sample (CPU only)
add_executable(console_stats_test tests/program/console_stats_test.cpp)
target_include_directories(console_stats_test PRIVATE src/program/serve include)
target_link_libraries(console_stats_test PRIVATE warnings)
basalt_embed_manifest(console_stats_test)
basalt_cpu_test(NAME console_stats_test COMMAND console_stats_test)
set_tests_properties(console_stats_test PROPERTIES TIMEOUT 60)
# the decode-gap warning: cause picker, counters, limiter and XGAP line (CPU only)
add_executable(decode_gaps_test tests/program/decode_gaps_test.cpp)
target_include_directories(decode_gaps_test PRIVATE src/program/serve include)
target_link_libraries(decode_gaps_test PRIVATE warnings)
basalt_embed_manifest(decode_gaps_test)
basalt_cpu_test(NAME decode_gaps_test COMMAND decode_gaps_test)
set_tests_properties(decode_gaps_test PROPERTIES TIMEOUT 60)
# a sent pick's log probability and the row's likeliest tokens (CPU only)
add_executable(logprobs_test tests/program/logprobs_test.cpp)
target_include_directories(logprobs_test PRIVATE src/program/serve include)
target_link_libraries(logprobs_test PRIVATE warnings)
basalt_embed_manifest(logprobs_test)
basalt_cpu_test(NAME logprobs_test COMMAND logprobs_test)
set_tests_properties(logprobs_test PROPERTIES TIMEOUT 60)
# the lines the server reads from the engine: the conversation cache's figures and the context-overflow ERR
add_executable(protocol_lines_test tests/program/protocol_lines_test.cpp)
target_include_directories(protocol_lines_test PRIVATE include)
target_link_libraries(protocol_lines_test PRIVATE warnings)
basalt_embed_manifest(protocol_lines_test)
basalt_cpu_test(NAME protocol_lines_test COMMAND protocol_lines_test)
set_tests_properties(protocol_lines_test PROPERTIES TIMEOUT 60)
add_executable(auto_plan_test tests/program/auto_plan_test.cpp)
target_link_libraries(auto_plan_test PRIVATE engine_session warnings)
basalt_embed_manifest(auto_plan_test)
basalt_cpu_test(NAME auto_plan_test COMMAND auto_plan_test)
set_tests_properties(auto_plan_test PROPERTIES TIMEOUT 60)

# the grammar engine, guard, schema-to-grammar, and llama.cpp grammar tests (CPU only)
add_executable(grammar_tests
  tests/program/grammar_suite_main.cpp
  tests/program/grammar_test.cpp
  tests/program/grammar_lazy_test.cpp
  tests/program/grammar_guard_test.cpp
  tests/program/grammar_guard_forms_test.cpp
  tests/program/grammar_guard_drafts_test.cpp
  tests/program/grammar_schema_test.cpp
  tests/program/grammar_schema_forms_test.cpp
  tests/program/grammar_llama_parser_test.cpp
  tests/program/grammar_llama_state_test.cpp
  tests/program/grammar_llama_accept_test.cpp
  tests/program/grammar_llama_accept_schema_test.cpp
  tests/program/grammar_llama_schema_test.cpp
  tests/program/grammar_llama_schema_cases_a.cpp
  tests/program/grammar_llama_schema_cases_b.cpp
  tests/program/grammar_llama_schema_cases_c.cpp)
target_include_directories(grammar_tests PRIVATE src/program/grammar)
target_link_libraries(grammar_tests PRIVATE grammar warnings)
basalt_embed_manifest(grammar_tests)
basalt_cpu_test(NAME grammar_tests COMMAND grammar_tests)
set_tests_properties(grammar_tests PROPERTIES TIMEOUT 300)

add_executable(script_guard_test tests/program/script_guard_test.cpp)
target_link_libraries(script_guard_test PRIVATE grammar warnings)
basalt_embed_manifest(script_guard_test)
basalt_cpu_test(NAME script_guard_test COMMAND script_guard_test)
set_tests_properties(script_guard_test PROPERTIES TIMEOUT 60)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(pinned_shared_test tests/core/pinned_shared_test.cpp)
  target_link_libraries(pinned_shared_test PRIVATE core ${_gpu_runtime_target})
  basalt_cpu_test(NAME pinned_shared_test COMMAND pinned_shared_test)
endif()

add_executable(loader_test
  tests/core/loader_test.cpp
  tests/core/loader_test_device.cpp)
target_link_libraries(loader_test PRIVATE core ${_gpu_runtime_target})
basalt_embed_manifest(loader_test)
basalt_cpu_test(NAME loader_test COMMAND loader_test)
add_executable(load_progress_tests
  tests/core/load_progress_suite_main.cpp
  tests/core/load_progress_test.cpp
  tests/core/load_progress_two_starts_test.cpp)
target_link_libraries(load_progress_tests PRIVATE platform warnings)
target_include_directories(load_progress_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_cpu_test(NAME load_progress_tests COMMAND load_progress_tests)
add_executable(device_memory_test tests/core/device_memory_test.cpp)
target_link_libraries(device_memory_test PRIVATE core ${_gpu_runtime_target})
basalt_gpu_test(NAME device_memory_test COMMAND device_memory_test)
set_tests_properties(device_memory_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(elastic_array_test tests/core/elastic_array_test.cpp)
target_link_libraries(elastic_array_test PRIVATE core ${_gpu_runtime_target})
basalt_gpu_test(NAME elastic_array_test COMMAND elastic_array_test)
set_tests_properties(elastic_array_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(kv_pool_test tests/core/kv_pool_test.cpp)
target_include_directories(kv_pool_test PRIVATE include)
basalt_cpu_test(NAME kv_pool_test COMMAND kv_pool_test)
add_executable(kv_reservoir_test tests/core/kv_reservoir_test.cpp)
target_include_directories(kv_reservoir_test PRIVATE include)
basalt_cpu_test(NAME kv_reservoir_test COMMAND kv_reservoir_test)
add_executable(shipped_profiles_test tests/core/shipped_profiles_test.cpp)
target_link_libraries(shipped_profiles_test PRIVATE tiers platform)
target_include_directories(shipped_profiles_test PRIVATE include)
basalt_embed_manifest(shipped_profiles_test)
basalt_cpu_test(NAME shipped_profiles_test COMMAND shipped_profiles_test ${CMAKE_CURRENT_SOURCE_DIR}/data/profiles)

add_executable(ple_reader_ram_test tests/ngram/ple_reader_ram_test.cpp src/ngram/ple_reader.cpp)
target_link_libraries(ple_reader_ram_test PRIVATE platform warnings Threads::Threads)
target_include_directories(ple_reader_ram_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_embed_manifest(ple_reader_ram_test)
basalt_cpu_test(NAME ple_reader_ram_test COMMAND ple_reader_ram_test)
set_tests_properties(ple_reader_ram_test PROPERTIES TIMEOUT 60)

add_executable(ple_reader_concurrency_test tests/ngram/ple_reader_concurrency_test.cpp src/ngram/ple_reader.cpp)
target_link_libraries(ple_reader_concurrency_test PRIVATE platform warnings Threads::Threads)
target_include_directories(ple_reader_concurrency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_embed_manifest(ple_reader_concurrency_test)
basalt_cpu_test(NAME ple_reader_concurrency_test COMMAND ple_reader_concurrency_test)
# The test runs four callers itself; keep other CPU tests from competing with them, especially the close latency check.
set_tests_properties(ple_reader_concurrency_test PROPERTIES TIMEOUT 120 PROCESSORS 4)

# A stdlib mirror of the serving core's split-pipeline teardown ordering: the real pipe is TU-local and
# SessionRuntime needs a loaded model plus two cards, so the test re-creates the ownership graph itself.
# No engine link, no GPU.
add_executable(split_pipe_teardown_order_test tests/concurrency/split_pipe_teardown_order_test.cpp)
target_link_libraries(split_pipe_teardown_order_test PRIVATE warnings Threads::Threads)
basalt_embed_manifest(split_pipe_teardown_order_test)
basalt_cpu_test(NAME split_pipe_teardown_order_test COMMAND split_pipe_teardown_order_test)
set_tests_properties(split_pipe_teardown_order_test PROPERTIES TIMEOUT 120 PROCESSORS 4)

# A stdlib mirror of the serving core's parked-prompt drain ordering: the deferral's stream is a GPU
# stream and the checkpoint bytes are page-locked pool memory, so the test re-creates the ownership graph
# itself. No engine link, no GPU.
add_executable(park_prompt_drain_order_test tests/concurrency/park_prompt_drain_order_test.cpp)
target_link_libraries(park_prompt_drain_order_test PRIVATE warnings Threads::Threads)
basalt_embed_manifest(park_prompt_drain_order_test)
basalt_cpu_test(NAME park_prompt_drain_order_test COMMAND park_prompt_drain_order_test)
set_tests_properties(park_prompt_drain_order_test PROPERTIES TIMEOUT 120 PROCESSORS 4)

if(BASALT_MODEL_QWEN4EXP)
# the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
add_executable(ple_reader_test tests/ngram/ple_reader_test.cpp)
target_include_directories(ple_reader_test PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_reader_test PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
basalt_embed_manifest(ple_reader_test)
basalt_gpu_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
endif()

# The GPU test runs ON THE TARGET PC. `--selftest` allocates
# and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
# which is correct: an engine that targets one GPU should not report a pass for having no GPU.
basalt_gpu_test(NAME cuda_device_selftest COMMAND basalt-device --selftest)
endif()

# ---- kernels_cpu ----
#
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
# speculation components that need no GPU.
add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)
if(BUILD_TESTING)
  add_executable(spec_tests
    tests/spec/spec_suite_main.cpp
    tests/spec/suffix_drafter_test.cpp
    tests/spec/controller_test.cpp
    tests/spec/draft_policy_test.cpp)
  target_link_libraries(spec_tests PRIVATE spec)
  basalt_cpu_test(NAME spec_tests COMMAND spec_tests)
endif()
if(BUILD_TESTING)
  # header-only serve/program policy tests (CPU)
  add_executable(program_header_tests
    tests/program/program_header_suite_main.cpp
    tests/program/conv_cache_test.cpp
    tests/program/prefix_anchor_test.cpp
    tests/program/prompt_parts_test.cpp
    tests/program/batch_plan_test.cpp
    tests/program/media_cache_test.cpp)
  target_include_directories(program_header_tests PRIVATE src include)
  target_link_libraries(program_header_tests PRIVATE warnings)
  basalt_cpu_test(NAME program_header_tests COMMAND program_header_tests)
  # header-only kernel bit/rule tests (CPU)
  add_executable(kernels_header_tests
    tests/kernels/kernels_header_suite_main.cpp
    tests/kernels/bf16_bits_test.cpp
    tests/kernels/route_lossy_test.cpp)
  target_include_directories(kernels_header_tests PRIVATE include)
  basalt_cpu_test(NAME kernels_header_tests COMMAND kernels_header_tests)
endif()

add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp
            src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)

# ---- ggml, extracted ----
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                         src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                                         src/kernels/cpu/mxfp4_avx512.cpp
                                         src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
                                         src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
                                         src/kernels/cpu/iq1_avx2.cpp src/kernels/cpu/iq1_avx2_vnni.cpp
                                         src/kernels/cpu/kq_avx2.cpp
                                         src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                         src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp
                                         src/kernels/cpu/exl3_avx512.cpp
                                         src/kernels/cpu/stq_pair_cpu.cpp src/kernels/cpu/stq_pair_avx2.cpp
                                         src/kernels/cpu/stq_pair_avx2_vnni.cpp src/kernels/cpu/stq_pair_avx512.cpp
                                         $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it). MSVC compiles the
# intrinsics without a switch.
if(MSVC)
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
else()
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
endif()
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
# the same rows with AVX-VNNI (`vpdpbusd`), for the AVX2 CPUs without AVX-VNNI-INT8, called behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the router lookahead's AVX1 dot (called behind cpu_avx1_ok)
set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
# the EXL3 experts' AVX2 and AVX-512 rows (called behind cpu_avx2_ok / cpu_avx512_ok)
set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
if(BASALT_ARM64)
  basalt_arm64_kernels_cpu()   # the NEON kernels in place of the x86 ones (cmake/arm64.cmake)
  # deferred to the end of this file, when every target and test exists: the x86 kernels' own tests are not built
  cmake_language(DEFER CALL basalt_arm64_disable avx_bench exl3_cpu_parity exl3_gpu_parity stq_pair1_parity iq_avx2_test iq1_avx2_test iq_avx512_test mxfp4_cpu_rows_test nvfp4_cpu_rows_test kq_cpu_rows_test router_dot_parity)
endif()
if(BUILD_TESTING)
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity tests/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE kernels_cpu)
  basalt_gpu_test(NAME router_dot_parity COMMAND router_dot_parity)
endif()
# MMQ (ggml-cuda) for the prompt path's experts: the kernel, one instance per format the packs use, and the
# activation quantizer; mmq_host.cu holds its few host symbols
set(_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
# the Q2_0 pack's prompt experts on the engine's own int8 kernels (moe_fused.cu)
set(_mmq_fast_srcs src/prefill/moe_mmq.cu
            src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
# q8_0: the drafter's matrices
foreach(_t IN LISTS _mmq_types)
  list(APPEND _mmq_fast_srcs src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
add_library(mmq STATIC ${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
# appended: the PEER_ADA block above already set these files' options (the peer's sm_89 code)
set_property(SOURCE ${_mmq_fast_srcs} APPEND PROPERTY COMPILE_OPTIONS "--use_fast_math")
# MSVC's COFF object holds 65536 sections; the instantiated MMQ formats exceed that in one TU without /bigobj.
if(MSVC)
  target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
target_link_libraries(mmq PUBLIC ggml_quants core ${_gpu_runtime_target})
# multi-GPU: a second card's share of a prompt chunk's routed experts, on the MMQ products
add_library(peer_share STATIC src/prefill/peer_share.cpp)
target_include_directories(peer_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(peer_share PUBLIC mmq kernels ${_gpu_runtime_target})
if(BASALT_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp_prefill PUBLIC mmq peer_share prefill_i8 prefill_q8)
# the FP4 block-scaled tensor-core products (need the a-variant of the architecture)
# the fused prompt experts: on the MMQ device code, with its flags
add_library(model_qwen4exp_moe_fused STATIC src/models/qwen4exp/prefill/moe_fused.cu src/models/qwen4exp/prefill/moe_fused_iq.cu)
target_include_directories(model_qwen4exp_moe_fused PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(model_qwen4exp_moe_fused PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
target_link_libraries(model_qwen4exp_moe_fused PUBLIC mmq ${_gpu_runtime_target})
target_link_libraries(model_qwen4exp_prefill PUBLIC model_qwen4exp_moe_fused)
endif()
# a prompt chunk's products against FP8 E4M3 weights on the FP8 tensor cores (W8A8)
add_library(prefill_fp8 STATIC src/prefill/fp8_gemm.cu)
set_target_properties(prefill_fp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the block-scaled mma
target_include_directories(prefill_fp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the quantizer and product against CPU references, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp8_gemm_test tests/kernels/fp8_gemm_test.cpp)
  target_link_libraries(fp8_gemm_test PRIVATE prefill_fp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME fp8_gemm_test COMMAND fp8_gemm_test)
  set_tests_properties(fp8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the producers that round their rows to E4M3 for an F8 output projection: bitwise quantize's
  add_executable(e4m3_producers_test tests/kernels/e4m3_producers_test.cpp)
  target_link_libraries(e4m3_producers_test PRIVATE prefill_fp8 prefill_i8 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME e4m3_producers_test COMMAND e4m3_producers_test)
  set_tests_properties(e4m3_producers_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the prompt chunk's BF16 entry points against the FP32 kernels on the widened values
  add_executable(bf16_chunk_test tests/kernels/bf16_chunk_test.cpp)
  target_link_libraries(bf16_chunk_test PRIVATE prefill_fp8 prefill_fp4 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME bf16_chunk_test COMMAND bf16_chunk_test)
  set_tests_properties(bf16_chunk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# NInfer's row-scaled E4M3 W8A8 GEMM (the block-scaled FP8 mma needs the a-variant of the architecture); its device
# templates are include/basalt/kernels/fp8_tma/*.cuh
add_library(fp8_tma STATIC src/kernels/cuda/fp8_gemm.cu)
set_target_properties(fp8_tma PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(fp8_tma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fp8_tma PUBLIC ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the plain product at the hyper-connection down shape against a CPU product, the same bits at every call length;
  # --bench for us a call, --tiers for tile schedules through the same launcher
  add_executable(fp8_a8_gemm_test tests/kernels/fp8_a8_gemm_test.cu)
  set_target_properties(fp8_a8_gemm_test PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_link_libraries(fp8_a8_gemm_test PRIVATE fp8_tma ${_gpu_runtime_target})
  basalt_gpu_test(NAME fp8_a8_gemm_test COMMAND fp8_a8_gemm_test)
  set_tests_properties(fp8_a8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# a decode window's products against FP8 and NVFP4 matrices (the NVFP4 codes convert with sm_120a instructions)
add_library(window_gemm STATIC src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu
                               src/kernels/cuda/window_gemm_nvfp4.cu)
set_target_properties(window_gemm PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(window_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(window_gemm PUBLIC core ${_gpu_runtime_target})
add_library(prefill_fp4 STATIC src/prefill/moe_fp4.cu src/prefill/fp4_dense.cu)
set_target_properties(prefill_fp4 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp4 PUBLIC mmq ${_gpu_runtime_target})
add_library(prefill_mxfp8 STATIC src/prefill/moe_mxfp8.cu)
set_target_properties(prefill_mxfp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_mxfp8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(moe_mxfp8_test tests/kernels/moe_mxfp8_test.cpp)
  target_link_libraries(moe_mxfp8_test PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME moe_mxfp8_test COMMAND moe_mxfp8_test)
  set_tests_properties(moe_mxfp8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(qwen4_mx8_prefill_parity tests/kernels/qwen4_mx8_prefill_parity.cpp)
  target_link_libraries(qwen4_mx8_prefill_parity PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen4_mx8_prefill_parity COMMAND qwen4_mx8_prefill_parity)
  set_tests_properties(qwen4_mx8_prefill_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
# a prompt chunk's products against int8 planes (per-128 block scales) on the int8 tensor cores (W8A8)
add_library(prefill_i8 STATIC src/prefill/i8_gemm.cu)
set_target_properties(prefill_i8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_i8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_i8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the epilogues bit for bit: BF16 is Store's value rounded, Add adds it, on every path
  add_executable(i8_gemm_epilogue_test tests/kernels/i8_gemm_epilogue_test.cpp)
  target_link_libraries(i8_gemm_epilogue_test PRIVATE prefill_i8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME i8_gemm_epilogue_test COMMAND i8_gemm_epilogue_test)
  set_tests_properties(i8_gemm_epilogue_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
add_library(prefill_q8 STATIC src/prefill/q8_gemm.cu)
set_target_properties(prefill_q8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_q8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_q8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(q8_gemm_test tests/kernels/q8_gemm_test.cpp)
  target_link_libraries(q8_gemm_test PRIVATE prefill_q8 window_gemm kernels mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME q8_gemm_test COMMAND q8_gemm_test)
  set_tests_properties(q8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(BASALT_MODEL_QWEN4EXP)
  target_link_libraries(model_qwen4exp_prefill PUBLIC prefill_fp4)
endif()
if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  # the fused int8 experts against a double-precision reference and the MMQ path (exit 77 without int8 tensor cores)
  add_executable(prefill_fused_moe_test tests/models/qwen4exp/prefill/prefill_fused_moe_test.cpp)
  target_link_libraries(prefill_fused_moe_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
  set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
  add_executable(prefill_fused_iq_test tests/models/qwen4exp/prefill/prefill_fused_iq_test.cpp)
  target_link_libraries(prefill_fused_iq_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
  set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  # a small chunk's experts on the CPU pool against MMQ and a double-precision reference
  add_executable(prefill_cpu_share_test tests/cuda/prefill_cpu_share_test.cpp)
  target_link_libraries(prefill_cpu_share_test PRIVATE mmq kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_cpu_share_test COMMAND prefill_cpu_share_test)
  set_tests_properties(prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a second card's share of a chunk's experts against the main card's MMQ and a double-precision reference (two GPUs)
  add_executable(peer_share_parity tests/prefill/peer_share_parity.cu)
  target_link_libraries(peer_share_parity PRIVATE peer_share core ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME peer_share_parity COMMAND peer_share_parity)
  set_tests_properties(peer_share_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  if(BASALT_PEER_ARCH_FLAGS)
    # its SwiGLU runs on the second card, which may be an older peer
    set_property(SOURCE tests/prefill/peer_share_parity.cu APPEND PROPERTY COMPILE_OPTIONS
                 ${BASALT_PEER_ARCH_FLAGS})
  endif()
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(prefill_pinned_copy_test tests/models/qwen4exp/prefill/prefill_pinned_copy_test.cpp)
  target_include_directories(prefill_pinned_copy_test PRIVATE src)
  basalt_cpu_test(NAME prefill_pinned_copy_test COMMAND prefill_pinned_copy_test)
  add_executable(prefill_ple_warm_test tests/models/qwen4exp/prefill/prefill_ple_warm_test.cpp)
  target_include_directories(prefill_ple_warm_test PRIVATE src)
  target_link_libraries(prefill_ple_warm_test PRIVATE warnings Threads::Threads)
  basalt_cpu_test(NAME prefill_ple_warm_test COMMAND prefill_ple_warm_test)
  # the warm-up blocks its caller and spawns no thread, and survives warm-ups beside driver traffic
  add_executable(prefill_ple_warm_race_test tests/models/qwen4exp/prefill/prefill_ple_warm_race_test.cpp)
  target_link_libraries(prefill_ple_warm_race_test PRIVATE model_qwen4exp_prefill platform ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_ple_warm_race_test COMMAND prefill_ple_warm_race_test)
  set_tests_properties(prefill_ple_warm_race_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  # the prompt path's routed-entry histogram against a host count
  add_executable(prefill_route_count_test tests/models/qwen4exp/prefill/prefill_route_count_test.cpp)
  target_link_libraries(prefill_route_count_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_route_count_test COMMAND prefill_route_count_test)
  set_tests_properties(prefill_route_count_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt path's buffer layout against its sizing (no device memory), once per expert layout
  add_executable(prefill_layout_test tests/models/qwen4exp/prefill/prefill_layout_test.cpp)
  target_link_libraries(prefill_layout_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  foreach(_mode nvfp4 mixed kquant q2)
    basalt_gpu_test(NAME prefill_layout_${_mode} COMMAND prefill_layout_test ${_mode})
    set_tests_properties(prefill_layout_${_mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
  # MMQ for the K-quant experts against the FP16 dequant + cuBLAS path and a double-precision reference (--bench: timings)
  add_executable(prefill_mmq_iq1s_test tests/cuda/prefill_mmq_iq1s_test.cpp)
  target_link_libraries(prefill_mmq_iq1s_test PRIVATE model_qwen4exp_prefill mmq kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_iq1s_test COMMAND prefill_mmq_iq1s_test)
  set_tests_properties(prefill_mmq_iq1s_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_executable(prefill_mmq_kq_test tests/models/qwen4exp/prefill/prefill_mmq_kq_test.cpp)
  target_link_libraries(prefill_mmq_kq_test PRIVATE model_qwen4exp_prefill mmq model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_kq_test COMMAND prefill_mmq_kq_test)
  set_tests_properties(prefill_mmq_kq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a token's dense prompt product at its full window width against the same rows in narrower and wider batches (#132)
  add_executable(prefill_width_test tests/cuda/prefill_width_test.cpp)
  target_link_libraries(prefill_width_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_width_test COMMAND prefill_width_test)
  set_tests_properties(prefill_width_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
endif()
if(BUILD_TESTING)
  # NVFP4 experts through MMQ (tile loader, per-16-scale dot, scale tail in SwiGLU) against CPU references, with a
  # microbench line
  add_executable(prefill_mmq_nvfp4_test tests/cuda/prefill_mmq_nvfp4_test.cpp)
  target_link_libraries(prefill_mmq_nvfp4_test PRIVATE mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_nvfp4_test COMMAND prefill_mmq_nvfp4_test --no-bench)
  set_tests_properties(prefill_mmq_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_mmq_mxfp4_test tests/cuda/prefill_mmq_mxfp4_test.cpp)
  target_link_libraries(prefill_mmq_mxfp4_test PRIVATE mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_mxfp4_test COMMAND prefill_mmq_mxfp4_test --no-bench)
  set_tests_properties(prefill_mmq_mxfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # every MMQ kernel a launch can pick (20 formats, each tile width, plain and fallback tiles, both launch shapes, both
  # ways to address the weights) against a double-precision reference
  add_executable(prefill_mmq_tiles_test tests/cuda/prefill_mmq_tiles_test.cpp)
  target_link_libraries(prefill_mmq_tiles_test PRIVATE mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_tiles_test COMMAND prefill_mmq_tiles_test)
  set_tests_properties(prefill_mmq_tiles_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
if(BUILD_TESTING)
  # NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer; with an experts.bin,
  # a real NVFP4 expert's blocks and scale tail
  add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
  target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
  basalt_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
  set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)
endif()
if(BASALT_MODEL_QWEN4EXP)
if(BUILD_TESTING)
  # the hc up product fused with the mix against cuBLAS + gr_mix_r (bitwise) and a double-precision reference
  add_executable(prefill_hc_up_mix_test tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp)
  target_link_libraries(prefill_hc_up_mix_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_hc_up_mix_test COMMAND prefill_hc_up_mix_test --no-bench)
  set_tests_properties(prefill_hc_up_mix_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the TMA dense W4A4 product against a double reference, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp4_dense_tma_test tests/kernels/fp4_dense_tma_test.cpp)
  target_link_libraries(fp4_dense_tma_test PRIVATE prefill_fp4 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME fp4_dense_tma_test COMMAND fp4_dense_tma_test)
  set_tests_properties(fp4_dense_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the NVFP4 expert batch on the TMA kernels at 2048 / 512 against CPU references, rows bitwise under another routing
  add_executable(moe_fp4_tma_test tests/kernels/moe_fp4_tma_test.cpp)
  target_link_libraries(moe_fp4_tma_test PRIVATE prefill_fp4 ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME moe_fp4_tma_test COMMAND moe_fp4_tma_test)
  set_tests_properties(moe_fp4_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the SwiGLU epilogue's branch-free SiLU quotient against the plain expression on every float (built as the product is)
  add_executable(silu_parity tests/kernels/silu_parity.cu)
  set_target_properties(silu_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(silu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(silu_parity PRIVATE ${_gpu_runtime_target})
  basalt_gpu_test(NAME silu_parity COMMAND silu_parity)
  set_tests_properties(silu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_fp4_test tests/models/qwen4exp/prefill/prefill_fp4_test.cpp)
  target_link_libraries(prefill_fp4_test PRIVATE prefill_fp4 mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_fp4_test COMMAND prefill_fp4_test --no-bench)
  set_tests_properties(prefill_fp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
endif()
if(BUILD_TESTING)
  add_executable(native_expert_parity
    tests/kernels/native_expert_parity.cpp
    tests/kernels/native_expert_parity_cpu.cpp
    tests/kernels/native_expert_parity_gpu_pair.cpp
    tests/kernels/native_expert_parity_mxfp4.cpp)
  target_include_directories(native_expert_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(native_expert_parity PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  if(BASALT_BUILD_BENCH)
    add_executable(native_expert_bench tests/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  endif()
  # IQ1_S and the limited-SwiGLU expert pairs at the DeepSeek geometry, GPU and CPU tiers against a double reference
  add_executable(iq1s_parity tests/kernels/iq1s_parity.cpp)
  target_include_directories(iq1s_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(iq1s_parity PRIVATE BASALT_IQ1S_GPU)
  target_link_libraries(iq1s_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(ds41_peer_parity tests/kernels/ds41_peer_parity.cpp)
  target_include_directories(ds41_peer_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_peer_parity PRIVATE model_qwen4exp_engine kernels kernels_cpu core ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_peer_parity COMMAND ds41_peer_parity)
  endif()
  basalt_gpu_test(NAME iq1s_parity COMMAND iq1s_parity)
  set_tests_properties(iq1s_parity PROPERTIES TIMEOUT 300)
  basalt_cpu_test(NAME iq1s_parity_cpu COMMAND iq1s_parity --cpu)
  # the EXL3 experts' CPU rows (scalar, AVX2) against the format's decoder in double
  add_executable(exl3_cpu_parity tests/kernels/exl3_cpu_parity.cpp)
  target_link_libraries(exl3_cpu_parity PRIVATE kernels_cpu)
  basalt_cpu_test(NAME exl3_cpu_parity COMMAND exl3_cpu_parity)
  # the STQ-Trellis (PAIR1) codec and experts: the shipped fixture tiles, every ISA bit for bit, a double reference
  add_executable(stq_pair1_parity tests/kernels/stq_pair1_parity.cpp)
  target_link_libraries(stq_pair1_parity PRIVATE kernels_cpu)
  basalt_cpu_test(NAME stq_pair1_parity COMMAND stq_pair1_parity)
  set_tests_properties(stq_pair1_parity PROPERTIES TIMEOUT 300)
  # the EXL3 experts' GPU decode and the prompt path's dequantizer against the same reference (--bench: timings)
  add_executable(exl3_gpu_parity tests/kernels/exl3_gpu_parity.cpp)
  target_include_directories(exl3_gpu_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_gpu_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_gpu_parity COMMAND exl3_gpu_parity)
  set_tests_properties(exl3_gpu_parity PROPERTIES TIMEOUT 300)
  if(BASALT_MODEL_QWEN4EXP)
  # DEC_MOE's kernels on real GGUF experts, bitwise vs the path they replace (--bench: timings)
  add_executable(dec_moe_parity
    tests/models/qwen4exp/kernels/dec_moe_parity.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_support.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_two_card.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_window.cpp)
  target_include_directories(dec_moe_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_parity PRIVATE model_qwen4exp_kernels artifact ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME dec_moe_parity_nvfp4 COMMAND dec_moe_parity --nvfp4)   # synthetic experts: no GGUF needed
  basalt_gpu_test(NAME dec_moe_parity_a3b COMMAND dec_moe_parity --a3b)   # the same at Qwen4-35B-A3B's widths, peer kernel included
  basalt_gpu_test(NAME dec_moe_parity_a3b_mxfp8 COMMAND dec_moe_parity --a3b-mxfp8)   # MXFP8 experts at Qwen4-35B-A3B's widths, peer kernel included
  basalt_gpu_test(NAME dec_moe_parity_kq COMMAND dec_moe_parity --kq)   # synthetic K-quant and i-quant experts at the real geometry
  basalt_gpu_test(NAME dec_moe_parity_a3b_kq COMMAND dec_moe_parity --a3b-kq)   # the K-quant pairs of the Unsloth Qwen4-35B-A3B files, CUDA0's tail
  # the peer window kernel's tensor-core experts (the f16 rows CUDA0 publishes) bitwise vs the main card's tile call
  add_executable(dec_moe_peer_tile_parity tests/models/qwen4exp/kernels/dec_moe_peer_tile_parity.cpp)
  target_include_directories(dec_moe_peer_tile_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_peer_tile_parity PRIVATE model_qwen4exp_kernels kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME dec_moe_peer_tile_parity COMMAND dec_moe_peer_tile_parity)
  set_tests_properties(dec_moe_peer_tile_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # native expert pairs on synthetic ggml-quantized weights at 2560/640: GPU and CPU experts against the float
  # reference, GPU dequantizers against to_float.
  foreach(_pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q6_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    basalt_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
    set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
  endforeach()
  # GLM-5.3-Flash's own expert geometry: IQ1_S gate/up and IQ3_XXS down at 4096x2048 with the SwiGLU clamp 10.
  # The tier sends a routed expert either to these device kernels or to the CPU pool's vec_dots, each over the
  # activation its own quantizer makes, so this pair's spread is how far the tier's choice can move a window.
  basalt_gpu_test(NAME native_expert_parity_glm5next COMMAND native_expert_parity --synthetic "iq1_s/iq3_xxs@4096:2048#c10")
  set_tests_properties(native_expert_parity_glm5next PROPERTIES TIMEOUT 300)
  foreach(_pair q6_K/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    basalt_cpu_test(NAME native_expert_parity_cpu_${_name} COMMAND native_expert_parity --cpu-synthetic ${_pair})
  endforeach()
  basalt_gpu_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
  # Gemma 4's GELU experts, NVFP4 and MXFP8 (the padded down), CPU tier and GPU against a double reference
  basalt_gpu_test(NAME native_expert_parity_gemma4 COMMAND native_expert_parity --gemma4)
  # the AVX-512 Q8_K activation quantizer bit for bit against ggml's reference
  basalt_cpu_test(NAME native_expert_parity_q8k_quant COMMAND native_expert_parity --q8k-quant)
  # MXFP4 down experts at the deepseek41 geometry: dequantizer, the AVX-2/AVX-512 dots and one native expert
  basalt_cpu_test(NAME native_expert_parity_mxfp4 COMMAND native_expert_parity --mxfp4)
  # the BF16 token embedding gathered and dequantized bit for bit
  basalt_gpu_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
  # the Q6_K token embedding dequantized against ggml's reference
  basalt_gpu_test(NAME native_expert_parity_q6k_embd COMMAND native_expert_parity --q6k-embd)
  # the Q8_0 token embedding with its hot rows in VRAM, bit for bit against the mapped-only gather and ggml's reference
  basalt_gpu_test(NAME native_expert_parity_q8_embd_hot COMMAND native_expert_parity --q8-embd-hot)
  # NVFP4 on the CPU tier: AVX2/AVX-512 dots vs plain C, the expert with its tail scales vs a double reference
  basalt_gpu_test(NAME native_expert_parity_nvfp4 COMMAND native_expert_parity --synthetic nvfp4/nvfp4 nvfp4/nvfp4)
  set_tests_properties(native_expert_parity_nvfp4 PROPERTIES TIMEOUT 120)
endif()
# real-weight checks: test programs, not part of a release
if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(ple_q5_parity tests/kernels/ple_q5_parity.cpp)
  target_link_libraries(ple_q5_parity PRIVATE model_qwen4exp_kernels kernels artifact ggml_quants ${_gpu_runtime_target})
  # a synthetic BF16 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent field-by-field decode (host, synthetic, no model)
  add_executable(ple_bf16_parity tests/kernels/ple_bf16_parity.cpp)
  target_include_directories(ple_bf16_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_bf16_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_embed_manifest(ple_bf16_parity)
  basalt_cpu_test(NAME ple_bf16_parity COMMAND ple_bf16_parity)
  # the gather pool under concurrent load: eight threads through gather_rows (ram/locked, n >= 1024) against the
  # single-row oracle, the capture-delay seam widening the cross-generation window (host, synthetic, no model).
  # The test compiles ngram.cpp itself with the seam macro set, the way basalt-dequant compiles dequant.cpp with
  # its own: the executable's objects satisfy the symbols, the library's copy is never pulled in, and the shipping
  # build carries no seam state and no per-wake branch.
  add_executable(ple_gather_pool_test tests/kernels/ple_gather_pool_test.cpp
    src/models/qwen4exp/kernels/ngram.cpp)
  target_compile_definitions(ple_gather_pool_test PRIVATE BASALT_PLE_CAPTURE_SEAM)
  target_include_directories(ple_gather_pool_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_gather_pool_test PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_embed_manifest(ple_gather_pool_test)
  basalt_cpu_test(NAME ple_gather_pool_test COMMAND ple_gather_pool_test)
  set_tests_properties(ple_gather_pool_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  # a synthetic Q5_1 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent decode of the logical codes on the d/m grid (host, synthetic)
  add_executable(ple_q5_1_parity tests/kernels/ple_q5_1_parity.cpp)
  target_include_directories(ple_q5_1_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_q5_1_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_cpu_test(NAME ple_q5_1_parity COMMAND ple_q5_1_parity)
  # the n-gram table's EXL3 rows (types 180 + K) against the format's decoder, through PleTable (host, synthetic)
  add_executable(exl3_ngram_parity tests/kernels/exl3_ngram_parity.cpp)
  target_include_directories(exl3_ngram_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_ngram_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_cpu_test(NAME exl3_ngram_parity COMMAND exl3_ngram_parity)
  endif()
  add_executable(q5_projection_parity tests/kernels/q5_projection_parity.cpp)
  target_include_directories(q5_projection_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(q5_projection_parity PRIVATE kernels artifact ggml_quants ${_gpu_runtime_target})
endif()

if(BUILD_TESTING)
  # Both programs test a Linux-only surface: the cgroup quota files and the Linux affinity backend's headers.
  # Neither exists on Windows, so neither is built or run there.
  if(NOT WIN32)
    add_executable(cpu_quota_test tests/kernels/cpu/cpu_quota_test.cpp)
    target_link_libraries(cpu_quota_test PRIVATE kernels_cpu)
    basalt_cpu_test(NAME cpu_quota_test COMMAND cpu_quota_test)
    add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE src/platform)
    target_link_libraries(pool_affinity_test PRIVATE kernels_cpu)
    basalt_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the full model; run it by hand)
  add_executable(dequant_bf16_test tests/kernels/dequant_bf16_test.cpp)
  target_link_libraries(dequant_bf16_test PRIVATE kernels artifact ${_gpu_runtime_target})

  # the CPU expert kernels on each instruction set side by side (timing; the parity checks are native_expert_parity)
  if(BASALT_BUILD_BENCH)
    add_executable(avx_bench tests/kernels/cpu/avx_bench.cpp)
    target_link_libraries(avx_bench PRIVATE kernels_cpu)
  endif()

  # needs the AVX-512 VNNI and VBMI instruction sets, which not every host has

  add_executable(nvfp4_cpu_rows_test tests/kernels/cpu/nvfp4_cpu_rows_test.cpp)
  target_link_libraries(nvfp4_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME nvfp4_cpu_rows_test COMMAND nvfp4_cpu_rows_test)
  set_tests_properties(nvfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  add_executable(mxfp4_cpu_rows_test tests/kernels/cpu/mxfp4_cpu_rows_test.cpp)
  target_link_libraries(mxfp4_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME mxfp4_cpu_rows_test COMMAND mxfp4_cpu_rows_test)
  set_tests_properties(mxfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # the MXFP8 CPU dot on each instruction set, bit for bit against the scalar row (the AVX-512 rows run where the host has them)
  add_executable(mxfp8_cpu_rows_test tests/kernels/cpu/mxfp8_cpu_rows_test.cpp)
  target_link_libraries(mxfp8_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME mxfp8_cpu_rows_test COMMAND mxfp8_cpu_rows_test)
  if(BASALT_ARM64)
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;neon")
  else()
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  endif()

  add_executable(kq_cpu_rows_test tests/kernels/cpu/kq_cpu_rows_test.cpp)
  target_link_libraries(kq_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME kq_cpu_rows_test COMMAND kq_cpu_rows_test)
  set_tests_properties(kq_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # Both tests run on a synthetic expert fixture by default; --file experts.bin (the pack's experts section) checks real blobs.

  # tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress tests/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE kernels_cpu)
  basalt_cpu_test(NAME pool_stress COMMAND pool_stress 20)
  # one pool driven by several threads at once (the layer split's shared CPU budget); a hang fails it
  add_executable(pool_shared_test tests/kernels/cpu/pool_shared_test.cpp)
  target_link_libraries(pool_shared_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME pool_shared_test COMMAND pool_shared_test)
  # the multi-token native path against a serial reference, bitwise, at several worker counts
  add_executable(pool_native_test tests/kernels/cpu/pool_native_test.cpp)
  target_link_libraries(pool_native_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME pool_native_test COMMAND pool_native_test)
  # Inkling 2's GSQ-RCO expert types (IQ gate/up over Q2_0 / IQ4_NL down, softcapped SwiGLU) on the pool against a double
  # reference of the dequantized blob, and batch independence
  add_executable(inkling2_native_expert_cpu_parity tests/models/inkling2/native_expert_cpu_parity.cpp)
  target_link_libraries(inkling2_native_expert_cpu_parity PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME inkling2_native_expert_cpu_parity COMMAND inkling2_native_expert_cpu_parity)
  set_tests_properties(inkling2_native_expert_cpu_parity PROPERTIES SKIP_RETURN_CODE 77)
  # the AVX2 i-quant rows: the madd build against the AVX-VNNI build (bitwise) and a double reference
  add_executable(iq_avx2_test
    tests/kernels/cpu/iq_avx2_test.cpp
    tests/kernels/cpu/iq_avx2_checks.cpp
    tests/kernels/cpu/iq_avx2_rows.cpp)
  target_link_libraries(iq_avx2_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME iq_avx2_test COMMAND iq_avx2_test)
  add_executable(iq1_avx2_test tests/kernels/cpu/iq1_avx2_test.cpp)
  target_link_libraries(iq1_avx2_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME iq1_avx2_test COMMAND iq1_avx2_test)
  set_tests_properties(iq1_avx2_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  # the AVX-512 i-quant rows: frozen output hashes, token-count independence and a double reference
  add_executable(iq_avx512_test tests/kernels/cpu/iq_avx512_test.cpp)
  target_link_libraries(iq_avx512_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME iq_avx512_test COMMAND iq_avx512_test)
  set_property(TEST iq_avx512_test APPEND PROPERTY LABELS avx512)

  # DirectFile has a Linux backend and a Windows backend, and this test covers those two; macOS is not a platform
  # the engine builds for.
  if((UNIX AND NOT APPLE) OR WIN32)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(direct_file_async_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
    basalt_embed_manifest(direct_file_async_test)
    basalt_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()
