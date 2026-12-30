set(VISION_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)
# host side: preprocessing, FFmpeg loaded at run time, projector file, CPU encoder
add_library(vision_core STATIC
  ${VISION_ROOT}/src/vision/preprocess.cpp
  ${VISION_ROOT}/src/vision/preprocess_avx2.cpp
  ${VISION_ROOT}/src/vision/ffmpeg_api.cpp
  ${VISION_ROOT}/src/vision/video.cpp
  ${VISION_ROOT}/src/vision/mrope_positions.cpp
  ${VISION_ROOT}/src/vision/mmproj.cpp
  ${VISION_ROOT}/src/vision/cpu_pool.cpp
  ${VISION_ROOT}/src/vision/encoder_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp)
target_include_directories(vision_core PUBLIC ${VISION_ROOT}/include PRIVATE ${VISION_ROOT}/src/vision)
if(BASALT_ARM64)
  # the NEON matrix product in place of the AVX2 and AVX-512 BF16 ones; preprocess uses its scalar path on Arm64
  basalt_drop_sources(vision_core "(gemm_cpu(_avx512)?|preprocess_avx2)\\.cpp$")
  target_sources(vision_core PRIVATE ${VISION_ROOT}/src/vision/gemm_cpu_neon.cpp)
endif()
if(NOT BASALT_ARM64)
  if(MSVC)
    # /arch: selects the baseline; the intrinsics used below are available to a function that uses them either way.
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    # the AVX2 bicubic resampler is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/preprocess_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    # the AVX-512 BF16 file is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    # Keep the AVX2 files below EVEX when a global -march=native enabled AVX-512.
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mno-avx512f")
    # the AVX2 bicubic resampler is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/preprocess_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mno-avx512f")
    # the AVX-512 BF16 file is only called after a run-time CPU check
    set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mfma")
  endif()
endif()
target_link_libraries(vision_core PUBLIC model_file platform Threads::Threads)
