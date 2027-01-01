# cmake/split_thor.cmake - split mode with the sm_110 Thor iGPU as the second card of an sm_120 build
# (-DSPLIT_THOR=ON). The targets a deepseek41 split stage runs on carry sm_110 cubins beside their sm_120 ones;
# the capability checks (cuda_cc_split_compiled) accept an sm_110 second card for split only. Peer cubins stay
# under PEER_THOR, and the main card is this build's sm_120.
if(NOT SPLIT_THOR)
  return()
endif()

if(NOT BASALT_CUDA_CC STREQUAL "120")
  message(FATAL_ERROR "SPLIT_THOR: the main card of a split-Thor build must be sm_120 (CMAKE_CUDA_ARCHITECTURES=120); this build is for ${BASALT_CUDA_CC}")
endif()

target_compile_definitions(core PRIVATE BASALT_SPLIT_THOR=1)
if(TARGET engine_session)
  target_compile_definitions(engine_session PRIVATE BASALT_SPLIT_THOR=1)
endif()

# Arch-a targets (the FP4 / block-scaled instructions already sit behind sm_120 guards): sm_110a cubins, matching the
# sm_110 main build (build-thor110 / bin-110).
# prefill_fp4 is left out: moe_fp4.cu is block-scaled NVFP4 MMA, which sm_110a rejects, and deepseek41 (STQ packs)
# never calls it (the sm_110 main build swaps the whole target for moe_fp4_sm110.cu stubs instead).
set(_split_thor_a deepseek41_attn deepseek41_kernels fp4_dense fp8_tma kernels_tile
    prefill_fp8 prefill_i8 prefill_mxfp8 prefill_q8 window_gemm)
# Plain targets: the same code as the shared libraries' sm_110 main build.
set(_split_thor_plain core deepseek41_vision kernels mmq model_deepseek41)

foreach(_t IN LISTS _split_thor_a)
  if(TARGET ${_t})
    target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_110a,code=[sm_110a]>")
  endif()
endforeach()
foreach(_t IN LISTS _split_thor_plain)
  if(TARGET ${_t})
    target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_110,code=[compute_110,sm_110]>")
  endif()
endforeach()
