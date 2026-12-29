# Muse-Glimmer 1.5 TP2 (2 x sm_75) engine: runs the .basalt pack's NVFP4 planes tensor-parallel over two cards.
# Independent of the Qwen4 TP2 target; it shares only the TP2 grammar library and the bin/ shipping.
if(NOT BASALT_TP2)
  message(FATAL_ERROR "BASALT_MUSEGLIMMER_TP2 needs BASALT_TP2 (the tp2_grammar library)")
endif()

find_package(Threads REQUIRED)
set(_museglimmer_src ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(basalt-tp2-museglimmer
  ${_museglimmer_src}/gguf.cpp ${_museglimmer_src}/pack.cpp ${_museglimmer_src}/kernels.cu
  ${_museglimmer_src}/model.cpp ${_museglimmer_src}/drafter.cpp ${_museglimmer_src}/main.cpp
  ${_museglimmer_src}/i8_gemm.cu ${_museglimmer_src}/fa_sm75_prompt.cu)
target_include_directories(basalt-tp2-museglimmer PRIVATE ${_museglimmer_src}
                           ${_museglimmer_src}/fa_sm75/cutlass ${_museglimmer_src}/fa_sm75/src
                           ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
set_source_files_properties(${_museglimmer_src}/fa_sm75_prompt.cu PROPERTIES COMPILE_OPTIONS "-use_fast_math;--expt-relaxed-constexpr")
set_source_files_properties(${_museglimmer_src}/model.cpp ${_museglimmer_src}/drafter.cpp PROPERTIES LANGUAGE CUDA)
set_source_files_properties(${_museglimmer_src}/model.cpp ${_museglimmer_src}/drafter.cpp PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
set_target_properties(basalt-tp2-museglimmer PROPERTIES CUDA_ARCHITECTURES "75-real" CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_options(basalt-tp2-museglimmer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
target_link_libraries(basalt-tp2-museglimmer PRIVATE CUDA::cublas CUDA::cudart Threads::Threads tp2_grammar)
basalt_ship_to_bin(basalt-tp2-museglimmer)
# Muse-Glimmer 1.5 sm_75 vision sidecar: reads the pack's vision/mmproj section (or a clip mmproj GGUF) directly.
add_executable(basalt-vision-tp2-museglimmer ${_museglimmer_src}/vision_main.cu
  ${_museglimmer_src}/gguf.cpp ${_museglimmer_src}/pack.cpp)
target_include_directories(basalt-vision-tp2-museglimmer PRIVATE ${_museglimmer_src}
                           ${CMAKE_SOURCE_DIR}/src/vision ${CMAKE_SOURCE_DIR}/include)
set_target_properties(basalt-vision-tp2-museglimmer PROPERTIES CUDA_ARCHITECTURES "75-real" CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_options(basalt-vision-tp2-museglimmer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
target_link_libraries(basalt-vision-tp2-museglimmer PRIVATE CUDA::cublas CUDA::cudart Threads::Threads)
basalt_ship_to_bin(basalt-vision-tp2-museglimmer)

# Synthetic checks of the NVFP4 paths (no model, no pack): build and run on any visible card.
add_executable(nvf4-selftest ${_museglimmer_src}/test_nvf4.cpp ${_museglimmer_src}/kernels.cu)
target_include_directories(nvf4-selftest PRIVATE ${_museglimmer_src}
                           ${CMAKE_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
set_source_files_properties(${_museglimmer_src}/test_nvf4.cpp PROPERTIES LANGUAGE CUDA)
set_target_properties(nvf4-selftest PROPERTIES CUDA_ARCHITECTURES "75-real" CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_options(nvf4-selftest PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
target_link_libraries(nvf4-selftest PRIVATE CUDA::cudart Threads::Threads)
