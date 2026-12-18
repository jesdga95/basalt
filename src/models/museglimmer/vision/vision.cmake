# src/models/museglimmer/vision/vision.cmake - Muse Glimmer's image and video input: the preprocessing (CPU), the encoder on
# the card, and their tests. Included by museglimmer.cmake.
add_library(museglimmer_vision_prep STATIC src/models/museglimmer/vision/preprocess.cpp)
target_include_directories(museglimmer_vision_prep PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(museglimmer_vision_prep PUBLIC core warnings)
add_library(museglimmer_vision STATIC src/models/museglimmer/vision/encoder.cpp src/models/museglimmer/vision/kernels.cu)
target_include_directories(museglimmer_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(museglimmer_vision PUBLIC museglimmer_vision_prep vision_core prefill_mxfp8 cublas_library platform
  ${_gpu_runtime_target})
target_link_libraries(model_museglimmer PUBLIC museglimmer_vision)

if(BUILD_TESTING)
  add_executable(museglimmer_vision_test src/models/museglimmer/vision/vision_test.cpp)
  target_link_libraries(museglimmer_vision_test PRIVATE museglimmer_vision_prep)
  basalt_cpu_test(NAME museglimmer_vision_test COMMAND museglimmer_vision_test)
  add_executable(museglimmer_vision_parity src/models/museglimmer/vision/vision_parity.cpp)
  target_link_libraries(museglimmer_vision_parity PRIVATE model_museglimmer museglimmer_vision)
endif()
