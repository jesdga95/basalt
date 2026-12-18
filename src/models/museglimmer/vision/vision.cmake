# src/models/museglimmer/vision/vision.cmake - Muse Glimmer's image and video input: the preprocessing (CPU), the encoder on
# the card, and their tests. Included by museglimmer.cmake.
add_library(museglimmer_vision_prep STATIC src/models/museglimmer/vision/preprocess.cpp)
target_include_directories(museglimmer_vision_prep PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(museglimmer_vision_prep PUBLIC core warnings)

if(BUILD_TESTING)
  add_executable(museglimmer_vision_test src/models/museglimmer/vision/vision_test.cpp)
  target_link_libraries(museglimmer_vision_test PRIVATE museglimmer_vision_prep)
  basalt_cpu_test(NAME museglimmer_vision_test COMMAND museglimmer_vision_test)
endif()
