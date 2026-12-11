get_property(_basalt_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _basalt_is_multi_config
   AND NOT DEFINED CMAKE_BUILD_TYPE
   AND "$ENV{CMAKE_BUILD_TYPE}" STREQUAL "")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build.")
endif()
unset(_basalt_is_multi_config)
