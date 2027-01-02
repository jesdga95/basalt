# A CUDA context has one stack limit. Measure all kernel archives reachable from the engine, including
# private dependencies of static libraries, after every model and prefill target has been defined.
if(BUILD_TESTING)
  add_executable(kernel_stack_test tests/program/kernel_stack_test.cpp)
  target_include_directories(kernel_stack_test PRIVATE src)
  target_link_libraries(kernel_stack_test PRIVATE warnings)
  basalt_cpu_test(NAME kernel_stack_test COMMAND kernel_stack_test)
endif()

find_program(_stack_cuobjdump NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH NO_CACHE)
if(NOT _stack_cuobjdump)
  return()
endif()

function(basalt_measure_kernel_stack)
  set(pending basalt)
  set(visited)
  set(inputs)
  while(pending)
    list(POP_FRONT pending target)
    string(REGEX REPLACE "^[$]<LINK_ONLY:([^>]+)>$" "\\1" target "${target}")
    if(NOT TARGET "${target}" OR target IN_LIST visited)
      continue()
    endif()
    list(APPEND visited "${target}")
    get_target_property(kind ${target} TYPE)
    if(kind STREQUAL "STATIC_LIBRARY")
      get_target_property(sources ${target} SOURCES)
      if(sources MATCHES "[.]cu(;|$)")
        list(APPEND inputs "$<TARGET_FILE:${target}>")
      endif()
    endif()
    foreach(property LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
      get_target_property(links ${target} ${property})
      if(links)
        list(APPEND pending ${links})
      endif()
    endforeach()
  endwhile()

  set(dir "${CMAKE_CURRENT_BINARY_DIR}/generated/kernel_stack/$<CONFIG>")
  set(header "${dir}/measured_stack.hpp")
  set(script "${CMAKE_CURRENT_LIST_DIR}/check_kernel_stack.cmake")
  add_custom_command(OUTPUT "${header}"
    COMMAND "${CMAKE_COMMAND}" "-DCUOBJDUMP=${_stack_cuobjdump}"
      "-DINPUTS=${inputs}" "-DOUTPUT=${header}" -P "${script}"
    DEPENDS ${inputs} "${script}" "${_stack_cuobjdump}"
    COMMENT "Measuring engine kernel stack sizes" VERBATIM)
  # Only this translation unit waits for the kernel archives.
  if(POLICY CMP0154)
    cmake_policy(SET CMP0154 NEW)
  endif()
  add_library(kernel_stack STATIC src/program/cli/kernel_stack.cpp)
  target_sources(kernel_stack PRIVATE FILE_SET measured TYPE HEADERS BASE_DIRS "${dir}" FILES "${header}")
  target_link_libraries(kernel_stack PRIVATE warnings)
  target_link_libraries(basalt PRIVATE kernel_stack)
  target_compile_definitions(kernel_stack PUBLIC BASALT_HAS_KERNEL_STACK)
  if(BUILD_TESTING)
    basalt_cpu_test(NAME kernel_stack_binary COMMAND ${CMAKE_COMMAND}
      "-DCUOBJDUMP=${_stack_cuobjdump}" "-DBINARY=$<TARGET_FILE:basalt>"
      "-DHEADER=${header}" -P "${script}")
  endif()
endfunction()

basalt_measure_kernel_stack()
