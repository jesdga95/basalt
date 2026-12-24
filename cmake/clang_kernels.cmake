# cmake/clang_kernels.cmake - Windows: the CPU kernel files compiled by clang-cl, everything else by MSVC.
#
# MSVC keeps the kernels' vector accumulators in memory between the steps of a row, and an MXFP4 expert then runs at 23 GB/s
# where GCC and Clang reach 60 on the same CPU. The objects share MSVC's ABI and runtime, so they link like its own. Products and
# sums contract as GCC does it by default: the rows are bitwise equal to ggml's dot products only when both do.

# One object of `source` with GNU-style `flags` and definitions; its path goes to `out`.
function(basalt_clang_object out source name flags definitions)
  set(_object ${CMAKE_BINARY_DIR}/clang/${name}.obj)
  file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/clang)
  if(source MATCHES "\\.c$")
    set(_language /clang:-std=gnu11)
  else()
    set(_language /std:c++20 /EHsc)
  endif()
  set(_defines ${definitions})
  list(TRANSFORM _defines PREPEND /D)
  add_custom_command(
    OUTPUT ${_object}
    COMMAND ${BASALT_CLANG_CL} /nologo /c /O2 /DNDEBUG /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS
            "/MT$<$<CONFIG:Debug>:d>" ${_language} /clang:-ffp-contract=fast ${flags} ${_defines}
            -I${CMAKE_SOURCE_DIR}/include -I${CMAKE_SOURCE_DIR}/src/kernels/cpu/ggml
            /clang:-MD /clang:-MF${_object}.d /clang:-MT${_object} /Fo${_object} ${CMAKE_SOURCE_DIR}/${source}
    DEPENDS ${CMAKE_SOURCE_DIR}/${source}
    DEPFILE ${_object}.d
    COMMENT "Building ${source} with clang-cl"
    COMMAND_EXPAND_LISTS VERBATIM)
  set(${out} ${_object} PARENT_SCOPE)
endfunction()

# The sources of `target` that carry instruction-set flags of their own move to clang-cl.
function(basalt_clang_kernels target)
  get_target_property(_sources ${target} SOURCES)
  foreach(_source IN LISTS _sources)
    if(_source MATCHES "^\\$")
      continue()
    endif()
    get_source_file_property(_flags ${_source} COMPILE_OPTIONS)
    if(NOT _flags)
      continue()
    endif()
    get_filename_component(_name ${_source} NAME_WE)
    basalt_clang_object(_object ${_source} ${_name} "${_flags}" "")
    set_source_files_properties(${_source} PROPERTIES HEADER_FILE_ONLY ON)
    target_sources(${target} PRIVATE ${_object})
  endforeach()
endfunction()
