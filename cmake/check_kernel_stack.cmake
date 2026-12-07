execute_process(
  COMMAND "${CUOBJDUMP}" -res-usage "${BINARY}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE usage
  ERROR_VARIABLE diagnostic)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "cuobjdump failed for ${BINARY}: ${result} ${diagnostic}")
endif()

string(REGEX MATCHALL "STACK:[0-9]+" frames "${usage}")
if(NOT frames)
  message(FATAL_ERROR "No kernel stack sizes in ${BINARY}")
endif()
set(maximum 0)
foreach(frame IN LISTS frames)
  string(SUBSTRING "${frame}" 6 -1 bytes)
  if(bytes GREATER maximum)
    set(maximum ${bytes})
  endif()
endforeach()
if(maximum GREATER LIMIT)
  message(FATAL_ERROR "Largest kernel stack is ${maximum} bytes, above the ${LIMIT}-byte limit")
endif()
message(STATUS "Largest kernel stack is ${maximum} bytes (limit ${LIMIT})")
