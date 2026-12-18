add_subdirectory(gemm)

add_subdirectory(hal)
add_subdirectory(moe)
if (NOT WITH_XPU)
  add_subdirectory(tests)
endif()

if (WITH_PYTHON)
  add_subdirectory(pybind)
endif ()
