if (WITH_ROCM)
  add_subdirectory(rocm)
endif ()

if (WITH_XPU)
  add_subdirectory(xpu)
endif()
