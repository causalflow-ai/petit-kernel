if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  message(FATAL_ERROR "WITH_XPU requires the Intel oneAPI SYCL compiler (CXX=icpx)")
endif()
set(PETIT_XPU_ARCH bmg_g31 CACHE STRING "Intel GPU target for SYCL AOT")
option(BUILD_TESTING "Build XPU unit tests" OFF)
if (BUILD_TESTING)
  find_package(GTest CONFIG REQUIRED)
endif()

# Device sources are compiled with SYCL. Keep torch headers out of the
# device pass and propagate the AOT options to the final link only.
add_library(petit_xpu_flags INTERFACE)
target_compile_options(petit_xpu_flags INTERFACE -fsycl -fsycl-targets=spir64_gen -Wno-psabi)
target_link_options(petit_xpu_flags INTERFACE -fsycl -fsycl-targets=spir64_gen
                    "SHELL:-Xs \"-device ${PETIT_XPU_ARCH}\"")
