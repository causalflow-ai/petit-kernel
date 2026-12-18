add_library(causalflow-petit-xpu-quantization STATIC
    decode.cc prefill.cc mxfp8.cc gemm.cc)
target_link_libraries(causalflow-petit-xpu-quantization PRIVATE petit_xpu_flags)
set_source_files_properties(mxfp8.cc PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

if (BUILD_TESTING)
  add_executable(test_fp4_gemm fp4_gemm_test.cc)
  target_link_libraries(test_fp4_gemm PRIVATE causalflow-petit-xpu-quantization
                        hal petit_xpu_flags GTest::gtest_main)
  add_test(NAME test_fp4_gemm COMMAND test_fp4_gemm)
endif()
