add_library(causalflow-petit-xpu-moe STATIC fused_moe.cc)
target_link_libraries(causalflow-petit-xpu-moe PRIVATE petit_xpu_flags)

if (BUILD_TESTING)
  add_executable(test_fused_moe_mxfp4 fused_moe_mxfp4_test.cc)
  target_link_libraries(test_fused_moe_mxfp4 PRIVATE causalflow-petit-xpu-moe
                        causalflow-petit-xpu-quantization petit_xpu_flags GTest::gtest_main)
  add_test(NAME test_fused_moe_mxfp4 COMMAND test_fused_moe_mxfp4)
endif()
