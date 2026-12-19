add_library(hal_xpu STATIC platform_xpu.cc)
target_link_libraries(hal_xpu PRIVATE absl::status petit_xpu_flags)
