#pragma once

#include "gemm.h"

namespace causalflow::petit::xpu::quantization::fp4 {
void Decode(sycl::queue &, const void *, const uint8_t *, const uint8_t *,
            void *, int, int, int, bool, const float *);
void Prefill(sycl::queue &, const void *, const uint8_t *, const uint8_t *,
             void *, int, int, int, bool, const float *);
} // namespace causalflow::petit::xpu::quantization::fp4
