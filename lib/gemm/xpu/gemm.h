// XPU follows the Petit MXFP4 grid API. All pointers reference USM on the
// queue's device. Pass the same in-order queue for packing and consumption.
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace causalflow::petit::xpu::quantization {
enum DataType {
    kDataTypeFp16 = 4,
    kDataTypeBf16 = 5,
    kDataTypeMxFp4e2m1 = 7,
};

struct PetitSolutionHints {
    DataType a_type = kDataTypeBf16;
    DataType b_type = kDataTypeMxFp4e2m1;
    DataType c_type = kDataTypeBf16;
    bool require_high_precision = false;
};

struct SolutionId {
    // One adaptive Xe2 schedule. Pass -1 to select automatically.
    constexpr unsigned long Repr() const { return 0; }
};
constexpr int kErrorProblemShape = 1;
constexpr int kErrorKernelShape = 2;

namespace fp4 {
// Standard low-nibble-first input [N,K/8] int32 and [N,K/32] E8M0 bytes.
// Outputs retain Petit's public [N/16,2K] and [N/32,K] shapes. Packed
// bytes are backend-specific. The hardware tile spans 16 output columns.
void RepackMxFp4ToPetitFp4Weights(unsigned *output, const unsigned *input,
                                  unsigned k, unsigned n, sycl::queue &stream);
void RepackMxFp4ToPetitFp4Scales(unsigned *output, const unsigned *input,
                                 unsigned k, unsigned n, sycl::queue &stream);
int GemmGetSolutions(const PetitSolutionHints &hints, unsigned m, unsigned n,
                     unsigned k, SolutionId *solutions, unsigned *count);
int GemmMxFp4Fp16Grid(unsigned *c, const unsigned *a, const unsigned *b,
                      const unsigned *scales, const float *global_scale,
                      unsigned m, unsigned n, unsigned k,
                      const PetitSolutionHints &hints,
                      unsigned long solution_id, sycl::queue &stream);
} // namespace fp4

namespace fp8 {
// E4M3FN [N,K] and E8M0 [N,K/32]. Scales use the same packing as MXFP4.
// Offline validation rejects NaN and scales outside [10,246].
void RepackMxFp8Weights(uint8_t *output, const uint8_t *input,
                        const uint8_t *scales, unsigned k, unsigned n,
                        sycl::queue &stream);
void GemmMxFp8Bf16Grid(sycl::queue &stream, const uint16_t *a, const uint8_t *b,
                       const uint8_t *scales, uint16_t *c, int m, int n, int k);
} // namespace fp8
} // namespace causalflow::petit::xpu::quantization
