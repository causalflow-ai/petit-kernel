#include "detail.h"
#include "hal/xpu/dpas.h"
#include <memory>
#include <stdexcept>

namespace causalflow::petit::xpu::quantization {
namespace {
bool ValidShape(unsigned n, unsigned k) {
    return n && k && n % 16 == 0 && k % 32 == 0 &&
           uint64_t(n) * k / 32 <= INT32_MAX;
}

// One work item owns a single 32-weight group. Consecutive lanes cover
// successive output columns. The same permutation applies to E8M0 bytes.
enum class Format { MxFp4, MxFp8, Scale };
template <Format F> class Pack;

template <Format F>
void Repack(void *dst, const void *src, unsigned k, unsigned n, sycl::queue &q,
            const uint8_t *scales = nullptr, int *invalid = nullptr) {
    if (!dst || !src || !ValidShape(n, k))
        throw std::invalid_argument("invalid MX packing shape or buffer");
    const size_t blocks = k / 32;
    const size_t count = size_t(n) * blocks;
    const auto *input = static_cast<const uint8_t *>(src);
    auto *output = static_cast<uint8_t *>(dst);
    q.parallel_for<Pack<F>>(
        sycl::nd_range<1>(count, 16), SmallGRF{[=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_linear_id();
            const size_t panel = idx / 16;
            const size_t row = panel / blocks * 16 + idx % 16;
            const size_t source = row * blocks + panel % blocks;
            if constexpr (F == Format::Scale) {
                output[idx] = input[source];
            } else if constexpr (F == Format::MxFp4) {
                const auto *in = input + source * 16;
                auto *out = output + idx * 16;
            // In each word, move k0,k2,k4,k6 into the low halfword
            // and k1,k3,k5,k7 into the high halfword for DPAS.
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint8_t a = in[4 * i + 2 * j],
                                b = in[4 * i + 2 * j + 1];
                        out[4 * i + j] = (a & 15) | (b << 4);
                        out[4 * i + j + 2] = (a >> 4) | (b & 240);
                    }
                }
            } else {
                bool bad = scales[source] < 10 || scales[source] > 246;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    uint8_t u = input[source * 32 + i];
                    bad |= (u & 127) == 127;
                    output[idx * 32 + (i & ~3) + (i % 2) * 2 + (i % 4) / 2] = u;
                }
                if (bad) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(
                        *invalid)
                        .store(1);
                }
            }
        }});
}
} // namespace

namespace fp4 {
void RepackMxFp4ToPetitFp4Weights(unsigned *out, const unsigned *in, unsigned k,
                                  unsigned n, sycl::queue &q) {
    Repack<Format::MxFp4>(out, in, k, n, q);
}

void RepackMxFp4ToPetitFp4Scales(unsigned *out, const unsigned *in, unsigned k,
                                 unsigned n, sycl::queue &q) {
    Repack<Format::Scale>(out, in, k, n, q);
}

int GemmGetSolutions(const PetitSolutionHints &hints, unsigned m, unsigned n,
                     unsigned k, SolutionId *solutions, unsigned *count) {
    if (!count || !ValidShape(n, k) || !m || uint64_t(m) * n > INT32_MAX ||
        uint64_t(m) * k > INT32_MAX || k > INT32_MAX / 2)
        return kErrorProblemShape;
    if (hints.b_type != kDataTypeMxFp4e2m1 || hints.c_type != hints.a_type ||
        (hints.a_type != kDataTypeBf16 && hints.a_type != kDataTypeFp16))
        return kErrorKernelShape;
    if (solutions)
        *solutions = SolutionId{};
    *count = 1;
    return 0;
}

int GemmMxFp4Fp16Grid(unsigned *c, const unsigned *a, const unsigned *b,
                      const unsigned *s, const float *global_scale, unsigned m,
                      unsigned n, unsigned k, const PetitSolutionHints &hints,
                      unsigned long solution_id, sycl::queue &q) {
    unsigned count;
    int err = GemmGetSolutions(hints, m, n, k, nullptr, &count);
    if (err)
        return err;
    if (solution_id != ~0UL && solution_id != SolutionId{}.Repr())
        return kErrorKernelShape;
    if (!a || !b || !s || !global_scale || !c ||
        reinterpret_cast<uintptr_t>(a) % 64 ||
        reinterpret_cast<uintptr_t>(b) % 16)
        return kErrorProblemShape;
    auto launch = m <= 16 ? Decode : Prefill;
    launch(q, a, reinterpret_cast<const uint8_t *>(b),
           reinterpret_cast<const uint8_t *>(s), c, m, n, k,
           hints.a_type == kDataTypeFp16, global_scale);
    return 0;
}
} // namespace fp4

namespace fp8 {
void RepackMxFp8Weights(uint8_t *out, const uint8_t *in, const uint8_t *scales,
                        unsigned k, unsigned n, sycl::queue &q) {
    if (!scales)
        throw std::invalid_argument("missing E8M0 scales");
    // One validation readback at model load. No validation or host
    // synchronization occurs on the projection path.
    auto release = [&q](int *ptr) { sycl::free(ptr, q); };
    std::unique_ptr<int, decltype(release)> flag(sycl::malloc_shared<int>(1, q),
                                                 release);
    if (!flag)
        throw std::bad_alloc();
    *flag = 0;
    Repack<Format::MxFp8>(out, in, k, n, q, scales, flag.get());
    q.wait_and_throw();
    if (*flag)
        throw std::invalid_argument(
            "expected finite E4M3FN and E8M0 scales in [10,246]");
}
} // namespace fp8
} // namespace causalflow::petit::xpu::quantization
