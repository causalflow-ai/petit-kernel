// Derived from the Xe2 DPAS kernels. See lib/hal/xpu/LICENSE.
#include "detail.h"
#include "hal/xpu/dpas.h"
#include <stdexcept>

namespace causalflow::petit::xpu::quantization::fp8 {
namespace {
// Each little-endian dword stores k0,k2,k1,k3, so the two bytes in the
// low (or high) position of its two halfwords form a DPAS VNNI pair.
// Placing the four exponent bits and three fraction bits directly into
// binary16 yields E4M3FN * 2^-8, including both zeros and subnormals.
// Xe2 preserves the half subnormals on conversion to float. One exact
// power of two compensates for both that bias and the group scale.
inline uint32_t scale_pair(uint32_t pair, float factor) {
    const auto fp = sycl::bit_cast<Vec<_Float16, 2>>(pair);
    const uint32_t lo = sycl::bit_cast<uint32_t>(float(fp[0]) * factor);
    const uint32_t hi = sycl::bit_cast<uint32_t>(float(fp[1]) * factor);
    return (lo >> 16) | (hi & 0xffff0000u);
}

// For the validated E8M0 range 10..246 the FP32 exponent is 18..254.
// Every nonzero result is normal and exactly representable as BF16.
inline Pairs expand(const Words raw, uint32_t scale) {
    const float factor = sycl::bit_cast<float>((scale + 8) << 23);
    Pairs packed;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo =
            ((raw[i] & 0x007f007fu) << 7) | ((raw[i] & 0x00800080u) << 8);
        const uint32_t hi =
            ((raw[i] & 0x7f007f00u) >> 1) | (raw[i] & 0x80008000u);
        packed[2 * i] = scale_pair(lo, factor);
        packed[2 * i + 1] = scale_pair(hi, factor);
    }
    return packed;
}

template <int Rows, int Groups> class Mxfp8Projection;

template <int Rows, int Groups>
void project(sycl::queue &q, const uint16_t *x, const Pairs *w,
             const uint8_t *scales, uint16_t *out, int m, int n, int k) {
    constexpr int R = Rows > 8 ? 8 : Rows;
    constexpr int panels = Rows / R;
    constexpr int threads = 16 * Groups;
    const int blocks = k / 32;
    const size_t jobs = size_t(n / 16) * ((m + Rows - 1) / Rows);
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float> partial(Groups > 1 ? Rows * threads : 1, h);
        h.parallel_for<Mxfp8Projection<Rows, Groups>>(
            sycl::nd_range<1>(jobs * threads, threads),
            SmallGRF{[=](sycl::nd_item<1> item) {
                const auto sg = item.get_sub_group();
                const int lane = sg.get_local_linear_id();
                const int part = sg.get_group_linear_id();
                const int tile = item.get_group_linear_id();
                const int first = tile / (n / 16) * Rows;
                const int col = tile % (n / 16) * 16 + lane;
                Vec<float, R> sum[panels] = {};
                for (int block = part; block < blocks; block += Groups) {
                    const int idx = (col - lane) * blocks + block * 16 + lane;
                    const Pairs raw = w[idx];
                    const uint32_t scale = scales[idx];
                    const Pairs lo = expand(raw.lo, scale);
                    const Pairs hi = expand(raw.hi, scale);
                    // Reuse both expanded K halves across two 16-row A loads
                    // during prefill. The DPAS order within each row is
                    // unchanged.
                    constexpr int panel = Rows <= 16 ? Rows : 16;
#pragma unroll
                    for (int r = 0; r < Rows; r += panel) {
                        const auto a =
                            load_a<panel>(x, m, k, first + r, block, lane);
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
#pragma unroll
                            for (int p = 0; p < panel; p += R) {
                                Vec<uint16_t, R> v;
#pragma unroll
                                for (int i = 0; i < R; ++i)
                                    v[i] = a[t * panel + p + i];
                                auto &acc = sum[(r + p) / R];
                                acc = dpas<true, R>(acc, v, t ? hi : lo);
                            }
                        }
                    }
                }
                if constexpr (Groups == 1) {
#pragma unroll
                    for (int r = 0; r < Rows; ++r)
                        if (first + r < m)
                            out[(first + r) * n + col] =
                                sycl::bit_cast<uint16_t>(
                                    BF16(sum[r / R][r % R]));
                } else {
#pragma unroll
                    for (int r = 0; r < Rows; ++r)
                        partial[r * threads + part * 16 + lane] =
                            sum[r / R][r % R];
                    sycl::group_barrier(item.get_group());
                    for (int r = part; r < Rows && first + r < m; r += Groups) {
                        float value = 0;
#pragma unroll
                        for (int g = 0; g < Groups; ++g)
                            value += partial[r * threads + g * 16 + lane];
                        out[(first + r) * n + col] =
                            sycl::bit_cast<uint16_t>(BF16(value));
                    }
                }
            }});
    });
}
} // namespace

void GemmMxFp8Bf16Grid(sycl::queue &q, const uint16_t *x, const uint8_t *w,
                       const uint8_t *scales, uint16_t *out, int m, int n,
                       int k) {
    if (!x || !w || !scales || !out || m <= 0 || n <= 0 || k <= 0 || n % 16 ||
        k % 32 || int64_t(m) * n > INT32_MAX || int64_t(m) * k > INT32_MAX ||
        int64_t(n) * k > INT32_MAX || reinterpret_cast<uintptr_t>(x) % 64 ||
        reinterpret_cast<uintptr_t>(w) % 32)
        throw std::invalid_argument("invalid MXFP8 input, shape or alignment");
    const auto *weights = reinterpret_cast<const Pairs *>(w);
    // Use a fixed split-K reduction for short inputs and reuse B for prefill.
    if (m == 1)
        project<1, 16>(q, x, weights, scales, out, m, n, k);
    else if (m <= 4)
        project<4, 16>(q, x, weights, scales, out, m, n, k);
    else if (m <= 8)
        project<8, 16>(q, x, weights, scales, out, m, n, k);
    else if (m <= 16)
        project<16, 16>(q, x, weights, scales, out, m, n, k);
    else
        project<32, 1>(q, x, weights, scales, out, m, n, k);
}
} // namespace causalflow::petit::xpu::quantization::fp8
