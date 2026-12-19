// Derived from the Xe2 DPAS kernels. See lib/hal/xpu/LICENSE.
#include "detail.h"
#include "hal/xpu/dpas.h"

namespace causalflow::petit::xpu::quantization::fp4 {
namespace {
template <bool BF, int Rows, int Groups> class DecodeKernel;

template <bool BF, int Rows, int Groups>
void launch(sycl::queue &q, const uint16_t *a, const Words *w, const uint8_t *s,
            uint16_t *out, int m, int n, int k, const float *global_scale) {
    constexpr int R = Rows > 8 ? 8 : Rows;
    constexpr int Panels = Rows / R;
    constexpr int Threads = 16 * Groups;
    const int blocks = k / 32;
    const size_t tiles = size_t(n / 16) * ((m + Rows - 1) / Rows);
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> partials(Rows * Threads, h);
        h.parallel_for<DecodeKernel<BF, Rows, Groups>>(
            sycl::nd_range<1>(tiles * Threads, Threads),
            SmallGRF{[=](sycl::nd_item<1> item) {
                auto sg = item.get_sub_group();
                const int lane = sg.get_local_linear_id();
                const int group = sg.get_group_linear_id();
                const int tile = item.get_group_linear_id();
                const int first = (tile / (n / 16)) * Rows;
                const int col = (tile % (n / 16)) * 16 + lane;

                // The base is invariant across K. Materialize it outside the
                // loop so IGC cannot rematerialize a scalar mul+macl per block.
                unsigned base = (col - lane) * blocks;
#ifdef __SYCL_DEVICE_ONLY__
                asm("mov (M1,16) %0(0,0)<1> %1(0,0)<1;1,0>"
                    : "=rw"(base)
                    : "rw"(base));
#endif
                Vec<float, R> sum[Panels] = {};
                for (int block = group; block < blocks; block += Groups) {
                    const int idx = base + block * 16 + lane;
                    const Words raw = w[idx];
                    const auto av = load_a<Rows>(a, m, k, first, block, lane);
                    // BF16 activations can approach FLT_MAX. Give the unscaled
                    // 32-way dot eight exponent bits of headroom (32*6 < 256)
                    // whenever the compensating FP32 scale remains
                    // representable.
                    const uint32_t e = s[idx];
                    const uint32_t rebias = BF && e <= 246 ? 8u : 0u;
                    const float scale = e8m0(e + rebias);
                    const uint32_t biased_exp =
                        rebias ? 0x3b003b00u : 0x3f003f00u;

                    Pairs b[2];
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
#pragma unroll
                        for (int j = 0; j < 2; ++j)
                            unpack<BF>(b[t], j * 4, raw[t * 2 + j], biased_exp);
                    }

#pragma unroll
                    for (int p = 0; p < Panels; ++p) {
                        Vec<float, R> dot = {};
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            Vec<uint16_t, R> x;
#pragma unroll
                            for (int r = 0; r < R; ++r)
                                x[r] = av[t * Rows + p * R + r];
                            dot = dpas<BF, R>(dot, x, b[t]);
                        }
                        if constexpr (!BF)
                            dot *= 16384.0f;
                        sum[p] += dot * scale;
                    }
                }

#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    partials[(r * Groups + group) * 16 + lane] =
                        sum[r / R][r % R];
                sycl::group_barrier(item.get_group());
                for (int r = group; r < Rows && first + r < m; r += Groups) {
                    float value = 0;
#pragma unroll
                    for (int g = 0; g < Groups; ++g)
                        value += partials[(r * Groups + g) * 16 + lane];
                    using Output = std::conditional_t<BF, BF16, sycl::half>;
                    out[(first + r) * n + col] =
                        sycl::bit_cast<uint16_t>(Output(value * *global_scale));
                }
            }});
    });
}

template <bool BF>
void dispatch(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
              void *out, int m, int n, int k, const float *global_scale) {
    const auto *x = static_cast<const uint16_t *>(a);
    const auto *packed = reinterpret_cast<const Words *>(w);
    auto *y = static_cast<uint16_t *>(out);
    if (m == 1)
        launch<BF, 1, 16>(q, x, packed, s, y, m, n, k, global_scale);
    else if (m <= 4)
        launch<BF, 4, 16>(q, x, packed, s, y, m, n, k, global_scale);
    else if (m <= 8)
        launch<BF, 8, 16>(q, x, packed, s, y, m, n, k, global_scale);
    else
        launch<BF, 16, 16>(q, x, packed, s, y, m, n, k, global_scale);
}
} // namespace

void Decode(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
            void *out, int m, int n, int k, bool half,
            const float *global_scale) {
    if (!half)
        dispatch<true>(q, a, w, s, out, m, n, k, global_scale);
    else
        dispatch<false>(q, a, w, s, out, m, n, k, global_scale);
}
} // namespace causalflow::petit::xpu::quantization::fp4
