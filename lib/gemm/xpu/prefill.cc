// Derived from the Xe2 DPAS kernels. See lib/hal/xpu/LICENSE.
#include "detail.h"
#include "hal/xpu/dpas.h"
#include <cstdint>
#include <cstdlib>

namespace causalflow::petit::xpu::quantization::fp4 {
namespace {
using coord = int __attribute__((ext_vector_type(2)));
using i16x8 = short __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
} // namespace

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" void
__builtin_IB_subgroup_block_read_prefetch_u16_m8k16v2(intptr_t, int, int, int,
                                                      coord, int);
#endif

namespace {
template <bool BF> inline float block_scale(unsigned scale) {
    // E8M0 0 is finite: 2^-127 becomes 2^-119 after compensation.
    // Code 255 retains its NaN semantics.
    if constexpr (BF)
        scale += (scale <= 246 ? 8 : 0);
    return sycl::bit_cast<float>(scale == 0     ? 0x00400000u
                                 : scale == 255 ? 0x7fc00000u
                                                : scale << 23);
}

// A is row-major, B is already VNNI packed. One 16x32 panel read yields
// two rows of DPAS tiles for each of the two K=16 steps.
template <bool BF> inline void mul(f32x8 &acc, i16x8 a, const Pairs &b) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (BF) {
        asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
            "dpas.bf.bf.8.8 (M1, 16) %0.0 %%null.0 %1.0 AV(0,0)\n}\n"
            : "=rw"(acc)
            : "rw"(b), "rw"(a));
    } else {
        asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
            "dpas.hf.hf.8.8 (M1, 16) %0.0 %%null.0 %1.0 AV(0,0)\n}\n"
            : "=rw"(acc)
            : "rw"(b), "rw"(a));
    }
#endif
}

template <bool BF> inline void mad(f32x8 &acc, i16x8 a, const Pairs &b) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (BF) {
        asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
            "dpas.bf.bf.8.8 (M1, 16) %0.0 %0.0 %1.0 AV(0,0)\n}\n"
            : "+rw"(acc)
            : "rw"(b), "rw"(a));
    } else {
        asm("{\n.decl AV v_type=G type=UD num_elts=64 alias=<%2,0>\n"
            "dpas.hf.hf.8.8 (M1, 16) %0.0 %0.0 %1.0 AV(0,0)\n}\n"
            : "+rw"(acc)
            : "rw"(b), "rw"(a));
    }
#endif
}

template <bool BF, int Rows>
inline void block_mad(const void *a, int m, int k, int t, int row,
                      const Pairs &b0, const Pairs &b1, float scale,
                      f32x8 (&acc)[Rows / 8]) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
    for (int i = 0; i < Rows / 16; ++i) {
        auto block = __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
            reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1,
            coord{t * 32, row + i * 16});
        f32x8 lo, hi;
        mul<BF>(lo, sycl::bit_cast<i16x8>(block.lo.lo), b0);
        mul<BF>(hi, sycl::bit_cast<i16x8>(block.lo.hi), b0);
        mad<BF>(lo, sycl::bit_cast<i16x8>(block.hi.lo), b1);
        mad<BF>(hi, sycl::bit_cast<i16x8>(block.hi.hi), b1);
        acc[2 * i] += lo * scale;
        acc[2 * i + 1] += hi * scale;
    }
#else
    std::abort();
#endif
}

inline void prefetch_a(const void *a, int m, int k, int t, int row) {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_subgroup_block_read_prefetch_u16_m8k16v2(
        reinterpret_cast<intptr_t>(a), 2 * k - 1, m - 1, 2 * k - 1,
        coord{t * 32, row}, 4);
#endif
}

template <class F> struct MatrixKernel {
    F body;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<2> it) const { body(it); }
};

template <bool BF, int Rows = 32>
void run(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
         void *out, int m, int n, int k, const float *global_scale) {
    using T = std::conditional_t<BF, BF16, sycl::half>;
    auto dst = static_cast<T *>(out);
    auto weights = reinterpret_cast<const Words *>(w);
    int nt = n / 16;
    int groups = k / 32;
    int mt = (m + Rows - 1) / Rows;
    // At 64 rows the old 32-column tile needed 128 GRFs just for the
    // output. Use one 16-column tile per subgroup and share cached A
    // across up to eight BF16 or sixteen FP16 subgroups. The split-K
    // scratch layout of the 32-row kernel allows only 64 local columns.
    constexpr bool fast_half = !BF && Rows == 64;
    int cols = fast_half && nt % 16 == 0   ? 16
               : Rows == 64 && nt % 8 == 0 ? 8
               : nt % 4 == 0               ? 4
               : nt % 2 == 0               ? 2
                                           : 1;
    // Give underfilled launches extra parallelism. Split only within the
    // workgroup, reducing in shared memory once after the entire K loop.
    int split = Rows == 64 ? 1 : m <= 32 ? 4 : m <= 64 ? 2 : 1;
    constexpr int hgt = Rows == 32 ? 4 : 1;
    int htiles = (mt * split + hgt - 1) / hgt;
    int wtiles = nt / cols;
    int mask = (htiles | wtiles) % 4 == 0   ? 3
               : (htiles | wtiles) % 2 == 0 ? 1
                                            : 0;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float> partial(split > 1 ? 4 * 64 * Rows : 1, h);
        auto kernel = [=](sycl::nd_item<2> it) {
            // Traverse in small square groups so adjacent WGs can reuse A and
            // B.
            int gy = it.get_group(0), gx = it.get_group(1);
            int by = (gy & ~mask) | (gx & mask);
            int bx = (gx & ~mask) | (gy & mask);
            int ly = it.get_local_id(0), lx = it.get_local_id(1);
            int row = (by * hgt + ly) / split * Rows;
            int col = bx * cols + lx / 16;
            int lane = lx % 16;
            int part = Rows == 32 ? ly % split : 0;
            // A subgroup reads the same B panel. Broadcast its base once so
            // IGC can hoist the index multiply out of the K loop.
            int base = sycl::group_broadcast(it.get_sub_group(),
                                             col * groups * 16, 0) +
                       lane;
            f32x8 acc[Rows / 8] = {};
            for (int t = part; t < groups; t += (Rows == 32 ? split : 1)) {
                Words word = weights[base + t * 16];
                unsigned e = s[base + t * 16];
                // Eight subgroups cover all 64 rows. A second set of eight
                // reuses those panels. Limit FP16 lookahead to one K block.
                const int slice = fast_half ? (lx / 16) % 8 : lx / 16;
                prefetch_a(a, m, k, t + (fast_half ? 1 : 2) * split,
                           row + slice * 8);
                const uint32_t bias = e <= 246 ? 0x3b003b00u : 0x3f003f00u;
                Pairs b[2];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    unpack<BF>(b[i / 2], (i % 2) * 4, word[i], bias);
                float scale = block_scale<BF>(e);
                block_mad<BF, Rows>(a, m, k, t, row, b[0], b[1], scale, acc);
            }
            if (Rows == 32 && split > 1) {
                if (part > 0) {
#pragma unroll
                    for (int i = 0; i < Rows; ++i)
                        partial[(ly * Rows + i) * 64 + lx] = acc[i / 8][i % 8];
                }
                sycl::group_barrier(it.get_group());
                if (part != 0)
                    return;
                for (int p = 1; p < split; ++p) {
#pragma unroll
                    for (int i = 0; i < Rows; ++i)
                        acc[i / 8][i % 8] +=
                            partial[((ly + p) * Rows + i) * 64 + lx];
                }
            }
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                if (row + i < m)
                    dst[(row + i) * n + col * 16 + lane] =
                        T(acc[i / 8][i % 8] * (BF ? 1.0f : 16384.0f) *
                          *global_scale);
            }
        };
        sycl::nd_range<2> range({size_t(htiles * hgt), size_t(n)},
                                {size_t(hgt), size_t(cols * 16)});
        h.parallel_for(range, MatrixKernel<decltype(kernel)>{kernel});
    });
}
} // namespace

void Prefill(sycl::queue &q, const void *a, const uint8_t *w, const uint8_t *s,
             void *out, int m, int n, int k, bool half,
             const float *global_scale) {
    if (m >= 128) {
        if (!half)
            run<true, 64>(q, a, w, s, out, m, n, k, global_scale);
        else
            run<false, 64>(q, a, w, s, out, m, n, k, global_scale);
    } else {
        if (!half)
            run<true, 32>(q, a, w, s, out, m, n, k, global_scale);
        else
            run<false, 32>(q, a, w, s, out, m, n, k, global_scale);
    }
}
} // namespace causalflow::petit::xpu::quantization::fp4
