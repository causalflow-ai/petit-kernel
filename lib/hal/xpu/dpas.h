// Derived from the Xe2 DPAS kernels. See lib/hal/xpu/LICENSE.
#pragma once
#include <cstdint>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/annotated_ptr/annotated_ptr.hpp>
#include <sycl/sycl.hpp>

// One workgroup owns [Rows,16] outputs. Its SIMD16 subgroups stripe the
// K-blocks and finish the reduction in SLM, never writing global partials.
namespace causalflow::petit::xpu {
using BF16 = sycl::ext::oneapi::bfloat16;
template <typename T, int N> using Vec = T __attribute__((ext_vector_type(N)));
using Words = Vec<uint32_t, 4>;
using Pairs = Vec<uint32_t, 8>;

// Stream each single-use weight panel through L1 without filling L2.
// Keep the pointer annotation on the indexed load so IGC emits .st.uc.
template <class T> inline auto stream_weights(const T *ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    using namespace sycl::ext::intel::experimental;
    return sycl::ext::oneapi::experimental::annotated_ptr(
        ptr, read_hint<cache_control<cache_mode::streaming, cache_level::L1>,
                       cache_control<cache_mode::uncached, cache_level::L2>>);
#else
    return ptr;
#endif
}

// A 2D block read delivers two 16-column matrices in DPAS A order.
// Hardware fills edge rows outside the supplied height with zeros.
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" Vec<uint16_t, 8>
__builtin_IB_subgroup_block_read_flat_u16_m4k16v2(intptr_t, int, int, int,
                                                  Vec<int, 2>);
SYCL_EXTERNAL extern "C" Vec<uint16_t, 16>
__builtin_IB_subgroup_block_read_flat_u16_m8k16v2(intptr_t, int, int, int,
                                                  Vec<int, 2>);
SYCL_EXTERNAL extern "C" Vec<uint16_t, 32>
__builtin_IB_subgroup_block_read_flat_u16_m16k16v2(intptr_t, int, int, int,
                                                   Vec<int, 2>);
#endif

template <int Rows>
inline Vec<uint16_t, 2 * Rows> load_a(const uint16_t *a, int m, int k,
                                      int first, int block, int lane) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto base = reinterpret_cast<intptr_t>(a);
    const int pitch = k * 2 - 1;
    const Vec<int, 2> coord{block * 32, first};
    if constexpr (Rows == 4)
        return __builtin_IB_subgroup_block_read_flat_u16_m4k16v2(
            base, pitch, m - 1, pitch, coord);
    else if constexpr (Rows == 8)
        return __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
            base, pitch, m - 1, pitch, coord);
    else if constexpr (Rows == 16)
        return __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(
            base, pitch, m - 1, pitch, coord);
    else
        return {a[block * 32 + lane], a[block * 32 + lane + 16]};
#else
    return {};
#endif
}

// The offline permutation places consecutive k values in matching
// nibbles of a word's two halves. BF16 uses either 0x3b00 or 0x3f00
// in each half. Magnitude 1 (0.5) lands exactly on this bias. Keep
// the low three bits for 2..7, suppress the bias entirely for either
// signed zero. All packed adds are carry-free across their fields.
template <bool BF>
inline void unpack(Pairs &b, int start, uint32_t word, uint32_t bias) {
    // FP16 DPAS on Xe2 accepts the unmodified E2M1 exponent/fraction at
    // 2^-14 scale, including 0.5 * 2^-14. Undo this after the 32-way dot.
    if constexpr (!BF) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = word >> (4 * i);
            b[start + i] = ((v & 0x00070007u) << 9) |
                           ((word << (12 - 4 * i)) & 0x80008000u);
        }
        return;
    }
    const uint32_t x = word & 0x77777777u;
    [[maybe_unused]] const uint32_t nz = x + 0x77777777u;
    const uint32_t mag = x & (0x66666666u | (x >> 1) | (x >> 2));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int offset = 4 * i;
        const uint32_t sign = (word << (12 - offset)) & 0x80008000u;
        const uint32_t bits = ((mag >> offset) & 0x00070007u) << 6;
        // Shift the nonzero test (x + 7 sets nibble bit 3 iff x != 0)
        // into each signed halfword's MSB. A single packed ASR broadcasts
        // both bits, avoiding SIMD16 mul acc0 + macl and cross-lane borrows.
        uint32_t mask = 0;
#ifdef __SYCL_DEVICE_ONLY__
        asm("{\n"
            ".decl flags v_type=G type=W num_elts=32 alias=<%1,0>\n"
            ".decl ms v_type=G type=W num_elts=32 alias=<%0,0>\n"
            "asr (M1_NM,32) ms(0,0)<1> flags(0,0)<1;1,0> 15:w\n"
            "}\n"
            : "=rw"(mask)
            : "rw"(nz << (12 - offset)));
#endif
        b[start + i] = sign | ((mask & bias) + bits);
    }
}

inline float e8m0(uint32_t exponent) {
    // E8M0 uses exponent 0 for 2^-127, and 0xff for NaN.
    const uint32_t extra =
        (exponent == 0 || exponent == 255) ? 0x00400000u : 0u;
    return sycl::bit_cast<float>((exponent << 23) | extra);
}

// A is row-major across lanes. B contains the eight VNNI pairs for
// this lane's column. vISA requires 32-bit operand aliases for DPAS.
template <bool BF, int R>
inline Vec<float, R> dpas(Vec<float, R> c, Vec<uint16_t, R> a, Pairs b) {
#ifdef __SYCL_DEVICE_ONLY__
#define DECODE_DPAS(type)                                                      \
    asm("{\n"                                                                  \
        ".decl wa v_type=G type=UD num_elts=%4 alias=<%1,0>\n"                 \
        "dpas." type "." type ".8.%3 (M1, 16) %0.0 %0.0 %2.0 wa(0,0)\n"        \
        "}\n"                                                                  \
        : "+rw"(c)                                                             \
        : "rw"(a), "rw"(b), "P"(R), "P"(R * 8))
    if constexpr (BF) {
        DECODE_DPAS("bf");
    } else {
        DECODE_DPAS("hf");
    }
#undef DECODE_DPAS
#endif
    return c;
}

// At 128 GRFs Xe2 admits twice as many resident threads as at 256.
template <class F> struct SmallGRF {
    F body;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> item) const { body(item); }
};

} // namespace causalflow::petit::xpu
