#include "gemm/xpu/gemm.h"
#include "moe/xpu/fused_moe.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <memory>

namespace causalflow::petit::xpu::moe {
namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;
using namespace quantization::fp4;

template <typename T> auto Shared(sycl::queue &q, size_t count) {
    auto release = [&q](T *p) { sycl::free(p, q); };
    auto *ptr = sycl::aligned_alloc_shared<T>(64, count, q);
    if (!ptr)
        throw std::bad_alloc();
    std::fill_n(ptr, count, T{});
    return std::unique_ptr<T[], decltype(release)>(ptr, release);
}

TEST(FusedMoEMxFp4, PaddedRoutesAndIdentityProjections) {
    // Match Petit's native single-expert check. Separate low/high nibbles
    // encode +1 on the gate and down diagonals and -1 on the up diagonal.
    constexpr unsigned dim = 256, tokens = 17;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    auto act = Shared<Bf16>(q, tokens * dim);
    auto out = Shared<Bf16>(q, tokens * dim);
    auto ids = Shared<unsigned>(q, 32);
    auto weights = Shared<unsigned>(q, 32);
    auto experts = Shared<unsigned>(q, 1);
    auto valid = Shared<unsigned>(q, 2);
    valid[0] = 32;
    valid[1] = tokens;
    for (unsigned i = 0; i < 32; ++i) {
        ids[i] = i < tokens ? tokens - i - 1 : (1u << 24) | tokens;
        weights[i] = std::bit_cast<unsigned>(1.f);
    }
    for (unsigned i = 0; i < tokens * dim; ++i)
        act[i] = Bf16(float(int(i % 19) - 9));

    constexpr unsigned words = dim * dim / 8, scales = dim * dim / 128;
    auto raw = Shared<unsigned>(q, words * 2);
    auto w13 = Shared<unsigned>(q, words * 2);
    auto w2 = Shared<unsigned>(q, words);
    auto e8m0 = Shared<unsigned>(q, scales * 2);
    auto s13 = Shared<unsigned>(q, scales * 2);
    auto s2 = Shared<unsigned>(q, scales);
    for (unsigned i = 0; i < dim; ++i) {
        const unsigned pos = i * (dim / 8) + i / 8;
        raw[pos] = 2u << (4 * (i % 8));
        raw[pos + words] = 10u << (4 * (i % 8));
    }
    std::fill_n(e8m0.get(), scales * 2, 0x7f7f7f7fu);
    RepackMxFp4ToPetitFp4Weights(w13.get(), raw.get(), dim, 2 * dim, q);
    RepackMxFp4ToPetitFp4Weights(w2.get(), raw.get(), dim, dim, q);
    RepackMxFp4ToPetitFp4Scales(s13.get(), e8m0.get(), dim, 2 * dim, q);
    RepackMxFp4ToPetitFp4Scales(s2.get(), e8m0.get(), dim, dim, q);
    FusedMoE1StageParams p{reinterpret_cast<unsigned *>(out.get()),
                           reinterpret_cast<const unsigned *>(act.get()),
                           w13.get(),
                           w2.get(),
                           ids.get(),
                           weights.get(),
                           experts.get(),
                           valid.get(),
                           1,
                           nullptr,
                           s13.get(),
                           s2.get(),
                           1,
                           tokens,
                           dim,
                           dim,
                           1,
                           &q,
                           0};
    p.sorted_capacity = 32;
    p.workspace_bytes = FusedMoEWorkspaceSize(p);
    auto workspace = Shared<uint8_t>(q, p.workspace_bytes);
    p.workspace = workspace.get();
    const auto solution = Bf16MxFp4Solution(dim, dim);
    ASSERT_EQ(FusedMoEMatmul1Stage(p, solution), 0);
    q.wait_and_throw();
    for (unsigned i = 0; i < tokens * dim; ++i) {
        const float g = std::min(7.f, float(act[i]));
        const float u = std::clamp(-float(act[i]), -7.f, 7.f);
        const float y = g / (1.f + std::exp(-1.702f * g)) * (u + 1.f);
        ASSERT_EQ(float(out[i]), float(Bf16(y))) << i;
    }
    ASSERT_EQ(FusedMoEMatmul1Stage(p, 0), kFusedMoEErrorInvalidSolution);
    --p.workspace_bytes;
    ASSERT_EQ(FusedMoEMatmul1Stage(p, solution), kFusedMoEErrorInvalidArgument);
}

} // namespace
} // namespace causalflow::petit::xpu::moe
