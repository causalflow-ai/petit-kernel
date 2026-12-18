#include "gemm.h"
#include "hal/device.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <memory>

namespace causalflow::petit::xpu::quantization {
namespace {
template <class T> auto Buffer(sycl::queue &queue, size_t count) {
    auto destroy = [&queue](T *ptr) { sycl::free(ptr, queue); };
    T *data = sycl::aligned_alloc_shared<T>(64, count, queue);
    if (!data)
        throw std::bad_alloc();
    return std::unique_ptr<T[], decltype(destroy)>(data, destroy);
}

TEST(XpuHal, RoundTrip) {
    auto *platform = hal::GetPlatform("xpu");
    ASSERT_NE(platform, nullptr);
    std::unique_ptr<hal::Device> dev;
    ASSERT_TRUE(platform->GetDevice(0, &dev).ok());
    void *data = nullptr;
    int input = 42, output = 0;
    ASSERT_TRUE(dev->Malloc(&data, sizeof(int)).ok());
    ASSERT_TRUE(dev->Memset(data, 0, sizeof(int)).ok());
    ASSERT_TRUE(dev->CopyToDevice(data, &input, sizeof(int)).ok());
    ASSERT_TRUE(dev->CopyToHost(&output, data, sizeof(int)).ok());
    EXPECT_EQ(output, input);
    EXPECT_TRUE(dev->Synchronize().ok());
    EXPECT_TRUE(dev->Free(data).ok());
}

TEST(Fp4Gemm, DecodeAndPrefill) {
    using namespace fp4;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    constexpr int n = 96, k = 512;
    auto b = Buffer<unsigned>(q, n * k / 8), w = Buffer<unsigned>(q, n * k / 8);
    auto s = Buffer<unsigned>(q, n * k / 128),
         packed = Buffer<unsigned>(q, n * k / 128);
    auto global = Buffer<float>(q, 1);
    global[0] = 0.75f;
    std::fill_n(b.get(), n * k / 8, 0x22222222u);   // eight 1.0 codes
    std::fill_n(s.get(), n * k / 128, 0x7e7e7e7eu); // group scale 0.5
    RepackMxFp4ToPetitFp4Weights(w.get(), b.get(), k, n, q);
    RepackMxFp4ToPetitFp4Scales(packed.get(), s.get(), k, n, q);
    for (int m : {1, 4, 8, 15, 17, 64, 96, 129}) {
        for (auto type : {kDataTypeFp16, kDataTypeBf16}) {
            SCOPED_TRACE(m);
            auto a = Buffer<unsigned>(q, m * k / 2),
                 c = Buffer<unsigned>(q, m * n / 2);
            const bool half = type == kDataTypeFp16;
            std::fill_n(a.get(), m * k / 2, half ? 0x3c003c00u : 0x3f803f80u);
            const PetitSolutionHints hints{type, kDataTypeMxFp4e2m1, type,
                                           false};
            unsigned count;
            SolutionId solution;
            ASSERT_EQ(GemmGetSolutions(hints, m, n, k, &solution, &count), 0);
            ASSERT_EQ(count, 1u);
            ASSERT_EQ(GemmMxFp4Fp16Grid(c.get(), a.get(), w.get(), packed.get(),
                                        global.get(), m, n, k, hints,
                                        solution.Repr(), q),
                      0);
            q.wait_and_throw();
            // 512 * 0.5 * 0.75 = 192 in each 16-bit lane.
            auto expected = half ? 0x5a005a00u : 0x43404340u;
            EXPECT_TRUE(std::all_of(c.get(), c.get() + m * n / 2,
                                    [&](unsigned v) { return v == expected; }));
        }
    }
}

TEST(Fp4Gemm, RejectsUnsupportedShapes) {
    unsigned count;
    EXPECT_EQ(fp4::GemmGetSolutions({}, 0, 32, 32, nullptr, &count),
              kErrorProblemShape);
    EXPECT_EQ(fp4::GemmGetSolutions({}, 1, 31, 32, nullptr, &count),
              kErrorProblemShape);
    EXPECT_EQ(fp4::GemmGetSolutions({}, 1, 32, 16, nullptr, &count),
              kErrorProblemShape);
}
} // namespace
} // namespace causalflow::petit::xpu::quantization
