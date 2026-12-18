#include "gemm/xpu/gemm.h"

#include <ATen/ops/empty.h>
#include <c10/xpu/XPUStream.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

namespace causalflow::petit::xpu {
void BindMoe(pybind11::module_ &m);

namespace {
using namespace quantization;
using at::Tensor;

void Check(const Tensor &x, at::Device device, at::ScalarType dtype,
           at::IntArrayRef shape) {
    TORCH_CHECK(x.is_xpu() && x.device() == device,
                "expected tensors on the same XPU");
    TORCH_CHECK(x.scalar_type() == dtype && x.sizes() == shape, "expected ",
                dtype, " tensor of shape ", shape);
    TORCH_CHECK(x.is_contiguous() && !x.is_neg(),
                "expected contiguous storage without negative view");
}

void Shape(int64_t n, int64_t k) {
    TORCH_CHECK(n > 0 && n <= INT32_MAX && n % 32 == 0 && k > 0 &&
                    k <= INT32_MAX / 2 && k % 32 == 0 &&
                    n * k / 32 <= INT32_MAX,
                "N and K must be positive multiples of 32 within index limits");
}

Tensor RepackMxFp4(const Tensor &data, int64_t n, int64_t k) {
    Shape(n, k);
    Check(data, data.device(), at::kInt, {n, k / 8});
    auto out = at::empty({n / 16, 2 * k}, data.options());
    fp4::RepackMxFp4ToPetitFp4Weights(
        static_cast<unsigned *>(out.data_ptr()),
        static_cast<const unsigned *>(data.data_ptr()), k, n,
        c10::xpu::getCurrentXPUStream(data.get_device()).queue());
    return out;
}

Tensor ProcessMxFp4Scales(const Tensor &s, int64_t n, int64_t k) {
    Shape(n, k);
    Check(s, s.device(), at::kByte, {n, k / 32});
    auto out = at::empty({n / 32, k}, s.options());
    fp4::RepackMxFp4ToPetitFp4Scales(
        static_cast<unsigned *>(out.data_ptr()),
        static_cast<const unsigned *>(s.data_ptr()), k, n,
        c10::xpu::getCurrentXPUStream(s.get_device()).queue());
    return out;
}

DataType Activation(at::ScalarType type) {
    TORCH_CHECK(type == at::kBFloat16 || type == at::kHalf,
                "expected BF16 or FP16");
    return type == at::kBFloat16 ? kDataTypeBf16 : kDataTypeFp16;
}

Tensor MulMxFp4A16(const Tensor &a, const Tensor &b, const Tensor &s,
                   const Tensor &global, int64_t m, int64_t n, int64_t k,
                   int64_t solution) {
    Shape(n, k);
    TORCH_CHECK(m > 0 && m <= INT32_MAX / std::max(n, k), "invalid row count");
    auto type = Activation(a.scalar_type());
    Check(a, a.device(), a.scalar_type(), {m, k});
    Check(b, a.device(), at::kInt, {n / 16, 2 * k});
    Check(s, a.device(), at::kByte, {n / 32, k});
    Check(global, a.device(), at::kFloat, global.sizes());
    TORCH_CHECK(global.numel() == 1,
                "global scale must have exactly one value");
    auto out = at::empty({m, n}, a.options());
    PetitSolutionHints hints{type, kDataTypeMxFp4e2m1, type, false};
    auto status = fp4::GemmMxFp4Fp16Grid(
        static_cast<unsigned *>(out.data_ptr()),
        static_cast<const unsigned *>(a.data_ptr()),
        static_cast<const unsigned *>(b.data_ptr()),
        static_cast<const unsigned *>(s.data_ptr()), global.data_ptr<float>(),
        m, n, k, hints, solution,
        c10::xpu::getCurrentXPUStream(a.get_device()).queue());
    TORCH_CHECK(status == 0,
                "incompatible MXFP4 shape, alignment or solution ID");
    return out;
}

std::pair<Tensor, Tensor> RepackMxFp8(const Tensor &w, const Tensor &s) {
    TORCH_CHECK(w.dim() == 2, "expected [N,K] weights");
    int64_t n = w.size(0), k = w.size(1);
    TORCH_CHECK(n > 0 && n % 16 == 0 && k > 0 && k % 32 == 0 &&
                    w.numel() <= INT32_MAX,
                "invalid MXFP8 shape");
    Check(w, w.device(), at::kFloat8_e4m3fn, {n, k});
    Check(s, w.device(), at::kByte, {n, k / 32});
    auto packed = at::empty({n / 16, k / 32, 16, 32}, s.options());
    auto scales = at::empty({n / 16, k / 32, 16}, s.options());
    auto &q = c10::xpu::getCurrentXPUStream(w.get_device()).queue();
    fp8::RepackMxFp8Weights(packed.data_ptr<uint8_t>(),
                            static_cast<const uint8_t *>(w.data_ptr()),
                            s.data_ptr<uint8_t>(), k, n, q);
    fp4::RepackMxFp4ToPetitFp4Scales(
        static_cast<unsigned *>(scales.data_ptr()),
        static_cast<const unsigned *>(s.data_ptr()), k, n, q);
    return {packed, scales};
}

Tensor MulMxFp8A16(const Tensor &x, const Tensor &w, const Tensor &s) {
    TORCH_CHECK(x.dim() >= 2 && w.dim() == 4 && x.numel() > 0 &&
                    x.numel() <= INT32_MAX && w.numel() > 0 &&
                    w.numel() <= INT32_MAX,
                "invalid MXFP8 tensor dimensions");
    const auto k = x.size(-1), m = x.numel() / k, n = w.size(0) * 16;
    TORCH_CHECK(k % 32 == 0 && m <= INT32_MAX / n, "invalid MXFP8 matrix size");
    Check(x, x.device(), at::kBFloat16, x.sizes());
    Check(w, x.device(), at::kByte, {n / 16, k / 32, 16, 32});
    Check(s, x.device(), at::kByte, {n / 16, k / 32, 16});
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 64 == 0 &&
                    reinterpret_cast<uintptr_t>(w.data_ptr()) % 32 == 0,
                "misaligned MXFP8 input");
    auto shape = x.sizes().vec();
    shape.back() = n;
    auto out = at::empty(shape, x.options());
    fp8::GemmMxFp8Bf16Grid(
        c10::xpu::getCurrentXPUStream(x.get_device()).queue(),
        static_cast<const uint16_t *>(x.data_ptr()), w.data_ptr<uint8_t>(),
        s.data_ptr<uint8_t>(), static_cast<uint16_t *>(out.data_ptr()), m, n,
        k);
    return out;
}

std::vector<unsigned long> GetSolutions(const PetitSolutionHints &hints,
                                        unsigned m, unsigned n, unsigned k) {
    unsigned count;
    SolutionId solution;
    if (n % 32 || fp4::GemmGetSolutions(hints, m, n, k, &solution, &count))
        return {};
    return {solution.Repr()};
}
} // namespace

PYBIND11_MODULE(ops, m) {
    using namespace quantization;
    m.attr("WITH_XPU") = true;
    pybind11::enum_<DataType>(m, "XpuDataType")
        .value("bfloat16", kDataTypeBf16)
        .value("float16", kDataTypeFp16)
        .value("mxfloat4_e2m1", kDataTypeMxFp4e2m1);
    pybind11::class_<PetitSolutionHints>(m, "PetitSolutionHints")
        .def(pybind11::init<>())
        .def_readwrite("a_type", &PetitSolutionHints::a_type)
        .def_readwrite("b_type", &PetitSolutionHints::b_type)
        .def_readwrite("c_type", &PetitSolutionHints::c_type)
        .def_readwrite("require_high_precision",
                       &PetitSolutionHints::require_high_precision);
    m.def("get_fp4_solutions", &GetSolutions);
    m.def("get_fp4_solutions", [](unsigned m, unsigned n, unsigned k,
                                  at::ScalarType a, at::ScalarType c) {
        return GetSolutions(
            {Activation(a), kDataTypeMxFp4e2m1, Activation(c), false}, m, n, k);
    });
    m.def("repack_mxfp4", &RepackMxFp4);
    m.def("process_mxfp4_scales", &ProcessMxFp4Scales);
    m.def("mul_mxfp4_a16", &MulMxFp4A16);
    m.def("repack_mxfp8", &RepackMxFp8);
    m.def("mul_mxfp8_a16", &MulMxFp8A16);
    BindMoe(m);
}
} // namespace causalflow::petit::xpu
