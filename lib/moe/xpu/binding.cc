#include "gemm/xpu/gemm.h"
#include "moe/xpu/fused_moe.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/xpu/XPUStream.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/csrc/utils/pybind.h>

namespace causalflow::petit::xpu {
namespace {

using at::Tensor;
using moe::FusedMoE1StageParams;

void Check(const Tensor &t, const Tensor &base, at::ScalarType dtype,
           const char *name) {
    TORCH_CHECK(t.device().is_xpu() && t.device() == base.device(), name,
                " must be on the same XPU");
    TORCH_CHECK(
        t.is_contiguous() && !t.is_neg() && t.scalar_type() == dtype, name,
        " must be contiguous without a negative view and have dtype ", dtype);
}

std::pair<Tensor, Tensor> RepackMoE(const Tensor &data, const Tensor &scales) {
    Check(data, data, at::kByte, "data");
    Check(scales, data, at::kByte, "scales");
    TORCH_CHECK(
        (data.dim() == 2 || data.dim() == 3) && scales.dim() == data.dim() &&
            data.size(-2) % 16 == 0 && data.size(-1) > 0 &&
            data.size(-1) <= INT32_MAX / 2 && data.size(-1) % 16 == 0,
        "expected MXFP4 weights [..., N, K/2] with N % 16 = K % 32 = 0");
    TORCH_CHECK(data.sizes().slice(0, data.dim() - 1) ==
                        scales.sizes().slice(0, scales.dim() - 1) &&
                    scales.size(-1) * 16 == data.size(-1) &&
                    scales.numel() <= INT32_MAX,
                "expected E8M0 scales [..., N, K/32]");
    const auto k = 2 * data.size(-1), n = data.numel() / data.size(-1);
    auto &queue = c10::xpu::getCurrentXPUStream(data.get_device()).queue();
    auto w = at::empty_like(data), s = at::empty_like(scales);
    quantization::fp4::RepackMxFp4ToPetitFp4Weights(
        static_cast<unsigned *>(w.data_ptr()),
        static_cast<const unsigned *>(data.data_ptr()), k, n, queue);
    quantization::fp4::RepackMxFp4ToPetitFp4Scales(
        static_cast<unsigned *>(s.data_ptr()),
        static_cast<const unsigned *>(scales.data_ptr()), k, n, queue);
    return {w, s};
}

FusedMoE1StageParams Params(const Tensor &out, const Tensor &x,
                            const Tensor &w13, const Tensor &w2,
                            const Tensor &s13, const Tensor &s2, int64_t topk) {
    Check(x, x, at::kBFloat16, "hidden_states");
    Check(out, x, at::kBFloat16, "out");
    Check(w13, x, at::kByte, "w13_q");
    Check(w2, x, at::kByte, "w2_q");
    Check(s13, x, at::kByte, "fc1_scale");
    Check(s2, x, at::kByte, "fc2_scale");
    TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes() && w13.dim() == 3 &&
                    w2.dim() == 3,
                "expected matching rank-2 activations and rank-3 weights");
    for (const auto *input : {&x, &w13, &w2, &s13, &s2})
        at::assert_no_overlap(out, *input);
    const auto m = x.size(0), n = x.size(1), k = 2 * w2.size(2), e = w2.size(0);
    TORCH_CHECK(e > 0 && e <= 1024 && m < (1 << 24) && topk > 0 &&
                    topk <= 255 && n > 0 && k > 0 && n <= 16320 && k <= 16320 &&
                    n % 32 == 0 && k % 32 == 0 &&
                    m * topk * std::max(n, k) <= INT32_MAX,
                "unsupported MXFP4 MoE dimensions or topk");
    TORCH_CHECK(w13.size(0) == e && w13.size(1) == 2 * k &&
                    w13.size(2) * 2 == n && w2.size(1) == n,
                "expected [E, 2*inter, hidden/2] and [E, hidden, inter/2]");
    const auto valid = [e](const Tensor &s, int64_t rows, int64_t cols) {
        return (s.dim() == 2 || s.dim() == 3) && s.size(0) == e &&
               s.numel() == e * rows * cols &&
               (s.dim() == 2 || s.size(1) == rows);
    };
    TORCH_CHECK(valid(s13, 2 * k, n / 32) && valid(s2, n, k / 32),
                "invalid group-32 scale dimensions");

    FusedMoE1StageParams p{};
    p.out = static_cast<unsigned *>(out.data_ptr());
    p.act = static_cast<const unsigned *>(x.data_ptr());
    p.w13 = static_cast<const unsigned *>(w13.data_ptr());
    p.w2 = static_cast<const unsigned *>(w2.data_ptr());
    p.scales_w13 = static_cast<const unsigned *>(s13.data_ptr());
    p.scales_w2 = static_cast<const unsigned *>(s2.data_ptr());
    p.m = m;
    p.n = n;
    p.k = k;
    p.topk = topk;
    p.num_experts = e;
    p.stream = &c10::xpu::getCurrentXPUStream(x.get_device()).queue();
    return p;
}

Tensor Launch(FusedMoE1StageParams p, unsigned long id, const Tensor &out) {
    // PyTorch's XPU allocator keeps this temporary ordered on the calling
    // stream.
    const int64_t bytes = moe::FusedMoEWorkspaceSize(p);
    auto workspace = at::empty({bytes}, out.options().dtype(at::kByte));
    p.workspace = workspace.data_ptr();
    p.workspace_bytes = bytes;
    TORCH_CHECK(!out.requires_grad(), "MoE out= does not support autograd");
    TORCH_CHECK(!out.is_inference() || c10::InferenceMode::is_enabled(),
                "cannot write an inference tensor outside inference mode");
    const int status = moe::FusedMoEMatmul1Stage(p, id);
    TORCH_CHECK(!status, "FusedMoEMatmul1Stage failed with code ", status);
    torch::autograd::impl::bump_version(out);
    return out;
}

Tensor Sorted(const Tensor &out, const Tensor &x, const Tensor &w13,
              const Tensor &w2, const Tensor &tokens, const Tensor &weights,
              const Tensor &experts, const Tensor &valid, int64_t topk,
              const Tensor &input_scale, const Tensor &s13, const Tensor &s2,
              unsigned long solution_id, int64_t persistent,
              const std::optional<Tensor> &b13,
              const std::optional<Tensor> &b2) {
    auto p = Params(out, x, w13, w2, s13, s2, topk);
    Check(tokens, x, at::kInt, "sorted_token_ids");
    Check(weights, x, at::kFloat, "sorted_weights");
    Check(experts, x, at::kInt, "sorted_expert_ids");
    Check(valid, x, at::kInt, "num_valid_ids");
    Check(input_scale, x, at::kFloat, "input_scale");
    for (const auto *input : {&tokens, &weights, &experts, &valid})
        at::assert_no_overlap(out, *input);
    TORCH_CHECK(input_scale.numel() == 0 && valid.numel() == 2 &&
                    tokens.numel() == weights.numel() &&
                    tokens.numel() <= INT32_MAX &&
                    experts.numel() <= INT32_MAX &&
                    tokens.numel() <= 32 * experts.numel() && persistent >= 0 &&
                    persistent <= INT32_MAX,
                "invalid sorted routing or input scales");
    const auto bias = [&](const std::optional<Tensor> &b, int rows, int cols) {
        if (!b)
            return static_cast<const void *>(nullptr);
        Check(*b, x, at::kBFloat16, "bias");
        at::assert_no_overlap(out, *b);
        TORCH_CHECK(b->dim() >= 2 && b->size(0) == p.num_experts &&
                        b->numel() ==
                            p.num_experts * rows * ((cols + 255) & ~255),
                    "invalid packed bias dimensions");
        return b->const_data_ptr();
    };
    p.w13_bias = bias(b13, 2, p.k);
    p.w2_bias = bias(b2, 1, p.n);
    p.sorted_token_ids = static_cast<const unsigned *>(tokens.data_ptr());
    p.sorted_weights = static_cast<const unsigned *>(weights.data_ptr());
    p.sorted_expert_ids = static_cast<const unsigned *>(experts.data_ptr());
    p.num_valid_ids = static_cast<const unsigned *>(valid.data_ptr());
    p.max_num_m_blocks = experts.numel();
    p.sorted_capacity = tokens.numel();
    p.num_persistent_tgs = persistent;
    return Launch(p, solution_id, out);
}

Tensor TopK(const Tensor &x, const Tensor &w13, const Tensor &w2,
            const Tensor &ids, const Tensor &weights, const Tensor &s13,
            const Tensor &s2, const std::optional<Tensor> &output) {
    const bool wide = ids.scalar_type() == at::kLong;
    Check(ids, x, wide ? at::kLong : at::kInt, "topk_ids");
    Check(weights, x, at::kFloat, "topk_weights");
    TORCH_CHECK(ids.dim() == 2 && ids.size(0) == x.size(0) &&
                    ids.sizes() == weights.sizes(),
                "expected [tokens, topk] IDs and weights");
    auto out = output ? *output : at::empty_like(x);
    auto p = Params(out, x, w13, w2, s13, s2, ids.size(1));
    at::assert_no_overlap(out, ids);
    at::assert_no_overlap(out, weights);
    p.topk_ids = ids.data_ptr();
    p.ids_are_int64 = wide;
    p.topk_weights = weights.data_ptr<float>();
    return Launch(p, 0, out);
}

} // namespace

void BindMoe(pybind11::module_ &m) {
    using pybind11::arg;
    m.def("repack_moe_mxfp4", &RepackMoE, arg("data"), arg("scales"));
    m.def("fmoe_matmul_1stage", &Sorted, arg("out"), arg("input_q"),
          arg("w1_q"), arg("w2_q"), arg("sorted_token_ids"),
          arg("sorted_weights"), arg("sorted_expert_ids"), arg("num_valid_ids"),
          arg("topk"), arg("input_scale"), arg("w1_scale"), arg("w2_scale"),
          arg("solution_id"), arg("num_persistent_tgs") = 0,
          arg("w13_bias") = pybind11::none(),
          arg("w2_bias") = pybind11::none());
    m.def("fused_moe_mxfp4_topk", &TopK, arg("hidden_states"), arg("w13_q"),
          arg("w2_q"), arg("topk_ids"), arg("topk_weights"), arg("fc1_scale"),
          arg("fc2_scale"), arg("out") = pybind11::none());
}

} // namespace causalflow::petit::xpu
