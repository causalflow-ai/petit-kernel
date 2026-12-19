#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace causalflow::petit::xpu::moe {

enum {
    kFusedMoEErrorInvalidSolution = 1,
    kFusedMoEErrorInvalidArgument = 2,
    kFusedMoEErrorUnsupported = 3,
};

// As in the one-stage API, dimensions are (tokens, hidden, intermediate).
// Weights and scales use the XPU repacker. Biases use Petit's padded layout.
// The caller owns the 64-byte aligned workspace until the stream completes.
struct FusedMoE1StageParams {
    unsigned *out;
    const unsigned *act;
    const unsigned *w13;
    const unsigned *w2;
    const unsigned *sorted_token_ids;
    const unsigned *sorted_weights;
    const unsigned *sorted_expert_ids;
    const unsigned *num_valid_ids;
    unsigned topk;
    const unsigned *scales_act;
    const unsigned *scales_w13;
    const unsigned *scales_w2;
    unsigned max_num_m_blocks;
    unsigned m;
    unsigned n;
    unsigned k;
    unsigned num_experts;
    sycl::queue *stream;
    unsigned num_persistent_tgs;
    const void *w13_bias = nullptr;
    const void *w2_bias = nullptr;

    void *workspace = nullptr;
    std::size_t workspace_bytes = 0;
    // The sorted route allocation may end in a partial padding block.
    unsigned sorted_capacity = 0;
    // Alternatively, supply raw [m, topk] assignments for SiLU times up.
    const void *topk_ids = nullptr;
    const float *topk_weights = nullptr;
    bool ids_are_int64 = false;
};

// Existing one-stage BF16 + native MXFP4 + BF16 bias + OpenAI SwiGLU ABI.
constexpr unsigned long Bf16MxFp4Solution(unsigned dim, unsigned inter_dim) {
    return 5ul | (1ul << 4) | (5ul << 8) | (1ul << 14) | (1ul << 20) |
           (1ul << 23) | (static_cast<unsigned long>(dim / 64) << 24) |
           (static_cast<unsigned long>(inter_dim / 64) << 32);
}

std::size_t FusedMoEWorkspaceSize(const FusedMoE1StageParams &params);

int FusedMoEMatmul1Stage(FusedMoE1StageParams params,
                         unsigned long solution_id);

} // namespace causalflow::petit::xpu::moe
