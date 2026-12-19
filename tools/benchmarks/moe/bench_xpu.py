"""Benchmark Petit XPU on the local driver presets. Run from repo root."""

import argparse
import json
import secrets
from functools import partial

import torch

import petit_kernel as pk
from tests.ops.moe_test_utils import build_padded_sorted_routing
from tools.benchmarks.moe.bench_local_moe_driver import (
    MODEL_PRESETS,
    REPEAT,
    TOKENS,
    WARMUP,
)
from tools.benchmarks.xpu import measure

LAYOUT = pk.MoeKernelLayout.native_mxfp4


def packed(experts, n, k):
    w = torch.randint(256, (experts, n, k // 2), dtype=torch.uint8, device="xpu")
    s = torch.randint(117, 121, (experts, n, k // 32), dtype=torch.uint8, device="xpu")
    return pk.repack_moe_kernel_layout(w, s, layout=LAYOUT)


def bias(*shape):
    b = torch.randn(*shape, device="xpu", dtype=torch.bfloat16)
    return pk.repack_moe_kernel_layout(b, layout=LAYOUT)


def benchmark(name, args):
    cfg = MODEL_PRESETS[name]
    e, h, i, k = cfg.experts, cfg.dim, cfg.inter_dim, cfg.topk
    w13, s13 = packed(e, 2 * i, h)
    w2, s2 = packed(e, h, i)
    openai = "openai_bias" in cfg.backends[0][1]
    if openai:
        b13, b2 = bias(e, 2, i), bias(e, h)
    for m in TOKENS:
        x = torch.randn(m, h, dtype=torch.bfloat16, device="xpu")
        ids = torch.rand(m, e).topk(k).indices.to("xpu")
        coeff = torch.rand(m, k).softmax(-1).to("xpu")
        if openai:
            routes = build_padded_sorted_routing(ids, coeff, e)

            run = partial(
                pk.fused_moe_bf16_mxfp4,
                x,
                w13,
                w2,
                *routes,
                k,
                s13,
                s2,
                w13_bias=b13,
                w2_bias=b2,
            )
        else:
            run = partial(pk.fused_moe_mxfp4_topk, x, w13, w2, ids, coeff, s13, s2)

        row = measure(
            run,
            args.warmup,
            args.repeat,
            seed=args.seed,
            model=name,
            tokens=m,
            dim=h,
            inter_dim=i,
            experts=e,
            topk=k,
            route="sorted" if openai else "topk",
        )
        row["tflops"] = 6 * m * h * i * k / (row["median_us"] * 1e6)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PRESETS, required=True)
    parser.add_argument("--seed", type=int, default=secrets.randbits(31))
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--repeat", type=int, default=REPEAT)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    benchmark(args.model, args)
