"""Synchronized XPU timings with a different activation buffer per shape.

Offline packing, input generation, a 64 MiB cache flush and output checks
are outside the timer. Include the public operator's launch and allocation.
"""

import json
from statistics import median
from time import perf_counter_ns

import torch

import petit_kernel as pk


def measure(op, warmup, repeat, **fields):
    flush = torch.empty(64 << 20, dtype=torch.uint8, device="xpu")
    samples = []
    for i in range(-warmup, repeat):
        flush.fill_(i % 256)
        torch.xpu.synchronize()
        start = perf_counter_ns()
        result = op()
        torch.xpu.synchronize()
        elapsed = perf_counter_ns() - start
        if i >= 0:
            samples.append(elapsed)
    if not torch.isfinite(result).all() or not result.count_nonzero():
        raise RuntimeError("non-finite or empty benchmark result")
    fields.update(
        warmup=warmup, repeat=repeat, median_us=median(samples) / 1000, ns=samples
    )
    return fields


def matmul(m, n, k, args, warmup, repeat):
    if (
        args.btype != "mxfp4"
        or args.atype != args.ctype
        or args.atype not in ("bf16", "fp16")
    ):
        raise ValueError(
            "XPU expects --btype mxfp4 and matching --atype/--ctype bf16 or fp16"
        )
    dtype = torch.bfloat16 if args.atype == "bf16" else torch.float16
    a = torch.randn(m, k, device="xpu", dtype=dtype)
    w = torch.randint(256, (n, k // 2), device="xpu", dtype=torch.uint8)
    s = torch.randint(118, 124, (n, k // 32), device="xpu", dtype=torch.uint8)
    b = pk.repack_mxfp4(w.view(torch.int32), n, k)
    scale = pk.process_mxfp4_scales(s, n, k)
    g = torch.ones(1, device="xpu")
    row = measure(
        lambda: pk.mul_mxfp4_a16(a, b, scale, g, m, n, k, -1),
        warmup,
        repeat,
        seed=args.seed,
        m=m,
        n=n,
        k=k,
        activation=args.atype,
    )
    row["tflops"] = 2 * m * n * k / (row["median_us"] * 1e6)
    row["weight_gb_s"] = (b.nbytes + scale.nbytes) / (row["median_us"] * 1000)
    print(json.dumps(row), flush=True)
