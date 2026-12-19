"""Run each Petit XPU specialization under the Level Zero launch tracer.

Use a fresh IGC dump of the Python module and set ZE_ENABLE_TRACING_LAYER=1.
Pass the tracer shared object, the IGC dump directory and a new log filename.
"""

import argparse
import ctypes
import os
import re
from pathlib import Path

import torch

import petit_kernel as pk


def inventory(folder):
    entries = set()
    for report in folder.rglob("*.zeinfo"):
        text = report.read_text()
        grfs = re.findall(r"grf_count:\s+(\d+)", text)
        if not grfs or set(grfs) != {"128"}:
            raise RuntimeError(f"invalid GRF count in {report}: {grfs}")
        entries.update(re.findall(r"^  - name:\s+(\S+)", text, re.MULTILINE))
    if not entries or any("causalflow" not in name for name in entries):
        raise RuntimeError("expected a fresh Petit-only IGC dump")
    return entries


def probes():
    device = "xpu"
    m, n, k = 129, 256, 256
    x = torch.ones((m, k), dtype=torch.bfloat16, device=device)
    half = x.half()
    raw = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device=device)
    raw8 = torch.full((n, k), 0x38, dtype=torch.uint8, device=device)
    s = torch.full((n, k // 32), 120, dtype=torch.uint8, device=device)
    g = torch.ones(1, device=device)
    routes = torch.zeros((m, 1), dtype=torch.int64, device=device)
    coeff = torch.ones((m, 1), device=device)
    w13, s13 = raw.repeat(2, 1), s.repeat(2, 1)
    torch.xpu.synchronize()

    def run():
        b = pk.repack_mxfp4(raw.view(torch.int32), n, k)
        scales = pk.process_mxfp4_scales(s, n, k)
        packed = pk.repack_mxfp8(raw8.view(torch.float8_e4m3fn), s)
        for rows in (1, 4, 8, 16, 32, m):
            for a in (x, half):
                pk.mul_mxfp4_a16(a[:rows], b, scales, g, rows, n, k, -1)
            pk.mul_mxfp8_a16(x[:rows], *packed)
        layout = pk.MoeKernelLayout.native_mxfp4
        up, us = pk.repack_moe_kernel_layout(w13[None], s13[None], layout=layout)
        down, ds = pk.repack_moe_kernel_layout(raw[None], s[None], layout=layout)
        for rows in (1, 4, 8, m):
            pk.fused_moe_mxfp4_topk(
                x[:rows], up, down, routes[:rows], coeff[:rows], us, ds
            )
        torch.xpu.synchronize()

    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("dump", type=Path)
    p.add_argument("log", type=Path)
    args = p.parse_args()
    if os.getenv("ZE_ENABLE_TRACING_LAYER") != "1":
        raise RuntimeError("set ZE_ENABLE_TRACING_LAYER=1 before starting Python")
    expected = inventory(args.dump)
    lib = ctypes.CDLL(str(args.library.resolve()))
    run = probes()
    with args.log.open("x") as dst:
        prev = os.dup(2)
        try:
            os.dup2(dst.fileno(), 2)
            if lib.start():
                raise RuntimeError("failed to start Level Zero tracing")
            try:
                run()
            finally:
                if lib.stop():
                    raise RuntimeError("failed to stop Level Zero tracing")
        finally:
            os.dup2(prev, 2)
            os.close(prev)
    seen = set()
    count = 0
    for line in args.log.read_text().splitlines():
        if not line.startswith("ZE_METADATA "):
            continue
        match = re.fullmatch(
            r"ZE_METADATA spill=0 private=\d+ local=\d+ simd=\d+ name=(\S+)", line
        )
        if not match:
            raise RuntimeError(f"spill or missing metadata: {line}")
        count += 1
        seen.add(match[1])
    if seen != expected:
        raise RuntimeError(f"missing {expected - seen}, unexpected {seen - expected}")
    print(
        f"PASS {count} launches, {len(seen)}/{len(expected)} XPU kernels, 128 GRFs, 0 B spills"
    )


if __name__ == "__main__":
    main()
