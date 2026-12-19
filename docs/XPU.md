# Intel Xe2 backend

`WITH_XPU` builds the inference kernels for a single Intel GPU architecture.
The tested target is Arc Pro B70 (`bmg_g31`). This backend uses SYCL and
Level Zero. Build ROCm and XPU in separate directories.

## Build

Use oneAPI 2026.2, CMake, Ninja, the Abseil development package, and a Python
environment with PyTorch XPU. For tests install GTest, pytest and the Level
Zero development headers. Put any non-system packages on `CMAKE_PREFIX_PATH`.
Run from the project root in a fresh build directory.

```bash
source /opt/intel/oneapi/setvars.sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu CXX=icpx
export CMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)'):$CMAKE_PREFIX_PATH"
export PYTHONPATH="$PWD:$PYTHONPATH"
export IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$(mktemp -d)"
cmake -S . -B build/xpu -G Ninja -DWITH_XPU=ON -DWITH_PYTHON=ON \
    -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$PWD/petit_kernel"
cmake --build build/xpu -j8
unset IGC_ShaderDumpEnable
```

For C++ alone use `-DWITH_PYTHON=OFF`. For the setuptools build use
`CXX=icpx WITH_XPU=1 python setup.py build_ext --inplace` in a clean tree
with the same environment. Check `petit_kernel.ops.WITH_XPU` to identify
the loaded extension.

## Pack once, then run on the current XPU stream

Inputs are contiguous on the same device. Use freshly allocated or suitably
aligned tensors. Keep packed buffers specific to the backend that built them.
All scales are unsigned E8M0 bytes per 32 contiguous K elements.

```python
import torch
import petit_kernel as pk

m, n, k = 1, 128, 256
a = torch.ones(m, k, dtype=torch.bfloat16, device="xpu")
# Two E2M1 codes per byte, low nibble first. Both codes here represent 1.
q = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="xpu")
s = torch.full((n, k // 32), 127, dtype=torch.uint8, device="xpu")
w = pk.repack_mxfp4(q.view(torch.int32), n, k)
scales = pk.process_mxfp4_scales(s, n, k)
g = torch.ones(1, dtype=torch.float32, device="xpu")
out = pk.mul_mxfp4_a16(a, w, scales, g, m, n, k, -1)
assert torch.all(out == k)
```

- **MXFP4** takes BF16 or FP16 activations and returns the same dtype.
  Python requires N and K divisible by 32. The public packed shapes are
  `[N/16, 2*K]` int32 and `[N/32, K]` uint8. Use solution `-1` or `0`.
  Activations need 64-byte alignment, weights 16. Decode covers M through 16.
  Prefill uses 32 or 64 rows per tile and supports partial tiles.
- **MXFP8** uses `w, s = pk.repack_mxfp8(e4m3fn, e8m0)` with `[N,K]`
  float8 and `[N,K/32]` uint8 inputs. N must be divisible by 16 and K by 32.
  The offline packer synchronizes once to reject NaNs and E8M0 outside
  10–246. `pk.mul_mxfp8_a16(x, w, s)` projects BF16 `[...,K]` to `[...,N]`
  with FP32 accumulation. Activations need 64-byte alignment, weights 32.
- **MoE** packs each pair of uint8 weights and scales with
  `pk.repack_moe_kernel_layout(w, s, layout=pk.MoeKernelLayout.native_mxfp4)`.
  Use `[E,2*I,H/2]` gate followed by up and `[E,H,I/2]` down. Use the
  same function without scales for BF16 biases. The existing
  `pk.fused_moe_bf16_mxfp4` uses padded sorted routing, optional biases and
  OpenAI SwiGLU. Follow the existing shape checks including both I and H
  divisible by 128. For SiLU times up, use
  `pk.fused_moe_mxfp4_topk(x,w13,w2,ids,weights,s13,s2)` with int32 or
  int64 `[tokens,topk]` IDs and matching FP32 coefficients. H and I must be
  multiples of 32. Both paths use BF16 activations. E is at most 1024,
  topk at most 255, and the routed activation index must fit int32.
  The device groups routes without reading counts back to the host.

C++ callers use [gemm.h](../lib/gemm/xpu/gemm.h) and
[fused_moe.h](../lib/moe/xpu/fused_moe.h) with an in-order SYCL queue,
device-accessible USM and the `petit_xpu_flags` interface target on the
final SYCL link. Keep all buffers and the 64-byte aligned workspace from
`FusedMoEWorkspaceSize` alive until the queue completes. See the adjacent
GTests for allocation and launch examples. NVFP4, MegaMoE, distributed
execution and training are outside this backend's scope.

## Tests and measurements

Run on an idle, exclusively reserved GPU. Compile the tracer separately.
The checker compares launched kernel names with the fresh AOT dump,
rejects missing or additional kernels and requires 128 GRFs and zero
reported spill bytes. Use a new trace path for each run.

```bash
icpx -std=c++20 -fPIC -shared -O2 tools/xpu/trace.cc -lze_loader -o build/xpu/trace.so
ctest --test-dir build/xpu --output-on-failure -V
python -m pytest -qs tests/ops/*_xpu.py
ZE_ENABLE_TRACING_LAYER=1 python tools/xpu/check_spills.py \
    build/xpu/trace.so "$IGC_DumpToCustomDir" build/xpu/ze.trace
for t in bf16 fp16; do
    python tools/benchmarks/matmul.py --backend xpu --btype mxfp4 --atype "$t" --ctype "$t"
done
for model in gpt-oss-120b deepseekv3 deepseekv4; do
    python tools/benchmarks/moe/bench_xpu.py --model "$model"
done
```

The benchmark drivers emit JSON lines with the seed, individual nanosecond
samples and median latency. Pass `--seed` to replay inputs. Each invocation
includes output allocation, submission and a final device synchronization.
Packing, route input generation and the 64 MiB pre-run fill are outside
the interval. Throughput counts useful matrix operations.
