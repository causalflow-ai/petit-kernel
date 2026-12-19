"""Independent CPU dequantization and DPAS layout tests for the XPU backend."""

import secrets

import pytest
import torch

import petit_kernel as pk

pytestmark = pytest.mark.skipif(
    not getattr(pk.ops, "WITH_XPU", False) or not torch.xpu.is_available(),
    reason="requires Petit for XPU and an Intel GPU",
)


@pytest.fixture(scope="module")
def rng():
    seed = secrets.randbits(32)
    print("MX GEMM seed", seed)
    return torch.Generator().manual_seed(seed)


def unpack(q, s):
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    codes = torch.stack((q & 15, q >> 4), dim=-1).flatten(1)
    x = table[(codes & 7).long()] * (1 - 2 * (codes >> 3).float())
    return x * torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)


def packed(q, s):
    n, k = q.size(0), q.size(1) * 2
    w = pk.repack_mxfp4(q.to("xpu").view(torch.int32), n, k)
    scales = pk.process_mxfp4_scales(s.to("xpu"), n, k)
    assert w.shape == (n // 16, k * 2) and w.dtype == torch.int32
    assert scales.shape == (n // 32, k) and scales.dtype == torch.uint8
    return w, scales


def test_all_nibbles_and_scale_bytes():
    q = torch.arange(256).repeat(32, 1).byte()
    s = torch.arange(512).reshape(32, 16).byte()
    w, scale = packed(q, s)
    vals = w.cpu().reshape(2, 16, 16, 4).transpose(1, 2).reshape(32, -1)
    for i in range(8):
        recovered = (vals >> ((i % 2) * 16 + i // 2 * 4)) & 15
        assert torch.equal(recovered, (q[:, i // 2 :: 4] >> ((i % 2) * 4)) & 15)
    assert torch.equal(scale.cpu().view(2, 16, 16).transpose(1, 2).reshape_as(s), s)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 32, 32),
        (3, 32, 96),
        (8, 128, 544),
        (15, 96, 320),
        (17, 32, 160),
        (33, 96, 224),
        (64, 128, 256),
        (96, 96, 512),
        (129, 256, 512),
        (512, 128, 96),
    ],
)
def test_fp4_gemm(rng, dtype, m, n, k):
    a = torch.randn((m, k), generator=rng, dtype=dtype)
    q = torch.randint(256, (n, k // 2), generator=rng, dtype=torch.uint8)
    s = torch.randint(120, 129, (n, k // 32), generator=rng, dtype=torch.uint8)
    expected = ((a.float() @ unpack(q, s).T) * 0.75).to(dtype)
    with torch.xpu.stream(torch.xpu.Stream()):
        b, scale = packed(q, s)
        g = torch.tensor([0.75], device="xpu")
        ids = pk.get_fp4_solutions(m, n, k, dtype, dtype)
        assert ids
        for solution in (-1, *ids):
            got = pk.mul_mxfp4_a16(a.to("xpu"), b, scale, g, m, n, k, solution)
            assert got.dtype == dtype and got.shape == (m, n)
            torch.testing.assert_close(got.cpu(), expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("m", [1, 32, 128])
def test_e8m0_extremes_and_both_zeros(m):
    q = torch.zeros((256, 16), dtype=torch.uint8)
    q[:, 0] = 0x81  # +0.5 and -0
    s = torch.arange(256).byte().view(256, 1)
    w, scale = packed(q, s)
    a = torch.ones((m, 32), dtype=torch.bfloat16, device="xpu")
    y = pk.mul_mxfp4_a16(a, w, scale, torch.ones(1, device="xpu"), m, 256, 32, -1)
    ref = torch.exp2(torch.arange(255).float() - 128).bfloat16()
    torch.testing.assert_close(y.cpu()[:, :255], ref.expand(m, -1), rtol=0, atol=0)
    assert y[:, 255].isnan().all()


@pytest.mark.parametrize("m", [1, 4, 7, 16, 17, 33, 512])
def test_mxfp8_finite_codes_and_subnormals(rng, m):
    n, k = 64, 128
    u = torch.arange(n * k).byte().view(n, k)
    u[(u & 127) == 127] = 0
    w = u.view(torch.float8_e4m3fn)
    s = torch.randint(114, 120, (n, k // 32), generator=rng, dtype=torch.uint8)
    x = torch.randn((m, k), generator=rng).bfloat16()
    expected = (
        x.float() @ (w.float() * torch.exp2(s.float() - 127).repeat_interleave(32, 1)).T
    ).bfloat16()
    b, scales = pk.repack_mxfp8(w.to("xpu"), s.to("xpu"))
    y = pk.mul_mxfp8_a16(x.to("xpu"), b, scales)
    torch.testing.assert_close(y.cpu(), expected, rtol=0.01, atol=0.001)


def test_mxfp8_scale_limits():
    w = torch.zeros(32, 32, dtype=torch.uint8)
    w[:, 0] = 1
    w[1::2, 0] = 0xFE
    s = torch.tensor([10, 246], dtype=torch.uint8).repeat(16, 1).reshape(-1, 1)
    x = torch.ones(1, 32, dtype=torch.bfloat16, device="xpu")
    w = w.view(torch.float8_e4m3fn)
    y = pk.mul_mxfp8_a16(x, *pk.repack_mxfp8(w.to("xpu"), s.to("xpu")))
    ref = (w[:, 0].float() * torch.exp2(s.flatten().float() - 127)).bfloat16()
    torch.testing.assert_close(y.cpu()[0], ref, rtol=0, atol=0)
    for bad in (0, 9, 247, 255):
        with pytest.raises(ValueError, match="E8M0"):
            pk.repack_mxfp8(w.to("xpu"), torch.full_like(s, bad, device="xpu"))
    w.view(torch.uint8)[0, 0] = 127
    with pytest.raises(ValueError, match="E4M3FN"):
        pk.repack_mxfp8(w.to("xpu"), s.to("xpu"))


def test_invalid_arguments():
    a = torch.ones(1, 32, dtype=torch.bfloat16, device="xpu")
    b = torch.zeros(32, 4, dtype=torch.int32, device="xpu")
    s = torch.full((32, 1), 127, dtype=torch.uint8, device="xpu")
    g = torch.ones(1, device="xpu")
    with pytest.raises(RuntimeError):
        pk.repack_mxfp4(b.byte(), 32, 32)
    with pytest.raises(RuntimeError):
        pk.repack_mxfp4(b, 32, 31)
    with pytest.raises(RuntimeError):
        pk.process_mxfp4_scales(s, 32, 64)
    w, scales = pk.repack_mxfp4(b, 32, 32), pk.process_mxfp4_scales(s, 32, 32)
    for t in (g.cpu(), g.bfloat16(), g.expand(2)):
        with pytest.raises(RuntimeError):
            pk.mul_mxfp4_a16(a, w, scales, t, 1, 32, 32, -1)
    with pytest.raises(RuntimeError):
        pk.mul_mxfp4_a16(a, w, scales, g, 1, 32, 32, 99)
