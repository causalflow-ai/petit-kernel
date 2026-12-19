"""Check both XPU routing interfaces against unpacked CPU weights."""

import secrets

import pytest
import torch
from moe_test_utils import build_padded_sorted_routing

import petit_kernel as petit

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or not hasattr(petit.ops, "fused_moe_mxfp4_topk"),
    reason="requires a Petit XPU build and XPU device",
)
LAYOUT = petit.MoeKernelLayout.native_mxfp4


@pytest.fixture
def rng():
    seed = secrets.randbits(31)
    print("MXFP4 MoE seed", seed)
    return torch.Generator().manual_seed(seed)


def _weight(experts, rows, width, rng):
    data = torch.randint(
        256, (experts, rows, width // 2), generator=rng, dtype=torch.uint8
    )
    scale = torch.randint(
        119, 124, (experts, rows, width // 32), generator=rng, dtype=torch.uint8
    )
    # Decode directly from the original bytes, independently of Petit packing.
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    values = lut[(codes & 7).long()] * torch.where(codes >= 8, -1, 1)
    ref = values * (2.0 ** (scale.float() - 127)).repeat_interleave(32, -1)
    w, s = petit.repack_moe_kernel_layout(data.xpu(), scale.xpu(), layout=LAYOUT)
    assert w.shape == data.shape and s.shape == scale.shape
    return w, s, ref


def _reference(x, w13, w2, ids, coeff, openai, b13=None, b2=None):
    out = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(w2.size(0)):
        tokens, slots = torch.where(ids == expert)
        g, u = (x[tokens].float() @ w13[expert].T).chunk(2, dim=1)
        if b13 is not None:
            g = g + b13[expert, 0]
            u = u + b13[expert, 1]
        if openai:
            g = g.clamp(max=7)
            mid = g * torch.sigmoid(1.702 * g) * (u.clamp(-7, 7) + 1)
        else:
            mid = torch.nn.functional.silu(g) * u
        down = mid.bfloat16().float() @ w2[expert].T
        if b2 is not None:
            down += b2[expert]
        out.index_add_(0, tokens, down * coeff[tokens, slots, None])
    return out.bfloat16()


@pytest.mark.parametrize("sorted_routes", [False, True])
@pytest.mark.parametrize(
    "tokens,dim,inter,experts,topk",
    [
        (1, 128, 256, 7, 4),
        (8, 256, 128, 9, 7),
        (17, 384, 128, 13, 9),
        (97, 128, 384, 6, 3),
        (257, 128, 128, 3, 1),
    ],
)
def test_fused_moe_mxfp4(rng, sorted_routes, tokens, dim, inter, experts, topk):
    x = torch.randn(tokens, dim, generator=rng).bfloat16()
    w13, s13, ref13 = _weight(experts, 2 * inter, dim, rng)
    w2, s2, ref2 = _weight(experts, dim, inter, rng)
    ids = torch.rand(tokens, experts, generator=rng).topk(topk).indices
    coeff = torch.rand(tokens, topk, generator=rng).softmax(dim=1)
    b13 = b2 = bias13 = bias2 = None
    out = torch.full_like(x, torch.nan, device="xpu")
    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(stream):
        if sorted_routes:
            if tokens != 1:
                b13 = (torch.randn(experts, 2, inter, generator=rng) * 4).bfloat16()
                b2 = torch.randn(experts, dim, generator=rng).bfloat16()
                bias13 = petit.repack_moe_kernel_layout(b13.xpu(), layout=LAYOUT)
                bias2 = petit.repack_moe_kernel_layout(b2.xpu(), layout=LAYOUT)
            routes = build_padded_sorted_routing(ids.xpu(), coeff.xpu(), experts)
            got = petit.fused_moe_bf16_mxfp4(
                x.xpu(),
                w13,
                w2,
                *routes,
                topk,
                s13,
                s2.flatten(1),
                out=out,
                w13_bias=bias13,
                w2_bias=bias2,
            )
        else:
            routes = ids.int() if tokens < 16 else ids
            got = petit.fused_moe_mxfp4_topk(
                x.xpu(), w13, w2, routes.xpu(), coeff.xpu(), s13, s2, out=out
            )
        assert got.data_ptr() == out.data_ptr()
        result = got.cpu()
    expected = _reference(x, ref13, ref2, ids, coeff, sorted_routes, b13, b2)
    torch.testing.assert_close(result, expected, rtol=0.02, atol=0.02)
    rel = (result.float() - expected.float()).norm() / expected.float().norm()
    assert rel <= 0.001, rel


def test_duplicate_dynamic_ids_and_invalid_route(rng):
    # A repeated expert must produce a separate row for each route.
    w13, s13, ref13 = _weight(2, 192, 32, rng)
    w2, s2, ref2 = _weight(2, 32, 96, rng)
    x = torch.randn(3, 32, generator=rng).bfloat16()
    ids = torch.tensor([[0, 0], [1, 1], [0, 1]])
    coeff = torch.rand(3, 2, generator=rng)
    expected = _reference(x, ref13, ref2, ids, coeff, False)
    ids[1, 1] = 2**32
    got = petit.fused_moe_mxfp4_topk(
        x.xpu(), w13, w2, ids.xpu(), coeff.xpu(), s13, s2
    ).cpu()
    assert torch.isnan(got[1]).all()
    torch.testing.assert_close(got[[0, 2]], expected[[0, 2]], rtol=0.02, atol=0.02)


def test_nonlocal_routes_and_padding(rng):
    w13, s13, _ = _weight(2, 256, 128, rng)
    w2, s2, _ = _weight(2, 128, 128, rng)
    x = torch.randn(2, 128, device="xpu", dtype=torch.bfloat16)
    ids = torch.tensor([[0], [1]], device="xpu")
    routes = build_padded_sorted_routing(ids, ids.float() + 1, 2)
    # 32 valid positions for the first expert, no local routes for token 1.
    routes[-1][0] = 32
    got = petit.fused_moe_bf16_mxfp4(x, w13, w2, *routes, 1, s13, s2)
    assert got[0].isfinite().all() and got[0].count_nonzero()
    assert not got[1].count_nonzero()
    with pytest.raises(RuntimeError):
        petit.fused_moe_mxfp4_topk(x, w13, w2, ids, ids.float(), s13, s2.view(-1))


def test_storage_contract(rng):
    w13, s13, _ = _weight(1, 256, 128, rng)
    w2, s2, _ = _weight(1, 128, 128, rng)
    x = torch.ones(1, 128, device="xpu", dtype=torch.bfloat16)
    ids = torch.zeros(1, 1, device="xpu", dtype=torch.int32)
    args = (w13, w2, ids, ids.float() + 1, s13, s2)
    out = torch.empty_like(x)
    version = out._version
    petit.fused_moe_mxfp4_topk(x, *args, out=out)
    assert out._version > version
    with pytest.raises(RuntimeError):
        petit.fused_moe_mxfp4_topk(x, *args, out=x)
    with pytest.raises(RuntimeError):
        petit.fused_moe_mxfp4_topk(x._neg_view(), *args)
    with pytest.raises(RuntimeError):
        offset = torch.empty(129, device="xpu", dtype=x.dtype)[1:].view_as(x)
        petit.fused_moe_mxfp4_topk(offset, *args)


def test_first_pair_rounding():
    # Both experts see gate=up=1. The first down projection is identity
    # on column zero, the other multiplies by 1.5. These positive weights
    # put the two possible FP32 contractions on opposite sides of a BF16 tie.
    def diagonal(rows, codes):
        data = torch.zeros(2, rows, 16, dtype=torch.uint8)
        data[:, :, 0] = torch.tensor(codes).view(2, 1)
        scales = torch.full((2, rows, 1), 127, dtype=torch.uint8)
        return petit.repack_moe_kernel_layout(data.xpu(), scales.xpu(), layout=LAYOUT)

    w13, s13 = diagonal(64, [2, 2])
    w2, s2 = diagonal(32, [2, 3])
    x = torch.ones(1, 32, device="xpu", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]], device="xpu")
    a = torch.tensor(0.187166, dtype=torch.float32)
    b = 1 - a
    coeff = torch.stack((a, b)).view(1, 2).xpu()
    got = petit.fused_moe_mxfp4_topk(x, w13, w2, ids, coeff, s13, s2)
    v = torch.nn.functional.silu(torch.tensor(1.0)).bfloat16().float()
    expected = (a.double() * v + b * (1.5 * v)).float().bfloat16()
    other = (a * v + b.double() * (1.5 * v)).float().bfloat16()
    assert expected != other
    assert torch.equal(got.cpu(), expected.expand_as(got))


def test_reject_cpu_weight_layout():
    # A host-side ROCm permutation would have the right shape but wrong bytes.
    with pytest.raises(ValueError, match="XPU"):
        petit.repack_moe_kernel_layout(
            torch.zeros(256, 128, dtype=torch.uint8),
            torch.zeros(256, 8, dtype=torch.uint8),
            layout=LAYOUT,
        )
