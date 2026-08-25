"""fp32-grid (mantissa-as-int) quantizer semantics.

The grid quantizer must round half-to-even onto the integer grid via the
magic-constant trick. The exact-tie cases double as the tripwire for compiler
reassociation: if Triton ever folded (v + MAGIC) - MAGIC, ties would round
toward the raw value instead of the even neighbour.
"""

import pytest
import torch

from .fixed_point_helpers import (
    ACC_MODE_FLOAT,
    GRID_INT_BITS,
    requires_cuda,
)

GRID_LIM = 2.0**22


def grid_quantize(x: torch.Tensor, frac_bits: int) -> torch.Tensor:
    """Quantize via the kernel; returns fp32 grid values in scaled units."""
    return torch.ops.fxpr.float_to_fixed(
        x.contiguous(), GRID_INT_BITS, int(frac_bits), ACC_MODE_FLOAT
    )


def grid_quantize_ref(x: torch.Tensor, frac_bits: int) -> torch.Tensor:
    """torch reference: scale, clamp to the magic-RNE window, round half-to-even.
    torch.round is documented round-half-to-even, matching IEEE RNE. The final
    + 0.0 canonicalises -0.0 to +0.0, matching (v + MAGIC) - MAGIC, which can
    never produce a negative zero."""
    scaled = x.to(torch.float32) * (2.0**frac_bits)
    return torch.round(scaled.clamp(-GRID_LIM, GRID_LIM)) + 0.0


def assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == torch.float32 and b.dtype == torch.float32
    assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (
        f"bit mismatch: {a.tolist()} vs {b.tolist()}"
    )


@requires_cuda
@pytest.mark.parametrize("frac_bits", [8, 11, 16])
def test_grid_cast_ties_round_to_even(frac_bits):
    # (k + 0.5) * 2^-f is exactly representable, so the scaled value is an
    # exact tie; RNE must land on the even neighbour for both parities.
    inv = 2.0 ** -frac_bits
    ks = torch.tensor([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 100, 101])
    x = ((ks + 0.5) * inv).to(torch.float32).cuda()

    got = grid_quantize(x, frac_bits)
    ref = grid_quantize_ref(x, frac_bits)
    assert_bitwise_equal(got, ref)
    # Every result must be even (the tie went to even, not away from zero).
    assert torch.all(got % 2 == 0), got.tolist()


@requires_cuda
@pytest.mark.parametrize("frac_bits", [8, 11])
def test_grid_cast_just_above_tie(frac_bits):
    inv = 2.0 ** -frac_bits
    base = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5], dtype=torch.float32) * inv
    x = torch.nextafter(
        base, torch.full_like(base, torch.inf) * torch.sign(base)
    ).cuda()

    got = grid_quantize(x, frac_bits)
    ref = grid_quantize_ref(x.cpu(), frac_bits).cuda()
    assert_bitwise_equal(got, ref)


@requires_cuda
@pytest.mark.parametrize("frac_bits", [8, 16])
def test_grid_cast_saturates_at_grid_lim(frac_bits):
    lim_real = 2.0 ** (22 - frac_bits)
    x = torch.tensor(
        [lim_real, -lim_real, lim_real * 2, -lim_real * 2, 1e30, -1e30],
        device="cuda",
        dtype=torch.float32,
    )
    got = grid_quantize(x, frac_bits)
    expected = torch.tensor(
        [GRID_LIM, -GRID_LIM, GRID_LIM, -GRID_LIM, GRID_LIM, -GRID_LIM],
        device="cuda",
        dtype=torch.float32,
    )
    assert_bitwise_equal(got, expected)


@requires_cuda
def test_grid_cast_zero_tiny_and_sweep():
    frac_bits = 8
    g = torch.Generator(device="cuda").manual_seed(0)
    sweep = torch.randn(4096, device="cuda", generator=g) * 100.0
    x = torch.cat(
        [
            torch.tensor(
                [0.0, -0.0, 2.0**-20, -(2.0**-20), 1.0, -1.0],
                device="cuda",
            ),
            sweep,
        ]
    )
    got = grid_quantize(x, frac_bits)
    ref = grid_quantize_ref(x, frac_bits)
    assert_bitwise_equal(got, ref)


@requires_cuda
def test_grid_cast_nan_is_deterministic_and_finite():
    # The int path maps NaN to 0 via cvt.rni.sat; the grid clamp maps it to a
    # clamp bound (PTX min/max return the non-NaN operand). Either way no NaN
    # may reach the accumulator, and the result must be run-to-run stable.
    x = torch.tensor([float("nan"), 1.0, float("nan")], device="cuda")
    runs = [grid_quantize(x, 8) for _ in range(3)]
    assert torch.isfinite(runs[0]).all(), runs[0].tolist()
    for r in runs[1:]:
        assert_bitwise_equal(runs[0], r)


@requires_cuda
@pytest.mark.parametrize("frac_bits", [8, 11])
def test_grid_cast_round_trip_on_grid(frac_bits):
    # Values already on the grid must quantize to themselves (scaled) and
    # dequantize back bit-exactly.
    inv = 2.0 ** -frac_bits
    k = torch.tensor(
        [0, 1, -1, 37, -53, 512, -1024, 4095, -777], device="cuda"
    ).to(torch.float32)
    x = k * inv

    q = grid_quantize(x, frac_bits)
    assert_bitwise_equal(q, k)

    back = torch.ops.fxpr.fixed_to_float(q, 32, frac_bits, ACC_MODE_FLOAT)
    assert_bitwise_equal(back, x)


@requires_cuda
def test_grid_sum_permutation_invariant():
    # Grid values within budget sum exactly in fp32, so any summation order is
    # bit-identical and matches the int64 ground truth.
    frac_bits = 8
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(1024, device="cuda", generator=g) * 4.0
    q = grid_quantize(x, frac_bits)

    ground_truth = float(q.to(torch.int64).sum().item())
    base = q.sum(dtype=torch.float32)
    for seed in range(3):
        perm = torch.randperm(q.numel(), generator=g, device="cuda")
        permuted = q[perm].sum(dtype=torch.float32)
        assert_bitwise_equal(base.reshape(1), permuted.reshape(1))
    assert base.item() == ground_truth
