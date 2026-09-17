"""Float to/from signed fixed-point helpers shared by every kernel.

Two accumulator strategies share one interface, selected by acc_mode:

- ACC_MODE_INT: float_to_fixed scales, rounds half-to-even, clamps, and casts
  in a single PTX cvt.rni.sat for int16/int32. int64 has no .sat, so it clamps
  in float first. Sums run in the integer dtype.
- ACC_MODE_FLOAT (fp32 grid, mantissa-as-int): the scaled partial is clamped to
  +-2^22 and rounded half-to-even onto the *integer grid* via the magic-constant
  trick, but stays an fp32 value in scaled units. fp32 addition of such
  integer-valued floats is exact -- hence associative and order-free -- while
  every intermediate sum stays below 2^23 in scaled units. Two independent
  budgets: each quantised partial is clamped to +-2^22 (magic-RNE validity, one
  spare bit under the accumulator limit); the accumulated sum must stay < 2^23,
  i.e. |full sum| < 2^(23 - frac_bits) in real units. Exceeding the second
  budget does NOT saturate: fp32 adds start rounding and order-dependence
  returns silently, so frac_bits must be sized for the largest full reduction.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..config import ACC_MODE_FLOAT, ACC_MODE_INT


_INT_DTYPE_BY_BITS = {
    16: tl.int16,
    32: tl.int32,
    64: tl.int64,
}

_TORCH_INT_DTYPE_BY_BITS = {
    16: torch.int16,
    32: torch.int32,
    64: torch.int64,
}

# fp32-grid constants. GRID_MAGIC sits in the [2^23, 2^24) binade where ulp = 1,
# so for |v| <= 2^22 the add (v + GRID_MAGIC) rounds v to the nearest integer
# (ties to even, IEEE-defined) and the subtract is exact. The 1.5 factor makes
# the valid window symmetric, which is why the clamp is +-GRID_LIM = +-2^22.
# GRID_MAGIC is read inside @triton.jit, which requires a tl.constexpr global;
# GRID_LIM reaches kernels through the QMIN/QMAX constexpr args.
GRID_MAGIC = tl.constexpr(1.5 * 2.0**23)
GRID_LIM = 2.0**22

# Cache derived constants keyed by (int_bits, frac_bits, acc_mode). Launchers
# hit this once per layer per step, so keep it off the CPU hot path.
_CONSTANTS_CACHE: dict[tuple[int, int, int], tuple] = {}


def exp2_saturating(n: int) -> float:
    """2.0 ** n for any int n, saturating instead of raising.

    Benchmarks sweep arbitrary frac_bits. ldexp underflows to 0.0 silently but
    raises OverflowError past ~1023, so clamp that tail to inf. The numerics are
    junk out there, but the kernel still launches and times.
    """
    try:
        return math.ldexp(1.0, n)
    except OverflowError:
        return math.inf


def fxp_constants(int_bits: int, frac_bits: int, acc_mode: int = ACC_MODE_INT):
    key = (int_bits, frac_bits, acc_mode)
    cached = _CONSTANTS_CACHE.get(key)
    if cached is not None:
        return cached
    # frac_bits is left unbounded so benchmarks can sweep arbitrary formats.
    # exp2_saturating handles negative and >=64 exponents that `1 << frac_bits`
    # would reject, saturating extremes to inf/0.
    scale = exp2_saturating(frac_bits)
    inv_scale = exp2_saturating(-frac_bits)
    if acc_mode == ACC_MODE_FLOAT:
        # fp32-grid mode ignores int_bits: the format budget is the 24-bit fp32
        # significand, and the clamp is the magic-RNE window +-2^22.
        result = (
            scale,
            inv_scale,
            -GRID_LIM,
            GRID_LIM,
            tl.float32,
            torch.float32,
        )
        _CONSTANTS_CACHE[key] = result
        return result
    if int_bits not in _INT_DTYPE_BY_BITS:
        raise ValueError(f"int_bits must be 16/32/64, got {int_bits}")
    qmax_i = (1 << (int_bits - 1)) - 1
    qmin_i = -(1 << (int_bits - 1))
    result = (
        scale,
        inv_scale,
        float(qmin_i),
        float(qmax_i),
        _INT_DTYPE_BY_BITS[int_bits],
        _TORCH_INT_DTYPE_BY_BITS[int_bits],
    )
    _CONSTANTS_CACHE[key] = result
    return result


@triton.jit
def _cvt_rni_sat_s32_f32(x):
    return tl.inline_asm_elementwise(
        "cvt.rni.sat.s32.f32 $0, $1;",
        "=r,r",
        [x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cvt_rni_sat_s16_f32(x):
    return tl.inline_asm_elementwise(
        "cvt.rni.sat.s16.f32 $0, $1;",
        "=h,r",
        [x],
        dtype=tl.int16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cvt_rni_s64_f32(x):
    return tl.inline_asm_elementwise(
        "cvt.rni.s64.f32 $0, $1;",
        "=l,r",
        [x],
        dtype=tl.int64,
        is_pure=True,
        pack=1,
    )


@triton.jit
def float_to_fixed(
    x,
    SCALE: tl.constexpr,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    return fixed_from_scaled(x.to(tl.float32) * SCALE, QMIN, QMAX, INT_DTYPE)


@triton.jit
def fixed_from_scaled(
    scaled,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    if INT_DTYPE == tl.float32:
        # fp32 grid: clamp to the magic-RNE window (QMIN/QMAX = -/+2^22), then
        # round half-to-even onto the integer grid. The result stays fp32 in
        # scaled units; plain fp32 adds of these values are exact. The add/sub
        # pair must not be reassociated -- Triton lowers fp32 adds to add.rn.f32
        # without fast-math, and the tie tests in test_grid_cast.py guard it.
        clamped = tl.minimum(tl.maximum(scaled, QMIN), QMAX)
        return (clamped + GRID_MAGIC) - GRID_MAGIC
    elif INT_DTYPE == tl.int32:
        return _cvt_rni_sat_s32_f32(scaled)
    elif INT_DTYPE == tl.int16:
        return _cvt_rni_sat_s16_f32(scaled)
    else:
        # int64 has no .sat for s64.f32, so clamp in float first.
        clamped = tl.minimum(tl.maximum(scaled, QMIN), QMAX)
        return _cvt_rni_s64_f32(clamped)


@triton.jit
def fixed_to_float(x, INV_SCALE: tl.constexpr):
    return x.to(tl.float32) * INV_SCALE


# ---- Cross-GPU invariance ----
# tl.dot's fp32 accumulation order differs across architectures, so these give
# the dot integer operands, whose sum stays exact in fp32 while |sum| <= 2^24.
# Needs 2*BFP_BITS + log2(BLOCK_K) <= 24 and BFP_BITS within the operand dtype's
# significand (bf16 8, fp16 11); past that bf16 loses exactness with no error.

@triton.jit
def _po2_floor(v):
    """Largest power of two <= v by clearing the mantissa bits. Exact at every
    input, unlike floor(log2)/exp2; v >= 0, so the mask fits a signed int32."""
    return (v.to(tl.int32, bitcast=True) & 0x7F800000).to(tl.float32, bitcast=True)


@triton.jit
def _bfp_scale(amax, LIMIT: tl.constexpr):
    return tl.where(amax > 0, (LIMIT * 0.5) / _po2_floor(amax), 1.0)


@triton.jit
def bfp_operand_rows(x, LIMIT: tl.constexpr):
    """Quantise the left dot operand onto an integer grid with a power-of-two
    scale per row. Per row rather than per tile, since a tile-wide max would tie
    a row's scale to its batch. Returns (tile, scales)."""
    # |x * scale| <= LIMIT because amax / 2^floor(log2 amax) is in [1, 2), so no clamp.
    xf = x.to(tl.float32)
    scale = _bfp_scale(tl.max(tl.abs(xf), axis=1), LIMIT)
    return libdevice.round(xf * scale[:, None]), scale


@triton.jit
def bfp_operand_cols(x, LIMIT: tl.constexpr):
    xf = x.to(tl.float32)
    scale = _bfp_scale(tl.max(tl.abs(xf), axis=0), LIMIT)
    return libdevice.round(xf * scale[None, :]), scale


@triton.jit
def bfp_rescale(partial, sa, sb):
    return partial * ((1.0 / sa)[:, None] * (1.0 / sb)[None, :])


@triton.jit
def bfp_rescale_to_grid(
    partial,
    sa,
    sb,
    SCALE: tl.constexpr,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    INT_DTYPE: tl.constexpr,
):
    # bitwise identical to rescaling then quantising, as every factor is a power of 2
    factor = (SCALE / sa)[:, None] * (1.0 / sb)[None, :]
    return fixed_from_scaled(partial * factor, QMIN, QMAX, INT_DTYPE)
