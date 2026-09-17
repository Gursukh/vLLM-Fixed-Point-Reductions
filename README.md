# Fixed-Point Reductions for vLLM

A drop-in plugin that makes vLLM's floating-point reductions bitwise
reproducible. The trick is simple: cast to a signed fixed-point integer before
reducing, accumulate in integer space, then cast back. Integer addition is
associative and commutative, so the result stops depending on how the reduction
is split across SMs, warps, or KV splits. You get the same logits regardless of
batch composition, tensor-parallel degree, or kernel tiling - the usual causes
of run-to-run drift in LLM inference.

The plugin swaps out the reductions that affect determinism - the GEMMs
(including the LM head), RMSNorm, and attention - for fixed-point variants, and
registers them with vLLM through its standard quantization and attention
backend hooks.

## Installation

```bash
pip install git+https://github.com/Gursukh/Fixed-Point-Reductions-For-vLLM.git
```

Requirements: Python >= 3.12, `torch>=2.6`, `triton>=3.0`, and `vllm==0.20.2`.
The fixed-point GEMM uses tensor cores and needs compute capability sm_75+
(Turing) for fp16; the bf16 and fp32 paths also need sm_80+ (Ampere).

## Usage

```python
from vllm import LLM

llm = LLM(
    model=...,
    quantization="fixedpoint",
    attention_backend="CUSTOM",
)
```

Registration happens automatically through the `vllm.general_plugins` entry
point, so there's no init call to make. Setting `quantization` picks the
fixed-point quant config (which routes the GEMMs and LM head), and
`attention_backend="CUSTOM"` picks the deterministic attention backend. The
RMSNorm patch is applied at registration time and is on by default.

### Configuration

Everything is configured through environment variables, read once at process
start; see [`config.py`](fxpr_vllm/config.py). The defaults are fully
deterministic out of the box.

| Variable                         | Default | Allowed       | Effect |
| -------------------------------- | ------- | ------------- | ------ |
| `FXPR_ACC_TYPE`                  | `int`   | `int`/`float` | Accumulator strategy. `int` sums quantised partials in integer registers. `float` sums them on the fp32 integer grid (mantissa-as-int): partials are rounded onto the grid and added in plain fp32, which is exact -- and therefore order-free -- while sums stay in budget. |
| `FXPR_INT_BITS`                  | `32`    | `16`/`32`/`64`| Width of the integer accumulator. Ignored (capped to `24`, the fp32 significand) when `FXPR_ACC_TYPE=float`. |
| `FXPR_FRAC_BITS`                 | `16` (int) / `8` (float) | `8`/`16`/`32` | Fractional bits in the Q-format. More bits trade dynamic range for finer resolution. Must stay below `FXPR_INT_BITS` (below 24 in float mode). |
| `FXPR_DISABLE_RMS_NORM`          | unset   | `1`           | Skip the `DeterministicRMSNorm` patch and keep vLLM's stock RMSNorm. |
| `FXPR_DISABLE_LM_HEAD`           | unset   | `1`           | Skip the fixed-point LM-head matmul. |
| `FXPR_DISABLE_ATTENTION_WARMUP`  | unset   | `1`           | Skip autotuning warmup for the attention kernels. |
| `FXPR_ENABLE_ATTENTION_AUTOTUNE` | unset   | `1`           | Opt in to measuring the attention launch config (`BLOCK_M`/`num_warps`/`num_stages`) per shape instead of using the fixed heuristic. |
| `FXPR_DISABLE_GEMM_WARMUP`       | unset   | `1`           | Skip autotuning warmup for the GEMM kernels. |
| `FXPR_DISABLE_RMS_NORM_WARMUP`   | unset   | `1`           | Skip autotuning warmup for the RMSNorm kernels. |

The `int_bits` / `frac_bits` pair sets the representable range. Q16.16 (that is,
`FXPR_FRAC_BITS=16` in a 32-bit accumulator) covers roughly +/-32K in the
original units before it saturates. Bump `FXPR_INT_BITS` to 64 if your
activations have a wider distribution.

In float mode the budget is the fp32 significand: 1 sign bit + `22 - f` whole
bits + `f` fractional bits, so the representable range is `+-2^(22 - f)` in the
original units (each partial clamps there deterministically). The accumulated
sum must additionally stay under `2^(23 - f)`; past that fp32 adds start
rounding and batch invariance silently degrades rather than saturating, so size
`FXPR_FRAC_BITS` for the largest full reduction. Float mode therefore defaults
to `FXPR_FRAC_BITS=8` (range `+-16K`, the validated setting; `16` would leave
only `+-64`), and attention needs `f + log2(max_ctx) <= 22`. The payoff of
float mode is that no integer path is needed anywhere: split-K and split-KV
combine with plain fp32 atomic adds (exact on grid values), and the inner loops
skip the int/float conversions.

## Module layout

```
fxpr_vllm/
  _lib.py                torch.library schemas + CUDA impls (dispatch to Triton)
  library_ops.py         register_fake meta impls for Dynamo, plus op aliases
  register.py            vLLM plugin entry point
  monkey_patches.py      patches for the parts vLLM doesn't expose cleanly
  config.py              environment-variable runtime configuration
  warmup.py              autotuning warmup for the Triton kernels
  quantisation_config.py fixedpoint quant config (GEMM + LM head)
  attention_backend.py   CUSTOM attention backend
  rms_norm.py            DeterministicRMSNorm module
  _triton/
    fxp.py               float <-> fixed device helpers (rint, clamp, cast)
    casts.py             float_to_fixed / fixed_to_float
    rms_norm.py          RMSNorm + fused-residual variant
    gemm.py              tensor-core GEMM with fixed-point inter-tile accumulation
    attention.py         unified prefill + decode, paged KV, split-K
```

## Tests

```bash
pytest
```

The suite lives in `fxpr_vllm/_tests/` (the pytest `testpaths`) and needs CUDA.
The bf16/fp32 GEMM tests need sm_80+ (Ampere or newer) and skip on older
hardware.
