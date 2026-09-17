import logging
import os
from dataclasses import dataclass

DEFAULT_FXP_INT_BITS = 32
DEFAULT_FXP_FRAC_BITS = 16
# Float mode's 24-bit grid leaves only +-64 of range at f=16, so it defaults to
# f=8 (+-16K). An explicit FXPR_FRAC_BITS still wins.
DEFAULT_FLOAT_FRAC_BITS = 8

# Accumulator strategy. INT quantises partials to integers and sums in
# int16/32/64. FLOAT quantises onto the fp32 integer grid (mantissa-as-int) and
# sums in plain fp32, which is exact while |sum| < 2^23 in scaled units.
ACC_MODE_INT = 0
ACC_MODE_FLOAT = 1
_ACC_TYPE_TO_MODE = {"int": ACC_MODE_INT, "float": ACC_MODE_FLOAT}
# fp32 has a 24-bit significand; float mode's format budget is pinned to it.
FLOAT_ACC_INT_BITS = 24

logger = logging.getLogger("fxpr_vllm")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring malformed %s=%r; using default %d", name, raw, default)
        return default


def _env_flag(name: str) -> bool:
    return os.getenv(name) == "1"


@dataclass(frozen=True)
class FxpRuntimeConfig:
    fxp_int_bits: int = DEFAULT_FXP_INT_BITS
    fxp_frac_bits: int = DEFAULT_FXP_FRAC_BITS
    fxp_acc_mode: int = ACC_MODE_INT
    enable_rms_norm: bool = True
    enable_lm_head: bool = True
    disable_attention_warmup: bool = False
    enable_attention_autotune: bool = False
    gpu_invariance: bool = False
    disable_gemm_warmup: bool = False
    disable_rms_norm_warmup: bool = False


def load_runtime_config() -> FxpRuntimeConfig:
    acc_type = os.getenv("FXPR_ACC_TYPE") or "int"
    if acc_type not in _ACC_TYPE_TO_MODE:
        logger.warning(
            "Invalid FXPR_ACC_TYPE=%r; must be 'int' or 'float'. Using 'int'.",
            acc_type,
        )
        acc_type = "int"
    acc_mode = _ACC_TYPE_TO_MODE[acc_type]

    int_bits = _env_int("FXPR_INT_BITS", DEFAULT_FXP_INT_BITS)
    if acc_mode == ACC_MODE_FLOAT:
        # The fp32 grid has a fixed 24-bit budget; the width knob doesn't apply.
        if os.getenv("FXPR_INT_BITS") not in (None, "", str(FLOAT_ACC_INT_BITS)):
            logger.warning(
                "FXPR_ACC_TYPE=float caps FXPR_INT_BITS to %d (fp32 mantissa "
                "budget); ignoring FXPR_INT_BITS=%d.",
                FLOAT_ACC_INT_BITS,
                int_bits,
            )
        int_bits = FLOAT_ACC_INT_BITS
    elif int_bits not in (16, 32, 64):
        logger.warning(
            "Invalid FXPR_INT_BITS=%d; must be 16/32/64. Using default %d.",
            int_bits,
            DEFAULT_FXP_INT_BITS,
        )
        int_bits = DEFAULT_FXP_INT_BITS
    # Storage width is 16/32/64, but frac_bits is free within that: any value in
    # [1, int_bits) works (need at least the sign bit). This is the accuracy vs
    # range knob.
    default_frac = (
        DEFAULT_FLOAT_FRAC_BITS if acc_mode == ACC_MODE_FLOAT else DEFAULT_FXP_FRAC_BITS
    )
    frac_bits = _env_int("FXPR_FRAC_BITS", default_frac)
    if not (1 <= frac_bits < int_bits):
        logger.warning(
            "Invalid FXPR_FRAC_BITS=%d; must be an integer in [1, %d) for "
            "FXPR_INT_BITS=%d. Using default %d.",
            frac_bits,
            int_bits,
            int_bits,
            default_frac,
        )
        frac_bits = default_frac

    return FxpRuntimeConfig(
        fxp_int_bits=int_bits,
        fxp_frac_bits=frac_bits,
        fxp_acc_mode=acc_mode,
        enable_rms_norm=not _env_flag("FXPR_DISABLE_RMS_NORM"),
        enable_lm_head=not _env_flag("FXPR_DISABLE_LM_HEAD"),
        disable_attention_warmup=_env_flag("FXPR_DISABLE_ATTENTION_WARMUP"),
        enable_attention_autotune=_env_flag("FXPR_ENABLE_ATTENTION_AUTOTUNE"),
        gpu_invariance=_env_flag("FXPR_GPU_INVARIANCE"),
        disable_gemm_warmup=_env_flag("FXPR_DISABLE_GEMM_WARMUP"),
        disable_rms_norm_warmup=_env_flag("FXPR_DISABLE_RMS_NORM_WARMUP"),
    )


_runtime_config: FxpRuntimeConfig | None = None


def get_runtime_config() -> FxpRuntimeConfig:
    global _runtime_config
    if _runtime_config is None:
        _runtime_config = load_runtime_config()
    return _runtime_config
