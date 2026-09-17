from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.parameter import ModelWeightParameter

from .library_ops import gemm_fxp
from .config import ACC_MODE_INT, get_runtime_config
from .warmup import warmup_gemm, warmup_rms_norm

logger = logging.getLogger("fxpr_vllm")


class FixedPointConfig(QuantizationConfig):
    def __init__(self) -> None:
        pass

    def __repr__(self) -> str:
        return "FixedPointConfig()"

    @classmethod
    def get_name(cls) -> str:
        return "fixedpoint"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FixedPointConfig":
        return cls()

    def get_quant_method(
        self,
        layer: nn.Module,
        prefix: str,
    ) -> "QuantizeMethodBase | None":
        if isinstance(layer, LinearBase):
            return FixedPointLinearMethod(self)
        # ParallelLMHead subclasses this. cuBLAS picks GEMV at M=1 and GEMM at
        # M>=2, which flips tokens on Blackwell; gemm_fxp stays batch-invariant.
        # On by default; opt out via FXPR_DISABLE_LM_HEAD to use vLLM's default.
        if isinstance(layer, VocabParallelEmbedding):
            if get_runtime_config().enable_lm_head:
                return FixedPointEmbeddingMethod(self)
            return None
        return None

    def get_scaled_act_names(self) -> list[str]:
        return []


def _maybe_transform_weight(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None:
    """Quantise a weight once at load under FXPR_GPU_INVARIANCE instead of on
    every forward. Returns (int8 weight, scales) for the integer accumulator, the
    scale table for the grid accumulator, or None when the mode is off."""
    cfg = get_runtime_config()
    if not cfg.gpu_invariance:
        return None
    if cfg.fxp_acc_mode == ACC_MODE_INT:
        # the dtype changes, so this returns a new tensor for the caller to rebind
        from ._triton.gemm import quantise_weight_int8

        return quantise_weight_int8(w)
    from ._triton.gemm import bfp_transform_weight

    _, scales = bfp_transform_weight(w)
    logger.debug("fxpr put weight on integer grid: K=%d N=%d scales=%s",
                 w.shape[0], w.shape[1], tuple(scales.shape))
    return scales


def _prepare_weight(
    method: FixedPointLinearMethod | FixedPointEmbeddingMethod, layer: nn.Module
) -> torch.dtype:
    """Transform layer.weight_native for the invariant mode, record whether a scale
    table exists, and warm gemm_fxp for the result. Returns the activation dtype,
    which an int8 weight no longer carries."""
    act_dtype = layer.weight_native.dtype
    transformed = _maybe_transform_weight(layer.weight_native)
    if isinstance(transformed, tuple):
        # int8 arm: the weight itself is replaced, and it halves in size
        layer.weight_native, scales = transformed
    else:
        scales = transformed
    # inductor rejects a None graph input, so branch on a bool that traces as
    # a constant instead of on the attribute.
    method.prescaled = scales is not None
    if scales is not None:
        layer.weight_bfp_scale = scales
    # warm gemm_fxp now so we don't JIT on first request, passing the scale table
    # so warmup compiles the variant serving runs.
    warmup_gemm(
        layer.weight_native,
        method.fxp_int_bits,
        method.fxp_frac_bits,
        method.fxp_acc_mode,
        scales,
        act_dtype,
    )
    return act_dtype


class FixedPointLinearMethod(QuantizeMethodBase):
    def __init__(self, config: FixedPointConfig) -> None:
        self.config = config
        cfg = get_runtime_config()
        self.fxp_int_bits = cfg.fxp_int_bits
        self.fxp_frac_bits = cfg.fxp_frac_bits
        self.fxp_acc_mode = cfg.fxp_acc_mode

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: Sequence[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:

        weight_loader = extra_weight_attrs.pop("weight_loader")
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        # weight is (out, in); GEMM wants (K, N) = (in, out).
        with torch.no_grad():
            w_t = layer.weight.data.t().contiguous()

        layer.weight_native = w_t
        del layer.weight
        layer.register_parameter("weight", None)

        act_dtype = _prepare_weight(self, layer)
        # warm rms_norm too; one binary per (hidden, dtype) covers all batches.
        # An int8 weight's dtype isn't what the norm runs on, so use act_dtype.
        K = layer.weight_native.shape[0]
        warmup_rms_norm(K, act_dtype, layer.weight_native.device)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # the scale table only exists when prescaled is set
        if not self.prescaled:
            return gemm_fxp(
                x,
                layer.weight_native,
                bias,
                self.fxp_int_bits,
                self.fxp_frac_bits,
                self.fxp_acc_mode,
            )
        return gemm_fxp(
            x,
            layer.weight_native,
            bias,
            self.fxp_int_bits,
            self.fxp_frac_bits,
            self.fxp_acc_mode,
            layer.weight_bfp_scale,
        )


class FixedPointEmbeddingMethod(QuantizeMethodBase):
    """Quant method for VocabParallelEmbedding / ParallelLMHead.

    Embedding lookups stay on F.embedding; only the lm_head matmul uses gemm_fxp.
    """

    def __init__(self, config: FixedPointConfig) -> None:
        self.config = config
        cfg = get_runtime_config()
        self.fxp_int_bits = cfg.fxp_int_bits
        self.fxp_frac_bits = cfg.fxp_frac_bits
        self.fxp_acc_mode = cfg.fxp_acc_mode

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: Sequence[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        # plain Parameter is fine; the loader ignores ModelWeightParameter dims.
        weight = nn.Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        # keep weight for F.embedding; weight_native is its transpose for the
        # lm_head matmul.
        with torch.no_grad():
            layer.weight_native = layer.weight.data.t().contiguous()

        # weight_native is a separate copy from layer.weight, so putting it on
        # the integer grid leaves the embedding lookup untouched.
        _prepare_weight(self, layer)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # the scale table only exists when prescaled is set
        if not self.prescaled:
            return gemm_fxp(
                x,
                layer.weight_native,
                bias,
                self.fxp_int_bits,
                self.fxp_frac_bits,
                self.fxp_acc_mode,
            )
        return gemm_fxp(
            x,
            layer.weight_native,
            bias,
            self.fxp_int_bits,
            self.fxp_frac_bits,
            self.fxp_acc_mode,
            layer.weight_bfp_scale,
        )

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(input_, layer.weight)
