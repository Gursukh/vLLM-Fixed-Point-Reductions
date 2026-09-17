"""FXPR_ACC_TYPE / FXPR_INT_BITS / FXPR_FRAC_BITS parsing. No GPU needed."""

import pytest

from fxpr_vllm.config import (
    ACC_MODE_FLOAT,
    ACC_MODE_INT,
    DEFAULT_FLOAT_FRAC_BITS,
    DEFAULT_FXP_FRAC_BITS,
    DEFAULT_FXP_INT_BITS,
    FLOAT_ACC_INT_BITS,
    load_runtime_config,
)


def _load(monkeypatch, **env):
    for var in ("FXPR_ACC_TYPE", "FXPR_INT_BITS", "FXPR_FRAC_BITS"):
        monkeypatch.delenv(var, raising=False)
    for var, val in env.items():
        monkeypatch.setenv(var, val)
    return load_runtime_config()


def test_default_is_int_mode(monkeypatch):
    cfg = _load(monkeypatch)
    assert cfg.fxp_acc_mode == ACC_MODE_INT
    assert cfg.fxp_int_bits == DEFAULT_FXP_INT_BITS
    assert cfg.fxp_frac_bits == DEFAULT_FXP_FRAC_BITS


def test_float_mode_caps_int_bits(monkeypatch):
    cfg = _load(monkeypatch, FXPR_ACC_TYPE="float")
    assert cfg.fxp_acc_mode == ACC_MODE_FLOAT
    assert cfg.fxp_int_bits == FLOAT_ACC_INT_BITS
    # Float mode has its own frac default (24-bit grid budget), 8 not 16.
    assert cfg.fxp_frac_bits == DEFAULT_FLOAT_FRAC_BITS == 8


def test_float_mode_explicit_frac_wins(monkeypatch):
    cfg = _load(monkeypatch, FXPR_ACC_TYPE="float", FXPR_FRAC_BITS="11")
    assert cfg.fxp_frac_bits == 11


def test_float_mode_overrides_explicit_int_bits(monkeypatch):
    cfg = _load(monkeypatch, FXPR_ACC_TYPE="float", FXPR_INT_BITS="64")
    assert cfg.fxp_int_bits == FLOAT_ACC_INT_BITS


def test_float_mode_frac_bits_validated_against_24(monkeypatch):
    cfg = _load(monkeypatch, FXPR_ACC_TYPE="float", FXPR_FRAC_BITS="8")
    assert cfg.fxp_frac_bits == 8
    # 30 fits int mode's default 32-bit width but not the 24-bit grid budget;
    # the fallback is float mode's own default.
    cfg = _load(monkeypatch, FXPR_ACC_TYPE="float", FXPR_FRAC_BITS="30")
    assert cfg.fxp_frac_bits == DEFAULT_FLOAT_FRAC_BITS


def test_garbage_acc_type_falls_back_to_int(monkeypatch):
    cfg = _load(monkeypatch, FXPR_ACC_TYPE="grid")
    assert cfg.fxp_acc_mode == ACC_MODE_INT
    assert cfg.fxp_int_bits == DEFAULT_FXP_INT_BITS


def test_int_mode_rejects_24_bits(monkeypatch):
    # int24 is not a machine type; only FXPR_ACC_TYPE=float selects the 24-bit
    # fp32 grid. A width of 24 in int mode falls back to the default.
    cfg = _load(monkeypatch, FXPR_INT_BITS="24")
    assert cfg.fxp_acc_mode == ACC_MODE_INT
    assert cfg.fxp_int_bits == DEFAULT_FXP_INT_BITS


@pytest.mark.parametrize("bits", ["16", "32", "64"])
def test_int_mode_widths_unchanged(monkeypatch, bits):
    cfg = _load(monkeypatch, FXPR_INT_BITS=bits)
    assert cfg.fxp_acc_mode == ACC_MODE_INT
    assert cfg.fxp_int_bits == int(bits)
