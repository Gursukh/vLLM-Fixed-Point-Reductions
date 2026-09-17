import dataclasses

import pytest
import torch

import fxpr_vllm  # noqa: F401
from fxpr_vllm._triton import attention

from .fixed_point_helpers import (
    ACC_MODE_FLOAT,
    GRID_ATTN_FRAC,
    GRID_INT_BITS,
    requires_cuda,
    skip_if_dtype_unsupported,
)

_NUM_HEADS = 4
_NUM_KV_HEADS = 2
_HEAD_DIM = 32
_PAGE_SIZE = 16
_SM_SCALE = 1.0 / (_HEAD_DIM**0.5)

_ACC_ARMS = [
    pytest.param((32, 16, 0), id="int32"),
    pytest.param((GRID_INT_BITS, GRID_ATTN_FRAC, ACC_MODE_FLOAT), id="grid"),
]

# (q_lens, seq_lens): decode, prefill, and a prefill chunk batched with decodes
_CASES = [
    pytest.param([1, 1, 1, 1], [200, 168, 232, 144], id="decode"),
    pytest.param([96], [96], id="prefill"),
    pytest.param([64, 1, 1, 1], [64, 200, 168, 232], id="mixed"),
]


def _build(q_lens, seq_lens, dtype, window=0):
    g = torch.Generator(device="cuda").manual_seed(7)
    blocks_per = [(s + _PAGE_SIZE - 1) // _PAGE_SIZE for s in seq_lens]
    total_blocks = sum(blocks_per)
    q = torch.randn((sum(q_lens), _NUM_HEADS, _HEAD_DIM), device="cuda",
                    dtype=torch.float32, generator=g).to(dtype)
    kv = torch.randn((total_blocks, 2, _PAGE_SIZE, _NUM_KV_HEADS, _HEAD_DIM),
                     device="cuda", dtype=torch.float32, generator=g).to(dtype)
    bt = torch.zeros(len(seq_lens), max(blocks_per), dtype=torch.int32, device="cuda")
    nxt = 0
    for i, nb in enumerate(blocks_per):
        bt[i, :nb] = torch.arange(nxt, nxt + nb, dtype=torch.int32, device="cuda")
        nxt += nb
    off, acc = [0], 0
    for ql in q_lens:
        acc += ql
        off.append(acc)
    return (q, kv,
            torch.tensor(off, dtype=torch.int32, device="cuda"),
            torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
            bt, max(q_lens), window)


def _run(built, acc=(32, 16, 0)):
    q, kv, qsl, sl, bt, max_q, window = built
    int_bits, frac_bits, acc_mode = acc
    o = torch.empty_like(q)
    torch.ops.fxpr.unified_attention_fxp(
        q, kv, o, qsl, sl, bt, int(max_q), None, True, float(_SM_SCALE),
        int(int_bits), int(frac_bits), 0.0, int(window), 0, int(acc_mode),
    )
    return o


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("q_lens,seq_lens", _CASES)
@pytest.mark.parametrize("acc", _ACC_ARMS)
def test_launch_candidates_are_bit_identical(dtype, q_lens, seq_lens, acc):
    """Every config the tuner may pick must give the same bits as the heuristic,
    or two batch compositions could disagree."""
    skip_if_dtype_unsupported(dtype)
    built = _build(q_lens, seq_lens, dtype)
    try:
        attention._FORCE_LAUNCH = attention._heuristic_launch(max(q_lens))
        ref = _run(built, acc)
        for cfg in attention._LAUNCH_CANDIDATES:
            attention._FORCE_LAUNCH = cfg
            got = _run(built, acc)
            assert torch.equal(got, ref), f"config {cfg} changed the output"
    finally:
        attention._FORCE_LAUNCH = None


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sliding_window_invariant_to_block_m(dtype):
    """A window's lo depends on m_base, so it must snap to BLOCK_N or BLOCK_M would
    regroup the keys. The window is deliberately not a multiple of BLOCK_N."""
    skip_if_dtype_unsupported(dtype)
    built = _build([160], [160], dtype, window=100)
    try:
        attention._FORCE_LAUNCH = (16, 4, 2)
        ref = _run(built)
        for cfg in attention._LAUNCH_CANDIDATES:
            attention._FORCE_LAUNCH = cfg
            assert torch.equal(_run(built), ref), f"windowed output moved at {cfg}"
    finally:
        attention._FORCE_LAUNCH = None


@requires_cuda
def test_block_n_is_not_in_the_search_space():
    """BLOCK_N is the quantisation boundary and must stay pinned per dtype."""
    for cfg in attention._LAUNCH_CANDIDATES:
        assert len(cfg) == 3, "a candidate carries more than (BLOCK_M, warps, stages)"
    pinned = dict(attention._BLOCK_N_BY_DTYPE)
    _run(_build([1, 1], [64, 96], torch.float16))
    assert dict(attention._BLOCK_N_BY_DTYPE) == pinned, "BLOCK_N moved during a launch"


@requires_cuda
def test_launch_key_separates_shapes_that_want_different_configs():
    """A pure prefill and the same prefill batched with decodes want different
    configs, so they must not share a key."""
    common = dict(num_kv_tiles=8, num_heads=4, head_dim=32, dtype=torch.float16)
    pure = attention._launch_key(num_tokens=512, num_requests=1, **common)
    mixed = attention._launch_key(num_tokens=512 + 32, num_requests=33, **common)
    assert pure != mixed
    # KV length is part of the shape: same batch, longer context, different key.
    short = attention._launch_key(num_tokens=32, num_requests=32, num_kv_tiles=8,
                          num_heads=4, head_dim=32, dtype=torch.float16)
    long_ = attention._launch_key(num_tokens=32, num_requests=32, num_kv_tiles=2048,
                          num_heads=4, head_dim=32, dtype=torch.float16)
    assert short != long_
    # A second model in-process must not inherit the first model's choice.
    other = attention._launch_key(num_tokens=512, num_requests=1, num_kv_tiles=8,
                          num_heads=8, head_dim=32, dtype=torch.float16)
    assert pure != other


@requires_cuda
def test_cold_path_tunes_an_unseen_shape_and_caches_it():
    """An unseen shape is measured on first use and cached."""
    from fxpr_vllm import config

    saved = dict(attention._PICKED_LAUNCH)
    saved_cfg = config._runtime_config
    attention._PICKED_LAUNCH.clear()
    # tuning is opt-in, so enable it for this test
    config._runtime_config = dataclasses.replace(
        config.get_runtime_config(), enable_attention_autotune=True
    )
    try:
        built = _build([1, 1, 1], [208, 176, 240], torch.float16)
        assert len(attention._PICKED_LAUNCH) == 0
        first = _run(built)
        assert len(attention._PICKED_LAUNCH) == 1, "cold path did not cache this shape"
        key = next(iter(attention._PICKED_LAUNCH))
        assert attention._PICKED_LAUNCH[key] in attention._LAUNCH_CANDIDATES
        # the hot path reuses the cached entry and gives the same bits
        second = _run(built)
        assert len(attention._PICKED_LAUNCH) == 1
        assert torch.equal(first, second)
    finally:
        config._runtime_config = saved_cfg
        attention._PICKED_LAUNCH.clear()
        attention._PICKED_LAUNCH.update(saved)


@requires_cuda
def test_force_launch_bypasses_cache_and_tuning():
    """_FORCE_LAUNCH must win over any cached entry so the tuner can't re-enter
    itself."""
    saved = dict(attention._PICKED_LAUNCH)
    attention._PICKED_LAUNCH.clear()
    try:
        built = _build([1, 1], [96, 128], torch.float16)
        attention._FORCE_LAUNCH = (32, 4, 2)
        _run(built)
        assert len(attention._PICKED_LAUNCH) == 0, "tuning ran while a config was forced"
    finally:
        attention._FORCE_LAUNCH = None
        attention._PICKED_LAUNCH.clear()
        attention._PICKED_LAUNCH.update(saved)
