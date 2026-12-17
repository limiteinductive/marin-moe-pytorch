from dataclasses import replace

import pytest
import torch

from marin_moe.attention import GrugAttention
from marin_moe.config import GrugMoeConfig
from marin_moe.packing import TokenMetadata


@pytest.mark.parametrize("layer", [0, 1], ids=["sliding", "full"])
def test_attention_matches_reference_with_two_documents(layer):
    c = replace(GrugMoeConfig.smoke(), L=2, sliding_window=3)
    fast = GrugAttention(c, layer, seed=19)
    reference = GrugAttention(replace(c, backend="reference"), layer, seed=19)
    metadata = TokenMetadata.from_cu_seqlens(torch.tensor([0, 7, 11]), 12, True)
    rng = torch.Generator().manual_seed(137)
    x = torch.randn(1, 12, c.d, generator=rng, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    y, expected = fast(x, metadata), reference(other, metadata)
    torch.testing.assert_close(y, expected, atol=3e-6, rtol=2e-5)

    grad = torch.randn(y.shape, generator=rng)
    y.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x.grad, other.grad, atol=3e-6, rtol=2e-5)
    for a, b in zip(fast.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=5e-6, rtol=4e-5)

    # Token 1 can affect neither the past nor the next document.
    # In the three-token window it drops out starting at query 4.
    with torch.no_grad():
        changed = x.clone()
        changed[:, 1] += 5
        delta = (fast(changed, metadata) - y).abs().amax(-1)[0]
        assert delta[0] == 0 and delta[7:].max() == 0
        assert delta[2] > 0
        if layer == 0:
            assert delta[4:].max() == 0
        else:
            assert delta[4:7].max() > 0


def test_flash_attention_packs_local_queries_with_their_key_prefixes():
    # The second shard sees the end of doc A and all of B, no queries in
    # row 1, then the end of doc D. The gap in A is padding.
    #   A A . A | A B B .
    #   C C . . | . . . .
    #   D D D D | D D D .
    docs = torch.tensor(
        [[1, 1, 0, 1, 1, 2, 2, 0], [3, 3, 0, 0, 0, 0, 0, 0], [4, 4, 4, 4, 4, 4, 4, 0]]
    )
    valid = docs != 0
    bos = torch.zeros_like(valid)
    bos[:, 0] = bos[0, 5] = True
    eos = torch.zeros_like(valid)
    eos[0, 4] = eos[0, 6] = eos[1, 1] = eos[2, 6] = True
    metadata = TokenMetadata(valid, bos, eos)
    layout = metadata.attention_layout
    q, k = layout.shard(4, 8)
    assert q.index.tolist() == [0, 1, 2, 8, 9, 10]
    assert k.index.tolist() == [0, 1, 3, 4, 5, 6, 16, 17, 18, 19, 20, 21, 22]
    assert q.cu.tolist() == [0, 1, 3, 6]
    assert k.cu.tolist() == [0, 4, 6, 13]
    assert (q.max_len, k.max_len) == (3, 7)
    assert q.cu.dtype == k.cu.dtype == torch.int32
    assert layout.previous[0].tolist() == [-1, 0, 1, 1, 3, -1, 5, 6]


@pytest.mark.parametrize("enabled", [False, True])
def test_flash_attention_honors_pytorch_determinism(monkeypatch, enabled):
    # Exercise the FA3 call on CPU. PyTorch's global switch doesn't apply
    # automatically to the external kernel's backward pass.
    from marin_moe.kernels import attention

    calls = []

    def flash(q, k, v, *args, deterministic, **kwargs):
        calls.append(deterministic)
        return q

    monkeypatch.setattr(attention, "_flash_attention", lambda q: flash)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: enabled)
    config = GrugMoeConfig.smoke()
    layer = GrugAttention(config, 0, seed=42)
    m = TokenMetadata.from_cu_seqlens(torch.tensor([0, 4]), 5, True)
    layer(torch.ones(1, 5, config.d), m)
    assert calls == [enabled]


def test_offline_hopper_fallback_warns_once(monkeypatch):
    import sys
    from types import SimpleNamespace
    from marin_moe.kernels.attention import _load_fa3

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(get_kernel=offline))
    _load_fa3.cache_clear()
    try:
        with pytest.warns(UserWarning, match="dense masked") as notices:
            assert _load_fa3() is None
            assert _load_fa3() is None
        assert len(notices) == 1
    finally:
        _load_fa3.cache_clear()
