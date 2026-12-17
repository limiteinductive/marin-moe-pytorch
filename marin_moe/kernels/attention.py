"""Packed causal attention. Queries stay local, keys and values span the sequence."""

from dataclasses import dataclass
from functools import lru_cache
import warnings

import torch
from torch.nn import functional as F

from .norms import grug_rms_norm, native_linear

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def fast_attention(module, x, metadata, cp=None, global_metadata=None):
    """Project, attend within each document, then gate and mix the heads."""
    c = module.config
    B, T, _ = x.shape
    q = native_linear(x, module.w_q).reshape(B, T, c.n_heads, c.head_dim)
    k = native_linear(x, module.w_k).reshape(B, T, c.n_kv_heads, c.head_dim)
    v = native_linear(x, module.w_v).reshape_as(k)
    gate = 2 * native_linear(x, module.attn_gate, fp32=True).sigmoid()

    if cp is None:
        layout = metadata.attention_layout
        start, stop = 0, T
    else:
        k, v = cp.kv_allgather(k, v, dim=1)
        layout = global_metadata.attention_layout
        start, stop = cp.bounds(k.shape[1])

    # In full attention, PKO pairs half of each key with the previous
    # token's other half. A document's first token has no predecessor.
    if module.long and c.pko:
        k = _shift_key_half(k, layout.previous)
    q, k = grug_rms_norm(q), grug_rms_norm(k)
    if c.half_rope and (not module.long or c.long_rope):
        cos, sin = layout.rotary(c.head_dim, c.rope_theta)
        q = _rotate_half(q, cos[:, start:stop], sin[:, start:stop])
        k = _rotate_half(k, cos, sin)

    window = None if module.long else c.sliding_window
    if metadata.has_tokens:
        y = _attend(q * c.qk_mult, k, v, layout, start, stop, window)
    else:
        # An empty rank must still join the K/V collective in backward.
        y = q * 0 + (k.sum() + v.sum()).to(q.dtype) * 0

    # XSA subtracts an epsilon-regularized projection onto this token's value.
    # Query heads that share a value still get separate gates.
    aligned = v[:, start:stop].repeat_interleave(c.n_heads // c.n_kv_heads, 2)
    y = xsa_headgate(y, aligned, gate, xsa=c.xsa)
    y = torch.where(metadata.is_valid[..., None, None], y, 0.0)
    return native_linear(y.reshape(B, T, c.d), module.w_o)


def _shift_key_half(k, previous):
    index = previous.clamp_min(0)[..., None, None].expand_as(k)
    prev = k.gather(1, index) * (previous >= 0)[..., None, None]
    n = k.shape[-1] // 2
    return torch.cat((k[..., :n], prev[..., n:]), -1)


def _rotate_half(x, cos, sin):
    n = x.shape[-1] // 2
    a, b = x[..., : n // 2], x[..., n // 2 : n]
    return torch.cat((a * cos - b * sin, a * sin + b * cos, x[..., n:]), -1).to(x.dtype)


def _attend(q, k, v, layout, start, stop, window):
    fa = _flash_attention(q)
    if fa is None:
        group = q.shape[2] // k.shape[2]
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.repeat_interleave(group, 2).transpose(1, 2),
            v.repeat_interleave(group, 2).transpose(1, 2),
            attn_mask=layout.mask(start, stop, window),
        ).transpose(1, 2)

    # FA3 aligns the last query with the last key in each document prefix.
    queries, keys = layout.shard(start, stop)
    result = fa(
        queries.pack(q),
        keys.pack(k),
        keys.pack(v),
        queries.cu,
        keys.cu,
        queries.max_len,
        keys.max_len,
        causal=True,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        # The window includes the current query.
        window_size=(-1, -1) if window is None else (window - 1, 0),
    )
    if isinstance(result, tuple):
        result = result[0]
    return (
        torch.zeros_like(q.flatten(0, 1))
        .index_copy(0, queries.index, result)
        .reshape_as(q)
    )


class PackedLayout:
    """Document coordinates and attention inputs shared by every layer of a batch."""

    def __init__(self, metadata):
        m = metadata.batched()
        self.valid = m.is_valid
        count = self.valid.long().cumsum(1)
        # Number documents across rows so packing never merges adjacent rows.
        starts = m.is_bos | (self.valid & (count == 1))
        self.doc = starts.flatten().cumsum(0).view_as(count)
        base = torch.where(starts, count - 1, 0).cummax(1).values
        # Positions start at one in each document and skip padding.
        self.position = count - base

        # PKO needs a column in the padded row, or -1 at a document boundary.
        columns = torch.arange(self.valid.shape[1], device=self.valid.device)
        prev = torch.where(self.valid, columns, -1).cummax(1).values
        self.previous = torch.where(starts, -1, F.pad(prev, (1, 0), value=-1)[:, :-1])
        self.rotations = {}
        self.masks = {}
        self.shards = {}

    def rotary(self, head_dim, theta):
        """Q and K use the same angles. The first token has angle zero."""
        key = (head_dim, theta)
        if key not in self.rotations:
            n = head_dim // 2
            freq = torch.arange(0, n, 2, device=self.valid.device, dtype=torch.float32)
            angle = (self.position[..., None, None] - 1) * theta ** (-freq / n)
            self.rotations[key] = angle.cos(), angle.sin()
        return self.rotations[key]

    def mask(self, start, stop, window):
        """SDPA uses a dense mask for just the local queries."""
        key = (start, stop, window)
        if key not in self.masks:
            delta = self.position[:, start:stop, None] - self.position[:, None, :]
            same_doc = self.doc[:, start:stop, None] == self.doc[:, None, :]
            mask = same_doc & (delta >= 0)
            mask &= self.valid[:, start:stop, None] & self.valid[:, None, :]
            if window is not None:
                mask &= delta < window
            self.masks[key] = mask.unsqueeze(1)
        return self.masks[key]

    def shard(self, start, stop):
        """FA3 aligns sequences at the right edge. Each document's last
        local query and last key must refer to the same token.
        """
        if (start, stop) not in self.shards:
            valid = self.valid[:, start:stop]
            doc = self.doc[:, start:stop]
            queries = _PackedRows.from_mask(valid, doc)
            keys = queries
            if start != 0 or stop != self.valid.shape[1]:
                # Include earlier keys from the first queried document only.
                # A row with no queries contributes no keys.
                first = torch.where(valid, doc, self.valid.numel() + 1).amin(
                    1, keepdim=True
                )
                key_mask = self.valid & (self.doc >= first)
                key_mask[:, stop:] = False
                keys = _PackedRows.from_mask(key_mask, self.doc)
            self.shards[start, stop] = queries, keys
        return self.shards[start, stop]


@dataclass
class _PackedRows:
    """Indices into flattened local Q or global K/V, plus FA3 document offsets."""

    index: torch.Tensor
    cu: torch.Tensor
    max_len: int

    @classmethod
    def from_mask(cls, valid, doc):
        index = valid.flatten().nonzero().flatten()
        ids = doc.flatten().index_select(0, index)
        _, lengths = torch.unique_consecutive(ids, return_counts=True)
        cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        return cls(index, cu, int(lengths.max()) if len(lengths) else 0)

    def pack(self, x):
        return x.flatten(0, 1).index_select(0, self.index)


def _flash_attention(q):
    """On Hopper, prefer local FA3. Hugging Face kernels may fetch it on first use."""
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(q.device)[0] == 9
    ):
        return getattr(_load_fa3(), "flash_attn_varlen_func", None)
    return None


@lru_cache(maxsize=1)
def _load_fa3():
    try:
        import flash_attn_interface
    except ImportError:
        try:
            from kernels import get_kernel

            return get_kernel("kernels-community/flash-attn3", version=1)
        except (ImportError, OSError, RuntimeError) as exc:
            warnings.warn(
                f"FlashAttention 3 unavailable ({exc}). Using dense masked PyTorch "
                "attention, which can need a smaller microbatch.",
                stacklevel=2,
            )
            return None
    return flash_attn_interface


def xsa_headgate(y, v, gate, eps=1e-6, *, backend="auto", xsa=True):
    """Project and gate in FP32, then restore the attention output dtype.

    y and the same-token v are [batch, time, query heads, head dim].
    gate holds one 2 * sigmoid multiplier per token and query head.
    """
    dtype = y.dtype
    y, v, gate = y.float(), v.float(), gate.float()
    if not xsa:
        return (y * gate.unsqueeze(-1)).to(dtype)
    if backend == "reference":
        # Match the reduction order in the token-by-token implementation.
        from ..norms import fixed_sum

        dot, norm = fixed_sum(y * v), fixed_sum(v.square())
    elif triton is not None and y.is_cuda and y.numel():
        return _XSA.apply(y, v, gate, eps).to(dtype)
    else:
        dot, norm = (y * v).sum(-1), v.square().sum(-1)
    return ((y - (dot / (norm + eps)).unsqueeze(-1) * v) * gate.unsqueeze(-1)).to(dtype)


if triton is not None:

    @triton.jit
    def _xsa(Y, V, G, OUT, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, BLOCK)
        y = tl.load(Y + row * D + i, i < D, 0).to(tl.float32)
        v = tl.load(V + row * D + i, i < D, 0).to(tl.float32)
        g = tl.load(G + row).to(tl.float32)
        scale = tl.sum(y * v, 0) / (tl.sum(v * v, 0) + EPS)
        tl.store(OUT + row * D + i, (y - scale * v) * g, i < D)


class _XSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, v, g, eps):
        y, v, g = y.contiguous(), v.contiguous(), g.contiguous()
        out = torch.empty_like(y)
        d = y.shape[-1]
        _xsa[(y.numel() // d,)](y, v, g, out, d, triton.next_power_of_2(d), eps)
        ctx.save_for_backward(y, v, g)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad):
        y, v, g = ctx.saved_tensors
        s = v.square().sum(-1, keepdim=True) + ctx.eps
        a = (y * v).sum(-1, keepdim=True) / s
        u = grad * g.unsqueeze(-1)
        dot = (u * v).sum(-1, keepdim=True)
        return (
            u - dot * v / s,
            -a * u - dot * (y - 2 * a * v) / s,
            (grad * (y - a * v)).sum(-1),
            None,
        )
