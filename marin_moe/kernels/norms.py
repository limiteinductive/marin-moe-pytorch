"""FP32 reductions and native linear projections with differentiable outputs."""

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _ce_grad(P, Y, Scale, G, V: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        idx = row.to(tl.int64) * V + col
        target = tl.load(Y + row)
        p = tl.load(P + idx, col < V, 0.0)
        d = tl.where(target == -100, 0.0, p - (col == target).to(tl.float32))
        tl.store(G + idx, d * tl.load(Scale), col < V)

    @triton.jit
    def _rms(X, Y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, BLOCK)
        x = tl.load(X + row * D + i, i < D, 0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        tl.store(Y + row * D + i, x * r, i < D)

    @triton.jit
    def _gate_mul(X, G, Y, N, BLOCK: tl.constexpr):
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + idx, idx < N, 0).to(tl.float32)
        g = tl.load(G + idx, idx < N, 0).to(tl.float32)
        q = 1.0 / (1.0 + tl.exp(-g))
        tl.store(Y + idx, x * q, idx < N)


class _GateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g):
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        _gate_mul[(triton.cdiv(x.numel(), 256),)](
            x.contiguous(), g.contiguous(), y, x.numel(), 256
        )
        ctx.save_for_backward(x, g)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, g = ctx.saved_tensors
        q = g.float().sigmoid()
        return (dy.float() * q).to(x.dtype), dy.float() * x.float() * q * (1 - q)


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        x = x.contiguous()
        y = torch.empty_like(x, dtype=torch.float32)
        d = x.shape[-1]
        _rms[(x.numel() // d,)](x, y, d, eps, triton.next_power_of_2(d))
        ctx.save_for_backward(x)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        z, g = x.float(), dy.float()
        r = (z.square().mean(-1, keepdim=True) + ctx.eps).rsqrt()
        return (r * (g - z * (g * z).mean(-1, keepdim=True) * r.square())).to(
            x.dtype
        ), None


class _FP32MM(torch.autograd.Function):
    """CUDA BF16 TensorCore projections with FP32 forward/weight-gradient sums."""

    @staticmethod
    def forward(ctx, rows, weight):
        ctx.save_for_backward(rows, weight)
        return torch.mm(rows, weight.T, out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad):
        rows, weight = ctx.saved_tensors
        with torch.autocast(device_type=rows.device.type, enabled=False):
            g = grad.bfloat16()
            return torch.mm(g, weight, out_dtype=torch.float32).to(
                rows.dtype
            ), torch.mm(g.T, rows, out_dtype=torch.float32).to(weight.dtype)


def native_linear(x, weight, bias=None, *, fp32=False):
    """Use FP32 output accumulation on CUDA BF16; avoid autocast on controls."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        if fp32:
            if x.is_cuda and x.dtype == weight.dtype == torch.bfloat16:
                rows = x.reshape(-1, x.shape[-1])
                result = _FP32MM.apply(rows, weight)
                result = result.reshape(*x.shape[:-1], weight.shape[0])
                return result if bias is None else result + bias.float()
            return F.linear(
                x.float(), weight.float(), None if bias is None else bias.float()
            )
        return F.linear(
            x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype)
        )


def grug_rms_norm(x, weight=None, eps=1e-6, *, backend="auto"):
    if backend == "reference":
        from ..norms import fixed_sum

        y = (
            x.float()
            * (fixed_sum(x.float().square()).unsqueeze(-1) / x.shape[-1] + eps).rsqrt()
        )
    elif triton is not None and x.is_cuda and x.numel():
        y = _RMS.apply(x, eps)
    else:
        z = x.float()
        y = z * (z.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (y if weight is None else y * weight.float()).to(x.dtype)


def grug_rms_gated_norm(x, w_down, w_up, *, backend="auto"):
    """GatedNorm on the already RMS-normalized input (no duplicate RMS)."""
    if backend == "reference":
        from ..norms import linear_fp32, silu, sigmoid

        gate = sigmoid(linear_fp32(silu(linear_fp32(x, w_down)), w_up))
    else:
        hidden = F.silu(native_linear(x, w_down, fp32=True))
        if x.is_cuda:
            hidden, w_up = hidden.bfloat16(), w_up.bfloat16()
        logits = native_linear(hidden, w_up, fp32=True)
        if triton is not None and x.is_cuda and x.numel():
            return _GateMul.apply(x, logits)
        gate = logits.sigmoid()
    return (x.float() * gate).to(x.dtype)


def _logit_gradient(probs, targets, scale, fast):
    """Subtract the target, mask ignored rows, then scale before rounding."""
    if fast and triton is not None and probs.numel():
        # One pass over a potentially gigabyte-sized chunk. Keep subtraction
        # and scaling separate to match eager FP32 rounding.
        rows, vocab = probs.shape
        out = torch.empty_like(probs, dtype=torch.bfloat16)
        _ce_grad[(rows, triton.cdiv(vocab, 1024))](
            probs, targets.contiguous(), scale, out, vocab, 1024, enable_fp_fusion=False
        )
        return out

    active = targets != -100
    idx = targets.clamp_min(0).unsqueeze(-1)
    probs.scatter_add_(1, idx, -active.float().unsqueeze(-1))
    if fast:
        probs.masked_fill_(~active.unsqueeze(-1), 0).mul_(scale)
        return probs.bfloat16()
    return (probs * active.unsqueeze(-1)) * scale


class _ChunkedNLL(torch.autograd.Function):
    """Bound transient vocabulary activation memory; recompute CE in backward."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size):
        rows = hidden.reshape(-1, hidden.shape[-1])
        targets = targets.flatten()
        fast = hidden.is_cuda and hidden.dtype == torch.bfloat16
        # The FP32 master may be big: cast it once per pass, not per chunk.
        w = weight.bfloat16() if fast else weight.float()
        loss = rows.new_zeros((), dtype=torch.float32)
        with torch.autocast(hidden.device.type, enabled=False):
            for x, y in zip(rows.split(chunk_size), targets.split(chunk_size)):
                logits = (
                    torch.mm(x, w.T, out_dtype=torch.float32)
                    if fast
                    else native_linear(x.float(), w, fp32=True)
                )
                loss = loss + F.cross_entropy(
                    logits, y, ignore_index=-100, reduction="sum"
                )
                if fast:
                    del logits
        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk_size = chunk_size
        return loss

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, targets = ctx.saved_tensors
        rows = hidden.reshape(-1, hidden.shape[-1])
        fast = hidden.is_cuda and hidden.dtype == torch.bfloat16
        w = weight.bfloat16() if fast else weight.float()
        dw = torch.zeros_like(w, dtype=torch.float32)
        dx = torch.empty_like(rows)
        offset = 0
        with torch.autocast(hidden.device.type, enabled=False):
            for x, y in zip(rows.split(ctx.chunk_size), targets.split(ctx.chunk_size)):
                logits = (
                    torch.mm(x, w.T, out_dtype=torch.float32)
                    if fast
                    else native_linear(x.float(), w, fp32=True)
                )
                d = logits.softmax(-1)
                if fast:
                    del logits
                g = _logit_gradient(d, y, grad, fast)
                del d
                if fast:
                    dx[offset : offset + len(x)] = torch.mm(
                        g, w, out_dtype=torch.float32
                    ).to(hidden.dtype)
                    dw.add_(torch.mm(g.T, x, out_dtype=torch.float32))
                    del g
                else:
                    dx[offset : offset + len(x)] = (g @ w).to(hidden.dtype)
                    dw.add_(g.T @ x.float())
                offset += len(x)
        return dx.reshape_as(hidden), dw.to(weight.dtype), None, None


def chunked_nll(hidden, weight, targets, chunk_size=None):
    if targets.shape != hidden.shape[:-1]:
        raise ValueError("Targets must match all non-feature dimensions")
    if chunk_size is None:
        chunk_size = 2048 if hidden.is_cuda and hidden.dtype == torch.bfloat16 else 256
    if chunk_size < 1:
        raise ValueError("Positive vocabulary chunk size required")
    return _ChunkedNLL.apply(hidden, weight, targets, chunk_size)
