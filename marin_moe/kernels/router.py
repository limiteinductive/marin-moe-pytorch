"""Fused sigmoid and FP32 top-k weight normalization."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _combine(
        S,
        C,
        A,
        W,
        D,
        Q,
        J: tl.constexpr,
        K: tl.constexpr,
        GAMMA: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, BLOCK)
        cand = tl.load(C + row * K + i, i < K, 0)
        s = tl.load(S + row * J + cand, i < K, 0)
        s = tl.where(s == s, s, -float("inf"))
        q = tl.where(i < K, 1.0 / (1.0 + tl.exp(-s)), 0.0)
        denom = tl.sum(q, 0) + EPS
        active = tl.load(A + row * K + i, i < K, 0)
        w = tl.where(active, GAMMA * q / denom, 0.0)
        tl.store(Q + row * K + i, q, i < K)
        tl.store(W + row * K + i, w, i < K)
        tl.store(D + row, denom)


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, cand, admitted, gamma, eps):
        q = torch.empty_like(cand, dtype=torch.float32)
        w = torch.empty_like(q)
        denom = scores.new_empty(scores.shape[:-1])
        _combine[(denom.numel(),)](
            scores.contiguous(),
            cand.contiguous(),
            admitted.contiguous(),
            w,
            denom,
            q,
            scores.shape[-1],
            cand.shape[-1],
            gamma,
            eps,
            triton.next_power_of_2(cand.shape[-1]),
        )
        ctx.save_for_backward(scores, cand, admitted, q, denom)
        ctx.gamma = gamma
        return w, denom

    @staticmethod
    def backward(ctx, dw, dd):
        scores, cand, admitted, q, denom = ctx.saved_tensors
        direct = dw * admitted * ctx.gamma
        ddenom = dd - (direct * q).sum(-1) / denom.square()
        dq = direct / denom.unsqueeze(-1) + ddenom.unsqueeze(-1) * admitted
        dq = dq * q * (1 - q) * torch.isfinite(scores.gather(-1, cand))
        ds = torch.zeros_like(scores).scatter_add(-1, cand, dq)
        return ds, None, None, None, None


def combine_weights(scores, candidates, admitted, gamma, eps):
    """Normalize over all proposed experts, then zero rejected slots.

    Candidates must be valid expert indices. Only the returned dispatch IDs
    use -1. Rejected proposals contribute to the denominator without gradients.
    """
    if triton is not None and scores.is_cuda and scores.numel():
        return _Combine.apply(scores, candidates, admitted, gamma, eps)
    q = torch.nan_to_num(scores.gather(-1, candidates), nan=-torch.inf).sigmoid()
    qs = torch.where(admitted, q, q.detach())
    denom = qs.sum(-1) + eps
    return torch.where(admitted, gamma * q / denom[..., None], 0.0), denom
