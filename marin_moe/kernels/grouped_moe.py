"""Expert-sorted dispatch with grouped GEMMs when available."""

import torch
from torch.nn import functional as F
from .norms import native_linear


def _static_dispatch(rows, ids, w, gu, w_down):
    n = gu.shape[0]
    k = ids.shape[1]
    # All T*K slots have static storage. Invalid slots sort after every real
    # expert; the last offset excludes the tail from both grouped GEMMs.
    exp = ids.flatten()
    exp, order = torch.where((exp >= 0) & (exp < n), exp, n).sort(stable=True)
    token = order // k
    real = (exp < n).unsqueeze(-1)
    # Binary search on the sorted expert IDs gives fixed-size cumulative counts
    # without a CUDA bincount (which can synchronize to discover its max).
    ends = torch.searchsorted(
        exp, torch.arange(1, n + 1, device=exp.device, dtype=exp.dtype), out_int32=True
    )
    # Also mask the input so a potentially unwritten tail of the first GEMM's
    # input gradient cannot escape through the gather's backward.
    inp = torch.where(real, rows[token], 0.0)
    act = torch._grouped_mm(inp, gu.transpose(1, 2), offs=ends)
    # Mask *before* nonlinearities: a zero upstream gradient multiplied by a
    # NaN in saved SiLU/multiplication inputs would otherwise poison backward.
    act = torch.where(real, act, 0.0)
    gate, up = act.chunk(2, -1)
    hidden = torch.where(real, F.silu(gate) * up, 0.0)
    out = torch._grouped_mm(hidden, w_down.transpose(1, 2), offs=ends)
    out = torch.where(real, out, 0.0)
    safe_w = torch.where(real, w.flatten()[order, None], 0.0)
    return torch.zeros_like(rows, dtype=torch.float32).index_add(
        0, token, out.float() * safe_w
    )


def grouped_moe(x, shared_out, w_gate_up, w_down, dispatch_ids, weights):
    n, _, width, d = w_gate_up.shape
    rows = x.reshape(-1, d)
    ids = dispatch_ids.reshape(rows.shape[0], dispatch_ids.shape[-1])
    w = weights.reshape_as(ids)
    gu = w_gate_up.view(n, 2 * width, d)
    if (
        ids.numel()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(torch, "_grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
        and d % 8 == width % 8 == 0
    ):
        accum = _static_dispatch(rows, ids, w, gu, w_down)
    else:
        token, slot = ((ids >= 0) & (ids < n)).nonzero(as_tuple=True)
        exp = ids[token, slot]
        order = exp.argsort(stable=True)
        token, slot, exp = token[order], slot[order], exp[order]
        accum = torch.zeros_like(rows, dtype=torch.float32)
        if len(token):
            inp = rows[token]
            # One GEMM per occupied expert, not per token. No giant gathered weights.
            counts = torch.bincount(
                exp.cpu() if exp.device.type == "mps" else exp, minlength=n
            ).tolist()
            parts = []
            offset = 0
            for e, count in enumerate(counts):
                if count:
                    gate, up = native_linear(inp[offset : offset + count], gu[e]).chunk(
                        2, -1
                    )
                    parts.append(native_linear(F.silu(gate) * up, w_down[e]))
                    offset += count
            out = torch.cat(parts)
            accum = accum.index_add(0, token, out.float() * w[token, slot, None])
        else:
            # FSDP2 packs only parameters with gradients into reduce-scatter.
            # Keep both expert banks in the backward graph even for a padded
            # microbatch.
            accum = accum + gu.reshape(-1)[:0].float().sum()
            accum = accum + w_down.reshape(-1)[:0].float().sum()
            accum = accum + w.reshape(-1)[:0].sum()
    return (shared_out.float() + accum.reshape_as(x)).to(x.dtype)
