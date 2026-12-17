"""Small-shape eager oracle primitives, not production GEMM kernels.

The row loop fixes shape on one backend; vendor BLAS reduction trees are not
promised bit-identical between CPU, MPS, and CUDA. Do not compile or benchmark
this oracle as a production engine.
"""

from __future__ import annotations
import math
import hashlib
import struct
from typing import Callable
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def rowwise(x: Tensor, fn: Callable[[Tensor], Tensor], *, fp32: bool = True) -> Tensor:
    """Pin SIMD tails to each fixed-width row, optionally retaining native dtype."""
    rows = x.reshape(-1, x.shape[-1])
    rows = rows.float() if fp32 else rows
    if not len(rows):
        return x.float() if fp32 else x
    return torch.stack([fn(row.contiguous()) for row in rows]).reshape(x.shape)


def fixed_sum(x: Tensor) -> Tensor:
    rows = x.reshape(-1, x.shape[-1]).float()
    if not len(rows):
        return rows.new_empty(x.shape[:-1])
    values = []
    for row in rows:
        out = row.new_zeros(())
        for tile in row.split(128, dim=-1):
            out = out + tile.sum(-1)
        values.append(out)
    return torch.stack(values).reshape(x.shape[:-1])


def sigmoid(x: Tensor) -> Tensor:
    return rowwise(x, torch.sigmoid)


def silu(x: Tensor, *, fp32: bool = True) -> Tensor:
    return rowwise(x, F.silu, fp32=fp32)


def linear_fp32(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    shape = x.shape[:-1]
    rows = x.reshape(-1, x.shape[-1]).float()
    w = weight.float()
    if not rows.shape[0]:
        return F.linear(rows, w, None if bias is None else bias.float()).reshape(
            *shape, w.shape[0]
        )
    # Each token sees exactly the same matrix-vector kernel and tile order.
    result = []
    for row in rows:
        value = torch.zeros(w.shape[0], device=x.device, dtype=torch.float32)
        for start in range(0, w.shape[-1], 128):
            with torch.autocast(device_type=x.device.type, enabled=False):
                value = value + F.linear(
                    row[start : start + 128], w[:, start : start + 128]
                )
        result.append(value if bias is None else value + bias.float())
    return torch.stack(result).reshape(*shape, w.shape[0])


def seed_digest(*parts: str | int) -> bytes:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, bool) or not isinstance(part, (str, int)):
            raise TypeError(f"Unsupported seed component: {type(part)}")
        payload = (b"i:" if isinstance(part, int) else b"s:") + str(part).encode()
        h.update(struct.pack("<I", len(payload)) + payload)
    return h.digest()


def derive_seed(*parts: str | int) -> int:
    return int.from_bytes(seed_digest(*parts)[:8], "little") & ((1 << 63) - 1)


def cpu_generator(*parts: str | int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(derive_seed(*parts))


def resolve_seed(seed: int | None) -> int:
    return (
        int(torch.empty((), dtype=torch.int64, device="cpu").random_().item())
        if seed is None
        else seed
    )


def local_tensor(param: Tensor) -> Tensor:
    from torch.distributed.tensor import DTensor

    return param.to_local() if isinstance(param, DTensor) else param


def shard_dim0_bounds(param: Tensor) -> tuple[int, int]:
    from torch.distributed.tensor import DTensor, Shard, Replicate

    lo, hi = 0, param.shape[0]
    if isinstance(param, DTensor):
        for axis, placement in enumerate(param.placements):
            if type(placement) is Shard:
                if placement.dim != 0:
                    raise ValueError("Expected Shard(0)")
                chunk = (
                    hi - lo + param.device_mesh.size(axis) - 1
                ) // param.device_mesh.size(axis)
                lo = min(hi, lo + chunk * param.device_mesh.get_local_rank(axis))
                hi = min(hi, lo + chunk)
            elif type(placement) is not Replicate:
                raise ValueError("Expected plain Shard(0) or Replicate")
    return lo, hi


@torch.no_grad()
def copy_logical_tensor_(param: Tensor, full_cpu_fp32: Tensor) -> None:
    lo, hi = shard_dim0_bounds(param)
    local_tensor(param).copy_(full_cpu_fp32[lo:hi])


def trunc_weight(shape, d: int, *, generator: torch.Generator) -> Tensor:
    std = 0.5 / math.sqrt(d)
    w = torch.empty(shape, device="cpu", dtype=torch.float32)
    return nn.init.trunc_normal_(w, std=std, a=-3 * std, b=3 * std, generator=generator)


@torch.no_grad()
def init_weight(w: Tensor, d: int, *, generator: torch.Generator | None = None) -> None:
    if not w.is_meta:
        if generator is None:
            generator = cpu_generator(resolve_seed(None))
        copy_logical_tensor_(w, trunc_weight(w.shape, d, generator=generator))


def dense_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    return linear_fp32(x, weight, bias).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(
        self,
        d: int,
        eps: float = 1e-6,
        parametric: bool = False,
        backend: str = "reference",
    ):
        super().__init__()
        self.eps = eps
        self.backend = backend
        self.weight = nn.Parameter(torch.ones(d)) if parametric else None

    @torch.no_grad()
    def init_weights(self, seed: int) -> None:
        if self.weight is not None:
            local_tensor(self.weight).fill_(1)

    def forward(self, x: Tensor) -> Tensor:
        if self.backend != "reference":
            from .kernels.norms import grug_rms_norm

            return grug_rms_norm(x, self.weight, self.eps, backend=self.backend)
        dtype = x.dtype
        x = x.float()
        out = rowwise(
            x,
            lambda row: (
                row * torch.rsqrt(fixed_sum(row.square()) / row.shape[-1] + self.eps)
            ),
        )
        return (out if self.weight is None else out * self.weight.float()).to(dtype)


class GatedNorm(nn.Module):
    def __init__(
        self,
        d: int,
        rank: int = 128,
        backend: str = "reference",
        *,
        _init=True,
        seed: int | None = None,
    ):
        super().__init__()
        self.backend = backend
        self.w_down = nn.Parameter(torch.empty(rank, d))
        self.w_up = nn.Parameter(torch.empty(d, rank))
        if _init and not self.w_down.is_meta:
            self.init_weights(resolve_seed(seed))

    def init_weights(self, seed: int, key="gated_norm"):
        for name, w in self.named_parameters():
            init_weight(
                w, self.w_down.shape[1], generator=cpu_generator(seed, f"{key}.{name}")
            )

    def forward(self, x: Tensor) -> Tensor:
        if self.backend != "reference":
            from .kernels.norms import grug_rms_gated_norm

            return grug_rms_gated_norm(x, self.w_down, self.w_up, backend=self.backend)
        return (
            x.float()
            * sigmoid(linear_fp32(silu(linear_fp32(x, self.w_down)), self.w_up))
        ).to(x.dtype)
