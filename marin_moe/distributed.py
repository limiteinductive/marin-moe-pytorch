"""Training mesh, distributed quantile calibration and context parallelism."""

from dataclasses import dataclass

import torch
from torch import distributed as dist


@torch.no_grad()
def histogram_quantile(
    rows, rate, offset=0, *, process_group=None, num_bins=8192, all_reduce=None
):
    """Approximate strict midpoint cutoff via a global per-expert histogram.

    Two extrema reductions and two histogram reductions (no score all-gather).
    Count quotas match the exact staggered rounding in kth_largest. The
    cutoff is within one refined bin width of each order statistic; ties retain the
    strict comparison convention. Communication is independent of row count.
    """
    if rows.ndim != 2 or not 0 <= rate <= 1 or num_bins < 2:
        raise ValueError("Expected [tokens, experts], valid rate and bins")
    n = rows.shape[1]
    rows = rows.float()

    def reduce(x, op):
        if all_reduce is not None:
            result = all_reduce(x, op)
            return x if result is None else result
        if process_group is not None:
            dist.all_reduce(x, op=op, group=process_group)
        return x

    if len(rows):
        low, high = rows.amin(0), rows.amax(0)
    else:
        low, high = rows.new_full((n,), torch.inf), rows.new_full((n,), -torch.inf)
    low, high = reduce(low, dist.ReduceOp.MIN), reduce(high, dist.ReduceOp.MAX)
    total = int(
        reduce(
            torch.tensor(len(rows), device=rows.device, dtype=torch.int64),
            dist.ReduceOp.SUM,
        )
    )
    if not total:
        return rows.new_zeros(n), 0
    if not bool((torch.isfinite(low) & torch.isfinite(high)).all()):
        raise ValueError("Calibration requires finite scores")

    def bin_indices(chunk, origin, width):
        # Both passes must round bin boundaries the same way.
        scaled = (chunk - origin) / width.clamp_min(torch.finfo(rows.dtype).tiny)
        return scaled.floor().long().clamp(0, num_bins - 1)

    width = (high - low) / num_bins
    hist = rows.new_zeros((n, num_bins))
    # Bound temporary memory; each block is much smaller than the global
    # score pool. All-reduce FP32 counts (exact for <= 2^24 rows per bin).
    for chunk in rows.split(16384):
        hist.scatter_add_(1, bin_indices(chunk, low, width).T, torch.ones_like(chunk.T))
    hist = reduce(hist, dist.ReduceOp.SUM)
    cumulative = hist.cumsum(1)
    base, extra = divmod(round(total * rate * n), n)
    k = base + ((torch.arange(n, device=rows.device) + offset) % n < extra).long()

    # Refine the two order-statistic bins independently. Reuse the exact
    # first-pass bin assignment to avoid losing values at rounded edges.
    ranks = torch.stack(((total - k + 1).clamp(1, total), (total - k).clamp(1, total)))
    j = (cumulative[None] < ranks[..., None]).sum(-1).clamp_max(num_bins - 1)
    before = cumulative.gather(1, (j.T - 1).clamp_min(0)).T
    before = torch.where(j == 0, 0, before)
    origin = low + j * width
    fine_width = width / num_bins
    fine = rows.new_zeros((2, n, num_bins))
    for chunk in rows.split(16384):
        coarse = bin_indices(chunk, low, width)
        for i in range(2):
            ix = bin_indices(chunk, origin[i], fine_width)
            fine[i].scatter_add_(1, ix.T, (coarse == j[i]).T.to(fine.dtype))
    fine = reduce(fine, dist.ReduceOp.SUM)
    jj = (fine.cumsum(-1) < (ranks - before)[..., None]).sum(-1).clamp_max(num_bins - 1)
    a, b = (origin + (jj + 0.5) * fine_width).clamp(min=low, max=high)
    bound = (
        low - (1 + torch.maximum(low.abs(), high.abs())) * torch.finfo(rows.dtype).eps
    )
    return torch.where(
        k == 0, high, torch.where(k == total, bound, (a + b) * 0.5)
    ), total


def use_histogram(process_group, calibration):
    if calibration not in {"auto", "histogram", "exact"}:
        raise ValueError("Invalid calibration mode")
    return calibration == "histogram" or (
        calibration == "auto"
        and process_group is not None
        and dist.get_world_size(process_group) > 1
    )


class _CPAllGather(torch.autograd.Function):
    """Gather equal shards; sum every consumer's gradient back to its owner."""

    @staticmethod
    def forward(ctx, x, group, dim):
        ctx.dim = dim
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        ctx.shard_size = x.shape[dim]
        x = x.contiguous()
        gathered = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
        dist.all_gather(gathered, x, group=group)
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx, grad):
        # Reduce the complete gradient before selecting this group's local
        # shard. Unlike a reduce-scatter emulation based on source ranks, this
        # uses only subgroup-local indexing and works across backends.
        grad = grad.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        return (
            grad.narrow(ctx.dim, ctx.rank * ctx.shard_size, ctx.shard_size),
            None,
            None,
        )


@dataclass(frozen=True)
class CPContext:
    """Contiguous logical sequence shards in increasing process-group rank.

    Callers must compute local leaves with global document positions. K/V
    exchange is differentiable.
    """

    process_group: object = None

    @property
    def size(self):
        return (
            dist.get_world_size(self.process_group)
            if self.process_group is not None
            else 1
        )

    @property
    def rank(self):
        return (
            dist.get_rank(self.process_group) if self.process_group is not None else 0
        )

    def bounds(self, length):
        if self.size not in (1, 2, 4) or length % self.size:
            raise ValueError("CP requires 1/2/4 equal contiguous shards")
        t = length // self.size
        return self.rank * t, (self.rank + 1) * t

    def allgather(self, x, dim=1):
        """Rank-ordered differentiable gather for attention."""
        if self.size == 1:
            return x
        return _CPAllGather.apply(x, self.process_group, dim)

    def kv_allgather(self, k, v, dim=1):
        return self.allgather(k, dim), self.allgather(v, dim)


def init_distributed(device, world, rank, cp_size):
    """Shard parameters over all ranks. Neighboring ranks can also share a sequence."""
    if world == 1:
        return None, None
    from torch.distributed.device_mesh import init_device_mesh

    if device.type == "cuda":
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        dist.init_process_group(backend="gloo")
    mesh = init_device_mesh(device.type, (world,))
    cp = None
    if cp_size > 1:
        for start in range(0, world, cp_size):
            group = dist.new_group(list(range(start, start + cp_size)))
            if start <= rank < start + cp_size:
                cp = CPContext(group)
    return mesh, cp
