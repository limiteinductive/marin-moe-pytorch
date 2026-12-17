"""Fixed top-k routing with an expert bias estimated from score quantiles."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import RouterConfig
from .control import FP32Control, gather_rows
from .distributed import histogram_quantile, use_histogram
from .kernels.norms import native_linear
from .kernels.router import combine_weights
from .norms import cpu_generator, init_weight, linear_fp32, resolve_seed, sigmoid
from .packing import TokenMetadata


@dataclass
class RouterOutput:
    dispatch_ids: Tensor  # [..., k], with -1 for unused slots
    weights: Tensor  # [..., k], aligned with dispatch_ids
    scores: Tensor  # [..., experts], before the balancing bias


def kth_largest(rows: Tensor, rate: float, offset: int = 0) -> Tensor:
    """Midpoint cutoff with fractional quotas staggered across experts."""
    n_rows, n_experts = rows.shape
    if not n_rows or not 0 <= rate <= 1:
        raise ValueError("Nonempty scores and valid rate required")
    if rate == 0:
        return rows.amax(0)
    values = rows.sort(dim=0, descending=True).values
    floor = values[-1] - (1 + values.abs().amax(0)) * torch.finfo(rows.dtype).eps
    if rate == 1:
        return floor
    base, extra = divmod(round(n_rows * rate * n_experts), n_experts)
    experts = torch.arange(n_experts, device=rows.device)
    k = base + ((experts + offset) % n_experts < extra).long()
    lo = values[(k - 1).clamp(0, n_rows - 1), experts]
    hi = values[k.clamp(0, n_rows - 1), experts]
    cut = lo + (hi - lo) * 0.5
    return torch.where(k == 0, values[0], torch.where(k == n_rows, floor, cut))


def _valid_mask(scores, valid):
    return valid.unsqueeze(0) if scores.ndim == 3 and valid.ndim == 1 else valid


class MarinQBRouter(FP32Control, nn.Module):
    _fp32_names = ("router_bias",)

    def __init__(
        self,
        d: int,
        config: RouterConfig = RouterConfig(),
        backend="reference",
        *,
        _init=True,
        seed: int | None = None,
    ):
        super().__init__()
        self.config = config
        self.backend = backend
        self.W_R = nn.Parameter(torch.empty(config.N, d))
        self.register_buffer("router_bias", torch.zeros(config.N, dtype=torch.float32))
        self.register_buffer("steps", torch.zeros((), dtype=torch.int64))
        if _init and not self.W_R.is_meta:
            self.init_weights(resolve_seed(seed))

    @torch.no_grad()
    def init_weights(self, seed: int, key="router"):
        init_weight(
            self.W_R,
            self.W_R.shape[1],
            generator=cpu_generator(seed, key + ".W_R_real"),
        )
        self.router_bias.zero_()
        self.steps.zero_()

    def forward(self, x: Tensor, metadata: TokenMetadata) -> RouterOutput:
        c = self.config
        scores = (
            linear_fp32(x, self.W_R)
            if self.backend == "reference"
            else native_linear(x, self.W_R, fp32=True)
        )
        # Bias selects experts. The original scores set their mixture weights.
        biased = scores + self.router_bias
        ranked = torch.where(torch.isnan(biased), -torch.inf, biased)
        candidates = ranked.argsort(dim=-1, descending=True, stable=True)[
            ..., : c.k_bar
        ]
        valid = _valid_mask(scores, metadata.is_valid).unsqueeze(-1)
        real = valid & ~torch.isnan(scores.gather(-1, candidates))
        if self.backend == "reference":
            q = sigmoid(torch.nan_to_num(scores.gather(-1, candidates), nan=-torch.inf))
            qs = torch.where(real, q, q.detach())
            denominator = torch.zeros_like(q[..., 0]) + 1e-9
            for slot in range(c.k_bar):
                denominator = denominator + qs[..., slot]
            weights = torch.where(
                real, c.gamma_routed * q / denominator.unsqueeze(-1), 0.0
            )
        else:
            weights, _ = combine_weights(scores, candidates, real, c.gamma_routed, 1e-9)
        return RouterOutput(torch.where(real, candidates, -1), weights, scores)

    def _residual(self, scores):
        # Compare each expert's unbiased score to the first losing score.
        alpha = (
            (scores + self.router_bias)
            .sort(descending=True)
            .values[:, self.config.k_bar]
        )
        return scores - alpha[:, None]

    @torch.no_grad()
    def update(
        self,
        scores: Tensor,
        valid: Tensor,
        *,
        process_group=None,
        calibration="auto",
    ) -> None:
        """Set the centered bias for the next training step."""
        c = self.config
        valid = _valid_mask(scores, valid)
        if scores.shape != (*valid.shape, c.N):
            raise ValueError("Expected one router score per token and expert")
        scores = scores[valid]
        histogram = use_histogram(process_group, calibration)
        exact_global = calibration == "exact" and process_group is not None
        if c.k_bar == c.N:  # No losing score and no balancing to do.
            return
        rate, offset = c.k_bar / c.N, self.steps
        if histogram:
            beta, total = histogram_quantile(
                self._residual(scores), rate, offset, process_group=process_group
            )
        else:
            residual = self._residual(scores)
            if exact_global:
                residual = gather_rows(residual, process_group)
            total = len(residual)
            if not total:
                return
            beta = kth_largest(residual, rate, offset)
            if not exact_global:
                # Preserve the original single-rank FP32 rounding.
                beta = (beta * total) / total
        if total:
            self.router_bias.copy_(-(beta - beta.mean()))
            self.steps.add_(1)
