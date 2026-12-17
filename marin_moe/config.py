"""Model geometry and Marin training recipe."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .kernels import Backend, validate_backend


@dataclass(frozen=True)
class RouterConfig:
    N: int = 256
    k_bar: int = 4
    gamma_routed: float = 2.5

    def __post_init__(self) -> None:
        if not 0 < self.k_bar <= self.N or self.gamma_routed <= 0:
            raise ValueError("Invalid router configuration")


@dataclass(frozen=True)
class GrugMoeConfig:
    d: int = 512
    L: int = 6
    n_heads: int = 4
    n_kv_heads: int = 1
    vocab_size: int = 128256
    seq_len: int = 4096
    bs: int = 32
    steps: int = 10980
    router: RouterConfig = field(default_factory=RouterConfig)
    backend: Backend = "auto"
    d_ff_routed: int | None = None
    d_ff_shared: int | None = None
    gated_rank: int = 128
    qk_mult: float = 1.3
    sliding_window: int = 2048
    rope_theta: float = 10000.0
    half_rope: bool = True  # Rotate the first half of each query and key.
    long_rope: bool = True  # Also rotate on full-attention layers.
    pko: bool = True  # On long layers, shift the second key half back one token.
    xsa: bool = True  # Subtract the projection onto the current token’s value.
    embed_gated_norm: bool = True
    final_gated_norm: bool = True

    def __post_init__(self) -> None:
        if (
            min(
                self.d,
                self.L,
                self.n_heads,
                self.n_kv_heads,
                self.bs,
                self.seq_len,
                self.steps,
                self.vocab_size,
                self.gated_rank,
                self.sliding_window,
            )
            <= 0
            or self.d % self.n_heads
            or self.n_heads % self.n_kv_heads
            or self.head_dim % 4
        ):
            raise ValueError("Invalid GQA geometry")
        for width in (self.d_ff_routed, self.d_ff_shared):
            if width is not None and width <= 0:
                raise ValueError("Expert widths must be positive")
        validate_backend(self.backend)

    def with_expert_widths(self):
        """Resolve defaults only when allocating or saving, so replace(cfg, d=...) works."""
        return replace(
            self,
            d_ff_routed=self.d_ff_routed or self.d // 2,
            d_ff_shared=self.d_ff_shared or self.d,
        )

    @property
    def head_dim(self) -> int:
        return self.d // self.n_heads

    @property
    def tpb(self) -> int:
        return self.bs * self.seq_len

    @property
    def tokens(self) -> int:
        return self.tpb * self.steps

    def is_long(self, layer: int) -> bool:
        return layer % 4 == 3 or layer == self.L - 1

    @classmethod
    def rung(cls, rung: int) -> GrugMoeConfig:
        if rung not in range(1, 5):
            raise ValueError("Rung must be 1..4")
        d, L, q, kv, bs, steps = [
            (512, 6, 4, 1, 32, 10980),
            (768, 8, 6, 1, 64, 16875),
            (1024, 11, 8, 2, 128, 16080),
            (1280, 13, 10, 2, 256, 14325),
        ][rung - 1]
        return cls(d=d, L=L, n_heads=q, n_kv_heads=kv, bs=bs, steps=steps)

    @classmethod
    def smoke(cls, bs: int = 1, *, backend: Backend = "auto") -> GrugMoeConfig:
        """Small configuration for a local training run."""
        return cls(
            d=16,
            L=1,
            n_heads=2,
            n_kv_heads=1,
            vocab_size=32,
            seq_len=12,
            bs=bs,
            steps=10,
            gated_rank=4,
            backend=backend,
            router=RouterConfig(N=8, k_bar=2),
        )


@dataclass(frozen=True)
class OptimizerConfig:
    beta1: float = 0.9062
    momentum: float = 0.95
    warmup: float = 0.01
    min_lr_ratio: float = 0.0
    bf16_ns: bool = False  # Marin's reference runs used FP32 Newton-Schulz.

    def adam_lr(self, model: GrugMoeConfig) -> float:
        return 0.06602 * model.tokens ** (-0.395) * model.d ** (-0.150) * model.tpb**0.5

    def muonh_lr(self, model: GrugMoeConfig) -> float:
        return 13 / 3 * self.adam_lr(model)

    def epsilon(self, model: GrugMoeConfig) -> float:
        # Marin May Recipe, heuristic.py: epsilon_coeff * sqrt(tokens / tpb).
        return 9.676e-18 * (model.tokens / model.tpb) ** 0.5

    def beta2(self, model: GrugMoeConfig) -> float:
        return max(0.95, min(0.9999, 0.999 ** (model.tpb / 131072)))

    def multiplier(self, progress: float) -> float:
        if not 0 <= progress <= 1:
            raise ValueError("Progress must be in [0,1]")
        if progress < self.warmup:
            return progress / self.warmup
        return 1 - (1 - self.min_lr_ratio) * (progress - self.warmup) / (
            1 - self.warmup
        )
