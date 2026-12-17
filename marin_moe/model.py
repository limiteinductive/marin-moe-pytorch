"""Grug transformer with a shared SwiGLU and top-k routed experts."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import GrugAttention
from .config import GrugMoeConfig
from .control import FP32Control
from .kernels.grouped_moe import grouped_moe
from .kernels.norms import chunked_nll, native_linear
from .norms import (
    GatedNorm,
    RMSNorm,
    cpu_generator,
    dense_linear,
    init_weight,
    local_tensor,
    resolve_seed,
    shard_dim0_bounds,
    silu,
)
from .packing import TokenMetadata
from .router import MarinQBRouter, RouterOutput


class SwiGLU(nn.Module):
    def __init__(
        self,
        d: int,
        width: int,
        backend="reference",
        *,
        _init=True,
        seed: int | None = None,
    ):
        super().__init__()
        self.backend = backend
        self.w_gate = nn.Parameter(torch.empty(width, d))
        self.w_up = nn.Parameter(torch.empty(width, d))
        self.w_down = nn.Parameter(torch.empty(d, width))
        if _init and not self.w_gate.is_meta:
            self.init_weights(resolve_seed(seed))

    def init_weights(self, seed: int, key="shared"):
        for name, w in self.named_parameters():
            init_weight(
                w, self.w_gate.shape[1], generator=cpu_generator(seed, f"{key}.{name}")
            )

    def forward(self, x: Tensor) -> Tensor:
        if self.backend != "reference":
            return native_linear(
                F.silu(native_linear(x, self.w_gate)) * native_linear(x, self.w_up),
                self.w_down,
            )
        # Pin SiLU's vector/scalar tails to each token, just like the
        # reference projections. A bulk SiLU can round differently when
        # a prefill is sliced into chunks or individual decode steps. Keep
        # the gate's native dtype (including BF16 rounding before the multiply).
        gate = dense_linear(x, self.w_gate)
        return dense_linear(
            silu(gate, fp32=False) * dense_linear(x, self.w_up), self.w_down
        )


@dataclass
class ModelOutput:
    """One microbatch. Only the summed loss participates in backpropagation."""

    nll: Tensor
    router_scores: list[Tensor]  # One detached [batch, time, experts] tensor per layer.


class GrugMoELayer(nn.Module):
    def __init__(
        self, config: GrugMoeConfig, layer: int, *, _init=True, seed: int | None = None
    ):
        super().__init__()
        self.config = config
        self.layer = layer
        self.attn_norm = RMSNorm(
            config.d, eps=1e-5, parametric=True, backend=config.backend
        )
        self.attn_gated_norm = GatedNorm(
            config.d, config.gated_rank, backend=config.backend, _init=False
        )
        self.mlp_norm = RMSNorm(
            config.d, eps=1e-5, parametric=True, backend=config.backend
        )
        self.mlp_gated_norm = GatedNorm(
            config.d, config.gated_rank, backend=config.backend, _init=False
        )
        self.attention = GrugAttention(config, layer, _init=False)
        config = config.with_expert_widths()
        self.shared = SwiGLU(config.d, config.d_ff_shared, config.backend, _init=False)
        self.w_gate_up = nn.Parameter(
            torch.empty(config.router.N, 2, config.d_ff_routed, config.d)
        )
        self.w_down = nn.Parameter(
            torch.empty(config.router.N, config.d, config.d_ff_routed)
        )
        self.router = MarinQBRouter(
            config.d, config.router, backend=config.backend, _init=False
        )

        if _init and not self.w_gate_up.is_meta:
            self.init_weights(resolve_seed(seed))

    @torch.no_grad()
    def init_weights(self, seed: int):
        key = f"layers.{self.layer}"
        for kind in ("attn", "mlp"):
            getattr(self, kind + "_norm").init_weights(seed)
            getattr(self, kind + "_gated_norm").init_weights(
                seed, f"{key}.{kind}_gated_norm"
            )
        self.attention.init_weights(seed, key + ".attention")
        self.shared.init_weights(seed, key + ".shared")
        for bank, names in (
            (self.w_gate_up, ("w_gate", "w_up")),
            (self.w_down, ("w_down",)),
        ):
            lo, hi = shard_dim0_bounds(bank)
            local = local_tensor(bank)
            for e in range(lo, hi):
                for j, name in enumerate(names):
                    w = local[e - lo, j] if len(names) == 2 else local[e - lo]
                    init_weight(
                        w,
                        self.config.d,
                        generator=cpu_generator(seed, f"{key}.experts.{e}.{name}"),
                    )
        self.router.init_weights(seed, key + ".router")

    def forward(
        self,
        h: Tensor,
        metadata: TokenMetadata,
        *,
        cp_context=None,
        global_metadata=None,
    ) -> tuple[Tensor, Tensor]:
        metadata = metadata.batched()
        h = h + self.attention(
            self.attn_gated_norm(self.attn_norm(h)),
            metadata,
            cp_context=cp_context,
            global_metadata=global_metadata,
        )
        x = self.mlp_gated_norm(self.mlp_norm(h))
        route = self.router(x, metadata)
        if self.config.backend == "reference":
            moe = self._reference_moe(x, metadata, route)
        else:
            shared = torch.where(metadata.is_valid[..., None], self.shared(x), 0.0)
            moe = grouped_moe(
                x,
                shared,
                self.w_gate_up,
                self.w_down,
                route.dispatch_ids,
                route.weights,
            )
        # The weights above carry gradients. The next step's bias uses only values.
        return h + moe, route.scores.detach()

    def _reference_moe(
        self, x: Tensor, metadata: TokenMetadata, route: RouterOutput
    ) -> Tensor:
        """Evaluate the selected experts one token at a time for small CPU checks."""
        rows = []
        for b in range(x.shape[0]):
            tokens = []
            for t in range(x.shape[1]):
                row = x[b, t]
                if not bool(metadata.is_valid[b, t]):
                    tokens.append(torch.zeros_like(row))
                    continue
                routed_sum = torch.zeros_like(row, dtype=torch.float32)
                for slot in range(route.dispatch_ids.shape[-1]):
                    expert = int(route.dispatch_ids[b, t, slot])
                    if expert < 0:
                        continue
                    gate = dense_linear(row, self.w_gate_up[expert, 0])
                    up = dense_linear(row, self.w_gate_up[expert, 1])
                    value = dense_linear(F.silu(gate) * up, self.w_down[expert])
                    routed_sum = routed_sum + route.weights[b, t, slot] * value.float()
                tokens.append((self.shared(row).float() + routed_sum).to(row.dtype))
            rows.append(torch.stack(tokens) if tokens else x[b, :0])
        moe = torch.stack(rows) if rows else torch.zeros_like(x)
        if torch.is_grad_enabled() and not bool((route.dispatch_ids >= 0).any()):
            # The reference dispatch skips unoccupied experts entirely.
            # Connect a true zero to both banks and to router scores
            # (which may also have no weighted slot). On all-padding
            # ranks the shared FFN and input norms are skipped as well.
            skipped = [self.w_gate_up, self.w_down, route.scores]
            if not metadata.has_tokens:
                skipped.extend((x, *self.shared.parameters()))
            touch = sum(p.reshape(-1)[:0].float().sum() for p in skipped)
            # Select the original output bit-for-bit, including signed
            # zeros; the unselected branch yields exact zero gradients.
            moe = torch.where(
                torch.ones((), device=moe.device, dtype=torch.bool),
                moe,
                touch.to(moe.dtype),
            )
        return moe


class GrugMoeModel(FP32Control, nn.Module):
    def __init__(self, config: GrugMoeConfig, *, seed: int | None = None):
        super().__init__()
        self.config = config
        self._fp32_names = ("output_proj",) if config.backend != "reference" else ()
        self.token_embed = nn.Embedding(
            config.vocab_size,
            config.d,
            _weight=torch.empty((config.vocab_size, config.d)),
        )
        self.embed_norm = RMSNorm(
            config.d, eps=1e-5, parametric=True, backend=config.backend
        )
        self.embed_gated_norm = (
            GatedNorm(config.d, config.gated_rank, backend=config.backend, _init=False)
            if config.embed_gated_norm
            else nn.Identity()
        )
        self.layers = nn.ModuleList(
            [GrugMoELayer(config, i, _init=False) for i in range(config.L)]
        )
        self.final_norm = RMSNorm(
            config.d, eps=1e-5, parametric=True, backend=config.backend
        )
        self.final_gated_norm = (
            GatedNorm(config.d, config.gated_rank, backend=config.backend, _init=False)
            if config.final_gated_norm
            else nn.Identity()
        )
        self.output_proj = nn.Parameter(torch.empty(config.vocab_size, config.d))
        if not self.token_embed.weight.is_meta:
            self.init_weights(resolve_seed(seed))

    def init_weights(self, seed: int):
        for name, w in (
            ("token_embed.weight", self.token_embed.weight),
            ("output_proj", self.output_proj),
        ):
            init_weight(w, self.config.d, generator=cpu_generator(seed, name))
        for kind in ("embed", "final"):
            getattr(self, kind + "_norm").init_weights(seed)
            norm = getattr(self, kind + "_gated_norm")
            if isinstance(norm, GatedNorm):
                norm.init_weights(seed, kind + "_gated_norm")
        for layer in self.layers:
            layer.init_weights(seed)

    def forward(
        self,
        input_ids: Tensor,
        metadata: TokenMetadata,
        *,
        cp_context=None,
        global_metadata=None,
        targets: Tensor | None = None,
    ) -> ModelOutput | Tensor:
        """With targets, return summed NLL and calibration scores. Otherwise return logits."""
        m = metadata.batched()
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
            if targets is not None and targets.ndim == 1:
                targets = targets.unsqueeze(0)
        if input_ids.shape != m.is_valid.shape:
            raise ValueError("Input and metadata mismatch")
        cp = cp_context is not None and cp_context.size > 1
        if cp:
            if global_metadata is None:
                raise ValueError("CP is a full-sequence training path")
            global_metadata.check_packing()
            global_metadata.check_continuation()
        m.check_packing()
        if not cp:
            m.check_continuation()
        if bool(
            (
                ((input_ids < 0) | (input_ids >= self.config.vocab_size)) & m.is_valid
            ).any()
        ):
            raise ValueError("Valid token ID outside vocabulary")
        safe_ids = torch.where(m.is_valid, input_ids, 0)
        h = self.embed_gated_norm(self.embed_norm(self.token_embed(safe_ids)))
        router_scores = []
        for layer in self.layers:
            h, scores = layer(
                h, m, cp_context=cp_context, global_metadata=global_metadata
            )
            router_scores.append(scores)
        hidden = self.final_gated_norm(self.final_norm(h))

        # The full vocabulary is too large to materialize for a training batch.
        if targets is not None and self.config.backend != "reference":
            return ModelOutput(
                chunked_nll(hidden, self.output_proj, targets), router_scores
            )

        if self.config.backend == "reference":
            logits = dense_linear(hidden, self.output_proj)
        else:
            # Match chunked_nll: the saved head is FP32, but on CUDA we
            # multiply BF16 operands and accumulate logits in FP32.
            weight = self.output_proj
            if hidden.is_cuda and hidden.dtype == torch.bfloat16:
                weight = weight.bfloat16()
            logits = native_linear(hidden, weight, fp32=True)
        if targets is None:
            return logits
        if targets.shape != input_ids.shape:
            raise ValueError("Targets must match input IDs")
        nll = F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), reduction="sum"
        )
        return ModelOutput(nll, router_scores)


def cast_training_storage(model: GrugMoeModel, dtype):
    """Cast training storage while preserving the FP32 vocabulary projection."""
    model._fp32_names = ("output_proj",)
    return model.to(dtype=dtype)


def build_sharded_model(
    config: GrugMoeConfig, mesh, device, seed: int | None, storage_dtype=None
) -> GrugMoeModel:
    """Shard before allocating storage so each rank initializes only its own rows."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    with torch.device("meta"):
        model = GrugMoeModel(config, seed=seed)
    if storage_dtype is not None:
        cast_training_storage(model, storage_dtype)

    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32
    )
    for layer in model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=policy)

    # FSDP casts the embedding to BF16 but keeps the vocabulary head in
    # FP32. The chunked loss controls rounding inside the projection.
    if config.backend != "reference":
        output = model.output_proj
        policy = replace(
            policy,
            param_dtype_override_fn=lambda p: torch.float32 if p is output else None,
        )
    fully_shard(model, mesh=mesh, mp_policy=policy)
    model.to_empty(device=device)
    if seed is not None:  # Checkpoint loading overwrites every tensor.
        model.init_weights(seed)
    return model
