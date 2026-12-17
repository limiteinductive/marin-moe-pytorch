"""Document-local causal grouped-query attention."""

from __future__ import annotations
import torch
from torch import Tensor, nn
from .config import GrugMoeConfig
from .packing import TokenMetadata
from .norms import (
    RMSNorm,
    dense_linear,
    init_weight,
    fixed_sum,
    cpu_generator,
    resolve_seed,
    local_tensor,
)


def half_rope(x: Tensor, t: int, theta: float) -> Tensor:
    n = x.shape[-1] // 2
    inv = theta ** (-torch.arange(0, n, 2, device=x.device, dtype=torch.float32) / n)
    angle = (t - 1) * inv
    a, b = x[..., : n // 2], x[..., n // 2 : n]
    return torch.cat(
        (
            a * angle.cos() - b * angle.sin(),
            a * angle.sin() + b * angle.cos(),
            x[..., n:],
        ),
        -1,
    ).to(x.dtype)


class GrugAttention(nn.Module):
    def __init__(
        self, config: GrugMoeConfig, layer: int, *, _init=True, seed: int | None = None
    ):
        super().__init__()
        self.config, self.long = config, config.is_long(layer)
        d, h, kv = config.d, config.head_dim, config.n_kv_heads
        self.w_q = nn.Parameter(torch.empty(config.n_heads * h, d))
        self.w_k = nn.Parameter(torch.empty(kv * h, d))
        self.w_v = nn.Parameter(torch.empty(kv * h, d))
        self.w_o = nn.Parameter(torch.empty(d, config.n_heads * h))
        self.attn_gate = nn.Parameter(torch.zeros(config.n_heads, d))
        self.qk_norm = RMSNorm(h, backend=config.backend)
        if _init and not self.w_q.is_meta:
            self.init_weights(resolve_seed(seed))

    @torch.no_grad()
    def init_weights(self, seed: int, key="attention"):
        for name in ("w_q", "w_k", "w_v", "w_o"):
            init_weight(
                getattr(self, name),
                self.config.d,
                generator=cpu_generator(seed, f"{key}.{name}"),
            )
        local_tensor(self.attn_gate).zero_()

    def forward(
        self,
        x: Tensor,
        metadata: TokenMetadata,
        *,
        cp_context=None,
        global_metadata=None,
    ) -> Tensor:
        c = self.config
        B, T, _ = x.shape
        m = metadata.batched()
        if cp_context is not None and cp_context.size > 1:
            if c.backend == "reference" or global_metadata is None:
                raise ValueError(
                    "CP requires fast full-sequence training with global metadata"
                )
            from .kernels.attention import fast_attention

            return fast_attention(self, x, m, cp_context, global_metadata.batched())
        if c.backend != "reference":
            from .kernels.attention import fast_attention

            return fast_attention(self, x, m)

        if not m.has_tokens:
            # The rowwise oracle would skip every projection. Keep its input
            # and parameter gradients present (exact zeros) for an uneven
            # FSDP2 microbatch, without evaluating padded attention.
            empty = torch.zeros_like(x)
            if torch.is_grad_enabled():
                touch = x.reshape(-1)[:0].float().sum()
                for param in self.parameters():
                    touch = touch + param.reshape(-1)[:0].float().sum()
                empty = empty + touch.to(x.dtype)
            return empty

        batch_out = []
        group = c.n_heads // c.n_kv_heads
        for b in range(B):
            tokens = []
            for i in range(T):
                row = x[b, i]
                if not bool(m.is_valid[b, i]):
                    tokens.append(torch.zeros_like(row))
                    continue
                if bool(m.is_bos[b, i]):
                    keys = x.new_empty((0, c.n_kv_heads, c.head_dim))
                    values = torch.empty_like(keys)
                    previous = x.new_zeros((c.n_kv_heads, c.head_dim))
                    t = 0
                t += 1
                q = dense_linear(row, self.w_q).reshape(c.n_heads, c.head_dim)
                k = dense_linear(row, self.w_k).reshape(c.n_kv_heads, c.head_dim)
                v = dense_linear(row, self.w_v).reshape(c.n_kv_heads, c.head_dim)
                raw_k = k
                if self.long and c.pko:
                    n = c.head_dim // 2
                    k = torch.cat((k[..., :n], previous[..., n:]), -1)
                previous = raw_k
                q, k = self.qk_norm(q), self.qk_norm(k)
                if c.half_rope and (not self.long or c.long_rope):
                    q, k = half_rope(q, t, c.rope_theta), half_rope(k, t, c.rope_theta)
                q = q * c.qk_mult
                keys = torch.cat((keys, k.unsqueeze(0)))
                values = torch.cat((values, v.unsqueeze(0)))
                if not self.long:
                    keys, values = (
                        keys[-c.sliding_window :],
                        values[-c.sliding_window :],
                    )
                keys_h, values_h = (
                    keys.repeat_interleave(group, 1),
                    values.repeat_interleave(group, 1),
                )
                scores = fixed_sum(
                    keys_h.float() * q.float().unsqueeze(0)
                ) * c.head_dim ** (-0.5)
                probs = scores.softmax(dim=0)
                y = (probs.unsqueeze(-1) * values_h).sum(0)
                aligned = v.repeat_interleave(group, 0)
                if c.xsa:
                    y = (
                        y
                        - (
                            fixed_sum(y * aligned)
                            / (fixed_sum(aligned.square()) + 1e-6)
                        ).unsqueeze(-1)
                        * aligned
                    )
                y = y * (2 * dense_linear(row, self.attn_gate).sigmoid()).unsqueeze(-1)
                tokens.append(dense_linear(y.to(row.dtype).reshape(-1), self.w_o))
            batch_out.append(torch.stack(tokens))
        return torch.stack(batch_out)
