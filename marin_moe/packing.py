"""Explicit document boundaries and padding for packed token batches."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenMetadata:
    """Immutable per-batch metadata; treat its tensor contents as read-only."""

    is_valid: Tensor
    is_bos: Tensor
    is_eos: Tensor

    def __post_init__(self) -> None:
        fields = (self.is_valid, self.is_bos, self.is_eos)
        if self.is_valid.ndim not in (1, 2) or any(
            x.shape != self.is_valid.shape
            or x.dtype != torch.bool
            or x.device != self.is_valid.device
            for x in fields
        ):
            raise ValueError(
                "Metadata must be equally shaped bool [T] or [B,T] tensors"
            )

    @cached_property
    def has_tokens(self) -> bool:
        return bool(self.is_valid.any())

    @cached_property
    def attention_layout(self):
        from .kernels.attention import PackedLayout

        return PackedLayout(self)

    def __getitem__(self, index) -> TokenMetadata:
        """Slice all document masks with the same row and time indices as the IDs."""
        return TokenMetadata(
            *(x[index] for x in (self.is_valid, self.is_bos, self.is_eos))
        )

    def batched(self) -> TokenMetadata:
        return self if self.is_valid.ndim == 2 else self._batched

    @cached_property
    def _batched(self) -> TokenMetadata:
        return TokenMetadata(
            *(x.unsqueeze(0) for x in (self.is_valid, self.is_bos, self.is_eos))
        )

    @classmethod
    def from_cu_seqlens(cls, cu_seqlens: Tensor, seq_len: int, doc_has_eos):
        if (
            cu_seqlens.ndim != 1
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
            or seq_len < 0
        ):
            raise ValueError("Expected one-dimensional integer packed offsets")
        bounds = cu_seqlens.tolist()
        if (
            not bounds
            or bounds[0] != 0
            or bounds[-1] > seq_len
            or any(a >= b for a, b in zip(bounds, bounds[1:]))
        ):
            raise ValueError("Invalid packed offsets")
        complete = (
            [doc_has_eos] * (len(bounds) - 1)
            if isinstance(doc_has_eos, bool)
            else list(doc_has_eos)
        )
        if len(complete) != len(bounds) - 1:
            raise ValueError("One completion flag per document")
        valid, bos, eos = (
            torch.zeros(seq_len, dtype=torch.bool, device=cu_seqlens.device)
            for _ in range(3)
        )
        for a, b, h in zip(bounds, bounds[1:], complete):
            valid[a:b] = True
            bos[a] = True
            eos[b - 1] = h
        return cls(valid, bos, eos)

    def check_continuation(self):
        self.batched()._check_fresh_document

    @cached_property
    def _check_fresh_document(self) -> bool:
        first = self.is_valid & (self.is_valid.long().cumsum(1) == 1)
        if bool((first & ~self.is_bos).any()):
            raise ValueError("Each packed sequence must start at a document boundary")
        return True

    @cached_property
    def _packing_checked(self) -> bool:
        m = self
        if not m.is_valid.shape[1]:
            return True
        idx = torch.arange(m.is_valid.shape[1], device=m.is_valid.device)
        prev = torch.where(m.is_valid, idx, -1).cummax(1).values
        prior = torch.cat((prev.new_full((prev.shape[0], 1), -1), prev[:, :-1]), 1)
        has_prior = prior >= 0
        at = prior.clamp_min(0)
        ended = m.is_eos.gather(1, at)
        # Transfers and slices need only shape checks. Validate marker values
        # here, once per model input, without synchronizing every tensor copy.
        invalid = (m.is_bos | m.is_eos) & ~m.is_valid
        mismatch = m.is_valid & has_prior & (m.is_bos != ended)
        if bool((invalid | mismatch).any()):
            raise ValueError("BOS must follow EOS and padding cannot carry markers")
        return True

    def check_packing(self) -> None:
        """Validate document markers once for the batch."""
        self.batched()._packing_checked
