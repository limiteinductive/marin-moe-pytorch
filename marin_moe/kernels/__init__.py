"""Optimized kernels for training on packed documents."""

from typing import Literal

Backend = Literal["auto", "reference"]


def validate_backend(backend: str) -> None:
    if backend not in ("auto", "reference"):
        raise ValueError(f"Unknown backend: {backend}")
