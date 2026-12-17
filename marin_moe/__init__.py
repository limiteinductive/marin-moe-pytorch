"""PyTorch reproduction of Marin's May MoE recipe."""

import torch

if torch.__version__ < (2, 15):
    raise ImportError(
        "Marin MoE requires PyTorch 2.15 or newer for FSDP2 precision control. "
        f"Found {torch.__version__}. Install a current build for your hardware."
    )
