"""Marin Adam, AdamH, and MuonH with FP32 optimizer state."""

from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.distributed.tensor import DTensor, Shard, Replicate
from .config import GrugMoeConfig, OptimizerConfig


QUINTIC_NS_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def orthogonalize(matrix: Tensor, steps: int = 5, bf16_ns: bool = False) -> Tensor:
    """Quintic Newton-Schulz in FP32 by default (including CUDA).

    BF16 iterations are opt-in; normalization and output remain FP32.
    """
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        x = matrix.float()
        transposed = x.shape[-2] > x.shape[-1]
        if transposed:
            x = x.transpose(-1, -2)
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-8)
        if bf16_ns:
            x = x.to(torch.bfloat16)
        # Out-of-place add can normalize strides on empty or singleton axes.
        reuse_scaled = min(x.shape) > 1
        for i in range(steps):
            a_c, b_c, c_c = QUINTIC_NS_COEFFS[i % len(QUINTIC_NS_COEFFS)]
            a = x @ x.transpose(-1, -2)
            # Reuse the scaled temporaries. Keep multiply and add separate
            # so each product rounds before the addition, even on CUDA.
            poly = (b_c * a).add_((a @ a).mul_(c_c))
            scaled = a_c * x
            x = scaled.add_(poly @ x) if reuse_scaled else scaled + poly @ x
        x = x.float()
    return x.transpose(-1, -2) if transposed else x


def project_update(
    p: Tensor, u: Tensor, lr: float, *, out: Tensor | None = None
) -> Tensor:
    """FP32 Frobenius hyperball update. The result can overwrite p."""
    x = p.float()
    norm = x.norm(dim=(-2, -1), keepdim=True)
    candidate = x - lr * u * norm / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-10)
    scale = norm.clamp_min(1e-10) / candidate.norm(
        dim=(-2, -1), keepdim=True
    ).clamp_min(1e-10)
    return torch.mul(candidate, scale, out=out)


def _local(p):
    return p.to_local() if isinstance(p, DTensor) else p


def _full(p, local):
    return DTensor.from_local(
        local,
        p.device_mesh,
        p.placements,
        shape=p.shape,
        stride=p.stride(),
        run_check=False,
    ).full_tensor()


def _check_placements(p):
    if any(type(place) not in (Shard, Replicate) for place in p.placements):
        raise ValueError(
            "Optimizer supports only plain Shard and Replicate placements (not _StridedShard)"
        )


def _gather_pair(p, master, update):
    _check_placements(p)
    # One collective for a dense row-sharded matrix, gathering master and
    # update together along their unsharded column axis.
    if all(not isinstance(place, Shard) or place.dim == 0 for place in p.placements):
        pair = torch.cat((master, update), dim=-1)
        shape = (*p.shape[:-1], p.shape[-1] * 2)
        stride = torch.empty(shape, device="meta").stride()
        full = DTensor.from_local(
            pair,
            p.device_mesh,
            p.placements,
            shape=torch.Size(shape),
            stride=stride,
            run_check=False,
        ).full_tensor()
        return full.chunk(2, dim=-1)
    return _full(p, master), _full(p, update)


def _dense_sharded(p):
    return isinstance(p, DTensor) and any(
        isinstance(place, Shard) and place.dim >= p.ndim - 2 for place in p.placements
    )


def _slice_local(p, full):
    _check_placements(p)
    for mesh_dim, placement in enumerate(p.placements):
        if isinstance(placement, Shard):
            n = full.shape[placement.dim]
            size = p.device_mesh.size(mesh_dim)
            chunk = (n + size - 1) // size
            start = min(n, chunk * p.device_mesh.get_local_rank(mesh_dim))
            full = full.narrow(placement.dim, start, min(chunk, n - start))
    return full


def _master(p, state):
    local = _local(p)
    if p.dtype == torch.float32:
        return local
    if "master_param" not in state:
        state["master_param"] = local.detach().float().clone()
    return state["master_param"]


def _moment(state, name, grad):
    if name not in state:
        state[name] = torch.zeros_like(grad)
    return state[name]


class MarinOptimizer(Optimizer):
    """Adam, AdamH, and MuonH groups with FP32 local optimizer state."""

    def load_state_dict(self, state_dict):
        # The standard loader casts floating state to parameter dtype.
        super().load_state_dict(state_dict)
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for key, p in zip(saved_group["params"], group["params"]):
                saved = state_dict["state"].get(key, {})
                for name in (
                    "master_param",
                    "momentum_buffer",
                    "exp_avg",
                    "exp_avg_sq",
                ):
                    if name in saved:
                        self.state[p][name] = (
                            _local(saved[name])
                            .to(device=_local(p).device, dtype=torch.float32)
                            .clone()
                        )

    def __init__(self, groups: list[dict]):
        super().__init__(
            groups,
            dict(
                lr=0.0,
                betas=(0.9062, 0.999),
                momentum=0.95,
                eps=1e-8,
                bf16_ns=False,
            ),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            kind = group["kind"]
            bf16_ns = group.get("bf16_ns", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if isinstance(p, DTensor):
                    _check_placements(p)
                grad = _local(p.grad).float()
                state = self.state[p]
                master = _master(p, state)
                dense = kind in {"muonh", "adamh"} and _dense_sharded(p)
                if kind == "muonh":
                    buf = _moment(state, "momentum_buffer", grad)
                    beta = group["momentum"]
                    buf.mul_(beta).add_(grad)
                    # At zero LR only the optimizer state advances.
                    if lr == 0:
                        continue
                    update = grad + beta * buf
                    if not dense:
                        update = orthogonalize(update, bf16_ns=bf16_ns)
                else:
                    b1, b2 = group["betas"]
                    m = _moment(state, "exp_avg", grad)
                    v = _moment(state, "exp_avg_sq", grad)
                    step = state.get("step", 0) + 1
                    state["step"] = step
                    m.lerp_(grad, 1 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
                    if lr == 0:
                        continue
                    update = (m / (1 - b1**step)) / (
                        v.sqrt() / (1 - b2**step) ** 0.5 + group["eps"]
                    )
                if kind in {"muonh", "adamh"}:
                    if dense:
                        full_master, full_update = _gather_pair(p, master, update)
                        if kind == "muonh":
                            full_update = orthogonalize(full_update, bf16_ns=bf16_ns)
                        master.copy_(
                            _slice_local(
                                p, project_update(full_master, full_update, lr)
                            )
                        )
                    else:
                        project_update(master, update, lr, out=master)
                else:
                    master.add_(update, alpha=-lr)
                if p.dtype != torch.float32:
                    _local(p).copy_(master)
        return loss


def parameter_groups(
    model: nn.Module, config: GrugMoeConfig, opt: OptimizerConfig = OptimizerConfig()
) -> list[dict]:
    groups = {"muonh": [], "adamh": [], "adam": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Wrappers such as torch.compile and DDP prepend module names.
        path = "." + name
        if path.endswith(".output_proj"):
            kind = "adamh"
        elif (
            p.ndim < 2
            or path.endswith((".token_embed.weight", ".attn_gate", ".W_R"))
            or ".router." in path
        ):
            kind = "adam"
        else:
            kind = "muonh"
        groups[kind].append(p)
    return [
        {
            "params": params,
            "kind": kind,
            "lr": opt.adam_lr(config) if kind == "adam" else opt.muonh_lr(config),
            "betas": (opt.beta1, opt.beta2(config)),
            "momentum": opt.momentum,
            "eps": opt.epsilon(config),
            "bf16_ns": opt.bf16_ns,
        }
        for kind, params in groups.items()
    ]


def build_optimizer(
    model: nn.Module, config: GrugMoeConfig, opt: OptimizerConfig = OptimizerConfig()
) -> MarinOptimizer:
    return MarinOptimizer(parameter_groups(model, config, opt))


def set_schedule(
    optimizer: Optimizer,
    model_config: GrugMoeConfig,
    progress: float,
    opt: OptimizerConfig = OptimizerConfig(),
) -> float:
    """Apply the learning-rate schedule and return its multiplier."""
    ratio = opt.multiplier(progress)
    for group in optimizer.param_groups:
        group["lr"] = ratio * (
            opt.adam_lr(model_config)
            if group["kind"] == "adam"
            else opt.muonh_lr(model_config)
        )
    return ratio
