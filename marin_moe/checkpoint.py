"""Rank-local DCP payloads with an atomic checkpoint directory commit."""

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
from torch import distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor

from .config import GrugMoeConfig, RouterConfig
from .distributed import init_distributed
from .model import GrugMoeModel, build_sharded_model, cast_training_storage


def _checkpoint_path(path):
    path = Path(path).expanduser().resolve()
    if path.name.endswith(".tmp"):
        raise ValueError(f"Checkpoint staging directory: {path}")
    return path


def _ranks(group):
    return (
        (dist.get_rank(group), dist.get_world_size(group))
        if group is not None
        else (0, 1)
    )


def _run_on_ranks(action, group, *, leader_only=False):
    """Propagate I/O failures before peers enter the next collective."""
    rank, world = _ranks(group)
    error = result = None
    if not leader_only or rank == 0:
        try:
            result = action()
        except (Exception, dcp.CheckpointException) as exc:
            error = exc
    if world > 1:
        errors = [None] * world
        dist.all_gather_object(errors, repr(error) if error else None, group=group)
        if error is None and any(item is not None for item in errors):
            raise RuntimeError(f"Checkpoint operation failed on another rank: {errors}")
    if error is not None:
        raise error
    return result


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _get_rng(device):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "mps": torch.mps.get_rng_state() if device.type == "mps" else None,
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
    }


def _set_rng(state, device):
    algorithm, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state(
        (algorithm, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached)
    )
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    if state["mps"] is not None:
        torch.mps.set_rng_state(state["mps"])


def save_checkpoint(path, model, optimizer, stream, *, step, extra, device, group=None):
    """Save exact model, optimizer, data and RNG state to shared storage."""
    path = _checkpoint_path(path)
    rank, world = _ranks(group)

    def prepare():
        if path.exists():
            raise FileExistsError(f"Checkpoint already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return tempfile.mkdtemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)

    def write():
        tensors = {
            f"model:{key}": _local(value).detach()
            for key, value in model.state_dict().items()
        }
        opt_state = optimizer.state_dict()
        for key, values in opt_state["state"].items():
            opt_state["state"][key] = values.copy()
            for name, value in values.items():
                if isinstance(value, torch.Tensor):
                    field = f"optimizer:{key}:{name}"
                    tensors[field] = _local(value).detach()
                    del opt_state["state"][key][name]
        buffer = io.BytesIO()
        torch.save(
            {
                "step": step,
                "rank": rank,
                "world": world,
                "data": stream.state_dict(),
                "rng": _get_rng(device),
                "optimizer": opt_state,
                "extra": extra,
            },
            buffer,
        )
        tensors["runtime"] = buffer.getvalue()
        dcp.save(tensors, checkpoint_id=staging / f"rank-{rank:05d}", no_dist=True)

    def commit():
        (staging / "complete.json").write_text(
            json.dumps({"format_version": 1, "world_size": world})
        )
        staging.rename(path)

    staging_names = [_run_on_ranks(prepare, group, leader_only=True)]
    if world > 1:
        dist.broadcast_object_list(
            staging_names, src=dist.get_global_rank(group, 0), group=group
        )
    staging = Path(staging_names[0])
    try:
        _run_on_ranks(write, group)
        _run_on_ranks(commit, group, leader_only=True)
    finally:
        if rank == 0 and staging.is_dir():
            shutil.rmtree(staging, ignore_errors=True)
    return path


def read_checkpoint_runtime(path, *, group=None, single_reader=False):
    path = _checkpoint_path(path)
    rank, world = _ranks(group)

    def read():
        if not path.exists():
            hint = ""
            if path.name.startswith("step_") and (path.parent / "branch_80").is_dir():
                hint = " The checkpoint at 80% is named branch_80."
            raise FileNotFoundError(f"No checkpoint at {path}.{hint}")
        marker = path / "complete.json"
        if not marker.is_file():
            raise ValueError(f"Incomplete checkpoint: {path}")
        info = json.loads(marker.read_text())
        if info.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format")
        if info["world_size"] != world and not single_reader:
            raise ValueError("Checkpoint requires the same world size")
        reader = dcp.FileSystemReader(path / f"rank-{rank:05d}")
        state = {"runtime": None}
        dcp.load(state, storage_reader=reader, no_dist=True)
        runtime = torch.load(
            io.BytesIO(state["runtime"]), weights_only=True, map_location="cpu"
        )
        if (runtime["rank"], runtime["world"]) != (rank, info["world_size"]):
            raise ValueError("Checkpoint rank mismatch")
        return runtime

    return _run_on_ranks(read, group)


def _read_tensors(path, rank, model, *, optimizer=False):
    reader = dcp.FileSystemReader(_checkpoint_path(path) / f"rank-{rank:05d}")
    state = model.state_dict()
    tensors = {f"model:{key}": _local(value) for key, value in state.items()}
    if optimizer:
        for name, meta in reader.read_metadata().state_dict_metadata.items():
            if name.startswith("optimizer:"):
                tensors[name] = torch.empty(meta.size, dtype=meta.properties.dtype)
    dcp.load(tensors, storage_reader=reader, no_dist=True)
    model.load_state_dict(state)
    return tensors


def enable_determinism():
    """Set cuBLAS workspace policy before the first CUDA matrix multiply."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


@contextmanager
def open_checkpoint(path, *, deterministic=False):
    """Run standalone scoring on one process or the original torchrun ranks."""
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    mode = torch.get_deterministic_debug_mode()
    try:
        mesh, _ = init_distributed(
            device,
            int(os.getenv("WORLD_SIZE", 1)),
            int(os.getenv("RANK", 0)),
            cp_size=1,
        )
        model, runtime = load_model(path, device=device, mesh=mesh)
        if mesh is None and runtime["world"] > 1:
            # Match FSDP's forward precision on the unsharded model.
            model.bfloat16()
        if deterministic or runtime["extra"].get("deterministic"):
            enable_determinism()
        yield model, runtime, mesh.get_group() if mesh is not None else None
    finally:
        torch.set_deterministic_debug_mode(mode)
        if dist.is_initialized():
            dist.destroy_process_group()


def _read_shards(path, model, world):
    """FSDP2 splits each parameter on axis zero and replicates router buffers."""
    path = _checkpoint_path(path)
    params = dict(model.named_parameters())
    state = model.state_dict()
    for rank in range(world):
        # Load directly into the destination views. A short final chunk
        # can leave a rank with no rows, e.g. two gates on four ranks.
        shard = {}
        for name, tensor in state.items():
            if name in params:
                rows = (tensor.size(0) + world - 1) // world
                tensor = tensor[rank * rows : (rank + 1) * rows]
            elif rank:
                continue
            if tensor.numel():
                shard[f"model:{name}"] = tensor
        dcp.load(shard, checkpoint_id=path / f"rank-{rank:05d}", no_dist=True)


def load_model(path, *, device="cpu", mesh=None):
    """Read weights and router buffers without creating a trainer or opening data."""
    group = mesh.get_group() if mesh is not None else None
    runtime = read_checkpoint_runtime(path, group=group, single_reader=mesh is None)
    extra = runtime["extra"]
    cfg = extra["config"].copy()
    cfg["router"] = RouterConfig(**cfg["router"])
    config = GrugMoeConfig(**cfg)
    storage = {
        "None": None,
        "torch.float32": torch.float32,
        "torch.bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
    }
    dtype = storage[extra["storage_dtype"]]
    if mesh is None:
        with torch.device("meta"):
            model = GrugMoeModel(config)
        if dtype is not None:
            cast_training_storage(model, dtype)
        model.to_empty(device=device)
    else:
        model = build_sharded_model(
            config, mesh, device, seed=None, storage_dtype=dtype
        )
    if mesh is None and runtime["world"] > 1:
        _read_shards(path, model, runtime["world"])
    else:
        _run_on_ranks(lambda: _read_tensors(path, runtime["rank"], model), group)
    return model.eval(), runtime


def load_checkpoint(path, model, optimizer, stream, *, runtime, device, group=None):
    """Restore this rank's tensors after the caller validates run configuration."""

    def load():
        stream.load_state_dict(runtime["data"])
        tensors = _read_tensors(path, runtime["rank"], model, optimizer=True)
        opt_state = runtime["optimizer"]
        for field, value in tensors.items():
            if field.startswith("optimizer:"):
                _, index, name = field.split(":", 2)
                opt_state["state"][int(index)][name] = value
        optimizer.load_state_dict(opt_state)
        _set_rng(runtime["rng"], device)

    _run_on_ranks(load, group)


def _rolling_checkpoints(folder):
    return sorted(
        (
            path
            for path in folder.glob("step_*")
            if path.name[5:].isdigit() and (path / "complete.json").is_file()
        ),
        key=lambda path: int(path.name[5:]),
    )


def check_run_directory(folder, last_checkpoint, milestone_step, *, group=None):
    """A stale run can prune its own new checkpoint on its first save."""

    def check():
        rolling = _rolling_checkpoints(folder)
        latest = rolling[-1] if rolling else None
        branch = folder / "branch_80"
        if (branch / "complete.json").is_file() and (
            latest is None or int(latest.name[5:]) < milestone_step
        ):
            latest = branch
        if latest is not None and latest.resolve() != last_checkpoint:
            raise FileExistsError(
                f"Existing run in {folder}. Use --resume {latest} or a fresh checkpoint directory."
            )

    _run_on_ranks(check, group, leader_only=True)


def prune_step_checkpoints(folder, *, group=None):
    """Keep the two latest rolling checkpoints alongside the 80% checkpoint."""

    def prune():
        for path in _rolling_checkpoints(folder)[:-2]:
            shutil.rmtree(path)

    _run_on_ranks(prune, group, leader_only=True)
