"""Save model and random number generator states after each epoch."""

import json
import os
import random
from pathlib import Path
import numpy as np
import torch


def configure_deterministic_training(device):
    import torch_geometric.typing

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # Native maximum reduction handles ties without the CUDA extension's
    # nondeterministic choice of which input receives the gradient.
    torch_geometric.typing.WITH_TORCH_SCATTER = False
    return {
        "device": device,
        "deterministic_algorithms": True,
        "graph_max_reduction": "pytorch_native",
    }


def protocol_text(path):
    return Path(path).read_text(encoding="utf-8")


def write_frozen_protocol(path, protocol, normalize):
    if path.exists():
        current = json.loads(protocol_text(path))
        if normalize(current) != protocol:
            raise ValueError(f"Training settings differ in {path}; select a new run directory")
        if current == protocol:
            return
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def same_protocol(saved, current, normalize):
    if normalize is not None:
        return normalize(json.loads(saved)) == normalize(json.loads(current))
    return saved == current


def save_resume(path, model, optimizer, progress, protocol, scheduler=None, generators=None):
    state = {
        "protocol": protocol_text(protocol),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "progress": progress,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "generators": {k: g.get_state() for k, g in (generators or {}).items()},
    }
    temporary = Path(str(path) + ".partial")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_resume(
    path, model, optimizer, protocol, scheduler=None, generators=None, *, normalize=None
):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not same_protocol(state["protocol"], protocol_text(protocol), normalize):
        raise ValueError("Resume checkpoint belongs to a different frozen protocol")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    for k, g in (generators or {}).items():
        g.set_state(state["generators"][k])
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["progress"]
