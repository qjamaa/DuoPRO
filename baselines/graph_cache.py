"""Read the graph tensors from the PROTAC-8K archive."""

import os
import io
from pathlib import Path
import pickletools
import zipfile

ARCHIVE = Path(os.environ["DUOPRO_GRAPH_ARCHIVE"])
ALLOWED = {
    "collections OrderedDict",
    "torch FloatStorage",
    "torch LongStorage",
    "torch._utils _rebuild_tensor_v2",
    "torch_geometric.data.data Data",
    "torch_geometric.data.data DataEdgeAttr",
    "torch_geometric.data.data DataTensorAttr",
    "torch_geometric.data.storage GlobalStorage",
}


def load_checked(archive, name):
    import torch

    payload = archive.read("PROTAC-8K/processed/" + name + ".pt")
    with zipfile.ZipFile(io.BytesIO(payload)) as inner:
        pkl = inner.read(next(n for n in inner.namelist() if n.endswith("/data.pkl")))
        ops = list(pickletools.genops(pkl))
        if any(
            op.name in {"STACK_GLOBAL", "EXT1", "EXT2", "EXT4", "INST", "OBJ"} for op, _, _ in ops
        ):
            raise ValueError("Unexpected pickle opcode")
        globals_used = {arg for op, arg, _ in ops if op.name == "GLOBAL"}
        if not globals_used <= ALLOWED:
            raise ValueError(f"Unexpected globals: {globals_used - ALLOWED}")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
