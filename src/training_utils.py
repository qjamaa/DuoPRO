from __future__ import annotations


import hashlib

import os

import random

from pathlib import Path

import numpy as np

import torch


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)

def label_summary(rows: list[dict[str, str]]) -> dict[str, int]:
    labels = [int(row["label"]) for row in rows]
    return {"rows": len(rows), "good": sum(labels), "bad": len(labels) - sum(labels)}

def apply_balance_strategy(
    rows: list[dict[str, str]], strategy: str, seed: int
) -> tuple[list[dict[str, str]], float | None]:
    positive = [row for row in rows if int(row["label"]) == 1]
    negative = [row for row in rows if int(row["label"]) == 0]
    randomizer = random.Random(seed)
    if strategy == "undersample":
        if len(positive) < len(negative):
            balanced = positive + randomizer.sample(negative, len(positive))
        else:
            balanced = randomizer.sample(positive, len(negative)) + negative
        randomizer.shuffle(balanced)
        return balanced, None
    if strategy == "oversample":
        if len(positive) < len(negative):
            balanced = negative + randomizer.choices(positive, k=len(negative))
        else:
            balanced = positive + randomizer.choices(negative, k=len(positive))
        randomizer.shuffle(balanced)
        return balanced, None
    if strategy == "weighted":
        return rows, len(negative) / len(positive)
    return rows, None
