from __future__ import annotations



import hashlib





import numpy as np


import torch

import torch.nn.functional as F



from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)



from torch.utils.data import DataLoader

from graph_model import ComponentDMPNNESM2Classifier, move_component_batch


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

def metric_values(labels: list[int], probabilities: list[float]) -> dict[str, object]:
    predictions = [int(value >= 0.5) for value in probabilities]
    fpr, tpr, _ = roc_curve(labels, probabilities)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "auc": float(roc_auc_score(labels, probabilities)),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }

def evaluate(
    model: ComponentDMPNNESM2Classifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    model.eval()
    indexes: list[int] = []
    labels: list[int] = []
    probabilities: list[float] = []
    for raw_batch in loader:
        batch = move_component_batch(raw_batch, device)
        logits = model(batch)
        batch_probabilities = torch.sigmoid(logits).detach().cpu().tolist()
        indexes.extend(raw_batch["recovered_index"].tolist())
        labels.extend(int(value) for value in raw_batch["label"].tolist())
        probabilities.extend(float(value) for value in batch_probabilities)
    metrics = metric_values(labels, probabilities)
    predictions = [int(value >= 0.5) for value in probabilities]
    rows = [
        {
            "recovered_index": index,
            "label": label,
            "probability": probability,
            "prediction": prediction,
        }
        for index, label, probability, prediction in zip(
            indexes, labels, probabilities, predictions
        )
    ]
    return metrics, rows

def train_epoch(
    model: ComponentDMPNNESM2Classifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    positive_class_weight: torch.Tensor | None,
) -> float:
    model.train()
    total_loss = 0.0
    for raw_batch in loader:
        batch = move_component_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = F.binary_cross_entropy_with_logits(
            logits,
            batch["label"],
            pos_weight=positive_class_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.item()) * len(raw_batch["label"])
    return total_loss / len(loader.dataset)
