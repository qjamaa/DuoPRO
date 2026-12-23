"""Locate saved predictions and freshly collected analysis inputs."""

from pathlib import Path

SAVED = {
    "training_predictions.csv": "training/predictions.csv",
    "common_predictions.csv": "common/predictions.csv",
    "egfr_predictions.csv": "egfr/predictions.csv",
    "rp_predictions.csv": "rp/predictions.csv",
    "target_controls.csv": "controls/auroc.csv",
    "target_control_errors.csv": "controls/errors.csv",
    "pairs.csv": "complementarity/pairs.csv",
}


def input_file(directory: Path, filename: str) -> Path:
    collected = directory / filename
    if collected.is_file():
        return collected
    return directory / SAVED[filename]
