from __future__ import annotations


import importlib.metadata

import json

import platform

import sys

from datetime import datetime, timezone

from pathlib import Path

from typing import Any

import joblib

import numpy as np

import pandas as pd

from lightgbm import early_stopping

from rdkit import rdBase

from feature_model import CATEGORICAL_COLUMNS, DATA_PATH, DESCRIPTOR_NAMES, SPLIT_PATHS, build_model, file_sha256, metric_values, prepare_catboost_features, prepare_lgbm_features, split_positions, write_predictions

STRATEGIES = ("normal", "undersample", "oversample", "weighted")

def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"

def training_selection(labels: np.ndarray, strategy: str, seed: int):
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if strategy == "normal" or strategy == "weighted":
        selected = np.arange(len(labels))
    elif strategy == "undersample":
        selected_negative = rng.choice(negative, size=len(positive), replace=False)
        selected = np.concatenate([positive, selected_negative])
    elif strategy == "oversample":
        selected_positive = rng.choice(positive, size=len(negative), replace=True)
        selected = np.concatenate([selected_positive, negative])
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    if strategy in {"undersample", "oversample"}:
        selected = rng.permutation(selected)
    weights = None
    if strategy == "weighted":
        positive_weight = len(negative) / len(positive)
        weights = np.where(labels[selected] == 1, positive_weight, 1.0)
    return selected, weights

def select_rows(values, selected: np.ndarray):
    if isinstance(values, pd.DataFrame):
        return values.iloc[selected].reset_index(drop=True)
    return values[selected]

def train_run(
    output_dir: Path,
    rows: pd.DataFrame,
    descriptors: np.ndarray,
    algorithm: str,
    strategy: str,
    seed: int,
) -> dict[str, Any]:
    split_name = "paper"
    train_pos, validation_pos, test_pos = split_positions(
        rows, seed, SPLIT_PATHS[split_name], split_name
    )
    labels = rows["label"].astype(int).to_numpy()
    indexes = rows["recovered_index"].astype(int).to_numpy()
    train_labels = labels[train_pos]
    selected, sample_weight = training_selection(train_labels, strategy, seed)

    if algorithm == "catboost":
        preprocessing, train_x, validation_x, test_x, cat_indices = (
            prepare_catboost_features(
                rows, descriptors, train_pos, validation_pos, test_pos
            )
        )
    else:
        preprocessing, train_x, validation_x, test_x = prepare_lgbm_features(
            rows, descriptors, train_pos, validation_pos, test_pos
        )
        cat_indices = []

    selected_x = select_rows(train_x, selected)
    selected_y = train_labels[selected]
    model = build_model(algorithm, seed)
    started = datetime.now(timezone.utc)
    if algorithm == "catboost":
        model.fit(
            selected_x,
            selected_y,
            sample_weight=sample_weight,
            cat_features=cat_indices,
            eval_set=(validation_x, labels[validation_pos]),
            use_best_model=True,
        )
    else:
        model.fit(
            selected_x,
            selected_y,
            sample_weight=sample_weight,
            eval_set=[(validation_x, labels[validation_pos])],
            eval_metric="auc",
            callbacks=[early_stopping(30, verbose=False)],
        )
    finished = datetime.now(timezone.utc)

    validation_probabilities = model.predict_proba(validation_x)[:, 1]
    test_probabilities = model.predict_proba(test_x)[:, 1]
    validation_metrics = metric_values(labels[validation_pos], validation_probabilities)
    test_metrics = metric_values(labels[test_pos], test_probabilities)
    run_name = f"{algorithm}_{strategy}_paper_seed{seed}"
    model_path = output_dir / f"{run_name}.joblib"
    predictions_path = output_dir / f"{run_name}_predictions.csv"
    report_path = output_dir / f"{run_name}.json"

    joblib.dump(
        {
            "model": model,
            "preprocessing": preprocessing,
            "algorithm": algorithm,
            "strategy": strategy,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "descriptor_names": DESCRIPTOR_NAMES,
            "cat_feature_indices": cat_indices,
            "selected_training_positions": train_pos[selected],
            "sample_weight": sample_weight,
        },
        model_path,
    )
    write_predictions(
        predictions_path,
        indexes[test_pos],
        labels[test_pos],
        test_probabilities,
    )
    reloaded = joblib.load(model_path)["model"].predict_proba(test_x)[:, 1]
    maximum_probability_delta = float(np.max(np.abs(reloaded - test_probabilities)))
    if maximum_probability_delta > 1e-12:
        raise RuntimeError(f"Reload verification failed for {run_name}")

    positive_count = int(np.sum(selected_y == 1))
    negative_count = int(np.sum(selected_y == 0))
    report = {
        "run_name": run_name,
        "module": "traditional_ml_class_balance",
        "algorithm": algorithm,
        "strategy": strategy,
        "seed": seed,
        "split": split_name,
        "preprocessing_scope": "fit on the original seed-specific training subset before resampling",
        "resampling_scope": "training rows only; validation and test rows unchanged",
        "training_counts": {
            "original": int(len(train_pos)),
            "selected": int(len(selected)),
            "positive": positive_count,
            "negative": negative_count,
            "positive_weight": (
                float(np.max(sample_weight)) if sample_weight is not None else 1.0
            ),
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "data_sha256": file_sha256(DATA_PATH),
        "split_sha256": file_sha256(SPLIT_PATHS[split_name]),
        "artifacts": {
            "model": model_path.name,
            "model_sha256": file_sha256(model_path),
            "predictions": predictions_path.name,
            "predictions_sha256": file_sha256(predictions_path),
        },
        "verification": {
            "model_reloaded": True,
            "maximum_reloaded_probability_delta": maximum_probability_delta,
        },
        "runtime": {
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_seconds": (finished - started).total_seconds(),
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": package_version("scikit-learn"),
            "lightgbm": package_version("lightgbm"),
            "catboost": package_version("catboost"),
            "rdkit": rdBase.rdkitVersion,
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"{run_name}: ACC={test_metrics['accuracy']:.4f}, "
        f"F1={test_metrics['f1']:.4f}, AUROC={test_metrics['auc']:.4f}",
        flush=True,
    )
    return report

def summarize(output_dir: Path, reports: list[dict[str, Any]]) -> None:
    summary_rows = []
    for algorithm in ("catboost", "lgbm"):
        for strategy in STRATEGIES:
            selected = sorted(
                [
                    report
                    for report in reports
                    if report["algorithm"] == algorithm
                    and report["strategy"] == strategy
                ],
                key=lambda report: report["seed"],
            )
            row: dict[str, Any] = {"algorithm": algorithm, "strategy": strategy}
            for metric in ("accuracy", "log_loss", "precision", "recall", "f1", "auc"):
                values = np.asarray(
                    [report["test_metrics"][metric] for report in selected], dtype=float
                )
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_sample_std"] = float(values.std(ddof=1))
            summary_rows.append(row)
    frame = pd.DataFrame(summary_rows)
    frame.to_csv(output_dir / "ml_class_balance_summary.csv", index=False)
    (output_dir / "ml_class_balance_summary.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
