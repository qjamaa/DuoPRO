from __future__ import annotations


import json

from pathlib import Path

import joblib

import numpy as np

import pandas as pd

from scipy import sparse

from sklearn.preprocessing import OneHotEncoder

from feature_model import CATEGORICAL_COLUMNS, DATA_PATH, DESCRIPTOR_NAMES, SPLIT_PATHS, build_model, file_sha256, make_vectorizer, metric_values, normalized_categories, split_positions, write_predictions

FEATURE_SETS = {
    "no_tfidf": (False, True, True),
    "no_descriptors": (True, False, True),
    "no_categories": (True, True, False),
    "tfidf_only": (True, False, False),
    "descriptors_only": (False, True, False),
    "categories_only": (False, False, True),
}

def one_hot() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)

def prepare_features(rows, descriptors, positions, algorithm, feature_set):
    use_text, use_descriptors, use_categories = FEATURE_SETS[feature_set]
    train_pos, validation_pos, test_pos = positions
    smiles = rows["canonical_smiles"].astype(str)
    categories = normalized_categories(rows)
    vectorizer = make_vectorizer() if use_text else None
    text = None
    if vectorizer is not None:
        text = (
            vectorizer.fit_transform(smiles.iloc[train_pos]),
            vectorizer.transform(smiles.iloc[validation_pos]),
            vectorizer.transform(smiles.iloc[test_pos]),
        )

    split_positions_list = (train_pos, validation_pos, test_pos)
    if algorithm == "lgbm":
        encoder = one_hot() if use_categories else None
        encoded_categories = None
        if encoder is not None:
            encoded_categories = (
                encoder.fit_transform(categories.iloc[train_pos]),
                encoder.transform(categories.iloc[validation_pos]),
                encoder.transform(categories.iloc[test_pos]),
            )
        matrices = []
        for index, selected in enumerate(split_positions_list):
            blocks = []
            if text is not None:
                blocks.append(text[index])
            if use_descriptors:
                blocks.append(sparse.csr_matrix(descriptors[selected]))
            if encoded_categories is not None:
                blocks.append(encoded_categories[index])
            matrices.append(sparse.hstack(blocks, format="csr", dtype=np.float32))
        return {"vectorizer": vectorizer, "category_encoder": encoder}, (*matrices, [])

    frames = []
    numeric_names = []
    if text is not None:
        numeric_names.extend(f"smiles_tfidf_{i}" for i in range(text[0].shape[1]))
    if use_descriptors:
        numeric_names.extend(DESCRIPTOR_NAMES)
    for index, selected in enumerate(split_positions_list):
        numeric_blocks = []
        if text is not None:
            numeric_blocks.append(text[index].toarray().astype(np.float32))
        if use_descriptors:
            numeric_blocks.append(descriptors[selected])
        if numeric_blocks:
            frame = pd.DataFrame(np.hstack(numeric_blocks), columns=numeric_names)
        else:
            frame = pd.DataFrame(index=range(len(selected)))
        if use_categories:
            selected_categories = categories.iloc[selected].reset_index(drop=True)
            for column in CATEGORICAL_COLUMNS:
                frame[column] = selected_categories[column]
        frames.append(frame)
    cat_indices = list(range(len(numeric_names), len(numeric_names) + (2 if use_categories else 0)))
    return {"vectorizer": vectorizer, "numeric_columns": numeric_names}, (*frames, cat_indices)

def train_run(output_dir, rows, descriptors, algorithm, feature_set, seed):
    split_name = "paper"
    positions = split_positions(rows, seed, SPLIT_PATHS[split_name], split_name)
    train_pos, validation_pos, test_pos = positions
    labels = rows["label"].astype(int).to_numpy()
    indexes = rows["recovered_index"].astype(int).to_numpy()
    preprocessing, prepared = prepare_features(
        rows, descriptors, positions, algorithm, feature_set
    )
    train_x, validation_x, test_x, cat_indices = prepared
    model = build_model(algorithm, seed)
    if algorithm == "catboost":
        model.fit(
            train_x,
            labels[train_pos],
            cat_features=cat_indices,
            eval_set=(validation_x, labels[validation_pos]),
            use_best_model=True,
        )
    else:
        from lightgbm import early_stopping

        model.fit(
            train_x,
            labels[train_pos],
            eval_set=[(validation_x, labels[validation_pos])],
            eval_metric="auc",
            callbacks=[early_stopping(30, verbose=False)],
        )
    probabilities = model.predict_proba(test_x)[:, 1]
    metrics = metric_values(labels[test_pos], probabilities)
    run_name = f"{algorithm}_{feature_set}_paper_seed{seed}"
    model_path = output_dir / f"{run_name}.joblib"
    predictions_path = output_dir / f"{run_name}_predictions.csv"
    report_path = output_dir / f"{run_name}.json"
    joblib.dump(
        {
            "model": model,
            "preprocessing": preprocessing,
            "feature_set": feature_set,
            "cat_feature_indices": cat_indices,
        },
        model_path,
    )
    write_predictions(predictions_path, indexes[test_pos], labels[test_pos], probabilities)
    reloaded = joblib.load(model_path)["model"].predict_proba(test_x)[:, 1]
    if float(np.max(np.abs(reloaded - probabilities))) > 1e-12:
        raise RuntimeError(f"Reload verification failed: {run_name}")
    report = {
        "run_name": run_name,
        "algorithm": algorithm,
        "feature_set": feature_set,
        "seed": seed,
        "split": split_name,
        "features": {
            "tfidf": FEATURE_SETS[feature_set][0],
            "descriptors": FEATURE_SETS[feature_set][1],
            "categories": FEATURE_SETS[feature_set][2],
            "tfidf_vocabulary_size": (
                len(preprocessing["vectorizer"].vocabulary_)
                if preprocessing["vectorizer"] is not None
                else 0
            ),
        },
        "test_metrics": metrics,
        "data_sha256": file_sha256(DATA_PATH),
        "split_sha256": file_sha256(SPLIT_PATHS[split_name]),
        "artifacts": {
            "model": model_path.name,
            "model_sha256": file_sha256(model_path),
            "predictions": predictions_path.name,
            "predictions_sha256": file_sha256(predictions_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{run_name}: AUC={metrics['auc']:.4f}, F1={metrics['f1']:.4f}", flush=True)
    return report

def summarize(output_dir: Path, reports: list[dict]) -> None:
    rows = []
    for algorithm in ("catboost", "lgbm"):
        for feature_set in FEATURE_SETS:
            selected = [
                report
                for report in reports
                if report["algorithm"] == algorithm and report["feature_set"] == feature_set
            ]
            row = {"algorithm": algorithm, "feature_set": feature_set}
            for metric in ("accuracy", "precision", "recall", "f1", "auc"):
                values = [item["test_metrics"][metric] for item in selected]
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_std"] = float(np.std(values, ddof=1))
            rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "ml_feature_ablation_summary.csv", index=False)
    (output_dir / "ml_feature_ablation_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
