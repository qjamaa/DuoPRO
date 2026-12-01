from __future__ import annotations


import hashlib

import importlib.metadata

import json




from pathlib import Path

from typing import Any


import numpy as np

import pandas as pd

from catboost import CatBoostClassifier

from lightgbm import LGBMClassifier

from rdkit import Chem

from rdkit.Chem import Descriptors

from scipy import sparse

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

DATA_PATH = DATA_DIR / "ml_original_2832.json"

SPLIT_PATHS = {
    "paper": DATA_DIR / "ml_record_splits.json",
    "grouped_smiles": DATA_DIR / "ml_grouped_splits.json",
}

DEFAULT_OUTPUT_DIR = ROOT / "models" / "ml"

SEEDS = (2025, 2026, 2027)

TFIDF_MAX_FEATURES = 2048

TFIDF_NGRAM_RANGE = (1, 3)

CATEGORICAL_COLUMNS = ("target_recovered", "e3_ligase")

DESCRIPTOR_NAMES = (
    "molecular_weight",
    "clogp",
    "tpsa",
    "hbond_acceptors",
    "hbond_donors",
    "rotatable_bonds",
    "rings",
    "fraction_csp3",
    "heavy_atoms",
    "formal_charge",
)

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"

def build_descriptors(rows: pd.DataFrame) -> np.ndarray:
    values: list[list[float]] = []
    invalid: list[int] = []
    for recovered_index, smiles in zip(rows["recovered_index"], rows["canonical_smiles"]):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            invalid.append(int(recovered_index))
            continue
        values.append(
            [
                Descriptors.MolWt(molecule),
                Descriptors.MolLogP(molecule),
                Descriptors.TPSA(molecule),
                Descriptors.NumHAcceptors(molecule),
                Descriptors.NumHDonors(molecule),
                Descriptors.NumRotatableBonds(molecule),
                Descriptors.RingCount(molecule),
                Descriptors.FractionCSP3(molecule),
                molecule.GetNumHeavyAtoms(),
                Chem.GetFormalCharge(molecule),
            ]
        )
    if invalid:
        raise ValueError(f"Invalid canonical SMILES at recovered indexes: {invalid[:20]}")
    return np.asarray(values, dtype=np.float32)

def normalized_categories(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.loc[:, CATEGORICAL_COLUMNS].fillna("Unknown").astype(str)

def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "auc": float(roc_auc_score(labels, probabilities)),
    }

def split_positions(
    rows: pd.DataFrame,
    seed: int,
    split_path: Path,
    split_name: str = "paper",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    splits = json.loads(Path(split_path).read_text(encoding="utf-8"))
    split = next(item for item in splits if item["seed"] == seed)
    positions = tuple(np.asarray(split[name], dtype=int) for name in ("train", "validation", "test"))
    combined = np.concatenate(positions)
    if len(combined) != len(rows) or len(np.unique(combined)) != len(rows):
        raise ValueError("Saved partition does not cover the input records exactly once")
    return positions

def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=TFIDF_NGRAM_RANGE,
        max_features=TFIDF_MAX_FEATURES,
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        lowercase=False,
        dtype=np.float32,
    )

def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True, dtype=np.float32)

def build_model(algorithm: str, seed: int):
    if algorithm == "lgbm":
        return LGBMClassifier(
            learning_rate=0.1,
            n_estimators=100,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            objective="binary",
            verbosity=-1,
        )
    if algorithm == "catboost":
        return CatBoostClassifier(
            iterations=1000,
            learning_rate=0.1,
            depth=6,
            l2_leaf_reg=10,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            random_seed=seed,
            loss_function="Logloss",
            eval_metric="AUC",
            od_type="Iter",
            od_wait=100,
            allow_writing_files=False,
            task_type="CPU",
            thread_count=-1,
            verbose=False,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")

def prepare_lgbm_features(
    rows: pd.DataFrame,
    descriptors: np.ndarray,
    train_positions: np.ndarray,
    validation_positions: np.ndarray,
    test_positions: np.ndarray,
) -> tuple[dict[str, Any], sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    vectorizer = make_vectorizer()
    encoder = make_one_hot_encoder()
    smiles = rows["canonical_smiles"].astype(str)
    categories = normalized_categories(rows)
    text_train = vectorizer.fit_transform(smiles.iloc[train_positions])
    text_validation = vectorizer.transform(smiles.iloc[validation_positions])
    text_test = vectorizer.transform(smiles.iloc[test_positions])
    cat_train = encoder.fit_transform(categories.iloc[train_positions])
    cat_validation = encoder.transform(categories.iloc[validation_positions])
    cat_test = encoder.transform(categories.iloc[test_positions])

    def combine(text, descriptor_positions, category_matrix):
        descriptor_matrix = sparse.csr_matrix(descriptors[descriptor_positions])
        return sparse.hstack(
            [text, descriptor_matrix, category_matrix], format="csr", dtype=np.float32
        )

    bundle = {"vectorizer": vectorizer, "category_encoder": encoder}
    return (
        bundle,
        combine(text_train, train_positions, cat_train),
        combine(text_validation, validation_positions, cat_validation),
        combine(text_test, test_positions, cat_test),
    )

def prepare_catboost_features(
    rows: pd.DataFrame,
    descriptors: np.ndarray,
    train_positions: np.ndarray,
    validation_positions: np.ndarray,
    test_positions: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, list[int]]:
    vectorizer = make_vectorizer()
    smiles = rows["canonical_smiles"].astype(str)
    categories = normalized_categories(rows)
    text_train = vectorizer.fit_transform(smiles.iloc[train_positions]).toarray()
    text_validation = vectorizer.transform(smiles.iloc[validation_positions]).toarray()
    text_test = vectorizer.transform(smiles.iloc[test_positions]).toarray()
    numeric_columns = [
        *[f"smiles_tfidf_{index}" for index in range(text_train.shape[1])],
        *DESCRIPTOR_NAMES,
    ]

    def combine(text: np.ndarray, positions: np.ndarray) -> pd.DataFrame:
        numeric = np.hstack([text.astype(np.float32), descriptors[positions]])
        frame = pd.DataFrame(numeric, columns=numeric_columns)
        selected_categories = categories.iloc[positions].reset_index(drop=True)
        for column in CATEGORICAL_COLUMNS:
            frame[column] = selected_categories[column]
        return frame

    cat_indices = list(range(len(numeric_columns), len(numeric_columns) + len(CATEGORICAL_COLUMNS)))
    bundle = {"vectorizer": vectorizer, "numeric_columns": numeric_columns}
    return (
        bundle,
        combine(text_train, train_positions),
        combine(text_validation, validation_positions),
        combine(text_test, test_positions),
        cat_indices,
    )

def write_predictions(
    path: Path,
    indexes: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    pd.DataFrame(
        {
            "recovered_index": indexes.astype(int),
            "label": labels.astype(int),
            "probability": probabilities.astype(float),
            "prediction": (probabilities >= 0.5).astype(int),
        }
    ).to_csv(path, index=False)

