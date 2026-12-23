"""Predict on the internal, RP-PROTAC or EGFR dataset with a fitted model."""

import argparse, json
from pathlib import Path
from inputs import add_input_args, PROCESSED
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def inputs(dataset, seed, data_dir=PROCESSED):
    if dataset == "rp":
        rows = read(data_dir / "rp_dl.json")
        ml = pd.read_csv(data_dir / "rp_ml.csv").fillna("").set_index("SampleID")
        for r in rows:
            sid = r["sample_id"]
            r["target_recovered"] = ml.at[sid, "target_recovered"]
            r["e3_ligase"] = ml.at[sid, "e3_ligase"]
            r["canonical_smiles"] = ml.at[sid, "canonical_smiles"]
        return rows, [r["sample_id"] for r in rows]
    if dataset == "egfr":
        rows = read(data_dir / "egfr.json")
        return rows, [str(r["recovered_index"]) for r in rows]
    rows = read(data_dir / "dl_records.json")
    sp = next(x for x in read(ROOT / "data/splits/record.json") if x["seed"] == seed)
    rows = [rows[i] for i in sp["test"]]
    return rows, [str(r["recovered_index"]) for r in rows]


def ml_matrix(rows, bundle):
    from scipy import sparse
    from feature_model import build_descriptors, normalized_categories, CATEGORICAL_COLUMNS

    df = pd.DataFrame(rows)
    prep = bundle["preprocessing"]
    vectorizer = prep["vectorizer"]
    # Exact fitted IDF must be present; reject the known cross-version omission.
    if not hasattr(vectorizer._tfidf, "idf_") and hasattr(vectorizer._tfidf, "_idf_diag"):
        vectorizer._tfidf.idf_ = np.asarray(vectorizer._tfidf._idf_diag.diagonal())
    tx = vectorizer.transform(df.canonical_smiles.astype(str))
    desc = build_descriptors(df)
    cats = normalized_categories(df)
    if "numeric_columns" not in prep:
        return sparse.hstack(
            [tx, sparse.csr_matrix(desc), prep["category_encoder"].transform(cats)],
            format="csr",
            dtype=np.float32,
        )
    mat = pd.DataFrame(
        np.hstack([tx.toarray().astype(np.float32), desc]), columns=prep["numeric_columns"]
    )
    for k in CATEGORICAL_COLUMNS:
        mat[k] = cats[k].to_numpy()
    return mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ml", "dl"], required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dataset", choices=["internal", "rp", "egfr"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    add_input_args(ap, features=True)
    a = ap.parse_args()
    rows, ids = inputs(a.dataset, a.seed, a.data_dir)
    if a.kind == "ml":
        import joblib

        b = joblib.load(a.model)
        probs = b["model"].predict_proba(ml_matrix(rows, b))[:, 1]
    else:
        import torch
        from torch.utils.data import DataLoader
        from graph_model import (
            ComponentDataset,
            DuoPROModel,
            MoleculeFeatureStore,
            collate_batch,
            move_batch,
        )

        torch.set_num_threads(4)
        cp = torch.load(a.model, map_location="cpu", weights_only=False)
        name = "training" if a.dataset == "internal" else a.dataset
        vectors = torch.load(
            a.features_dir / f"esm2_{name}.pt", map_location="cpu", weights_only=False
        )
        rows = [{**r, "recovered_index": i} for i, r in enumerate(rows)]
        store = MoleculeFeatureStore(rows)
        loader = DataLoader(
            ComponentDataset(rows, vectors, store, cp["descriptor_mean"], cp["descriptor_std"]),
            batch_size=32,
            shuffle=False,
            collate_fn=collate_batch,
        )
        net = DuoPROModel(
            40, 128, 3, 0.2, "full", no_e3_interaction=False
        ).to(a.device)
        net.load_state_dict(cp["model_state_dict"], strict=True)
        net.eval()
        probs = []
        with torch.no_grad():
            for raw in loader:
                probs.extend(
                    torch.sigmoid(net(move_batch(raw, torch.device(a.device))))
                    .cpu()
                    .tolist()
                )
    out = pd.DataFrame(
        {"sample_id": ids, "label": [int(r["label"]) for r in rows], "probability": probs}
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
