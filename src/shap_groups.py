"""TreeSHAP group contributions for a freshly trained full ML model."""

import argparse, json
from pathlib import Path
from inputs import add_input_args
import numpy as np, pandas as pd, joblib
from scipy import sparse
from predict import inputs, ml_matrix

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--algorithm", choices=["catboost", "lgbm"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    add_input_args(ap)
    a = ap.parse_args()
    rows, ids = inputs("internal", a.seed, a.data_dir)
    b = joblib.load(a.model)
    x = ml_matrix(rows, b)
    n = len(b["preprocessing"]["vectorizer"].vocabulary_)
    if a.algorithm == "catboost":
        from catboost import Pool

        values = b["model"].get_feature_importance(
            Pool(x, cat_features=list(range(n + 10, n + 12))), type="ShapValues"
        )
        raw = b["model"].predict(x, prediction_type="RawFormulaVal")
    else:
        values = b["model"].booster_.predict(x, pred_contrib=True)
        values = values.toarray() if sparse.issparse(values) else values
        raw = b["model"].booster_.predict(x, raw_score=True)
    assert np.max(abs(values.sum(1) - raw)) < 1e-5
    blocks = {
        "TF-IDF": values[:, :n].sum(1),
        "descriptors": values[:, n : n + 10].sum(1),
        "protein_categories": values[:, n + 10 : -1].sum(1),
    }
    a.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": ids, **blocks}).to_csv(
        a.output / f"{a.algorithm}_{a.seed}_contributions.csv", index=False
    )
    (a.output / f"{a.algorithm}_{a.seed}_summary.json").write_text(
        json.dumps(
            {
                "seed": a.seed,
                "algorithm": a.algorithm,
                "mean_absolute": {k: float(abs(v).mean()) for k, v in blocks.items()},
                "max_additivity_error": float(np.max(abs(values.sum(1) - raw))),
            },
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
