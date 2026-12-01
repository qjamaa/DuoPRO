"""Recalculate the reported CatBoost feature-group TreeSHAP contributions."""
import argparse
import json
from pathlib import Path

from catboost import Pool
import joblib
import numpy as np
import pandas as pd

import feature_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=[2025, 2026, 2027], default=2025)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    records = json.loads((root / 'data/ml_original_2832.json').read_text())
    splits = json.loads((root / 'data/ml_record_splits.json').read_text())
    split = next(item for item in splits if item['seed'] == args.seed)
    rows = pd.DataFrame([records[index] for index in split['test']])
    bundle = joblib.load(root / f'models/ml/main/catboost_{args.seed}.joblib')
    preprocessing, model = bundle['preprocessing'], bundle['model']
    terms = preprocessing['vectorizer'].transform(rows.canonical_smiles.astype(str)).toarray()
    descriptors = feature_model.build_descriptors(rows)
    frame = pd.DataFrame(np.hstack([terms, descriptors]), columns=preprocessing['numeric_columns'])
    categories = feature_model.normalized_categories(rows)
    for field in feature_model.CATEGORICAL_COLUMNS:
        frame[field] = categories[field].to_numpy()
    pool = Pool(frame, cat_features=list(feature_model.CATEGORICAL_COLUMNS))
    values = model.get_feature_importance(pool, type='ShapValues', thread_count=4)
    n_terms = terms.shape[1]
    groups = {'TF-IDF': values[:, :n_terms].sum(axis=1),
              'descriptors': values[:, n_terms:n_terms + 10].sum(axis=1),
              'target_E3': values[:, n_terms + 10:-1].sum(axis=1)}
    means = {name: float(np.abs(contribution).mean()) for name, contribution in groups.items()}
    saved = json.loads((root / 'results/ml_global_shap.json').read_text())
    expected = next(item for item in saved['results'] if item['seed'] == args.seed)['mean_absolute_block_logodds']
    assert all(abs(means[name] - expected[name]) < 1e-10 for name in means)
    probabilities = 1 / (1 + np.exp(-values.sum(axis=1)))
    assert np.max(np.abs(probabilities - model.predict_proba(frame)[:, 1])) < 1e-10
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, values=values, recovered_index=rows.recovered_index.to_numpy())
    print(json.dumps(dict(seed=args.seed, records=len(rows), mean_absolute_block_logodds=means), indent=2))


if __name__ == '__main__':
    main()
