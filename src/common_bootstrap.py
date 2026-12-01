"""Paired AUROC intervals on fixed common and internal test records."""
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    data = np.load(root / 'results/common_branch_predictions.npz')
    labels = data['labels']
    positive, negative = labels == 1, labels == 0
    rng = np.random.default_rng(20261202)
    positive_counts = rng.multinomial(int(positive.sum()), np.ones(positive.sum()) / positive.sum(), size=5000)
    negative_counts = rng.multinomial(int(negative.sum()), np.ones(negative.sum()) / negative.sum(), size=5000)
    matrices = {}
    for name in ['catboost', 'lgbm', 'dl', 'catboost_fusion', 'lgbm_fusion']:
        credits = []
        for seed in [2025, 2026, 2027]:
            probability = data[f'{name}_{seed}']
            difference = probability[positive, None] - probability[None, negative]
            credits.append((difference > 0) + 0.5 * (difference == 0))
        matrices[name] = np.mean(credits, axis=0)
    results = []
    expected = json.loads((root / 'results/common_paired_intervals.json').read_text())
    for comparison in expected['comparisons']:
        fusion, reference = comparison['fusion'], comparison['reference']
        difference = matrices[fusion] - matrices[reference]
        draws = np.einsum('bi,ij,bj->b', positive_counts, difference, negative_counts, optimize=True)
        draws /= positive.sum() * negative.sum()
        interval = np.quantile(draws, [0.025, 0.975])
        assert abs(float(difference.mean()) - comparison['difference']) < 1e-12
        assert np.allclose(interval, comparison['interval95'], atol=1e-12, rtol=0)
        results.append(dict(fusion=fusion, reference=reference, difference=float(difference.mean()), interval95=interval.tolist()))
    main_data = np.load(root / 'results/main_predictions.npz')
    labels = main_data['internal_labels']
    positive, negative = labels == 1, labels == 0
    rng = np.random.default_rng(20261201)
    positive_counts = rng.multinomial(int(positive.sum()), np.ones(positive.sum()) / positive.sum(), size=5000)
    negative_counts = rng.multinomial(int(negative.sum()), np.ones(negative.sum()) / negative.sum(), size=5000)
    ml = main_data['internal_ml_ensemble']
    dl = main_data['internal_dl_ensemble']
    probability = {'ml': ml, 'dl': dl, 'fusion': 0.6 * ml + 0.4 * dl}
    credits = {}
    for name, values in probability.items():
        difference = values[positive, None] - values[None, negative]
        credits[name] = (difference > 0) + 0.5 * (difference == 0)
    for reference, expected_interval in [('ml', [-0.00439387, 0.00893761]),
                                         ('dl', [0.00724043, 0.02792218])]:
        difference = credits['fusion'] - credits[reference]
        draws = np.einsum('bi,ij,bj->b', positive_counts, difference, negative_counts, optimize=True)
        draws /= positive.sum() * negative.sum()
        interval = np.quantile(draws, [0.025, 0.975])
        assert np.allclose(interval, expected_interval, atol=5e-9, rtol=0)
        results.append(dict(cohort='internal567', fusion='fusion', reference=reference,
                            difference=float(difference.mean()), interval95=interval.tolist()))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
