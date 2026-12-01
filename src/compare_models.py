"""Recalculate matched-model, grouped-test and external-source comparisons."""
from collections import defaultdict
import json

import numpy as np

from evaluate_results import ROOT, csvrows, metrics, read


def summarize(rows, metric="auroc"):
    values = [row[metric] for row in rows]
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def main():
    report = {}
    common = np.load(ROOT / "results/common_branch_predictions.npz")
    labels = common["labels"]
    assert (len(labels), int(labels.sum())) == (375, 134)
    matched = {}
    for model in ["catboost", "lgbm", "dl", "catboost_fusion", "lgbm_fusion"]:
        scores = [metrics(labels, common[f"{model}_{seed}"]) for seed in [2025, 2026, 2027]]
        matched[model] = {"per_seed": scores, "summary": summarize(scores)}
    for seed in [2025, 2026, 2027]:
        for model in ["catboost", "lgbm"]:
            assert np.allclose(common[f"{model}_fusion_{seed}"],
                               0.6 * common[f"{model}_{seed}"] + 0.4 * common[f"dl_{seed}"],
                               atol=1e-12, rtol=0)
    report["common375"] = matched

    dl_rows = csvrows("results/dl_42_runs.csv")
    groups = defaultdict(list)
    original = read("data/ml_original_2832.json")
    for split in read("data/ml_grouped_splits.json"):
        seed = split["seed"]
        train = [original[index] for index in split["train"]]
        test = [original[index] for index in split["test"]]
        known = {row["canonical_smiles"] for row in train}
        assert not any(row["canonical_smiles"] in known for row in test)
        sources = {row["article_doi"].lower() for row in train if row["article_doi"]}
        groups["source_overlap"].append(sum(row["article_doi"].lower() in sources for row in test))
        dl = {str(row["recovered_index"]): float(row["probability"]) for row in dl_rows
              if row["cohort"] == "grouped" and row["mode"] == "full"
              and row["balance"] == "normal" and int(row["seed"]) == seed}
        for model in ["catboost", "lgbm"]:
            rows = csvrows(f"models/ml/grouped/{model}_seed{seed}_predictions.csv")
            assert len(rows) == 571 and set(dl) == {str(row["recovered_index"]) for row in rows}
            y = [int(row["label"]) for row in rows]
            ml = np.array([float(row["probability"]) for row in rows])
            deep = np.array([dl[str(row["recovered_index"])] for row in rows])
            groups[model].append(metrics(y, ml))
            groups[model + "_fusion"].append(metrics(y, 0.6 * ml + 0.4 * deep))
    assert groups["source_overlap"] == [545, 542, 546]
    for model, expected in [("catboost_fusion", 0.8707), ("lgbm_fusion", 0.8657)]:
        assert abs(summarize(groups[model])["mean"] - expected) < 0.00005
    report["grouped571"] = {name: {"per_seed": rows, "summary": summarize(rows)}
                            for name, rows in groups.items() if name != "source_overlap"}
    report["grouped571"]["source_overlap"] = groups["source_overlap"]

    rows = csvrows("results/S1/external_predictions.csv")
    y = np.array([int(row["label"]) for row in rows])
    source = np.array([row["target"] for row in rows])
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    same_source = source[pos, None] == source[None, neg]
    assert (len(pos) * len(neg), int(same_source.sum())) == (624, 161)
    external = {"all_pairs": 624, "within_source_pairs": 161, "cross_source_pairs": 463}
    for model in ["ml", "dl", "fusion"]:
        p = np.array([float(row[model]) for row in rows])
        credit = (p[pos, None] > p[None, neg]) + 0.5 * (p[pos, None] == p[None, neg])
        external[model] = dict(metrics(y, p), within_source_auc=float(credit[same_source].mean()))
    assert [external[k]["TP"] for k in ["ml", "fusion"]] == [14, 7]
    assert [external[k]["FP"] for k in ["ml", "fusion"]] == [3, 2]
    report["external50"] = external

    groups = defaultdict(list)
    for row in original:
        key = (row["canonical_smiles"], row["target_sequence_key"], row["e3_sequence_key"])
        groups[key].append(row)
    discordant = [rows for rows in groups.values() if len({str(row["label"]) for row in rows}) > 1]
    assert (len(discordant), sum(map(len, discordant))) == (15, 30)
    report["discordant_labels"] = {"groups": 15, "records": 30, "handling": "Source labels retained"}

    output = ROOT / "verification/model_comparisons.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PASS: common375 branches and fusion; grouped571 fusion; external50 source and threshold comparisons; discordant labels.")


if __name__ == "__main__":
    main()
