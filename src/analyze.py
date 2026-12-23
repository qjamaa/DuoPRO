"""Calculate the manuscript's metrics, pair analyses and concentration comparisons."""

import argparse, json, itertools
from results import input_file
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [2025, 2026, 2027]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def metric(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    c = p >= 0.5
    v = np.clip(p, 1e-15, 1 - 1e-15)
    return dict(
        auroc=float(roc_auc_score(y, p)),
        accuracy=float(accuracy_score(y, c)),
        precision=float(precision_score(y, c, zero_division=0)),
        recall=float(recall_score(y, c, zero_division=0)),
        f1=float(f1_score(y, c, zero_division=0)),
        logloss=float(np.mean(-y * np.log(v) - (1 - y) * np.log(1 - v))),
        brier=float(np.mean((p - y) ** 2)),
        errors=int((c != y).sum()),
        confident_errors=int((((y == 0) & (p >= 0.99)) | ((y == 1) & (p <= 0.01))).sum()),
    )


def accounting(y, p, q):
    y = np.asarray(y, dtype=int)

    def credit(v):
        v = np.asarray(v)
        a = v[y == 1, None]
        b = v[None, y == 0]
        return (a > b).astype(float) + 0.5 * (a == b)

    d = credit(p) - credit(q)
    return dict(
        pairs=d.size,
        improved=int((d > 0).sum()),
        worsened=int((d < 0).sum()),
        net_score=float(d.sum()),
        auroc_change=float(d.mean()),
    )


def bootstrap(d):
    codes, names = pd.factorize(d.source, sort=True)
    y = d.label.to_numpy()
    pos = y == 1
    neg = ~pos
    k = len(names)
    rng = np.random.default_rng(2026111201)
    w = rng.multinomial(k, np.full(k, 1 / k), size=10000).astype(float)
    den = (w @ np.bincount(codes[pos], minlength=k)) * (w @ np.bincount(codes[neg], minlength=k))
    total = w @ np.bincount(codes, minlength=k)
    assert (den > 0).all()
    b = {}
    point = {}
    for model in ["ml", "dl", "fusion"]:
        v = d[model].to_numpy()
        a = v[pos, None]
        c = v[None, neg]
        credit = (a > c).astype(float) + 0.5 * (a == c)
        g = np.zeros((k, k))
        np.add.at(g, (codes[pos, None], codes[None, neg]), credit)
        clip = np.clip(v, 1e-15, 1 - 1e-15)
        ll = -y * np.log(clip) - (1 - y) * np.log(1 - clip)
        br = (v - y) ** 2
        b[model] = {
            "auroc": np.sum((w @ g) * w, axis=1) / den,
            "logloss": w @ np.bincount(codes, weights=ll, minlength=k) / total,
            "brier": w @ np.bincount(codes, weights=br, minlength=k) / total,
        }
        point[model] = metric(y, v)
    out = []
    for a, c in [("ml", "dl"), ("fusion", "dl"), ("fusion", "ml")]:
        for m in ["auroc", "logloss", "brier"]:
            lo, hi = np.quantile(b[a][m] - b[c][m], [0.025, 0.975])
            out.append(
                dict(
                    comparison=a + "-" + c,
                    metric=m,
                    difference=point[a][m] - point[c][m],
                    lo=lo,
                    hi=hi,
                )
            )
    return pd.DataFrame(out)


def pair_analysis(d):
    meta = pd.read_csv(ROOT / "data/provenance/rp_source_metadata.csv").set_index("id").loc[d.index]
    records = []
    for key, g in meta.groupby(["source", "target_sequence_key", "e3_sequence_key", "linker_class"], sort=True):
        for pos, neg in itertools.product(g.index[g.label == 1], g.index[g.label == 0]):
            a, b = d.loc[pos], d.loc[neg]
            ml = a.ml - b.ml
            dl = a.dl - b.dl
            records.append(
                dict(
                    source=key[0],
                    positive_id=pos,
                    negative_id=neg,
                    ml=ml,
                    dl=dl,
                    ml_only=ml > 0 and dl <= 0,
                    dl_only=dl > 0 and ml <= 0,
                    ml_all_seeds=all(
                        a[f"ml_{s}"] > b[f"ml_{s}"] and a[f"dl_{s}"] <= b[f"dl_{s}"] for s in SEEDS
                    ),
                    dl_all_seeds=all(
                        a[f"dl_{s}"] > b[f"dl_{s}"] and a[f"ml_{s}"] <= b[f"ml_{s}"] for s in SEEDS
                    ),
                )
            )
    return pd.DataFrame(records)


def select_predictions(data, analysis):
    if analysis == "all":
        return data
    if analysis == "splits":
        return data[data.setting.eq("full")]

    standard = data[data.cohort.eq("main")]
    balance = standard.setting.isin(["undersample", "oversample", "weighted"])
    full = standard.setting.eq("full")
    if analysis == "balance":
        return standard[full | balance]
    if analysis == "ablation":
        return standard[~balance]
    return standard[full]


def add_fusion(df):
    extra = []
    for (cohort, seed), g in df[df.setting.eq("full")].groupby(["cohort", "seed"]):
        pivot = g.pivot(index="recovered_index", columns="model", values="probability")
        labels = g.groupby("recovered_index").label.first()
        assert set(pivot.columns) >= {"catboost", "lgbm", "dl"}
        for model, base in [("fusion", "catboost"), ("lgbm_fusion", "lgbm")]:
            extra.append(
                pd.DataFrame(
                    dict(
                        recovered_index=pivot.index,
                        label=labels,
                        probability=0.6 * pivot[base] + 0.4 * pivot.dl,
                        cohort=cohort,
                        model=model,
                        setting="full",
                        seed=seed,
                    )
                )
            )
    return pd.concat([df, *extra], ignore_index=True)


def training_metrics(allpred, out):
    metrics = []
    for (cohort, model, setting, seed), g in allpred.groupby(
        ["cohort", "model", "setting", "seed"]
    ):
        metrics.append(
            dict(
                cohort=cohort,
                model=model,
                setting=setting,
                seed=seed,
                **metric(g.label, g.probability),
            )
        )
    m = pd.DataFrame(metrics)
    m.to_csv(out / "training_metrics.csv", index=False)
    m.groupby(["cohort", "model", "setting"])[
        ["auroc", "accuracy", "precision", "recall", "f1"]
    ].agg(["mean", "std"]).to_csv(out / "training_mean_sd.csv")
    return len(m)


def internal_ensemble(allpred, out):
    full = allpred[allpred.cohort.eq("main") & allpred.setting.eq("full")]
    means = full.groupby(["recovered_index", "model"]).probability.mean().unstack()
    y = full.groupby("recovered_index").label.first().loc[means.index]
    ens = {k: metric(y, means[k]) for k in means}
    (out / "internal_ensemble.json").write_text(json.dumps(ens, indent=2), encoding="utf8")
    return y, means


def compare_methods(src, out):
    common = pd.read_csv(input_file(src, "common_predictions.csv"))
    common.to_csv(out / "common_predictions.csv", index=False)
    cm = pd.DataFrame(
        [
            dict(model=mo, seed=s, **metric(g.label, g.probability))
            for (mo, s), g in common.groupby(["model", "seed"])
        ]
    )
    cm.to_csv(out / "common_per_seed.csv", index=False)
    cm.groupby("model")[["auroc", "accuracy", "precision", "recall", "f1"]].agg(
        ["mean", "std"]
    ).to_csv(out / "common_mean_sd.csv")
    return len(common)


def egfr_validation(src, out):
    eg = pd.read_csv(input_file(src, "egfr_predictions.csv"))
    res = []
    for series, g in eg.groupby("series"):
        for model in ["ml", "dl", "duopro"]:
            res.append(
                dict(
                    series=series,
                    model=model,
                    n=len(g),
                    positive=int(g.label.sum()),
                    negative=int((g.label == 0).sum()),
                    auroc=float(roc_auc_score(g.label, g[model])),
                )
            )
    pd.DataFrame(res).to_csv(out / "egfr_series_metrics.csv", index=False)


def complementarity(rp, out):
    q = pair_analysis(rp)
    q.to_csv(out / "pairs.csv", index=False)
    q.groupby("source")[["ml_only", "dl_only", "ml_all_seeds", "dl_all_seeds"]].sum().to_csv(
        out / "sources.csv"
    )
    counts = {k: int(q[k].sum()) for k in ["ml_only", "dl_only", "ml_all_seeds", "dl_all_seeds"]}
    counts.update(
        pairs=len(q),
        records=len(set(q.positive_id) | set(q.negative_id)),
        sources=q.source.nunique(),
    )
    (out / "complementarity.json").write_text(json.dumps(counts, indent=2), encoding="utf8")
    return counts


def fusion_metrics(rp, y, means, out):
    rpmetrics = pd.DataFrame(
        [dict(model=m, **metric(rp.label, rp[m])) for m in ["ml", "dl", "fusion"]]
    )
    rpmetrics.to_csv(out / "rp_metrics.csv", index=False)
    bootstrap(rp).to_csv(out / "publication_bootstrap.csv", index=False)
    acct = [
        dict(dataset="internal", reference="ml", **accounting(y, means.fusion, means.catboost)),
        dict(dataset="rp", reference="dl", **accounting(rp.label, rp.fusion, rp.dl)),
    ]
    pd.DataFrame(acct).to_csv(out / "pair_accounting.csv", index=False)


def pikfyve_analysis(rp, out):
    # Paired assays use published continuous measurements, no constructed binary cutoffs.
    p = pd.read_csv(ROOT / "data/raw/pikfyve/measurements.csv")
    p = p[p.sample_id.isin(rp.index)].copy()
    p["ML"] = p.sample_id.map(rp.ml)
    p["DL"] = p.sample_id.map(rp.dl)
    delta = p.percent_1000nM - p.percent_100nM
    non_tied = rev = 0
    assay_pairs = []
    for i, j in itertools.combinations(range(len(p)), 2):
        a, b = p.iloc[i], p.iloc[j]
        x = a.percent_100nM - b.percent_100nM
        z = a.percent_1000nM - b.percent_1000nM
        non_tied += int(x != 0 and z != 0)
        rev += int(x * z < 0)
        assay_pairs.append(
            dict(
                compound_a=a.compound,
                compound_b=b.compound,
                sample_id_a=a.sample_id,
                sample_id_b=b.sample_id,
                a_percent_100nM=a.percent_100nM,
                b_percent_100nM=b.percent_100nM,
                a_percent_1000nM=a.percent_1000nM,
                b_percent_1000nM=b.percent_1000nM,
                difference_100nM=x,
                difference_1000nM=z,
                tied_100nM=bool(x == 0),
                tied_1000nM=bool(z == 0),
                non_tied_both=bool(x != 0 and z != 0),
                reversed=bool(x * z < 0),
                ml_a=a.ML,
                ml_b=b.ML,
                dl_a=a.DL,
                dl_b=b.DL,
                doi=a.doi,
            )
        )
    assert len(assay_pairs) == len(p) * (len(p) - 1) // 2
    pd.DataFrame(assay_pairs).to_csv(out / "pikfyve_all_pairs.csv", index=False)
    stats = dict(
        n=len(p),
        increased=int((delta > 0).sum()),
        decreased=int((delta < 0).sum()),
        unchanged=int((delta == 0).sum()),
        mean_absolute_change=float(abs(delta).mean()),
        non_tied=non_tied,
        reversals=rev,
    )
    p.to_csv(out / "pikfyve_table7.csv", index=False)
    (out / "pikfyve_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    return stats


def case_studies(rp, out):
    for name in ["ldha", "ido1"]:
        c = pd.read_csv(ROOT / f"data/raw/cases/{name}_measurements.csv")
        c["ml_mean"] = c.sample_id.map(rp.ml)
        c["dl_mean"] = c.sample_id.map(rp.dl)
        assert c[["ml_mean", "dl_mean"]].notna().all().all()
        c.to_csv(out / f"{name}_predictions.csv", index=False)
        pairs = pd.read_csv(ROOT / f"data/raw/cases/{name}_reported_pairs.csv")
        lookup = c.assign(compound=c.compound.astype(str)).set_index("compound")
        rows = []
        for _, pair in pairs.iterrows():
            ca, cb = str(pair.iloc[0]), str(pair.iloc[1])
            a1, b1 = lookup.loc[ca], lookup.loc[cb]
            if name == "ido1":
                comparable = bool(a1.exact_isomeric_SI_match) and bool(b1.exact_isomeric_SI_match)
            else:
                comparable = not (ca == "24" and cb == "17")
            good = [m for m in ["ml", "dl"] if a1[m + "_mean"] > b1[m + "_mean"]]
            rows.append(
                dict(
                    compound_a=ca,
                    compound_b=cb,
                    agreement="+".join(good) if comparable else "Not compared",
                    ml_difference=a1.ml_mean - b1.ml_mean,
                    dl_difference=a1.dl_mean - b1.dl_mean,
                )
            )
        pd.DataFrame(rows).to_csv(out / f"{name}_pair_comparison.csv", index=False)


def fusion_weights(runs):
    """Calculate the validation AUROCs reported in Supplementary Table S2c."""
    weights = [(i / 10, (10 - i) / 10) for i in range(11)]
    scores = pd.DataFrame(weights, columns=["ML weight", "DL weight"])
    auc_columns = []
    for seed in SEEDS:
        ml_path = runs / f"ml/main_catboost_full_{seed}/validation_predictions.csv"
        dl_run = runs / f"dl/main_full_normal_{seed}"
        ml = pd.read_csv(ml_path).set_index("recovered_index", verify_integrity=True)
        dl = pd.DataFrame(read(dl_run / "validation_predictions.json")).set_index(
            "recovered_index", verify_integrity=True
        )
        split = read(dl_run / "split.json")
        # Split indices are zero-based and prediction record IDs are one-based.
        validation_ids = {index + 1 for index in split["validation"]}
        if set(ml.index) != validation_ids or set(dl.index) != validation_ids:
            raise ValueError(f"Validation record IDs differ for seed {seed}")
        test_ids = {index + 1 for index in split["test"]}
        if validation_ids & test_ids:
            raise ValueError(f"Validation and test records overlap for seed {seed}")
        dl = dl.reindex(ml.index)
        if not np.array_equal(ml["label"], dl["label"]):
            raise ValueError(f"Validation labels differ for seed {seed}")
        if not ml["probability"].between(0, 1).all() or not dl["probability"].between(0, 1).all():
            raise ValueError(f"Invalid validation probabilities for seed {seed}")
        column = f"Seed {seed}"
        scores[column] = [
            roc_auc_score(ml["label"], ml_weight * ml["probability"] + dl_weight * dl["probability"])
            for ml_weight, dl_weight in weights
        ]
        auc_columns.append(column)
    scores["Mean AUROC"] = scores[auc_columns].mean(axis=1)
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "analysis",
        nargs="?",
        default="all",
        choices=[
            "all", "internal", "comparison", "ablation", "balance", "splits",
            "egfr", "complementarity", "fusion", "fusion-weights", "pikfyve",
        ],
        help="Analysis to run (default: all)",
    )
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory containing saved or freshly collected predictions (default: results)",
    )
    ap.add_argument(
        "--output",
        type=Path,
        help="Output directory (default: runs/analysis, with a subfolder for a single analysis)",
    )
    ap.add_argument(
        "--validation-runs",
        type=Path,
        help="Run directory with ML and DL validation predictions (default for saved results: runs/full)",
    )
    args = ap.parse_args()
    analysis = args.analysis
    src = args.input_dir
    out = args.output or ROOT / "runs/analysis"
    if args.output is None and analysis != "all":
        out = out / analysis
    out.mkdir(parents=True, exist_ok=True)

    if analysis in ("all", "internal", "ablation", "balance", "splits", "fusion"):
        data = pd.read_csv(input_file(src, "training_predictions.csv"))
        selected = select_predictions(data, analysis)
        predictions = selected if analysis in ("ablation", "balance") else add_fusion(selected)
        if analysis != "fusion":
            metric_count = training_metrics(predictions, out)
            selected.to_csv(out / "training_predictions.csv", index=False)
        if analysis in ("all", "internal", "fusion"):
            y, means = internal_ensemble(predictions, out)

    if analysis in ("all", "comparison"):
        common_count = compare_methods(src, out)
    if analysis in ("all", "egfr"):
        egfr_validation(src, out)
    use_saved_results = src.resolve() == ROOT / "results"
    if analysis == "fusion-weights" or (
        analysis == "all" and (use_saved_results or args.validation_runs is not None)
    ):
        validation_runs = args.validation_runs or ROOT / "runs/full"
        fusion_weights(validation_runs).to_csv(out / "fusion_weights.csv", index=False)
    if analysis in ("all", "complementarity", "fusion", "pikfyve"):
        rp = pd.read_csv(input_file(src, "rp_predictions.csv")).set_index("sample_id")
        assert len(rp) == 1225
        if analysis in ("all", "complementarity"):
            counts = complementarity(rp, out)
            case_studies(rp, out)
        if analysis in ("all", "fusion"):
            fusion_metrics(rp, y, means, out)
        if analysis in ("all", "pikfyve"):
            stats = pikfyve_analysis(rp, out)

    if analysis == "all":
        for filename in ("target_controls.csv", "target_control_errors.csv"):
            source = input_file(src, filename)
            if source.is_file():
                pd.read_csv(source).to_csv(out / filename, index=False)
        print(
            "Calculated current-paper results:",
            metric_count,
            "training metric rows;",
            common_count,
            "common predictions;",
            counts,
            "; PIKfyve",
            stats,
        )
    else:
        print("Saved", analysis, "results to", out)


if __name__ == "__main__":
    main()
