"""Collect newly trained predictions into the manuscript analysis input schema."""

import argparse, json, shutil
from pathlib import Path
from inputs import add_input_args, selected_rp_ids
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [2025, 2026, 2027]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    add_input_args(ap)
    a = ap.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    common = {}
    for cohort in ["main", "grouped", "common"]:
        for model in ["catboost", "lgbm"]:
            for setting in (
                [
                    "full",
                    "no_tfidf",
                    "no_descriptors",
                    "no_categories",
                    "tfidf_only",
                    "descriptors_only",
                    "categories_only",
                    "undersample",
                    "oversample",
                    "weighted",
                ]
                if cohort == "main"
                else ["full"]
            ):
                for seed in SEEDS:
                    folder = a.runs / f"ml/{cohort}_{model}_{setting}_{seed}"
                    path = folder / "test_predictions.csv"
                    if not path.exists():
                        paths = list(folder.glob("*_predictions.csv"))
                        assert len(paths) == 1, (folder, paths)
                        path = paths[0]
                    df = pd.read_csv(path)[["recovered_index", "label", "probability"]]
                    df = df.astype({"recovered_index": int, "label": int, "probability": float})
                    if cohort == "common":
                        common[(model, seed)] = df.set_index("recovered_index")
                    else:
                        frames.append(
                            df.assign(cohort=cohort, model=model, setting=setting, seed=seed)
                        )
    for t in read(ROOT / "config/dl_tasks.json"):
        task = "{cohort}_{mode}_{balance}_{seed}".format(**t)
        df = pd.DataFrame(read(a.runs / f"dl/{task}/test_predictions.json"))[
            ["recovered_index", "label", "probability"]
        ]
        df = df.astype({"recovered_index": int, "label": int, "probability": float})
        if t["cohort"] == "common":
            common[("dl", t["seed"])] = df.set_index("recovered_index")
        else:
            frames.append(
                df.assign(
                    cohort=t["cohort"],
                    model="dl",
                    setting=t["mode"] if t["balance"] == "normal" else t["balance"],
                    seed=t["seed"],
                )
            )
    pd.concat(frames, ignore_index=True).to_csv(out / "training_predictions.csv", index=False)
    cp = pd.read_csv(a.runs / "comparators/common_comparator_predictions.csv").rename(
        columns={"method": "model"}
    )
    assert set(["model", "seed", "recovered_index", "label", "probability"]) <= set(cp.columns)
    assert len(cp) == 5625 and not cp.duplicated(["model", "seed", "recovered_index"]).any()
    cp.model = cp.model.map(
        {
            "deep": "DeepPROTACs",
            "stan": "PROTAC-STAN",
            "degrademaster": "DegradeMaster (sup.)",
            "se3": "SE3-PROTACs",
            "rp": "RP-PROTAC",
        }
    )
    assert cp.model.notna().all()
    for (model, seed), group in cp.groupby(["model", "seed"]):
        expected = common[("dl", seed)].label
        observed = group.set_index("recovered_index")
        assert len(observed) == 375 and set(observed.index) == set(expected.index), (
            model,
            seed,
            "test identifiers",
        )
        assert np.array_equal(observed.loc[expected.index].label, expected), (
            model,
            seed,
            "test labels",
        )
        assert np.isfinite(observed.probability).all() and observed.probability.between(0, 1).all()
    extra = [cp]
    for seed in SEEDS:
        dl = common[("dl", seed)]
        for model, name in [("catboost", "CatBoost + DL"), ("lgbm", "LightGBM + DL")]:
            ml = common[(model, seed)].loc[dl.index]
            assert np.array_equal(ml.label, dl.label)
            extra.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "seed": seed,
                        "recovered_index": dl.index,
                        "label": dl.label,
                        "probability": 0.6 * ml.probability + 0.4 * dl.probability,
                    }
                )
            )
    pd.concat(extra, ignore_index=True).to_csv(out / "common_predictions.csv", index=False)
    for dataset in ["rp", "egfr"]:
        combined = None
        for seed in SEEDS:
            for kind in ["ml", "dl"]:
                d = pd.read_csv(
                    a.runs / f"scoring/{dataset}_{kind}_{seed}.csv", dtype={"sample_id": str}
                ).set_index("sample_id")
                if combined is None:
                    combined = d[["label"]].copy()
                assert np.array_equal(combined.label, d.loc[combined.index].label)
                combined[f"{kind}_{seed}"] = d.loc[combined.index].probability
        for kind in ["ml", "dl"]:
            combined[kind] = combined[[f"{kind}_{s}" for s in SEEDS]].mean(axis=1)
        combined["fusion"] = 0.6 * combined.ml + 0.4 * combined.dl
        if dataset == "rp":
            keep = selected_rp_ids(a.data_dir)
            combined = combined[combined.index.isin(keep)]
            assert len(combined) == 1225
            metadata = pd.read_csv(ROOT / "data/provenance/rp_source_metadata.csv").set_index("id")
            combined["source"] = metadata.loc[combined.index].source
            combined.reset_index().to_csv(out / "rp_predictions.csv", index=False)
        else:
            metadata = {str(r["recovered_index"]): r for r in read(a.data_dir / "egfr.json")}
            combined["series"] = [metadata[i]["series"] for i in combined.index]
            combined = combined.rename(columns={"fusion": "duopro"})
            combined.index.name = "compound"
            combined.reset_index().to_csv(out / "egfr_predictions.csv", index=False)
    for filename in ("target_controls.csv", "target_control_errors.csv"):
        source = a.runs / "controls" / "ensemble" / filename
        if source.is_file():
            shutil.copy2(source, out / filename)
    print("Collected new training and inference outputs:", out)


if __name__ == "__main__":
    main()
