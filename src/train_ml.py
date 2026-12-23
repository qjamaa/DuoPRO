"""Train a reported ML configuration using the saved data partitions."""

from pathlib import Path
from inputs import add_input_args
import argparse, json
import joblib, numpy as np, pandas as pd
from lightgbm import early_stopping
import feature_model as m

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["main", "grouped", "common"], default="main")
    ap.add_argument("--algorithm", choices=["catboost", "lgbm"], default="catboost")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument(
        "--setting",
        choices=[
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
        ],
        default="full",
    )
    ap.add_argument("--output", required=True)
    add_input_args(ap)
    args = ap.parse_args()
    assert args.cohort == "main" or args.setting == "full"
    data = args.data_dir.resolve() / "ml_records.json"
    sp = m.SPLIT_PATHS["grouped_smiles" if args.cohort == "grouped" else "paper"]
    if args.cohort == "common":
        protocol = read(args.data_dir.resolve() / "common_protocol.json")
        rows = pd.DataFrame(protocol["rows"])
        split = next(s for s in protocol["splits"] if s["seed"] == args.seed)
    else:
        rows = pd.DataFrame(read(data))
        split = next(s for s in read(sp) if s["seed"] == args.seed)
    tr, va, te = [np.asarray(split[k]) for k in ("train", "validation", "test")]
    output = Path(args.output).resolve()
    assert not output.exists(), "Choose a new output folder."
    output.mkdir(parents=True)
    desc = m.build_descriptors(rows)
    y = rows.label.astype(int).to_numpy()
    if args.setting != "full":
        if args.setting in ("undersample", "oversample", "weighted"):
            import class_balance as module
        else:
            import feature_ablation as module
        module.split_positions = lambda *a: (tr, va, te)
        module.DATA_PATH = data
        module.SPLIT_PATHS = {"paper": sp}
        build = m.build_model

        def limited(algorithm, seed):
            net = build(algorithm, seed)
            net.set_params(**({"thread_count": 4} if algorithm == "catboost" else {"n_jobs": 4}))
            return net

        module.build_model = limited
        module.train_run(output, rows, desc, args.algorithm, args.setting, args.seed)
        return
    net = m.build_model(args.algorithm, args.seed)
    if args.algorithm == "catboost":
        prep, x, v, t, cats = m.catboost_features(rows, desc, tr, va, te)
        net.set_params(thread_count=4)
        net.fit(x, y[tr], cat_features=cats, eval_set=(v, y[va]), use_best_model=True)
    else:
        prep, x, v, t = m.lgbm_features(rows, desc, tr, va, te)
        net.set_params(n_jobs=4)
        net.fit(
            x,
            y[tr],
            eval_set=[(v, y[va])],
            eval_metric="auc",
            callbacks=[early_stopping(30, verbose=False)],
        )
    joblib.dump(dict(model=net, preprocessing=prep), output / "model.joblib")
    pd.DataFrame(
        dict(
            recovered_index=rows.iloc[te].recovered_index,
            label=y[te],
            probability=net.predict_proba(t)[:, 1],
        )
    ).to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(
        dict(
            recovered_index=rows.iloc[va].recovered_index,
            label=y[va],
            probability=net.predict_proba(v)[:, 1],
        )
    ).to_csv(output / "validation_predictions.csv", index=False)
    (output / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    (output / "history.json").write_text(
        json.dumps(
            net.get_evals_result() if args.algorithm == "catboost" else net.evals_result_, indent=2
        ),
        encoding="utf-8",
    )
    configuration = vars(args).copy()
    configuration["output"] = "."
    configuration["data_dir"] = str(args.data_dir.resolve())
    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
