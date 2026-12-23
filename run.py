"""Execute a fixed manuscript stage using explicitly selected Python environments."""

import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [2025, 2026, 2027]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=[
            "prepare",
            "train-ml",
            "train-dl",
            "gate-repeats",
            "baselines",
            "comparators",
            "score",
            "controls",
            "shap",
            "collect",
            "analyze",
            "all",
        ],
    )
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data/cache",
        help="Directory containing the ESM-2 feature files",
    )
    ap.add_argument("--ml-python", default=sys.executable)
    ap.add_argument("--dl-python", default=sys.executable)
    ap.add_argument("--analysis-python", default=sys.executable)
    ap.add_argument("--comparator-python", help="Comparator environment; defaults to --dl-python")
    ap.add_argument("--rp-compounds", type=Path)
    ap.add_argument("--rp-proteins", type=Path)
    ap.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        help="Training device (default: cuda). For score or controls alone, inference device (default: cpu).",
    )
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    runs = a.runs.resolve()
    training_device = a.device or "cuda"
    # The reported external predictions and target controls were computed on CPU.
    inference_device = a.device if a.stage in ("score", "controls") and a.device else "cpu"
    stages = (
        [
            "prepare",
            "train-ml",
            "train-dl",
            "gate-repeats",
            "comparators",
            "score",
            "controls",
            "shap",
            "collect",
            "analyze",
        ]
        if a.stage == "all"
        else [a.stage]
    )
    prepared = runs / "prepared"
    data_dir = prepared if "prepare" in stages or prepared.is_dir() else ROOT / "data/processed"
    data_args = ["--data-dir", data_dir]
    dl_args = [*data_args, "--features-dir", a.features_dir.resolve()]
    commands = []

    def add(py, script, *args):
        commands.append([py, str(ROOT / script), *map(str, args)])

    for stage in stages:
        if stage == "prepare":
            add(a.ml_python, "src/prepare_data.py", "--output", prepared)
        elif stage == "train-ml":
            for cohort in ["main", "grouped", "common"]:
                for model in ["catboost", "lgbm"]:
                    settings = (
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
                    )
                    for setting in settings:
                        for seed in SEEDS:
                            add(
                                a.ml_python,
                                "src/train_ml.py",
                                "--cohort",
                                cohort,
                                "--algorithm",
                                model,
                                "--setting",
                                setting,
                                "--seed",
                                seed,
                                "--output",
                                runs / f"ml/{cohort}_{model}_{setting}_{seed}",
                                *data_args,
                            )
        elif stage == "train-dl":
            for t in json.loads((ROOT / "config/dl_tasks.json").read_text()):
                add(
                    a.dl_python,
                    "src/train_dl.py",
                    "--task",
                    "{cohort}_{mode}_{balance}_{seed}".format(**t),
                    "--output",
                    runs / "dl",
                    *dl_args,
                    "--device",
                    training_device,
                )
        elif stage == "gate-repeats":
            add(
                a.dl_python,
                "src/gate_repeats.py",
                "--output",
                runs / "gate_repeats",
                *dl_args,
                "--device",
                training_device,
            )
        elif stage in ("baselines", "comparators"):
            py = a.comparator_python or a.dl_python
            options = ["--runs", runs / "comparators", "--device", training_device]
            if a.rp_compounds:
                options += ["--rp-compounds", a.rp_compounds.resolve()]
            if a.rp_proteins:
                options += ["--rp-proteins", a.rp_proteins.resolve()]
            add(py, "baselines/run.py", "prepare", *options)
            for method in ["deep", "stan", "degrademaster", "se3", "rp"]:
                add(py, "baselines/run.py", "train", "--method", method, *options)
            add(py, "baselines/run.py", "readout", "--method", "rp", *options)
            add(py, "baselines/run.py", "collect", *options)
        elif stage in ["score", "controls", "shap"]:
            for seed in SEEDS:
                ml = runs / f"ml/main_catboost_full_{seed}/model.joblib"
                dl = runs / f"dl/main_full_normal_{seed}/best.pt"
                if stage == "score":
                    for dataset in ["rp", "egfr"]:
                        for kind, py, path in [("ml", a.ml_python, ml), ("dl", a.dl_python, dl)]:
                            add(
                                py,
                                "src/predict.py",
                                "--kind",
                                kind,
                                "--seed",
                                seed,
                                "--model",
                                path,
                                "--dataset",
                                dataset,
                                "--output",
                                runs / f"scoring/{dataset}_{kind}_{seed}.csv",
                                *(dl_args if kind == "dl" else data_args),
                                "--device",
                                inference_device,
                            )
                elif stage == "controls":
                    for kind, py, path in [("ml", a.ml_python, ml), ("dl", a.dl_python, dl)]:
                        add(
                            py,
                            "src/target_controls.py",
                            "--kind",
                            kind,
                            "--seed",
                            seed,
                            "--model",
                            path,
                            "--output",
                            runs / f"controls/{kind}_{seed}",
                            *(dl_args if kind == "dl" else data_args),
                            "--device",
                            inference_device,
                        )
                else:
                    for model in ["catboost", "lgbm"]:
                        add(
                            a.ml_python,
                            "src/shap_groups.py",
                            "--algorithm",
                            model,
                            "--seed",
                            seed,
                            "--model",
                            runs / f"ml/main_{model}_full_{seed}/model.joblib",
                            "--output",
                            runs / "shap",
                            *data_args,
                        )
            if stage == "controls":
                add(
                    a.analysis_python,
                    "src/target_controls.py",
                    "--merge",
                    *[runs / f"controls/{m}_{s}" for m in ["ml", "dl"] for s in SEEDS],
                    "--output",
                    runs / "controls/ensemble",
                )
        elif stage == "collect":
            add(
                a.analysis_python,
                "src/collect.py",
                "--runs",
                runs,
                "--output",
                runs / "collected",
                *data_args,
            )
        elif stage == "analyze":
            add(
                a.analysis_python,
                "src/analyze.py",
                "--input-dir",
                runs / "collected",
                "--validation-runs",
                runs,
                "--output",
                runs / "analysis",
            )
            add(a.ml_python, "src/coverage.py", "--output", runs / "analysis/coverage", *data_args)
    if a.dry_run:
        print(json.dumps(commands, indent=2))
        return
    runs.mkdir(parents=True, exist_ok=True)
    logs = runs / "command_logs"
    logs.mkdir(exist_ok=True)
    for i, cmd in enumerate(commands):
        print("RUN", i + 1, "/", len(commands), cmd, flush=True)
        with (logs / f"{a.stage}_{i + 1:03}.log").open("w", encoding="utf8") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Completed", a.stage)


if __name__ == "__main__":
    main()
