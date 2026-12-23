"""Reproduce Table S3c using separate split and training random seeds."""

import argparse, csv, json, subprocess, sys
from pathlib import Path
from inputs import add_input_args
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TASKS = [
    (split, seed, mode)
    for split in (2025, 2026, 2027)
    for seed in (202612051, 202612052)
    for mode in ("full", "no_gate")
]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def read_runs(output):
    saved = output / "runs.json"
    if saved.is_file():
        runs = read(saved)
        by_key = {(run["split"], run["training_seed"], run["mode"]): run for run in runs}
        if len(by_key) != len(runs) or set(by_key) != set(TASKS):
            raise ValueError("Expected one entry for each gate experiment")
        return by_key
    by_key = {}
    for split, seed, mode in TASKS:
        folder = output / f"rng_{seed}" / f"main_{mode}_normal_{split}"
        by_key[split, seed, mode] = dict(
            **read(folder / "complete.json"),
            history=read(folder / "history.json"),
            split_definition=read(folder / "split.json"),
            sampled_training=read(folder / "sampled_training.json"),
        )
    return by_key


def summarize(output, results_dir):
    rows = []
    runs = read_runs(output)
    for split, seed in sorted({(s, t) for s, t, _ in TASKS}):
        r = dict(split=split, training_seed=seed)
        full_run = runs[split, seed, "full"]
        no_gate_run = runs[split, seed, "no_gate"]
        for field in ["split_definition", "sampled_training"]:
            full_value = full_run.get(field)
            no_gate_value = no_gate_run.get(field)
            if full_value is not None and no_gate_value is not None and full_value != no_gate_value:
                raise ValueError(f"Mismatched {field} for split {split}, training seed {seed}")
        for mode in ("full", "no_gate"):
            c = runs[split, seed, mode]
            if "history" in c:
                best = max(x["validation_auc"] for x in c["history"])
                if abs(c["validation_auc"] - best) >= 1e-10:
                    raise ValueError(f"Unexpected validation AUROC for {split}, {seed}, {mode}")
            r[mode + "_best_epoch"] = c["best_epoch"]
            r[mode + "_validation"] = c["validation_auc"]
            r[mode + "_test"] = c["test_auc"]
        for k in ["validation", "test"]:
            r[k + "_delta"] = r["no_gate_" + k] - r["full_" + k]
        rows.append(r)
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "paired_results.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (results_dir / "summary.json").write_text(
        json.dumps(
            {
                k: {
                    "mean_delta": mean(r[k + "_delta"] for r in rows),
                    "positive_pairs": sum(r[k + "_delta"] > 0 for r in rows),
                    "pairs": len(rows),
                }
                for k in ["validation", "test"]
            },
            indent=2,
        ),
        encoding="utf8",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--worker", nargs=3)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--results-dir", type=Path, help="Directory for summary CSV and JSON")
    add_input_args(ap, features=True)
    a = ap.parse_args()
    inputs = [
        "--data-dir",
        str(a.data_dir.resolve()),
        "--features-dir",
        str(a.features_dir.resolve()),
    ]
    if a.worker:
        split, seed, mode = a.worker
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src/train_dl.py"),
                "--task",
                f"main_{mode}_normal_{split}",
                "--training-seed",
                seed,
                "--output",
                str(a.output),
                "--device",
                a.device,
                *inputs,
            ],
            check=True,
        )
        return
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        (out / "design.json").write_text(
            json.dumps(
                {
                    "tasks": TASKS,
                    "split_seed_role": "fixed partition and sampling",
                    "training_seed_role": "parameter initialization, dropout and shuffled data loading",
                    "checkpoint_rule": "maximum validation AUROC",
                },
                indent=2,
            ),
            encoding="utf8",
        )
        for split, seed, mode in TASKS:
            folder = out / f"rng_{seed}"
            folder.mkdir(exist_ok=True)
            if (folder / f"main_{mode}_normal_{split}" / "complete.json").exists():
                continue
            with (out / f"{split}_{seed}_{mode}.log").open("w", encoding="utf8") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(__file__),
                        "--output",
                        str(folder),
                        "--device",
                        a.device,
                        *inputs,
                        "--worker",
                        str(split),
                        str(seed),
                        mode,
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
    summarize(out, a.results_dir.resolve() if a.results_dir else out)


if __name__ == "__main__":
    main()
