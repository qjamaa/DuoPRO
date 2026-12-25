"""Prepare inputs, train the five baselines and collect their predictions."""

import argparse, json, os, subprocess, sys
from tempfile import NamedTemporaryFile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = ["deep", "stan", "degrademaster", "se3", "rp"]
LOCAL_MODEL_METHODS = ("se3", "degrademaster")


def prepare_source(method, runs):
    if method not in LOCAL_MODEL_METHODS:
        return
    source = HERE / "upstream" / method / "model.py"
    payload = source.read_bytes()
    path = runs / "sources" / method / "model.py"
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing model source differs from the packaged copy: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(payload)
    Path(temporary.name).replace(path)


def configure(runs, device="cuda", rp_compounds=None, rp_proteins=None):
    runs = Path(runs).resolve()
    env = os.environ.copy()
    env.update(
        DUOPRO_WORKSPACE=str(ROOT),
        DUOPRO_RUNS=str(runs),
        DUOPRO_GRAPH_ARCHIVE=str(HERE / "assets/common_graphs.zip"),
        DUOPRO_RP_SOURCE=str(HERE / "upstream/rp"),
        DUOPRO_RP_COMPOUNDS=str(HERE / "assets/rp_compounds.pt"),
        DUOPRO_RP_PROTEINS=str(HERE / "assets/rp_proteins.pt"),
        DUOPRO_DEVICE=device,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONIOENCODING="utf-8",
    )
    if rp_compounds:
        env["DUOPRO_RP_COMPOUNDS"] = str(Path(rp_compounds).resolve())
    if rp_proteins:
        env["DUOPRO_RP_PROTEINS"] = str(Path(rp_proteins).resolve())
    return env


def prepare(runs):
    runs = Path(runs).resolve()
    for source, destination in [
        ("data/common.json", "common/protocol.json"),
        ("data/components.json", "se3/input_protocol.json"),
    ]:
        p = runs / destination
        p.parent.mkdir(parents=True, exist_ok=True)
        content = (HERE / source).read_bytes()
        if p.exists() and p.read_bytes() != content:
            raise ValueError("Different protocol already exists: " + str(p))
        if not p.exists():
            p.write_bytes(content)
    p = runs / "rp/design.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    design = {
        "method": "RP-PROTAC",
        "heads": 4,
        "seeds": [2025, 2026, 2027],
        "optimizer": "Adam",
        "lr": 0.0001,
        "weight_decay": 0.0001,
        "max_epochs": 100,
        "patience": 20,
        "selection": "validation AUROC",
        "batch": 8,
        "accumulated_batch": 64,
        "training_MC_samples": 30,
        "label_smoothing": 0.05,
        "test_MC_samples": 30,
        "test_noise_seed": 42,
    }
    content = json.dumps(design, indent=2) + "\n"
    if p.exists():
        existing = json.loads(p.read_text(encoding="utf8"))
        if any(existing.get(key) != value for key, value in design.items()):
            raise ValueError("RP design differs from existing run")
    p.write_text(content, encoding="utf8")
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "train", "readout", "collect", "replay", "predict"])
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--rp-compounds", type=Path, help="Use regenerated LEMON features")
    ap.add_argument("--rp-proteins", type=Path, help="Use regenerated ESM2-650M features")
    ap.add_argument("--output", type=Path, help="Prediction CSV (for predict)")
    args = ap.parse_args()
    if args.action == "predict":
        if args.method not in ("degrademaster", "se3", "rp") or not args.output:
            ap.error("predict requires --method degrademaster, se3 or rp and --output")
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        script = "rp_readout" if args.method == "rp" else args.method
        env = configure(args.runs, args.device, args.rp_compounds, args.rp_proteins)
        subprocess.run(
            [sys.executable, "-B", str(HERE / (script + ".py")), "--predictions", str(output)],
            env=env,
            check=True,
        )
        return
    if args.action == "replay":
        if args.method not in ("deep", "stan"):
            ap.error("replay requires --method deep or --method stan")
        command = [sys.executable, "-B", str(HERE / (args.method + ".py")), "--replay"]
        if args.method == "deep":
            command.append("--author-batch")
        subprocess.run(command, env=configure(args.runs, args.device), check=True)
        return
    runs = prepare(args.runs)
    env = configure(runs, args.device, args.rp_compounds, args.rp_proteins)
    if args.action == "prepare":
        for method in LOCAL_MODEL_METHODS:
            prepare_source(method, runs)
        print(runs)
        return
    if args.action == "train":
        if not args.method:
            ap.error("train requires --method")
        prepare_source(args.method, runs)
        commands = [[sys.executable, str(HERE / (args.method + ".py"))]]
        if args.method == "deep":
            commands[0].append("--author-batch")
        if args.method == "degrademaster":
            commands = [commands[0] + ["--seed", str(s)] for s in [2025, 2026, 2027]]
        for command in commands:
            subprocess.run(command, env=env, check=True)
    elif args.action == "readout":
        if args.method != "rp":
            ap.error(
                "readout is the RP MC30 step; other adapters export test predictions during training"
            )
        subprocess.run([sys.executable, str(HERE / "rp_readout.py")], env=env, check=True)
    else:
        subprocess.run([sys.executable, str(HERE / "collect.py")], env=env, check=True)


if __name__ == "__main__":
    main()
