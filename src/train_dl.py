"""Train a graph classifier for one split and model configuration."""

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path
import sys, json, random, traceback
import numpy as np
import torch
from torch.utils.data import DataLoader

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "src"))
from graph_model import (
    ComponentDataset,
    DuoPROModel,
    MoleculeFeatureStore,
    collate_batch,
)
from graph_training import train_epoch, evaluate
from training_utils import set_seed, balance_samples
import argparse
from inputs import add_input_args

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument(
    "--training-seed", type=int, help="Seed for initialization, dropout and batch order"
)
add_input_args(ap, features=True)
args = ap.parse_args()
O = args.output.resolve()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def dump(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    O.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    tasks = [
        t
        for t in read(P / "config/dl_tasks.json")
        if "{cohort}_{mode}_{balance}_{seed}".format(**t) == args.task
    ]
    assert len(tasks) == 1, args.task
    dump(O / "queue.json", tasks)
    rows = read(args.data_dir / "dl_records.json")
    vectors = torch.load(
        args.features_dir / "esm2_training.pt", map_location="cpu", weights_only=False
    )
    store = MoleculeFeatureStore(rows)
    device = torch.device(args.device)
    for task in tasks:
        name = "{cohort}_{mode}_{balance}_{seed}".format(**task)
        out = O / name
        if (out / "complete.json").exists():
            continue
        if out.exists():
            raise RuntimeError("Incomplete run requires explicit resume: " + str(out))
        out.mkdir()
        (out / "validation_predictions").mkdir()
        dump(
            O / "status.json",
            {"active": name, "completed": len(list(O.glob("*/complete.json"))), "total": 1},
        )
        seed = task["seed"]
        training_seed = seed if args.training_seed is None else args.training_seed
        set_seed(training_seed)
        if task["cohort"] == "main" and task["mode"] == "full" and task["balance"] == "normal":
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if task["cohort"] == "common":
            protocol = read(args.data_dir / "common_protocol.json")
            rows = protocol["rows"]
            split = next(s for s in protocol["splits"] if s["seed"] == seed)
            store = MoleculeFeatureStore(rows)
        else:
            filename = "record.json" if task["cohort"] == "main" else "grouped.json"
            splits = read(P / "data/splits" / filename)
            split = next(s for s in splits if s["seed"] == seed)
        split["train"] = [i for i in split["train"] if i < 2832]
        assert (
            max(split["train"]) < 2832
            and not (set(split["train"]) & set(split["test"]))
            and not (set(split["train"]) & set(split["validation"]))
        )
        dump(out / "split.json", split)
        dump(out / "configuration.json", dict(task, training_seed=training_seed))
        groups = {k: [rows[i] for i in split[k]] for k in ("train", "validation", "test")}
        mean, std = store.fit_scaler(groups["train"])
        groups["train"], weight = balance_samples(groups["train"], task["balance"], seed)
        dump(
            out / "sampled_training.json",
            {
                "recovered_indices": [x["recovered_index"] for x in groups["train"]],
                "positive_weight": weight,
            },
        )
        gen = torch.Generator().manual_seed(training_seed)
        loaders = {
            k: DataLoader(
                ComponentDataset(v, vectors, store, mean, std),
                batch_size=32,
                shuffle=k == "train",
                generator=gen if k == "train" else None,
                collate_fn=collate_batch,
                num_workers=0,
            )
            for k, v in groups.items()
        }
        net = DuoPROModel(
            40, 128, 3, 0.2, task["mode"], no_e3_interaction=False
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.0001)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.5, patience=5, min_lr=1e-6
        )
        pos = (
            torch.tensor(weight, device=device, dtype=torch.float32) if weight is not None else None
        )
        best = -1.0
        stale = 0
        history = []

        def state(epoch):
            return dict(
                model_state_dict={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                optimizer_state_dict=opt.state_dict(),
                scheduler_state_dict=sched.state_dict(),
                descriptor_mean=mean,
                descriptor_std=std,
                epoch=epoch,
                seed=seed,
                validation_auc=best,
                stale=stale,
                ablation=task["mode"],
                balance=task["balance"],
                no_e3_interaction=False,
                rng=dict(
                    python=random.getstate(),
                    numpy=np.random.get_state(),
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all(),
                    loader=gen.get_state(),
                ),
            )

        torch.save(state(0), out / "initial.pt")
        for epoch in range(1, 101):
            loss = float(train_epoch(net, loaders["train"], opt, device, pos))
            with torch.no_grad():
                m, pred = evaluate(net, loaders["validation"], device)
            auc = float(m["auc"])
            improved = auc > best + 1e-8
            if improved:
                best = auc
                stale = 0
            else:
                stale += 1
            sched.step(auc)
            history.append(
                dict(epoch=epoch, loss=loss, validation_auc=auc, lr=opt.param_groups[0]["lr"])
            )
            dump(out / "history.json", history)
            dump(out / "validation_predictions" / f"{epoch:03d}.json", pred)
            cp = state(epoch)
            torch.save(cp, out / "last.pt")
            if improved:
                torch.save(cp, out / "best.pt")
            print(name, epoch, auc, flush=True)
            if stale >= 15:
                break
        cp = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(cp["model_state_dict"])
        for k in ("validation", "test"):
            with torch.no_grad():
                m, pred = evaluate(net, loaders[k], device)
            dump(out / (k + "_metrics.json"), m)
            dump(out / (k + "_predictions.json"), pred)
        dump(
            out / "complete.json",
            {
                "best_epoch": cp["epoch"],
                "epochs": epoch,
                "validation_auc": best,
                "test_auc": m["auc"],
            },
        )
    dump(O / "status.json", {"active": None, "completed": 1, "total": 1})


if __name__ == "__main__":
    try:
        main()
    except Exception:
        O.mkdir(parents=True, exist_ok=True)
        (O / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
