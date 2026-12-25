"""Train the supervised DegradeMaster EGNN on the shared split."""

import os
import socket


def _offline(*args, **kwargs):
    raise RuntimeError("Local-only comparator; network disabled")


socket.socket.connect = _offline

import importlib.util
import json
from pathlib import Path
import time
import zipfile
import argparse
import csv
import io

ROOT = Path(os.environ["DUOPRO_WORKSPACE"])
from graph_cache import load_checked, ARCHIVE
from cpu_resume import save_resume, load_resume
from training_resume import write_frozen_protocol


def normalize_protocol(protocol):
    values = dict(protocol)
    if values.get("comparator") == "DegradeMaster network, supervised training on original matched data and real labels only":
        values["comparator"] = "DegradeMaster (sup.)"
    if "rerun_settings" in values:
        values["rerun_settings"] = {k: v for k, v in values["rerun_settings"].items() if k != "limits"}
    return values


def main():
    import numpy as np
    import torch
    from torch_geometric.data import Data, Batch
    from sklearn.metrics import roc_auc_score

    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--author-features", action="store_true")
    parser.add_argument("--seed", type=int, choices=[2025, 2026, 2027])
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.seed is None and args.predictions is None:
        parser.error("training requires --seed")
    original = Path(os.environ["DUOPRO_RUNS"]) / "common"
    out = Path(os.environ["DUOPRO_RUNS"]) / "common/dm"
    assert not args.author_features, "This run uses the default author feature=False setting"
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((original / "protocol.json").read_text(encoding="utf-8"))
    if args.author_features:
        protocol["comparator"] = (
            "DegradeMaster supervised EGNN with archived auxiliary features; not full semisupervised replication"
        )
        protocol["auxiliary_features"] = {
            "source": str(ARCHIVE),
            "blocks": ["protac", "target", "e3"],
        }
    protocol["comparator"] = "DegradeMaster (sup.)"
    protocol["rerun_settings"] = {
        "device": "cpu",
        "threads": 6,
        "batch": 40,
        "lr": 0.0001,
        "max_epochs": 100,
        "patience": 15,
        "shuffle": True,
        "extra_unlabeled_rows": 0,
        "pseudo_labels": False,
    }
    protocol_path = out / "protocol.json"
    if args.predictions is None:
        write_frozen_protocol(protocol_path, protocol, normalize_protocol)
    rows = protocol["rows"]
    source = (
        ROOT / "baselines/upstream/degrademaster/model.py"
        if args.predictions
        else Path(os.environ["DUOPRO_RUNS"]) / "sources/degrademaster/model.py"
    )
    spec = importlib.util.spec_from_file_location("author_dm", source)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    graphs = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        auxiliary = np.zeros((len(rows), 227), dtype=np.float32)
        if args.author_features:
            blocks = []
            for name, dim in (("protac", 167), ("target", 30), ("e3", 30)):
                payload = archive.read(f"PROTAC-8K/features/{name}_feature.npy")
                values = np.load(io.BytesIO(payload), allow_pickle=False)
                assert values.shape == (8640, dim) and np.isfinite(values).all()
                blocks.append(values[[r["author_graph_position"] for r in rows]])
            auxiliary = np.concatenate(blocks, axis=1).astype(np.float32)
            write_frozen_protocol(protocol_path, protocol, normalize_protocol)
        for kind in ("protac", "ligase_pocket", "target_pocket"):
            data, slices = load_checked(archive, kind)
            graph_list = []
            for r in rows:
                i = r["author_graph_position"]
                graph_list.append(
                    Data(
                        **{
                            k: (
                                data[k][:, slices[k][i] : slices[k][i + 1]].clone()
                                if k == "edge_index"
                                else data[k][slices[k][i] : slices[k][i + 1]].clone()
                            )
                            for k in slices
                        }
                    )
                )
            graphs[kind] = graph_list
    labels = torch.tensor([int(r["label"]) for r in rows])
    device = torch.device("cpu")
    auxiliary = torch.tensor(auxiliary, device=device)

    def batches(indices):
        for start in range(0, len(indices), 40):
            ix = indices[start : start + 40]
            yield (
                ix,
                [Batch.from_data_list([graphs[k][i] for i in ix]).to(device) for k in graphs],
                labels[ix].to(device),
            )

    records = []
    selected_seeds = [args.seed] if args.seed else [2025, 2026, 2027]
    for seed in selected_seeds:
        report_path = out / f"dm_supervised_seed{seed}.json"
        if args.predictions is None and report_path.exists():
            print("Completed seed exists, skip", seed, flush=True)
            continue
        torch.random.default_generator.manual_seed(seed)
        np.random.seed(seed)

        def enc(dim):
            return author.EGNNConv(118, 1, 1, dim, 100, n_layers=1, attention=False, node_attr=0)

        model = author.ProtacModel(enc(167), enc(30), enc(30), 100).to(device)
        split = protocol["splits"][str(seed)]

        def predict(indices):
            model.eval()
            probabilities = []
            with torch.no_grad():
                for ix, g, y in batches(indices):
                    logits, _ = model(*g, auxiliary[ix])
                    probabilities.extend(logits.softmax(1)[:, 1].cpu().tolist())
            return probabilities

        if args.predictions:
            model_file = out / f"dm_supervised_seed{seed}.pt"
            checkpoint = torch.load(model_file, map_location=device, weights_only=True)
            if checkpoint["seed"] != seed:
                raise ValueError(f"Wrong seed in {model_file}")
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            test = split["test"]
            records.extend(
                (seed, rows[i]["recovered_index"], int(labels[i]), probability)
                for i, probability in zip(test, predict(test), strict=True)
            )
            continue

        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        history = []
        best = -1.0
        stale = 0
        best_state = None
        start = time.time()
        best_epoch = 0
        first_epoch = 1
        previous_seconds = 0.0
        resume = out / f"dm_supervised_seed{seed}.resume.pt"
        if resume.exists():
            progress = load_resume(resume, model, optimizer, out / "protocol.json", normalize=normalize_protocol)
            history = progress["history"]
            best = progress["best"]
            stale = progress["stale"]
            best_state = progress["best_state"]
            best_epoch = progress["best_epoch"]
            first_epoch = progress["epoch"] + 1
            previous_seconds = progress["seconds"]
            print(f"Resuming DM seed={seed} at epoch={first_epoch}", flush=True)

        for epoch in range(first_epoch, 101):
            if stale >= 15:
                break
            model.train()
            order = np.random.permutation(split["train"]).tolist()
            total = 0.0
            for ix, g, y in batches(order):
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(*g, auxiliary[ix])
                loss = torch.nn.functional.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ix)
            p = predict(split["validation"])
            auc = roc_auc_score(labels[split["validation"]], p)
            history.append({"epoch": epoch, "loss": total / len(order), "validation_auc": auc})
            if auc > best + 1e-8:
                best = auc
                stale = 0
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            print(f"DM supervised seed={seed} epoch={epoch} val_auc={auc:.4f}", flush=True)
            (out / f"dm_seed{seed}_progress.json").write_text(json.dumps(history), encoding="utf-8")
            save_resume(
                resume,
                model,
                optimizer,
                {
                    "epoch": epoch,
                    "history": history,
                    "best": best,
                    "stale": stale,
                    "best_state": best_state,
                    "best_epoch": best_epoch,
                    "seconds": previous_seconds + time.time() - start,
                },
                out / "protocol.json",
            )
            if stale >= 15:
                break
        model.load_state_dict(best_state)
        predictions = {
            part: [
                {"recovered_index": rows[i]["recovered_index"], "probability": p}
                for i, p in zip(split[part], predict(split[part]))
            ]
            for part in ("validation", "test")
        }
        # Save test probabilities for evaluation after training.
        torch.save(
            {
                "model_state_dict": best_state,
                "seed": seed,
                "protocol": "protocol.json",
                "adaptation": protocol["comparator"],
            },
            out / f"dm_supervised_seed{seed}.pt",
        )
        report_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_validation_auc": best,
                    "history": history,
                    "predictions": predictions,
                    "seconds": previous_seconds + time.time() - start,
                    "method": protocol["comparator"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("Finished DM supervised", seed, flush=True)

    if args.predictions:
        with args.predictions.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "recovered_index", "label", "probability"])
            writer.writerows(records)


if __name__ == "__main__":
    main()
