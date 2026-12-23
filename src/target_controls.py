"""Fixed-parameter target controls (Supplement S9)."""

import os

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
import argparse
import json
from pathlib import Path
from inputs import add_input_args, selected_rp_ids
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from predict import ROOT, read, inputs, ml_matrix


def save_predictions(
    out,
    kind,
    seed,
    rows,
    ids,
    grid,
    columns,
    weights,
    train,
    test,
    rp_positions,
    targets,
    model,
    rp_ids,
):
    mean = grid @ weights
    h = grid[train].mean(axis=0) - mean[train].mean()
    probs = {
        "native": expit(np.clip(grid[np.arange(len(grid)), columns], -80, 80)),
        "averaged": expit(np.clip(mean, -80, 80)),
        "fixed": expit(np.clip(mean + h[columns], -80, 80)),
    }
    records = []
    for dataset, positions in [("internal", test), ("rp1225", rp_positions)]:
        for i in positions:
            if dataset == "rp1225" and ids[i] not in rp_ids:
                continue
            records.append(
                dict(
                    model=kind,
                    seed=seed,
                    dataset=dataset,
                    sample_id=ids[i],
                    label=int(rows[i]["label"]),
                    **{key: float(p[i]) for key, p in probs.items()},
                )
            )
    frame = pd.DataFrame(records)
    assert frame.dataset.value_counts().to_dict() == {"rp1225": 1225, "internal": 567}
    frame.to_csv(out / "predictions.csv", index=False)
    np.savez_compressed(
        out / "target_grid.npz",
        grid=grid,
        columns=columns,
        weights=weights,
        h=h,
        train=np.asarray(train),
        test=np.asarray(test),
        rp_positions=np.asarray(rp_positions),
        target_keys=np.asarray(targets),
        sample_ids=np.asarray(ids),
        labels=np.array([int(r["label"]) for r in rows]),
    )
    pd.DataFrame({"target": targets, "training_frequency": weights, "fixed_offset": h}).to_csv(
        out / "target_offsets.csv", index=False
    )
    metrics = []
    for dataset, g in frame.groupby("dataset"):
        for condition in ["native", "averaged", "fixed"]:
            metrics.append(
                dict(
                    model=kind,
                    seed=seed,
                    dataset=dataset,
                    condition=condition,
                    auroc=roc_auc_score(g.label, g[condition]),
                    errors=int(((g[condition] >= 0.5) != g.label).sum()),
                )
            )
    pd.DataFrame(metrics).to_csv(out / "per_seed_metrics.csv", index=False)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "kind": kind,
                "seed": seed,
                "training_records": len(train),
                "target_count": len(targets),
                "grid_rows": len(rows),
                "definition": "Average raw logits over targets using empirical training frequencies; add each target mean logit over training records minus the overall crossed mean for the fixed-offset condition.",
                "aggregation": "Average each condition probability across seeds before calculating ensemble AUROC.",
            },
            indent=2,
        ),
        encoding="utf8",
    )


def ml_control(a):
    import joblib

    pool = read(a.data_dir / "ml_records.json")
    sp = next(x for x in read(ROOT / "data/splits/record.json") if x["seed"] == a.seed)
    rp, rpids = inputs("rp", a.seed, a.data_dir)
    rows = pool + rp
    ids = [str(r["recovered_index"]) for r in pool] + rpids
    bundle = joblib.load(a.model)
    net = bundle["model"]
    x = ml_matrix(rows, bundle)
    if not hasattr(x, "columns") or "target_recovered" not in x.columns:
        raise ValueError("The reported ML target control uses the main CatBoost model.")
    targets = sorted(set(x.target_recovered.astype(str)))
    lookup = {v: i for i, v in enumerate(targets)}
    columns = np.array([lookup[v] for v in x.target_recovered.astype(str)])
    train = np.array(sp["train"])
    weights = np.bincount(columns[train], minlength=len(targets)) / len(train)
    native = net.predict(x, prediction_type="RawFormulaVal", thread_count=4)
    grid = np.empty((len(rows), len(targets)))
    query = x.copy()
    for j, target in enumerate(targets):
        query["target_recovered"] = target
        grid[:, j] = net.predict(query, prediction_type="RawFormulaVal", thread_count=4)
        if (j + 1) % 40 == 0:
            print("ML targets", j + 1, len(targets), flush=True)
    assert np.max(abs(grid[np.arange(len(rows)), columns] - native)) < 1e-10
    save_predictions(
        a.output,
        "ml",
        a.seed,
        rows,
        ids,
        grid,
        columns,
        weights,
        train,
        sp["test"],
        range(len(pool), len(rows)),
        targets,
        a.model,
        selected_rp_ids(a.data_dir),
    )


def dl_control(a):
    import torch
    from torch.utils.data import DataLoader
    from graph_model import (
        ComponentDataset,
        DuoPROModel,
        MoleculeFeatureStore,
        collate_batch,
        move_batch,
        COMPONENT_NAMES,
    )

    torch.set_num_threads(4)
    device = torch.device(a.device)
    pool = read(a.data_dir / "dl_records.json")
    sp = next(x for x in read(ROOT / "data/splits/record.json") if x["seed"] == a.seed)
    train_rows = [pool[i] for i in sp["train"]]
    test_rows = [pool[i] for i in sp["test"]]
    rp, rpids = inputs("rp", a.seed, a.data_dir)
    original = train_rows + test_rows + rp
    ids = [str(r["recovered_index"]) for r in train_rows + test_rows] + rpids
    # Store indices are bookkeeping only; no source-local IDs may collide.
    rows = [{**r, "recovered_index": i} for i, r in enumerate(original)]
    vectors = {}
    for key in ["training", "rp"]:
        vectors.update(
            torch.load(a.features_dir / f"esm2_{key}.pt", map_location="cpu", weights_only=False)
        )
    cp = torch.load(a.model, map_location="cpu", weights_only=False)
    net = DuoPROModel(40, 128, 3, 0.2, "full", no_e3_interaction=False).to(
        device
    )
    net.load_state_dict(cp["model_state_dict"], strict=True)
    net.eval()
    store = MoleculeFeatureStore(rows)

    def loader(rr, feature_store=store):
        return DataLoader(
            ComponentDataset(
                rr, vectors, feature_store, cp["descriptor_mean"], cp["descriptor_std"]
            ),
            batch_size=64,
            shuffle=False,
            collate_fn=collate_batch,
            num_workers=0,
        )

    targets = sorted({r["target_sequence_key"] for r in rows})
    lookup = {k: i for i, k in enumerate(targets)}
    columns = np.array([lookup[r["target_sequence_key"]] for r in rows])
    nt = len(train_rows)
    ni = len(test_rows)
    weights = np.bincount(columns[:nt], minlength=len(targets)) / nt
    grids = []
    native = []
    with torch.no_grad():
        proteins = net.target_projection(torch.stack([vectors[k] for k in targets]).to(device))
        for batch_i, raw in enumerate(loader(rows)):
            b = move_batch(raw, device)
            valid = b["component_validity"]
            emb = {
                name: net.component_projections[name](net.graph_encoder(b["graphs"][name]))
                * valid[:, j : j + 1]
                for j, name in enumerate(COMPONENT_NAMES)
            }
            de = net.descriptor_network(b["descriptors"])
            link = net.linker_context(torch.cat([emb["linker"], de, valid], 1))
            ec = net.e3_interaction(
                emb["e3_ligand"], net.e3_projection(b["e3_esm"])
            ) * torch.sigmoid(net.e3_gate(link))
            tg = torch.sigmoid(net.target_gate(link))
            values = []
            for protein in proteins:
                tc = net.target_interaction(emb["warhead"], protein.expand(len(valid), -1)) * tg
                z = net.classifier(
                    torch.cat([emb["full"], tc, ec, link, tc * ec, de, valid], 1)
                ).squeeze(1)
                values.append(z.cpu().numpy())
            grids.append(np.stack(values, 1))
            native.append(net(b).cpu().numpy())
            if (batch_i + 1) % 10 == 0:
                print("DL batches", batch_i + 1, flush=True)
    grid = np.concatenate(grids)
    native = np.concatenate(native)
    assert np.max(abs(grid[np.arange(len(rows)), columns] - native)) < 1e-4
    save_predictions(
        a.output,
        "dl",
        a.seed,
        rows,
        ids,
        grid,
        columns,
        weights,
        range(nt),
        range(nt, nt + ni),
        range(nt + ni, len(rows)),
        targets,
        a.model,
        selected_rp_ids(a.data_dir),
    )


def write_metrics(predictions, out):
    results = []
    error_counts = []
    for model, group in predictions.groupby("model"):
        for condition in ("native", "averaged", "fixed"):
            scores = {"model": model, "condition": condition}
            errors = scores.copy()
            for dataset, rows in group.groupby("dataset"):
                scores[dataset] = roc_auc_score(rows.label, rows[condition])
                errors[dataset] = int(((rows[condition] >= 0.5) != rows.label).sum())
            results.append(scores)
            error_counts.append(errors)
    pd.DataFrame(results).to_csv(out / "target_controls.csv", index=False)
    pd.DataFrame(error_counts).to_csv(out / "target_control_errors.csv", index=False)


def merge(paths, out):
    frames = [pd.read_csv(path / "predictions.csv", dtype={"sample_id": str}) for path in paths]
    predictions = pd.concat(frames, ignore_index=True)
    assert not predictions.duplicated(["model", "seed", "dataset", "sample_id"]).any()
    ensembles = []
    for model, group in predictions.groupby("model"):
        assert set(group.seed) == {2025, 2026, 2027}
        means = (
            group.groupby(["dataset", "sample_id"])
            .agg(
                label=("label", "first"),
                n=("seed", "size"),
                native=("native", "mean"),
                averaged=("averaged", "mean"),
                fixed=("fixed", "mean"),
            )
            .reset_index()
        )
        assert means.n.eq(3).all()
        means.to_csv(out / f"{model}_ensemble_predictions.csv", index=False)
        ensembles.append(means.assign(model=model))
    write_metrics(pd.concat(ensembles, ignore_index=True), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["ml", "dl"])
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027])
    ap.add_argument("--model", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    replay = ap.add_mutually_exclusive_group()
    replay.add_argument(
        "--merge", type=Path, nargs="+", help="Directories containing per-seed predictions.csv."
    )
    replay.add_argument(
        "--ensemble-predictions",
        type=Path,
        help="CSV of probabilities already averaged across seeds.",
    )
    add_input_args(ap, features=True)
    a = ap.parse_args()
    a.output = a.output.resolve()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    if a.ensemble_predictions:
        predictions = pd.read_csv(a.ensemble_predictions, dtype={"sample_id": str})
        write_metrics(predictions, a.output)
        return
    if a.merge:
        merge(a.merge, a.output)
        return
    if a.kind is None or a.seed is None or a.model is None:
        ap.error("--kind, --seed and --model are required for scoring")
    (ml_control if a.kind == "ml" else dl_control)(a)


if __name__ == "__main__":
    main()
