"""SE3-PROTACs author architecture with explicit conformer/batching adaptations."""

import os
import socket


def _offline(*args, **kwargs):
    raise RuntimeError("Local-only comparator; network disabled")


socket.socket.connect = _offline

import argparse, csv, sys, json, random
from pathlib import Path

ROOT = Path(os.environ["DUOPRO_WORKSPACE"])
SOURCE = (
    ROOT / "baselines/upstream/se3"
    if "--predictions" in sys.argv
    else Path(os.environ["DUOPRO_RUNS"]) / "sources/se3"
)
sys.path.insert(0, str(SOURCE))
import numpy as np
import torch, esm
from torch_geometric.data import Data, Batch
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.metrics import roc_auc_score
from model import GraphTransformer, Model, ESMWrapper
from se3_attention import bounded_forward
import se3_attention as attention_runtime
from pair_means import SortedPairMeans

attention_runtime.PairMeans = SortedPairMeans
Model.forward = bounded_forward
from training_resume import load_resume, save_resume, write_frozen_protocol

OUT = Path(os.environ["DUOPRO_RUNS"]) / "se3"
OUT.mkdir(exist_ok=True)


def save(n, x):
    (OUT / n).write_text(json.dumps(x, indent=2), encoding="utf-8")


def normalize_protocol(protocol):
    values = {k: v for k, v in protocol.items() if k not in ('adaptations', 'limits')}
    if values.get("method") == "SE3-PROTACs author architecture, RDKit conformer adaptation":
        values["method"] = "SE3-PROTACs"
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[2025, 2026, 2027])
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    p = json.loads(
        (Path(os.environ["DUOPRO_RUNS"]) / "se3/input_protocol.json").read_text(encoding="utf-8")
    )
    rows = p["rows"]
    device = torch.device(
        os.environ.get("DUOPRO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.65)
    # Cache exact sequences; mean-pooled DuoPRO vectors are not interchangeable with residue embeddings.
    embpath = OUT / "residue_embeddings.pt"
    if args.predictions or embpath.exists():
        emb = torch.load(embpath, map_location="cpu", weights_only=True)
    else:
        ckpt = ROOT / "baselines/assets/esm2_t6_8M_UR50D.pt"
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        encoder, alphabet = esm.pretrained.load_model_and_alphabet_core(
            "esm2_t6_8M_UR50D", payload, regression_data=None
        )
        encoder.eval().to(device)
        convert = alphabet.get_batch_converter()
        emb = {}
        seqs = sorted({r[k] for r in rows for k in ["target_sequence", "e3_sequence"]})
        for i, seq in enumerate(seqs):
            _, _, tokens = convert([("protein", seq)])
            with torch.no_grad():
                v = encoder(tokens.to(device), repr_layers=[6], return_contacts=False)[
                    "representations"
                ][6][0, 1:-1].cpu()
            assert v.shape == (len(seq), 320) and torch.isfinite(v).all()
            emb[seq] = v
            print("SE3 embeddings", i + 1, len(seqs), len(seq), flush=True)
        torch.save(emb, embpath)
        del encoder
        torch.cuda.empty_cache()
    graphpath = OUT / "component_graphs.pt"
    if args.predictions or graphpath.exists():
        cache = torch.load(graphpath, map_location="cpu", weights_only=True)
    else:
        cache = {}
    vocab = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
    failed = []
    for smi in sorted({r[k] for r in rows for k in ["warhead", "e3_ligand", "linker"]}):
        if smi in cache:
            continue
        if args.predictions:
            raise ValueError(f"Missing component graph: {smi}")
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None or m.GetNumAtoms() == 0:
            failed.append(smi)
            continue
        mh = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 20260920
        params.maxIterations = 100
        if AllChem.EmbedMolecule(mh, params) != 0:
            failed.append(smi)
            continue
        AllChem.UFFOptimizeMolecule(mh, maxIters=100)
        # Keep hydrogen atoms, matching author's OpenBabel-generated atom vocabulary unknown bucket.
        cache[smi] = {
            "x": torch.tensor(
                [
                    vocab.index(a.GetSymbol()) if a.GetSymbol() in vocab else len(vocab)
                    for a in mh.GetAtoms()
                ]
            ),
            "pos": torch.tensor(mh.GetConformer().GetPositions(), dtype=torch.float32),
        }
        if len(cache) % 100 == 0:
            torch.save(cache, graphpath)
            print("SE3 conformers", len(cache), flush=True)
    if args.predictions is None:
        torch.save(cache, graphpath)
    eligible = [
        i
        for i, r in enumerate(rows)
        if all(r[k] in cache for k in ["warhead", "e3_ligand", "linker"])
    ]
    splits = {
        seed: {part: [i for i in ix if i in set(eligible)] for part, ix in split.items()}
        for seed, split in p["splits"].items()
    }
    assert splits == p["splits"], (
        "Input filtering must not change the frozen common comparison membership"
    )
    protocol = {
        "method": "SE3-PROTACs",
        "eligible_indices": eligible,
        "excluded_indices": sorted(set(range(len(rows))) - set(eligible)),
        "failed_or_missing_smiles": failed,
        "splits": splits,
        "seeds": [2025, 2026, 2027],
        "epochs": 100,
        "lr": 0.0001,
        "patience": 10,
        "batch": 1,
        "gradient_accumulation": 16,
    }
    pp = OUT / "protocol.json"
    if args.predictions is None:
        write_frozen_protocol(pp, protocol, normalize_protocol)
        save("status.json", {"status": "training", "n_eligible": len(eligible)})
    y = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

    def inputs(i):
        r = rows[i]
        gs = [
            Batch.from_data_list([Data(**cache[r[k]])]).to(device)
            for k in ["e3_ligand", "warhead", "linker"]
        ]
        return (
            gs[0],
            emb[r["e3_sequence"]].unsqueeze(0).to(device),
            gs[1],
            emb[r["target_sequence"]].unsqueeze(0).to(device),
            gs[2],
        )

    records = []
    selected_seeds = [args.seed] if args.seed else [2025, 2026, 2027]
    for seed in selected_seeds:
        if args.predictions is None and (OUT / f"seed{seed}.json").exists():
            continue
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = Model(
            GraphTransformer(10),
            ESMWrapper(),
            GraphTransformer(10),
            ESMWrapper(),
            GraphTransformer(10),
        ).to(device)
        split = splits[str(seed)]

        def predict(ids):
            model.eval()
            prob = []
            with torch.no_grad():
                for i in ids:
                    prob.append(float(model(*inputs(i))[0].softmax(1)[0, 1]))
            return prob

        if args.predictions:
            state = torch.load(OUT / f"seed{seed}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            test = split["test"]
            records.extend(
                (seed, rows[i]["recovered_index"], int(y[i]), probability)
                for i, probability in zip(test, predict(test), strict=True)
            )
            del model
            continue

        opt = torch.optim.Adam(model.parameters(), lr=0.0001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.5, patience=5, min_lr=1e-5
        )
        state = {"epoch": 0, "best": -1.0, "stale": 0, "history": [], "best_state": None}
        resume = OUT / f"seed{seed}.resume.pt"
        if resume.exists():
            state = load_resume(resume, model, opt, pp, scheduler=scheduler, normalize=normalize_protocol)

        for epoch in range(state["epoch"] + 1, 101):
            if state["stale"] >= 10:
                break
            model.train()
            order = np.random.permutation(split["train"]).tolist()
            opt.zero_grad(set_to_none=True)
            for j, i in enumerate(order):
                o = model(*inputs(i))[0]
                size = min(16, len(order) - (j // 16) * 16)
                loss = torch.nn.functional.cross_entropy(o, y[i : i + 1].to(device)) / size
                assert torch.isfinite(loss)
                loss.backward()
                if (j + 1) % 16 == 0 or j == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                if (j + 1) % 200 == 0:
                    torch.cuda.empty_cache()
                    print(
                        "SE3 progress",
                        seed,
                        epoch,
                        j + 1,
                        len(order),
                        "allocated_MB",
                        round(torch.cuda.memory_allocated() / 2**20),
                        "reserved_MB",
                        round(torch.cuda.memory_reserved() / 2**20),
                        flush=True,
                    )
            prob = predict(split["validation"])
            auc = float(roc_auc_score(y[split["validation"]], prob))
            scheduler.step(auc)
            if auc > state["best"]:
                state.update(
                    best=auc,
                    stale=0,
                    best_epoch=epoch,
                    best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                )
            else:
                state["stale"] += 1
            state["epoch"] = epoch
            state["history"].append({"epoch": epoch, "validation_auc": auc})
            save_resume(resume, model, opt, state, pp, scheduler=scheduler)
            save(
                f"seed{seed}_progress.json",
                {
                    "seed": seed,
                    "epoch": epoch,
                    "best_epoch": state["best_epoch"],
                    "best_validation_auc": state["best"],
                    "stale": state["stale"],
                    "status": "training",
                },
            )
            print("SE3", seed, epoch, round(auc, 4), flush=True)
        model.load_state_dict(state["best_state"])
        save(
            f"seed{seed}.json",
            {
                "seed": seed,
                "history": state["history"],
                "best_epoch": state["best_epoch"],
                "predictions": {part: predict(split[part]) for part in ["validation", "test"]},
                "test_indices": split["test"],
            },
        )
        torch.save(state["best_state"], OUT / f"seed{seed}.pt")
    if args.predictions:
        with args.predictions.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "recovered_index", "label", "probability"])
            writer.writerows(records)
        return

    completed = [s for s in [2025, 2026, 2027] if (OUT / f"seed{s}.json").exists()]
    save(
        "status.json",
        {
            "status": "complete" if len(completed) == 3 else "training_remaining_seeds",
            "completed_seeds": completed,
            "seeds": len(completed),
        },
    )


if __name__ == "__main__":
    main()
