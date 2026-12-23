"""Author STAN architecture on frozen common records, train-only preprocessing."""

import argparse
import os
import socket


def _offline(*args, **kwargs):
    raise RuntimeError("Local-only comparator; network disabled")


socket.socket.connect = _offline

import sys, json, pickle, random, tomllib
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from sklearn.metrics import roc_auc_score
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski

ROOT = Path(os.environ["DUOPRO_WORKSPACE"])
SRC = ROOT / "baselines/upstream/stan"
sys.path.insert(0, str(SRC))
from training_resume import configure_deterministic_training, save_resume, load_resume
from model import PROTAC_STAN
from data import data_to_graph, columns

OUT = Path(os.environ["DUOPRO_RUNS"]) / "common/stan"
OUT.mkdir(exist_ok=True)


class SafeArray(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in [
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
        ]:
            return super().find_class(m, n)
        raise ValueError((m, n))


def save(name, x):
    (OUT / name).write_text(json.dumps(x, indent=2), encoding="utf-8")


def main(replay=False):
    torch.set_num_threads(4)
    original = Path(os.environ["DUOPRO_RUNS"]) / "common/protocol.json"
    p = json.loads(original.read_text(encoding="utf-8"))
    rows = p["rows"]
    cache = SRC / "data/PROTAC-fine/esm_s_map.pkl"
    emb = SafeArray(cache.open("rb")).load()
    assert all(
        r["target_accession"] in emb and r["e3_accession"] in emb and not r["mutations_applied"]
        for r in rows
    )
    cfg = tomllib.loads((SRC / "config.toml").read_text())
    protocol = {
        "method": "PROTAC-STAN author architecture, mapped cached ESM-S inputs, RDKit descriptor adaptation",
        "n": len(rows),
        "splits": p["splits"],
        "training": {
            "seeds": [2025, 2026, 2027],
            "epochs": 100,
            "batch": 4,
            "lr": 0.0005,
            "patience_validation_loss": 30,
            "checkpoint": "validation continuous-probability AUROC",
        },
        "changes": [
            "RDKit MolLogP replaces PubChem XLogP3; other descriptors computed with RDKit",
            "Descriptor standardization fitted on training only, not full CSV",
            "Validation separate from final test; AUROC from probabilities, not hard predictions",
            "Singleton last training batch merged to avoid BatchNorm failure",
        ],
        "limits": [
            "Cached vectors mapped by exact unmutated accession; vector sequence provenance not independently verified",
            "Internal record split retains original molecular overlap",
            "Not original-paper score replication",
            "Previously inspected test set; exploratory comparator expansion",
        ],
    }
    pp = OUT / "protocol.json"
    device = torch.device(
        os.environ.get("DUOPRO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    )
    if not replay:
        protocol["execution"] = configure_deterministic_training(str(device))
    encoded = json.dumps(protocol, indent=2)
    if not replay:
        if pp.exists():
            if pp.read_text(encoding="utf-8") != encoded:
                raise ValueError(f"Training protocol differs in {OUT}; select a new run directory")
        else:
            pp.write_text(encoded)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    features = []
    for r in rows:
        m = Chem.MolFromSmiles(r["canonical_smiles"])
        assert m is not None
        features.append(
            [
                Descriptors.MolWt(m),
                rdMolDescriptors.CalcExactMolWt(m),
                Crippen.MolLogP(m),
                m.GetNumHeavyAtoms(),
                rdMolDescriptors.CalcNumRings(m),
                Lipinski.NumHAcceptors(m),
                Lipinski.NumHDonors(m),
                Lipinski.NumRotatableBonds(m),
                rdMolDescriptors.CalcTPSA(m),
            ]
        )
    features = np.array(features)
    assert np.isfinite(features).all()
    poi = torch.tensor(
        np.stack([emb[r["target_accession"]] for r in rows]), dtype=torch.float32, device=device
    )
    e3 = torch.tensor(
        np.stack([emb[r["e3_accession"]] for r in rows]), dtype=torch.float32, device=device
    )
    for seed in [2025, 2026, 2027]:
        result_path = OUT / f"seed{seed}.json"
        if result_path.exists() and not replay:
            continue
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        split = p["splits"][str(seed)]
        tr = split["train"]
        if replay:
            checkpoint = torch.load(OUT / f"seed{seed}.pt", map_location="cpu", weights_only=True)
            mean, sd = checkpoint["mean"].numpy(), checkpoint["sd"].numpy()
        else:
            mean = features[tr].mean(0)
            sd = features[tr].std(0, ddof=1)
            sd[sd == 0] = 1
        z = (features - mean) / sd
        graphs = [
            data_to_graph(dict(zip(columns, [r["canonical_smiles"], *z[i]])))
            for i, r in enumerate(rows)
        ]
        assert all(g.x.shape[1] == 146 and torch.isfinite(g.x).all() for g in graphs)
        model = PROTAC_STAN(cfg["model"]).to(device)

        def chunks(ids):
            batches = [ids[i : i + 4] for i in range(0, len(ids), 4)]
            if len(batches) > 1 and len(batches[-1]) == 1:
                last = batches.pop()
                batches[-1].extend(last)
            assert [i for batch in batches for i in batch] == list(ids)
            return batches

        def predict(ids):
            model.eval()
            probs = []
            loss = 0.0
            with torch.no_grad():
                for ix in chunks(list(ids)):
                    o = model(
                        Batch.from_data_list([graphs[i] for i in ix]).to(device), e3[ix], poi[ix]
                    )
                    target = torch.tensor(y[ix], device=device)
                    loss += torch.nn.functional.nll_loss(o, target, reduction="sum").item()
                    probs.extend(o.exp()[:, 1].cpu().tolist())
            return probs, loss / len(ids)

        if replay:
            model.load_state_dict(checkpoint["state_dict"])
            reference = json.loads(result_path.read_text(encoding="utf-8"))
            indices = split["test"]
            if indices != reference["test_indices"] or seed != reference["seed"]:
                raise ValueError(f"Test records or seed differ for seed {seed}")
            probabilities, _ = predict(indices)
            expected = reference["predictions"]["test"]
            error = float(np.max(np.abs(np.array(probabilities) - expected)))
            auroc = roc_auc_score(y[indices], probabilities)
            reference_auroc = roc_auc_score(y[indices], expected)
            if error > 2e-5 or abs(auroc - reference_auroc) > 1e-4:
                raise ValueError(f"PROTAC-STAN seed {seed}: AUROC {auroc:.8f}, max difference {error:.8g}")
            print(f"PROTAC-STAN seed {seed}: AUROC {auroc:.8f}, max difference {error:.8g}", flush=True)
            continue

        opt = torch.optim.Adam(model.parameters(), lr=0.0005)
        state = {
            "epoch": 0,
            "best": -1.0,
            "best_loss": float("inf"),
            "stale": 0,
            "history": [],
            "best_state": None,
        }
        resume = OUT / f"seed{seed}.resume.pt"
        if resume.exists():
            state = load_resume(resume, model, opt, pp)
        for epoch in range(state["epoch"] + 1, 101):
            if state["stale"] >= 30:
                break
            model.train()
            for ix in chunks(np.random.permutation(tr).tolist()):
                opt.zero_grad(set_to_none=True)
                o = model(Batch.from_data_list([graphs[i] for i in ix]).to(device), e3[ix], poi[ix])
                loss = torch.nn.functional.nll_loss(o, torch.tensor(y[ix], device=device))
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
            prob, vl = predict(split["validation"])
            auc = float(roc_auc_score(y[split["validation"]], prob))
            if auc > state["best"]:
                state.update(
                    best=auc,
                    best_epoch=epoch,
                    best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                )
            if vl < state["best_loss"]:
                state.update(best_loss=vl, stale=0)
            else:
                state["stale"] += 1
            state["epoch"] = epoch
            state["history"].append({"epoch": epoch, "validation_auc": auc, "validation_loss": vl})
            save_resume(resume, model, opt, state, pp)
            print("STAN", seed, epoch, round(auc, 4), flush=True)
        model.load_state_dict(state["best_state"])
        pred = {part: predict(split[part])[0] for part in ["validation", "test"]}
        save(
            f"seed{seed}.json",
            {
                "seed": seed,
                "history": state["history"],
                "best_epoch": state["best_epoch"],
                "best_validation_auc": state["best"],
                "predictions": pred,
                "test_indices": split["test"],
            },
        )
        torch.save(
            {"state_dict": state["best_state"], "mean": mean, "sd": sd}, OUT / f"seed{seed}.pt"
        )
    if not replay:
        save("status.json", {"status": "complete", "seeds": 3})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Verify saved test predictions from the best checkpoints")
    args = parser.parse_args()
    if args.replay:
        main(replay=True)
    else:
        save("status.json", {"status": "running"})
        try:
            main()
        except Exception as e:
            save("status.json", {"status": "failed", "error": repr(e)})
            raise
