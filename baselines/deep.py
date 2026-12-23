"""Train DeepPROTACs on the shared split with [0] for missing linkers."""

import os
import socket


def _offline(*args, **kwargs):
    raise RuntimeError("Local-only comparator; network disabled")


socket.socket.connect = _offline

import ast
import collections
import importlib.util
import json
from pathlib import Path
import time
import zipfile
import argparse

ROOT = Path(os.environ["DUOPRO_WORKSPACE"])
from graph_cache import load_checked, ARCHIVE
from training_resume import configure_deterministic_training, save_resume, load_resume


def main():
    import numpy as np
    import torch
    from torch_geometric.data import Data, Batch
    from rdkit import Chem
    from sklearn.metrics import roc_auc_score

    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--author-batch", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Verify saved test predictions from the best checkpoints")
    args = parser.parse_args()
    original = Path(os.environ["DUOPRO_RUNS"]) / "common"
    out = (Path(os.environ["DUOPRO_RUNS"]) / "common/deep") if args.author_batch else original
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((original / "protocol.json").read_text(encoding="utf-8"))
    rows = protocol["rows"]
    if args.author_batch and not args.replay and not (out / "protocol.json").exists():
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    batch_max = 1 if args.author_batch else 16
    source = ROOT / "baselines/upstream/deep"
    # Read the atom and bond constants from the original preparation script.
    constants = {}
    for node in ast.parse((source / "prepare_data.py").read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id
            in ("LIGAND_ATOM_TYPE", "PROTEIN_ATOM_TYPE", "SMILES_CHAR", "EDGE_ATTR")
        ):
            constants[node.targets[0].id] = ast.literal_eval(node.value)
    spec = importlib.util.spec_from_file_location("author_deepprotacs", source / "model.py")
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    mapping = json.loads(
        (ROOT / "baselines/assets/graph_positions.json").read_text(encoding="utf8")
    )
    tokens = []
    missing = []
    for r in rows:
        if not r["linker"]:
            tokens.append([0])
            missing.append(r["recovered_index"])
            continue
        mol = Chem.MolFromSmiles(r["linker"])
        if mol is None:
            raise ValueError("Invalid nonempty linker: " + r["recovered_index"])
        text = Chem.MolToSmiles(mol)
        vocab = constants["SMILES_CHAR"]
        tokens.append([vocab.index(c) if c in vocab else len(vocab) for c in text])
    graphs = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for kind in ("ligase_pocket", "target_pocket"):
            data, slices = load_checked(archive, kind)
            samples = []
            lookup = torch.tensor(
                [
                    constants["PROTEIN_ATOM_TYPE"].index(
                        Chem.GetPeriodicTable().GetElementSymbol(i + 1)
                    )
                    if Chem.GetPeriodicTable().GetElementSymbol(i + 1)
                    in constants["PROTEIN_ATOM_TYPE"]
                    else len(constants["PROTEIN_ATOM_TYPE"])
                    for i in range(118)
                ]
            )
            for r in rows:
                i = r["author_graph_position"]
                samples.append(
                    Data(
                        x=lookup[data.x[slices["x"][i] : slices["x"][i + 1]]].clone(),
                        edge_index=data.edge_index[
                            :, slices["edge_index"][i] : slices["edge_index"][i + 1]
                        ].clone(),
                        edge_attr=data.edge_attr[
                            slices["edge_attr"][i] : slices["edge_attr"][i + 1]
                        ].clone(),
                    )
                )
            graphs[kind] = samples
        for kind, field in (("ligase_ligand", "e3_lig_path"), ("target_ligand", "war_path")):
            cache = {}
            samples = []
            for r in rows:
                filename = mapping[r["author_graph_position"]][field]
                if filename not in cache:
                    lines = archive.read("PROTAC-8K/" + kind + "/" + filename).decode().splitlines()
                    atoms = []
                    for line in lines[lines.index("@<TRIPOS>ATOM") + 1 :]:
                        if line.startswith("@<TRIPOS>"):
                            break
                        if line.strip():
                            atoms.append(line.split())
                    indexes = {fields[0]: i for i, fields in enumerate(atoms)}
                    vocab = constants["LIGAND_ATOM_TYPE"]
                    x = [
                        vocab.index(a[5].split(".")[0])
                        if a[5].split(".")[0] in vocab
                        else len(vocab)
                        for a in atoms
                    ]
                    edges = []
                    attrs = []
                    for line in lines[lines.index("@<TRIPOS>BOND") + 1 :]:
                        if line.startswith("@"):
                            break
                        if not line.strip():
                            continue
                        _, a, b, bond = line.split()[:4]
                        edges.append((indexes[a], indexes[b]))
                        attrs.append(constants["EDGE_ATTR"][bond])
                    cache[filename] = Data(
                        x=torch.tensor(x),
                        edge_index=torch.tensor(edges + [(b, a) for a, b in edges]).T,
                        edge_attr=torch.tensor(attrs + attrs),
                    )
                samples.append(cache[filename])
            graphs[kind] = samples
    settings = {
        "method": "DeepPROTACs public architecture with PROTAC-8K mapped pockets/ligands",
        "epochs": 30,
        "patience": 15,
        "lr": 0.0001,
        "batch_max": batch_max,
        "batch_rule": "Only equal-length linker token sequences share a batch; avoid author LSTM last-padded-position ambiguity",
        "missing_linker_ids": missing,
        "missing_linker_representation": [0],
        "adaptations": [
            "Shared independent train/validation/test split",
            "Validation AUROC checkpoint selection",
            "Batch size 1 to up-to-16 with equal sequence length",
            "MOL2 parser recognizes section boundaries including UNITY_ATOM_ATTR; attributes are not atom rows",
            "Pocket graphs from mapped PROTAC-8K heavy-atom cache, element coding remapped to author vocabulary; docking not regenerated",
        ],
        "not_original_paper_result_replication": True,
    }
    settings_path = out / "deepprotacs_settings.json"
    if args.author_batch:
        settings["batch_rule"] = (
            "Author batch size 1; shuffled training records; validation-only checkpoint selection"
        )
        settings["adaptations"] = [
            x for x in settings["adaptations"] if not x.startswith("Batch size")
        ]
    device = torch.device(
        os.environ.get("DUOPRO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    )
    if not args.replay:
        settings["execution"] = configure_deterministic_training(str(device))
    content = json.dumps(settings, indent=2)
    if not args.replay:
        if settings_path.exists() and settings_path.read_text() != content:
            raise RuntimeError("Frozen settings changed")
        settings_path.write_text(content)
    labels = torch.tensor([int(r["label"]) for r in rows])

    def batches(indices, shuffle=False):
        grouped = collections.defaultdict(list)
        for i in indices:
            grouped[len(tokens[i])].append(i)
        chunks = []
        for group in grouped.values():
            if shuffle:
                np.random.shuffle(group)
            chunks.extend(
                group[start : start + batch_max] for start in range(0, len(group), batch_max)
            )
        if shuffle:
            np.random.shuffle(chunks)
        for ix in chunks:
            g = [
                Batch.from_data_list([graphs[k][i] for i in ix]).to(device)
                for k in ("ligase_ligand", "ligase_pocket", "target_ligand", "target_pocket")
            ]
            yield (
                ix,
                g,
                torch.tensor([tokens[i] for i in ix], device=device),
                [len(tokens[i]) for i in ix],
            )

    for seed in (2025, 2026, 2027):
        result_path = out / f"deepprotacs_seed{seed}.json"
        if result_path.exists() and not args.replay:
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = author.ProtacModel(
            author.GraphConv(10),
            author.GraphConv(5),
            author.GraphConv(10),
            author.GraphConv(5),
            author.SmilesNet(),
        ).to(device)
        split = protocol["splits"][str(seed)]

        def predict(indices):
            model.eval()
            values = {}
            with torch.no_grad():
                for ix, g, t, n in batches(indices):
                    probs = model(*g, t, n).softmax(1)[:, 1].cpu().tolist()
                    values.update(zip(ix, probs))
            return [values[i] for i in indices]

        if args.replay:
            checkpoint = torch.load(out / f"deepprotacs_seed{seed}.pt", map_location="cpu",
                                    weights_only=True)
            if checkpoint["seed"] != seed or checkpoint["settings"]["batch_max"] != batch_max:
                raise ValueError(f"Checkpoint settings differ for seed {seed}")
            model.load_state_dict(checkpoint["model_state_dict"])
            reference = json.loads(result_path.read_text(encoding="utf-8"))["predictions"]["test"]
            indices = split["test"]
            if [str(rows[i]["recovered_index"]) for i in indices] != [
                str(r["recovered_index"]) for r in reference
            ]:
                raise ValueError(f"Test records differ for seed {seed}")
            probabilities = predict(indices)
            expected = [r["probability"] for r in reference]
            error = float(np.max(np.abs(np.array(probabilities) - expected)))
            auroc = roc_auc_score(labels[indices], probabilities)
            reference_auroc = roc_auc_score(labels[indices], expected)
            if error > 2e-5 or abs(auroc - reference_auroc) > 1e-4:
                raise ValueError(f"DeepPROTACs seed {seed}: AUROC {auroc:.8f}, max difference {error:.8g}")
            print(f"DeepPROTACs seed {seed}: AUROC {auroc:.8f}, max difference {error:.8g}", flush=True)
            continue

        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        history = []
        best = -1.0
        stale = 0
        best_epoch = 0
        best_state = None
        first = 1
        elapsed = 0.0
        start = time.time()
        resume = out / f"deepprotacs_seed{seed}.resume.pt"
        if resume.exists():
            p = load_resume(resume, model, optimizer, settings_path)
            history = p["history"]
            best = p["best"]
            stale = p["stale"]
            best_epoch = p["best_epoch"]
            best_state = p["best_state"]
            first = p["epoch"] + 1
            elapsed = p["seconds"]

        for epoch in range(first, 31):
            if stale >= 15:
                break
            model.train()
            loss_sum = 0.0
            for ix, g, t, n in batches(split["train"], True):
                optimizer.zero_grad(set_to_none=True)
                logits = model(*g, t, n)
                loss = torch.nn.functional.cross_entropy(logits, labels[ix].to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss) * len(ix)
            score = float(roc_auc_score(labels[split["validation"]], predict(split["validation"])))
            history.append(
                {"epoch": epoch, "loss": loss_sum / len(split["train"]), "validation_auc": score}
            )
            if score > best + 1e-8:
                best = score
                best_epoch = epoch
                stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            save_resume(
                resume,
                model,
                optimizer,
                {
                    "epoch": epoch,
                    "history": history,
                    "best": best,
                    "best_epoch": best_epoch,
                    "stale": stale,
                    "best_state": best_state,
                    "seconds": elapsed + time.time() - start,
                },
                settings_path,
            )
            print(f"DeepPROTACs adapted seed={seed} epoch={epoch} val_auc={score:.4f}", flush=True)
        model.load_state_dict(best_state)
        predictions = {
            part: [
                {"recovered_index": rows[i]["recovered_index"], "probability": float(p)}
                for i, p in zip(split[part], predict(split[part]))
            ]
            for part in ("validation", "test")
        }
        torch.save(
            {"model_state_dict": best_state, "settings": settings, "seed": seed},
            out / f"deepprotacs_seed{seed}.pt",
        )
        result_path.write_text(
            json.dumps(
                {
                    "method": settings["method"],
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_validation_auc": best,
                    "history": history,
                    "predictions": predictions,
                    "seconds": elapsed + time.time() - start,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
