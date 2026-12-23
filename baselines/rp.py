"""Train the four-head RP-PROTAC model with cached input features."""

import os, json, time, random, importlib.util
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from training_resume import save_resume, load_resume

OUT = Path(os.environ["DUOPRO_RUNS"]) / "rp"
INPUT = Path(os.environ["DUOPRO_RUNS"]) / "se3/input_protocol.json"
SEEDS = [2025, 2026, 2027]
OUT.mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def atomic(p, value):
    Path(p).write_text(json.dumps(value, indent=2), encoding="utf-8")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    author = module("rp_author", Path(os.environ["DUOPRO_RP_SOURCE"]) / "src/protac_model.py")
    utils = module("rp_utils", Path(os.environ["DUOPRO_RP_SOURCE"]) / "src/utils.py")
    c = torch.load(os.environ["DUOPRO_RP_COMPOUNDS"], map_location="cpu", weights_only=True)
    proteins = torch.load(os.environ["DUOPRO_RP_PROTEINS"], map_location="cpu", weights_only=True)
    return author, utils, c, proteins, torch.device(os.environ.get("DUOPRO_DEVICE", "cuda"))


def batched(rows, indices, c, proteins, utils, device):
    items = []
    for i in indices:
        r = rows[i]
        items.append(
            (
                proteins[r["target_sequence"]],
                c[r["warhead"]],
                c[r["linker"]],
                c[r["e3_ligand"]],
                proteins[r["e3_sequence"]],
                int(r["label"]),
            )
        )
    return [t.to(device) for t in utils.protac_collate_fn(items)]


@torch.no_grad()
def predict(model, rows, ids, c, proteins, utils, device):
    model.eval()
    records = []
    for start in range(0, len(ids), 8):
        indices = ids[start : start + 8]
        *x, yy = batched(rows, indices, c, proteins, utils, device)
        z, sd, _ = model(*x)
        records += [
            dict(
                recovered_index=str(rows[i]["recovered_index"]),
                label=int(rows[i]["label"]),
                raw_logit=float(a),
                probability=float(b),
            )
            for i, a, b in zip(
                indices, z.flatten().cpu().tolist(), z.sigmoid().flatten().cpu().tolist()
            )
        ]
    return records


def train():
    author, utils, c, proteins, device = setup()
    p = read(INPUT)
    rows = p["rows"]
    with (OUT / "RUNNING.lock").open("x") as f:
        f.write(str(os.getpid()))
    try:
        for seed in SEEDS:
            folder = OUT / f"seed{seed}"
            folder.mkdir(exist_ok=True)
            if (folder / "complete.json").exists():
                continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            split = p["splits"][str(seed)]
            net = author.Predictor(num_heads=4).to(device)
            opt = torch.optim.Adam(net.parameters(), lr=0.0001, weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max", patience=5, factor=0.1
            )
            n = sum(int(rows[i]["label"]) for i in split["train"])
            weight = torch.tensor((len(split["train"]) - n) / n, device=device)
            state = dict(epoch=0, best=-1.0, best_epoch=0, stale=0, history=[], seconds=0.0)
            resume = folder / "resume.pt"
            if resume.exists():
                state = load_resume(resume, net, opt, OUT / "design.json", scheduler=scheduler)
            previous = state["seconds"]
            started = time.monotonic()
            print("START current4", seed, state["epoch"], flush=True)
            for epoch in range(state["epoch"] + 1, 101):
                if state["stale"] >= 20:
                    break
                net.train()
                order = np.random.permutation(split["train"]).tolist()
                loss_sum = 0.0
                for start in range(0, len(order), 64):
                    group = order[start : start + 64]
                    opt.zero_grad(set_to_none=True)
                    for offset in range(0, len(group), 8):
                        ix = group[offset : offset + 8]
                        *x, yy = batched(rows, ix, c, proteins, utils, device)
                        z, sd, _ = net(*x)
                        sample = z.unsqueeze(0) + sd.unsqueeze(0) * torch.randn(
                            (30,) + sd.shape, device=device
                        )
                        target = (yy * 0.9 + 0.05).view(1, -1, 1).expand_as(sample)
                        loss = (
                            torch.nn.functional.binary_cross_entropy_with_logits(
                                sample, target, pos_weight=weight
                            )
                            * len(ix)
                            / len(group)
                        )
                        assert torch.isfinite(loss)
                        loss.backward()
                        loss_sum += float(loss.detach())
                    opt.step()
                val = predict(net, rows, split["validation"], c, proteins, utils, device)
                auc = float(
                    roc_auc_score([r["label"] for r in val], [r["probability"] for r in val])
                )
                scheduler.step(auc)
                improved = auc > state["best"]
                if improved:
                    state.update(best=auc, best_epoch=epoch, stale=0)
                    torch.save(
                        dict(
                            model_state_dict={
                                k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                            },
                            seed=seed,
                            heads=4,
                            epoch=epoch,
                            validation_auc=auc,
                        ),
                        folder / "best.pt",
                    )
                    atomic(folder / "selected_validation.json", dict(epoch=epoch, predictions=val))
                else:
                    state["stale"] += 1
                state.update(epoch=epoch, seconds=previous + time.monotonic() - started)
                state["history"].append(
                    dict(
                        epoch=epoch,
                        validation_auc=auc,
                        loss_sum=loss_sum,
                        improved=improved,
                        stale=state["stale"],
                    )
                )
                save_resume(resume, net, opt, state, OUT / "design.json", scheduler=scheduler)
                atomic(folder / "progress.json", state)
                atomic(
                    OUT / "status.json",
                    dict(state="training", seed=seed, epoch=epoch, pid=os.getpid()),
                )
                if epoch % 5 == 0:
                    print("EPOCH current4", seed, epoch, "best", state["best_epoch"], flush=True)
            atomic(
                folder / "complete.json",
                dict(
                    seed=seed, **state, test_forwards=0
                ),
            )
            print("COMPLETE current4", seed, state["best_epoch"], flush=True)
            del net, opt, scheduler
            torch.cuda.empty_cache()
        atomic(OUT / "status.json", dict(state="training_complete_pending_verification", models=3))
    finally:
        (OUT / "RUNNING.lock").unlink(missing_ok=True)


if __name__ == "__main__":
    train()
