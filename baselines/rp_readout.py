"""Reported RP readout: four heads, corrected inputs, MC30, seed 42."""

import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
import rp


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    author, utils, compounds, proteins, device = rp.setup()
    p = rp.read(rp.INPUT)
    rows = p["rows"]
    output = args.predictions or rp.OUT / "test_mc30_predictions.csv"
    if output.exists():
        raise FileExistsError(output)
    records = []
    # Reset once before all three member constructions, as in the recorded experiment.
    torch.manual_seed(42)
    for seed in rp.SEEDS:
        net = author.Predictor(num_heads=4).to(device)
        checkpoint = torch.load(
            rp.OUT / f"seed{seed}/best.pt", map_location="cpu", weights_only=False
        )
        net.load_state_dict(checkpoint["model_state_dict"])
        net.eval()
        ids = p["splits"][str(seed)]["test"]
        for start in range(0, len(ids), 8):
            ix = ids[start : start + 8]
            *x, labels = rp.batched(rows, ix, compounds, proteins, utils, device)
            z, sd, _ = net(*x)
            noise = torch.randn((30,) + sd.shape, device=device)
            prob = (
                torch.sigmoid(z.unsqueeze(0) + sd.unsqueeze(0) * noise)
                .mean(0)
                .flatten()
                .cpu()
                .tolist()
            )
            for offset, i in enumerate(ix):
                zz = float(z.flatten()[offset])
                ss = float(sd.flatten()[offset])
                nn = noise[:, offset, 0].cpu().tolist()
                reconstructed = float(
                    np.mean(1 / (1 + np.exp(-np.clip(zz + ss * np.array(nn), -700, 700))))
                )
                assert abs(reconstructed - prob[offset]) < 2e-7
                records.append(
                    {
                        "seed": seed,
                        "recovered_index": rows[i]["recovered_index"],
                        "label": int(rows[i]["label"]),
                        "probability": prob[offset],
                        "raw_logit": zz,
                        "std": ss,
                        "standard_normals": json.dumps(nn, separators=(",", ":")),
                    }
                )
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
    assert len(records) == 1125
    with output.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(output)


if __name__ == "__main__":
    main()
