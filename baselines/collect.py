"""Collect only the five reported comparator predictions after training."""

import csv, json, os
from pathlib import Path

R = Path(os.environ["DUOPRO_RUNS"])
records = []
for method, folder, pattern, structured in [
    ("deep", "common/deep", "deepprotacs_seed{seed}.json", True),
    ("stan", "common/stan", "seed{seed}.json", False),
    ("degrademaster", "common/dm", "dm_supervised_seed{seed}.json", True),
    ("se3", "se3", "seed{seed}.json", False),
]:
    protocol = json.loads(
        (R / ("se3/input_protocol.json" if method == "se3" else "common/protocol.json")).read_text(
            encoding="utf8"
        )
    )
    for seed in [2025, 2026, 2027]:
        q = json.loads((R / folder / pattern.format(seed=seed)).read_text(encoding="utf8"))
        ix = protocol["splits"][str(seed)]["test"]
        pp = q["predictions"]["test"]
        assert len(pp) == len(ix) == 375
        for i, v in zip(ix, pp):
            r = protocol["rows"][i]
            if structured:
                assert str(v["recovered_index"]) == str(r["recovered_index"])
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "recovered_index": r["recovered_index"],
                    "label": int(r["label"]),
                    "probability": v["probability"] if structured else v,
                }
            )
with (R / "rp/test_mc30_predictions.csv").open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        records.append(
            {
                "method": "rp",
                "seed": int(r["seed"]),
                "recovered_index": r["recovered_index"],
                "label": int(r["label"]),
                "probability": float(r["probability"]),
            }
        )
assert len(records) == 5 * 3 * 375
out = R / "common_comparator_predictions.csv"
with out.open("w", encoding="utf8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
print(out)
