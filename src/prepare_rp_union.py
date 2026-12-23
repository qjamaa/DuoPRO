"""Rebuild the historical RP union from the authors' four external CSVs."""

import argparse, json
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]


def parent(s):
    m = Chem.MolFromSmiles(str(s))
    assert m is not None
    m = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.LargestFragmentChooser().choose(m))
    return Chem.MolToSmiles(m, isomericSmiles=False)


def build_union(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(ROOT / "data/provenance/rp_historical_exclusion_structures.csv")
    seen = set(pool.canonical_smiles.map(parent))
    parts = []
    traces = []
    for name in ["unseen_both", "unseen_pair", "unseen_poi", "unseen_protac"]:
        d = pd.read_csv(ROOT / f"data/raw/rp/author_repository/{name}.csv")
        d["unseen_type"] = name
        d["parent"] = d.protac.map(parent)
        parts.append(d)
        traces.extend(
            [{"source_csv": name + ".csv", "source_data_row": i + 1} for i in range(len(d))]
        )
    combined = pd.concat(parts, ignore_index=True)
    selected = (
        combined[~combined.parent.isin(seen)]
        .copy()
        .sort_values(["parent", "unseen_type"])
        .drop_duplicates("parent", keep="first")
    )
    trace = [{"SampleID": "rp_union_" + str(i), **traces[j]} for i, j in enumerate(selected.index)]
    selected = selected.rename(
        columns={
            "protac": "canonical_smiles",
            "poi_ligand": "warhead",
            "poi_sequence": "target_sequence",
            "poi": "Target",
            "e3": "E3 ligase",
        }
    )
    selected["SampleID"] = ["rp_union_" + str(i) for i in range(len(selected))]
    ref = pd.read_csv(ROOT / "data/raw/rp/rp1393.csv").fillna("").astype(str).reset_index(drop=True)
    actual = selected.fillna("").astype(str).reset_index(drop=True)
    assert list(actual.columns) == list(ref.columns)
    assert actual.equals(ref), "Historical source replay differs"
    selected.to_csv(output / "rp1393.csv", index=False)
    pd.DataFrame(trace).to_csv(output / "rp1393_source_rows.csv", index=False)
    report = {
        "author_external_rows": len(combined),
        "historical_exclusion_pool_rows": len(pool),
        "union_rows": len(selected),
        "all_cells_match_archived_union": True,
        "source_counts": selected.unseen_type.value_counts().to_dict(),
        "algorithm": "Largest fragment, uncharge, non-isomeric canonical parent; exclude historical pool; sort parent/unseen_type; retain first per parent.",
    }
    (output / "rp_union_reconstruction.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(build_union(args.output), indent=2))
