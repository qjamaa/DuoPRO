"""Reconstruct external model inputs from archived source tables and explicit assignments."""

import argparse, csv, json
from pathlib import Path
from rdkit import Chem
from sequence_source import E3_ACCESSIONS, sequence_key

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf8")


def build_external(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from prepare_rp_union import build_union

    build_union(out)
    raw = table(out / "rp1393.csv")
    excluded = {r["SampleID"] for r in table(ROOT / "data/provenance/rp_initial_exclusions.csv")}
    rows = [r for r in raw if r["SampleID"] not in excluded]
    aliases = read(ROOT / "data/provenance/rp_target_aliases.json")
    training = read(ROOT / "data/processed/dl_records.json")
    training_keys = {
        role: {
            row[f"{role}_sequence"]: row[f"{role}_sequence_key"] for row in training
        }
        for role in ("target", "e3")
    }
    ml = []
    dl = []
    catalog = {}
    for i, r in enumerate(rows, 1):
        m = {k: v for k, v in r.items() if k not in ["dc50", "dmax", "label"]}
        m["Target"] = aliases.get(r["Target"], r["Target"])
        m["target_recovered"] = m["Target"]
        m["e3_ligase"] = m["E3 ligase"]
        ml.append(m)
        d = dict(
            recovered_index=str(i),
            **{k: r[k] for k in ["canonical_smiles", "warhead", "linker", "e3_ligand"]},
            target_sequence_key=training_keys["target"].get(
                r["target_sequence"], sequence_key("target", r["poi_uniprot"], r["Target"])
            ),
            e3_sequence_key=training_keys["e3"].get(
                r["e3_sequence"], sequence_key("e3", r["e3_uniprot"])
            ),
            label=r["label"],
            sample_id=r["SampleID"],
        )
        dl.append(d)
        for role in ["target", "e3"]:
            catalog[d[role + "_sequence_key"]] = {
                "sequence": r[role + "_sequence"],
                "source": "rp1393.csv",
            }
    lookup = {r["sample_id"]: r for r in dl}
    for change in read(ROOT / "data/provenance/rp_dl_input_changes.json"):
        r = lookup[change["sample_id"]]
        assert r[change["field"]] == change["before"]
        r[change["field"]] = change["after"]
    assert ml == table(ROOT / "data/processed/rp_ml.csv"), "RP ML reconstruction mismatch"
    assert dl == read(ROOT / "data/processed/rp_dl.json"), "RP DL reconstruction mismatch"
    with (out / "rp_ml.csv").open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(table(ROOT / "data/processed/rp_ml.csv")[0]))
        w.writeheader()
        w.writerows(ml)
    dump(out / "rp_dl.json", dl)
    dump(out / "rp_sequences.json", catalog)
    author = {
        int(r["Compound ID"]): r for r in table(ROOT / "data/raw/egfr/author_structures_labels.csv")
    }
    assign = read(ROOT / "data/raw/egfr/component_assignments.json")
    seq = read(ROOT / "data/raw/databank/protein_sequences.json")
    target = seq["P00533"]["sequence"]
    target = target[:745] + target[750:]
    eg = []
    ec = {}
    for a in assign:
        n = a["recovered_index"]
        r = author[n]
        mol = Chem.MolFromSmiles(r["Structure"])
        assert mol is not None
        e3 = seq[{"VHL": "P40337", "CRBN": "Q96SW2"}[a["e3_ligase"]]]["sequence"]
        activity = next(v for k, v in r.items() if k.startswith("Activity in reducing"))
        assert activity in ["Active", "Inactive"]
        d = dict(
            recovered_index=n,
            canonical_smiles=Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
            **{k: a[k] for k in ["warhead", "linker", "e3_ligand"]},
            target_sequence_key=sequence_key("target", "P00533", "EGFR-e19d", "E746_A750del"),
            e3_sequence_key=sequence_key("e3", E3_ACCESSIONS[a["e3_ligase"]]),
            label=int(activity == "Active"),
            **{k: a[k] for k in ["sample_id", "target_recovered", "e3_ligase", "series"]},
        )
        d["target_recovered"] = aliases.get(d["target_recovered"], d["target_recovered"])
        eg.append(d)
        for role, s in [("target", target), ("e3", e3)]:
            ec[d[role + "_sequence_key"]] = {
                "sequence": s,
                "source": "P00533 del746-750"
                if role == "target"
                else a["e3_ligase"] + " archived UniProt reference",
            }
    assert eg == read(ROOT / "data/processed/egfr.json"), "EGFR reconstruction mismatch"
    dump(out / "egfr.json", eg)
    dump(out / "egfr_sequences.json", ec)
    dump(
        out / "external_reconstruction_report.json",
        {
            "rp_rows": len(rows),
            "egfr_rows": len(eg),
            "rp_sequences": len(catalog),
            "egfr_sequences": len(ec),
            "reference_inputs_equal": True,
            "source_scope": "See data/raw/egfr/component_assignments_provenance.json for archived-input provenance and upstream source gaps.",
        },
    )
    return ec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    build_external(args.output)
