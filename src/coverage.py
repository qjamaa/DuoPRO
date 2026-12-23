"""Molecular similarity, exact structures, protein coverage and linker-class audit."""

import argparse, json
from pathlib import Path
from inputs import add_input_args, selected_rp_ids
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


PEG = Chem.MolFromSmarts(
    "[OX2;!R]-[CX4;!R]-[CX4;!R]-[OX2;!R]-[CX4;!R]-[CX4;!R]-[OX2;!R]-[CX4;!R]-[CX4;!R]"
)


def linker_class(smiles):
    m = Chem.MolFromSmiles(str(smiles or "").strip())
    if m is None or m.GetNumAtoms() == 0:
        return "unavailable"
    if len(Chem.GetMolFrags(m)) > 1:
        return "disconnected"
    ring = m.GetRingInfo().NumRings() > 0
    peg = m.HasSubstructMatch(PEG)
    return (
        ("ring_longPEG" if peg else "ring_no_longPEG")
        if ring
        else ("acyclic_longPEG" if peg else "acyclic_other")
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    add_input_args(ap)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.warning")
    pool = read(a.data_dir / "ml_records.json")
    rp = read(a.data_dir / "rp_dl.json")
    meta = pd.read_csv(a.data_dir / "rp_ml.csv").fillna("").set_index("SampleID")
    ids = selected_rp_ids(a.data_dir)
    rp = [
        {
            **r,
            **{
                k: meta.at[r["sample_id"], k]
                for k in ["canonical_smiles", "target_recovered", "e3_ligase", "linker"]
            },
        }
        for r in rp
        if r["sample_id"] in ids
    ]
    # Molecular/category inputs are ML inputs; sequence coverage follows actual DL inputs.
    dl_by_id = {str(r["recovered_index"]): r for r in read(a.data_dir / "dl_records.json")}
    pool = [
        {
            **r,
            **{
                k: dl_by_id[str(r["recovered_index"])][k]
                for k in ["target_sequence_key", "e3_sequence_key"]
            },
        }
        for r in pool
    ]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    cache = {}

    def enc(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            assert m is not None
            cache[s] = (
                Chem.MolToSmiles(m, isomericSmiles=True),
                gen.GetFingerprint(m),
                gen.GetSparseFingerprint(m),
                gen.GetSparseCountFingerprint(m),
            )
        return cache[s]

    for r in pool + rp:
        enc(r["canonical_smiles"])
    rows = []
    coverage = []
    for sp in read(ROOT / "data/splits/record.json"):
        train = [pool[i] for i in sp["train"]]
        tf = [enc(r["canonical_smiles"]) for r in train]
        canon = {x[0] for x in tf}
        for cohort, rr in [("internal", [pool[i] for i in sp["test"]]), ("rp", rp)]:
            targets = {r["target_recovered"] for r in train}
            e3s = {r["e3_ligase"] for r in train}
            ts = {r["target_sequence_key"] for r in train}
            es = {r["e3_sequence_key"] for r in train}
            pairs = {(r["target_sequence_key"], r["e3_sequence_key"]) for r in train}
            coverage.append(
                dict(
                    seed=sp["seed"],
                    cohort=cohort,
                    n=len(rr),
                    unseen_target_category=sum(r["target_recovered"] not in targets for r in rr),
                    unseen_e3_category=sum(r["e3_ligase"] not in e3s for r in rr),
                    unseen_target_sequence=sum(r["target_sequence_key"] not in ts for r in rr),
                    unseen_e3_sequence=sum(r["e3_sequence_key"] not in es for r in rr),
                    seen_protein_pairs=sum(
                        (r["target_sequence_key"], r["e3_sequence_key"]) in pairs for r in rr
                    ),
                )
            )
            for r in rr:
                q = enc(r["canonical_smiles"])
                v = [
                    max(DataStructs.BulkTanimotoSimilarity(q[k], [x[k] for x in tf]))
                    for k in [1, 2, 3]
                ]
                rows.append(
                    dict(
                        seed=sp["seed"],
                        cohort=cohort,
                        sample_id=r.get("sample_id", r["recovered_index"]),
                        exact_structure=q[0] in canon,
                        bit2048=v[0],
                        sparse_binary=v[1],
                        sparse_count=v[2],
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(a.output / "similarity_per_record.csv", index=False)
    d.groupby(["cohort", "seed"])[["bit2048", "sparse_binary", "sparse_count"]].median().to_csv(
        a.output / "similarity_medians.csv"
    )
    d.groupby(["cohort", "seed"]).exact_structure.sum().to_csv(
        a.output / "exact_molecule_counts.csv"
    )
    pd.DataFrame(coverage).to_csv(a.output / "protein_coverage.csv", index=False)
    original = pd.read_csv(ROOT / "data/provenance/rp_source_metadata.csv").set_index("id")
    classes = []
    for r in rp:
        c = linker_class(r["linker"])
        assert c == original.at[r["sample_id"], "linker_class"], r["sample_id"]
        classes.append(dict(sample_id=r["sample_id"], linker_class=c))
    pd.DataFrame(classes).to_csv(a.output / "linker_classes.csv", index=False)
    print(
        "Coverage calculated for 3 seeds; linker classes verified for", len(classes), "RP records"
    )


if __name__ == "__main__":
    main()
