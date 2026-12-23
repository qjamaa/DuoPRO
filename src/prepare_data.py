"""Rebuild current model records from the archived source CSV and sequence records."""

import argparse, csv, json
from pathlib import Path
from rdkit import Chem
from recover_source import read_databank, recover_rows
from sequence_source import E3_ACCESSIONS, apply_mutations, make_sequence_keys, choose_accessions

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "data/raw/databank"
    _, source = read_databank((raw / "PROTAC-Databank.csv").read_bytes())
    rows = recover_rows(source, [])
    recovered = table(raw / "DeepPROTACs_2022_recovered_2832.csv")
    assert len(rows) == len(recovered) == 2832
    inventory = {
        "structure_folder_found",
        "structure_complete",
        "structure_file_count",
        "missing_structure_parts",
    }
    for r, ref in zip(rows, recovered):
        for k, v in r.items():
            if k not in inventory:
                assert str(v) == ref[k], (r["recovered_index"], k)
        r.update({k: ref[k] for k in inventory})
    accessions = choose_accessions(rows)
    seqs = read(raw / "protein_sequences.json")
    prepared = []
    for r in rows:
        target = r["target_recovered"]
        ta = accessions[target]
        ts, origin, mut = apply_mutations(target, seqs[ta]["sequence"])
        ea = E3_ACCESSIONS[r["e3_ligase"]]
        es = seqs[ea]["sequence"]
        m = Chem.MolFromSmiles(r["smiles"])
        assert m is not None
        r.update(
            canonical_smiles=Chem.MolToSmiles(m, canonical=True, isomericSmiles=True),
            target_accession=ta,
            target_sequence=ts,
            target_sequence_source=origin,
            mutations_applied=",".join(mut),
            target_sequence_length=len(ts),
            e3_accession=ea,
            e3_sequence=es,
            e3_sequence_source="UniProt:" + ea,
            e3_sequence_length=len(es),
            sequence_ready=True,
        )
        prepared.append({k: str(v) for k, v in r.items()})
    patches = read(ROOT / "data/provenance/input_changes.json")
    for model in ["ml", "dl"]:
        built = [dict(r) for r in prepared]
        lookup = {r["recovered_index"]: r for r in built}
        for change in patches[model]:
            r = lookup[change["recovered_index"]]
            assert r[change["field"]] == change["before"]
            r[change["field"]] = change["after"]
        make_sequence_keys(built)
        expected = read(ROOT / f"data/processed/{model}_records.json")
        assert built == expected, model + " source reconstruction differs"
        (out / f"{model}_records.json").write_text(
            json.dumps(built, ensure_ascii=False, indent=2), encoding="utf8"
        )
    protocol = read(ROOT / "data/processed/common_protocol.json")
    dl_rows = read(out / "dl_records.json")
    by_id = {row["recovered_index"]: row for row in dl_rows}
    # The common subset has its own ordering and transcription of the raw assay text.
    common = [
        dict(by_id[row["recovered_index"]], dc50_nm_raw=row["dc50_nm_raw"])
        for row in protocol["rows"]
    ]
    if common != protocol["rows"]:
        raise ValueError("Common-cohort inputs differ from the saved protocol")
    (out / "common_protocol.json").write_text(
        json.dumps({"rows": common, "splits": protocol["splits"]}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    rp = table(ROOT / "data/raw/rp/rp1393.csv")
    initial = {r["SampleID"] for r in table(ROOT / "data/provenance/rp_initial_exclusions.csv")}
    manifest = table(ROOT / "data/provenance/rp_screening_manifest.csv")
    lookup = {r["sample_id"]: r for r in manifest}
    if {
        r["sample_id"] for r in manifest if r["status"] == "excluded_initial_parent_structure_match"
    } != initial:
        raise ValueError("RP-PROTAC initial exclusions differ from the screening manifest")
    kept = [r for r in rp if r["SampleID"] not in initial]
    assert len(rp) == 1393 and len(kept) == 1383 and len(initial) == 10
    selected = [
        r["SampleID"]
        for r in kept
        if lookup[r["SampleID"]]["status"] == "eligible_unseen_publication"
    ]
    assert len(selected) == 1225
    (out / "rp1225_ids.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    from prepare_external import build_external

    build_external(out)
    print(
        "Rebuilt 2832 ML/DL records, 1225 RP membership IDs and external scoring inputs from archived inputs."
    )


if __name__ == "__main__":
    main()
