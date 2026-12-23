from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def read_databank(raw_csv: bytes) -> tuple[list[str], list[dict[str, str]]]:
    text = raw_csv.decode("gb18030")
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    if "Compound ID" not in header or "Label 1" not in header:
        raise ValueError("Unexpected PROTAC-Databank CSV header")

    rows: list[dict[str, str]] = []
    for source_line, values in enumerate(reader, start=2):
        if len(values) < len(header):
            values += [""] * (len(header) - len(values))
        elif len(values) > len(header):
            raise ValueError(f"CSV line {source_line} has too many fields")
        row = dict(zip(header, values))
        row["__source_line__"] = str(source_line)
        rows.append(row)
    return header, rows


def b_number(value: str) -> int | None:
    match = re.fullmatch(r"[bB](\d+)", value.strip())
    return int(match.group(1)) if match else None


def is_labeled(row: dict[str, str]) -> bool:
    return row["Label 1"] in {"Good", "Bad"}


def is_old_id(row: dict[str, str]) -> bool:
    compound_id = row["Compound ID"].strip()
    if compound_id.isdigit():
        return int(compound_id) <= 2258
    number = b_number(compound_id)
    return number is not None and number <= 375


def recover_target(row: dict[str, str]) -> tuple[str, str]:
    target = row["Target(POI)"].strip()
    source_row_id = row.get("", "").strip()
    original = target

    if row["Compound ID"] == "b101":
        braf_targets = {
            "b101": "BRAF",
            "b102": "BRAF-V600E",
            "b103": "BRAF-K601E",
            "b104": "BRAF-G466E",
            "b105": "BRAF-G466V",
        }
        target = braf_targets[source_row_id]
    elif target == "BCL":
        target = "BCL-xL"
    elif row["E3 Ligase"] == "KEAP1":
        target = {
            "BRD3": "BRD3-BD2",
            "BRD4BD1": "BRD4-BD1",
            "BRD4BD2": "BRD4-BD2",
        }.get(target, target)
    elif target == "PD-L1" and b_number(source_row_id) in range(21, 40):
        target = "PDL1"

    note = "" if target == original else f"target restored from {original} to {target}"
    return target, note


def folder_target(target: str) -> str:
    # The archive uses the hyphenated spelling for both PD-L1 table groups.
    return "PD-L1" if target == "PDL1" else target


def sort_key(row: dict[str, str]) -> tuple[int, int, int]:
    compound_id = row["Compound ID"].strip()
    source_line = int(row["__source_line__"])
    if compound_id.isdigit():
        return 0, int(compound_id), source_line
    source_row_number = b_number(row.get("", ""))
    if source_row_number is None:
        source_row_number = b_number(compound_id) or 10**9
    return 1, source_row_number, source_line


def folder_inventory(names: Iterable[str]) -> dict[str, list[str]]:
    inventory: dict[str, list[str]] = defaultdict(list)
    for name in names:
        if not name.startswith("PROTAC_data/") or name.endswith("/"):
            continue
        relative = name[len("PROTAC_data/") :]
        if "/" not in relative:
            continue
        folder, _ = relative.split("/", 1)
        inventory[folder].append(name)
    return inventory


def structure_status(files: list[str]) -> tuple[bool, str]:
    basenames = [Path(name).name.lower() for name in files]
    required = {
        "target_pdb": any(name.endswith("_targetprotein.pdb") for name in basenames),
        "e3_pdb": any(name.endswith("_e3ligase.pdb") for name in basenames),
        "linker_smi": any(
            name.startswith("linker_") and name.endswith(".smi") for name in basenames
        ),
        "protac_smi": any(
            name.startswith("protac_") and name.endswith(".smi") for name in basenames
        ),
    }
    missing = [key for key, found in required.items() if not found]
    return not missing, ";".join(missing)


def recover_rows(
    databank_rows: list[dict[str, str]], zip_names: list[str]
) -> list[dict[str, object]]:
    selected = [
        dict(row) for row in databank_rows if is_labeled(row) and is_old_id(row)
    ]

    daurk_candidates = [
        row
        for row in databank_rows
        if row["Compound ID"] == "2041"
        and row["Target(POI)"] == "AURKA"
        and row["E3 Ligase"] == "CRBN"
    ]
    if len(daurk_candidates) != 1:
        raise ValueError(f"Expected one dAURK-4/AURKA/CRBN row, found {len(daurk_candidates)}")
    daurk = dict(daurk_candidates[0])
    daurk["Label 1"] = "Good"
    selected.append(daurk)
    selected.sort(key=sort_key)

    inventory = folder_inventory(zip_names)
    recovered: list[dict[str, object]] = []
    for recovered_index, row in enumerate(selected, start=1):
        target, target_note = recover_target(row)
        compound_id = row["Compound ID"].strip()
        source_row_id = row.get("", "").strip()
        original_row_id = source_row_id if source_row_id.startswith("b") else compound_id
        expected_folder = f"{compound_id}_{folder_target(target)}_{row['E3 Ligase'].strip()}"
        files = inventory.get(expected_folder, [])
        complete, missing_files = structure_status(files)

        is_daurk = compound_id == "2041" and target == "AURKA" and row["E3 Ligase"] == "CRBN"
        notes = [note for note in [target_note] if note]
        if is_daurk:
            notes.append(
                "Label 1 restored from None to Good using Supplementary Table 2 "
                "and the primary dAURK-4 study"
            )

        recovered.append(
            {
                "recovered_index": recovered_index,
                "original_row_id": original_row_id,
                "compound_id": compound_id,
                "databank_source_line": int(row["__source_line__"]),
                "name": row["Name"],
                "target_uniprot_raw": row["target Uniprot"],
                "target_original": row["Target(POI)"],
                "target_recovered": target,
                "e3_ligase": row["E3 Ligase"],
                "smiles": row["Smiles"],
                "linker": row["Linker"],
                "warhead": row["Warhead"],
                "e3_ligand": row["E3 ligand"],
                "label_text": row["Label 1"],
                "label": 1 if row["Label 1"] == "Good" else 0,
                "dc50_nm_raw": row["DC50 (nM)"],
                "dmax_pct_raw": row["Dmax (%)"],
                "article_doi": row["Article DOI"],
                "databank_filename_raw": row["Filenames"],
                "structure_folder": expected_folder,
                "structure_folder_found": bool(files),
                "structure_complete": complete,
                "structure_file_count": len(files),
                "missing_structure_parts": missing_files,
                "recovery_note": "; ".join(notes),
            }
        )
    return recovered
