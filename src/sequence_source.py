from __future__ import annotations

import re
from collections import Counter, defaultdict

UNIPROT_RE = re.compile(
    r"(?<![A-Z0-9])(?:"
    r"[OPQ][0-9][A-Z0-9]{3}[0-9]|"
    r"[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]|"
    r"[A-NR-Z][0-9]{2}[A-Z0-9]{3}[0-9]{2}"
    r")(?![A-Z0-9])"
)

MUTATION_RE = re.compile(r"(?:^|-)(?P<ref>[A-Z])(?P<pos>[0-9]+)(?P<alt>[A-Z])(?=-|$)")


def sequence_key(role: str, accession: str, name: str = "", variant: str = "") -> str:
    parts = [role, accession, name]
    if variant:
        mutation_codes = re.findall(r"[A-Z][0-9]+[A-Z]|[A-Z][0-9]+_[A-Z][0-9]+DEL", variant.upper())
        if not mutation_codes or not any(code in name.upper() for code in mutation_codes):
            parts.append(variant)
    return re.sub(r"[^A-Za-z0-9]+", "_", "_".join(part for part in parts if part)).strip("_")


def make_sequence_keys(rows: list[dict[str, str]]) -> None:
    candidates = {"target": defaultdict(set), "e3": defaultdict(set)}
    for row in rows:
        candidates["target"][row["target_sequence"]].add(
            sequence_key(
                "target", row["target_accession"], row["target_recovered"],
                row.get("mutations_applied", ""),
            )
        )
        candidates["e3"][row["e3_sequence"]].add(sequence_key("e3", row["e3_accession"]))

    for role, sequences in candidates.items():
        keys = {
            sequence: min(names, key=lambda name: (len(name), name.casefold(), name))
            for sequence, names in sequences.items()
        }
        if len(set(keys.values())) != len(keys):
            raise ValueError(f"{role} sequence identifiers are not unique")
        for row in rows:
            row[f"{role}_sequence_key"] = keys[row[f"{role}_sequence"]]


E3_ACCESSIONS = {
    "CRBN": "Q96SW2",
    "VHL": "P40337",
    "IAP": "Q13490",
    "cIAP1": "Q13490",
    "XIAP": "P98170",
    "MDM2": "Q00987",
    "KEAP1": "Q14145",
    "DCAF15": "Q66K64",
}

TARGET_ACCESSIONS = {
    "ABL": "P00519",
    "Alpha-tubulin": "Q71U36",  # TUBA1A_HUMAN
    "BCR-ABL": "P00519",  # ABL1 kinase sequence used as the target proxy
    "BCR-ABL-E255K": "P00519",
    "BCR-ABL-H396R": "P00519",
    "BCR-ABL-T315I": "P00519",
    "BCR-ABL-V468F": "P00519",
    "BRD3-BD2": "Q15059",
    "BRD4-BD1": "O60885",
    "BRD4-BD2": "O60885",
    "BRDT": "Q58F21",
    "CRABP2": "P29373",
    "ERK1": "P27361",
    "ERK2": "P28482",
    "GSPT1": "P15170",
    "H-PGDS": "O60760",
    "HPK1": "Q92918",
    "NS3": "Q99IB8",  # HCV JFH-1 polyprotein; NS3 chain is extracted below
    "NSD3": "Q9BZ95",
    "PDL1": "Q9NZQ7",
    "RAR": "P10276",
    "WDR5": "P61964",
}

MUTATION_TARGETS = {
    "ALK-G1202R": "Q9UM73",
    "BRAF-D594N": "P15056",
    "BRAF-G466E": "P15056",
    "BRAF-G466V": "P15056",
    "BRAF-G469A": "P15056",
    "BRAF-K601E": "P15056",
    "BRAF-V600E": "P15056",
    "BRAF-V600K": "P15056",
    "BCR-ABL-E255K": "P00519",
    "BCR-ABL-H396R": "P00519",
    "BCR-ABL-T315I": "P00519",
    "BCR-ABL-V468F": "P00519",
    "BTK-C481S": "Q06187",
    "CDK12-C1039F": "Q9NYV4",
    "EGFR-L858R": "P00533",
    "EGFR-L858R-T790M": "P00533",
    "EGFR-L858R-T790M-C797S": "P00533",
    "EGFR-L858R-T790M-L718Q": "P00533",
    "FKBP12-F36V": "P62942",
    "KRAS-G12C": "P01116",
}


def choose_accessions(rows: list[dict[str, str]]) -> dict[str, str]:
    observed: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        target = row["target_recovered"]
        for accession in UNIPROT_RE.findall(row["target_uniprot_raw"] or ""):
            observed[target][accession] += 1

    mapping: dict[str, str] = {}
    targets = sorted({row["target_recovered"] for row in rows})
    for target in targets:
        if target in MUTATION_TARGETS:
            mapping[target] = MUTATION_TARGETS[target]
        elif observed[target]:
            mapping[target] = observed[target].most_common(1)[0][0]
        elif target in TARGET_ACCESSIONS:
            mapping[target] = TARGET_ACCESSIONS[target]
        else:
            raise ValueError(f"No target UniProt mapping for {target}")
    return mapping


def apply_mutations(target: str, sequence: str) -> tuple[str, str, list[str]]:
    if target == "NS3":
        # UniProt Q99IB8 is the JFH-1 full polyprotein. NS3 is residues
        # 814-1661 in the reviewed entry, matching the paper's JFH-1 system.
        return sequence[813:1661], "Q99IB8[NS3:814-1661]", []

    if target == "FKBP12-F36V":
        # The conventional FKBP12 F36V construct numbers the mature protein
        # without the initiator methionine; this is F37 in UniProt P62942.
        result = list(sequence)
        if len(result) < 37 or result[36] != "F":
            raise ValueError("FKBP12 F36V engineering-position validation failed")
        result[36] = "V"
        applied = ["F36V(engineering;UniProt:F37V)"]
        return "".join(result), "canonical+" + applied[0], applied

    mutations = MUTATION_RE.findall(target)
    if "e19d" in target.lower():
        # Recorded input in the current 2832-row experiment is the canonical sequence.
        return sequence, "canonical", []
    if not mutations:
        return sequence, "canonical", []

    result = list(sequence)
    applied: list[str] = []
    for ref, position, alt in mutations:
        index = int(position) - 1
        if index < 0 or index >= len(result):
            raise ValueError(f"Mutation {ref}{position}{alt} is outside {target} sequence")
        if result[index] != ref:
            raise ValueError(
                f"Mutation reference mismatch for {target}: expected {ref}{position}, "
                f"UniProt has {result[index]}{position}"
            )
        result[index] = alt
        applied.append(f"{ref}{position}{alt}")
    return "".join(result), "canonical+" + ",".join(applied), applied
