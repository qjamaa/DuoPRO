"""Generate frozen ESM-2 residue-mean caches using the experimental encoder."""

import argparse
import csv
import json
from pathlib import Path
from sequence_source import sequence_key
import torch

MODEL_NAME = "esm2_t30_150M_UR50D"
REPRESENTATION_LAYER = 30
EMBEDDING_DIMENSION = 640
MAX_RESIDUES = 1022


def split_sequence(sequence: str) -> list[str]:
    return [
        sequence[start : start + MAX_RESIDUES] for start in range(0, len(sequence), MAX_RESIDUES)
    ]


def encode_sequence(sequence: str, model, batch_converter, device: torch.device) -> torch.Tensor:
    weighted_sum = None
    total_residues = 0
    for chunk_index, chunk in enumerate(split_sequence(sequence)):
        _, _, tokens = batch_converter([(f"chunk_{chunk_index}", chunk)])
        tokens = tokens.to(device)
        with torch.no_grad():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                result = model(
                    tokens,
                    repr_layers=[REPRESENTATION_LAYER],
                    return_contacts=False,
                )
        representation = result["representations"][REPRESENTATION_LAYER][0, 1 : len(chunk) + 1]
        chunk_mean = representation.float().mean(dim=0).cpu()
        weighted = chunk_mean * len(chunk)
        weighted_sum = weighted if weighted_sum is None else weighted_sum + weighted
        total_residues += len(chunk)
    if weighted_sum is None or total_residues != len(sequence):
        raise RuntimeError("ESM-2 chunk accounting failed")
    embedding = weighted_sum / total_residues
    if embedding.shape != (EMBEDDING_DIMENSION,) or not torch.isfinite(embedding).all():
        raise RuntimeError(f"Invalid ESM-2 embedding: shape={tuple(embedding.shape)}")
    return embedding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Sequence catalog or records with sequences and UniProt accession or target name fields",
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Local esm2_t30_150M_UR50D.pt"
    )
    parser.add_argument(
        "--regression",
        type=Path,
        help="Local contact-regression checkpoint; not used to pool residue representations",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.input.suffix.lower() == ".csv":
        with args.input.open(encoding="utf-8-sig", newline="") as handle:
            records = list(csv.DictReader(handle))
    else:
        records = json.loads(args.input.read_text(encoding="utf-8-sig"))
    sequences = {}
    if isinstance(records, dict):
        for key, item in records.items():
            sequences[key] = item["sequence"] if isinstance(item, dict) else item
    else:
        for row in records:
            for role in ["target", "e3"]:
                sequence = row[role + "_sequence"]
                supplied = row.get(role + "_sequence_key")
                accession = row.get(role + "_accession") or row.get(
                    "poi_uniprot" if role == "target" else "e3_uniprot", ""
                )
                name = (
                    row.get("target_recovered") or row.get("Target") or row.get("poi", "")
                    if role == "target"
                    else row.get("e3_ligase") or row.get("E3 ligase", "")
                )
                variant = row.get("mutations_applied", "") if role == "target" else ""
                key = supplied or sequence_key(role, accession, name, variant)
                if key in sequences and sequences[key] != sequence:
                    raise ValueError("Sequence identifier maps to different sequences: " + key)
                sequences[key] = sequence
    if not sequences or any(not value for value in sequences.values()):
        raise ValueError("Expected nonempty protein sequences")
    import esm

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    regression = (
        torch.load(args.regression, map_location="cpu", weights_only=False)
        if args.regression
        else None
    )
    model, alphabet = esm.pretrained.load_model_and_alphabet_core(
        MODEL_NAME, checkpoint, regression_data=regression
    )
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model.eval().requires_grad_(False).to(device)
    converter = alphabet.get_batch_converter()
    vectors = {}
    for index, key in enumerate(sorted(sequences), 1):
        vectors[key] = encode_sequence(sequences[key], model, converter, device)
        print(index, len(sequences), key, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vectors, args.output)
    metadata = dict(
        model=MODEL_NAME,
        layer=30,
        dimension=640,
        device=args.device,
        max_residues_per_chunk=1022,
        special_tokens="Exclude BOS and EOS",
        pooling="Residue mean, then chunk-length-weighted mean; nonoverlapping chunks",
        key_rule="UniProt accession with target name and variant when available",
        cuda_autocast="float16; convert residues to float32 before pooling",
        records=len(vectors),
        input_file=args.input.name,
        checkpoint_file=args.checkpoint.name,
        output_file=args.output.name,
    )
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
