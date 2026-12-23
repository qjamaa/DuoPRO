"""Input locations shared by training, prediction and analysis."""

import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
PROCESSED = DATA / "processed"


def add_input_args(parser, *, features=False):
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROCESSED,
        help="Model inputs from prepare (default: data/processed)",
    )
    if features:
        parser.add_argument(
            "--features-dir",
            type=Path,
            default=DATA / "cache",
            help="Directory containing the ESM-2 feature files (default: data/cache)",
        )


def selected_rp_ids(data_dir):
    if data_dir.resolve() == PROCESSED:
        with (DATA / "provenance/rp_screening_manifest.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            ids = [
                r["sample_id"]
                for r in csv.DictReader(f)
                if r["status"] == "eligible_unseen_publication"
            ]
    else:
        ids = json.loads((data_dir / "rp1225_ids.json").read_text(encoding="utf8"))
    if len(ids) != 1225 or len(set(ids)) != 1225:
        raise ValueError("Expected 1,225 distinct RP-PROTAC sample IDs")
    return set(ids)
