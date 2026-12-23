"""Fetch the two frozen RP input encoders from their recorded official URLs."""

import argparse, json, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--encoder", choices=["lemon", "esm2", "both"], default="both")
    a = ap.parse_args()
    records = json.loads((HERE / "assets/pretrained_encoders.json").read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for name, r in records.items():
        if a.encoder != "both" and not name.startswith(a.encoder):
            continue
        p = a.output / name
        if p.exists():
            print("already exists", p)
            continue
        temporary = p.with_suffix(".partial")
        with opener.open(r["url"], timeout=60) as response, temporary.open("wb") as out:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                out.write(block)
        temporary.replace(p)
        print("downloaded", p)


if __name__ == "__main__":
    main()
