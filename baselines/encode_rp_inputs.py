"""Regenerate the paper's frozen RP inputs from component SMILES/sequences."""

import argparse, importlib.util, json, sys, types
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["compounds", "proteins"])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument(
        "--reference", type=Path, help="Optional existing input cache for numerical verification"
    )
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    records = json.loads((HERE / "data/components.json").read_text(encoding="utf8"))["rows"]
    name = "lemon_100_a1.0_b1.0.pt" if a.kind == "compounds" else "esm2_t33_650M_UR50D.pt"
    torch.set_num_threads(2)
    cache = {}
    report = {
        "kind": a.kind,
        "records": len(records),
        "cache_entries": 0,
    }
    if a.kind == "compounds":
        lm = load_module("rp_input_lemon", HERE / "upstream/rp_encoding/lemon_model.py")
        shim = types.ModuleType("src")
        shim.GNN = lm.GNN
        sys.modules["src"] = shim
        dp = types.ModuleType("rp_input_processing")
        dp.__file__ = str(HERE / "upstream/rp_encoding/data_processing.py")
        sys.modules[dp.__name__] = dp
        source = (
            Path(dp.__file__)
            .read_text(encoding="utf8")
            .replace("from transformers import AutoTokenizer, AutoModel", "")
        )
        exec(compile(source, dp.__file__, "exec"), dp.__dict__)
        net = lm.GNN(num_layer=5, emb_dim=300)
        net.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True))
        net.eval()
        keys = sorted({r[k] for r in records for k in ["warhead", "linker", "e3_ligand"]})
        with torch.no_grad():
            for i, s in enumerate(keys, 1):
                v = dp.smiles_to_embedding(net, s).cpu()
                assert v.ndim == 2 and v.shape[1] == 300 and torch.isfinite(v).all()
                cache[s] = v
                if i % 100 == 0:
                    print("compounds", i, len(keys), flush=True)
        report.update(device="cpu", embedding_dimension=300)
    else:
        import esm

        payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        net, alphabet = esm.pretrained.load_model_and_alphabet_core(
            "esm2_t33_650M_UR50D", payload, regression_data=None
        )
        del payload
        net.eval().to(a.device)
        convert = alphabet.get_batch_converter()
        keys = sorted({r[k] for r in records for k in ["target_sequence", "e3_sequence"]})
        report["truncated_sequences"] = sum(len(s) > 1020 for s in keys)
        with torch.no_grad():
            for i, s in enumerate(keys, 1):
                _, _, tokens = convert([("protein", s[:1020])])
                v = net(tokens.to(a.device), repr_layers=[33], return_contacts=False)[
                    "representations"
                ][33][0].cpu()
                assert v.shape == (min(len(s), 1020) + 2, 1280) and torch.isfinite(v).all()
                cache[s] = v
                print("proteins", i, len(keys), flush=True)
        report.update(
            device=a.device,
            embedding_dimension=1280,
            layer=33,
            max_tokens=1022,
            includes_BOS_EOS=True,
        )
    report["cache_entries"] = len(cache)
    if a.reference:
        ref = torch.load(a.reference, map_location="cpu", weights_only=True)
        assert set(cache) == set(ref)
        report["reference_max_absolute_difference"] = max(
            float((cache[k] - ref[k]).abs().max()) for k in cache
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, a.output)
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
