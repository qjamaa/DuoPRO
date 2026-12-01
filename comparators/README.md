# Dedicated-method adapters

The training operations are taken from the completed experimental scripts. Local path bindings and helper module names were changed for packaging; no additional training has been performed. Exact upstream fingerprints and input differences are in `../settings/comparator_versions.json`. Existing per-epoch histories are in `logs/`; `diagnostics.json` gives the selected DegradeMaster checkpoints, train loss, validation AUROC, probability ranges and label direction.

Set `DUOPRO_WORKSPACE` to the asset workspace and `DUOPRO_RUNS` to a new writable run directory. Place `common_input.json` at `$DUOPRO_RUNS/common/protocol.json` and `corrected_input.json` at `$DUOPRO_RUNS/se3/input_protocol.json`. The workspace-relative upstream paths in each adapter identify the exact source/asset layout. Set `DUOPRO_GRAPH_ARCHIVE` to the original PROTAC-8K ZIP. Preserve its record map at `data/external_candidates/protac8k/audit/name_original.json`. The archived graph mapping uses `author_graph_position` in the supplied input records.

Entry points:

```sh
python comparators/deep.py --author-batch
python comparators/stan.py
python comparators/degrademaster.py --seed 2025
python comparators/se3.py
python comparators/rp.py
```

RP additionally requires `DUOPRO_RP_SOURCE` (upstream commit a7d1942cd55f27528985e65361f03e4e721f7a04), `DUOPRO_RP_COMPOUNDS`, `DUOPRO_RP_EXTENSION` and `DUOPRO_RP_PROTEINS` for its original LEMON and ESM2-650M cached assets. Copy the recorded design JSON to `$DUOPRO_RUNS/rp/design.json` when reproducing the checkpoint provenance hash.

The model-specific upstream environments must be installed separately. The original saved runtime is PyTorch 2.3.1+cu121, PyG 2.5.3 and fair-esm 2.0.0; STAN additionally uses its upstream DGLLife/DGL requirements, and DegradeMaster requires the upstream torch-scatter/EGNN dependencies. Source snapshots and external graph caches are prerequisites, not substituted by DuoPRO molecular graphs. Training resumes are protocol-hash checked.

DegradeMaster uses measured class 1 as positive and softmax column 1. Its 227 auxiliary values are zero in the upstream feature=False configuration. Existing histories record train loss and validation AUROC; selected-checkpoint validation log loss is reconstructed from saved validation probabilities in diagnostics.json. Per-epoch validation losses were not logged in the original runs.
