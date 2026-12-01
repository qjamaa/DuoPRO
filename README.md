# DuoPRO

Code and saved results for PROTAC degradation prediction with feature-based machine learning and component-aware graph models.

## Layout

- `src/`: feature construction, model definitions, training, prediction and evaluation.
- `data/`: modeling inputs, fixed partitions and cached protein representations.
- `settings/`: training settings and fixed fusion configuration.
- `results/`: saved predictions used for the reported analyses.
- `models/`: trained DuoPRO ML and DL checkpoints, with training histories and saved predictions.

## Recalculate saved results

Run from this directory:

```sh
python src/evaluate_results.py --skip-hashes
python src/compare_models.py
python src/common_bootstrap.py
python src/publication_bootstrap.py
```

The evaluation uses each seed's actual training records and model input fields for protein coverage. The fixed fusion is `0.60 * ML + 0.40 * DL`; it is retained for the corrected models rather than selected again for each evaluation.

## Training and prediction interfaces

Use Python 3.12. The ML and DL environments use different RDKit versions, matching the reported experiments. Install each environment separately:

```sh
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-dl.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

For recalculating saved results only, `requirements-replay.txt` is sufficient. From the repository root, examples for the two model environments are:

```sh
python src/predict_ml.py --algorithm catboost --seed 2025 --output replay/ml.csv
python src/train_predict_dl.py predict --task main_full_normal_2025 --device cpu --output replay/dl.json
python src/predict_ml.py --cohort common --seed 2025 --output replay/common_ml.csv
python src/train_predict_dl.py predict --task common_full_normal_2025 --device cpu --output replay/common_dl.json
python src/predict_ml.py --dataset external --seed 2025 --output replay/external_ml.csv
python src/train_predict_dl.py predict --dataset external --task main_full_normal_2025 --device cpu --output replay/external_dl.json
python src/feature_contributions.py --seed 2025 --output replay/feature_contributions.npz
python src/train_ml.py --algorithm catboost --seed 2025 --output rerun/ml
python src/train_predict_dl.py train --task main_full_normal_2025 --device cuda --output rerun/dl
```

`train_ml.py` supports the main, molecular-group, common-data and matched-training comparisons, ML feature ablations and class balancing. `settings/dl.json` lists 42 main/grouped DL configurations; `settings/common_dl.json` adds the three common-data models. The prediction commands also accept `--dataset rp1383`. Each training command writes to a new output path and uses the saved training and validation partitions.

## Data and reported analyses

The original 2,832 records are from PROTAC-Databank; the additional 929 records are used for DL training and the matched-training comparison. `data/label_corrections.json` and `data/component_corrections.json` identify the label and component changes. `data/discordant_labels.csv` lists the 15 same-molecule/target-sequence/E3-sequence groups with opposite source labels. Source labels are retained for these 30 records.

`results/S1/external_inputs.json` contains the 50 external records included in the paper. RP-PROTAC records support the cross-dataset and complementarity analyses. Files in `results/S1`–`results/S10` correspond to the supplement sections. The top-level prediction files support the main, grouped, ablation and uncertainty comparisons. `results/fusion_validation_grid.csv` records the corrected-model validation grid; all reported evaluations retain ML/DL weights 0.60/0.40.

## Dedicated-method comparisons

`results/S3` contains per-record predictions, per-seed metrics and summary results for the 375 common test records. `settings/comparator_versions.json` records the exact author-source SHA-256 fingerprints, the RP-PROTAC commit, input fields, local adaptations and correction counts by partition. The reported SE3-PROTACs results use all three completed corrected-input runs.

The supplied training and replay commands cover DuoPRO. Dedicated third-party methods are supplied as saved predictions and implementation settings; their upstream repositories are linked in `settings/comparator_versions.json`.

## Reproduction checks

Full internal-test replay covers all 567 records for each of three CatBoost, LightGBM and DL models. Saved-result checks also cover class balancing, ablations, the common-data and grouped fusion comparisons, external classification and source-pair effects, target-input controls, protein coverage and publication-level bootstrap intervals.

## Protein sequence encoding

The experimental residue encoder is provided as `src/encode_sequences.py`. It accepts the packaged modeling JSON/CSV or a sequence catalog and uses local ESM-2 weights:

```sh
python src/encode_sequences.py --input data/dl_corrected_3761.json --checkpoint /path/to/esm2_t30_150M_UR50D.pt --output rerun/protein_vectors.pt --device cpu
```

Install `requirements-encoder.txt` in the DL environment. Model checkpoint SHA-256: `881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62`. The original encoder functions are unchanged: layer 30, 640 dimensions, no BOS/EOS residues, nonoverlapping chunks of at most 1,022 residues, float32 residue pooling and chunk-length weighting. CUDA inference uses float16 autocast; hardware/backend differences can produce small floating-point differences from the supplied caches.

`settings/database_export.json` identifies the actual PROTAC-DB download by filename, date and SHA-256. `results/S1/bmx_label_provenance.csv` lists all 17 Table 1 compounds, including the five excluded because DC50 <100 nM and Dmax is unreported.

## Review access

This repository is private during manuscript preparation. Review materials are supplied as the accompanying reproducibility ZIP, with a SHA-256 file and a complete internal file manifest. The manuscript version identifies the repository tag; reviewer access can use the supplied archive independently of GitHub permissions.

## Comparator implementation adapters

`comparators/` now includes the actual training operations used for DeepPROTACs, PROTAC-STAN, supervised DegradeMaster, SE3-PROTACs and four-head RP-PROTAC, together with existing training histories, fixed input maps and saved-run diagnostics. Configure paths as documented in `comparators/README.md`. These adapters require the identified upstream code and model-specific assets; the core DuoPRO installation is separate.
