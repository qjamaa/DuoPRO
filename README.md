# DuoPRO

DuoPRO predicts PROTAC-induced protein degradation.

[Download the complete DuoPRO reproducibility package](https://github.com/qjamaa/DuoPRO/releases/download/v1.0.2/DuoPRO.zip).

Python 3.12 is required. Install Python and make the `python` command available in your terminal. On Windows, enable the option to add Python to PATH during installation, then open a new PowerShell window and run `python --version` to confirm it reports version 3.12. Run all commands from the `DuoPRO` project root.

## Reproduce the analyses from saved predictions

The first command installs the analysis packages. The second reads the saved predictions in `results/` and the validation predictions in `runs/full/`. It runs the analyses and writes the results to `runs/analysis/`.

```sh
python -m pip install -r requirements/analysis.txt
python src/analyze.py --input-dir results --output runs/analysis
```

To run an analysis on its own, use the command in its section.

The package includes saved predictions in `results/`. Each section below gives the command to run and where to find the CSV files it creates. For example, `python src/analyze.py internal` saves the internal test analysis results to `runs/analysis/internal/`.

### Fusion weight comparison (Supplementary Table S2c)

Run the following commands to reproduce Table S2c.

```powershell
python src/analyze.py fusion-weights
if ($LASTEXITCODE -ne 0) { throw "Fusion weight analysis failed." }
@'
import pandas as pd

path = "runs/analysis/fusion-weights/fusion_weights.csv"
weights = pd.read_csv(path)
weights["Sample SD"] = weights[["Seed 2025", "Seed 2026", "Seed 2027"]].std(axis=1, ddof=1)
weights.to_csv(path, index=False)
'@ | python -
```

`runs/analysis/fusion-weights/fusion_weights.csv` contains validation AUROCs by seed, their mean and sample standard deviation for all 11 weight pairs. To use validation predictions from a new run, pass its output directory with `--validation-runs`.

### Internal testing (Section 4.1, Table 2 and Figure 4)

The following command reproduces the results for Table 2 and Figure 4 on the 567 internal test records.

```sh
python src/analyze.py internal
```

Results are saved in `runs/analysis/internal/`.

- Table 2: `internal_ensemble.json` contains AUROC, accuracy, precision, recall and F1, calculated after averaging each record's predicted probabilities across the three seeds. DuoPRO's AUROC is under `fusion.auroc`.
- Figure 4: `training_predictions.csv` contains the CatBoost predictions for seed 2025 used to calculate the confusion matrix at a threshold of 0.5. The corresponding precision, recall and F1 are in `training_metrics.csv`.

### Comparison with published methods (Section 4.1, Table 3 and Figure 5)

The following command summarizes the results for both fusion models and five published methods on the 375 test records.

```sh
python src/analyze.py comparison
```

Results are saved in `runs/analysis/comparison/`. `common_mean_sd.csv` contains the means and standard deviations of AUROC, accuracy, precision, recall and F1. `common_per_seed.csv` contains the results by seed. `common_predictions.csv` contains the predicted probabilities.

The common-test model checkpoints for all five comparison methods are in `runs/full/comparators/`.

To generate test probabilities from the fitted RP-PROTAC, SE3-PROTACs and supervised DegradeMaster models, use the DL environment below and run:

```powershell
$dlPython = (Resolve-Path .\.venv-dl\Scripts\python.exe).Path
& $dlPython baselines/run.py predict --method rp --runs runs/full/comparators --device cuda --output runs/predictions/rp.csv
& $dlPython baselines/run.py predict --method se3 --runs runs/full/comparators --device cuda --output runs/predictions/se3.csv
& $dlPython baselines/run.py predict --method degrademaster --runs runs/full/comparators --device cpu --output runs/predictions/degrademaster.csv
```

For DeepPROTACs and PROTAC-STAN, run `baselines/run.py replay` with `--method deep` or `--method stan`, `--runs runs/full/comparators` and `--device cuda`.

### Ablation experiments (Sections 3.3, 3.4, 4.2 and 4.3, Figures 6 and 7)

The following command summarizes the results for Figures 6 and 7.

```sh
python src/analyze.py ablation
```

The means and standard deviations of AUROC, accuracy, precision, recall and F1 for Figures 6 and 7 are in `runs/analysis/ablation/training_mean_sd.csv`. In the same directory, `training_metrics.csv` lists these results by seed, along with log loss, Brier score, prediction errors and errors at extreme predicted probabilities.

### Class balance experiments (Sections 3.5, 4.4 and 4.5, Figures 8 and 9)

The following command summarizes the results for Figures 8 and 9.

```sh
python src/analyze.py balance
```

The means and standard deviations of AUROC, accuracy, precision, recall and F1 for Figures 8 and 9 are in `runs/analysis/balance/training_mean_sd.csv`. In the same directory, `training_metrics.csv` lists these results by seed, along with log loss, Brier score, prediction errors and errors at extreme predicted probabilities.

Run the following command in the ML environment described below to reproduce the training counts and positive weights in Supplementary Table S4a.

```powershell
@'
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from class_balance import training_selection

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

ml_labels = np.array([int(row["label"]) for row in read("data/processed/ml_records.json")])
dl_labels = {str(row["recovered_index"]): int(row["label"]) for row in read("data/processed/dl_records.json")}
rows = []
for split in read("data/splits/record.json"):
    seed = split["seed"]
    labels = ml_labels[split["train"]]
    for strategy in ("normal", "undersample", "oversample", "weighted"):
        selected, _ = training_selection(labels, strategy, seed)
        sampled = read(f"runs/full/dl/main_full_{strategy}_{seed}/sampled_training.json")
        ids = sampled["recovered_indices"]
        positives = [i for i in ids if dl_labels[str(i)] == 1]
        rows.append({
            "Seed": seed, "Strategy": strategy, "Positives": len(positives),
            "Negatives": len(ids) - len(positives),
            "Distinct positives (ML)": len(set(selected[labels[selected] == 1])),
            "Distinct positives (DL)": len(set(positives)),
            "Positive weight": sampled["positive_weight"] or 1,
        })

output = Path("runs/analysis/balance/training_counts.csv")
output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(output, index=False)
'@ | & .\.venv-ml\Scripts\python.exe -
```

`runs/analysis/balance/training_counts.csv` contains the training counts, distinct positive counts for each branch and positive weight by seed and strategy.

### Standard and grouped splits (Sections 3.1 and 4.6, Table 4)

The following command summarizes the results for the standard and grouped splits.

```sh
python src/analyze.py splits
```

Table 4 results are in `runs/analysis/splits/training_mean_sd.csv`. DuoPRO’s mean AUROC is 0.9124 for the standard split and 0.8733 for the grouped split.

### External validation on EGFR (Sections 3.6 and 4.7, Table 5 and Supplementary Table S1)

The following command calculates AUROC for the two EGFR series.

```sh
python src/analyze.py egfr
```

The AUROC for each series is saved in `runs/analysis/egfr/egfr_series_metrics.csv`.

### Complementarity between CatBoost and the graph neural network (Sections 3.7 and 4.8, Figure 10 and Supplementary Table S5b)

The following command summarizes CatBoost and graph neural network compound rankings in the RP-PROTAC paired data.

```sh
python src/analyze.py complementarity
```

Results are saved in `runs/analysis/complementarity/`.

- In `pairs.csv`, `ml_only` marks pairs ranked correctly by CatBoost alone and `dl_only` marks pairs ranked correctly by the graph neural network alone.
- `sources.csv` lists, for each publication, the number of pairs ranked correctly by CatBoost alone and by the graph neural network alone. `complementarity.json` gives the totals for Figure 10 and Supplementary Table S5b.
- `ldha_pair_comparison.csv` and `ido1_pair_comparison.csv` compare predicted rankings with measured activity for Supplementary Tables S6a and S6b.

### Performance before and after fusion (Sections 3.7 and 4.8, Supplementary Tables S7a to S7c)

The following command reproduces the results in Supplementary Tables S7a to S7c.

```sh
python src/analyze.py fusion
```

Results are saved in `runs/analysis/fusion/`.

- For Table S7a, `pair_accounting.csv` lists active–inactive compound pairs whose ordering improved or worsened after fusion and the change in AUROC.
- For Table S7b, `internal_ensemble.json` and `rp_metrics.csv` list AUROC, accuracy, precision, recall, F1, log loss, Brier score and prediction errors for the internal test set and RP-PROTAC, respectively.
- `publication_bootstrap.csv` contains model differences in AUROC, log loss and Brier score with their 95% confidence intervals for Table S7c.

### Effect of concentration on degradation (Section 4.9, Table 7 and Supplementary Section S10)

The following command summarizes the PIKfyve concentration results.

```sh
python src/analyze.py pikfyve
```

Results are saved in `runs/analysis/pikfyve/`. `pikfyve_table7.csv` contains the measurements and predicted probabilities. `pikfyve_all_pairs.csv` records which pairs reversed order and `pikfyve_summary.json` summarizes the changes.

## Predict with the trained models

Load the models in `models/` to obtain predictions for individual records. These examples use seed 2025 and the 567 internal test records from the standard split. Each output file contains the sample ID, observed label and predicted probability.

### CatBoost and LightGBM (Sections 2.3 and 3.1, Supplementary Section S2)

`results/training/validation.csv` contains the validation AUROCs for CatBoost and LightGBM for each seed.

Install both packages in the analysis environment, then run each model. The commands save the predictions in `runs/catboost.csv` and `runs/lgbm.csv`.

```sh
python -m pip install -r requirements/ml.txt
python src/predict.py --kind ml --model models/catboost/2025.joblib --dataset internal --seed 2025 --output runs/catboost.csv
python src/predict.py --kind ml --model models/lgbm/2025.joblib --dataset internal --seed 2025 --output runs/lgbm.csv
```

### Graph neural network (Section 2.4, Figure 3)

Install the DL packages in a separate Python 3.12 environment. The predictions are saved in `runs/dl.csv`.

```sh
python -m pip install -r requirements/dl.txt --extra-index-url https://download.pytorch.org/whl/cu121
python src/predict.py --kind dl --model models/dl/2025.pt --dataset internal --seed 2025 --output runs/dl.csv
```

### Choose a dataset and seed

- Use `--dataset internal` for internal testing (Section 4.1) and `--dataset egfr` for EGFR validation (Section 4.7).
- `--dataset rp` returns predictions for 1,383 RP-PROTAC records. The 1,225 records used in the paper are listed as `eligible_unseen_publication` in `data/provenance/rp_screening_manifest.csv`.
- To switch seeds, replace `2025` with `2026` or `2027` in both the model filename and `--seed`. Use a different `--output` filename for each seed.

## Retrain the models

Run these commands from the project root in Windows PowerShell with Python 3.12. Create separate environments for CatBoost/LightGBM and for the graph neural network/comparison methods.

```powershell
python -m venv .venv-ml
python -m venv .venv-dl
.\.venv-ml\Scripts\python.exe -m pip install -r requirements\ml.txt -r requirements\analysis.txt
.\.venv-dl\Scripts\python.exe -m pip install -r requirements\baselines.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

The command below trains DuoPRO and the five comparison methods using the data in the package, then collects predictions and analysis results.

```powershell
$mlPython = (Resolve-Path .\.venv-ml\Scripts\python.exe).Path
$dlPython = (Resolve-Path .\.venv-dl\Scripts\python.exe).Path
& $mlPython run.py all --ml-python $mlPython --analysis-python $mlPython --dl-python $dlPython --device cuda --runs runs\retrain
```

Training uses the included model code for SE3-PROTACs and DegradeMaster in `baselines/upstream/`. The command above saves the training results to `runs\retrain`. For another run, you can change the `--runs` path to keep the previous results.

After the command above finishes, use the new results in `runs/retrain/` to regenerate these two tables.

- **Table S4a.** Copy the training-count command from the class balance section. Change the input path from `runs/full/dl/` to `runs/retrain/dl/`. Change the output path to `runs/retrain/analysis/balance/training_counts.csv`, then run the command.
- **Table S11.** Copy the last part of the feature contribution commands, starting at `@'`. Change `runs/shap` to `runs/retrain/shap` and run that part. The results are saved to `runs/retrain/shap/shap_summary.csv`.

The comparison-method inputs are in `baselines/data/common.json`, `baselines/data/components.json` and `baselines/assets/common_graphs.zip`. Prediction features are in `data/cache/` and `baselines/assets/`.

## Other analysis commands

### Molecular similarity and protein coverage (Sections 3.8 and 4.9, Table 6, Supplementary Tables S8a and S8b)

The following command summarizes molecular similarity, exact-match counts and protein coverage for the internal test set and RP-PROTAC data, and lists linker classes for RP-PROTAC records.

```powershell
& .\.venv-ml\Scripts\python.exe src\coverage.py --output runs\coverage
```

Results are saved in `runs/coverage/`:

- `similarity_medians.csv` lists median molecular-similarity results by dataset and seed.
- `similarity_per_record.csv` lists molecular similarity for each record.
- `exact_molecule_counts.csv` lists exact matches to training molecules by dataset and seed.
- `protein_coverage.csv` lists target, E3 and target-E3 coverage in the test and RP-PROTAC data.
- `linker_classes.csv` lists linker classes for RP-PROTAC records used in Supplementary Table S5a.

### Gating experiment summary (Sections 3.3 and 4.2, Supplementary Table S3c)

The following command reads the saved gating results in `results/gate/` and produces the results used for Supplementary Table S3c.

```powershell
& .\.venv-ml\Scripts\python.exe src\gate_repeats.py --summarize-only --output results\gate --results-dir runs\gate
```

`runs/gate/paired_results.csv` lists AUROC for the full and no-gate models by data split and seed. The summary is in `runs/gate/summary.json`.

### Target protein input analysis (Sections 3.8 and 4.9, Figure 11, Supplementary Section S9 and Table S9)

This analysis compares predictions using each record’s target protein, predictions averaged across target proteins, and averaged predictions with the target’s overall effect added. It corresponds to Sections 3.8 and 4.9 and Figure 11, and Supplementary Section S9 and Table S9. The following command reads `results/controls/predictions.csv` and summarizes AUROC and error counts for the internal test set and RP-PROTAC.

```powershell
& .\.venv-ml\Scripts\python.exe src\target_controls.py --ensemble-predictions results\controls\predictions.csv --output runs\controls
```

`runs/controls/target_controls.csv` contains AUROCs. `runs/controls/target_control_errors.csv` contains error counts.

### CatBoost and LightGBM feature contributions (Sections 3.4 and 4.3, Supplementary Table S11)

Run the following commands to summarize feature contributions for both models across the three seeds.

```powershell
foreach ($algorithm in @('catboost', 'lgbm')) {
    foreach ($seed in 2025, 2026, 2027) {
        & .\.venv-ml\Scripts\python.exe src\shap_groups.py --algorithm $algorithm --model "models/$algorithm/$seed.joblib" --seed $seed --output runs\shap
        if ($LASTEXITCODE -ne 0) { throw "SHAP failed for $algorithm, seed $seed." }
    }
}
@'
import json
from pathlib import Path

import pandas as pd

folder = Path("runs/shap")
groups = ["TF-IDF", "descriptors", "protein_categories"]
rows = []
for algorithm in ("catboost", "lgbm"):
    seeds = (2025, 2026, 2027)
    values = pd.DataFrame([
        json.loads((folder / f"{algorithm}_{seed}_summary.json").read_text(encoding="utf-8"))["mean_absolute"]
        for seed in seeds
    ], index=seeds)[groups]
    values.loc["Mean"] = values.mean()
    values.loc["Sample SD"] = values.loc[list(seeds)].std(ddof=1)
    for seed, row in values.iterrows():
        rows.append({"Model": algorithm, "Seed or statistic": seed, **row.to_dict()})

pd.DataFrame(rows).to_csv(folder / "shap_summary.csv", index=False)
'@ | & .\.venv-ml\Scripts\python.exe -
```

`runs/shap/shap_summary.csv` contains the per-seed contributions, means and sample standard deviations for Supplementary Table S11. The `*_contributions.csv` files contain the contributions by record.

## Data files and licenses

Raw data are in `data/raw/`; sources and screening records are in `data/provenance/`. Predictions for internal testing, the common test set, EGFR and RP-PROTAC are in `results/training/`, `results/common/`, `results/egfr/` and `results/rp/`. Compound pairs, case records, PIKfyve results and feature contributions are in `results/complementarity/`, `results/cases/`, `results/pikfyve/` and `results/shap/`.

License file locations: DeepPROTACs code, `baselines/upstream/deep/LICENSE` (GPL-3.0); PROTAC-STAN code, `baselines/upstream/stan/LICENSE` (MIT); RP-PROTAC code, `baselines/upstream/rp/LICENSE` (PolyForm Noncommercial License 1.0.0); RP-PROTAC data, `data/raw/rp/author_repository/LICENSE` (CC BY-NC-SA 4.0). The PROTAC-8K molecular graphs and ligand files are from Jie Liu’s [PROTAC-8K](https://doi.org/10.5281/zenodo.14728925) subset and use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The full license text is in `licenses/PROTAC-8K-CC-BY-4.0.txt`.
