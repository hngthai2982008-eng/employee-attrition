# Employee attrition · a synthetic ranking experiment

[![Synthetic fixture checks](https://github.com/hngthai2982008-eng/employee-attrition/actions/workflows/fixtures.yml/badge.svg)](https://github.com/hngthai2982008-eng/employee-attrition/actions/workflows/fixtures.yml)

**Can a better ranking recover most positive labels when only 10% of rows can be reviewed?** On a reserved sample, logistic regression found 54 of 179 positives. The review budget still missed 125 positives.

[Read the executed notebook](notebooks/employee_attrition.ipynb) · [See the case study](docs/case-study.md) · [Check data provenance](docs/data.md)

![Original CC0 synthetic data. At 10% capacity logistic regression captured 209 of 716 positive labels in out-of-fold predictions.](docs/figures/original-errors.png)

## Original · CC0 synthetic results

| Original · model | Mean fold ROC AUC | Fold SD | Pooled out-of-fold Brier |
| --- | ---: | ---: | ---: |
| Prior | 0.5000 | 0.0000 | 0.1470 |
| Logistic regression | 0.7660 | 0.0254 | 0.1254 |
| Histogram boosted trees | 0.7570 | 0.0232 | 0.1278 |
| Logistic without age, gender or marital status | 0.7678 | 0.0240 | 0.1249 |
| Trees without age, gender or marital status | 0.7569 | 0.0212 | 0.1283 |

The paired difference for trees minus logistic was −0.0090 with an approximate 95% interval of [−0.0213, +0.0033]. This experiment did not show an advantage for trees, so the simpler logistic model is the preferred benchmark. The selected full model achieved **0.7781 ROC AUC** on the final 1,000 rows. At 10% capacity, precision was **54.0%** and recall was **30.2%**.

All saved results come from [uditjain13's Employee Attrition & HR Analytics 2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026), a CC0 NumPy simulation. No real employees appear in the data. The separate [Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) inspired the evaluation format. The owner has not joined. There is no competition score or rank.

## Reproduce locally

Use CPython 3.12 and uv. The following commands run from a fresh project root in PowerShell. Use `.venv/bin/python` on Linux or macOS. Keep native numerical libraries on one thread.

```powershell
uv venv --python 3.12 .venv
uv pip sync --python .venv/Scripts/python.exe --only-binary :all: requirements.txt
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.venv/Scripts/python.exe -I -m pytest -q -m "not original"
```

That first test run needs only small synthetic software fixtures. For the full run, place the [pinned CC0 archive](docs/data.md) at `data/raw/original-cc0/archive.zip` without unzipping it. The original archive is the only external input required. No Kaggle credentials or competition files are needed.

```powershell
.venv/Scripts/python.exe -I -m pytest -q
.venv/Scripts/python.exe -I scripts/replay.py --write
```

The replay test starts two fresh isolated kernels from the same environment, clears saved outputs, executes every cell and compares hashes of the input fingerprints, split and full-precision result tables. A mismatch fails the command. The three figures refresh under `docs/figures/`. The `--write` flag also saves the executed original notebook after both runs agree. Numerical library and platform differences may affect the last decimals across machines.

## Kaggle edition · original CC0 only

[The generator](scripts/kaggle.py) embeds the shared Python modules in expandable cells and reuses the main notebook's analysis. After the local replay above, build the executed edition and check it against the source.

```powershell
.venv/Scripts/python.exe -I scripts/kaggle.py --execute data/raw/original-cc0
.venv/Scripts/python.exe -I scripts/kaggle.py --check
```

The build writes `employee_attrition_original.ipynb` and `kernel-metadata.json` under `dist/kaggle/`. Running the generator without arguments creates the same files with cleared notebook outputs and needs no data. The metadata uses `YOUR_USERNAME` as a placeholder and requests a private CPU notebook with internet off.

Attach [Employee Attrition & HR Analytics 2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) and run all cells. The notebook finds the extracted CSV anywhere under `/kaggle/input`, checks its SHA-256 and writes only to the working directory. No package installation is needed. It was tested locally with simulated mounts and **not executed on Kaggle itself**.

One local run on the 5,000-row CSV took 19.1 seconds with the pinned libraries, including kernel startup and shutdown.

## How the experiment works

1. The [local loader](src/attrition/data.py) checks both original SHA-256 fingerprints. The [shared schema](src/attrition/schema.py) validates the binary label and excludes IDs and unreviewed columns. The optional private competition path has [separate requirements](docs/data.md).
2. [Audit and split](src/attrition/audit.py) link repeated IDs and similar profiles. The original has no linked rows. Seed 202612 reserves 20% by stratification and assigns five development folds.
3. [Fixed pipelines](src/attrition/models.py) fit preprocessing inside each training fold, compare identical assignments and refit only the selected model on development rows. There is no hyperparameter search.
4. [Diagnostics](src/attrition/metrics.py) and [figures](src/attrition/figures.py) summarize calibration, errors, subgroup behavior and the sensitivity comparison. No row-level predictions are exported.

**Reading the [original CC0 driver chart](docs/figures/original-drivers.png).** On the left, each validation fold contributes one AUC drop, averaged over three shuffles of the feature. The dot shows the mean of those five fold averages. The bar extends one sample standard deviation on either side of that mean. On the right, each dot shows the mean logistic coefficient, and the bar spans its minimum and maximum across the five training fits.

## Scope and checks

The tests include deliberate group leakage, validation-only sentinel values, ID and outcome exclusions, exact fold replay, malformed submission files and modified original files. The [read-only workflow](.github/workflows/fixtures.yml) runs the fixture tests on Ubuntu after every push. The full data checks and notebook replay run locally. The real competition schema, scale and Kaggle execution remain unverified.

The feature timestamps are unknown. A random split cannot measure future performance. These synthetic associations cannot establish causality or fairness. **This model must never decide anything about an individual.**

AI assistance contributed to the implementation, test design, analysis, figures and writing. Data credits and use restrictions are in [the data notes](docs/data.md).
