# Early Sepsis Prediction in ICU Patients

CSE445 ML course project: early prediction of sepsis from hourly ICU data, using the
[PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) dataset contains 40,336 patients data from two hospitals, about 1.5M hourly rows.

This repo currently contains **Part 1: data preprocessing**, split into 13 steps
(`data_preprocessing/s01_*.py` to `s13_*.py`) and run from one notebook.

## For Group Mates

1. Clone the repo
   2\. Navigate to the `/data_preprocessing` directory and review all files and their comments. Each student who contributed to a file must add their full name and student ID in the comments.

## How to run it in colab??

1. Open `notebooks/01_data_preprocessing.ipynb` in Google Colab.
2. Run the setup cells. They mount Google Drive, clone (or `git pull`) this repo into
   `/content`, and install `requirements.txt`.
3. Run the step sections in order.

All data lives in Google Drive under `Sepsis Detection/` (see "Storage and resuming" below).

Every data step (1, 2, 3, 4, 12, 13) saves a parquet checkpoint. In a new session a finished
step loads its checkpoint instead of recomputing, but still shows its tables and plots.
Set `FORCE = True` at the top of the notebook to redo all data steps.

The first run downloads the dataset. PhysioNet's single-zip link currently returns 404, so the
code falls back to downloading the 40,336 `.psv` files in parallel from the PhysioNet file
listing and writes them straight into one zip in Drive (`raw/`). Later sessions read that zip
and never download again.

## Part 2 and 3: novel preprocessing and split ablation

`novel_preprocessing/` builds a leakage-free BASE feature set and novel features (observation process,
patient baseline, clinical scores, trajectories, time-decay imputation, hospital-relative encoding).
`ablation/` compares BASE and NOVEL under train/val/test, train/test, 5-fold CV and cross-hospital
splits, with XGBoost and logistic regression, for horizons of 6, 12, 24 and 48 hours.

1. Run notebook 01 at least up to step 2 (`sepsis_nodup.parquet`).
2. Run `notebooks/02_novel_preprocessing.ipynb` (features, a few minutes, CPU is enough).
3. Run `notebooks/03_split_ablation.ipynb` on a GPU runtime. Every trained model writes its own
   result file, so after a disconnect just run the cells again.

Results go to `results/` in Drive (`ablation_results.csv` in long format, statistics, summary table).
Set `QUICK_MODE = True` in the notebooks (or `SEPSIS_QUICK_MODE=1` locally) to run everything on a
sample of 4,000 patients with separate checkpoint folders. The checks in `tests/` (causality, leakage,
identical evaluation sets) run with `python -m tests.test_causality` and so on.

v2 (off by default, `RUN_V2 = True` in the notebooks or `SEPSIS_RUN_V2=1`): Calcium and SaO2 data
fixes and an exponential tau fit (notebook 02 step 8), a shared-support rule and label-free
site-invariance screening, leave-one-group-out arms and arms without ICULOS. v2 arms run on S1 seed 42
and both S4 directions.

## Part 4 and 5: model ablation (assignment)

`ml_models/` (notebook 04, sections numbered by the assignment tasks 1 to 8) trains Decision Tree,
Random Forest, KNN, SVM, AdaBoost, XGBoost, Stacking and Blending on BASE (faculty preprocessing: mean
imputation, scaling, encoding) and NOVEL features, default and tuned (RandomizedSearchCV with patient
folds), with SMOTE / ADASYN / BorderlineSMOTE, LIME explanations and patient-bootstrap CIs.
`dl_models/` (notebook 05) trains an MLP, GRU, LSTM, TCN and a small Transformer on causal 24-hour
windows, and compares every model on one table, plus a cross-hospital check of the best 2 ML and best 2
DL models. Both tracks use the same 80/20 patient split (`processed/model_split.parquet`) and the 24-hour
horizon (`SEPSIS_RUN_H48=1` adds 48 hours). Run notebook 04 before notebook 05.

## Part 6: one notebook for everything

`notebooks/00_full_ablation.ipynb` runs the whole project (faculty preprocessing, novel preprocessing,
the split ablation, the ML and DL ablations, the cost-function ablation with the Onset-Aware Cost in
`cost/`, the error analysis E1-E7 in `error_analysis/`, and the cross-hospital summary with the final
ranking). It works unchanged in VS Code on the Mac and in Colab. Each section has a `RUN_SECTION_X` flag
and resumes from its checkpoints.

## Storage and resuming

Everything is stored on Google Drive, under `<Drive root>/Sepsis Detection/`:

```
raw/                            dataset zip
preprocessed_data_01/           manifest.json (git commit, settings hash, row counts, time)
  faculty/                      s01-s13 parquet checkpoints
  novel/  (novel_quick/)        n00-n08 checkpoints, labels, splits, ML/DL feature matrices (ml/)
training/run_01/  (run_01_quick/)
  split_ablation/  track_a/  track_b/  cost_ablation/  error_analysis/
results/run_01/  (run_01_quick/)
  *.csv  figures/  error_analysis/
```

The Drive root is `/content/drive/MyDrive` in Colab and `~/Library/CloudStorage/GoogleDrive-*/My Drive`
on a Mac with the Google Drive app. If that is not found (or there are several), set it yourself:

```
export SEPSIS_DRIVE_ROOT="$HOME/Library/CloudStorage/GoogleDrive-you@gmail.com/My Drive"
```

(or `DRIVE_ROOT = "..."` in the first cell of notebook 00). Every file is written to `name.tmp` and then
renamed, so a half-written or half-synced file is never taken for a finished checkpoint. If a
preprocessing setting changes, `manifest.json` no longer matches and the run stops: bump
`PREPROCESS_VERSION` in `config.py` to build a new `preprocessed_data_XX/`. `RUN_ID` names the training
and results folders, `RESUME = False` redoes everything. Finished ML jobs have a `.done` marker, every
finished hyperparameter search is saved, and DL models checkpoint every epoch (model, optimizer,
scheduler, early stopping, RNG states) and continue from the last finished epoch.

Old local checkpoints (`./data`) can be copied into this layout once with
`python -m data_preprocessing.storage migrate` (only the raw zip and preprocessing checkpoints).

## Run it locally

```
pip install -r requirements.txt
export SEPSIS_DRIVE_ROOT=".../My Drive"     # only if auto-detection fails
caffeinate -i jupyter nbconvert --to notebook --execute notebooks/00_full_ablation.ipynb \
    --output-dir runs --ExecutePreprocessor.timeout=-1
```

`caffeinate -i` keeps the Mac awake while the command runs (keep it plugged in; closing the lid still
sleeps a MacBook unless an external display is attached). The checks in `tests/` run with
`python -m tests.test_causality` and so on. On a Mac, XGBoost is loaded before torch and torch uses one CPU
thread (`dl_models/__init__.py`), because the two OpenMP runtimes otherwise crash or hang.
