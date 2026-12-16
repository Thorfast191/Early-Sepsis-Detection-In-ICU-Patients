# Early Sepsis Prediction in ICU Patients

CSE445 research project predicting sepsis up to **48 hours before clinical onset** using the [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) dataset (~40,336 ICU patients across hospitals A and B).

## Project Structure

```text
configs/config.yaml          Paths, seeds, horizons, and model hyperparameters
src/
  data/
    load.py                  Download/read PhysioNet .psv zip, deduplicate, build hourly grid
    labels.py                6/12/24/48 h horizons, exclude septic-on-arrival, drop post-onset rows
    features.py              Stateless causal BASE + data-fixed novel features
    splits.py                Patient-level holdout (70/15/15), 5-fold CV, cross-hospital (A->B, B->A)
    preprocess.py            Unified pipeline + train-only SplitPreprocessor (decay, P2, site screen, scaler)
  models/
    ml_models.py             1. Decision Tree, 2. Random Forest, 3. XGBoost, 4. Stacking (OOF LR)
    dl_models.py             5. Causal GRU, 6. Causal TCN (class-weighted BCE + epoch resume)
    tabicl_model.py          7. TabICLv2 (tabicl==2.2.1) + DistPFN test-time posterior adjustment
    xrfm_model.py            8. xRFM (xrfm==0.4.5)
    novel_model.py           9. Placeholder (TODO — Phase 6)
  train.py                   Checkpointed/resumable training orchestrator
  evaluate.py                Metrics, 95% patient-bootstrap CIs, PhysioNet 6h utility, tables & figures
  utils.py                   Config loader, Drive path resolution, atomic I/O, seeding
notebooks/                   Single Colab-ready notebook (`run_pipeline.ipynb`) calling src/
tests/                       Leakage, causality, split, ML, DL, 2026 tabular, and ablation tests
results/                     Final small CSV tables and publication figures only
```

Raw data, processed parquets, checkpoints, and saved predictions live on Google Drive under `Sepsis Detection/` (never committed to git).

## How to Run in Google Colab

Open **`notebooks/run_pipeline.ipynb`** in Google Colab and run its cells top to bottom. It mounts Google Drive, clones or pulls this repository, installs `requirements.txt`, loads `configs/config.yaml`, and sequentially calls `src/data/preprocess.py`, `src/train.py`, and `src/evaluate.py`:

- **Preprocessing** (`FORCE_PREPROCESS = False` by default): builds `features_base.parquet`, `features_full.parquet`, `splits.json`, and `preprocessing_report.md` on Drive, or skips automatically if they already exist.
- **Training** (`src/train.py`): runs all 8 models (Decision Tree, Random Forest, XGBoost, Stacking, GRU, TCN, TabICLv2 + DistPFN, xRFM) across holdout, base-vs-full, cross-hospital (with/without `ICULOS`), and 5-fold CV, resuming automatically from saved Drive checkpoints.
- **Evaluation** (`src/evaluate.py`): rebuilds the 4 ablation CSV tables and ROC/PR/heatmap/SHAP figures in `results/`.

## Running Tests & Notebook Hygiene Locally

```bash
pip install -r requirements.txt
nbstripout --install                 # auto-strip notebook outputs before committing
python -m unittest discover -s tests -v
```

To point local runs at a synced Google Drive folder:

```bash
export SEPSIS_DRIVE_ROOT="$HOME/Library/CloudStorage/GoogleDrive-<you>@gmail.com/My Drive"
```
