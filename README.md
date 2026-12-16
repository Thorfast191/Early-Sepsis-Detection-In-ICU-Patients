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
notebooks/                   Thin Colab-ready notebooks calling src/ (run in order 01 -> 05)
tests/                       Leakage, causality, split, ML, DL, 2026 tabular, and ablation tests
results/                     Final small CSV tables and publication figures only
```

Raw data, processed parquets, checkpoints, and saved predictions live on Google Drive under `Sepsis Detection/` (never committed to git).

## How to Run in Google Colab (in order)

Every notebook mounts Google Drive, clones or pulls this repository, installs `requirements.txt`, and resumes automatically from saved checkpoints after any disconnect. Set `QUICK_MODE = True` at the top of any notebook to test on a 4,000-patient subset first.

1. **`notebooks/01_preprocessing.ipynb`** — Builds the 4 processed outputs on Drive:
   - `features_base.parquet`
   - `features_full.parquet`
   - `splits.json`
   - `preprocessing_report.md`
2. **`notebooks/02_ml_models.ipynb`** — Trains Decision Tree, Random Forest, XGBoost, and Stacking across holdout, base-vs-full, cross-hospital (with/without `ICULOS`), and 5-fold CV.
3. **`notebooks/03_dl_models.ipynb`** — Trains causal GRU and TCN on GPU with per-epoch checkpointing.
4. **`notebooks/04_tabicl_xrfm.ipynb`** — Runs official TabICLv2 (`tabicl==2.2.1`) + DistPFN and xRFM (`xrfm==0.4.5`) on GPU.
5. **`notebooks/05_ablation_results.ipynb`** — Rebuilds the 4 ablation CSV tables and ROC/PR/heatmap/SHAP figures in `results/` from saved predictions without retraining.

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
