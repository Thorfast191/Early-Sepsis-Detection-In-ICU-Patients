# Early Sepsis Prediction in ICU Patients

CSE445 research project predicting sepsis up to **48 hours before clinical onset** using the [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) dataset (~40,336 ICU patients across hospitals A and B).

## Project Structure

```text
configs/config.yaml          Paths, seeds, horizons, and model hyperparameters
NOVEL_MODEL_DESIGN.md        RIGOR-Sepsis architecture, equations, and references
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
    tuned_baselines.py       Isolated xRFM leaf-fix + 48h calibrated GRU/TCN (tuned_baselines/)
    rigor_sepsis.py          9. RIGOR-Sepsis + RIGOR-A/B/C ablation ladder (novel_ablations/)
    novel_model.py           Backwards-compatible export pointing to RIGOR-Sepsis
  rubric/                    Isolated CSE445 rubric modules (Ensemble HPO, Bio_ClinicalBERT, Qwen3-4B)
  train.py                   Checkpointed/resumable training orchestrator + inventory summary
  evaluate.py                Metrics, 95% patient-bootstrap CIs, PhysioNet 6h utility, tables & figures
  utils.py                   Config loader, Drive path resolution, runtime autotune, atomic I/O
notebooks/
  run_pipeline.ipynb         Modular GPU-first Colab notebook (baselines, tuned baselines, RIGOR-Sepsis)
  run_course_rubric.ipynb    Isolated CSE445 rubric notebook (Blending/Stacking HPO, Bio_ClinicalBERT, Qwen3-4B)
tests/                       Leakage, causality, split, ML, DL, 2026 tabular, RIGOR-Sepsis, rubric, ablation tests
results/                     Final small CSV tables and publication figures only
```

Raw data, processed parquets, checkpoints, and saved predictions live on Google Drive under `Sepsis Detection/` (never committed to git).

## How to Run in Google Colab

1. **Main Research Pipeline (`notebooks/run_pipeline.ipynb`):** Mounts Google Drive, pulls this repo, installs `requirements.txt` (preserving Colab's CUDA PyTorch), auto-tunes `n_jobs` (`autotune_runtime_cfg`), inventories completed Drive checkpoints, and sequentially runs remaining GPU/2026/CPU baselines, isolated `tuned_baselines/`, `RIGOR-Sepsis` ablations (`novel_ablations/`), official `rigor_sepsis` jobs, and `table1`–`table4` + complete metric audits.
2. **Course Rubric Additions (`notebooks/run_course_rubric.ipynb`):** Isolated pipeline for Blending vs. Stacking HPO (`no_hpo`, `GridSearchCV`, `RandomizedSearchCV`), `emilyalsentzer/Bio_ClinicalBERT`, `Qwen/Qwen3-4B-Instruct-2507` (4-bit NF4), and confusion-matrix grid figures under `results/course_rubric/`.

## Running Tests & Notebook Hygiene Locally

```bash
pip install -r requirements.txt
nbstripout --install                 # auto-strip notebook outputs before committing
python -m unittest discover -s tests -v
```
