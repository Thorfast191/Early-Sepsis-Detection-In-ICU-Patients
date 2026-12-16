# Restructure Plan (`PLAN.md`)

## 1. Existing Preprocessing Code -> New `src/` Mapping

| Old file(s) | Kept / merged functions | New file |
|---|---|---|
| `data_preprocessing/s01_read_data.py`, `s02_drop_duplicates.py`, `novel_preprocessing/common.py` | Zip download/read (`read_zip`, `download_zip`), deduplication, `patient_table`, `selected_patients` (stratified `QUICK_MODE`), `load_grid` (sorted, all-vitals-missing rows flagged/nulled), `positions`, `restrict` | `src/data/load.py` |
| `novel_preprocessing/n01_labels.py` | `make_labels` (exclude 426 septic-on-arrival + `onset_hour <= 6`, drop rows `>= onset_hour`, build `label_{6,12,24,48}`), `balance_table` | `src/data/labels.py` |
| `novel_preprocessing/n08_data_fixes.py`, `n02_base_features.py`, `n03`–`n06`, `s04` (`add_icu_type`), `s13` (`AGE_BINS`) | Apply `fix_grid` (`Calcium < 2.0 -> iCalcium`, `SaO2 < 80 -> SvO2_suspect`) **once upfront**; stateless BASE (`s03` cols + causal `ffill` + one-hot `ICU_*`/`Age_*`, no `hospital` col); P1 obs-process (`_last`/`_hsince`/`_ever`/`_rate`); P3 patient baseline (`_dev`); P4 clinical scores (SOFA/qSOFA/SIRS/shock index); P5 causal 6/12/24h rolling stats | `src/data/features.py` |
| `ablation/a01_make_splits.py` | Patient-level stratified `make_splits` -> `splits.json`: Holdout (70/15/15), 5-fold CV, Cross-hospital (`A->B`, `B->A`), plus disjointness checks | `src/data/splits.py` |
| `novel_preprocessing/n07_fitted_transforms.py`, `n09_site_screening.py` | Pipeline runner producing Drive outputs (`features_base.parquet`, `features_full.parquet`, `splits.json`, `preprocessing_report.md`) + train-only fit/transform API: exponential-`tau` decay (`fit_decay`), randomized-tie P2 percentiles (`fit_p2`/`row_uniform`), domain-AUROC screening (`fit_site_screen`), median imputer, `StandardScaler`, `assert_train_only` | `src/data/preprocess.py` |
| `data_preprocessing/storage.py`, `a02_train_eval.py`, `a03_stats.py` | Atomic I/O + YAML config + checkpoint/seed helpers -> `src/utils.py`; official PhysioNet utility + patient-bootstrap metrics -> `src/evaluate.py` (later phases) | `src/utils.py`, `src/evaluate.py` |

## 2. Files and Folders to Delete (all backed up in tag `backup-before-restructure`)

- **Folders:** `data_preprocessing/`, `novel_preprocessing/`, `ablation/`, `ml_models/`, `dl_models/`, `cost/`, `error_analysis/`, `pipeline/`, `Assignment/`, `reports/`
- **Notebooks:** all 8 existing notebooks in `notebooks/` (replaced by `01_preprocessing.ipynb`..`05_ablation_results.ipynb`)
- **Tests:** all 8 existing scripts in `tests/` (replaced by clean `pytest` leakage tests in `tests/`)
- **Removed scope:** plotting-only steps (`s05`–`s11`), duplicate faculty/v1-vs-v2 pipelines, KNN/SVM/AdaBoost/Blending/MLP/LSTM/Transformer, SMOTE/ADASYN, LIME, OAC cost ablation, E1–E7 error analysis.

## 3. Bugs & Leakage Risks Found in Old Code

1. **Global fitting in `s04`, `s12`, `s13` (`data_preprocessing/`):** Median/mode imputation and `StandardScaler` fit on all patients; `hospital` label-encoded as a model feature. (Eliminated by moving all fitting to train-only per split.)
2. **Unlabeled test-hospital access on cross-hospital splits (`a02`, `n07`, `n09`):** `fit_p2_unlabeled` and `fit_site_screen(..., target_part)` read the test hospital's feature rows to build P2 percentile references and run A-vs-B domain screening.
3. **Conflicting splits & pipelines:** `a01` used 70/15/15 + median imputation on all rows; `m01` built a separate 68/12/20 `model_split.parquet` + mean imputation + 50k-row training cap.
4. **Row-position vs. clock-hour mismatch:** `n03` divides by `ICULOS` (unsafe if `ICULOS == 0` or starts `> 1`); `n04`/`n06` use `cumcount()` assuming contiguous hourly rows; `d01_sequences.gather()` indexes consecutive *kept* rows after `s03` drops all-vitals-missing rows, so DL windows can span `> seq_len` clock hours when hours were dropped.
5. **PhysioNet 2019 utility truncation (`a02` + `n01`):** Dropping rows `>= onset_hour` removes the `onset .. onset + 3h` late window used by the official utility formula, and `np.argmax(labels)` uses row index rather than `ICULOS`.
6. **Minor issues:** `n07.row_keys` uses `id * 1000 + hour` (collides if `ICULOS >= 1000`); `a02` scaled binary/one-hot columns (`ICU_*`, `Age_*`, `*_ever`) and used 90% specificity instead of 80%; v1 and v2 computed P1/P3/P4 twice.

## 4. Conflicts & Open Questions (Please Confirm Before Phase 1)

1. **Single parquet files vs. train-only fitting:** Because fitted transforms (time-decay `tau`, P2 percentiles, site screening, imputer, scaler) depend on the split's training patients, saving already-fitted values in one `features_full.parquet` would leak across splits/folds. **Proposal:** save *stateless causal* features (with data fixes applied, NaNs preserved) to `features_base.parquet` and `features_full.parquet`, and fit/apply stateful transforms per split on training patients inside `src/data/preprocess.py`. OK?
2. **P2 & site-invariance screening on Cross-Hospital (`A->B`, `B->A`):** Training only contains one hospital, so an A-vs-B domain classifier and target-hospital percentile reference cannot be fit on train alone. Prefer **(a)** unsupervised adaptation using unlabeled target-hospital features (no labels, matching old code), or **(b)** strict train-only (inductive source-hospital P2, skip site screening on cross-hospital)?
3. **Shared-support filter:** Old `n09` also dropped observation features whose A/B rate ratio was outside `[0.2, 5.0]` before domain-AUROC screening. Keep domain-AUROC `> 0.70` only, or include shared-support too?
4. **Inner validation split for 5-fold CV & Cross-hospital:** Carve a stratified 10% (or 15%) patient validation split from each fold/source-hospital's training patients (for early stopping + F1/80%-spec thresholds), as old `a01` did?
5. **PhysioNet 6 h utility:** Compute on pre-onset rows only (matching old `a02`), or retain rows up to `onset + 3h` purely for the 6 h utility calculation?

## 5. Resolved Implementation Defaults

1. **Stateless parquets + train-only split fitting:** `features_base.parquet` and `features_full.parquet` store stateless causal features (data fixes applied upfront, NaNs preserved); `SplitPreprocessor` fits exponential-`tau` decay, P2 percentiles, site screening, median imputation, and continuous scaling strictly on training patients per split.
2. **Strict train-only on cross-hospital (`A->B`, `B->A`):** `transductive_p2=false` and `unsupervised_target_screen=false` by default so zero test rows touch any `fit` step; both can be toggled in `configs/config.yaml`.
3. **Site screening:** Domain-AUROC `> 0.70` (per feature unit) on training patients when both hospitals are present.
4. **Inner validation splits:** Stratified 15% of training patients carved out for each 5-fold CV fold and cross-hospital direction (used for early stopping and validation thresholds).
5. **PhysioNet 6 h utility:** Official `compute_prediction_utility` / `normalized_utility` run on the pre-onset 6 h test rows (verified against the official reference value `3.388888888888889`).
