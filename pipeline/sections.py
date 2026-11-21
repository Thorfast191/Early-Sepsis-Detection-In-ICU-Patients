"""The sections of notebooks/00_full_ablation.ipynb. Each one only calls the existing modules,
prints its elapsed time, and is safe to rerun: every step resumes from its checkpoints."""
import os
import shutil
import time

import pandas as pd

from data_preprocessing import config, storage, utils

FACULTY_FILES = [("s01 read data", "RAW_PARQUET"), ("s02 drop duplicates", "NODUP_PARQUET"),
                 ("s03 drop nulls", "DROPPED_PARQUET"), ("s04 impute nulls", "CLEAN_PARQUET"),
                 ("s12 scaling", "SCALED_PARQUET"), ("s13 encoding", "FINAL_PARQUET"),
                 ("s13 encoding (unscaled copy)", "FINAL_UNSCALED_PARQUET")]
NOVEL_FILES = ["LABELS_PARQUET", "BASE_FEATURES_PARQUET", "P1_PARQUET", "P3_PARQUET", "P4_PARQUET", "P5_PARQUET",
               "P1_V2_PARQUET", "P3_V2_PARQUET", "P4_V2_PARQUET", "SPLITS_PARQUET", "MODEL_SPLIT_PARQUET"]


def timed(title, fn, *args, **kwargs):
    print(f"\n=== {title} (started {time.strftime('%H:%M:%S')})", flush=True)
    start = time.time()
    out = fn(*args, **kwargs)
    minutes = (time.time() - start) / 60
    print(f"=== {title}: done in {minutes:.1f} min", flush=True)
    return out


def force():
    return not config.RESUME


# ---- 0. setup ----

def layout():
    rows = []
    for name, path in [("raw zip", config.RAW_DIR), ("preprocessed", config.PREPROCESSED_DIR),
                       ("  faculty s01-s13", config.PROCESSED_DIR), ("  novel n00-n09 + matrices", config.NOVEL_DIR),
                       ("training", config.TRAINING_DIR), ("  track_a", config.TRACK_A_DIR),
                       ("  track_b", config.TRACK_B_DIR), ("  cost_ablation", config.COST_DIR),
                       ("  error_analysis", config.ERROR_DIR), ("  split_ablation", config.SPLIT_ABLATION_DIR),
                       ("results", config.RESULTS_DIR), ("  figures", config.FIGURES_DIR),
                       ("  error_analysis", config.ERROR_RESULTS_DIR)]:
        rows.append({"what": name, "path": os.path.relpath(path, config.DRIVE_ROOT)})
    return pd.DataFrame(rows)


def environment():
    import psutil
    from ablation import a02_train_eval
    from dl_models import d01_sequences
    import torch
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(config.STORAGE_DIR)
    info = {"environment": "Colab" if config.IN_COLAB else "local", "LOCAL_RUN": config.LOCAL_RUN,
            "QUICK_MODE": config.QUICK_MODE, "RESUME": config.RESUME, "PREPROCESS_VERSION": config.PREPROCESS_VERSION,
            "RUN_ID": config.RUN_NAME, "Drive root": config.DRIVE_ROOT, "storage": config.STORAGE_DIR,
            "DL device": str(d01_sequences.device()), "XGBoost device": a02_train_eval.xgb_device(),
            "torch": torch.__version__, "CPU cores": os.cpu_count(),
            "RAM free / total (GB)": f"{vm.available / 1e9:.1f} / {vm.total / 1e9:.1f}",
            "disk free at storage (GB)": f"{disk.free / 1e9:.1f}",
            "ML fit time limit (min)": config.ML_FIT_TIMEOUT_MIN, "ML_SVM_ROWS_CAP": config.ML_SVM_ROWS_CAP,
            "ML_TRAIN_ROWS_CAP": config.ML_TRAIN_ROWS_CAP}
    return pd.Series(info).to_frame("value")


def preprocessing_status():
    statuses = {}
    for step, name in FACULTY_FILES:
        statuses[step] = "done" if utils.is_done(getattr(config, name)) else "pending"
    for name in NOVEL_FILES:
        statuses[os.path.basename(getattr(config, name))] = "done" if utils.is_done(getattr(config, name)) else "pending"
    return statuses


def resume_summary():
    """Done / partial / pending for every stage (checks the manifest of the preprocessed data first)."""
    from cost import c01_ablation
    from dl_models import d04_ablation
    from ml_models import m01_data, m02_default, m03_tuned, m04_resampling
    storage.resume_summary("preprocessing checkpoints", preprocessing_status())
    files = m01_data.planned_files()
    storage.resume_summary("feature matrices", {os.path.basename(p): "done" if utils.is_done(p) else "pending"
                                                for paths in files.values() for p in paths})
    jobs = [f for f in os.listdir(config.JOBS_DIR) if f.endswith(".csv") and not f.endswith("_importance.csv")]
    print(f"[resume] ablation 1 (split ablation): {len(jobs)} jobs done")
    names = m02_default.planned_jobs() + m03_tuned.planned_jobs() + m04_resampling.planned_jobs()
    storage.resume_summary("Track A (all ML jobs)", {n: m02_default.job_status(n) for n in names})
    storage.resume_summary("Track B (DL jobs)", {n: d04_ablation.job_status(n) for n in d04_ablation.planned_jobs()})
    storage.resume_summary("cost ablation", {n: c01_ablation.status(n) for n in c01_ablation.planned_jobs()})
    steps = ["E1_lead_time", "E2_false_alarms", "E3_subgroups", "E4_calibration", "E5_disagreement",
             "E6_observation_intensity", "E7_lime_missed_vs_caught"]
    storage.resume_summary("error analysis", {s: "done" if os.path.exists(os.path.join(
        config.ERROR_RESULTS_DIR, s + ".csv")) else "pending" for s in steps})


def section_0():
    utils.show(environment())
    print("\nfolder layout (relative to the Drive root):")
    utils.show(layout())
    print()
    resume_summary()


# ---- 1. faculty preprocessing ----

def faculty_shapes():
    """Task 1: rows and columns after each faculty step (from the manifest)."""
    manifest = storage.read_manifest()
    rows = []
    for step, name in FACULTY_FILES:
        entry = manifest["files"].get(storage.relative(getattr(config, name)), {})
        rows.append({"step": step, "file": os.path.basename(getattr(config, name)), "rows": entry.get("rows"),
                     "columns": entry.get("columns")})
    return pd.DataFrame(rows)


def section_1():
    from data_preprocessing import (s01_read_data, s02_drop_duplicates, s03_drop_nulls, s04_impute_nulls,
                                    s05_scatter, s06_kde, s07_histogram, s08_boxplot, s09_outliers_iqr,
                                    s10_swarm_strip, s11_violin, s12_scaling, s13_encoding)
    from ml_models import m01_data
    from novel_preprocessing import n01_labels
    steps = [s01_read_data, s02_drop_duplicates, s03_drop_nulls, s04_impute_nulls, s05_scatter, s06_kde,
             s07_histogram, s08_boxplot, s09_outliers_iqr, s10_swarm_strip, s11_violin, s12_scaling, s13_encoding]
    storage.resume_summary("faculty preprocessing", {s: preprocessing_status()[s] for s, _ in FACULTY_FILES})
    for module in steps:
        timed(module.__name__.split(".")[-1], module.run, force=force())
    print("\ntask 1, faculty preprocessing: shape after each saved step")
    utils.show(faculty_shapes())
    labels = timed("n01 labels (needed for the patient split)", n01_labels.run, force=force())
    return timed("task 2, patient split", m01_data.split_table, labels, force())


# ---- 2. novel preprocessing ----

def section_2():
    from ablation import a01_make_splits
    from ml_models import m01_data
    from novel_preprocessing import (n00_observation_eda, n01_labels, n02_base_features, n03_observation_process,
                                     n04_patient_baseline, n05_clinical_scores, n06_trajectory, n07_fitted_transforms,
                                     n08_data_fixes)
    for module in [n00_observation_eda, n01_labels, n02_base_features, n03_observation_process, n04_patient_baseline,
                   n05_clinical_scores, n06_trajectory]:
        timed(module.__name__.split(".")[-1], module.run, force=force())
    timed("a01 splits (needed by n07)", a01_make_splits.run, force=force())
    timed("n07_fitted_transforms", n07_fitted_transforms.run, force=force())
    timed("n08_data_fixes", n08_data_fixes.run, force=force())
    return timed("m01 feature matrices (BASE faculty-style, NOVEL)", m01_data.run, force=force())


# ---- 3. ablation 1: preprocessing x split strategy x horizon ----

def section_3():
    from ablation import a01_make_splits, a02_train_eval, a03_stats, a04_plots
    timed("a01 splits", a01_make_splits.run, force=force())
    timed("a02 train and evaluate", a02_train_eval.run, force=force())
    out = timed("a03 statistics", a03_stats.run, force=force())
    timed("a04 plots", a04_plots.run)
    return out


# ---- 4. ablation 2: ML models ----

def section_4():
    from ml_models import m02_default, m03_tuned, m04_resampling, m05_evaluate, m06_lime
    timed("m02 default models", m02_default.run, force=force())
    timed("m03 tuned models", m03_tuned.run, force=force())
    timed("m04 resampling", m04_resampling.run, force=force())
    results = timed("m05 evaluation", m05_evaluate.run)
    timed("m06 LIME", m06_lime.run)
    return results


# ---- 5. ablation 3: DL models ----

def section_5():
    from dl_models import d04_ablation
    return timed("d04 DL ablation", d04_ablation.run)


# ---- 6. ablation 4: cost functions ----

def section_6():
    from cost import c01_ablation
    return timed("c01 cost-function ablation", c01_ablation.run)


# ---- 7. ablation 5: error analysis ----

def section_7():
    from error_analysis import e01_error_analysis
    return timed("e01 error analysis", e01_error_analysis.run)


# ---- 8. cross-hospital and final ranking ----

def section_8():
    from dl_models import d05_compare
    return timed("d05 cross-hospital runs and final ranking", d05_compare.run)
