#Md Arafat Islam 2111293642
import glob
import os
import sys

if sys.platform == "darwin":
    # XGBoost must be loaded before torch on a Mac (two OpenMP runtimes; see dl_models/__init__.py)
    import xgboost  # noqa: F401

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_COLAB = "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content")

# ---- storage: everything lives on Google Drive (Colab, or the Drive app on the Mac) ----
# set SEPSIS_QUICK_MODE=1 before importing config for a quick run
QUICK_MODE = os.environ.get("SEPSIS_QUICK_MODE", "0") == "1"
# bump PREPROCESS_VERSION whenever a preprocessing setting changes: a new folder is built
PREPROCESS_VERSION = "01"
RUN_ID = "run_01"
# RESUME = True: every stage skips the work that already has a finished checkpoint
RESUME = os.environ.get("SEPSIS_RESUME", "1") == "1"
# LOCAL_RUN: the Mac (long time limit); off in Colab
LOCAL_RUN = os.environ.get("SEPSIS_LOCAL_RUN", "0" if IN_COLAB else "1") == "1"
STORAGE_NAME = "Sepsis Detection"
DRIVE_ENV = "SEPSIS_DRIVE_ROOT"


def find_drive_root():
    """The Google Drive folder: SEPSIS_DRIVE_ROOT if set, Colab's MyDrive, or the Mac Drive app."""
    if os.environ.get(DRIVE_ENV):
        root = os.environ[DRIVE_ENV]
        if not os.path.isdir(root):
            raise SystemExit(f"{DRIVE_ENV} is set to {root!r}, but that folder does not exist.")
        return root
    if IN_COLAB:
        root = "/content/drive/MyDrive"
        if not os.path.isdir(root):
            raise SystemExit("Google Drive is not mounted. Run first:\n"
                             "    from google.colab import drive\n    drive.mount('/content/drive')")
        return root
    found = sorted(glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/My Drive")))
    if len(found) == 1:
        return found[0]
    what = "no Google Drive folder" if not found else f"{len(found)} Google Drive folders: {found}"
    raise SystemExit(
        f"Found {what} under ~/Library/CloudStorage/GoogleDrive-*/My Drive.\n"
        f"Set {DRIVE_ENV} to the folder that should hold '{STORAGE_NAME}/', for example:\n"
        f"    export {DRIVE_ENV}=\"$HOME/Library/CloudStorage/GoogleDrive-you@gmail.com/My Drive\"\n"
        f"or in a notebook, before importing config:\n"
        f"    os.environ['{DRIVE_ENV}'] = '/path/to/My Drive'")


DRIVE_ROOT = find_drive_root()
STORAGE_DIR = os.path.join(DRIVE_ROOT, STORAGE_NAME)
RAW_DIR = os.path.join(STORAGE_DIR, "raw")
PREPROCESSED_DIR = os.path.join(STORAGE_DIR, f"preprocessed_data_{PREPROCESS_VERSION}")
MANIFEST_JSON = os.path.join(PREPROCESSED_DIR, "manifest.json")
# s01-s13 (the faculty pipeline, always on all patients)
PROCESSED_DIR = os.path.join(PREPROCESSED_DIR, "faculty")
# quick-mode runs get their own run folders, so they never mix with the full run
RUN_NAME = RUN_ID + ("_quick" if QUICK_MODE else "")
TRAINING_DIR = os.path.join(STORAGE_DIR, "training", RUN_NAME)
RESULTS_DIR = os.path.join(STORAGE_DIR, "results", RUN_NAME)
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
TRACK_A_DIR = os.path.join(TRAINING_DIR, "track_a")
TRACK_B_DIR = os.path.join(TRAINING_DIR, "track_b")
COST_DIR = os.path.join(TRAINING_DIR, "cost_ablation")
ERROR_DIR = os.path.join(TRAINING_DIR, "error_analysis")
SPLIT_ABLATION_DIR = os.path.join(TRAINING_DIR, "split_ablation")
ERROR_RESULTS_DIR = os.path.join(RESULTS_DIR, "error_analysis")

for folder in [RAW_DIR, PROCESSED_DIR, FIGURES_DIR, TRACK_A_DIR, TRACK_B_DIR, COST_DIR, ERROR_DIR,
               SPLIT_ABLATION_DIR, ERROR_RESULTS_DIR]:
    os.makedirs(folder, exist_ok=True)

# temp folder for the wget fallback download (local disk, not Drive)
if IN_COLAB:
    TMP_RAW_DIR = "/content/tmp_raw"
else:
    TMP_RAW_DIR = os.path.join(REPO_DIR, "data", "tmp_raw")

ZIP_URL = (
    "https://physionet.org/static/published-projects/challenge-2019/"
    "early-prediction-of-sepsis-from-clinical-data-the-physionet-computing-in-cardiology-challenge-2019-1.0.0.zip"
)
FALLBACK_URL = "https://physionet.org/files/challenge-2019/1.0.0/training/"

RAW_ZIP = os.path.join(RAW_DIR, "challenge-2019-training.zip")

RAW_PARQUET = os.path.join(PROCESSED_DIR, "sepsis_raw.parquet")
NODUP_PARQUET = os.path.join(PROCESSED_DIR, "sepsis_nodup.parquet")
DROPPED_PARQUET = os.path.join(PROCESSED_DIR, "sepsis_dropped.parquet")
CLEAN_PARQUET = os.path.join(PROCESSED_DIR, "sepsis_clean.parquet")
SCALED_PARQUET = os.path.join(PROCESSED_DIR, "sepsis_scaled.parquet")
FINAL_PARQUET = os.path.join(PROCESSED_DIR, "sepsis_final.parquet")
FINAL_UNSCALED_PARQUET = os.path.join(PROCESSED_DIR, "sepsis_final_unscaled.parquet")

MISSING_THRESHOLD = 0.90
RANDOM_STATE = 42
PLOT_SAMPLE_PER_CLASS = 5000
SWARM_SAMPLE_PER_CLASS = 250

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]

# ---- novel preprocessing pipeline and split ablation ----
# The settings below are only used by novel_preprocessing/ and ablation/.

# 8 vitals + 26 labs = the 34 physiological variables
VITALS_ALL = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos",
        "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
        "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb",
        "PTT", "WBC", "Fibrinogen", "Platelets"]
MEASURED = VITALS_ALL + LABS

HORIZONS = [6, 12, 24, 48]
K_FOLDS = 5
SPLIT_SEEDS = [42, 43, 44]
QUICK_N_PATIENTS = 4000
TRANSDUCTIVE_P2 = True

NOVEL_DIR = os.path.join(PREPROCESSED_DIR, "novel_quick" if QUICK_MODE else "novel")
NOVEL_FIG_PREFIX = ""
PREDS_DIR = os.path.join(SPLIT_ABLATION_DIR, "preds")
JOBS_DIR = os.path.join(SPLIT_ABLATION_DIR, "jobs")

for folder in [NOVEL_DIR, PREDS_DIR, JOBS_DIR]:
    os.makedirs(folder, exist_ok=True)

LABELS_PARQUET = os.path.join(NOVEL_DIR, "novel_labels.parquet")
BASE_FEATURES_PARQUET = os.path.join(NOVEL_DIR, "novel_base_features.parquet")
P1_PARQUET = os.path.join(NOVEL_DIR, "novel_p1_observation.parquet")
P3_PARQUET = os.path.join(NOVEL_DIR, "novel_p3_baseline.parquet")
P4_PARQUET = os.path.join(NOVEL_DIR, "novel_p4_scores.parquet")
P5_PARQUET = os.path.join(NOVEL_DIR, "novel_p5_trajectory.parquet")
SPLITS_PARQUET = os.path.join(NOVEL_DIR, "splits.parquet")

EDA_RATES_CSV = os.path.join(RESULTS_DIR, "n00_observation_rates.csv")
EDA_GAPS_CSV = os.path.join(RESULTS_DIR, "n00_measurement_gaps.csv")
EDA_KS_CSV = os.path.join(RESULTS_DIR, "n00_ks_vitals.csv")
TAU_CSV = os.path.join(RESULTS_DIR, "n07_tau_values.csv")
RESULTS_CSV = os.path.join(RESULTS_DIR, "ablation_results.csv")
IMPORTANCE_CSV = os.path.join(RESULTS_DIR, "xgb_importance_novel.csv")
STATS_CI_CSV = os.path.join(RESULTS_DIR, "stats_bootstrap_ci.csv")
STATS_PAIRED_CSV = os.path.join(RESULTS_DIR, "stats_paired_novel_vs_base.csv")
STATS_GAP_CSV = os.path.join(RESULTS_DIR, "stats_generalisation_gap.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "summary_table.csv")

XGB_PARAMS = {"tree_method": "hist", "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8,
              "colsample_bytree": 0.8, "objective": "binary:logistic", "eval_metric": "aucpr"}
XGB_MAX_ROUNDS = 2000
XGB_EARLY_STOP = 100
XGB_FIXED_ROUNDS = 500
N_BOOTSTRAP = 1000
P2_REFERENCE_ROWS = 200_000

# ---- v2: data fixes, site-invariance screening, feature-group ablation ----
# off by default, so the v1 run is unchanged; set SEPSIS_RUN_V2=1 (or config.RUN_V2 = True
# before calling a02) to train the v2 arms as well
RUN_V2 = os.environ.get("SEPSIS_RUN_V2", "0") == "1"
# v2 arms are trained on these splits only (S1 seed 42 for internal, both S4 directions)
V2_SPLITS = [("S1", 42, 0), ("S4", 42, 0), ("S4", 42, 1)]
# values below the cut-off become a separate variable: ionized calcium (mmol/L, hospital B)
# and suspected venous saturation (hospital A)
VARIABLE_SPLITS = {"Calcium": ("iCalcium", 2.0), "SaO2": ("SvO2_suspect", 80.0)}
MEASURED_V2 = MEASURED + [new for new, _ in VARIABLE_SPLITS.values()]
LABS_V2 = LABS + [new for new, _ in VARIABLE_SPLITS.values()]
# shared support: observation-process features only if the A/B measurement-rate ratio is inside
SHARED_SUPPORT_RATIO = (0.2, 5.0)
# site-invariance screening: drop a feature unit whose hospital-classifier AUROC is above this
SCREEN_MAX_DOMAIN_AUROC = 0.70
SCREEN_SAMPLE_ROWS = 60_000

P1_V2_PARQUET = os.path.join(NOVEL_DIR, "novel_p1_observation_v2.parquet")
P3_V2_PARQUET = os.path.join(NOVEL_DIR, "novel_p3_baseline_v2.parquet")
P4_V2_PARQUET = os.path.join(NOVEL_DIR, "novel_p4_scores_v2.parquet")
SCREEN_CSV = os.path.join(RESULTS_DIR, "v2_screening_domain_auroc.csv")
TAU_V2_CSV = os.path.join(RESULTS_DIR, "v2_tau_values.csv")

# ---- model ablation for the course assignment (ml_models/ and dl_models/) ----
PRIMARY_HORIZON = 24
# set SEPSIS_RUN_H48=1 to also run the 48-hour horizon
RUN_H48 = os.environ.get("SEPSIS_RUN_H48", "0") == "1"
MODEL_HORIZONS = [PRIMARY_HORIZON] + ([48] if RUN_H48 else [])
MODEL_TEST_SIZE = 0.20
MODEL_VAL_SIZE = 0.15
# quick mode uses smaller samples so the whole track runs on a laptop
ML_TRAIN_ROWS_CAP = 10_000 if QUICK_MODE else 50_000
ML_SEARCH_ROWS_SVM_KNN = 5_000 if QUICK_MODE else 15_000
# the standalone SVM trains on a smaller stratified part of the training sample (its fit time
# grows faster than linearly); every other model, including the SVM inside the ensembles, keeps
# the full sample
ML_SVM_ROWS_CAP = 20_000
# a fit that runs longer than this is stopped and recorded as "timeout"
ML_FIT_TIMEOUT_MIN = 240 if LOCAL_RUN else 45
N_JOBS = -1
ML_SEARCH_ITER = 20
ML_SEARCH_FOLDS = 3
BLEND_HOLDOUT = 0.20
LIME_AGGREGATE_ROWS = 200
SEQ_LEN = 24
DL_SEQ_LENS = [12, 24, 48]
DL_MAX_EPOCHS = 30
DL_PATIENCE = 5
DL_BATCH = 1024
DL_TUNE_TRIALS = 10
# cross-hospital check for the best 2 ML and best 2 DL models (the S4 splits)
MODEL_CROSS_KEYS = [("S4", 42, 0), ("S4", 42, 1)]

MODEL_SPLIT_PARQUET = os.path.join(NOVEL_DIR, "model_split.parquet")
ML_DIR = os.path.join(NOVEL_DIR, "ml")
ML_RESULTS_DIR = TRACK_A_DIR
DL_RESULTS_DIR = TRACK_B_DIR
DL_CKPT_DIR = os.path.join(TRACK_B_DIR, "checkpoints")
ML_MODEL_FIG_PREFIX = "ml/"
DL_MODEL_FIG_PREFIX = "dl/"
for folder in [ML_DIR, DL_CKPT_DIR, os.path.join(ML_RESULTS_DIR, "jobs"), os.path.join(DL_RESULTS_DIR, "jobs"),
               os.path.join(FIGURES_DIR, ML_MODEL_FIG_PREFIX), os.path.join(FIGURES_DIR, DL_MODEL_FIG_PREFIX)]:
    os.makedirs(folder, exist_ok=True)
ML_RESULTS_CSV = os.path.join(RESULTS_DIR, "ml_results.csv")
ML_BEST_PARAMS_JSON = os.path.join(RESULTS_DIR, "ml_best_params.json")
DL_RESULTS_CSV = os.path.join(RESULTS_DIR, "dl_results.csv")
DL_BEST_PARAMS_JSON = os.path.join(RESULTS_DIR, "dl_best_params.json")
MODEL_COMPARE_CSV = os.path.join(RESULTS_DIR, "model_comparison.csv")
FACULTY_SHAPES_CSV = os.path.join(RESULTS_DIR, "faculty_preprocessing_shapes.csv")

# ---- cost-function ablation: Onset-Aware Cost (cost/) ----
COST_HORIZONS = [24, 48]
OAC_BETA = 1.0      # (a) positive rows get weight 1 + beta * d / H
OAC_MARGIN = 6      # (b) rows with H < d <= H + M get a soft target
OAC_TAU = 3.0       # (b) soft target exp(-(d - H) / tau)
FOCAL_GAMMA = 2.0
# the best recurrent model of the quick Track B run (by validation AUPRC, BASE and NOVEL)
COST_DL_MODEL = "GRU"
COST_RESULTS_CSV = os.path.join(RESULTS_DIR, "cost_results.csv")

# ---- error analysis (error_analysis/) ----
ERROR_N_MODELS = 2
LEAD_BINS = [(0, 6), (6, 12), (12, 24), (24, 48)]
LOS_BINS = [0, 24, 48, 96, 168, float("inf")]
ECE_BINS = 10
ERROR_BOOTSTRAP = 200 if QUICK_MODE else N_BOOTSTRAP
E7_ROWS_PER_GROUP = 20 if QUICK_MODE else 100

# settings that change the preprocessed data; their hash is kept in the manifest, and a
# mismatch stops the run instead of silently reusing stale checkpoints
FACULTY_KEYS = ["MISSING_THRESHOLD", "RANDOM_STATE", "VITALS"]
NOVEL_KEYS = ["QUICK_MODE", "QUICK_N_PATIENTS", "VITALS_ALL", "LABS", "HORIZONS", "K_FOLDS", "SPLIT_SEEDS",
              "TRANSDUCTIVE_P2", "P2_REFERENCE_ROWS", "VARIABLE_SPLITS", "SHARED_SUPPORT_RATIO",
              "SCREEN_MAX_DOMAIN_AUROC", "SCREEN_SAMPLE_ROWS", "MODEL_TEST_SIZE", "MODEL_VAL_SIZE",
              "ML_TRAIN_ROWS_CAP", "MODEL_CROSS_KEYS"]
