import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ablation import a01_make_splits, a02_train_eval
from data_preprocessing import config, storage, utils
from novel_preprocessing import n07_fitted_transforms as n07
from novel_preprocessing.n01_labels import label_col

FEATURE_SETS = ["BASE", "NOVEL"]
MODEL_KEY = ("MODEL", 42, 0)
META = ["patient_id", "hospital", "ICULOS", "role", "SepsisLabel", "onset_hour"]


def key_name(key):
    return "MODEL" if key[0] == "MODEL" else f"{key[0]}_{key[2]}"


def matrix_path(fs, key):
    return os.path.join(config.ML_DIR, f"{fs}_{key_name(key)}.parquet")


def sample_path(key, horizon):
    return os.path.join(config.ML_DIR, f"sample_{key_name(key)}_H{horizon}.parquet")


# ---- task 2: holdout split by patient ----

def make_model_split(labels):
    """80/20 train/test by patient, then 15% of the training patients for validation."""
    patients = a01_make_splits.patient_strata(labels)
    ids, strata = patients.index.to_numpy(), patients["stratum"]
    train, test = train_test_split(ids, test_size=config.MODEL_TEST_SIZE, stratify=strata,
                                   random_state=config.RANDOM_STATE)
    train, val = train_test_split(train, test_size=config.MODEL_VAL_SIZE, stratify=strata.loc[train],
                                  random_state=config.RANDOM_STATE)
    split = pd.concat([pd.DataFrame({"patient_id": train, "role": "train"}),
                       pd.DataFrame({"patient_id": val, "role": "val"}),
                       pd.DataFrame({"patient_id": test, "role": "test"})], ignore_index=True)
    assert split["patient_id"].is_unique, "a patient is in more than one role"
    return split


def roles_for(labels, key):
    if key[0] == "MODEL":
        split = utils.load(config.MODEL_SPLIT_PARQUET)
        roles = labels["patient_id"].map(split.set_index("patient_id")["role"]).to_numpy()
    else:
        roles = a02_train_eval.split_roles(labels, key)
    assert not pd.isna(roles).any(), "some rows have no role"
    for role in ["val", "test"]:
        overlap = set(labels.loc[roles == "train", "patient_id"]) & set(labels.loc[roles == role, "patient_id"])
        assert not overlap, f"{len(overlap)} patients are in both train and {role}"
    return roles


# ---- task 1: faculty preprocessing ----

def shape_row(step, X, note=""):
    values = X.to_numpy() if isinstance(X, pd.DataFrame) else X
    return {"step": step, "rows": values.shape[0], "columns": values.shape[1],
            "missing values": int(np.isnan(values.astype("float32")).sum()), "note": note}


def faculty_base(data, roles, key):
    """BASE with the faculty steps: duplicates, encoding, mean imputation, scaling."""
    labels, base = data["labels"], data["base"]
    ids = labels["patient_id"].to_numpy()
    train = roles == "train"
    steps = []
    raw_rows = len(utils.load(config.RAW_PARQUET, columns=["ICULOS"]))
    nodup_rows = len(utils.load(config.NODUP_PARQUET, columns=["ICULOS"]))
    steps.append({"step": "raw data (all patients)", "rows": raw_rows, "columns": 43, "missing values": None,
                  "note": ""})
    steps.append({"step": "drop duplicates (s02)", "rows": nodup_rows, "columns": 43, "missing values": None,
                  "note": f"{raw_rows - nodup_rows} duplicated rows removed"})
    dup_hours = int(labels.duplicated(["patient_id", "ICULOS"]).sum())
    assert dup_hours == 0
    steps.append(shape_row("rows used here: s03 row set, before onset, selected patients", base,
                           f"{dup_hours} duplicated patient-hours"))

    X = base.copy()
    # Gender is already 0/1; the label encoder is fitted on training patients only
    encoder = LabelEncoder().fit(X.loc[train, "Gender"].dropna())
    known = X["Gender"].isin(encoder.classes_)
    X.loc[known, "Gender"] = encoder.transform(X.loc[known, "Gender"])
    onehot = {"ICU type": [c for c in X if c.startswith("ICU_")], "age group": [c for c in X if c.startswith("Age_")]}
    for name, cols in onehot.items():
        assert (X[cols].sum(axis=1) == 1).all(), f"{name} one-hot columns do not sum to 1"
    steps.append(shape_row("encoding: one-hot ICU type (3) and age group (4), label-encoded Gender", X,
                           f"Gender classes {[int(c) for c in encoder.classes_]}"))

    values = X.to_numpy(dtype="float32", copy=True)
    means = n07.fit_means(values[train], ids[train], key)
    n07.apply_medians(values, means)
    steps.append(shape_row("mean imputation (fitted on training patients)", values))
    scaler = n07.fit_scaler(values[train], ids[train], key)
    n07.apply_scaler(values, scaler)
    steps.append(shape_row("StandardScaler (fitted on training patients)", values))
    return (values, list(X.columns)), pd.DataFrame(steps)


def build(key):
    data = a02_train_eval.load_data()
    labels = data["labels"]
    roles = roles_for(labels, key)
    base, steps = faculty_base(data, roles, key)
    novel = a02_train_eval.novel_matrix(data, roles, key, base, config.TRANSDUCTIVE_P2, {"impute": "mean"})
    steps = pd.concat([steps, pd.DataFrame([shape_row(
        "NOVEL: BASE + P1-P6, P6 decay then mean imputation, scaled", novel[0])])], ignore_index=True)
    meta = labels[["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour"]
                  + [label_col(h) for h in config.HORIZONS]].copy()
    meta["role"] = roles
    # metadata columns carry a prefix, because ICULOS is also a feature
    meta = meta.add_prefix("meta_")
    for fs, (X, cols) in zip(FEATURE_SETS, [base, novel]):
        frame = pd.DataFrame(X, columns=cols, index=labels.index)
        frame = pd.concat([meta, frame], axis=1)
        utils.save(frame, matrix_path(fs, key))
    save_samples(key, labels, roles)
    return steps


def sample_horizons():
    return sorted(set(config.MODEL_HORIZONS) | set(config.COST_HORIZONS))


def save_samples(key, labels, roles):
    """Stratified ML training sample (ML_TRAIN_ROWS_CAP rows of training patients) per horizon."""
    for h in sample_horizons():
        if utils.is_done(sample_path(key, h)):
            continue
        train_rows = np.nonzero(roles == "train")[0]
        y = labels[label_col(h)].to_numpy()[train_rows]
        n = min(config.ML_TRAIN_ROWS_CAP, len(train_rows))
        if n < len(train_rows):
            rows, _ = train_test_split(train_rows, train_size=n, stratify=y, random_state=config.RANDOM_STATE)
        else:
            rows = train_rows
        utils.save(pd.DataFrame({"row": np.sort(rows)}), sample_path(key, h))


def load_sets(fs, key, horizon):
    """Arrays for one feature set and split: training sample, all training rows, validation, test."""
    frame = utils.load(matrix_path(fs, key))
    features = [c for c in frame.columns if not c.startswith("meta_")]
    y = frame[f"meta_{label_col(horizon)}"].to_numpy()
    roles = frame["meta_role"].to_numpy()
    meta = frame[[f"meta_{c}" for c in META]]
    meta.columns = META
    X = frame[features].to_numpy(dtype="float32")
    sample = utils.load(sample_path(key, horizon))["row"].to_numpy()
    assert (roles[sample] == "train").all(), "the training sample contains non-training rows"
    sets = {"features": features}
    for name, rows in [("train", sample), ("train_all", np.nonzero(roles == "train")[0]),
                       ("val", np.nonzero(roles == "val")[0]), ("test", np.nonzero(roles == "test")[0])]:
        sets[f"X_{name}"] = X[rows]
        sets[f"y_{name}"] = y[rows]
        sets[f"meta_{name}"] = meta.iloc[rows].reset_index(drop=True)
        sets[f"rows_{name}"] = rows
    sets["groups_train"] = sets["meta_train"]["patient_id"].to_numpy()
    assert not set(sets["meta_test"]["patient_id"]) & set(sets["meta_train_all"]["patient_id"])
    return sets


def planned_files(keys=None):
    keys = [MODEL_KEY] + config.MODEL_CROSS_KEYS if keys is None else keys
    return {key: [matrix_path(fs, key) for fs in FEATURE_SETS] + [sample_path(key, h) for h in sample_horizons()]
            for key in keys}


def split_table(labels=None, force=False):
    """Task 2: make (or load) the 80/20 patient split and show it."""
    labels = utils.load(config.LABELS_PARQUET) if labels is None else labels
    if not utils.is_done(config.MODEL_SPLIT_PARQUET) or force:
        utils.save(make_model_split(labels), config.MODEL_SPLIT_PARQUET)
    split = utils.load(config.MODEL_SPLIT_PARQUET)
    counts = split.join(a01_make_splits.patient_strata(labels), on="patient_id").groupby("role").agg(
        patients=("patient_id", "size"), septic=("ever_septic", "sum"), hospital_A=("hospital", lambda h: (h == "A").sum()))
    print("task 2, holdout split by patient (80/20, then 15% of training patients for validation):")
    utils.show(counts)
    return counts


def run(force=False, keys=None):
    labels = utils.load(config.LABELS_PARQUET)
    files = planned_files(keys)
    storage.resume_summary("feature matrices (m01)", {os.path.basename(p): "done" if utils.is_done(p) else "pending"
                                                      for paths in files.values() for p in paths})
    split_table(labels, force)

    for key, paths in files.items():
        if all(utils.is_done(p) for p in paths) and not force:
            print("loaded checkpoint:", ", ".join(os.path.basename(p) for p in paths))
            continue
        if all(utils.is_done(matrix_path(fs, key)) for fs in FEATURE_SETS) and not force:
            # only a training sample for a new horizon is missing
            save_samples(key, labels, roles_for(labels, key))
            continue
        steps = build(key)
        if key == MODEL_KEY:
            utils.save_csv(steps, config.FACULTY_SHAPES_CSV, index=False)
    if not utils.is_done(config.FACULTY_SHAPES_CSV):
        # the matrices came from a checkpoint: rebuild only the task 1 table
        data = a02_train_eval.load_data()
        _, steps = faculty_base(data, roles_for(data["labels"], MODEL_KEY), MODEL_KEY)
        novel = utils.load(matrix_path("NOVEL", MODEL_KEY))
        n_features = sum(not c.startswith("meta_") for c in novel.columns)
        steps = pd.concat([steps, pd.DataFrame([{"step": "NOVEL: BASE + P1-P6, P6 decay then mean imputation, scaled",
                                                 "rows": len(novel), "columns": n_features, "missing values": 0,
                                                 "note": ""}])], ignore_index=True)
        utils.save_csv(steps, config.FACULTY_SHAPES_CSV, index=False)
        del data, novel
    print("\ntask 1, faculty preprocessing, shape after each step:")
    utils.show(pd.read_csv(config.FACULTY_SHAPES_CSV))
    sets = load_sets("BASE", MODEL_KEY, config.PRIMARY_HORIZON)
    for name in ["train", "train_all", "val", "test"]:
        y = sets[f"y_{name}"]
        print(f"{name}: {len(y)} rows, {int(y.sum())} positive ({y.mean() * 100:.2f}%), "
              f"{sets[f'meta_{name}']['patient_id'].nunique()} patients")


if __name__ == "__main__":
    run()
