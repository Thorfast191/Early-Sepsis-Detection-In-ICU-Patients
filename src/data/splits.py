"""Patient-level train/val/test splits: holdout (70/15/15), 5-fold CV, cross-hospital."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.utils import load_json, save_json


def patient_summary(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per patient with hospital, ever_septic, and combined stratum."""
    pts = labels.groupby("patient_id").agg(
        hospital=("hospital", "first"),
        ever_septic=("ever_septic", "max"),
    )
    pts["stratum"] = pts["ever_septic"].astype(str) + "_" + pts["hospital"].astype(str)
    return pts


def _stratified_split(ids: np.ndarray, strata: pd.Series, test_size: float, seed: int):
    # Fall back to unstratified if a tiny synthetic stratum has < 2 patients
    strat_arg = strata if strata.value_counts().min() >= 2 else None
    return train_test_split(ids, test_size=test_size, stratify=strat_arg, random_state=seed)


def make_splits(labels: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build all three patient-level splits with a fixed seed and verify no leakage."""
    seed = int(cfg["project"]["seed"])
    val_size = float(cfg["splits"]["holdout_val_size"])
    test_size = float(cfg["splits"]["holdout_test_size"])
    n_folds = int(cfg["splits"]["n_folds"])
    inner_val = float(cfg["splits"]["inner_val_size"])

    pts = patient_summary(labels)
    ids = np.array(sorted(pts.index))
    pts = pts.loc[ids]
    strata = pts["stratum"]

    # 1. Holdout: 70/15/15 stratified by sepsis status + hospital
    train_ids, rest_ids = _stratified_split(ids, strata, val_size + test_size, seed)
    rel_test = test_size / (val_size + test_size)
    val_ids, test_ids = _stratified_split(rest_ids, strata.loc[rest_ids], rel_test, seed)
    holdout = {
        "train": sorted(map(str, train_ids)),
        "val": sorted(map(str, val_ids)),
        "test": sorted(map(str, test_ids)),
    }

    # 2. 5-fold CV on patients (each fold carves a stratified inner val split from train)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv5: Dict[str, Dict[str, List[str]]] = {}
    for fold, (tr_idx, te_idx) in enumerate(skf.split(ids, strata)):
        tr_all = ids[tr_idx]
        tr_sub, va_sub = _stratified_split(tr_all, strata.loc[tr_all], inner_val, seed + fold)
        cv5[f"fold_{fold}"] = {
            "train": sorted(map(str, tr_sub)),
            "val": sorted(map(str, va_sub)),
            "test": sorted(map(str, ids[te_idx])),
        }

    # 3. Cross-hospital: A -> B and B -> A (inner val carved from source hospital)
    cross_hospital: Dict[str, Dict[str, List[str]]] = {}
    for name, (src, tgt) in [("A_to_B", ("A", "B")), ("B_to_A", ("B", "A"))]:
        src_ids = pts.index[pts["hospital"] == src].to_numpy()
        tgt_ids = pts.index[pts["hospital"] == tgt].to_numpy()
        tr_src, va_src = _stratified_split(src_ids, pts.loc[src_ids, "ever_septic"], inner_val, seed)
        cross_hospital[name] = {
            "train": sorted(map(str, tr_src)),
            "val": sorted(map(str, va_src)),
            "test": sorted(map(str, tgt_ids)),
        }

    splits = {
        "seed": seed,
        "holdout": holdout,
        "cv5": cv5,
        "cross_hospital": cross_hospital,
    }
    verify_splits(splits, pts)
    return splits


def list_split_names(splits: Dict[str, Any]) -> List[str]:
    """Flat list of canonical split names."""
    names = ["holdout"]
    names += [f"cv5_{k}" for k in sorted(splits["cv5"].keys())]
    names += [f"cross_{k}" for k in sorted(splits["cross_hospital"].keys())]
    return names


def get_split_dict(splits: Dict[str, Any], split_name: str) -> Dict[str, List[str]]:
    """Retrieve {'train': [...], 'val': [...], 'test': [...]} for a canonical split name."""
    if split_name == "holdout":
        return splits["holdout"]
    if split_name.startswith("cv5_"):
        return splits["cv5"][split_name[len("cv5_"):]]
    if split_name.startswith("cross_"):
        return splits["cross_hospital"][split_name[len("cross_"):]]
    raise ValueError(f"Unknown split name: {split_name}")


def get_split_roles(df: pd.DataFrame, splits: Dict[str, Any], split_name: str) -> np.ndarray:
    """Map each row of df to 'train', 'val', or 'test'."""
    sd = get_split_dict(splits, split_name)
    role_map = {}
    for role in ("train", "val", "test"):
        for pid in sd[role]:
            role_map[pid] = role
    roles = df["patient_id"].map(role_map).to_numpy()
    if pd.isna(roles).any():
        raise ValueError(f"Some rows have no assigned role in split '{split_name}'")
    return roles


def verify_splits(splits: Dict[str, Any], pts: pd.DataFrame) -> None:
    """Assert patient disjointness, full coverage, and hospital separation."""
    all_pts = set(map(str, pts.index))
    hosp_map = pts["hospital"].to_dict()

    for name in list_split_names(splits):
        sd = get_split_dict(splits, name)
        tr, va, te = set(sd["train"]), set(sd["val"]), set(sd["test"])
        assert not (tr & va), f"{name}: train/val patient overlap"
        assert not (tr & te), f"{name}: train/test patient overlap"
        assert not (va & te), f"{name}: val/test patient overlap"
        assert (tr | va | te) == all_pts, f"{name}: does not cover all patients"

    # CV test folds must partition all patients exactly once
    cv_tests = [set(v["test"]) for v in splits["cv5"].values()]
    assert sum(len(s) for s in cv_tests) == len(all_pts), "CV5 test folds overlap"
    assert set().union(*cv_tests) == all_pts, "CV5 test folds do not cover all patients"

    # Cross-hospital really separates A and B
    for direction, (src, tgt) in [("A_to_B", ("A", "B")), ("B_to_A", ("B", "A"))]:
        sd = splits["cross_hospital"][direction]
        assert all(hosp_map[p] == src for p in sd["train"]), f"{direction}: train leaked hospital"
        assert all(hosp_map[p] == src for p in sd["val"]), f"{direction}: val leaked hospital"
        assert all(hosp_map[p] == tgt for p in sd["test"]), f"{direction}: test leaked hospital"


def save_splits(splits: Dict[str, Any], path: str | Path) -> None:
    save_json(splits, path)


def load_splits(path: str | Path) -> Dict[str, Any]:
    data = load_json(path)
    if data is None:
        raise FileNotFoundError(f"Splits file not found: {path}")
    return data
