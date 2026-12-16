"""Stateless causal feature engineering for BASE and FULL (BASE + novel) feature sets.

Every function here depends only on the current patient's rows at or before hour t
(no future leakage, no cross-patient statistics). Fitted transforms (time-decay tau,
within-hospital percentiles, site screening, imputation, scaling) live in preprocess.py.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.load import positions

# Columns kept in the base pipeline (variables with <= 90% missingness in PhysioNet 2019)
BASE_RAW_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "Glucose",
    "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS",
]
BASE_FFILL_COLUMNS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "Glucose",
    "Age", "Gender", "HospAdmTime",
]
AGE_BINS = [0, 40, 60, 80, float("inf")]
AGE_LABELS = ["under40", "40to60", "60to80", "80plus"]

# EtCO2 is rarely measured; keep only its observation-process flags/timing
NO_VALUE_VARS = {"EtCO2"}

BASELINE_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
TRAJECTORY_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
SCORE_INPUTS = [
    "HR", "SBP", "DBP", "MAP", "Resp", "Temp", "O2Sat", "FiO2", "SaO2",
    "BUN", "Creatinine", "Platelets", "Bilirubin_total", "PaCO2", "WBC",
]


def meta_only_cols(horizons: Iterable[int] = (6, 12, 24, 48)) -> List[str]:
    """Metadata and target columns stored alongside features (excluded from X)."""
    return [
        "patient_id", "hospital", "SepsisLabel", "onset_hour", "ever_septic",
        *[f"label_{h}" for h in horizons],
    ]


def feature_columns(df: pd.DataFrame, horizons: Iterable[int] = (6, 12, 24, 48)) -> List[str]:
    """Return all model feature column names (includes ICULOS, excludes metadata/labels)."""
    skip = set(meta_only_cols(horizons))
    return [c for c in df.columns if c not in skip]


def measured_v2_lists(cfg: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (all_measured_v2, labs_v2) after applying variable_splits data fixes."""
    vitals = list(cfg["data"]["vitals_all"])
    labs = list(cfg["data"]["labs"])
    extra = [spec[0] for spec in cfg["data"]["variable_splits"].values()]
    return vitals + labs + extra, labs + extra


# ---- Data fixes (ionized vs total calcium, venous SaO2 flag) ----


def fix_grid(grid: pd.DataFrame, variable_splits: Dict[str, List[Any]]) -> pd.DataFrame:
    """Split mixed-unit/mixed-source variables into separate columns by threshold.

    - Calcium < 2.0 -> iCalcium (ionized calcium in mmol/L, mostly hospital B)
    - SaO2 < 80.0   -> SvO2_suspect (likely venous saturation, mostly hospital A)
    """
    fixed = grid.copy()
    for old_col, (new_col, cutoff) in variable_splits.items():
        if old_col not in fixed.columns:
            continue
        low_mask = fixed[old_col] < float(cutoff)
        fixed[new_col] = fixed[old_col].where(low_mask)
        fixed[old_col] = fixed[old_col].where(~low_mask)
    return fixed


# ---- BASE features (stateless, causal) ----


def _add_icu_type(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ICU_type"] = "Unknown"
    if "Unit2" in df.columns:
        df.loc[df["Unit2"] == 1, "ICU_type"] = "SICU"
    if "Unit1" in df.columns:
        df.loc[df["Unit1"] == 1, "ICU_type"] = "MICU"
    drop = [c for c in ("Unit1", "Unit2") if c in df.columns]
    return df.drop(columns=drop)


def build_base_features(grid: pd.DataFrame) -> pd.DataFrame:
    """Build stateless causal BASE features (no global imputation or scaling)."""
    present_raw = [c for c in BASE_RAW_COLUMNS if c in grid.columns]
    df = _add_icu_type(grid[["patient_id"] + present_raw])
    ffill_cols = [c for c in BASE_FFILL_COLUMNS if c in df.columns]
    df[ffill_cols] = df.groupby("patient_id", sort=False)[ffill_cols].ffill()

    out = df[ffill_cols + ["ICULOS"]].astype("float32")
    for icu in ("MICU", "SICU", "Unknown"):
        out[f"ICU_{icu}"] = (df["ICU_type"] == icu).astype("float32")
    age_group = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
    for label in AGE_LABELS:
        out[f"Age_{label}"] = (age_group == label).astype("float32")
    return out


# ---- Novel Block 1: Observation-process features ----


def build_observation_features(grid: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    """Per-variable observation process: last value, hours since, ever observed, rate."""
    variables = [v for v in variables if v in grid.columns]
    values = grid[variables]
    observed = values.notna()
    group = grid["patient_id"].to_numpy()
    hours = grid["ICULOS"].to_numpy(dtype="float64")
    elapsed = np.maximum(hours, 1.0)

    counts = observed.groupby(group, sort=False).cumsum().to_numpy(dtype="float64")
    obs_time = pd.DataFrame(
        np.where(observed.to_numpy(), hours[:, None], np.nan),
        index=grid.index,
        columns=variables,
    )
    last_time = obs_time.groupby(group, sort=False).ffill().to_numpy()
    last_value = values.groupby(group, sort=False).ffill()

    ever = counts > 0
    hours_since = np.where(ever, hours[:, None] - last_time, elapsed[:, None])
    rate = counts / elapsed[:, None]

    parts: Dict[str, np.ndarray] = {}
    for i, v in enumerate(variables):
        if v not in NO_VALUE_VARS:
            parts[f"{v}_last"] = last_value[v].to_numpy(dtype="float32")
        parts[f"{v}_hsince"] = hours_since[:, i].astype("float32")
        parts[f"{v}_ever"] = ever[:, i].astype("float32")
        parts[f"{v}_rate"] = rate[:, i].astype("float32")
    return pd.DataFrame(parts, index=grid.index)


# ---- Novel Block 2: Deviation from the patient's own baseline ----


def _first_observed(values: pd.DataFrame, group: np.ndarray) -> pd.DataFrame:
    observed = values.notna()
    is_first = observed & (observed.groupby(group, sort=False).cumsum() == 1)
    return values.where(is_first).groupby(group, sort=False).ffill()


def build_baseline_features(
    grid: pd.DataFrame,
    labs: List[str],
    baseline_hours: int = 6,
) -> pd.DataFrame:
    """Causal deviation from each patient's own baseline (6h median for vitals, first for labs)."""
    vitals = [v for v in BASELINE_VITALS if v in grid.columns]
    labs = [v for v in labs if v in grid.columns]
    group = grid["patient_id"].to_numpy()
    pos = positions(grid)
    last = grid[vitals + labs].groupby(group, sort=False).ffill()

    in_window = pos < baseline_hours
    window = grid.loc[in_window, ["patient_id"] + vitals]
    window_med = (
        window.groupby("patient_id", sort=False)[vitals]
        .expanding(min_periods=1)
        .median()
        .reset_index(level=0, drop=True)
    )
    baseline = pd.DataFrame(index=grid.index, columns=vitals, dtype="float64")
    baseline.loc[window_med.index, vitals] = window_med[vitals].to_numpy()
    baseline = baseline.groupby(group, sort=False).ffill()
    baseline = baseline.fillna(_first_observed(grid[vitals], group))

    parts: Dict[str, np.ndarray] = {}
    for v in vitals:
        parts[f"{v}_dev"] = (last[v] - baseline[v]).to_numpy(dtype="float32")

    labs_first = _first_observed(grid[labs], group)
    for v in labs:
        parts[f"{v}_dev"] = (last[v] - labs_first[v]).to_numpy(dtype="float32")
    return pd.DataFrame(parts, index=grid.index)


# ---- Novel Block 3: Clinical scores (SOFA-style, shock index, qSOFA, SIRS) ----


def _clean_fio2(fio2: pd.Series) -> pd.Series:
    fio2 = fio2.where(fio2 <= 1.0, fio2 / 100.0)
    return fio2.where((fio2 >= 0.21) & (fio2 <= 1.0))


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _band(x: np.ndarray, cuts: List[float]) -> np.ndarray:
    score = np.zeros(len(x), dtype="float64")
    for cut in cuts:
        score += (x >= cut)
    return score


def build_clinical_scores(grid: pd.DataFrame) -> pd.DataFrame:
    """Causal hourly clinical scores computed from forward-filled values."""
    group = grid["patient_id"].to_numpy()
    raw = grid[SCORE_INPUTS].copy()
    raw["FiO2"] = _clean_fio2(raw["FiO2"])
    x = {
        c: s.to_numpy(dtype="float64")
        for c, s in raw.groupby(group, sort=False).ffill().items()
    }

    parts: Dict[str, np.ndarray] = {}
    parts["shock_index"] = _safe_ratio(x["HR"], x["SBP"])
    parts["pulse_pressure"] = x["SBP"] - x["DBP"]
    parts["bun_creatinine"] = _safe_ratio(x["BUN"], x["Creatinine"])
    parts["sao2_fio2"] = _safe_ratio(x["SaO2"], x["FiO2"])
    sf = _safe_ratio(x["O2Sat"], x["FiO2"])
    parts["sf_ratio"] = sf

    components = {
        "sofa_resp": 4.0 - _band(sf, [148, 232, 316, 400]),
        "sofa_coag": 4.0 - _band(x["Platelets"], [20, 50, 100, 150]),
        "sofa_liver": _band(x["Bilirubin_total"], [1.2, 2.0, 6.0, 12.0]),
        "sofa_cardio": (x["MAP"] < 70).astype("float64"),
        "sofa_renal": _band(x["Creatinine"], [1.2, 2.0, 3.5, 5.0]),
    }
    inputs = {
        "sofa_resp": sf,
        "sofa_coag": x["Platelets"],
        "sofa_liver": x["Bilirubin_total"],
        "sofa_cardio": x["MAP"],
        "sofa_renal": x["Creatinine"],
    }
    sofa = np.zeros(len(grid), dtype="float64")
    for name, score in components.items():
        missing = np.isnan(inputs[name])
        score = np.where(missing, 0.0, score)
        parts[name] = score
        parts[f"{name}_missing"] = missing.astype("float64")
        sofa += score

    parts["sofa"] = sofa
    parts["delta_sofa"] = (
        sofa - pd.Series(sofa, index=grid.index).groupby(group, sort=False).cummin().to_numpy()
    )
    parts["qsofa"] = (x["Resp"] >= 22).astype("float64") + (x["SBP"] <= 100)
    parts["sirs"] = (
        ((x["Temp"] > 38) | (x["Temp"] < 36)).astype("float64")
        + (x["HR"] > 90)
        + ((x["Resp"] > 20) | (x["PaCO2"] < 32))
        + ((x["WBC"] > 12) | (x["WBC"] < 4))
    )
    return pd.DataFrame(parts, index=grid.index).astype("float32")


# ---- Novel Block 4: Causal rolling 6/12/24 h trajectory statistics ----


def _window_sum(cumsum: np.ndarray, pos: np.ndarray, w: int) -> np.ndarray:
    out = cumsum.copy()
    rows = np.nonzero(pos >= w)[0]
    out[rows] -= cumsum[rows - w]
    return out


def _rolling_extremes(values: np.ndarray, codes: np.ndarray, w: int) -> Tuple[np.ndarray, np.ndarray]:
    n, k = values.shape
    new_pos = np.arange(n) + w * (codes + 1)
    padded = np.full((n + w * (int(codes.max()) + 1), k), np.nan)
    padded[new_pos] = values
    roll = pd.DataFrame(padded).rolling(w, min_periods=1)
    return roll.min().to_numpy()[new_pos], roll.max().to_numpy()[new_pos]


def build_trajectory_features(
    grid: pd.DataFrame,
    scores: Optional[pd.DataFrame] = None,
    windows: Iterable[int] = (6, 12, 24),
) -> pd.DataFrame:
    """Causal rolling mean, std, min, max, and OLS slope over 6/12/24 h windows."""
    group = grid["patient_id"].to_numpy()
    if scores is None:
        scores = build_clinical_scores(grid)

    vitals = [v for v in TRAJECTORY_VITALS if v in grid.columns]
    series = grid[vitals].groupby(group, sort=False).ffill()
    series["shock_index"] = scores["shock_index"].to_numpy()
    series["sofa"] = scores["sofa"].to_numpy()
    names = list(series.columns)

    x = series.to_numpy(dtype="float64")
    valid = ~np.isnan(x)
    x0 = np.where(valid, x, 0.0)
    pos = positions(grid)
    t = np.where(valid, pos[:, None].astype("float64"), 0.0)
    codes = pd.factorize(group)[0]

    def _cum(arr: np.ndarray) -> np.ndarray:
        return pd.DataFrame(arr).groupby(codes, sort=False).cumsum().to_numpy()

    sums = {
        name: _cum(arr)
        for name, arr in [
            ("n", valid.astype("float64")),
            ("x", x0),
            ("xx", x0 * x0),
            ("t", t),
            ("tt", t * t),
            ("xt", x0 * t),
        ]
    }

    parts: Dict[str, np.ndarray] = {}
    for w in windows:
        s = {name: _window_sum(c, pos, w) for name, c in sums.items()}
        n = s["n"]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, s["x"] / n, np.nan)
            var = np.where(n > 1, (s["xx"] - s["x"] * s["x"] / n) / (n - 1), np.nan)
            std = np.sqrt(np.clip(var, 0.0, None))
            denom = n * s["tt"] - s["t"] * s["t"]
            slope = np.where((n > 1) & (denom > 0), (n * s["xt"] - s["t"] * s["x"]) / denom, np.nan)
        low, high = _rolling_extremes(x, codes, w)
        for i, name in enumerate(names):
            parts[f"{name}_w{w}_mean"] = mean[:, i].astype("float32")
            parts[f"{name}_w{w}_std"] = std[:, i].astype("float32")
            parts[f"{name}_w{w}_min"] = low[:, i].astype("float32")
            parts[f"{name}_w{w}_max"] = high[:, i].astype("float32")
            parts[f"{name}_w{w}_slope"] = slope[:, i].astype("float32")
    return pd.DataFrame(parts, index=grid.index)


# ---- Combined builder ----


def build_full_features(
    grid: pd.DataFrame,
    cfg: Dict[str, Any],
    base_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build stateless causal FULL features (BASE + data-fixed novel blocks)."""
    measured_v2, labs_v2 = measured_v2_lists(cfg)
    fixed = fix_grid(grid, cfg["data"]["variable_splits"])

    base = build_base_features(grid) if base_df is None else base_df
    obs = build_observation_features(fixed, measured_v2)
    dev = build_baseline_features(fixed, labs_v2, cfg["preprocessing"]["baseline_hours"])
    scores = build_clinical_scores(fixed)
    traj = build_trajectory_features(fixed, scores, cfg["preprocessing"]["rolling_windows"])

    return pd.concat([base, obs, dev, scores, traj], axis=1)
