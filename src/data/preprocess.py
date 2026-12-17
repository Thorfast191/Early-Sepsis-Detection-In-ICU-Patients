"""End-to-end preprocessing pipeline and leak-free split-time transformers.

Pipeline outputs on Drive (processed_dir):
  1. features_base.parquet    stateless causal base features + metadata/labels
  2. features_full.parquet    stateless causal base + novel features + metadata/labels
  3. splits.json              patient-level holdout, 5-fold CV, and cross-hospital splits
  4. preprocessing_report.md  counts, label rates per horizon, dropped columns and why

SplitPreprocessor fits all stateful transforms (exponential time-decay tau, within-hospital
P2 percentiles with randomized tie-breaking, site-invariance screening, median imputation,
and StandardScaler) strictly on training patients only.
"""

import gc
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.data import features as feat_mod
from src.data import labels as label_mod
from src.data import load as load_mod
from src.data import splits as split_mod
from src.utils import ensure_dirs, save_parquet, save_text

# Records every fit call so leakage tests can audit what patients each transform saw
FIT_LOG: List[Dict[str, Any]] = []

DOMAIN_XGB_PARAMS = {
    "tree_method": "hist",
    "max_depth": 3,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "objective": "binary:logistic",
    "device": "cpu",
    "nthread": 4,
}


def _assert_train_only(
    patient_ids: np.ndarray,
    allowed_train_ids: Optional[Set[str]],
    what: str,
) -> None:
    ids = set(map(str, pd.unique(np.asarray(patient_ids))))
    outside = ids - allowed_train_ids if allowed_train_ids is not None else set()
    FIT_LOG.append({"fit": what, "n_patients": len(ids), "n_outside": len(outside)})
    if outside:
        raise AssertionError(
            f"Leakage detected in '{what}': received {len(outside)} non-training patients"
        )


# ---- Time-decay imputation (exponential tau fit) ----


def _autocorrelation_curve(
    values: np.ndarray,
    patient_codes: np.ndarray,
    hours: np.ndarray,
    rng: np.random.Generator,
    tau_max: int,
    max_patients: int,
    min_pairs: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = np.unique(patient_codes)
    if len(codes) > max_patients:
        codes = rng.choice(codes, max_patients, replace=False)
    keep = np.isin(patient_codes, codes)
    rows = np.searchsorted(np.sort(codes), patient_codes[keep])
    h_sub = hours[keep].astype(int)
    h_offset = int(h_sub.min())
    grid = np.full((len(codes), int(h_sub.max() - h_offset) + 1), np.nan)
    grid[rows, h_sub - h_offset] = values[keep]

    lags, corr, pairs = [], [], []
    for lag in range(1, tau_max + 1):
        if lag >= grid.shape[1]:
            break
        a, b = grid[:, :-lag], grid[:, lag:]
        both = ~np.isnan(a) & ~np.isnan(b)
        if both.sum() < min_pairs:
            continue
        x, y = a[both], b[both]
        if x.std() == 0 or y.std() == 0:
            continue
        lags.append(lag)
        corr.append(float(np.corrcoef(x, y)[0, 1]))
        pairs.append(int(both.sum()))
    return np.array(lags), np.array(corr), np.array(pairs)


def _tau_exponential_fit(
    lags: np.ndarray, corr: np.ndarray, pairs: np.ndarray, tau_min: int, tau_max: int
) -> float:
    """Weighted least-squares fit of exp(-lag / tau) through the origin."""
    keep = corr > 0
    if keep.sum() < 2:
        return float(tau_min)
    k, r, w = lags[keep], corr[keep], pairs[keep]
    slope = float((w * k * np.log(r)).sum() / (w * k * k).sum())
    tau = float(tau_max) if slope >= 0 else -1.0 / slope
    return float(np.clip(tau, tau_min, tau_max))


def fit_decay(
    df: pd.DataFrame,
    variables: List[str],
    seed: int = 42,
    tau_min: int = 1,
    tau_max: int = 72,
    max_patients: int = 5000,
    allowed_train_ids: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Fit exponential decay constant tau_v and observed training median per variable."""
    _assert_train_only(df["patient_id"].to_numpy(), allowed_train_ids, "decay")
    rng = np.random.default_rng(seed)
    codes = pd.factorize(df["patient_id"].to_numpy())[0]
    hours = df["ICULOS"].to_numpy()

    tau: Dict[str, float] = {}
    median: Dict[str, float] = {}
    for v in variables:
        last_col = f"{v}_last"
        if last_col not in df.columns:
            continue
        observed = (df[f"{v}_hsince"].to_numpy() == 0) & (df[f"{v}_ever"].to_numpy() == 1)
        vals = df[last_col].to_numpy(dtype="float64")
        median[v] = float(np.median(vals[observed])) if observed.any() else 0.0
        if not observed.any():
            tau[v] = float(tau_max)
            continue
        lags, corr, pairs = _autocorrelation_curve(
            vals[observed], codes[observed], hours[observed], rng, tau_max, max_patients
        )
        tau[v] = (
            float(tau_max)
            if len(lags) == 0
            else _tau_exponential_fit(lags, corr, pairs, tau_min, tau_max)
        )
    return {"tau": tau, "median": median}


def apply_decay(
    df: pd.DataFrame,
    decay: Dict[str, Dict[str, float]],
    inplace: bool = False,
) -> pd.DataFrame:
    """Pull stale *_last values exponentially toward the training median."""
    out = df if inplace else df.copy()
    for v, tau_v in decay["tau"].items():
        col = f"{v}_last"
        if col not in out.columns:
            continue
        med = decay["median"][v]
        last = out[col].to_numpy(dtype="float64")
        hsince = out[f"{v}_hsince"].to_numpy(dtype="float64")
        never = out[f"{v}_ever"].to_numpy() == 0
        weight = np.exp(-hsince / tau_v)
        decayed = weight * last + (1.0 - weight) * med
        out[col] = np.where(never | np.isnan(last), med, decayed).astype("float32")
    return out


# ---- Within-hospital percentile encoding (deterministic randomized tie-breaking) ----


def _row_keys(patient_ids: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Deterministic uint64 key per (patient_id, ICULOS) working for any ID format."""
    h_pid = pd.util.hash_pandas_object(pd.Series(patient_ids), index=False).to_numpy(dtype=np.uint64)
    h_hr = np.asarray(hours, dtype=np.int64).view(np.uint64)
    with np.errstate(over="ignore"):
        return h_pid ^ (h_hr * np.uint64(0x9E3779B97F4A7C15))


def _row_uniform(keys: np.ndarray, col_idx: int) -> np.ndarray:
    """Deterministic uniform [0, 1) draw per (row, column) via splitmix64."""
    with np.errstate(over="ignore"):
        x = keys * np.uint64(0x9E3779B97F4A7C15) + np.uint64(col_idx + 1)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype("float64") / float(1 << 53)


def _build_reference(X: pd.DataFrame, max_rows: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    if len(X) > max_rows:
        idx = rng.choice(len(X), max_rows, replace=False)
        X = X.iloc[idx]
    ref = {}
    for col in X.columns:
        vals = X[col].to_numpy(dtype="float64")
        ref[col] = np.sort(vals[~np.isnan(vals)])
    return ref


def fit_p2_percentiles(
    df: pd.DataFrame,
    cols: List[str],
    max_rows: int = 200_000,
    seed: int = 42,
    allowed_train_ids: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build sorted reference arrays per hospital using training patients only."""
    _assert_train_only(df["patient_id"].to_numpy(), allowed_train_ids, "p2_percentiles")
    rng = np.random.default_rng(seed)
    hospitals = df["hospital"].astype(str).to_numpy()
    refs = {}
    for h in sorted(np.unique(hospitals)):
        refs[h] = _build_reference(df.loc[hospitals == h, cols], max_rows, rng)
    return refs


def apply_p2_percentiles(
    df: pd.DataFrame,
    cols: List[str],
    refs: Dict[str, Dict[str, np.ndarray]],
    inplace: bool = False,
) -> pd.DataFrame:
    """Map values to [0, 1] within-hospital percentiles with deterministic random tie-breaking."""
    out = df if inplace else df.copy()
    hospitals = out["hospital"].astype(str).to_numpy()
    keys = _row_keys(out["patient_id"].to_numpy(), out["ICULOS"].to_numpy())
    fallback_hosp = sorted(refs.keys())[0]
    hosp_masks = [(h, hospitals == h) for h in np.unique(hospitals)]

    for j, col in enumerate(cols):
        col_out = np.full(len(out), np.nan, dtype="float32")
        vals_all = out[col].to_numpy(dtype="float64")
        for h, mask in hosp_masks:
            ref = refs.get(h, refs[fallback_hosp])[col]
            if len(ref) == 0:
                continue
            vals = vals_all[mask]
            low = np.searchsorted(ref, vals, "left")
            high = np.searchsorted(ref, vals, "right")
            pct = (low + _row_uniform(keys[mask], j) * (high - low)) / len(ref)
            col_out[mask] = np.where(np.isnan(vals), np.nan, pct)
        out[col] = col_out
    return out


# ---- Site-invariance screening (domain classifier per feature group) ----


def feature_unit(col: str) -> str:
    """Group related features for domain-classifier screening."""
    m = re.match(r"(.+)_w(6|12|24)_(mean|std|min|max|slope)$", col)
    if m:
        return f"{m.group(1)}:traj"
    for suffix in ("_hsince", "_rate", "_ever"):
        if col.endswith(suffix):
            return f"{col[:-len(suffix)]}:obs"
    for suffix in ("_last", "_dev"):
        if col.endswith(suffix):
            return f"{col[:-len(suffix)]}:value"
    return f"{col.replace('_missing', '')}:score"


def _domain_auroc(
    X: np.ndarray, is_a: np.ndarray, groups: np.ndarray, rng: np.random.Generator, n_folds: int = 3
) -> float:
    if X.shape[1] == 0 or np.all(np.isnan(X)) or np.nanstd(X, axis=0).max() == 0:
        return 0.5
    n_unique_groups = len(np.unique(groups))
    k = min(n_folds, n_unique_groups)
    if k < 2:
        return 0.5
    preds = np.zeros(len(X), dtype="float64")
    gkf = GroupKFold(n_splits=k)
    for tr, te in gkf.split(X, is_a, groups):
        if len(np.unique(is_a[tr])) < 2:
            preds[te] = 0.5
            continue
        params = dict(DOMAIN_XGB_PARAMS, seed=int(rng.integers(1 << 30)))
        booster = xgb.train(params, xgb.DMatrix(X[tr], label=is_a[tr]), num_boost_round=60)
        preds[te] = booster.predict(xgb.DMatrix(X[te]))
    if len(np.unique(is_a)) < 2:
        return 0.5
    return float(roc_auc_score(is_a, preds))


def fit_site_screen(
    df: pd.DataFrame,
    candidate_cols: List[str],
    max_auroc: float = 0.70,
    sample_rows: int = 60_000,
    n_folds: int = 3,
    seed: int = 42,
    allowed_train_ids: Optional[Set[str]] = None,
) -> Tuple[List[str], pd.DataFrame]:
    """Train an A-vs-B domain classifier per feature group; drop groups with AUROC > max_auroc."""
    _assert_train_only(df["patient_id"].to_numpy(), allowed_train_ids, "site_screen")
    hospitals = df["hospital"].astype(str).to_numpy()
    if set(np.unique(hospitals)) != {"A", "B"}:
        # Single-hospital training split (e.g. strict train-only cross-hospital): skip screening
        return [], pd.DataFrame(columns=["unit", "n_cols", "domain_auroc", "dropped"])

    rng = np.random.default_rng(seed)
    per_hosp = sample_rows // 2
    idx_parts = []
    for h in ("A", "B"):
        idx = np.nonzero(hospitals == h)[0]
        idx_parts.append(rng.choice(idx, min(per_hosp, len(idx)), replace=False))
    rows = np.sort(np.concatenate(idx_parts))

    is_a = (hospitals[rows] == "A").astype(int)
    groups = df["patient_id"].to_numpy()[rows]

    units: Dict[str, List[str]] = {}
    for c in candidate_cols:
        units.setdefault(feature_unit(c), []).append(c)

    drop_cols: List[str] = []
    report_rows = []
    for unit_name, cols in sorted(units.items()):
        X_u = df[cols].to_numpy(dtype="float32")[rows]
        auc = _domain_auroc(X_u, is_a, groups, rng, n_folds=n_folds)
        dropped = auc > max_auroc
        if dropped:
            drop_cols.extend(cols)
        report_rows.append(
            {"unit": unit_name, "n_cols": len(cols), "domain_auroc": round(auc, 4), "dropped": dropped}
        )
    return sorted(drop_cols), pd.DataFrame(report_rows)


# ---- Unified leak-free split preprocessor ----


def _is_binary_col(col: str) -> bool:
    return (
        col == "Gender"
        or col.startswith("ICU_")
        or col.startswith("Age_")
        or col.endswith("_ever")
        or col.endswith("_missing")
    )


class SplitPreprocessor:
    """Fits all stateful transforms on training patients only and transforms any split."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        feature_set: str = "full",
        drop_iculos: bool = False,
        scale: bool = True,
    ) -> None:
        self.cfg = cfg
        self.feature_set = feature_set
        self.drop_iculos = drop_iculos
        self.scale = scale

        self.decay_: Optional[Dict[str, Dict[str, float]]] = None
        self.p2_cols_: List[str] = []
        self.p2_refs_: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        self.dropped_screen_cols_: List[str] = []
        self.screen_report_: pd.DataFrame = pd.DataFrame()
        self.feature_names_: List[str] = []
        self.medians_: Optional[np.ndarray] = None
        self.scale_indices_: List[int] = []
        self.scaler_: Optional[StandardScaler] = None

    def fit(
        self,
        train_df: pd.DataFrame,
        allowed_train_ids: Optional[Set[str]] = None,
    ) -> "SplitPreprocessor":
        """Fit all transforms strictly on train_df."""
        seed = int(self.cfg["project"]["seed"])
        pp = self.cfg["preprocessing"]
        horizons = self.cfg["data"]["horizons"]
        all_feat_cols = feat_mod.feature_columns(train_df, horizons)
        train_ids = train_df["patient_id"].to_numpy()
        _assert_train_only(train_ids, allowed_train_ids, "split_preprocessor_start")

        work = train_df.copy()
        if self.feature_set == "full":
            measured_v2, _ = feat_mod.measured_v2_lists(self.cfg)
            val_vars = [v for v in measured_v2 if v not in feat_mod.NO_VALUE_VARS]

            # 1. Exponential time-decay imputation of *_last
            self.decay_ = fit_decay(
                work,
                val_vars,
                seed=seed,
                tau_min=int(pp["tau_min"]),
                tau_max=int(pp["tau_max"]),
                max_patients=int(pp["tau_max_patients"]),
                allowed_train_ids=allowed_train_ids,
            )
            work = apply_decay(work, self.decay_, inplace=True)

            # 2. Within-hospital percentile encoding for *_last, *_hsince, *_rate
            self.p2_cols_ = [
                c
                for c in all_feat_cols
                if c.endswith("_last") or c.endswith("_hsince") or c.endswith("_rate")
            ]
            self.p2_refs_ = fit_p2_percentiles(
                work,
                self.p2_cols_,
                max_rows=int(pp["p2_reference_rows"]),
                seed=seed,
                allowed_train_ids=allowed_train_ids,
            )
            work = apply_p2_percentiles(work, self.p2_cols_, self.p2_refs_, inplace=True)

            # 3. Site-invariance screening on novel columns only (base columns stay intact)
            base_like = set(feat_mod.BASE_FFILL_COLUMNS) | {"ICULOS"}
            novel_candidates = [
                c
                for c in all_feat_cols
                if c not in base_like and not c.startswith("ICU_") and not c.startswith("Age_")
            ]
            self.dropped_screen_cols_, self.screen_report_ = fit_site_screen(
                work,
                novel_candidates,
                max_auroc=float(pp["site_screen_max_auroc"]),
                sample_rows=int(pp["site_screen_sample_rows"]),
                n_folds=int(pp["site_screen_folds"]),
                seed=seed,
                allowed_train_ids=allowed_train_ids,
            )

        drop_set = set(self.dropped_screen_cols_)
        if self.drop_iculos:
            drop_set.add("ICULOS")
        self.feature_names_ = [c for c in all_feat_cols if c not in drop_set]
        if self.feature_set == "full":
            kept_set = set(self.feature_names_)
            self.p2_cols_ = [c for c in self.p2_cols_ if c in kept_set]

        # 4. Median imputation for residual NaNs (fitted on train only)
        _assert_train_only(train_ids, allowed_train_ids, "medians")
        X = work[self.feature_names_].to_numpy(dtype="float32", copy=True)
        X[~np.isfinite(X)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            meds = np.array([np.nanmedian(X[:, j]) for j in range(X.shape[1])], dtype="float32")
        self.medians_ = np.nan_to_num(meds, nan=0.0)
        for j in range(X.shape[1]):
            col = X[:, j]
            np.copyto(col, self.medians_[j], where=np.isnan(col))

        # 5. StandardScaler on continuous columns only (fitted on train only)
        if self.scale:
            _assert_train_only(train_ids, allowed_train_ids, "scaler")
            self.scale_indices_ = [
                j for j, c in enumerate(self.feature_names_) if not _is_binary_col(c)
            ]
            if self.scale_indices_:
                scaler = StandardScaler()
                for start in range(0, len(X), 100_000):
                    scaler.partial_fit(X[start : start + 100_000, self.scale_indices_])
                self.scaler_ = scaler

        del work, X
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Transform any split (train, val, or test) using fitted training statistics."""
        if self.feature_set == "full":
            assert self.decay_ is not None and self.p2_refs_ is not None
            kept_set = set(self.feature_names_)
            extra_cols = ["patient_id", "hospital", "ICULOS"]
            for v in self.decay_["tau"]:
                if f"{v}_last" in kept_set:
                    extra_cols.extend([f"{v}_last", f"{v}_hsince", f"{v}_ever"])
            needed = list(dict.fromkeys(self.feature_names_ + [c for c in extra_cols if c in df.columns]))
            work = df[needed].copy()
            work = apply_decay(work, self.decay_, inplace=True)
            work = apply_p2_percentiles(work, self.p2_cols_, self.p2_refs_, inplace=True)
            X = work[self.feature_names_].to_numpy(dtype="float32", copy=True)
            del work
        else:
            X = df[self.feature_names_].to_numpy(dtype="float32", copy=True)

        X[~np.isfinite(X)] = np.nan
        assert self.medians_ is not None
        for j in range(X.shape[1]):
            col = X[:, j]
            np.copyto(col, self.medians_[j], where=np.isnan(col))

        if self.scale and self.scaler_ is not None and self.scale_indices_:
            mean = self.scaler_.mean_.astype("float32")
            scale = np.where(self.scaler_.scale_ == 0, 1.0, self.scaler_.scale_).astype("float32")
            for k, j in enumerate(self.scale_indices_):
                X[:, j] -= mean[k]
                X[:, j] /= scale[k]

        return X, list(self.feature_names_)


# ---- Preprocessing report & master pipeline entrypoint ----


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a small DataFrame as a GitHub-flavored Markdown table (no tabulate needed)."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + rows)


def _build_report(
    raw_stats: Dict[str, int],
    label_stats: Dict[str, int],
    bal_df: pd.DataFrame,
    splits: Dict[str, Any],
    base_cols: List[str],
    full_cols: List[str],
    screen_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> str:
    lines = [
        "# Preprocessing Report",
        "",
        f"- **Seed:** `{cfg['project']['seed']}`",
        "",
        "## 1. Cohort & Row Counts",
        "",
        f"- Raw rows: `{raw_stats['raw_rows']:,}` ({raw_stats['raw_patients']:,} patients)",
        f"- Exact duplicate rows removed: `{raw_stats['duplicate_rows_removed']:,}`",
        f"- Excluded septic-on-arrival patients: `{label_stats['excluded_septic_on_arrival']:,}`",
        f"- Excluded onset <= 6h patients: `{label_stats['excluded_onset_le6']:,}`",
        f"- Rows dropped (all core vitals missing): `{label_stats['rows_dropped_all_vitals_missing']:,}`",
        f"- Rows dropped (at or after clinical onset): `{label_stats['rows_dropped_at_or_after_onset']:,}`",
        f"- **Final kept rows:** `{label_stats['final_rows']:,}` across `{label_stats['final_patients']:,}` patients (`{label_stats['septic_patients']:,}` ever septic)",
        "",
        "## 2. Label Rates per Horizon",
        "",
        _df_to_markdown(bal_df),
        "",
        "## 3. Patient-Level Splits",
        "",
        f"- **Holdout (70/15/15):** train={len(splits['holdout']['train'])}, val={len(splits['holdout']['val'])}, test={len(splits['holdout']['test'])}",
        f"- **5-fold CV:** {len(splits['cv5'])} folds (each with stratified inner validation split)",
        f"- **Cross-hospital A -> B:** train={len(splits['cross_hospital']['A_to_B']['train'])}, val={len(splits['cross_hospital']['A_to_B']['val'])}, test={len(splits['cross_hospital']['A_to_B']['test'])}",
        f"- **Cross-hospital B -> A:** train={len(splits['cross_hospital']['B_to_A']['train'])}, val={len(splits['cross_hospital']['B_to_A']['val'])}, test={len(splits['cross_hospital']['B_to_A']['test'])}",
        "",
        "## 4. Feature Sets & Dropped Columns",
        "",
        f"- `features_base.parquet`: `{len(base_cols)}` stateless base features (drops columns with >90% raw missingness; excludes `hospital` from features).",
        f"- `features_full.parquet`: `{len(full_cols)}` stateless features (base + data-fixed observation process, baseline deviations, clinical scores, 6/12/24 h trajectories).",
        "- **Data fixes applied upfront:** `Calcium < 2.0 -> iCalcium`; `SaO2 < 80.0 -> SvO2_suspect`; `EtCO2_last` omitted due to extreme sparsity (timing/flag kept).",
        "- **Train-only fitted transforms (applied per split at training time):** exponential `tau` time-decay, within-hospital P2 percentiles with deterministic randomized tie-breaking, site-invariance screening (domain AUROC > 0.70), median imputation, and continuous `StandardScaler`.",
        "",
    ]

    if len(screen_df) > 0:
        dropped = screen_df[screen_df["dropped"]].sort_values("domain_auroc", ascending=False)
        lines.append(
            f"### Holdout-Train Site-Invariance Screening Preview (AUROC > {cfg['preprocessing']['site_screen_max_auroc']:.2f})"
        )
        lines.append("")
        if len(dropped) == 0:
            lines.append("No feature units exceeded the domain-AUROC threshold on holdout train.")
        else:
            lines.append(
                f"Dropped `{len(dropped)}` feature units (`{int(dropped['n_cols'].sum())}` columns) on holdout train:"
            )
            lines.append("")
            lines.append(_df_to_markdown(dropped))
        lines.append("")

    return "\n".join(lines)


def run_preprocessing(
    cfg: Dict[str, Any],
    raw_df: Optional[pd.DataFrame] = None,
    force: bool = False,
) -> Dict[str, Path]:
    """Run the unified preprocessing pipeline and write the 4 outputs to processed_dir."""
    ensure_dirs(cfg)
    out_dir = Path(cfg["resolved_paths"]["processed_dir"])
    outputs = {
        "features_base": out_dir / "features_base.parquet",
        "features_full": out_dir / "features_full.parquet",
        "splits": out_dir / "splits.json",
        "report": out_dir / "preprocessing_report.md",
    }
    if not force and all(p.exists() for p in outputs.values()):
        return outputs

    if raw_df is None:
        nodup, raw_stats = load_mod.load_raw_data(cfg)
    else:
        raw_rows = len(raw_df)
        nodup, n_dups = load_mod.deduplicate(raw_df)
        raw_stats = {
            "raw_rows": raw_rows,
            "duplicate_rows_removed": n_dups,
            "nodup_rows": len(nodup),
            "raw_patients": int(nodup["patient_id"].nunique()),
        }

    pt_table = load_mod.patient_table(nodup)
    pids = load_mod.selected_patients(pt_table)

    measured = list(cfg["data"]["vitals_all"]) + list(cfg["data"]["labs"])
    grid = load_mod.prepare_grid(nodup, pids, cfg["data"]["vitals_core"], measured)

    horizons = list(cfg["data"]["horizons"])
    labels_df, label_stats = label_mod.make_labels(grid, pt_table, horizons)
    bal_df = label_mod.balance_table(labels_df, horizons)

    base_feats = load_mod.restrict(feat_mod.build_base_features(grid), labels_df)
    full_feats = load_mod.restrict(
        feat_mod.build_full_features(grid, cfg, base_df=base_feats), labels_df
    )
    base_cols = list(base_feats.columns)
    full_cols = list(full_feats.columns)

    meta_cols = feat_mod.meta_only_cols(horizons)
    meta_df = labels_df[meta_cols].reset_index(drop=True)
    base_out = pd.concat([meta_df, base_feats.reset_index(drop=True)], axis=1)
    full_out = pd.concat([meta_df, full_feats.reset_index(drop=True)], axis=1)
    del nodup, grid, base_feats, full_feats, meta_df
    gc.collect()

    splits = split_mod.make_splits(labels_df, cfg)

    # Preview site-invariance screening strictly on holdout train for the report
    holdout_train_ids = set(splits["holdout"]["train"])
    train_mask = full_out["patient_id"].isin(holdout_train_ids).to_numpy()
    preview_pp = SplitPreprocessor(cfg, feature_set="full").fit(
        full_out.loc[train_mask], allowed_train_ids=holdout_train_ids
    )

    report = _build_report(
        raw_stats=raw_stats,
        label_stats=label_stats,
        bal_df=bal_df,
        splits=splits,
        base_cols=base_cols,
        full_cols=full_cols,
        screen_df=preview_pp.screen_report_,
        cfg=cfg,
    )

    save_parquet(base_out, outputs["features_base"], index=False)
    save_parquet(full_out, outputs["features_full"], index=False)
    split_mod.save_splits(splits, outputs["splits"])
    save_text(report, outputs["report"])
    return outputs
