"""Evaluation metrics, patient-level bootstrap 95% CIs, and official PhysioNet 2019 utility."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


# ---- Official PhysioNet 2019 utility (Reyna et al., 2020; evaluate_sepsis_score.py) ----


def compute_prediction_utility(
    labels: np.ndarray,
    predictions: np.ndarray,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: float = 3.0,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> float:
    """Official PhysioNet 2019 per-patient utility function."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if np.any(labels):
        is_septic = True
        t_sepsis = int(np.argmax(labels)) - dt_optimal
    else:
        is_septic = False
        t_sepsis = float("inf")

    n = len(labels)
    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    u = np.zeros(n, dtype="float64")
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif not is_septic and predictions[t]:
                u[t] = u_fp
            elif is_septic and not predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0.0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif not is_septic and not predictions[t]:
                u[t] = u_tn
    return float(np.sum(u))


def normalized_utility(
    frame: pd.DataFrame,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
) -> float:
    """Cohort normalized PhysioNet 2019 utility across patients (pre-onset rows).

    Expects columns: patient_id, ICULOS, SepsisLabel, alarm (binary 0/1 or bool).
    """
    observed = 0.0
    best = 0.0
    inaction = 0.0
    ordered = frame.sort_values(["patient_id", "ICULOS"], kind="stable")
    for _, rows in ordered.groupby("patient_id", sort=False):
        labels = rows["SepsisLabel"].to_numpy()
        alarms = rows["alarm"].to_numpy().astype(int)
        n = len(labels)
        best_pred = np.zeros(n, dtype=int)
        if np.any(labels):
            t_sepsis = int(np.argmax(labels)) - dt_optimal
            lo = max(0, t_sepsis + dt_early)
            hi = min(t_sepsis + dt_late + 1, n)
            best_pred[lo:hi] = 1
        observed += compute_prediction_utility(labels, alarms, dt_early, dt_optimal, dt_late)
        best += compute_prediction_utility(labels, best_pred, dt_early, dt_optimal, dt_late)
        inaction += compute_prediction_utility(labels, np.zeros(n, dtype=int), dt_early, dt_optimal, dt_late)
    if best == inaction:
        return float("nan")
    return float((observed - inaction) / (best - inaction))


# ---- Validation threshold selection ----


def threshold_for_specificity(y: np.ndarray, p: np.ndarray, target_spec: float = 0.80) -> float:
    """Pick probability threshold achieving target_spec on negative validation rows."""
    neg = p[y == 0]
    if len(neg) == 0:
        return 0.5
    return float(np.quantile(neg, target_spec))


def threshold_for_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Pick probability threshold maximizing F1 on validation rows."""
    if len(np.unique(y)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5
    p_t = precision[:-1]
    r_t = recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where((p_t + r_t) > 0, 2.0 * p_t * r_t / (p_t + r_t), 0.0)
    return float(thresholds[int(np.argmax(f1))])


def threshold_for_utility(val_df: pd.DataFrame) -> float:
    """Pick threshold maximizing PhysioNet 2019 normalized utility on validation patients."""
    if "SepsisLabel" not in val_df.columns or len(val_df) == 0:
        return 0.5
    p_val = val_df["p"].to_numpy(dtype="float64")
    quantiles = np.concatenate([np.linspace(0.50, 0.90, 9), np.linspace(0.91, 0.995, 16)])
    candidates = np.unique(np.quantile(p_val, quantiles))
    ordered = val_df[["patient_id", "ICULOS", "SepsisLabel"]].sort_values(
        ["patient_id", "ICULOS"], kind="stable"
    )
    p_ord = val_df.loc[ordered.index, "p"].to_numpy(dtype="float64")

    # Pre-split per-patient label arrays and precompute constant best/inaction utilities once
    patients = []
    best_total = 0.0
    inaction_total = 0.0
    for _, grp in ordered.groupby("patient_id", sort=False):
        lbl = grp["SepsisLabel"].to_numpy()
        n = len(lbl)
        best_pred = np.zeros(n, dtype=int)
        if np.any(lbl):
            t_sep = int(np.argmax(lbl)) + 6
            best_pred[max(0, t_sep - 12) : min(t_sep + 4, n)] = 1
        best_total += compute_prediction_utility(lbl, best_pred)
        inaction_total += compute_prediction_utility(lbl, np.zeros(n, dtype=int))
        patients.append(lbl)

    if best_total == inaction_total:
        return 0.5

    # Map row slices per patient
    lengths = [len(lbl) for lbl in patients]
    offsets = np.r_[0, np.cumsum(lengths)]

    best_thr = float(candidates[0])
    best_u = -float("inf")
    for thr in candidates:
        alarms = (p_ord >= thr).astype(int)
        obs = sum(
            compute_prediction_utility(lbl, alarms[offsets[i] : offsets[i + 1]])
            for i, lbl in enumerate(patients)
        )
        norm_u = (obs - inaction_total) / (best_total - inaction_total)
        if norm_u > best_u:
            best_u = norm_u
            best_thr = float(thr)
    return best_thr


# ---- Fast patient-level bootstrap for 95% CIs ----


class _SortedScores:
    """Pre-sorted predictions enabling fast weighted AUROC/AUPRC across bootstrap draws."""

    def __init__(self, y: np.ndarray, p: np.ndarray) -> None:
        order = np.argsort(p, kind="mergesort")
        self.order = order
        self.y = y[order].astype(bool)
        p_sorted = p[order]
        self.starts = np.r_[0, np.nonzero(np.diff(p_sorted))[0] + 1]

    def auc_auprc(self, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w = weights[:, self.order]
        wp = np.add.reduceat(np.where(self.y, w, 0.0), self.starts, axis=1)
        wn = np.add.reduceat(np.where(self.y, 0.0, w), self.starts, axis=1)
        total_p = wp.sum(axis=1)
        total_n = wn.sum(axis=1)
        below = np.cumsum(wn, axis=1) - wn
        with np.errstate(invalid="ignore", divide="ignore"):
            auroc = (wp * (below + 0.5 * wn)).sum(axis=1) / (total_p * total_n)
            tp = np.cumsum(wp[:, ::-1], axis=1)
            fp = np.cumsum(wn[:, ::-1], axis=1)
            prec = tp / (tp + fp)
            auprc = (wp[:, ::-1] * prec).sum(axis=1) / total_p
        return auroc, auprc


def patient_bootstrap_ci(
    patient_ids: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    thr_spec: float,
    thr_f1: float,
    n_bootstrap: int = 1000,
    seed: int = 42,
    chunk_size: int = 50,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% bootstrap CIs by resampling patients (not rows) with replacement."""
    codes, uniques = pd.factorize(np.asarray(patient_ids))
    n_patients = len(uniques)
    rng = np.random.default_rng(seed)

    # Cap chunk_size so peak weight matrix w stays under ~80 MB even on 750k cross-hospital rows
    chunk_size = max(2, min(chunk_size, 2_000_000 // max(1, len(y))))

    y_bool = y.astype(bool)
    pred_spec = p >= thr_spec
    pred_f1 = p >= thr_f1

    # Pre-aggregate binary counts per patient for O(B * n_patients) sens/F1 matrix ops
    pt_tp_spec = np.bincount(codes, weights=(pred_spec & y_bool), minlength=n_patients)
    pt_pos = np.bincount(codes, weights=y_bool, minlength=n_patients)
    pt_tp_f1 = np.bincount(codes, weights=(pred_f1 & y_bool), minlength=n_patients)
    pt_fp_f1 = np.bincount(codes, weights=(pred_f1 & ~y_bool), minlength=n_patients)
    pt_fn_f1 = np.bincount(codes, weights=(~pred_f1 & y_bool), minlength=n_patients)

    sorter = _SortedScores(y, p.astype("float64"))
    reps: Dict[str, list] = {"auroc": [], "auprc": [], "sens_at_80spec": [], "f1": []}

    for start in range(0, n_bootstrap, chunk_size):
        b = min(chunk_size, n_bootstrap - start)
        draws = rng.integers(0, n_patients, size=(b, n_patients))
        counts = np.stack([np.bincount(d, minlength=n_patients) for d in draws]).astype("float64")
        w = counts[:, codes]

        auroc_b, auprc_b = sorter.auc_auprc(w)
        with np.errstate(invalid="ignore", divide="ignore"):
            sens_b = (counts @ pt_tp_spec) / (counts @ pt_pos)
            tp_f1 = counts @ pt_tp_f1
            fp_f1 = counts @ pt_fp_f1
            fn_f1 = counts @ pt_fn_f1
            f1_b = (2.0 * tp_f1) / (2.0 * tp_f1 + fp_f1 + fn_f1)

        reps["auroc"].append(auroc_b)
        reps["auprc"].append(auprc_b)
        reps["sens_at_80spec"].append(sens_b)
        reps["f1"].append(f1_b)

    cis: Dict[str, Tuple[float, float]] = {}
    for k, chunks in reps.items():
        vals = np.concatenate(chunks)
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            cis[k] = (float("nan"), float("nan"))
        else:
            cis[k] = (float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5)))
    return cis


def evaluate_predictions(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon: int,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute all paper metrics and 95% patient-bootstrap CIs on the test set.

    Thresholds are chosen strictly on val_df (never on test_df).
    """
    target_spec = float(cfg["evaluation"]["target_specificity"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    seed = int(cfg["project"]["seed"])

    y_val = val_df["y"].to_numpy(dtype=int)
    p_val = val_df["p"].to_numpy(dtype="float64")
    y_test = test_df["y"].to_numpy(dtype=int)
    p_test = test_df["p"].to_numpy(dtype="float64")

    thr_spec = threshold_for_specificity(y_val, p_val, target_spec=target_spec)
    thr_f1 = threshold_for_f1(y_val, p_val)

    auroc = float(roc_auc_score(y_test, p_test)) if len(np.unique(y_test)) == 2 else float("nan")
    auprc = float(average_precision_score(y_test, p_test)) if y_test.sum() > 0 else float("nan")

    alarm_spec = p_test >= thr_spec
    tp_s = int((alarm_spec & (y_test == 1)).sum())
    fn_s = int((~alarm_spec & (y_test == 1)).sum())
    tn_s = int((~alarm_spec & (y_test == 0)).sum())
    fp_s = int((alarm_spec & (y_test == 0)).sum())
    sens_80 = float(tp_s / (tp_s + fn_s)) if (tp_s + fn_s) > 0 else float("nan")
    actual_spec = float(tn_s / (tn_s + fp_s)) if (tn_s + fp_s) > 0 else float("nan")

    alarm_f1 = (p_test >= thr_f1).astype(int)
    f1 = float(f1_score(y_test, alarm_f1, zero_division=0))

    cis = patient_bootstrap_ci(
        test_df["patient_id"].to_numpy(),
        y_test,
        p_test,
        thr_spec=thr_spec,
        thr_f1=thr_f1,
        n_bootstrap=n_boot,
        seed=seed,
    )

    metrics: Dict[str, Any] = {
        "auroc": auroc,
        "auroc_lo": cis["auroc"][0],
        "auroc_hi": cis["auroc"][1],
        "auprc": auprc,
        "auprc_lo": cis["auprc"][0],
        "auprc_hi": cis["auprc"][1],
        "sens_at_80spec": sens_80,
        "sens_at_80spec_lo": cis["sens_at_80spec"][0],
        "sens_at_80spec_hi": cis["sens_at_80spec"][1],
        "achieved_spec": actual_spec,
        "f1": f1,
        "f1_lo": cis["f1"][0],
        "f1_hi": cis["f1"][1],
        "thr_80spec": thr_spec,
        "thr_f1": thr_f1,
        "test_rows": int(len(test_df)),
        "test_pos_rows": int(y_test.sum()),
        "test_patients": int(test_df["patient_id"].nunique()),
    }

    # Official PhysioNet 2019 utility at the 6 h horizon (threshold tuned on val utility)
    if int(horizon) == 6 and "SepsisLabel" in test_df.columns:
        thr_util = threshold_for_utility(val_df)
        util_frame = test_df[["patient_id", "ICULOS", "SepsisLabel"]].copy()
        util_frame["alarm"] = (p_test >= thr_util).astype(int)
        metrics["physionet_utility"] = normalized_utility(util_frame)
        metrics["thr_utility"] = thr_util
        util_frame["alarm"] = alarm_f1
        metrics["physionet_utility_f1thr"] = normalized_utility(util_frame)

    return metrics


# ---- Ablation CSV tables & publication figures (rebuilt from saved predictions/checkpoints) ----

MODEL_ORDER = [
    "decision_tree",
    "random_forest",
    "xgboost",
    "stacking",
    "gru",
    "tcn",
    "tabicl",
    "xrfm",
    "novel_model",  # Placeholder slot for Phase 6
]


def _fmt_ci(val: float, lo: float, hi: float) -> str:
    if np.isnan(val):
        return ""
    if np.isnan(lo) or np.isnan(hi):
        return f"{val:.4f}"
    return f"{val:.4f} [{lo:.4f}, {hi:.4f}]"


def _load_checkpoints(cfg: Dict[str, Any]) -> pd.DataFrame:
    from src.utils import load_json

    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints_dir"])
    rows = []
    for p in sorted(ckpt_dir.glob("*.json")):
        if p.name.endswith("__xgb.json") or p.name.endswith("__features.json"):
            continue
        rec = load_json(p)
        if isinstance(rec, dict) and "job_id" in rec:
            rows.append(rec)
    return pd.DataFrame(rows)


def _save_table(df: pd.DataFrame, name: str, cfg: Dict[str, Any]) -> Path:
    from src.utils import save_csv

    repo_path = Path(cfg["resolved_paths"]["results_dir"]) / name
    drive_path = Path(cfg["resolved_paths"]["drive_results_dir"]) / name
    save_csv(df, repo_path, index=False)
    save_csv(df, drive_path, index=False)
    return repo_path


def _save_plot(fig: Any, name: str, cfg: Dict[str, Any]) -> Path:
    from src.utils import save_figure

    repo_path = Path(cfg["resolved_paths"]["results_dir"]) / name
    drive_path = Path(cfg["resolved_paths"]["drive_results_dir"]) / name
    save_figure(fig, repo_path)
    save_figure(fig, drive_path)
    return repo_path


def build_ablation_tables(
    cfg: Dict[str, Any],
    checkpoints: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    """Generate the 4 required CSV ablation tables in results/ (one row per model)."""
    ckpts = _load_checkpoints(cfg) if checkpoints is None else checkpoints.copy()
    horizons = list(cfg["data"]["horizons"])

    # Table 1: All models x 4 horizons on holdout (full features)
    t1_rows = []
    hold_full = (
        ckpts[
            (ckpts["split"] == "holdout")
            & (ckpts["feature_set"] == "full")
            & (~ckpts["drop_iculos"])
        ]
        if len(ckpts)
        else pd.DataFrame()
    )
    for model in MODEL_ORDER:
        row: Dict[str, Any] = {"model": model}
        if model == "novel_model":
            row["status"] = "TBD (Phase 6)"
            for h in horizons:
                row[f"auroc_H{h}"] = ""
                row[f"auprc_H{h}"] = ""
                row[f"sens80_H{h}"] = ""
                row[f"f1_H{h}"] = ""
            row["utility_H6"] = ""
            t1_rows.append(row)
            continue

        sub = hold_full[hold_full["model"] == model] if len(hold_full) else pd.DataFrame()
        row["status"] = "done" if len(sub) else "pending"
        for h in horizons:
            m = sub[sub["horizon"] == h]
            if len(m):
                r = m.iloc[0]
                row[f"auroc_H{h}"] = _fmt_ci(r["auroc"], r.get("auroc_lo", np.nan), r.get("auroc_hi", np.nan))
                row[f"auprc_H{h}"] = _fmt_ci(r["auprc"], r.get("auprc_lo", np.nan), r.get("auprc_hi", np.nan))
                row[f"sens80_H{h}"] = round(float(r["sens_at_80spec"]), 4)
                row[f"f1_H{h}"] = round(float(r["f1"]), 4)
                if h == 6:
                    row["utility_H6"] = (
                        round(float(r["physionet_utility"]), 4)
                        if "physionet_utility" in r and pd.notna(r["physionet_utility"])
                        else ""
                    )
            else:
                row[f"auroc_H{h}"] = ""
                row[f"auprc_H{h}"] = ""
                row[f"sens80_H{h}"] = ""
                row[f"f1_H{h}"] = ""
                if h == 6:
                    row["utility_H6"] = ""
        t1_rows.append(row)
    table1 = pd.DataFrame(t1_rows)
    _save_table(table1, "table1_models_by_horizon.csv", cfg)

    # Table 2: Base vs Full features on holdout (one row per model that has base & full runs)
    t2_rows = []
    hold = ckpts[(ckpts["split"] == "holdout") & (~ckpts["drop_iculos"])] if len(ckpts) else pd.DataFrame()
    models_t2 = [m for m in MODEL_ORDER if m == "novel_model" or (len(hold) and m in set(hold["model"]))]
    for model in models_t2:
        row = {"model": model}
        if model == "novel_model":
            for h in horizons:
                row[f"base_auroc_H{h}"] = ""
                row[f"full_auroc_H{h}"] = ""
                row[f"delta_auroc_H{h}"] = ""
            t2_rows.append(row)
            continue
        sub = hold[hold["model"] == model]
        for h in horizons:
            b = sub[(sub["feature_set"] == "base") & (sub["horizon"] == h)]
            f = sub[(sub["feature_set"] == "full") & (sub["horizon"] == h)]
            b_val = float(b["auroc"].iloc[0]) if len(b) else np.nan
            f_val = float(f["auroc"].iloc[0]) if len(f) else np.nan
            row[f"base_auroc_H{h}"] = round(b_val, 4) if np.isfinite(b_val) else ""
            row[f"full_auroc_H{h}"] = round(f_val, 4) if np.isfinite(f_val) else ""
            row[f"delta_auroc_H{h}"] = (
                round(f_val - b_val, 4) if np.isfinite(b_val) and np.isfinite(f_val) else ""
            )
        t2_rows.append(row)
    table2 = pd.DataFrame(t2_rows)
    _save_table(table2, "table2_base_vs_full.csv", cfg)

    # Table 3: Holdout vs Cross-Hospital (generalisation drop per model, full features)
    t3_rows = []
    full_only = (
        ckpts[(ckpts["feature_set"] == "full") & (~ckpts["drop_iculos"])]
        if len(ckpts)
        else pd.DataFrame()
    )
    for model in MODEL_ORDER:
        row = {"model": model}
        if model == "novel_model":
            for h in horizons:
                row[f"holdout_H{h}"] = ""
                row[f"cross_AB_H{h}"] = ""
                row[f"cross_BA_H{h}"] = ""
                row[f"drop_H{h}"] = ""
            t3_rows.append(row)
            continue
        sub = full_only[full_only["model"] == model] if len(full_only) else pd.DataFrame()
        for h in horizons:
            sh = sub[sub["horizon"] == h]
            ho = sh[sh["split"] == "holdout"]["auroc"]
            ab = sh[sh["split"] == "cross_A_to_B"]["auroc"]
            ba = sh[sh["split"] == "cross_B_to_A"]["auroc"]
            v_ho = float(ho.iloc[0]) if len(ho) else np.nan
            v_ab = float(ab.iloc[0]) if len(ab) else np.nan
            v_ba = float(ba.iloc[0]) if len(ba) else np.nan
            v_cross = float(np.nanmean([v_ab, v_ba])) if (np.isfinite(v_ab) or np.isfinite(v_ba)) else np.nan
            row[f"holdout_H{h}"] = round(v_ho, 4) if np.isfinite(v_ho) else ""
            row[f"cross_AB_H{h}"] = round(v_ab, 4) if np.isfinite(v_ab) else ""
            row[f"cross_BA_H{h}"] = round(v_ba, 4) if np.isfinite(v_ba) else ""
            row[f"drop_H{h}"] = (
                round(v_ho - v_cross, 4) if np.isfinite(v_ho) and np.isfinite(v_cross) else ""
            )
        t3_rows.append(row)
    table3 = pd.DataFrame(t3_rows)
    _save_table(table3, "table3_holdout_vs_cross_hospital.csv", cfg)

    # Table 4: Full features with vs without ICULOS on cross-hospital
    t4_rows = []
    cross_full = (
        ckpts[
            (ckpts["split"].isin(["cross_A_to_B", "cross_B_to_A"]))
            & (ckpts["feature_set"] == "full")
        ]
        if len(ckpts)
        else pd.DataFrame()
    )
    for model in MODEL_ORDER:
        row = {"model": model}
        if model == "novel_model":
            for h in horizons:
                row[f"with_ICULOS_H{h}"] = ""
                row[f"no_ICULOS_H{h}"] = ""
                row[f"delta_H{h}"] = ""
            t4_rows.append(row)
            continue
        sub = cross_full[cross_full["model"] == model] if len(cross_full) else pd.DataFrame()
        for h in horizons:
            sh = sub[sub["horizon"] == h]
            w_vals = sh[~sh["drop_iculos"]]["auroc"].to_numpy(dtype="float64")
            wo_vals = sh[sh["drop_iculos"]]["auroc"].to_numpy(dtype="float64")
            v_w = float(np.nanmean(w_vals)) if len(w_vals) else np.nan
            v_wo = float(np.nanmean(wo_vals)) if len(wo_vals) else np.nan
            row[f"with_ICULOS_H{h}"] = round(v_w, 4) if np.isfinite(v_w) else ""
            row[f"no_ICULOS_H{h}"] = round(v_wo, 4) if np.isfinite(v_wo) else ""
            row[f"delta_H{h}"] = (
                round(v_w - v_wo, 4) if np.isfinite(v_w) and np.isfinite(v_wo) else ""
            )
        t4_rows.append(row)
    table4 = pd.DataFrame(t4_rows)
    _save_table(table4, "table4_cross_hospital_iculos.csv", cfg)

    return {
        "table1_models_by_horizon": table1,
        "table2_base_vs_full": table2,
        "table3_holdout_vs_cross_hospital": table3,
        "table4_cross_hospital_iculos": table4,
    }


def generate_figures(
    cfg: Dict[str, Any],
    checkpoints: Optional[pd.DataFrame] = None,
    shap_horizon: int = 24,
    shap_max_rows: int = 2000,
) -> Dict[str, Path]:
    """Generate ROC curves, PR curves, model x horizon heatmap, and XGBoost SHAP summary."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    import xgboost as xgb

    from src.data import preprocess as pp_mod
    from src.data import splits as split_mod
    from src.utils import job_id, load_json

    ckpts = _load_checkpoints(cfg) if checkpoints is None else checkpoints.copy()
    horizons = list(cfg["data"]["horizons"])
    pred_dir = Path(cfg["resolved_paths"]["predictions_dir"])
    saved: Dict[str, Path] = {}

    # 1 & 2. ROC and PR curves on holdout (full features) across horizons
    for kind in ("roc", "pr"):
        fig, axes = plt.subplots(1, len(horizons), figsize=(4.5 * len(horizons), 4.2), squeeze=False)
        axes_flat = axes[0]
        any_curve = False
        for ax, h in zip(axes_flat, horizons):
            for model in [m for m in MODEL_ORDER if m != "novel_model"]:
                jid = job_id(model, "holdout", h, "full", False)
                ppath = pred_dir / f"{jid}.parquet"
                if not ppath.exists():
                    continue
                dfp = pd.read_parquet(ppath)
                te = dfp[dfp["role"] == "test"]
                y, p = te["y"].to_numpy(dtype=int), te["p"].to_numpy(dtype="float64")
                if len(np.unique(y)) < 2:
                    continue
                any_curve = True
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(y, p)
                    auc_val = roc_auc_score(y, p)
                    ax.plot(fpr, tpr, label=f"{model} ({auc_val:.3f})", linewidth=1.6)
                else:
                    prec, rec, _ = precision_recall_curve(y, p)
                    ap_val = average_precision_score(y, p)
                    ax.plot(rec, prec, label=f"{model} ({ap_val:.3f})", linewidth=1.6)
            if kind == "roc":
                ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
            else:
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
            ax.set_title(f"{h}h Horizon")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, loc="lower right" if kind == "roc" else "upper right")
            ax.grid(alpha=0.25)
        fig.suptitle(
            "Holdout ROC Curves (Full Features)" if kind == "roc" else "Holdout PR Curves (Full Features)",
            fontsize=13,
        )
        fig.tight_layout()
        if any_curve:
            fname = "fig_roc_curves.png" if kind == "roc" else "fig_pr_curves.png"
            saved[kind] = _save_plot(fig, fname, cfg)
        plt.close(fig)

    # 3. Model x Horizon AUROC heatmap (holdout, full features)
    if len(ckpts):
        hf = ckpts[
            (ckpts["split"] == "holdout") & (ckpts["feature_set"] == "full") & (~ckpts["drop_iculos"])
        ]
        if len(hf):
            piv = hf.pivot(index="model", columns="horizon", values="auroc")
            ordered_idx = [m for m in MODEL_ORDER if m in piv.index]
            piv = piv.reindex(index=ordered_idx, columns=[h for h in horizons if h in piv.columns])
            fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.55 * len(piv) + 1.5)))
            sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.5, vmax=1.0, ax=ax)
            ax.set_title("Holdout AUROC Heatmap (Model x Horizon, Full Features)")
            ax.set_xlabel("Prediction Horizon (hours)")
            ax.set_ylabel("Model")
            fig.tight_layout()
            saved["heatmap"] = _save_plot(fig, "fig_results_heatmap.png", cfg)
            plt.close(fig)

    # 4. SHAP feature importance for best tree model (XGBoost on holdout full)
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints_dir"])
    jid_xgb = job_id("xgboost", "holdout", shap_horizon, "full", False)
    xgb_model_path = ckpt_dir / f"{jid_xgb}__xgb.json"
    xgb_feat_path = ckpt_dir / f"{jid_xgb}__features.json"
    if xgb_model_path.exists() and xgb_feat_path.exists():
        proc_dir = Path(cfg["resolved_paths"]["processed_dir"])
        full_df = pd.read_parquet(proc_dir / "features_full.parquet")
        splits = split_mod.load_splits(proc_dir / "splits.json")
        sd = split_mod.get_split_dict(splits, "holdout")
        roles = split_mod.get_split_roles(full_df, splits, "holdout")

        sp = pp_mod.SplitPreprocessor(cfg, feature_set="full", drop_iculos=False, scale=True)
        sp.fit(full_df.loc[roles == "train"], allowed_train_ids=set(sd["train"]))
        X_test, feat_names = sp.transform(full_df.loc[roles == "test"])

        saved_meta = load_json(xgb_feat_path)
        if saved_meta and "feature_names" in saved_meta:
            feat_names = saved_meta["feature_names"]

        rng = np.random.default_rng(int(cfg["project"]["seed"]))
        if len(X_test) > shap_max_rows:
            pick = np.sort(rng.choice(len(X_test), shap_max_rows, replace=False))
            X_sub = X_test[pick]
        else:
            X_sub = X_test

        booster = xgb.Booster()
        booster.load_model(str(xgb_model_path))
        # Exact TreeSHAP contributions via shap.TreeExplainer, with XGBoost native fallback
        try:
            import shap

            explainer = shap.TreeExplainer(booster)
            shap_vals = explainer.shap_values(X_sub)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[-1]
        except Exception:
            dmat = xgb.DMatrix(X_sub, feature_names=feat_names)
            shap_vals = booster.predict(dmat, pred_contribs=True)[:, :-1]

        mean_abs = np.abs(shap_vals).mean(axis=0)
        top_k = min(20, len(feat_names))
        top_idx = np.argsort(mean_abs)[-top_k:]

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(range(top_k), mean_abs[top_idx], color="#2b6cb0")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels([feat_names[i] for i in top_idx], fontsize=9)
        ax.set_xlabel("Mean |SHAP value| (log-odds impact)")
        ax.set_title(f"Top {top_k} Features by TreeSHAP — XGBoost (Holdout, {shap_horizon}h)")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        saved["shap"] = _save_plot(fig, "fig_shap_xgboost.png", cfg)
        plt.close(fig)

    return saved

