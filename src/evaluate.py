"""Evaluation metrics, patient-level bootstrap 95% CIs, and official PhysioNet 2019 utility."""

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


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

    y_bool = y.astype(bool)
    pred_spec = p >= thr_spec
    pred_f1 = p >= thr_f1
    tp_spec_mask = (pred_spec & y_bool).astype("float64")
    pos_mask = y_bool.astype("float64")
    tp_f1_mask = (pred_f1 & y_bool).astype("float64")
    fp_f1_mask = (pred_f1 & ~y_bool).astype("float64")
    fn_f1_mask = (~pred_f1 & y_bool).astype("float64")

    sorter = _SortedScores(y, p.astype("float64"))
    reps: Dict[str, list] = {"auroc": [], "auprc": [], "sens_at_80spec": [], "f1": []}

    for start in range(0, n_bootstrap, chunk_size):
        b = min(chunk_size, n_bootstrap - start)
        draws = rng.integers(0, n_patients, size=(b, n_patients))
        counts = np.stack([np.bincount(d, minlength=n_patients) for d in draws])
        w = counts[:, codes].astype("float64")

        auroc_b, auprc_b = sorter.auc_auprc(w)
        with np.errstate(invalid="ignore", divide="ignore"):
            sens_b = (w @ tp_spec_mask) / (w @ pos_mask)
            tp_f1 = w @ tp_f1_mask
            fp_f1 = w @ fp_f1_mask
            fn_f1 = w @ fn_f1_mask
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
    is_quick = bool(cfg["project"]["quick_mode"])
    n_boot = int(
        cfg["evaluation"]["quick_n_bootstrap"] if is_quick else cfg["evaluation"]["n_bootstrap"]
    )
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

    # Official PhysioNet 2019 utility at the 6 h horizon (using F1-optimal val threshold)
    if int(horizon) == 6 and "SepsisLabel" in test_df.columns:
        util_frame = test_df[["patient_id", "ICULOS", "SepsisLabel"]].copy()
        util_frame["alarm"] = alarm_f1
        metrics["physionet_utility"] = normalized_utility(util_frame)

    return metrics
