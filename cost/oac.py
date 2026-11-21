"""Onset-Aware Cost (OAC): per-row training targets and weights for early sepsis warning.

d = hours until onset (onset_hour - ICULOS) for rows of septic patients, NaN otherwise;
H = prediction horizon. The hard label is 1 when 0 < d <= H.

(a) onset-time weighting: positive rows get weight 1 + beta * d / H, so an early warning
    (large d) counts more than a late one.
(b) boundary soft labels: rows with H < d <= H + M get the target exp(-(d - H) / tau)
    instead of 0; every other row keeps its hard 0/1 target.
(c) patient balancing: each row's weight is multiplied by
    mean_rows_per_patient / rows_of_this_patient, so every patient counts the same.
The weights are renormalised to mean 1 over the training rows. Everything is computed
from the training rows only (their patients are checked against the split).
"""
import numpy as np

from data_preprocessing import config
from novel_preprocessing import n07_fitted_transforms as n07

PARTS = {"oac_a": ["a"], "oac_b": ["b"], "oac_c": ["c"], "oac_full": ["a", "b", "c"]}


def lead_hours(onset_hour, iculos):
    """Hours until onset; NaN for patients who never become septic."""
    return np.asarray(onset_hour, dtype="float64") - np.asarray(iculos, dtype="float64")


def hard_labels(d, horizon):
    d = np.asarray(d, dtype="float64")
    return ((d > 0) & (d <= horizon)).astype("float32")


def soft_targets(d, horizon, margin=None, tau=None):
    """(b): exp(-(d - H) / tau) for H < d <= H + M, the hard label elsewhere."""
    margin = config.OAC_MARGIN if margin is None else margin
    tau = config.OAC_TAU if tau is None else tau
    d = np.asarray(d, dtype="float64")
    target = hard_labels(d, horizon).astype("float64")
    boundary = (d > horizon) & (d <= horizon + margin)
    target[boundary] = np.exp(-(d[boundary] - horizon) / tau)
    return target.astype("float32")


def onset_weights(d, horizon, beta=None):
    """(a): 1 + beta * d / H for positive rows, 1 for the others."""
    beta = config.OAC_BETA if beta is None else beta
    d = np.asarray(d, dtype="float64")
    weight = np.ones(len(d))
    positive = hard_labels(d, horizon) == 1
    weight[positive] = 1 + beta * d[positive] / horizon
    return weight


def patient_weights(patient_ids):
    """(c): mean rows per patient / rows of this patient."""
    codes, counts = np.unique(np.asarray(patient_ids), return_inverse=True, return_counts=True)[1:]
    return counts.mean() / counts[codes]


def oac(train_meta, horizon, parts=("a", "b", "c"), key=("MODEL", 42, 0)):
    """Targets and weights for the training rows (a DataFrame with patient_id, ICULOS, onset_hour).

    Only training patients are accepted. Returns (target, weight), weight with mean 1.
    """
    ids = train_meta["patient_id"].to_numpy()
    n07.assert_train_only(ids, key, "OAC weights")
    d = lead_hours(train_meta["onset_hour"], train_meta["ICULOS"])
    target = soft_targets(d, horizon) if "b" in parts else hard_labels(d, horizon)
    weight = np.ones(len(d))
    if "a" in parts:
        weight *= onset_weights(d, horizon)
    if "c" in parts:
        weight *= patient_weights(ids)
    weight = weight / weight.mean()
    return target.astype("float32"), weight.astype("float32")
