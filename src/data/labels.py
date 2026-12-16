"""Multi-horizon sepsis labels (6, 12, 24, 48 h) with post-onset row removal."""

from typing import Dict, Iterable, List, Tuple

import pandas as pd


def label_col(horizon: int) -> str:
    return f"label_{horizon}"


def make_labels(
    grid: pd.DataFrame,
    pt_table: pd.DataFrame,
    horizons: Iterable[int] = (6, 12, 24, 48),
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Build causal multi-horizon labels on kept pre-onset ICU rows.

    - Drops rows where all core vitals were missing (`row_kept == False`).
    - Drops rows at or after clinical sepsis onset (`ICULOS >= onset_hour`).
    - Sets `label_H = 1` iff `0 < onset_hour - ICULOS <= H`.
    """
    horizons = list(horizons)
    n_all_vitals_missing = int((~grid["row_kept"]).sum())
    df = grid.loc[grid["row_kept"], ["patient_id", "hospital", "ICULOS", "SepsisLabel"]].copy()

    df["onset_hour"] = df["patient_id"].map(pt_table["onset_hour"]).astype("float32")
    df["ever_septic"] = df["patient_id"].map(pt_table["ever_septic"]).astype("int8")

    # Drop rows at or after clinical onset
    before_onset = df["onset_hour"].isna() | (df["ICULOS"] < df["onset_hour"])
    n_post_onset = int((~before_onset).sum())
    df = df.loc[before_onset].copy()

    lead = df["onset_hour"] - df["ICULOS"]
    for h in horizons:
        df[label_col(h)] = ((lead > 0) & (lead <= h)).astype("int8")
    df["SepsisLabel"] = df["SepsisLabel"].astype("int8")

    stats = {
        "rows_dropped_all_vitals_missing": n_all_vitals_missing,
        "rows_dropped_at_or_after_onset": n_post_onset,
        "final_rows": len(df),
        "final_patients": int(df["patient_id"].nunique()),
        "septic_patients": int(df.groupby("patient_id")["ever_septic"].max().sum()),
        "excluded_septic_on_arrival": int(pt_table["excl_septic_on_arrival"].sum()),
        "excluded_onset_le6": int(pt_table["excl_onset_le6"].sum()),
        "excluded_total": int(pt_table["excluded"].sum()),
    }
    return df, stats


def balance_table(labels: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    """Summarize row-level and patient-level positive rates per prediction horizon."""
    rows = []
    for h in horizons:
        col = label_col(h)
        patient_pos = labels.groupby("patient_id")[col].max()
        rows.append(
            {
                "horizon_h": h,
                "rows": len(labels),
                "pos_rows": int(labels[col].sum()),
                "row_pos_pct": round(float(labels[col].mean() * 100), 2),
                "patients": len(patient_pos),
                "pos_patients": int(patient_pos.sum()),
                "patient_pos_pct": round(float(patient_pos.mean() * 100), 2),
            }
        )
    return pd.DataFrame(rows)
