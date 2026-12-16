"""Synthetic PhysioNet-2019-like ICU dataset generator for fast offline tests."""

from typing import Dict, Any

import numpy as np
import pandas as pd

from src.utils import load_config


def make_synthetic_icu(
    n_patients: int = 80,
    min_hours: int = 18,
    max_hours: int = 60,
    seed: int = 123,
) -> pd.DataFrame:
    """Create a realistic synthetic ICU table matching PhysioNet 2019 schema.

    Includes:
    - Both hospitals A and B with subtle hospital-specific lab rates & Calcium/SaO2 regimes
    - Septic patients (with clinical onset >= 14h), non-septic patients, and
      4 septic-on-arrival patients (first row already SepsisLabel == 1) to verify exclusion
    - Some rows where all core vitals are missing
    - Exact duplicate rows to verify deduplication
    """
    rng = np.random.default_rng(seed)
    cfg = load_config(allow_local_fallback=True)
    vitals_all = cfg["data"]["vitals_all"]
    labs = cfg["data"]["labs"]

    frames = []
    for i in range(n_patients):
        pid = f"p{i + 1:06d}"
        hospital = "A" if i % 2 == 0 else "B"
        n_h = int(rng.integers(min_hours, max_hours + 1))
        hours = np.arange(1, n_h + 1, dtype=np.float32)

        row: Dict[str, Any] = {
            "patient_id": [pid] * n_h,
            "hospital": [hospital] * n_h,
            "ICULOS": hours,
            "Age": np.full(n_h, float(rng.integers(25, 88)), dtype=np.float32),
            "Gender": np.full(n_h, float(rng.integers(0, 2)), dtype=np.float32),
            "Unit1": np.full(n_h, 1.0 if i % 3 == 0 else 0.0, dtype=np.float32),
            "Unit2": np.full(n_h, 1.0 if i % 3 == 1 else 0.0, dtype=np.float32),
            "HospAdmTime": np.full(n_h, -float(rng.uniform(0.1, 48.0)), dtype=np.float32),
        }

        # Core vitals
        row["HR"] = rng.normal(85, 14, n_h).astype(np.float32)
        row["O2Sat"] = np.clip(rng.normal(97, 2.5, n_h), 75, 100).astype(np.float32)
        row["Temp"] = rng.normal(37.0, 0.7, n_h).astype(np.float32)
        row["SBP"] = rng.normal(120, 18, n_h).astype(np.float32)
        row["MAP"] = rng.normal(82, 12, n_h).astype(np.float32)
        row["DBP"] = rng.normal(68, 10, n_h).astype(np.float32)
        row["Resp"] = rng.normal(18, 4, n_h).astype(np.float32)
        row["EtCO2"] = np.where(rng.random(n_h) < 0.05, rng.normal(35, 5, n_h), np.nan).astype(np.float32)

        # Labs (sparse)
        for lab in labs:
            rate = 0.25 if lab in ("Glucose", "Lactate", "WBC", "Creatinine", "Platelets", "BUN", "FiO2") else 0.08
            vals = np.abs(rng.normal(10.0, 3.0, n_h)).astype(np.float32)
            if lab == "FiO2":
                vals = np.clip(rng.normal(0.4, 0.15, n_h), 0.21, 1.0).astype(np.float32)
            elif lab == "Calcium":
                # Hospital B often logs ionized calcium (< 2.0)
                vals = (
                    rng.normal(1.2, 0.15, n_h) if hospital == "B" else rng.normal(8.8, 0.6, n_h)
                ).astype(np.float32)
            elif lab == "SaO2":
                vals = (
                    rng.normal(72.0, 6.0, n_h) if hospital == "A" and i % 4 == 0 else rng.normal(96.0, 2.0, n_h)
                ).astype(np.float32)
            elif lab == "Platelets":
                vals = np.clip(rng.normal(180, 60, n_h), 20, 450).astype(np.float32)
            elif lab == "Bilirubin_total":
                vals = np.clip(rng.normal(1.1, 0.8, n_h), 0.2, 12.0).astype(np.float32)
            elif lab == "Creatinine":
                vals = np.clip(rng.normal(1.2, 0.6, n_h), 0.4, 6.0).astype(np.float32)
            elif lab == "WBC":
                vals = np.clip(rng.normal(10.5, 4.0, n_h), 2.0, 30.0).astype(np.float32)
            elif lab == "PaCO2":
                vals = np.clip(rng.normal(38.0, 6.0, n_h), 20.0, 65.0).astype(np.float32)
            row[lab] = np.where(rng.random(n_h) < rate, vals, np.nan).astype(np.float32)

        # SepsisLabel
        sepsis = np.zeros(n_h, dtype=np.int8)
        if i < 4:
            # Septic on arrival -> must be excluded (2 from A, 2 from B)
            sepsis[:] = 1
        elif (i // 2) % 3 == 0:
            # ~1/3 of patients in BOTH hospital A and hospital B become septic
            first_lbl_idx = max(8, n_h - 10)
            sepsis[first_lbl_idx:] = 1
            # Give a weak clinical signal before onset so models learn > 0.5 AUROC
            start_sig = max(0, first_lbl_idx - 12)
            row["HR"][start_sig:] += 18.0
            row["Resp"][start_sig:] += 5.0
            row["Temp"][start_sig:] += 1.2
            row["SBP"][start_sig:] -= 18.0
        row["SepsisLabel"] = sepsis

        pdf = pd.DataFrame(row)
        # Blank out all core vitals on one middle hour for a few patients
        if i % 10 == 5 and n_h > 6:
            pdf.loc[3, cfg["data"]["vitals_core"]] = np.nan
        frames.append(pdf)

    df = pd.concat(frames, ignore_index=True)
    # Append 2 exact duplicate rows to test deduplication
    df = pd.concat([df, df.iloc[:2]], ignore_index=True)
    return df
