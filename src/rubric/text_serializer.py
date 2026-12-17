"""Strictly causal structured-to-text serializer for pre-onset ICU patient hours.

Every generated clinical text note uses ONLY stateless/causal features already available
at or before hour t (no patient_id, hospital, SepsisLabel, onset_hour, ever_septic, or
future horizon labels are ever read).
"""

import math
from typing import Any, Dict, List

import pandas as pd

# Columns that must NEVER enter clinical text prompts
FORBIDDEN_TEXT_COLS = {
    "patient_id",
    "hospital",
    "SepsisLabel",
    "onset_hour",
    "ever_septic",
    "label_6",
    "label_12",
    "label_24",
    "label_48",
    "role",
    "y",
    "p",
}

KEY_VITALS: List[str] = ["HR", "SBP", "MAP", "DBP", "Resp", "Temp", "O2Sat"]
KEY_LABS: List[str] = [
    "Lactate",
    "WBC",
    "Creatinine",
    "Platelets",
    "Bilirubin_total",
    "BUN",
    "Glucose",
    "pH",
    "PaCO2",
    "FiO2",
    "Hgb",
    "Potassium",
    "HCO3",
    "BaseExcess",
]


def _is_finite(val: Any) -> bool:
    if val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt_num(val: Any, decimals: int = 1) -> str:
    f = float(val)
    if decimals == 0:
        return f"{round(f):.0f}"
    return f"{f:.{decimals}f}"


def _signed_num(val: Any, decimals: int = 1) -> str:
    f = float(val)
    sign = "+" if f >= 0 else ""
    return f"{sign}{f:.{decimals}f}"


def _pick_first_finite(row: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in row and _is_finite(row[k]):
            return float(row[k])
    return None


def serialize_row(row: Dict[str, Any]) -> str:
    """Convert one pre-onset ICU hour feature dict into a concise causal clinical note."""
    # Guard: strip forbidden columns even if passed directly to serialize_row
    safe = {k: v for k, v in row.items() if k not in FORBIDDEN_TEXT_COLS}

    # 1. Demographics & ICU context
    age = _pick_first_finite(safe, "Age")
    gender = _pick_first_finite(safe, "Gender")
    if gender is None:
        sex_str = "unknown sex"
    elif gender >= 0.5:
        sex_str = "male"
    else:
        sex_str = "female"

    if _pick_first_finite(safe, "ICU_MICU") == 1.0:
        icu_str = "MICU"
    elif _pick_first_finite(safe, "ICU_SICU") == 1.0:
        icu_str = "SICU"
    else:
        icu_str = "ICU"

    iculos = _pick_first_finite(safe, "ICULOS")
    adm = _pick_first_finite(safe, "HospAdmTime")

    demo_parts = [f"Patient: {sex_str}"]
    if age is not None:
        demo_parts.append(f"age {_fmt_num(age, 0)}")
    demo_parts.append(f"unit {icu_str}")
    if iculos is not None:
        demo_parts.append(f"ICU hour {_fmt_num(iculos, 0)}")
    if adm is not None:
        demo_parts.append(f"pre-ICU stay {_fmt_num(abs(adm), 1)}h")
    header = ", ".join(demo_parts) + "."

    # 2. Current vitals, deviations from patient's own baseline, and 6h causal trends
    vital_parts: List[str] = []
    for v in KEY_VITALS:
        cur = _pick_first_finite(safe, f"{v}_last", v)
        if cur is None:
            continue
        dec = 1 if v == "Temp" else 0
        details: List[str] = []
        dev = _pick_first_finite(safe, f"{v}_dev")
        if dev is not None:
            details.append(f"dev {_signed_num(dev, dec)}")
        mean6 = _pick_first_finite(safe, f"{v}_w6_mean")
        if mean6 is not None:
            details.append(f"6h avg {_fmt_num(mean6, dec)}")
        slope6 = _pick_first_finite(safe, f"{v}_w6_slope")
        if slope6 is not None and abs(slope6) >= 0.05:
            details.append(f"slope {_signed_num(slope6, 2)}/h")
        if details:
            vital_parts.append(f"{v} {_fmt_num(cur, dec)} ({', '.join(details)})")
        else:
            vital_parts.append(f"{v} {_fmt_num(cur, dec)}")

    vitals_str = "Vitals: " + ("; ".join(vital_parts) if vital_parts else "none recorded") + "."

    # 3. Clinical acuity scores
    score_parts: List[str] = []
    sofa = _pick_first_finite(safe, "sofa")
    if sofa is not None:
        d_sofa = _pick_first_finite(safe, "delta_sofa")
        if d_sofa is not None:
            score_parts.append(f"SOFA {_fmt_num(sofa, 0)} (delta {_signed_num(d_sofa, 0)})")
        else:
            score_parts.append(f"SOFA {_fmt_num(sofa, 0)}")
    for col, label, dec in [
        ("qsofa", "qSOFA", 0),
        ("sirs", "SIRS", 0),
        ("shock_index", "shock index", 2),
        ("sf_ratio", "SpO2/FiO2", 0),
        ("pulse_pressure", "pulse pressure", 0),
        ("bun_creatinine", "BUN/Cr", 1),
    ]:
        val = _pick_first_finite(safe, col)
        if val is not None:
            score_parts.append(f"{label} {_fmt_num(val, dec)}")
    scores_str = "Scores: " + (", ".join(score_parts) if score_parts else "unavailable") + "."

    # 4. Labs & measurement recency (only include labs actually observed up to hour t)
    lab_parts: List[str] = []
    for lab in KEY_LABS:
        ever = _pick_first_finite(safe, f"{lab}_ever")
        val = _pick_first_finite(safe, f"{lab}_last", lab)
        if val is None or (ever is not None and ever < 0.5):
            continue
        dec = 2 if lab in ("Creatinine", "Bilirubin_total", "pH", "FiO2", "Lactate") else 1
        hsince = _pick_first_finite(safe, f"{lab}_hsince")
        dev = _pick_first_finite(safe, f"{lab}_dev")
        meta_bits: List[str] = []
        if hsince is not None:
            meta_bits.append(f"{_fmt_num(hsince, 0)}h ago")
        if dev is not None and abs(dev) >= 0.05:
            meta_bits.append(f"dev {_signed_num(dev, dec)}")
        if meta_bits:
            lab_parts.append(f"{lab} {_fmt_num(val, dec)} ({', '.join(meta_bits)})")
        else:
            lab_parts.append(f"{lab} {_fmt_num(val, dec)}")
    labs_str = "Labs: " + (", ".join(lab_parts) if lab_parts else "none measured yet") + "."

    return f"{header} {vitals_str} {scores_str} {labs_str}"


def serialize_dataframe(df: pd.DataFrame) -> List[str]:
    """Serialize all rows of a causal feature DataFrame into clinical text notes."""
    allowed_cols = [c for c in df.columns if c not in FORBIDDEN_TEXT_COLS]
    if not allowed_cols:
        return [serialize_row({}) for _ in range(len(df))]

    sub = df[allowed_cols]
    cols = list(sub.columns)
    return [serialize_row(dict(zip(cols, row))) for row in sub.itertuples(index=False, name=None)]
