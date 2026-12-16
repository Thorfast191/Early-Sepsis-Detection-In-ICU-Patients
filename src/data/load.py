"""Load raw PhysioNet 2019 ICU data, deduplicate, and build the hourly patient grid."""

import os
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

SET_FOLDERS = {"training_setA": "A", "training_setB": "B"}
DOWNLOAD_THREADS = 32
KEYS = ["patient_id", "hospital", "ICULOS"]


def find_hospital(path: str) -> Optional[str]:
    """Return 'A' or 'B' if path is inside training_setA/B, else None."""
    folders = path.replace("\\", "/").split("/")[:-1]
    for folder_name, hospital in SET_FOLDERS.items():
        if folder_name in folders:
            return hospital
    return None


def _fetch(url: str) -> bytes:
    """Download one URL with basic retries."""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def download_files_into_zip(fallback_url: str, raw_zip: Path, tmp_dir: Path) -> None:
    """Download all .psv files in parallel and write directly into one zip archive."""
    jobs = []
    for folder in SET_FOLDERS:
        folder_url = fallback_url + folder + "/"
        html = _fetch(folder_url).decode("utf-8")
        names = sorted(set(re.findall(r'href="(p\d+\.psv)"', html)))
        for name in names:
            jobs.append((folder_url + name, f"{folder}/{name}"))

    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_zip.parent.mkdir(parents=True, exist_ok=True)
    part_zip = tmp_dir / "download.zip.part"

    with zipfile.ZipFile(part_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as pool:
            futures = {pool.submit(_fetch, url): arc for url, arc in jobs}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading .psv"):
                zf.writestr(futures[fut], fut.result())

    shutil.move(str(part_zip), str(raw_zip))


def download_zip(cfg: Dict[str, Any]) -> Path:
    """Ensure the raw PhysioNet 2019 zip exists on Drive, downloading once if absent."""
    raw_zip = Path(cfg["resolved_paths"]["raw_zip"])
    if raw_zip.exists() and zipfile.is_zipfile(raw_zip):
        return raw_zip

    raw_zip.parent.mkdir(parents=True, exist_ok=True)
    zip_url = cfg["data"]["zip_url"]
    try:
        subprocess.run(["wget", "-q", "-O", str(raw_zip), zip_url], check=True)
    except Exception:
        pass

    if raw_zip.exists() and zipfile.is_zipfile(raw_zip):
        return raw_zip
    if raw_zip.exists():
        raw_zip.unlink()

    tmp_dir = Path("/content/tmp_raw") if os.path.exists("/content") else raw_zip.parent / "tmp_raw"
    download_files_into_zip(cfg["data"]["fallback_url"], raw_zip, tmp_dir)
    return raw_zip


def read_zip(zip_path: str | Path) -> pd.DataFrame:
    """Read all hospital A and B patient .psv files from the zip into one DataFrame."""
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        members = []
        for name in zf.namelist():
            hospital = find_hospital(name)
            if name.endswith(".psv") and hospital is not None:
                members.append((name, hospital))
        members.sort()

        for name, hospital in tqdm(members, desc="Reading .psv files"):
            with zf.open(name) as f:
                patient = pd.read_csv(f, sep="|")
            patient["patient_id"] = os.path.basename(name).replace(".psv", "")
            patient["hospital"] = hospital
            frames.append(patient)

    df = pd.concat(frames, ignore_index=True)
    for col in df.columns:
        if df[col].dtype == "float64":
            df[col] = df[col].astype("float32")
    return df


def deduplicate(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows and return (deduplicated_df, n_removed)."""
    before = len(df)
    nodup = df.drop_duplicates().reset_index(drop=True)
    return nodup, before - len(nodup)


def load_raw_data(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Download if needed, read raw zip, and deduplicate."""
    zip_path = download_zip(cfg)
    raw = read_zip(zip_path)
    raw_rows = len(raw)
    nodup, n_dups = deduplicate(raw)
    stats = {
        "raw_rows": raw_rows,
        "duplicate_rows_removed": n_dups,
        "nodup_rows": len(nodup),
        "raw_patients": int(nodup["patient_id"].nunique()),
    }
    return nodup, stats


def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: hospital, first hour, clinical onset hour, exclusion flags."""
    g = df.groupby("patient_id")
    table = pd.DataFrame(
        {
            "hospital": g["hospital"].first(),
            "first_hour": g["ICULOS"].min(),
        }
    )
    first_label = df[df["SepsisLabel"] == 1].groupby("patient_id")["ICULOS"].min()
    table["first_label_hour"] = first_label.reindex(table.index)
    # PhysioNet 2019 shifts SepsisLabel to 1 six hours before clinical onset
    table["onset_hour"] = table["first_label_hour"] + 6
    table["ever_septic"] = table["onset_hour"].notna().astype(int)

    # Exclude patients already septic on arrival (first row already labelled) or onset <= 6
    table["excl_onset_le6"] = table["onset_hour"] <= 6
    table["excl_septic_on_arrival"] = table["first_label_hour"] == table["first_hour"]
    table["excluded"] = table["excl_onset_le6"] | table["excl_septic_on_arrival"]
    return table


def selected_patients(
    table: pd.DataFrame,
    quick_mode: bool = False,
    quick_n_patients: int = 4000,
    seed: int = 42,
) -> np.ndarray:
    """Return sorted included patient IDs (or a stratified subset in QUICK_MODE)."""
    kept = table[~table["excluded"]]
    if not quick_mode or len(kept) <= quick_n_patients:
        return np.array(sorted(kept.index))

    strata = kept["ever_septic"].astype(str) + "_" + kept["hospital"].astype(str)
    frac = quick_n_patients / len(kept)
    sample = kept.groupby(strata, group_keys=False).sample(frac=frac, random_state=seed)
    return np.array(sorted(sample.index))


def prepare_grid(
    df: pd.DataFrame,
    patient_ids: Iterable[str],
    vitals_core: Iterable[str],
    measured_cols: Iterable[str],
) -> pd.DataFrame:
    """Filter to selected patients, sort causally, and flag/null all-vitals-missing rows.

    Rows where all core vitals are missing stay on the grid as time placeholders (with
    measurements set to NaN) so rolling windows keep correct hourly spacing, and are
    dropped when restricting to labelled rows.
    """
    vitals_core = list(vitals_core)
    measured_cols = [c for c in measured_cols if c in df.columns]

    grid = df[df["patient_id"].isin(set(patient_ids))].copy()
    grid = grid.sort_values(["patient_id", "ICULOS"], kind="stable").reset_index(drop=True)

    all_vitals_missing = grid[vitals_core].isna().all(axis=1)
    if measured_cols:
        grid.loc[all_vitals_missing, measured_cols] = np.nan
    grid["row_kept"] = ~all_vitals_missing
    return grid


def positions(grid: pd.DataFrame) -> np.ndarray:
    """Zero-based row index inside each patient stay."""
    return grid.groupby("patient_id", sort=False).cumcount().to_numpy()


def restrict(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Align feature rows with the labelled (pre-onset, kept) row index."""
    out = features.loc[labels.index]
    assert out.index.equals(labels.index), "Feature rows do not align with labels"
    return out
