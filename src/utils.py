"""Configuration loading, paths, seeding, logging, and atomic checkpoint I/O."""

import glob
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import psutil
import yaml

if sys.platform == "darwin":
    # On macOS, loading xgboost before torch avoids an OpenMP runtime deadlock.
    try:
        import xgboost  # noqa: F401
    except ImportError:
        pass

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_DIR / "configs" / "config.yaml"
DRIVE_ENV = "SEPSIS_DRIVE_ROOT"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a concise logger for scripts and notebooks."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("sepsis")


def set_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def in_colab() -> bool:
    """Return True when running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content")


def find_drive_root(allow_local_fallback: bool = False) -> Path:
    """Locate Google Drive root (env var -> Colab mount -> Mac Drive app)."""
    env_val = os.environ.get(DRIVE_ENV)
    if env_val:
        root = Path(env_val).expanduser()
        if not root.exists():
            raise FileNotFoundError(f"{DRIVE_ENV} points to missing directory: {root}")
        return root

    if in_colab():
        colab_root = Path("/content/drive/MyDrive")
        if colab_root.is_dir():
            return colab_root
        raise RuntimeError(
            "Google Drive is not mounted. Run:\n"
            "  from google.colab import drive; drive.mount('/content/drive')"
        )

    mac_matches = sorted(
        glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/My Drive"))
    )
    if len(mac_matches) == 1:
        return Path(mac_matches[0])

    if allow_local_fallback:
        fallback = REPO_DIR / "data"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    raise RuntimeError(
        f"Could not auto-detect Google Drive. Set {DRIVE_ENV}=/path/to/MyDrive."
    )


def load_config(
    config_path: Optional[str | Path] = None,
    storage_root: Optional[str | Path] = None,
    allow_local_fallback: bool = False,
) -> Dict[str, Any]:
    """Load configs/config.yaml and attach resolved storage paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if storage_root is not None:
        base_storage = Path(storage_root)
    else:
        drive_root = find_drive_root(allow_local_fallback=allow_local_fallback)
        base_storage = drive_root / cfg["project"]["drive_folder"]

    paths = cfg["paths"]
    resolved = {
        "repo_dir": str(REPO_DIR),
        "storage_dir": str(base_storage),
        "raw_zip": str(base_storage / paths["raw_zip"]),
        "processed_dir": str(base_storage / paths["processed_dir"]),
        "checkpoints_dir": str(base_storage / paths["checkpoints_dir"]),
        "predictions_dir": str(base_storage / paths["predictions_dir"]),
        "results_dir": str(REPO_DIR / paths["results_dir"]),
        "drive_results_dir": str(base_storage / paths["results_dir"]),
    }
    cfg["resolved_paths"] = resolved
    return cfg


def autotune_runtime_cfg(
    cfg: Dict[str, Any],
    inplace: bool = False,
    cpus: Optional[int] = None,
    ram_gib: Optional[float] = None,
) -> Dict[str, Any]:
    """Scale CPU worker counts (e.g. random_forest.n_jobs) for high-memory Colab VMs."""
    n_cpus = int(cpus if cpus is not None else (os.cpu_count() or 2))
    avail_ram = float(
        ram_gib if ram_gib is not None else psutil.virtual_memory().total / (1024**3)
    )
    rf_n_jobs = max(2, n_cpus - 2) if (avail_ram >= 32.0 and n_cpus >= 4) else 2

    if inplace:
        out = cfg
    else:
        out = dict(cfg)
        out["models"] = dict(cfg["models"])
        out["models"]["random_forest"] = dict(cfg["models"]["random_forest"])

    out["models"]["random_forest"]["n_jobs"] = int(rf_n_jobs)
    out["runtime_autotune"] = {
        "cpus": n_cpus,
        "ram_gib": round(avail_ram, 1),
        "rf_n_jobs": int(rf_n_jobs),
    }
    return out


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Create storage directories if they do not exist."""
    rp = cfg["resolved_paths"]
    for key in [
        "processed_dir",
        "checkpoints_dir",
        "predictions_dir",
        "results_dir",
        "drive_results_dir",
    ]:
        Path(rp[key]).mkdir(parents=True, exist_ok=True)
    Path(rp["raw_zip"]).parent.mkdir(parents=True, exist_ok=True)


# ---- Atomic file I/O (safe against Colab disconnects and Drive sync) ----


def atomic_write(path: str | Path, writer: Callable[[Path], None]) -> None:
    """Write to <path>.tmp and atomically rename into place."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        writer(tmp)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_parquet(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    atomic_write(path, lambda tmp: df.to_parquet(tmp, index=index))


def save_csv(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    atomic_write(path, lambda tmp: df.to_csv(tmp, **kwargs))


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    def _write(tmp: Path) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=indent, default=str)

    atomic_write(path, _write)


def load_json(path: str | Path, default: Any = None) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def save_text(text: str, path: str | Path) -> None:
    def _write(tmp: Path) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)

    atomic_write(path, _write)


def save_figure(fig: Any, path: str | Path, dpi: int = 150) -> None:
    fmt = Path(path).suffix.lstrip(".") or "png"
    atomic_write(path, lambda tmp: fig.savefig(tmp, format=fmt, dpi=dpi, bbox_inches="tight"))


# ---- Checkpoint / resume helpers ----


def job_id(
    model_name: str,
    split_name: str,
    horizon: int,
    feature_set: str = "full",
    drop_iculos: bool = False,
) -> str:
    """Canonical checkpoint key for one (model, split, horizon, feature variant) run."""
    tag = f"{feature_set}_noICULOS" if drop_iculos else feature_set
    return f"{model_name}__{split_name}__H{horizon}__{tag}"


def checkpoint_done(cfg: Dict[str, Any], jid: str) -> bool:
    """Return True if metrics JSON and predictions parquet both exist for a job."""
    ckpt = Path(cfg["resolved_paths"]["checkpoints_dir"]) / f"{jid}.json"
    pred = Path(cfg["resolved_paths"]["predictions_dir"]) / f"{jid}.parquet"
    return ckpt.exists() and pred.exists()
