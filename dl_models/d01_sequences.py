import numpy as np
import torch
from torch.utils.data import Dataset

from data_preprocessing import config, utils
from ml_models import m01_data


def device():
    """CUDA in Colab, Apple's MPS on a Mac, otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RowDataset(Dataset):
    """Indexes patient-hours (rows of the feature matrix); windows are built per batch by gather()."""

    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype="int64")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def load_arrays(fs, key, horizon, dev=None):
    """All rows of one feature set and split (same scaled features as Track A), on the device.

    Rows are sorted by patient and ICULOS, so a patient's earlier hours are the rows just above.
    """
    dev = dev or device()
    frame = utils.load(m01_data.matrix_path(fs, key))
    print(f"{fs} {m01_data.key_name(key)} H{horizon}: {len(frame)} rows on device {dev}")
    features = [c for c in frame.columns if not c.startswith("meta_")]
    patients = frame["meta_patient_id"].to_numpy()
    codes = np.r_[0, np.cumsum(patients[1:] != patients[:-1])]
    first_row = np.r_[0, np.nonzero(patients[1:] != patients[:-1])[0] + 1]
    roles = frame["meta_role"].to_numpy()
    meta_cols = ["patient_id", "ICULOS", "onset_hour", "SepsisLabel"]
    return {
        "X": torch.tensor(frame[features].to_numpy(dtype="float32"), device=dev),
        "start": torch.tensor(first_row[codes], device=dev),
        "y": frame[f"meta_label_{horizon}"].to_numpy().astype("float32"),
        "rows": {r: np.nonzero(roles == r)[0] for r in ["train", "val", "test"]},
        "meta": frame[[f"meta_{c}" for c in meta_cols]].set_axis(meta_cols, axis=1),
        "features": features,
    }


def gather(arrays, rows, seq_len):
    """Causal windows for a batch of rows: the previous seq_len rows of the same patient,
    left-padded with zeros. Returns x (B, L, F) and mask (B, L), True = real hour."""
    rows = torch.as_tensor(rows, device=arrays["X"].device)
    offsets = torch.arange(seq_len - 1, -1, -1, device=rows.device)
    idx = rows[:, None] - offsets[None, :]
    mask = idx >= arrays["start"][rows][:, None]
    x = arrays["X"][idx.clamp(min=0)] * mask[..., None]
    return x, mask


def to_device(arrays, dev):
    """The same arrays with the feature tensors on another device (for the CPU fallback)."""
    return {**arrays, "X": arrays["X"].to(dev), "start": arrays["start"].to(dev)}
