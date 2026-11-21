import numpy as np
import pandas as pd

from data_preprocessing import config, storage, utils
from error_analysis import e01_error_analysis as e01
from novel_preprocessing import common

N_PATIENTS = 60


def check_past_only():
    """Cutting every patient's stay at a random hour must not change the intensity of the kept rows."""
    rng = np.random.default_rng(1)
    labels = utils.load(config.LABELS_PARQUET)
    patients = rng.choice(labels["patient_id"].unique(), N_PATIENTS, replace=False)
    grid = common.load_grid(config.LABS, patients)
    full = e01.lab_intensity(grid)
    pos = common.positions(grid)
    sizes = grid.groupby("patient_id")["ICULOS"].size()
    cut = grid["patient_id"].map({p: rng.integers(1, n + 1) for p, n in sizes.items()}).to_numpy()
    truncated = grid[pos < cut]
    assert len(truncated) < len(grid)
    part = e01.lab_intensity(truncated)
    pd.testing.assert_series_equal(part, full.loc[part.index], check_exact=True)
    print(f"E6 intensity OK: {N_PATIENTS} patients cut at random hours, {len(truncated)} kept rows unchanged")


def check_edges_from_training():
    """The quartile edges come from the training rows and do not move when test rows change."""
    ctx = e01.build_context()
    train = ctx["role"] == "train"
    edges = e01.quartile_edges(ctx.loc[train, "lab_intensity"])
    saved = storage.load_json(e01.EDGES_JSON)
    assert np.allclose(saved["edges"], edges), "saved quartile edges are not the training-row quartiles"
    shifted = ctx["lab_intensity"].where(train, ctx["lab_intensity"] * 10 + 5)
    assert np.allclose(e01.quartile_edges(shifted[train]), edges)
    q = e01.assign_quartile(ctx["lab_intensity"], edges)
    assert (q == ctx["lab_quartile"].to_numpy()).all()
    share = pd.Series(q[train.to_numpy()]).value_counts(normalize=True)
    print("E6 quartiles OK: edges from training rows only", [round(e, 3) for e in edges],
          "training share per quartile", share.round(3).to_dict())


def run():
    check_past_only()
    check_edges_from_training()


if __name__ == "__main__":
    run()
