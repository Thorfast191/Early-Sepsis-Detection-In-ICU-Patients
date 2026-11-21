import numpy as np
import pandas as pd

from cost import oac
from data_preprocessing import config, utils
from ml_models import m01_data


def training_meta(horizon):
    sets = m01_data.load_sets("BASE", m01_data.MODEL_KEY, horizon)
    return sets["meta_train_all"], sets["y_train_all"], sets["meta_val"]


def check_weights(horizon):
    meta, y, val = training_meta(horizon)
    for loss, parts in oac.PARTS.items():
        target, weight = oac.oac(meta, horizon, parts)
        assert len(target) == len(meta) and np.isfinite(weight).all() and (weight > 0).all()
        assert abs(weight.mean() - 1) < 1e-4, f"{loss}: weights have mean {weight.mean()} on the training rows"
    # (a) only raises the weight of positive rows, and more for earlier ones
    _, w_a = oac.oac(meta, horizon, ["a"])
    d = oac.lead_hours(meta["onset_hour"], meta["ICULOS"])
    pos = y == 1
    assert np.ptp(w_a[~pos]) < 1e-6, "(a) changed the weight of negative rows differently"
    assert np.corrcoef(d[pos], w_a[pos])[0, 1] > 0.99, "(a) weight is not increasing with the lead time"
    # (c) gives every patient the same total weight
    _, w_c = oac.oac(meta, horizon, ["c"])
    totals = pd.Series(w_c).groupby(meta["patient_id"].to_numpy()).sum()
    assert np.ptp(totals.to_numpy()) < 1e-3 * totals.mean(), "(c) patients do not contribute equally"
    # built from training patients only: a validation patient is refused
    mixed = pd.concat([meta.head(100), val.head(1)], ignore_index=True)
    try:
        oac.oac(mixed, horizon)
    except AssertionError as error:
        assert "not training patients" in str(error)
    else:
        raise AssertionError("OAC accepted a validation patient")
    print(f"H{horizon}: OAC weights have mean 1 on {len(meta)} training rows; only training patients are accepted")


def check_soft_labels(horizon):
    meta, y, _ = training_meta(horizon)
    d = oac.lead_hours(meta["onset_hour"], meta["ICULOS"])
    hard = oac.hard_labels(d, horizon)
    assert np.array_equal(hard, y.astype("float32")), "hard labels from d do not match the stored labels"
    soft = oac.soft_targets(d, horizon)
    changed = soft != hard
    boundary = (d > horizon) & (d <= horizon + config.OAC_MARGIN)
    assert changed.any(), "no row got a soft label"
    assert not (changed & ~boundary).any(), "a row outside (H, H + M] got a soft label"
    assert np.allclose(soft[boundary], np.exp(-(d[boundary] - horizon) / config.OAC_TAU))
    assert ((soft[boundary] > 0) & (soft[boundary] < 1)).all()
    # synthetic edge cases: exactly H and exactly H + M
    edge = np.array([np.nan, 0.5, horizon, horizon + 0.5, horizon + config.OAC_MARGIN, horizon + config.OAC_MARGIN + 1])
    s = oac.soft_targets(edge, horizon)
    assert s[0] == 0 and s[1] == 1 and s[2] == 1 and 0 < s[3] < 1 and 0 < s[4] < 1 and s[5] == 0
    print(f"H{horizon}: soft labels change only the {int(changed.sum())} rows in (H, H + {config.OAC_MARGIN}]")


def run():
    for h in config.COST_HORIZONS:
        check_weights(h)
        check_soft_labels(h)


if __name__ == "__main__":
    run()
