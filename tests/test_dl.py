"""Tests for Phase 3 causal deep learning models (GRU and TCN)."""

import tempfile
import unittest

import numpy as np

from src.utils import load_config  # Must precede torch on macOS (xgboost OpenMP order)
import torch

from src.data import preprocess as pp_mod
from src.models.dl_models import (
    DL_MODEL_NAMES,
    build_dl_model,
    compute_patient_starts,
    gather_causal_windows,
)
from src.train import run_experiments
from tests.helpers import make_synthetic_icu


class TestCausalDLModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cfg = load_config(storage_root=cls._tmpdir.name)
        cls.cfg["evaluation"]["n_bootstrap"] = 40
        cls.cfg["models"]["gru"]["max_epochs"] = 3
        cls.cfg["models"]["tcn"]["max_epochs"] = 3
        cls.raw_df = make_synthetic_icu(n_patients=60, seed=99)
        pp_mod.run_preprocessing(cls.cfg, raw_df=cls.raw_df, force=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_window_and_network_strict_causality(self) -> None:
        rng = np.random.default_rng(0)
        pids = np.array(["p1"] * 12 + ["p2"] * 15 + ["p3"] * 8)
        X = rng.normal(size=(len(pids), 6)).astype(np.float32)
        starts = compute_patient_starts(pids)

        # Target row: index 18 (7th hour of patient p2, whose rows are 12..26)
        target_row = 18
        seq_len = 10

        X_t = torch.tensor(X, dtype=torch.float32)
        starts_t = torch.tensor(starts, dtype=torch.long)
        x_orig, m_orig = gather_causal_windows(X_t, starts_t, torch.tensor([target_row]), seq_len)

        # Only 7 real hours exist for p2 up to row 18 (rows 12..18); first 3 must be zero-padded
        self.assertEqual(int(m_orig.sum().item()), 7)
        self.assertTrue(torch.all(x_orig[0, :3] == 0.0))
        np.testing.assert_allclose(x_orig[0, 3:].numpy(), X[12:19])

        # Perturb ALL future rows (> 18) AND all rows of another patient (p1, p3)
        X_pert = X.copy()
        X_pert[target_row + 1 :] = 999.0
        X_pert[:12] = -999.0
        X_pert_t = torch.tensor(X_pert, dtype=torch.float32)
        x_new, m_new = gather_causal_windows(X_pert_t, starts_t, torch.tensor([target_row]), seq_len)

        for model_name in DL_MODEL_NAMES:
            torch.manual_seed(0)
            net = build_dl_model(model_name, n_features=6, cfg=self.cfg)
            net.eval()
            with torch.no_grad():
                out_orig = net(x_orig, m_orig)
                out_new = net(x_new, m_new)
            self.assertEqual(
                float((out_orig - out_new).abs().max().item()),
                0.0,
                f"{model_name} leaked future or cross-patient information!",
            )

    def test_dl_models_train_and_checkpoint(self) -> None:
        res = run_experiments(
            self.cfg,
            models=DL_MODEL_NAMES,
            splits=["holdout"],
            horizons=[24],
            feature_set="base",
            force=True,
        )
        self.assertEqual(len(res), 2)
        for col in ["auroc", "auprc", "sens_at_80spec", "f1"]:
            self.assertTrue(np.isfinite(res[col]).all(), f"Non-finite values in {col}")

        # Resume check
        res2 = run_experiments(
            self.cfg,
            models=DL_MODEL_NAMES,
            splits=["holdout"],
            horizons=[24],
            feature_set="base",
            force=False,
        )
        np.testing.assert_allclose(res["auroc"].to_numpy(), res2["auroc"].to_numpy())


if __name__ == "__main__":
    unittest.main()
