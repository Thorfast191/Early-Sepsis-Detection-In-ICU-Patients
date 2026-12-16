"""Tests for Phase 4 2026 tabular models: TabICLv2 + DistPFN and xRFM."""

import importlib.metadata
import tempfile
import unittest

import numpy as np

from src.utils import load_config  # Must precede torch on macOS (xgboost OpenMP order)
from tabicl import TabICLClassifier

from src.data import preprocess as pp_mod
from src.models.tabicl_model import apply_distpfn_adjustment, stratified_context_subsample
from src.train import run_experiments
from tests.helpers import make_synthetic_icu


class TestTabular2026Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cfg = load_config(quick_mode=True, storage_root=cls._tmpdir.name)
        cls.cfg["evaluation"]["quick_n_bootstrap"] = 40
        cls.cfg["models"]["xrfm"]["quick_max_train_rows"] = 600
        cls.cfg["models"]["xrfm"]["quick_max_val_rows"] = 200
        cls.raw_df = make_synthetic_icu(n_patients=50, seed=77)
        pp_mod.run_preprocessing(cls.cfg, raw_df=cls.raw_df, force=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_pinned_official_packages_installed(self) -> None:
        self.assertEqual(importlib.metadata.version("tabicl"), "2.2.1")
        self.assertEqual(importlib.metadata.version("xrfm"), "0.4.5")

    def test_tabicl_init_subsampling_and_distpfn(self) -> None:
        hp = self.cfg["models"]["tabicl"]
        clf = TabICLClassifier(
            n_estimators=int(hp["n_estimators"]),
            checkpoint_version=str(hp["checkpoint_version"]),
            device="cpu",
            random_state=42,
            verbose=False,
        )
        self.assertEqual(clf.checkpoint_version, "tabicl-classifier-v2-20260212.ckpt")

        # Stratified subsampling respects max_rows and preserves positive rate
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 8)).astype(np.float32)
        y = np.zeros(500, dtype=np.int64)
        y[:50] = 1
        X_sub, y_sub = stratified_context_subsample(X, y, max_rows=100, seed=42)
        self.assertEqual(len(y_sub), 100)
        self.assertAlmostEqual(float(y_sub.mean()), 0.10, delta=0.02)

        # DistPFN exact posterior adjustment formula check
        probs = np.array([[0.9, 0.1], [0.7, 0.3], [0.2, 0.8], [0.4, 0.6]])
        y_ctx = np.array([0] * 9 + [1])  # 10% positive prior in context
        adj = apply_distpfn_adjustment(probs, y_ctx)
        self.assertEqual(adj.shape, probs.shape)
        np.testing.assert_allclose(adj.sum(axis=1), np.ones(len(probs)), atol=1e-6)
        # Since avg predicted positive prob (0.45) > train prior (0.10), positive probs increase
        self.assertTrue((adj[:, 1] > probs[:, 1]).all())

    def test_xrfm_end_to_end_train_and_resume(self) -> None:
        res = run_experiments(
            self.cfg,
            models=["xrfm"],
            splits=["holdout"],
            horizons=[24],
            feature_set="base",
            force=True,
        )
        self.assertEqual(len(res), 1)
        self.assertTrue(np.isfinite(res["auroc"].iloc[0]))
        self.assertTrue(np.isfinite(res["auprc"].iloc[0]))
        self.assertGreater(int(res["train_rows_used"].iloc[0]), 0)

        # Resume check
        res2 = run_experiments(
            self.cfg,
            models=["xrfm"],
            splits=["holdout"],
            horizons=[24],
            feature_set="base",
            force=False,
        )
        np.testing.assert_allclose(res["auroc"].to_numpy(), res2["auroc"].to_numpy())


if __name__ == "__main__":
    unittest.main()
