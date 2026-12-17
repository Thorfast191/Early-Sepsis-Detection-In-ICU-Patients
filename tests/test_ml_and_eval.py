"""Tests for evaluation metrics, PhysioNet utility, ML models (1-4), and checkpointing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import preprocess as pp_mod
from src.evaluate import compute_prediction_utility
from src.models.ml_models import ML_MODEL_NAMES
from src.models.novel_model import fit_predict_novel
from src.models.rigor_sepsis import fit_predict_rigor_sepsis
from src.train import load_all_checkpoints, run_experiments
from src.utils import load_config
from tests.helpers import make_synthetic_icu


class TestMLAndEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cfg = load_config(storage_root=cls._tmpdir.name)
        cls.cfg["evaluation"]["n_bootstrap"] = 50
        cls.cfg["models"]["random_forest"]["n_estimators"] = 30
        cls.cfg["models"]["xgboost"]["n_estimators"] = 100
        cls.raw_df = make_synthetic_icu(n_patients=80, seed=42)
        pp_mod.run_preprocessing(cls.cfg, raw_df=cls.raw_df, force=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_physionet_official_utility_reference(self) -> None:
        # Exact docstring example from PhysioNet 2019 evaluate_sepsis_score.py
        u = compute_prediction_utility([0, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1])
        self.assertAlmostEqual(u, 3.388888888888889, places=10)

    def test_novel_model_exports_rigor_sepsis(self) -> None:
        self.assertIs(fit_predict_novel, fit_predict_rigor_sepsis)

    def test_ml_models_train_checkpoint_and_resume(self) -> None:
        # Train all 4 ML models at H=6 (verifies PhysioNet utility too) and H=24
        res = run_experiments(
            self.cfg,
            models=ML_MODEL_NAMES,
            splits=["holdout"],
            horizons=[6, 24],
            feature_set="full",
            force=True,
        )
        self.assertEqual(len(res), 8)
        for col in ["auroc", "auprc", "sens_at_80spec", "f1", "auroc_lo", "auroc_hi"]:
            self.assertTrue(np.isfinite(res[col]).all(), f"Non-finite values in {col}")

        # 6h horizon must include official PhysioNet utility
        h6 = res[res["horizon"] == 6]
        self.assertTrue("physionet_utility" in h6.columns)
        self.assertTrue(np.isfinite(h6["physionet_utility"]).all())

        # XGBoost SHAP model artifact saved on holdout + full
        ckpt_dir = Path(self.cfg["resolved_paths"]["checkpoints_dir"])
        self.assertTrue((ckpt_dir / "xgboost__holdout__H6__full__xgb.json").exists())

        # Second call with force=False must resume/skip instantly and return identical rows
        res_resume = run_experiments(
            self.cfg,
            models=ML_MODEL_NAMES,
            splits=["holdout"],
            horizons=[6, 24],
            feature_set="full",
            force=False,
        )
        self.assertEqual(len(res_resume), 8)
        np.testing.assert_allclose(res["auroc"].to_numpy(), res_resume["auroc"].to_numpy())

        # Verify checkpoint loader aggregates everything cleanly
        all_ckpts = load_all_checkpoints(self.cfg)
        self.assertTrue(set(res["job_id"]).issubset(set(all_ckpts["job_id"])))

    def test_cross_hospital_and_drop_iculos(self) -> None:
        res_with = run_experiments(
            self.cfg,
            models=["xgboost"],
            splits=["cross_A_to_B"],
            horizons=[24],
            feature_set="full",
            drop_iculos=False,
            force=True,
        )
        res_without = run_experiments(
            self.cfg,
            models=["xgboost"],
            splits=["cross_A_to_B"],
            horizons=[24],
            feature_set="full",
            drop_iculos=True,
            force=True,
        )
        self.assertEqual(res_with["n_features"].iloc[0] - 1, res_without["n_features"].iloc[0])


if __name__ == "__main__":
    unittest.main()
