"""Tests for Phase 5 ablation CSV tables, figures (ROC/PR/heatmap/SHAP), and notebook hygiene."""

import json
import tempfile
import unittest
from pathlib import Path

from src.utils import REPO_DIR, load_config  # Must precede torch on macOS
from src.data import preprocess as pp_mod
from src.evaluate import build_ablation_tables, generate_figures
from src.train import run_experiments
from tests.helpers import make_synthetic_icu


class TestAblationTablesAndFigures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cfg = load_config(quick_mode=True, storage_root=cls._tmpdir.name)
        cls.cfg["resolved_paths"]["results_dir"] = str(Path(cls._tmpdir.name) / "repo_results")
        cls.cfg["evaluation"]["quick_n_bootstrap"] = 30
        cls.raw_df = make_synthetic_icu(n_patients=60, seed=55)
        pp_mod.run_preprocessing(cls.cfg, raw_df=cls.raw_df, force=True)

        # Run a tiny representative matrix covering all 4 ablation tables + SHAP
        run_experiments(
            cls.cfg,
            models=["decision_tree", "xgboost"],
            splits=["holdout"],
            horizons=[6, 24],
            feature_set="full",
            force=True,
        )
        run_experiments(
            cls.cfg,
            models=["xgboost"],
            splits=["holdout"],
            horizons=[24],
            feature_set="base",
            force=True,
        )
        run_experiments(
            cls.cfg,
            models=["xgboost"],
            splits=["cross_A_to_B", "cross_B_to_A"],
            horizons=[24],
            feature_set="full",
            drop_iculos=False,
            force=True,
        )
        run_experiments(
            cls.cfg,
            models=["xgboost"],
            splits=["cross_A_to_B", "cross_B_to_A"],
            horizons=[24],
            feature_set="full",
            drop_iculos=True,
            force=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_four_ablation_tables_and_novel_slot(self) -> None:
        tables = build_ablation_tables(self.cfg)
        res_dir = Path(self.cfg["resolved_paths"]["results_dir"])
        expected_csvs = [
            "table1_models_by_horizon.csv",
            "table2_base_vs_full.csv",
            "table3_holdout_vs_cross_hospital.csv",
            "table4_cross_hospital_iculos.csv",
        ]
        for fname in expected_csvs:
            self.assertTrue((res_dir / fname).exists(), f"Missing {fname}")

        for name, df in tables.items():
            self.assertIn("novel_model", set(df["model"]), f"Missing novel_model slot in {name}")

        t1 = tables["table1_models_by_horizon"]
        xgb_row = t1[t1["model"] == "xgboost"].iloc[0]
        self.assertTrue(str(xgb_row["auroc_H6"]).startswith("0.") or str(xgb_row["auroc_H6"]).startswith("1."))
        self.assertNotEqual(xgb_row["utility_H6"], "")

        t4 = tables["table4_cross_hospital_iculos"]
        xgb_t4 = t4[t4["model"] == "xgboost"].iloc[0]
        self.assertNotEqual(xgb_t4["with_ICULOS_H24"], "")
        self.assertNotEqual(xgb_t4["no_ICULOS_H24"], "")

    def test_four_figures_generated_including_shap(self) -> None:
        figs = generate_figures(self.cfg, shap_horizon=24, shap_max_rows=200)
        for key in ("roc", "pr", "heatmap", "shap"):
            self.assertIn(key, figs, f"Missing figure: {key}")
            self.assertTrue(figs[key].exists())
            self.assertGreater(figs[key].stat().st_size, 1000)

    def test_notebooks_have_stripped_outputs(self) -> None:
        nb_dir = REPO_DIR / "notebooks"
        notebooks = sorted(nb_dir.glob("*.ipynb"))
        self.assertEqual(
            [p.name for p in notebooks],
            [
                "01_preprocessing.ipynb",
                "02_ml_models.ipynb",
                "03_dl_models.ipynb",
                "04_tabicl_xrfm.ipynb",
                "05_ablation_results.ipynb",
            ],
        )
        for nb_path in notebooks:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    self.assertEqual(cell.get("outputs", []), [], f"{nb_path.name} has unstripped outputs")
                    self.assertIsNone(cell.get("execution_count"), f"{nb_path.name} has execution_count")


if __name__ == "__main__":
    unittest.main()
