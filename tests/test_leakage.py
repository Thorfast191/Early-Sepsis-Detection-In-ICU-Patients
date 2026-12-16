"""Leakage, causality, and split-integrity tests for Phase 1 preprocessing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import features as feat_mod
from src.data import load as load_mod
from src.data import preprocess as pp_mod
from src.data import splits as split_mod
from src.utils import load_config
from tests.helpers import make_synthetic_icu


class TestPreprocessingAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cfg = load_config(quick_mode=True, storage_root=cls._tmpdir.name)
        cls.raw_df = make_synthetic_icu(n_patients=80, seed=42)
        cls.outputs = pp_mod.run_preprocessing(cls.cfg, raw_df=cls.raw_df, force=True)
        cls.base_df = pd.read_parquet(cls.outputs["features_base"])
        cls.full_df = pd.read_parquet(cls.outputs["features_full"])
        cls.splits = split_mod.load_splits(cls.outputs["splits"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_exact_four_outputs_exist(self) -> None:
        out_dir = Path(self.cfg["resolved_paths"]["processed_dir"])
        files = sorted(p.name for p in out_dir.iterdir())
        self.assertEqual(
            files,
            [
                "features_base.parquet",
                "features_full.parquet",
                "preprocessing_report.md",
                "splits.json",
            ],
        )

    def test_septic_on_arrival_excluded_and_no_rows_after_onset(self) -> None:
        # Patients p000001..p000004 were created septic on arrival
        kept_ids = set(self.full_df["patient_id"].unique())
        for pid in ["p000001", "p000002", "p000003", "p000004"]:
            self.assertNotIn(pid, kept_ids)

        # Strictly no rows at or after onset_hour
        septic_rows = self.full_df[self.full_df["onset_hour"].notna()]
        self.assertGreater(len(septic_rows), 0)
        self.assertTrue((septic_rows["ICULOS"] < septic_rows["onset_hour"]).all())

    def test_no_patient_in_two_splits_and_cross_hospital_separation(self) -> None:
        pts = split_mod.patient_summary(self.full_df)
        split_mod.verify_splits(self.splits, pts)

        hosp_map = pts["hospital"].to_dict()
        a_to_b = self.splits["cross_hospital"]["A_to_B"]
        b_to_a = self.splits["cross_hospital"]["B_to_A"]
        self.assertEqual({hosp_map[p] for p in a_to_b["train"] + a_to_b["val"]}, {"A"})
        self.assertEqual({hosp_map[p] for p in a_to_b["test"]}, {"B"})
        self.assertEqual({hosp_map[p] for p in b_to_a["train"] + b_to_a["val"]}, {"B"})
        self.assertEqual({hosp_map[p] for p in b_to_a["test"]}, {"A"})

    def test_hospital_never_in_feature_columns(self) -> None:
        horizons = self.cfg["data"]["horizons"]
        self.assertNotIn("hospital", feat_mod.feature_columns(self.base_df, horizons))
        self.assertNotIn("hospital", feat_mod.feature_columns(self.full_df, horizons))

    def test_data_fixes_applied(self) -> None:
        self.assertIn("iCalcium_ever", self.full_df.columns)
        self.assertIn("SvO2_suspect_ever", self.full_df.columns)
        self.assertNotIn("EtCO2_last", self.full_df.columns)
        self.assertIn("EtCO2_ever", self.full_df.columns)

    def test_split_preprocessor_fits_on_train_only(self) -> None:
        for split_name in ["holdout", "cv5_fold_0", "cross_A_to_B", "cross_B_to_A"]:
            sd = split_mod.get_split_dict(self.splits, split_name)
            train_ids = set(sd["train"])
            roles = split_mod.get_split_roles(self.full_df, self.splits, split_name)

            pp_mod.FIT_LOG.clear()
            sp = pp_mod.SplitPreprocessor(self.cfg, feature_set="full")
            sp.fit(self.full_df.loc[roles == "train"], allowed_train_ids=train_ids)

            self.assertGreater(len(pp_mod.FIT_LOG), 0)
            self.assertTrue(all(entry["n_outside"] == 0 for entry in pp_mod.FIT_LOG))

            X_tr, cols = sp.transform(self.full_df.loc[roles == "train"])
            X_te, cols_te = sp.transform(self.full_df.loc[roles == "test"])
            self.assertEqual(cols, cols_te)
            self.assertFalse(np.isnan(X_tr).any())
            self.assertFalse(np.isnan(X_te).any())

        # Negative control: passing test rows into fit MUST raise AssertionError
        sd = split_mod.get_split_dict(self.splits, "holdout")
        roles = split_mod.get_split_roles(self.full_df, self.splits, "holdout")
        with self.assertRaises(AssertionError):
            pp_mod.SplitPreprocessor(self.cfg, feature_set="full").fit(
                self.full_df.loc[roles != "val"],  # contains train + test!
                allowed_train_ids=set(sd["train"]),
            )

    def test_stateless_features_are_strictly_causal(self) -> None:
        nodup, _ = load_mod.deduplicate(self.raw_df)
        pt_table = load_mod.patient_table(nodup)
        pids = load_mod.selected_patients(pt_table)[:20]
        measured = list(self.cfg["data"]["vitals_all"]) + list(self.cfg["data"]["labs"])
        grid = load_mod.prepare_grid(nodup, pids, self.cfg["data"]["vitals_core"], measured)

        full_feats = feat_mod.build_full_features(grid, self.cfg)

        # Truncate every patient at a random hour and recompute from truncated data only
        rng = np.random.default_rng(7)
        pos = load_mod.positions(grid)
        lengths = grid.groupby("patient_id")["ICULOS"].size().to_dict()
        cuts = grid["patient_id"].map({p: int(rng.integers(1, n + 1)) for p, n in lengths.items()}).to_numpy()
        truncated = grid.loc[pos < cuts].copy()

        trunc_feats = feat_mod.build_full_features(truncated, self.cfg)
        expected = full_feats.loc[trunc_feats.index]
        pd.testing.assert_frame_equal(trunc_feats, expected, check_exact=True)


if __name__ == "__main__":
    unittest.main()
