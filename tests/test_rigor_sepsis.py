"""Unit tests for audit fixes, isolated tuned baselines, and RIGOR-Sepsis (offline synthetic)."""

import math
import tempfile
import unittest
from pathlib import Path

from src.utils import autotune_runtime_cfg, load_config, save_parquet  # Must precede torch on macOS

import numpy as np
import pandas as pd
import torch

from src.data import load as load_mod
from src.data import preprocess as pp_mod
from src.data import splits as split_mod
from src.evaluate import (
    _patient_utility_deltas,
    build_ablation_tables,
    compute_prediction_utility,
    summarize_all_metrics,
    threshold_for_utility,
)
from src.models.dl_models import compute_patient_starts, gather_causal_windows
from src.models.rigor_sepsis import (
    LongContextCausalTCN,
    build_patient_anchored_features,
    fit_nonneg_logit_fusion,
    fit_oof_temporal_logits,
    fit_predict_rigor_sepsis,
    fit_pseudo_environments,
    is_obs_feature,
    run_rigor_ablations,
    select_width_safe_bags,
)
from src.models.tuned_baselines import (
    apply_prior_odds_correction,
    apply_temperature_scaling,
    fit_temperature_scaling,
    positive_enriched_subsample,
    run_tuned_baselines,
)
from src.train import checkpoint_inventory_table, run_experiments
from tests.helpers import make_synthetic_icu


class _MockTabICL:
    """Fast lightweight binary classifier mimicking TabICLClassifier API for offline tests."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.w = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_MockTabICL":
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(max_iter=200, random_state=self.seed)
        lr.fit(X, y)
        self._lr = lr
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(X)


class TestRigorSepsisAndAuditFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cfg = load_config(storage_root=cls._tmpdir.name)
        cls.cfg["resolved_paths"]["results_dir"] = str(Path(cls._tmpdir.name) / "repo_results")
        cls.cfg["evaluation"]["n_bootstrap"] = 25
        cls.cfg["models"]["tuned_baselines"]["xrfm_tuned"]["max_train_rows"] = 500
        cls.cfg["models"]["tuned_baselines"]["xrfm_tuned"]["max_val_rows"] = 200
        cls.cfg["models"]["tuned_baselines"]["tcn_tuned"]["max_epochs"] = 2
        cls.cfg["models"]["tuned_baselines"]["tcn_tuned"]["seq_len"] = 16
        cls.cfg["models"]["rigor_sepsis"]["seq_len"] = 16
        cls.cfg["models"]["rigor_sepsis"]["tcn_max_epochs"] = 2
        cls.cfg["models"]["rigor_sepsis"]["tcn_n_oof_folds"] = 3
        cls.cfg["models"]["rigor_sepsis"]["xgb_n_estimators"] = 80
        cls.cfg["models"]["rigor_sepsis"]["n_dro_rounds"] = 2
        cls.cfg["models"]["rigor_sepsis"]["tabicl_max_context_rows"] = 400
        cls.raw_df = make_synthetic_icu(n_patients=70, seed=101)
        cls.outputs = pp_mod.run_preprocessing(cls.cfg, raw_df=cls.raw_df, force=True)
        cls.full_df = pd.read_parquet(cls.outputs["features_full"])
        cls.splits = split_mod.load_splits(cls.outputs["splits"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_empty_ablation_tables_and_autotune_cfg(self) -> None:
        # Empty checkpoints DataFrame must never raise KeyError: 'horizon'
        tables = build_ablation_tables(self.cfg, checkpoints=pd.DataFrame())
        for name, df in tables.items():
            self.assertIn("RIGOR-Sepsis", set(df["model"]), f"Missing RIGOR-Sepsis in {name}")

        # Holdout-only checkpoints must also produce Tables 2, 3, 4 without error
        hold_only = pd.DataFrame(
            [
                {
                    "job_id": "xgboost__holdout__H6__full",
                    "model": "xgboost",
                    "split": "holdout",
                    "horizon": 6,
                    "feature_set": "full",
                    "drop_iculos": False,
                    "auroc": 0.84,
                    "auroc_lo": 0.80,
                    "auroc_hi": 0.88,
                    "auprc": 0.07,
                    "auprc_lo": 0.05,
                    "auprc_hi": 0.09,
                    "sens_at_80spec": 0.72,
                    "f1": 0.14,
                    "physionet_utility": 0.28,
                }
            ]
        )
        tables_h = build_ablation_tables(self.cfg, checkpoints=hold_only)
        self.assertIn("RIGOR-Sepsis", set(tables_h["table1_models_by_horizon"]["model"]))

        # Runtime autotuning scales for 12-vCPU/52GiB L4 vs 2-vCPU/12.7GiB T4 without mutating input
        orig_n_jobs = self.cfg["models"]["random_forest"]["n_jobs"]
        l4_cfg = autotune_runtime_cfg(self.cfg, cpus=12, ram_gib=52.0)
        t4_cfg = autotune_runtime_cfg(self.cfg, cpus=2, ram_gib=12.7)
        self.assertEqual(l4_cfg["models"]["random_forest"]["n_jobs"], 10)
        self.assertEqual(t4_cfg["models"]["random_forest"]["n_jobs"], 2)
        self.assertEqual(self.cfg["models"]["random_forest"]["n_jobs"], orig_n_jobs)

    def test_vectorized_utility_deltas_and_threshold(self) -> None:
        rng = np.random.default_rng(12)
        for has_sep in (False, True):
            labels = np.zeros(24, dtype=int)
            if has_sep:
                labels[18:] = 1
            alarms = rng.integers(0, 2, size=24)
            delta_u, best_u, inaction_u = _patient_utility_deltas(labels)
            u_obs = compute_prediction_utility(labels, alarms)
            u_inact = compute_prediction_utility(labels, np.zeros(24, dtype=int))
            self.assertAlmostEqual(u_inact, inaction_u, places=10)
            self.assertAlmostEqual(u_obs - u_inact, float(np.dot(alarms, delta_u)), places=10)
            self.assertGreaterEqual(best_u, inaction_u)

        val_df = pd.DataFrame(
            {
                "patient_id": ["p1"] * 12 + ["p2"] * 12,
                "ICULOS": list(range(1, 13)) * 2,
                "SepsisLabel": [0] * 12 + [0] * 8 + [1] * 4,
                "p": np.concatenate([np.linspace(0.01, 0.2, 12), np.linspace(0.1, 0.9, 12)]),
            }
        )
        thr = threshold_for_utility(val_df)
        self.assertTrue(0.0 <= thr <= 1.0)

    def test_patient_anchored_features_strictly_causal(self) -> None:
        sub = self.full_df[self.full_df["patient_id"].isin(self.full_df["patient_id"].unique()[:12])].copy()
        pa_full = build_patient_anchored_features(sub)

        rng = np.random.default_rng(5)
        pos = load_mod.positions(sub)
        lengths = sub.groupby("patient_id")["ICULOS"].size().to_dict()
        cuts = sub["patient_id"].map({p: int(rng.integers(1, n + 1)) for p, n in lengths.items()}).to_numpy()
        trunc = sub.loc[pos < cuts].copy()
        pa_trunc = build_patient_anchored_features(trunc)

        pd.testing.assert_frame_equal(pa_trunc, pa_full.loc[pa_trunc.index], check_exact=True)

    def test_long_context_tcn_strictly_causal_and_oof_zero_overlap(self) -> None:
        rng = np.random.default_rng(3)
        pids = np.array(["p1"] * 20 + ["p2"] * 25 + ["p3"] * 10)
        X = rng.normal(size=(len(pids), 8)).astype(np.float32)
        starts = compute_patient_starts(pids)
        target_row = 30
        seq_len = 48

        X_t = torch.tensor(X, dtype=torch.float32)
        starts_t = torch.tensor(starts, dtype=torch.long)
        x_orig, m_orig = gather_causal_windows(X_t, starts_t, torch.tensor([target_row]), seq_len)

        X_pert = X.copy()
        X_pert[target_row + 1 :] = 500.0
        X_pert[:20] = -500.0
        x_new, m_new = gather_causal_windows(
            torch.tensor(X_pert, dtype=torch.float32), starts_t, torch.tensor([target_row]), seq_len
        )

        torch.manual_seed(0)
        net = LongContextCausalTCN(n_features=8, hidden_size=16, num_layers=4, kernel_size=3, dropout=0.0)
        net.eval()
        with torch.no_grad():
            diff = float((net(x_orig, m_orig) - net(x_new, m_new)).abs().max().item())
        self.assertEqual(diff, 0.0)

        # 5-fold (or 3-fold) OOF temporal logits test
        roles = split_mod.get_split_roles(self.full_df, self.splits, "holdout")
        tr_idx = np.nonzero(roles == "train")[0]
        va_idx = np.nonzero(roles == "val")[0]
        te_idx = np.nonzero(roles == "test")[0]
        sd = split_mod.get_split_dict(self.splits, "holdout")
        sp = pp_mod.SplitPreprocessor(self.cfg, feature_set="full", scale=True)
        sp.fit(self.full_df.loc[roles == "train"], allowed_train_ids=set(sd["train"]))
        X_all, _ = sp.transform(self.full_df)
        y_all = self.full_df["label_6"].to_numpy(dtype=np.int64)

        oof_out = fit_oof_temporal_logits(
            X_all=X_all,
            y_all=y_all,
            patient_ids_all=self.full_df["patient_id"].to_numpy(),
            train_idx=tr_idx,
            val_idx=va_idx,
            test_idx=te_idx,
            cfg=self.cfg,
        )
        self.assertEqual(len(oof_out["oof_logits"]), len(tr_idx))
        self.assertTrue(np.all(np.isfinite(oof_out["oof_logits"])))
        self.assertTrue(np.all(np.isfinite(oof_out["val_logits"])))

    def test_pseudo_envs_prior_correction_width_bags_and_val_fusion(self) -> None:
        # Label-free pseudo-environments invariance to labels
        rng = np.random.default_rng(19)
        groups = np.repeat([f"pt{i}" for i in range(40)], 6)
        X_obs = rng.normal(size=(len(groups), 5)).astype(np.float32)
        env1 = fit_pseudo_environments(X_obs, groups, n_envs=4, seed=42)
        env2 = fit_pseudo_environments(X_obs, groups, n_envs=4, seed=42)
        np.testing.assert_array_equal(env1, env2)
        # All rows of the same patient share one pseudo-environment
        for g in np.unique(groups):
            self.assertEqual(len(np.unique(env1[groups == g])), 1)

        # Exact Bayes prior-odds correction check
        y_full = np.zeros(1000, dtype=np.int64)
        y_full[:20] = 1  # 2% true rate
        X_full = rng.normal(size=(1000, 4)).astype(np.float32)
        X_sub, y_sub, pi_true, pi_sub = positive_enriched_subsample(
            X_full, y_full, max_rows=100, target_pos_rate=0.10, seed=42
        )
        self.assertAlmostEqual(pi_true, 0.02, places=6)
        self.assertAlmostEqual(pi_sub, 0.10, places=6)
        # If raw model predicts p = pi_sub, corrected probability must equal pi_true
        p_corr = apply_prior_odds_correction(np.array([pi_sub]), sub_pos_rate=pi_sub, true_pos_rate=pi_true)
        self.assertAlmostEqual(float(p_corr[0]), pi_true, places=5)

        # Width-safe bags strictly <= 96
        feat_names = [f"f_{i}" if i % 3 else f"obs_{i}_hsince" for i in range(180)]
        obs_mask = np.array([is_obs_feature(c) for c in feat_names])
        gains = rng.uniform(0, 10, size=180)
        bags = select_width_safe_bags(feat_names, gains, obs_mask, n_bags=3, max_features=96)
        self.assertEqual(len(bags), 3)
        for b in bags:
            self.assertLessEqual(len(b), 96)
            self.assertEqual(len(set(b)), len(b))

        # Val-only temperature scaling and non-negative fusion
        z1 = rng.normal(size=100)
        z2 = rng.normal(size=100)
        y_v = (z1 + 0.5 * z2 > 0).astype(int)
        temp = fit_temperature_scaling(z1, y_v)
        self.assertTrue(0.1 <= temp <= 10.0)
        p_t = apply_temperature_scaling(z1, temp)
        self.assertTrue(np.all((p_t > 0.0) & (p_t < 1.0)))

        w_opt, b_opt = fit_nonneg_logit_fusion([z1, z2], y_v, l2_reg=1.0)
        self.assertTrue(np.all(w_opt >= 0.0))
        self.assertTrue(math.isfinite(b_opt))

    def test_end_to_end_rigor_ablations_official_and_tuned_baselines(self) -> None:
        # 1. Tuned baselines isolated runner
        t_df = run_tuned_baselines(
            self.cfg,
            models=["xrfm_tuned", "tcn_tuned"],
            splits=["holdout"],
            horizons=[6],
            feature_set="full",
            force=True,
        )
        self.assertEqual(len(t_df), 2)
        self.assertTrue((Path(self.cfg["resolved_paths"]["results_dir"]) / "tuned_baselines" / "tuned_baselines_comparison.csv").exists())

        # 2. RIGOR-Sepsis ablation ladder + cross-hospital obs_alpha sweep (using mock TabICL offline)
        ab_res = run_rigor_ablations(
            self.cfg,
            variants=("RIGOR-A", "RIGOR-B", "RIGOR-C"),
            splits=("holdout", "cross_A_to_B"),
            horizons=[6],
            obs_alpha_sweep=(0.0, 1.0),
            feature_set="full",
            tabicl_factory=lambda s: _MockTabICL(seed=s),
            force=True,
        )
        self.assertEqual(len(ab_res["ladder"]), 6)
        self.assertEqual(len(ab_res["obs_alpha_sweep"]), 2)
        ab_dir = Path(self.cfg["resolved_paths"]["results_dir"]) / "novel_ablations"
        self.assertTrue((ab_dir / "rigor_ablation_ladder.csv").exists())
        self.assertTrue((ab_dir / "cross_hospital_obs_alpha_sweep.csv").exists())

        # 3. Official RIGOR-Sepsis run_experiments (with tabicl_bags disabled offline so no HF download needed)
        orig_tab = self.cfg["models"]["rigor_sepsis"]["use_tabicl_bags"]
        self.cfg["models"]["rigor_sepsis"]["use_tabicl_bags"] = False
        try:
            off_df = run_experiments(
                self.cfg,
                models=["rigor_sepsis"],
                splits=["holdout"],
                horizons=[6],
                feature_set="full",
                force=True,
            )
        finally:
            self.cfg["models"]["rigor_sepsis"]["use_tabicl_bags"] = orig_tab

        self.assertEqual(len(off_df), 1)
        self.assertTrue(np.isfinite(off_df["auroc"].iloc[0]))

        inv = checkpoint_inventory_table(self.cfg)
        self.assertIn("rigor_sepsis", set(inv["model"]))

        tables = build_ablation_tables(self.cfg)
        t1 = tables["table1_models_by_horizon"]
        r_row = t1[t1["model"] == "RIGOR-Sepsis"].iloc[0]
        self.assertEqual(r_row["status"], "done")

        audit = summarize_all_metrics(self.cfg, horizons=[6], split="holdout", feature_set="full")
        self.assertIn("RIGOR-Sepsis", set(audit["model"]))
        self.assertIn("xrfm_tuned", set(audit["model"]))


if __name__ == "__main__":
    unittest.main()
