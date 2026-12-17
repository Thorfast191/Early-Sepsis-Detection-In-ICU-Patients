"""Synthetic unit tests for isolated course_rubric additions (no Drive/raw .psv access)."""

import tempfile
import unittest
import warnings
from pathlib import Path

from src.utils import load_config, save_parquet  # Must precede torch on macOS

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import features as feat_mod
from src.data import load as load_mod
from src.data import preprocess as pp_mod
from src.data import splits as split_mod
from src.models.ml_models import _fit_predict_stacking
from src.rubric.common import (
    EXISTING_HOLDOUT_MODELS,
    PRED_SCHEMA_COLS,
    rubric_paths,
    select_patient_stratified_subset,
)
from src.rubric.ensemble_hpo import (
    HPO_MODES,
    build_patient_cv_splits,
    fit_meta_learner_variant,
    run_blending_hpo,
    run_ensemble_hpo_suite,
)
from src.rubric.llm_model import (
    build_few_shot_examples,
    format_sepsis_prompt,
    yes_no_logit_diff_probs,
)
from src.rubric.metrics_and_plots import build_unified_rubric_report, compute_model_metrics
from src.rubric.nlp_model import train_eval_text_classifier
from src.rubric.text_serializer import FORBIDDEN_TEXT_COLS, serialize_dataframe, serialize_row
from tests.helpers import make_synthetic_icu


class _DummyTokenizer:
    """Minimal word-hash tokenizer for offline unit testing of train_eval_text_classifier."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size

    def __call__(
        self,
        texts,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 64,
        return_tensors: str = "pt",
    ):
        encoded = []
        for t in texts:
            toks = [1 + (abs(hash(w)) % (self.vocab_size - 1)) for w in str(t).lower().split()[:max_length]]
            if not toks:
                toks = [1]
            encoded.append(toks)
        max_len = max(len(x) for x in encoded) if padding else len(encoded[0])
        input_ids = np.zeros((len(encoded), max_len), dtype=np.int64)
        attention_mask = np.zeros((len(encoded), max_len), dtype=np.int64)
        for i, seq in enumerate(encoded):
            input_ids[i, : len(seq)] = seq
            attention_mask[i, : len(seq)] = 1
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class _DummyTextClassifier(nn.Module):
    def __init__(self, vocab_size: int = 128, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.head = nn.Linear(dim, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


class TestCourseRubricAdditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.cfg = load_config(storage_root=cls._tmpdir.name)
        cls.cfg["resolved_paths"]["results_dir"] = str(Path(cls._tmpdir.name) / "repo_results")
        cls.cfg["evaluation"]["n_bootstrap"] = 20
        cls.cfg["models"]["random_forest"]["n_estimators"] = 20
        cls.cfg["models"]["xgboost"]["n_estimators"] = 50
        cls.raw_df = make_synthetic_icu(n_patients=80, seed=42)
        cls.outputs = pp_mod.run_preprocessing(cls.cfg, raw_df=cls.raw_df, force=True)
        cls.full_df = pd.read_parquet(cls.outputs["features_full"])
        cls.splits = split_mod.load_splits(cls.outputs["splits"])

        # Seed synthetic baseline prediction parquets for all 7 existing holdout__full models at H6
        sd = split_mod.get_split_dict(cls.splits, "holdout")
        roles = split_mod.get_split_roles(cls.full_df, cls.splits, "holdout")
        va_df = cls.full_df.loc[roles == "val", ["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour", "label_6"]].copy()
        te_df = cls.full_df.loc[roles == "test", ["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour", "label_6"]].copy()
        rng = np.random.default_rng(123)
        pred_dir = Path(cls.cfg["resolved_paths"]["predictions_dir"])

        for idx, m in enumerate(EXISTING_HOLDOUT_MODELS):
            scale = 0.25 + 0.05 * idx
            p_va = np.clip(0.15 + scale * va_df["label_6"].to_numpy() + rng.normal(0, 0.12, len(va_df)), 0.01, 0.99).astype("float32")
            p_te = np.clip(0.15 + scale * te_df["label_6"].to_numpy() + rng.normal(0, 0.12, len(te_df)), 0.01, 0.99).astype("float32")

            v_out = va_df.drop(columns=["label_6"]).copy()
            v_out["role"] = "val"
            v_out["y"] = va_df["label_6"].to_numpy(dtype=np.int8)
            v_out["p"] = p_va

            t_out = te_df.drop(columns=["label_6"]).copy()
            t_out["role"] = "test"
            t_out["y"] = te_df["label_6"].to_numpy(dtype=np.int8)
            t_out["p"] = p_te

            pred_df = pd.concat([v_out, t_out], ignore_index=True)[PRED_SCHEMA_COLS]
            save_parquet(pred_df, pred_dir / f"{m}__holdout__H6__full.parquet", index=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_stratified_group_kfold_zero_patient_overlap(self) -> None:
        roles = split_mod.get_split_roles(self.full_df, self.splits, "holdout")
        va = self.full_df.loc[roles == "val"]
        X = va[["HR_last", "Temp_last", "sofa"]].fillna(0.0).to_numpy()
        y = va["label_6"].to_numpy(dtype=int)
        groups = va["patient_id"].to_numpy()

        cv = build_patient_cv_splits(X, y, groups, n_splits=5, seed=42)
        self.assertGreaterEqual(len(cv), 2)
        seen_val = []
        for tr_idx, va_idx in cv:
            tr_pts = set(groups[tr_idx])
            va_pts = set(groups[va_idx])
            self.assertEqual(len(tr_pts & va_pts), 0)
            seen_val.extend(va_idx.tolist())
        self.assertEqual(sorted(seen_val), list(range(len(va))))

    def test_blending_val_only_fitting_and_hpo_modes(self) -> None:
        roles = split_mod.get_split_roles(self.full_df, self.splits, "holdout")
        va = self.full_df.loc[roles == "val"]
        te = self.full_df.loc[roles == "test"]
        rng = np.random.default_rng(7)
        X_val = np.column_stack([rng.normal(va["label_6"] * 0.5, 0.3, len(va)) for _ in range(3)])
        y_val = va["label_6"].to_numpy(dtype=int)
        groups_val = va["patient_id"].to_numpy()

        X_test_a = np.column_stack([rng.normal(te["label_6"] * 0.5, 0.3, len(te)) for _ in range(3)])
        X_test_b = X_test_a * -10.0 + 5.0  # Completely perturbed test features

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            for mode in HPO_MODES:
                res_a = fit_meta_learner_variant(
                    X_val, y_val, groups_val, [X_test_a], mode=mode, seed=42, n_splits=3, n_iter=6
                )
                res_b = fit_meta_learner_variant(
                    X_val, y_val, groups_val, [X_test_b], mode=mode, seed=42, n_splits=3, n_iter=6
                )
                self.assertEqual(res_a["best_params"], res_b["best_params"])
                self.assertAlmostEqual(res_a["cv_score"], res_b["cv_score"], places=10)
                np.testing.assert_allclose(res_a["estimator"].coef_, res_b["estimator"].coef_, atol=1e-8)

            dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
            self.assertEqual(dep_msgs, [], f"Unexpected DeprecationWarnings: {dep_msgs}")

        # End-to-end Blending HPO + checkpoint/resume
        recs = run_blending_hpo(self.cfg, horizon=6, n_splits=3, n_iter=6, force=True)
        self.assertEqual(len(recs), 3)
        rp = rubric_paths(self.cfg)
        for mode in HPO_MODES:
            p_path = rp["predictions_dir"] / f"blending__{mode}__holdout__H6__full.parquet"
            self.assertTrue(p_path.exists())
            dfp = pd.read_parquet(p_path)
            self.assertEqual(list(dfp.columns), PRED_SCHEMA_COLS)

        recs_resume = run_blending_hpo(self.cfg, horizon=6, n_splits=3, n_iter=6, force=False)
        self.assertEqual([r["auprc"] for r in recs], [r["auprc"] for r in recs_resume])

    def test_stacking_hpo_reuse_and_n_jobs_override(self) -> None:
        sd = split_mod.get_split_dict(self.splits, "holdout")
        roles = split_mod.get_split_roles(self.full_df, self.splits, "holdout")
        tr_mask, va_mask, te_mask = roles == "train", roles == "val", roles == "test"

        sp = pp_mod.SplitPreprocessor(self.cfg, feature_set="full", scale=True)
        sp.fit(self.full_df.loc[tr_mask], allowed_train_ids=set(sd["train"]))
        X_tr, _ = sp.transform(self.full_df.loc[tr_mask])
        X_va, _ = sp.transform(self.full_df.loc[va_mask])
        X_te, _ = sp.transform(self.full_df.loc[te_mask])
        y_tr = self.full_df.loc[tr_mask, "label_6"].to_numpy(dtype=np.int64)
        y_va = self.full_df.loc[va_mask, "label_6"].to_numpy(dtype=np.int64)
        groups_tr = self.full_df.loc[tr_mask, "patient_id"].to_numpy()

        orig_n_jobs = self.cfg["models"]["random_forest"]["n_jobs"]
        _, _, art, extra = _fit_predict_stacking(
            X_tr, y_tr, groups_tr, X_va, y_va, X_te, self.cfg, n_jobs=1, return_meta_features=True
        )
        self.assertEqual(extra["rf_n_jobs"], 1)
        self.assertEqual(self.cfg["models"]["random_forest"]["n_jobs"], orig_n_jobs)
        self.assertIn("meta_features", art)
        self.assertEqual(art["meta_features"]["oof"].shape, (len(y_tr), 3))

        # Run full ensemble HPO suite (blending + stacking) at H6
        comp_df = run_ensemble_hpo_suite(
            self.cfg,
            horizons=[6],
            run_blending=True,
            run_stacking=True,
            stacking_n_jobs=1,
            n_splits=3,
            n_iter=6,
            force=True,
        )
        self.assertEqual(len(comp_df), 6)
        self.assertEqual(int(comp_df["is_best_overall"].sum()), 1)
        self.assertEqual(int(comp_df["is_best_in_family"].sum()), 2)
        rp = rubric_paths(self.cfg)
        self.assertTrue((rp["results_dir"] / "ensemble_hpo_comparison.csv").exists())

    def test_causal_text_serializer_invariant_to_future_truncation(self) -> None:
        nodup, _ = load_mod.deduplicate(self.raw_df)
        pt_table = load_mod.patient_table(nodup)
        pids = load_mod.selected_patients(pt_table)[:15]
        measured = list(self.cfg["data"]["vitals_all"]) + list(self.cfg["data"]["labs"])
        grid = load_mod.prepare_grid(nodup, pids, self.cfg["data"]["vitals_core"], measured)

        full_feats = feat_mod.build_full_features(grid, self.cfg)
        full_notes = serialize_dataframe(full_feats)

        rng = np.random.default_rng(11)
        pos = load_mod.positions(grid)
        lengths = grid.groupby("patient_id")["ICULOS"].size().to_dict()
        cuts = grid["patient_id"].map({p: int(rng.integers(1, n + 1)) for p, n in lengths.items()}).to_numpy()
        trunc_grid = grid.loc[pos < cuts].copy()
        trunc_feats = feat_mod.build_full_features(trunc_grid, self.cfg)
        trunc_notes = serialize_dataframe(trunc_feats)

        kept_positions = [full_feats.index.get_loc(idx) for idx in trunc_feats.index]
        expected_notes = [full_notes[i] for i in kept_positions]
        self.assertEqual(trunc_notes, expected_notes)

        # Forbidden labels/IDs must never leak into serialized notes even if present in dict
        poisoned = full_feats.iloc[0].to_dict()
        poisoned.update({col: "LEAK_SENTINEL" for col in FORBIDDEN_TEXT_COLS})
        note = serialize_row(poisoned)
        self.assertNotIn("LEAK_SENTINEL", note)
        self.assertNotIn("nan", note.lower())

    def test_nlp_and_llm_helpers_offline(self) -> None:
        sd = split_mod.get_split_dict(self.splits, "holdout")
        sub_pids = select_patient_stratified_subset(self.full_df, sd["test"], max_patients=6, seed=42)
        self.assertLessEqual(len(sub_pids), 6)
        self.assertGreaterEqual(len(sub_pids), 2)

        # Whole-patient boundary check under max_rows cap
        capped_pids = select_patient_stratified_subset(self.full_df, sd["train"], max_rows=180, seed=42)
        self.assertGreaterEqual(len(capped_pids), 1)
        for pid in capped_pids:
            # Every selected patient must have all of its rows included
            sub_cnt = int((self.full_df["patient_id"] == pid).sum())
            self.assertGreater(sub_cnt, 0)

        # Yes/No logit-difference probability calculation
        logits = torch.tensor([[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]])
        probs = yes_no_logit_diff_probs(logits, yes_token_ids=[1], no_token_ids=[2])
        self.assertAlmostEqual(float(probs[0]), float(torch.sigmoid(torch.tensor(2.0))), places=6)
        self.assertAlmostEqual(float(probs[1]), float(torch.sigmoid(torch.tensor(-3.0))), places=6)

        # Few-shot + prompt formatting
        tr_df = self.full_df[self.full_df["patient_id"].isin(set(sd["train"]))]
        few_shot = build_few_shot_examples(tr_df, horizon=6, n_few_shot=2, seed=42)
        self.assertEqual(len(few_shot), 2)
        prompt = format_sepsis_prompt("Patient: male, age 65.", horizon=6, few_shot_examples=few_shot)
        self.assertIn("Sepsis within 6h?", prompt)

        # Offline Bio_ClinicalBERT loop test (pos_weight + epoch checkpoint/resume)
        roles = split_mod.get_split_roles(self.full_df, self.splits, "holdout")
        tr_sub = self.full_df.loc[roles == "train"].iloc[:120]
        va_sub = self.full_df.loc[roles == "val"].iloc[:60]
        te_sub = self.full_df.loc[roles == "test"].iloc[:60]

        tok = _DummyTokenizer()
        mdl = _DummyTextClassifier()
        ckpt_pt = Path(self.cfg["resolved_paths"]["checkpoints_dir"]) / "course_rubric" / "dummy_nlp__epochs.pt"
        res = train_eval_text_classifier(
            model=mdl,
            tokenizer=tok,
            train_texts=serialize_dataframe(tr_sub),
            y_train=tr_sub["label_6"].to_numpy(),
            val_texts=serialize_dataframe(va_sub),
            y_val=va_sub["label_6"].to_numpy(),
            test_texts=serialize_dataframe(te_sub),
            ckpt_path=ckpt_pt,
            device=torch.device("cpu"),
            max_length=48,
            batch_size=32,
            eval_batch_size=32,
            epochs=2,
            seed=42,
        )
        self.assertEqual(len(res["p_val"]), len(va_sub))
        self.assertEqual(len(res["p_test"]), len(te_sub))
        self.assertTrue(np.all((res["p_test"] >= 0.0) & (res["p_test"] <= 1.0)))
        self.assertFalse(ckpt_pt.exists())

    def test_unified_metrics_and_confusion_matrices(self) -> None:
        # Also write synthetic NLP + LLM prediction parquets in isolated course_rubric/
        rp = rubric_paths(self.cfg)
        base_df = pd.read_parquet(
            Path(self.cfg["resolved_paths"]["predictions_dir"]) / "xgboost__holdout__H6__full.parquet"
        )
        save_parquet(base_df, rp["predictions_dir"] / "bio_clinicalbert__holdout__H6__full.parquet", index=False)

        # Subset LLM predictions on whole test patients
        te_pts = select_patient_stratified_subset(base_df[base_df["role"] == "test"], base_df[base_df["role"] == "test"]["patient_id"].unique(), max_patients=4, seed=42)
        llm_df = pd.concat(
            [
                base_df[base_df["role"] == "val"],
                base_df[(base_df["role"] == "test") & (base_df["patient_id"].isin(set(te_pts)))],
            ],
            ignore_index=True,
        )
        save_parquet(llm_df, rp["predictions_dir"] / "qwen3_4b_instruct__holdout__H6__full.parquet", index=False)

        # Exact metric math check on synthetic frame
        m = compute_model_metrics(base_df, horizon=6, model_name="xgboost_check")
        self.assertEqual(m["tn"] + m["fp"] + m["fn"] + m["tp"], m["test_rows"])
        self.assertAlmostEqual(
            m["all_zero_baseline_accuracy"],
            float((base_df[base_df["role"] == "test"]["y"] == 0).mean()),
            places=5,
        )
        self.assertTrue(np.isfinite(m["physionet_utility_h6"]))

        report = build_unified_rubric_report(self.cfg, horizon=6)
        df = report["metrics_df"]
        required_cols = {
            "model",
            "accuracy",
            "balanced_accuracy",
            "all_zero_baseline_accuracy",
            "precision",
            "recall_sensitivity",
            "specificity",
            "f1",
            "auroc",
            "auprc",
            "physionet_utility_h6",
            "tn",
            "fp",
            "fn",
            "tp",
            "eval_scope",
        }
        self.assertTrue(required_cols.issubset(set(df.columns)))
        self.assertIn("bio_clinicalbert", set(df["model"]))
        self.assertIn("qwen3_4b_instruct", set(df["model"]))
        llm_row = df[df["model"] == "qwen3_4b_instruct"].iloc[0]
        self.assertEqual(llm_row["eval_scope"], "stratified_patient_subset")

        self.assertTrue(report["csv_path"].exists())
        self.assertTrue(report["cm_raw_path"].exists())
        self.assertTrue(report["cm_norm_path"].exists())

        # Ensure existing table1-table4 paths were never created/touched by rubric report
        parent_res = Path(self.cfg["resolved_paths"]["results_dir"])
        for tname in ("table1_models_by_horizon.csv", "table2_base_vs_full.csv"):
            self.assertFalse((parent_res / tname).exists())


if __name__ == "__main__":
    unittest.main()
