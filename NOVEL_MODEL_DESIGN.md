# `RIGOR-Sepsis`: Regime-Invariant Gated Observation-Residual Boosting

**Canonical Model Name:** `RIGOR-Sepsis` (`model="rigor_sepsis"`, implemented in [src/models/rigor_sepsis.py](src/models/rigor_sepsis.py))

---

## 1. Ground-Truth Diagnosis from `run_01.ipynb`

Analysis of the completed 28 `holdout__full` jobs (`39,906` kept patients, `1,395,348` pre-onset rows; H6 positive rate `1.0%`) and `processed/preprocessing_report.md` revealed three key bottlenecks:

1. **Site-invariance screening removes strong clinical predictors alongside hospital fingerprints:**
   On Holdout (`n_features=250`), domain-AUROC `> 0.70` appropriately dropped pure ordering fingerprints (`HCO3:obs` `0.9895`, `Chloride:obs` `0.982`, `BaseExcess:obs` `0.9502`, `PTT:obs` `0.911`), **but** also removed predictive clinical trajectory/value units (`Temp:traj` `0.9163`, `Temp:value` `0.8477`, `DBP:traj` `0.8005`, `Creatinine:value` `0.7942`, `pulse_pressure:score` `0.7041`, `sofa:traj` `0.7038`, `iCalcium:obs` `0.7008`). Conversely, cross-hospital splits (`cross_A_to_B`, `cross_B_to_A`) skip site screening (`351` features), exposing models to severe level and measurement-cadence shift.
2. **Severe H6 calibration and context/leaf starvation:**
   - `xgboost` leads Holdout (`0.8442` AUROC / `0.0675` AUPRC / `0.2828` H6 Utility), while `tcn` (`0.8304` AUROC, `pos_weight=99.09`) and `gru` (`0.8115` AUROC) suffer from aggressive `pos_weight` probability inflation and short `24h` context.
   - `xrfm` (`50k` rows $\times 1.0\%$ positives) drops to `0.6884` AUROC at H6 vs. `0.8155` at H48 due to positive leaf starvation.
   - `tabicl` (`TabICLv2`, `context_size=10,000`) achieves competitive `0.0613` H6 AUPRC despite wide `250`-feature tables exceeding its `<= 100`-feature pretraining envelope.
3. **Need for dual Holdout + Cross-Hospital robustness:**
   A strong novel model must preserve/recover patient-level trajectories lost in site screening without leaking hospital-level baselines, stay calibrated for H6 PhysioNet utility, and avoid overfitting to hospital-specific ordering cadences.

---

## 2. Architecture: Four Modular Pillars

### Pillar 1 — Patient-Anchored Causal Recovery + Decoupled Observation Gate
(`use_patient_anchored_recovery: true`)

For key physiological and clinical-score signals $v \in \{\text{HR}, \text{SBP}, \text{MAP}, \text{DBP}, \text{Resp}, \text{Temp}, \text{O2Sat}, \text{Creatinine}, \text{pulse\_pressure}, \text{sofa}, \text{shock\_index}\}$, we compute strictly causal expanding within-patient deviations at every hour $t$:
$$\Delta^{\text{first}}_v(t) = x_v(t) - x_v(t_0), \quad \Delta^{\mu}_v(t) = x_v(t) - \bar{x}_{v, 1:t},$$
$$\Delta^{\min}_v(t) = x_v(t) - \min_{s \le t} x_v(s), \quad \Delta^{\max}_v(t) = x_v(t) - \max_{s \le t} x_v(s), \quad z^{\text{run}}_v(t) = \frac{x_v(t) - \bar{x}_{v, 1:t}}{\hat{\sigma}_{v, 1:t} + 10^{-3}}.$$
Because hospital-wide level offsets cancel inside $x_v(t) - \text{patient\_baseline}(t)$, this recovers trajectory information dropped by site-invariance screening without touching target-hospital data. Median imputation and `StandardScaler` are fitted strictly on `train` patients.

We partition features into physiological/anchored channels $X_{\text{phys}}$ and observation-process channels $X_{\text{obs}}$ (`*_hsince`, `*_rate`, `*_ever`, `*_missing`). During training, patient-level stochastic observation dropout (`obs_dropout_p = 0.4`) zeros $X_{\text{obs}}$ to prevent reliance on hospital ordering cadences; at evaluation time, $X_{\text{obs}}$ can be scaled by `obs_alpha` $\in \{0.0, 0.5, 1.0\}$.

### Pillar 2 — Long-Context Multi-Scale Causal Temporal Stream
(`use_temporal_residual: true`)

`LongContextCausalTCN` processes `seq_len = 48` causal hourly windows via 4 dilated residual blocks ($d \in \{1, 2, 4, 8\}$; receptive field $61 > 48$) concatenated with strictly causal masked window summaries (mean, max, min, and last-minus-first-valid delta). Training uses `sqrt(n_neg / n_pos)` BCE weighting (or optional focal BCE) with CUDA BF16/FP16 AMP across 5-fold patient-grouped `StratifiedGroupKFold` (plus an inner 10% patient-grouped early-stopping slice inside each training fold) to produce leak-free `oof_logits` on `train`, calibrated by validation-only temperature scaling:
$$z^{\text{tcn}}_{\text{cal}} = \frac{z^{\text{tcn}}}{T_{\text{val}}}, \quad T_{\text{val}} = \arg\min_{T \in [0.1, 10]} \text{BCE}\!\left(\sigma(z^{\text{tcn}}_{\text{val}} / T),\, y_{\text{val}}\right).$$

### Pillar 3 — Label-Free Care-Regime Pseudo-Environments + CVaR-DRO Residual XGBoost
(`use_pseudo_env_dro: true`)

Inspired by Anchor Boosting (`arXiv:2507.21783`) and CVaR Anchor Regression (`arXiv:2609.27034`), we cluster unique training patients **without using sepsis labels** into $K=4$ care-regime pseudo-environments via `MiniBatchKMeans` on patient-mean $X_{\text{obs}}$. A residual GPU XGBoost booster (`tree_method="hist"`, `eval_metric="aucpr"`) takes $m_0 = \lambda_{\text{margin}} z^{\text{tcn}}_{\text{cal}}$ as `base_margin` and updates sample weights over `n_dro_rounds = 3` stages toward the worst-performing CVaR tail environments ($\alpha_{\text{CVaR}} = 0.5$, clipped to $[0.5, 2.0]$):
$$w_e^{(r+1)} \propto w_e^{(r)} \exp\!\left(\eta_{\text{dro}} \cdot \mathbb{I}[e \in \text{Tail}_\alpha(\bar{\ell}^{(r)})]\, (\bar{\ell}_e^{(r)} - \bar{\ell}^{(r)})\right).$$
Regularization candidates (`max_depth`, `min_child_weight`, `reg_lambda`, `colsample_bytree`) are selected strictly on `val` AUPRC (`tune_gbdt: true`).

### Pillar 4 — Width-Safe Bagged `TabICLv2` + Prior Correction + Val-Only Non-Negative Fusion
(`use_tabicl_bags: true`)

To respect `TabICLv2`'s (`arXiv:2602.11139`, `tabicl==2.2.1`) $\le 100$-feature pretraining regime, we select $B=3$ subspaces of $\le 96$ features each (top gain, pure physiological/anchored, and strided diverse views). Each bag fits `TabICLClassifier(kv_cache="repr")` on a positive-enriched context (`max_context_rows=20,000`, `target_pos_rate=0.10`, zero SMOTE), then applies exact Bayes prior-odds shift back to the true training prevalence $\pi_{\text{true}}$ followed by validation-only `DistPFN-T` temperature scaling (`arXiv:2605.04363`):
$$\text{logit}(p_{\text{corr}}) = \text{logit}(p_{\text{raw}}) + \text{logit}(\pi_{\text{true}}) - \text{logit}(\pi_{\text{sub}}), \qquad z^{\text{tabicl}}_{\text{cal}} = \frac{\bar{z}_{\text{bags}}}{T_{\text{distpfn-t}}}.$$
Finally, non-negative L2-regularized logistic fusion (`w >= 0` via `L-BFGS-B`) combines `residual_gbdt` and `tabicl_bags` logits strictly on `val_df`, logging per-pillar AUROC/AUPRC warnings if any stream lags.

---

## 3. Ablation Ladder & References

- **`RIGOR-A`**: Pillars 1 + 2 + 3 (`use_pseudo_env_dro=false`, `obs_dropout_p=0.0`, `use_tabicl_bags=false`) — isolates patient-anchored recovery + 48h TCN residual boosting.
- **`RIGOR-B`**: `RIGOR-A` + CVaR-DRO pseudo-environments & `obs_dropout_p=0.4` (+ `obs_alpha` $\in \{0.0, 0.5, 1.0\}$ cross-hospital sweep).
- **`RIGOR-C` (`RIGOR-Sepsis`)**: Full 4-pillar model adding width-safe bagged `TabICLv2` + DistPFN-T + val fusion.

### References
1. Reyna et al. (2020). *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*. Critical Care Medicine.
2. Londschien, M., Burger, M., Rätsch, G., & Bühlmann, P. (2025). *Domain Generalization and Adaptation in Intensive Care with Anchor Regression* (`arXiv:2507.21783`).
3. *CVaR anchor regression protects against rare shifts* (2026). (`arXiv:2609.27034`).
4. Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026). *TabICLv2: A better, faster, scalable, and open tabular foundation model* (`arXiv:2602.11139`).
5. *Mitigating Label Shift in Tabular In-Context Learning via Test-Time Posterior Adjustment (DistPFN / DistPFN-T)* (2026). (`arXiv:2605.04363`).
