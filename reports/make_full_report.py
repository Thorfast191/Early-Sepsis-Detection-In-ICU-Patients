"""Build reports/full_training_report.pdf from the full-run result files (results/run_01).

Usage (from the repository root, with the storage folder that holds 'Sepsis Detection/'):
    python reports/make_full_report.py "/path/to/My Drive"
Only matplotlib and pandas are needed. All numbers are read from the result CSVs; the
interpretation sentences were written for run_01 and should be re-read if the results change.
"""
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

STORE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SEPSIS_DRIVE_ROOT", "")
R = os.path.join(STORE, "Sepsis Detection", "results", "run_01")
FIG = os.path.join(R, "figures")
E = os.path.join(R, "error_analysis")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "full_training_report.pdf")
if not os.path.isdir(R):
    raise SystemExit(f"results folder not found: {R}")

W, H = 8.27, 11.69
LM, RM = 0.07, 0.93
ACCENT = "#1f4e79"
GREY = "#555555"
TITLE = "Early Sepsis Prediction: Full Training Report"


class Page:
    def __init__(self, pdf, number):
        self.pdf = pdf
        self.fig = plt.figure(figsize=(W, H))
        self.y = 0.94
        self.fig.text(LM, 0.025, "PhysioNet/CinC 2019, run_01 (all patients)", fontsize=7, color=GREY)
        self.fig.text(RM, 0.025, f"page {number}", ha="right", fontsize=7, color=GREY)

    def title(self, text, size=14):
        self.fig.text(LM, self.y, text, fontsize=size, weight="bold", color=ACCENT, va="top")
        self.y -= 0.03 if size < 18 else 0.045
        self.fig.add_artist(plt.Line2D([LM, RM], [self.y + 0.008, self.y + 0.008], color=ACCENT, lw=0.8))
        self.y -= 0.008

    def heading(self, text):
        self.y -= 0.004
        self.fig.text(LM, self.y, text, fontsize=10.5, weight="bold", color="#222222", va="top")
        self.y -= 0.022

    def para(self, text, size=8.6, width=108, color="#111111", bullet=False):
        prefix, indent = ("• ", "   ") if bullet else ("", "")
        lines = textwrap.wrap(text, width=width, initial_indent=prefix, subsequent_indent=indent)
        line_h = size / 72 / H * 1.45
        for line in lines:
            self.fig.text(LM + (0.01 if bullet else 0), self.y, line, fontsize=size, color=color, va="top")
            self.y -= line_h
        self.y -= line_h * 0.35

    def bullets(self, items, **kw):
        for it in items:
            self.para(it, bullet=True, **kw)

    def table(self, df, col_widths=None, size=7, row_h=0.0168, highlight=None):
        n = len(df) + 1
        height = n * row_h
        ax = self.fig.add_axes([LM, self.y - height, RM - LM, height])
        ax.axis("off")
        t = ax.table(cellText=df.astype(str).values.tolist(), colLabels=list(df.columns), loc="upper left",
                     cellLoc="center", colWidths=col_widths, bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(size)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor("#bbbbbb")
            cell.set_linewidth(0.4)
            if r == 0:
                cell.set_facecolor("#dde6f0")
                cell.set_text_props(weight="bold")
            elif highlight and highlight(r - 1, c):
                cell.set_facecolor("#fff2cc")
        self.y -= height + 0.014

    def image(self, path, height=0.3, caption=None):
        img = plt.imread(path)
        h, w = img.shape[:2]
        box_w = RM - LM
        draw_h = min(height, box_w * (h / w) * (W / H))
        draw_w = draw_h / (h / w) / (W / H)
        ax = self.fig.add_axes([LM + (box_w - draw_w) / 2, self.y - draw_h, draw_w, draw_h])
        ax.imshow(img)
        ax.axis("off")
        self.y -= draw_h + 0.008
        if caption:
            self.para(caption, size=7.5, color=GREY)

    def done(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def f3(x):
    return f"{x:.3f}"


# ---------------- data ----------------
shapes = pd.read_csv(os.path.join(R, "faculty_preprocessing_shapes.csv"))
summary = pd.read_csv(os.path.join(R, "summary_table.csv"))
gap = pd.read_csv(os.path.join(R, "stats_generalisation_gap.csv"))
paired = pd.read_csv(os.path.join(R, "stats_paired_novel_vs_base.csv"))
mc = pd.read_csv(os.path.join(R, "model_comparison.csv"))
cost = pd.read_csv(os.path.join(R, "cost_results.csv"))
e1 = pd.read_csv(os.path.join(E, "E1_lead_time.csv"))
e2 = pd.read_csv(os.path.join(E, "E2_false_alarms.csv"))
e3 = pd.read_csv(os.path.join(E, "E3_subgroups.csv"))
e4 = pd.read_csv(os.path.join(E, "E4_calibration.csv"))
e5 = pd.read_csv(os.path.join(E, "E5_disagreement.csv"))
e6 = pd.read_csv(os.path.join(E, "E6_observation_intensity.csv"))
lime = pd.read_json(os.path.join(R, "ml_lime_top_features.json"))

model_rows = mc[mc.split == "MODEL"].sort_values("rank AUPRC")
best = model_rows.iloc[0]
n_rows = int(shapes.loc[shapes.step.str.startswith("rows used"), "rows"].iloc[0])
septic_test = int(e5.septic_patients.iloc[0])
non_septic_test = int(e2.non_septic_patients.iloc[0])


def summ(model, strategy, arm, col):
    return summary[(summary.model == model) & (summary.strategy == strategy) & (summary.arm == arm)][col].iloc[0]


def pdiff(strategy, model, horizon=24):
    r = paired[(paired.strategy == strategy) & (paired.model == model) & (paired.horizon == horizon)].iloc[0]
    return r


def gapv(arm, model, horizon=24):
    return gap[(gap.arm == arm) & (gap.model == model) & (gap.horizon == horizon)
               & (gap.internal == "mean(S1,S3)")].iloc[0]


pages = [0]


def new_page(pdf):
    pages[0] += 1
    return Page(pdf, pages[0])


with PdfPages(OUT) as pdf:
    # ================= page 1: summary =================
    p = new_page(pdf)
    p.title(TITLE, size=18)
    p.para("notebooks/00_full_ablation.ipynb, QUICK_MODE = False  |  run 25-28 November 2026 on a MacBook Air (Apple M4; "
           "DL on the Apple GPU, XGBoost on the CPU)  |  results: Sepsis Detection/results/run_01", size=8, color=GREY)
    p.heading("Data")
    p.para(f"PhysioNet/CinC Challenge 2019: 40,336 ICU patients from two hospitals, 1,552,210 hourly rows. After "
           f"preprocessing, 39,906 patients and {n_rows:,} patient-hours before sepsis onset are used. Patients are split "
           f"80/20 by patient (stratified on sepsis x hospital, seed 42): 27,135 training, 4,789 validation and 7,982 test "
           f"patients ({septic_test} septic). The main task is predicting sepsis within the next 24 hours from each hour "
           f"(positive rate about 3.5%). BASE = the faculty pipeline (19 features); NOVEL = BASE plus 322 leakage-free "
           f"features (observation process, patient baseline, clinical scores, trajectories, time-decay imputation).")
    p.heading("Main findings")
    xb, xn = pdiff("S1", "xgb"), pdiff("S1", "logreg")
    gx_b, gx_n = gapv("BASE", "xgb"), gapv("NOVEL", "xgb")
    gl_b, gl_n = gapv("BASE", "logreg"), gapv("NOVEL", "logreg")
    p.bullets([
        f"Best model overall: {best.model} ({best.variant.replace('_', ' ')} loss) with NOVEL features, test AUROC "
        f"{best['NOVEL AUROC [CI]']} and AUPRC {best['NOVEL AUPRC [CI]']} (24 h). The top 13 places are all XGBoost, "
        f"Stacking, Blending or AdaBoost; the best DL model (tuned Transformer, NOVEL, AUROC 0.798, AUPRC 0.180) is 14th.",
        f"NOVEL features help inside a hospital. On the random split S1 they raise AUROC by {xb.auroc_diff:+.3f} "
        f"[{xb.auroc_diff_lo:+.3f}, {xb.auroc_diff_hi:+.3f}] for XGBoost and {xn.auroc_diff:+.3f} for logistic "
        f"regression, and the gain is significant on S1, S2 and S3 for both models.",
        f"NOVEL features do not transfer to the other hospital. The internal-to-external AUROC drop grows from "
        f"{gx_b.gap:.3f} to {gx_n.gap:.3f} for XGBoost and from {gl_b.gap:.3f} to {gl_n.gap:.3f} for logistic regression. "
        f"In the cross-hospital check NOVEL lowers AUPRC for all four selected models.",
        "Resampling (SMOTE, ADASYN, BorderlineSMOTE) never helps: for every model the tuned model without resampling "
        "has the higher AUPRC. Class weighting inside the model already handles the imbalance.",
        "The Onset-Aware Cost (OAC) and focal loss perform the same as plain BCE (all within about 0.01 AUPRC), "
        "for XGBoost and for the GRU, at 24 h and 48 h.",
        "NOVEL features hurt the recurrent DL models (GRU, LSTM, TCN) but help all tree models; the DL sequence models "
        "already see 24 hours of history, so the trajectory features add little and add noise.",
    ], size=8.4)
    p.heading("What was run")
    done = pd.DataFrame([
        ["1-2", "Faculty and novel preprocessing, feature matrices", "BASE 19 / NOVEL 341 features"],
        ["3", "Ablation 1: BASE vs NOVEL x 4 split strategies x 4 horizons", "XGBoost + logistic regression"],
        ["4", "Ablation 2: 8 ML models, default / tuned / 3 resamplers", "92 jobs (incl. cross-hospital)"],
        ["5", "Ablation 3: MLP, GRU, LSTM, TCN, Transformer", "32 jobs (incl. cross-hospital)"],
        ["6", "Ablation 4: 7 loss functions incl. OAC", "56 jobs, XGBoost + GRU, 24 h and 48 h"],
        ["7", "Ablation 5: error analysis E1-E7", "lead time, alarms, subgroups, calibration, ..."],
        ["8", "Cross-hospital check and final ranking", "best 2 ML + best 2 DL, both directions"],
    ], columns=["Sec.", "Content", "Size"])
    p.table(done, col_widths=[0.07, 0.55, 0.38], size=7.3, row_h=0.018)
    p.para("All sections finished. The run was interrupted twice (the battery ran out once, and the Mac slept while the "
           "lid was closed) and resumed from its checkpoints each time; all 74 jobs saved before the power loss were "
           "checked and reloaded intact.", size=8, color=GREY)
    p.done()

    # ================= page 2: preprocessing + ablation 1 =================
    p = new_page(pdf)
    p.title("1-2. Preprocessing")
    sh = shapes.copy()
    sh["rows"] = sh["rows"].map(lambda v: f"{v:,}")
    sh["missing values"] = sh["missing values"].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    sh["step"] = sh["step"].map(lambda s: textwrap.shorten(s, 72))
    p.table(sh[["step", "rows", "columns", "missing values"]], col_widths=[0.62, 0.13, 0.1, 0.15], size=7)
    p.para("Imputation and scaling are fitted on training patients only. Only the hours before sepsis onset are used "
           "for modelling, so no model ever sees data from after onset.", size=8.3)

    p.title("3. Ablation 1: features x split strategy x horizon")
    p.para("Test AUROC and AUPRC [95% bootstrap CI] at the 24 h horizon. S1 random train/val/test, S2 train/test, "
           "S3 patient 5-fold CV, S4 train on one hospital and test on the other (mean of both directions).", size=8.3)
    rows = []
    for model, name in [("xgb", "XGBoost"), ("logreg", "Log. regression")]:
        for s in ["S1", "S2", "S3", "S4"]:
            d = pdiff(s, model)
            rows.append([name, s, summ(model, s, "BASE", "AUROC H24"), summ(model, s, "NOVEL", "AUROC H24"),
                         f"{d.auroc_diff:+.3f}", summ(model, s, "BASE", "AUPRC H24"),
                         summ(model, s, "NOVEL", "AUPRC H24")])
    t = pd.DataFrame(rows, columns=["Model", "Split", "BASE AUROC", "NOVEL AUROC", "diff", "BASE AUPRC", "NOVEL AUPRC"])
    p.table(t, col_widths=[0.15, 0.06, 0.18, 0.18, 0.07, 0.18, 0.18], size=6.9,
            highlight=lambda r, c: t.iloc[r]["Split"] == "S4")
    ba = pdiff("S4 B->A", "logreg")
    p.bullets([
        "Within a hospital (S1-S3) NOVEL is clearly better for both models, at every horizon. The split strategy "
        "changes the numbers by about 0.01-0.03 only, so the results do not depend on one lucky split.",
        f"Across hospitals (S4, highlighted) the NOVEL advantage disappears: XGBoost is unchanged and logistic "
        f"regression gets worse, most of all when trained on hospital B and tested on A (AUROC {ba.auroc_diff:+.3f}).",
        f"Generalisation gap at 24 h (mean of S1 and S3 minus S4): XGBoost {gx_b.gap:.3f} (BASE) vs {gx_n.gap:.3f} "
        f"(NOVEL); logistic regression {gl_b.gap:.3f} vs {gl_n.gap:.3f}. Part of what NOVEL learns is how each hospital "
        "measures its patients, which does not carry over. The inductive P2 variant (hospital encoding without the "
        "test hospital) recovers only a little of this.",
        "Longer horizons give higher AUPRC (more positive rows) while AUROC stays flat: XGBoost NOVEL S1 AUPRC is "
        f"{summ('xgb', 'S1', 'NOVEL', 'AUPRC H6').split()[0]} at 6 h and {summ('xgb', 'S1', 'NOVEL', 'AUPRC H48').split()[0]} at 48 h.",
    ], size=8.3)
    p.image(os.path.join(FIG, "a04_auroc_vs_horizon.png"), height=0.2,
            caption="Figure 1. XGBoost AUROC against the prediction horizon for every split strategy.")
    p.done()

    # ================= page 3: ML and DL =================
    p = new_page(pdf)
    p.title("4-5. Ablations 2 and 3: ML and DL models (24 h)")
    top = model_rows.head(16)
    tt = pd.DataFrame({
        "Rank": top["rank AUPRC"].astype(int), "Track": top.track, "Model": top.model,
        "Variant": (top.variant + top.resampler.map(lambda r: "" if r == "none" else f" + {r}")).str.replace("_", " "),
        "BASE AUROC": top["BASE AUROC [CI]"], "BASE AUPRC": top["BASE AUPRC [CI]"],
        "NOVEL AUROC": top["NOVEL AUROC [CI]"], "NOVEL AUPRC": top["NOVEL AUPRC [CI]"],
    })
    p.para(f"Top 16 of {len(model_rows)} models on the shared patient split, ranked by the mean of BASE and NOVEL test "
           "AUPRC. COST rows are the loss-function variants of section 6.", size=8.3)
    p.table(tt, col_widths=[0.05, 0.06, 0.1, 0.17, 0.155, 0.155, 0.155, 0.155], size=6.2, row_h=0.016)
    # resampling summary
    res = []
    for m in ["XGBoost", "Stacking", "Blending", "AdaBoost", "RandomForest", "SVM", "KNN", "DecisionTree"]:
        sub = model_rows[(model_rows.model == m) & (model_rows.variant == "tuned")]
        row = [m]
        for r in ["none", "SMOTE", "ADASYN", "BorderlineSMOTE"]:
            x = sub[sub.resampler == r]
            row.append("" if x.empty else f"{x['BASE AUPRC'].iloc[0]:.3f} / {x['NOVEL AUPRC'].iloc[0]:.3f}")
        res.append(row)
    rt = pd.DataFrame(res, columns=["Tuned model", "no resampling", "SMOTE", "ADASYN", "BorderlineSMOTE"])
    p.para("Effect of resampling: test AUPRC, BASE / NOVEL.", size=8.3)
    p.table(rt, col_widths=[0.2, 0.2, 0.2, 0.2, 0.2], size=6.9, highlight=lambda r, c: c == 1)
    p.bullets([
        "All good models are close: AUROC 0.79-0.82 and AUPRC 0.17-0.20 with NOVEL features; the top 13 overlap in "
        "their confidence intervals, so the order among them is not decisive. XGBoost is the most consistent choice.",
        "Tuning matters for the weak defaults (default Decision Tree AUROC 0.55, KNN 0.60, SVM 0.62 on BASE) and "
        "much less for the boosted models.",
        "Resampling lowers AUPRC for every model (highlighted column = best). SVM gets worse with NOVEL features "
        "(trained on 20,000 rows only), KNN suffers from the 341 dimensions.",
        "DL: tuned Transformer, TCN and MLP reach the same level as the tree models on BASE features (AUROC about "
        "0.79). Recurrent models lose with NOVEL features (GRU default AUPRC 0.175 to 0.110). Sequence length 12, 24 "
        "or 48 hours makes no real difference for the GRU.",
    ], size=8.2)
    p.done()

    # ================= page 4: cross-hospital + cost =================
    p = new_page(pdf)
    p.title("8. Cross-hospital check of the best 2 ML and best 2 DL models")
    xh = mc[mc.split != "MODEL"].copy()
    xh["Direction"] = xh.split.map({"S4_0": "train A, test B", "S4_1": "train B, test A"})
    xt = xh[["Direction", "track", "model", "BASE AUROC [CI]", "BASE AUPRC [CI]", "NOVEL AUROC [CI]",
             "NOVEL AUPRC [CI]"]]
    xt.columns = ["Direction", "Track", "Model", "BASE AUROC", "BASE AUPRC", "NOVEL AUROC", "NOVEL AUPRC"]
    p.table(xt, col_widths=[0.15, 0.06, 0.12, 0.1675, 0.1675, 0.1675, 0.1675], size=6.8)
    p.bullets([
        "Tuned XGBoost is the most robust model in both directions (AUROC 0.74-0.77) and loses only about 0.03-0.05 "
        "AUROC compared with the internal test set.",
        "With NOVEL features the ML models keep or slightly improve AUROC but lose AUPRC; the DL models lose a lot "
        "(GRU trained on B and tested on A: AUPRC 0.173 to 0.077). A model that will be used in a new hospital "
        "should use BASE features, or NOVEL features with a tree model only.",
    ], size=8.3)

    p.title("6. Ablation 4: loss functions, incl. Onset-Aware Cost")
    c = cost[(cost.split == "MODEL")]
    au = c[c.metric == "auprc"].pivot_table(index=["model", "variant"], columns=["feature_set", "horizon"], values="value")
    se = c[c.metric == "sensitivity_spec90"].pivot_table(index=["model", "variant"], columns=["feature_set", "horizon"],
                                                         values="value")
    ct = pd.DataFrame({
        "Model": [i[0] for i in au.index], "Loss": [i[1].replace("_", " ") for i in au.index],
        "AUPRC BASE 24h": au[("BASE", 24)].map(f3).values, "AUPRC NOVEL 24h": au[("NOVEL", 24)].map(f3).values,
        "AUPRC NOVEL 48h": au[("NOVEL", 48)].map(f3).values,
        "Sens@90%spec NOVEL 24h": se[("NOVEL", 24)].map(f3).values,
    })
    p.table(ct, col_widths=[0.11, 0.19, 0.16, 0.16, 0.16, 0.22], size=6.9,
            highlight=lambda r, c: ct.iloc[r]["Loss"] == "bce")
    p.para("Highlighted: plain BCE, the reference. Every loss is within about 0.01 AUPRC and 0.02 sensitivity of BCE "
           "for XGBoost, and OAC-C / OAC-full are slightly worse for the GRU with NOVEL features. OAC does not improve "
           "early detection here (see also E1 on the next page), so BCE remains the recommended loss. OAC also "
           "makes the probabilities slightly over-confident (E4).", size=8.3)
    p.image(os.path.join(FIG, "cost", "c01_losses_H24.png"), height=0.22,
            caption="Figure 2. Test metrics for every loss function at the 24 h horizon.")
    p.done()

    # ================= page 5: error analysis =================
    p = new_page(pdf)
    p.title("7. Ablation 5: error analysis (E1-E7)")
    sel = ["ML-2 XGBoost tuned BASE", "ML-2 XGBoost tuned NOVEL", "ML-1 AdaBoost tuned NOVEL",
           "DL-1 Transformer tuned NOVEL", "DL-2 GRU tuned NOVEL", "COST-XGBoost XGBoost bce NOVEL",
           "COST-XGBoost XGBoost oac_full NOVEL"]
    lt = e1.pivot_table(index="model_id", columns="hours_before_onset", values="sensitivity").loc[sel,
                                                                                                    ["0-6", "6-12", "12-24", "24-48"]]
    lt = lt.round(2).reset_index()
    fa = e2.set_index("model_id")
    cal = e4[e4.scope == "all"].set_index("model_id")
    lt["alarms/day"] = lt.model_id.map(fa["false_alarms_per_patient_day"]).round(2)
    lt["non-septic w/ alarm"] = lt.model_id.map(fa["non_septic_patients_with_alarm"]).map(lambda v: f"{v:.0%}")
    lt["ECE"] = lt.model_id.map(cal["ece"]).round(3)
    lt = lt.rename(columns={"model_id": "Model"})
    p.para("E1 sensitivity by hours before onset, E2 false alarms, and E4 calibration error (ECE, lower is better). "
           f"Test set: {septic_test} septic and {non_septic_test:,} non-septic patients.", size=8.3)
    p.table(lt, col_widths=[0.3, 0.07, 0.07, 0.07, 0.07, 0.11, 0.17, 0.14], size=6.8,
            highlight=lambda r, c: c == 7 and float(lt.iloc[r, 7]) > 0.1)
    q = e6[e6.model_id == "ML-2 XGBoost tuned NOVEL"].set_index("lab_quartile")
    p.bullets([
        "E1: models catch about 50-59% of septic hours at the alarm threshold, and sensitivity does not drop for "
        "earlier windows (24-48 h before onset is as good as 0-6 h). NOVEL features improve the early windows for the "
        "tree models (XGBoost 24-48 h: 0.55 to 0.59).",
        "E2: about 2.3-2.5 false alarms per patient-day for every model, but NOVEL features cut the share of "
        "non-septic patients who ever get an alarm by about a third (XGBoost 26% to 19%, GRU 20% to 14%).",
        "E4: models trained with class weights (all tuned ML and DL models) strongly over-predict risk, e.g. tuned "
        "XGBoost predicts 0.35 on average against a true rate of 0.035 (ECE 0.31-0.34). Plain BCE models are well "
        "calibrated (ECE 0.003-0.011); OAC is mildly over-confident (ECE about 0.03). Rankings (AUROC/AUPRC) are "
        "unaffected; probabilities must be recalibrated before being shown as risks.",
        f"E6: sepsis is missed most often in patients with the fewest lab tests: tuned XGBoost (NOVEL) misses "
        f"{q.loc['Q1 (least measured)', 'fnr']:.0%} of septic hours in the least-measured quartile vs "
        f"{q.loc['Q3', 'fnr']:.0%} in Q3.",
        "E5: BASE and NOVEL miss largely the same septic patients, but NOVEL gets many more patients right overall "
        "(McNemar p < 1e-50 for XGBoost and AdaBoost). ML and DL models also miss the same hard cases.",
    ], size=8.2)
    p.image(os.path.join(FIG, "error_analysis", "E6_observation_intensity.png"), height=0.2,
            caption="Figure 3. Missed sepsis (FNR), false-alarm rate and AUROC by how often labs were measured.")
    p.done()

    # ================= page 6: subgroups, LIME, notes =================
    p = new_page(pdf)
    p.title("Subgroups (E3) and explanations (LIME)")
    sg = e3[e3.model_id == "ML-2 XGBoost tuned NOVEL"]
    sg = sg[sg.subgroup.isin(["hospital", "icu_type", "age_group", "gender"])]
    st = pd.DataFrame({"Subgroup": sg.subgroup, "Value": sg.value, "Patients": sg.patients.map(lambda v: f"{v:,}"),
                       "AUROC": sg.auroc.map(f3), "AUPRC": sg.auprc.map(f3), "Missed (FNR)": sg.fnr.map(f3),
                       "False pos. (FPR)": sg.fpr.map(f3)})
    p.para("Tuned XGBoost with NOVEL features on the test set, by subgroup.", size=8.3)
    p.table(st, col_widths=[0.15, 0.13, 0.12, 0.15, 0.15, 0.15, 0.15], size=6.9)
    p.para("Performance is even across hospitals, ICU types, age groups and sexes (AUROC 0.80-0.83); no subgroup is "
           "clearly disadvantaged. Hospital B has fewer false positives but misses slightly more sepsis.", size=8.3)
    lb = lime[lime.feature_set == "BASE"].iloc[0]
    ln = lime[lime.feature_set == "NOVEL"].iloc[0]
    tb = ", ".join(list(lb.top_features)[:6])
    tn = ", ".join(list(ln.top_features)[:8])
    p.heading("LIME: most important features (tuned AdaBoost)")
    p.bullets([f"BASE: {tb}.",
               f"NOVEL: {tn}.",
               "ICU length of stay (ICULOS) and time since hospital admission dominate both. With NOVEL features the "
               "model also relies on missingness and measurement timing (sofa_cardio_missing, FiO2_hsince) and on "
               "deviations from the patient's own baseline (TroponinI_dev, Fibrinogen_dev), i.e. on how a patient is "
               "monitored as well as on their values. This explains why NOVEL helps within a hospital and transfers "
               "less well to the other one."], size=8.3)

    p.title("Limitations and notes for the write-up")
    p.bullets([
        "The classic ML models were trained on a stratified sample of 50,000 training rows (SVM: 20,000) to keep "
        "training feasible on a laptop; DL models used all 946,724 training rows. All models were evaluated on the "
        "full test set (279,451 rows, 7,982 patients).",
        "Threshold-based metrics (accuracy, F1, confusion matrices at 0.5) are misleading for the class-weighted "
        "models because of their calibration (E4). Report AUROC, AUPRC and sensitivity at 90% specificity.",
        "Most numbers come from one patient split with seed 42; the split ablation (S1-S3) shows that the conclusions "
        "hold across split strategies. Confidence intervals are patient-level bootstrap intervals.",
        "Track A/B were run at the 24 h horizon only (RUN_H48 = False); the cost ablation and ablation 1 also cover "
        "48 h. The v2 arms of ablation 1 were not run (RUN_V2 = False).",
        "ICULOS is the strongest single predictor. Part of the signal is the timing of sepsis in the ICU stay rather "
        "than physiology, which is a known property of this dataset.",
    ], size=8.3)
    p.heading("Recommendation")
    p.para("For deployment in the hospitals the model was trained on: tuned XGBoost with NOVEL features and plain BCE "
           "loss, recalibrated on the validation set. For a new hospital: XGBoost with BASE features. Resampling and "
           "the OAC loss can be dropped; they add training time without improving results.", size=8.5)
    p.done()

print("wrote", OUT, "pages:", pages[0])
