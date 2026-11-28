"""Build the smoke-test summary PDF from the quick-mode result files (matplotlib only)."""
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

PROJ = sys.argv[1]
R = os.path.join(PROJ, "data/data_store/Sepsis Detection/results/run_01_quick")
FIG = os.path.join(R, "figures")
OUT = os.path.join(PROJ, "reports", "smoke_test_summary.pdf")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

W, H = 8.27, 11.69          # A4 portrait, inches
LM, RM = 0.07, 0.93         # margins (figure fraction)
ACCENT = "#1f4e79"
GREY = "#555555"


class Page:
    """One A4 page with a moving cursor from top to bottom."""

    def __init__(self, pdf, number):
        self.pdf = pdf
        self.fig = plt.figure(figsize=(W, H))
        self.y = 0.94
        self.fig.text(RM, 0.025, f"Smoke test summary  |  page {number}", ha="right", fontsize=7, color=GREY)

    def title(self, text, size=15):
        self.fig.text(LM, self.y, text, fontsize=size, weight="bold", color=ACCENT, va="top")
        self.y -= 0.032 if size < 18 else 0.045
        self.fig.add_artist(plt.Line2D([LM, RM], [self.y + 0.008, self.y + 0.008], color=ACCENT, lw=0.8))
        self.y -= 0.008

    def heading(self, text):
        self.y -= 0.006
        self.fig.text(LM, self.y, text, fontsize=11, weight="bold", color="#222222", va="top")
        self.y -= 0.024

    def para(self, text, size=9, width=105, color="#111111", bullet=False):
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

    def table(self, df, col_widths=None, size=7.2, row_h=0.0175, header_color="#dde6f0", highlight=None):
        n = len(df) + 1
        height = n * row_h
        ax = self.fig.add_axes([LM, self.y - height, RM - LM, height])
        ax.axis("off")
        t = ax.table(cellText=df.values.tolist(), colLabels=list(df.columns), loc="upper left",
                     cellLoc="center", colWidths=col_widths, bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(size)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor("#bbbbbb")
            cell.set_linewidth(0.4)
            if r == 0:
                cell.set_facecolor(header_color)
                cell.set_text_props(weight="bold")
            elif highlight and highlight(r - 1, c):
                cell.set_facecolor("#fff2cc")
        self.y -= height + 0.015

    def image(self, path, height=0.3, caption=None):
        img = plt.imread(path)
        h, w = img.shape[:2]
        box_w = RM - LM
        draw_h = min(height, box_w * (h / w) * (W / H))
        draw_w = draw_h / (h / w) / (W / H)
        left = LM + (box_w - draw_w) / 2
        ax = self.fig.add_axes([left, self.y - draw_h, draw_w, draw_h])
        ax.imshow(img)
        ax.axis("off")
        self.y -= draw_h + 0.008
        if caption:
            self.para(caption, size=7.5, color=GREY)

    def done(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def short(ci):
    return str(ci).replace(" [", "\n[")


# ---------------- data ----------------
shapes = pd.read_csv(os.path.join(R, "faculty_preprocessing_shapes.csv"))
summary = pd.read_csv(os.path.join(R, "summary_table.csv"))
gap = pd.read_csv(os.path.join(R, "stats_generalisation_gap.csv"))
mc = pd.read_csv(os.path.join(R, "model_comparison.csv"))
cost = pd.read_csv(os.path.join(R, "cost_results.csv"))
E = os.path.join(R, "error_analysis")
e1 = pd.read_csv(os.path.join(E, "E1_lead_time.csv"))
e2 = pd.read_csv(os.path.join(E, "E2_false_alarms.csv"))
e4 = pd.read_csv(os.path.join(E, "E4_calibration.csv"))
e6 = pd.read_csv(os.path.join(E, "E6_observation_intensity.csv"))

page_no = [0]


def new_page(pdf):
    page_no[0] += 1
    return Page(pdf, page_no[0])


with PdfPages(OUT) as pdf:
    # ---------- page 1: verdict ----------
    p = new_page(pdf)
    p.title("Early Sepsis Prediction: Smoke Test Summary", size=18)
    p.para("Quick-mode run of notebooks/00_full_ablation.ipynb  |  25 November 2026  |  MacBook Air (Apple GPU 'mps' "
           "for DL, CPU for XGBoost)  |  results folder: data/data_store/Sepsis Detection/results/run_01_quick",
           size=8.5, color=GREY)
    p.heading("Verdict: the pipeline works end to end. Ready for the full training run.")
    p.para("The notebook was run with QUICK_MODE = True, i.e. on a stratified sample of 4,000 of the 40,336 patients. "
           "All 8 sections finished without an error, and every expected result file and figure was written. "
           "The purpose of this run is to prove the code works, not to produce publishable numbers: the test set has "
           "only 800 patients (50 septic), so confidence intervals are wide and model rankings below are mostly noise.")
    p.heading("What was completed")
    done = pd.DataFrame([
        ["1", "Faculty preprocessing (s01-s13), task 1 and 2 split", "done", "row/column table, 15 EDA figures"],
        ["2", "Novel preprocessing (n00-n08), feature matrices", "done", "BASE 19 features, NOVEL 341 features"],
        ["3", "Ablation 1: features x split x horizon", "done", "276 result rows, bootstrap CIs, paired tests"],
        ["4", "Ablation 2: ML models (Track A)", "done", "84 jobs: 8 models, default/tuned, 3 resamplers"],
        ["5", "Ablation 3: DL models (Track B)", "done", "MLP, GRU, LSTM, TCN, Transformer"],
        ["6", "Ablation 4: cost functions (OAC)", "done", "56 jobs: XGBoost and GRU, 7 losses, 24 h and 48 h"],
        ["7", "Ablation 5: error analysis E1-E7", "done", "lead time, false alarms, subgroups, calibration, ..."],
        ["8", "Cross-hospital check and final ranking", "done", "best 2 ML + best 2 DL, both directions"],
    ], columns=["Sec.", "Section", "Status", "Output"])
    p.table(done, col_widths=[0.06, 0.44, 0.09, 0.41], size=7.5, row_h=0.02)
    p.heading("Run time")
    p.para("Sections 1 to 7 took about 3 hours (01:08 to 04:08; the ML models in section 4 took 2 h 23 min, DL 14 min, "
           "cost ablation 11 min). Section 8 appears to take 17 hours, but the Mac went to sleep at 04:10 and only "
           "woke at 21:04 (macOS power log); section 8 finished 15 minutes after the Mac woke up. Real compute time for "
           "the quick run was therefore about 3 h 15 min.")
    p.heading("Before starting the full run")
    p.bullets([
        "Keep the Mac awake for the whole run: plugged in, lid open, and either start Jupyter through "
        "'caffeinate -i' or keep Amphetamine on 'indefinitely' (the single-use session ended at 04:02, which is why "
        "the Mac slept). Sleeping does not lose work, but it pauses it.",
        "Set QUICK_MODE = False in the first cell, then Run All. Full-run results go to results/run_01, separate "
        "from this test.",
        "Expected duration: roughly 10 to 20 hours of compute (DL and preprocessing scale with the 10x larger data; "
        "ML training is capped at 50,000 rows, so it grows less). This is an estimate, not a measurement.",
        "Look again at the warning signs on the last page once the full results are in.",
    ])
    p.done()

    # ---------- page 2: preprocessing + ablation 1 ----------
    p = new_page(pdf)
    p.title("1-2. Preprocessing and data")
    sh = shapes.copy()
    sh["missing values"] = sh["missing values"].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    sh["rows"] = sh["rows"].map(lambda v: f"{v:,}")
    sh["note"] = sh["note"].fillna("")
    sh["step"] = sh["step"].map(lambda s: textwrap.shorten(s, 70))
    p.table(sh[["step", "rows", "columns", "missing values"]], col_widths=[0.62, 0.13, 0.1, 0.15], size=7.2)
    p.para("The raw data has 1,552,210 hourly rows and 43 columns (all patients, no duplicates). In quick mode the "
           "model rows come from the 4,000 sampled patients: 142,935 patient-hours before sepsis onset. BASE is the "
           "faculty pipeline (mean imputation and scaling fitted on training patients only); NOVEL adds 322 "
           "leakage-free features (observation process, patient baseline, clinical scores, trajectories, time-decay "
           "imputation).", size=8.5)

    p.title("3. Ablation 1: features x split strategy x horizon")
    p.para("Test AUROC [95% CI] at the 24-hour horizon. S1 = random train/val/test, S2 = train/test, S3 = 5-fold "
           "patient CV, S4 = train on one hospital, test on the other.", size=8.5)
    rows = []
    for model in ["xgb", "logreg"]:
        for s in ["S1", "S2", "S3", "S4"]:
            b = summary[(summary.model == model) & (summary.strategy == s) & (summary.arm == "BASE")].iloc[0]
            n = summary[(summary.model == model) & (summary.strategy == s) & (summary.arm == "NOVEL")].iloc[0]
            rows.append([{"xgb": "XGBoost", "logreg": "Log. regression"}[model], s,
                         b["AUROC H24"], n["AUROC H24"], b["AUPRC H24"], n["AUPRC H24"]])
    t = pd.DataFrame(rows, columns=["Model", "Split", "BASE AUROC", "NOVEL AUROC", "BASE AUPRC", "NOVEL AUPRC"])
    p.table(t, col_widths=[0.18, 0.08, 0.185, 0.185, 0.185, 0.185], size=7.2,
            highlight=lambda r, c: t.iloc[r]["Split"] == "S4")
    g = gap[(gap.horizon == 24) & (gap.internal == "mean(S1,S3)")]
    gtxt = ", ".join(f"{r.model} {r.arm} {r.gap:+.3f}" for r in g.itertuples())
    p.bullets([
        "Within one hospital (S1-S3) NOVEL features help XGBoost by about +0.03 to +0.05 AUROC, but they do not help "
        "logistic regression.",
        "Across hospitals (S4, highlighted) NOVEL is worse than BASE for both models. The generalisation gap "
        f"(internal AUROC minus cross-hospital AUROC, 24 h) is {gtxt}: the novel features roughly double the drop "
        "when the model moves to a new hospital. This is the most interesting finding to confirm on the full data.",
    ], size=8.5)
    p.image(os.path.join(FIG, "a04_auroc_vs_horizon.png"), height=0.27,
            caption="Figure 1. AUROC against prediction horizon (6, 12, 24, 48 h) for every arm and split.")
    p.done()

    # ---------- page 3: generalisation figure + model comparison ----------
    p = new_page(pdf)
    p.title("4-5. Ablations 2 and 3: ML and DL models (24 h)")
    top = mc[mc.split == "MODEL"].sort_values("rank AUPRC").head(14)
    tt = pd.DataFrame({
        "Rank": top["rank AUPRC"].astype(int),
        "Track": top.track,
        "Model": top.model,
        "Variant": top.variant + top.resampler.map(lambda r: "" if r == "none" else f" + {r}"),
        "BASE AUROC": top["BASE AUROC [CI]"],
        "BASE AUPRC": top["BASE AUPRC [CI]"],
        "NOVEL AUROC": top["NOVEL AUROC [CI]"],
        "NOVEL AUPRC": top["NOVEL AUPRC [CI]"],
    })
    p.para("Top 14 of 70 models on the shared 80/20 patient split, ranked by the mean of BASE and NOVEL test AUPRC "
           "(COST rows are the loss-function variants of section 6).", size=8.5)
    p.table(tt, col_widths=[0.05, 0.06, 0.1, 0.2, 0.1475, 0.1475, 0.1475, 0.1475], size=6.3, row_h=0.0165)
    p.bullets([
        "All models land in a narrow band: AUROC 0.70-0.77, AUPRC 0.13-0.19 (the positive rate is about 3.6%). "
        "The confidence intervals of the top models overlap almost completely, so with 50 septic test patients the "
        "ranking is not meaningful yet.",
        "Ensembles (Stacking, Blending, AdaBoost) and XGBoost fill the top places. The best DL model is the tuned GRU "
        "(BASE AUPRC 0.183). The DL models were trained on only ~3,200 patients here and should gain more than the "
        "ML models from the full data.",
    ], size=8.5)
    p.image(os.path.join(FIG, "d05_model_comparison_H24.png"), height=0.33,
            caption="Figure 2. Every ML and DL model on one chart (24 h horizon).")
    p.done()

    # ---------- page 4: cross-hospital + cost ----------
    p = new_page(pdf)
    p.title("8. Cross-hospital check of the best 2 ML and best 2 DL models")
    xh = mc[mc.split != "MODEL"].copy()
    xh["Direction"] = xh.split.map({"S4_0": "train A, test B", "S4_1": "train B, test A"})
    xt = xh[["Direction", "track", "model", "BASE AUROC [CI]", "BASE AUPRC [CI]", "NOVEL AUROC [CI]",
             "NOVEL AUPRC [CI]"]].rename(columns={"track": "Track", "model": "Model", "BASE AUROC [CI]": "BASE AUROC",
                                                  "BASE AUPRC [CI]": "BASE AUPRC", "NOVEL AUROC [CI]": "NOVEL AUROC",
                                                  "NOVEL AUPRC [CI]": "NOVEL AUPRC"})
    p.table(xt, col_widths=[0.15, 0.06, 0.11, 0.17, 0.17, 0.17, 0.17], size=6.8)
    p.para("Tuned Random Forest is the most robust model in both directions, and the ML models transfer better "
           "than the recurrent DL models. The DL models lose the most with NOVEL features across hospitals "
           "(GRU AUPRC 0.163 to 0.080 when trained on B and tested on A).", size=8.5)

    p.title("6. Ablation 4: cost functions (incl. Onset-Aware Cost)")
    c = cost[(cost.split == "MODEL") & (cost.metric == "auprc")]
    pv = c.pivot_table(index=["model", "variant"], columns=["feature_set", "horizon"], values="value").round(3)
    pv.columns = [f"{fs} AUPRC {h} h" for fs, h in pv.columns]
    pv = pv.reset_index().rename(columns={"model": "Model", "variant": "Loss"})
    best = {col: pv.groupby("Model")[col].transform("max") for col in pv.columns[2:]}
    p.table(pv.astype(str), col_widths=[0.12, 0.2] + [0.17] * 4, size=7,
            highlight=lambda r, c: c >= 2 and float(pv.iloc[r, c]) == best[pv.columns[c]].iloc[r])
    p.para("Highlighted: the best loss per model and column. No loss function wins consistently at this sample size. "
           "Focal loss and OAC-C are best for XGBoost with NOVEL features at 48 h (0.295 and 0.276 vs 0.257 for plain "
           "BCE); for the GRU the plain BCE and OAC-A are as good as anything else. Re-check on the full data before "
           "drawing conclusions about OAC.", size=8.5)
    p.image(os.path.join(FIG, "cost", "c01_losses_H24.png"), height=0.27,
            caption="Figure 3. Test metrics for every loss function at the 24 h horizon.")
    p.done()

    # ---------- page 5: error analysis ----------
    p = new_page(pdf)
    p.title("7. Ablation 5: error analysis (E1-E7)")
    lt = e1[e1.group.isin(["ML-1", "ML-2", "DL-1", "DL-2"])].pivot_table(
        index=["model_id"], columns="hours_before_onset", values="sensitivity")
    lt = lt[["0-6", "6-12", "12-24", "24-48"]].round(2).reset_index()
    fa = e2.set_index("model_id")
    lt["false alarms / patient-day"] = lt.model_id.map(fa["false_alarms_per_patient_day"]).round(2)
    cal = e4[e4.scope == "all"].set_index("model_id")
    lt["ECE (calibration)"] = lt.model_id.map(cal["ece"]).round(3)
    lt = lt.rename(columns={"model_id": "Model", "0-6": "sens. 0-6 h", "6-12": "sens. 6-12 h",
                            "12-24": "12-24 h", "24-48": "24-48 h",
                            "false alarms / patient-day": "alarms/day", "ECE (calibration)": "ECE"})
    lt = lt.rename(columns={"sens. 0-6 h": "0-6 h", "sens. 6-12 h": "6-12 h"})
    p.para("Sensitivity by hours before sepsis onset (E1), false alarms (E2) and calibration error (E4, lower is "
           "better) for the four models picked for the cross-hospital check. Columns 0-6 h to 24-48 h are the "
           "sensitivity in that window before onset.", size=8.5)
    p.table(lt.astype(str), col_widths=[0.31, 0.11, 0.11, 0.11, 0.11, 0.13, 0.12], size=7,
            highlight=lambda r, c: c == 6 and float(lt.iloc[r, 6]) > 0.1)
    q = e6[(e6.model_id == "ML-1 Stacking tuned BASE")].set_index("lab_quartile")
    p.bullets([
        "E1: the models catch about 45-53% of septic hours, and that rate barely changes between 0-6 h and 24-48 h "
        "before onset, so earlier warning is not costing much sensitivity.",
        "E2: about 2.0-2.6 false alarms per patient-day for every model. NOVEL features roughly halve the number of "
        "non-septic patients who ever get an alarm for the ML models (Stacking 22% to 17%, Random Forest 33% to 17%).",
        f"E6: models miss more sepsis in patients with few lab tests. Stacking (BASE) misses "
        f"{q.loc['Q1 (least measured)', 'fnr']:.0%} of septic hours in the least-measured quartile vs "
        f"{q.loc['Q4 (most measured)', 'fnr']:.0%} in the most-measured one.",
        "E4: Stacking, Random Forest on BASE, and the XGBoost/GRU models trained with plain BCE are well "
        "calibrated (ECE about 0.01). Three models are not (highlighted): tuned GRU and LSTM, and tuned Random "
        "Forest with NOVEL features. See warning 1 on the next page.",
    ], size=8.5)
    p.image(os.path.join(FIG, "error_analysis", "E6_observation_intensity.png"), height=0.27,
            caption="Figure 4. Missed sepsis (FNR) and false-alarm rate by how often the patient's labs were measured.")
    p.done()

    # ---------- page 6: warnings ----------
    p = new_page(pdf)
    p.title("Warning signs to check in the full run")
    p.para("None of these stopped the run, and some may disappear with 10 times more data. They are listed so that "
           "they are checked deliberately rather than discovered while writing the report.", size=8.5)
    rf = e4[(e4.model_id == "ML-2 RandomForest tuned NOVEL") & (e4.scope == "all")].iloc[0]
    p.heading("1. Class-weighted models predict far too much risk")
    p.para("The real sepsis rate in the test rows is 0.036. Tuned GRU (BASE) predicts 0.41 on average, tuned "
           "LSTM (BASE) 0.39, and tuned Random Forest (NOVEL) "
           f"{rf.mean_predicted:.2f}; their ECE is 0.30-0.37 against about 0.01 for the other models. The same GRU "
           "trained with plain BCE in the cost ablation is well calibrated (ECE 0.009), so the cause is the class "
           "weighting (class_weight='balanced' / class-weighted BCE), which pushes every probability up. "
           "AUROC and AUPRC are not affected, but anything that uses a fixed 0.5 threshold (accuracy, precision, "
           "recall, F1, confusion matrices) will look wrong for these models. In the full run, either calibrate "
           "their probabilities on the validation set or say in the report that threshold metrics use the "
           "90%-specificity threshold (already computed as *_spec90).", size=8.5)
    lr = summary[(summary.model == "logreg") & (summary.strategy == "S4 B->A") & (summary.arm == "NOVEL")].iloc[0]
    p.heading("2. Logistic regression with NOVEL features is at chance level from hospital B to A")
    p.para(f"AUROC {lr['AUROC H24']} at 24 h, and about 0.50 at every horizon, while BASE gets 0.67 in the same "
           "direction. A score of exactly 0.5 can be a real result (features whose meaning differs between "
           "hospitals), but it can also mean the scaled NOVEL features collapse to a constant on the other hospital. "
           "If it appears again in the full run, inspect the NOVEL feature distributions per hospital.", size=8.5)
    p.heading("3. NOVEL features generalise worse across hospitals")
    p.para("The cross-hospital gap roughly doubles with NOVEL features (page 2). This is a genuine research finding "
           "if it holds on the full data, and it is worth one paragraph in the report: features that describe how "
           "often a hospital measures things partly encode the hospital itself.", size=8.5)
    p.heading("4. The Mac went to sleep")
    p.para("From 04:10 to 21:04 the run only progressed in short maintenance wake-ups. For a run of 10-20 hours "
           "use caffeinate or keep Amphetamine on indefinitely, keep the charger connected and the lid open.",
           size=8.5)
    p.heading("How to read these numbers")
    p.para("The test set has 800 patients, 50 of them septic. A 95% CI of about +/-0.07 AUROC means two models need to "
           "differ by more than about 0.1 before the difference is believable. Use this run to check that the "
           "pipeline behaves, and report only the numbers from the full run (results/run_01).", size=8.5)
    p.done()

print("wrote", OUT, "pages:", page_no[0])
