"""Build reports/project_structure_workflow.pdf: the folder structure, how the modules import each
other, how the notebooks drive them, and where every output is stored.

Usage (from the repository root):
    python reports/make_structure_report.py
Only matplotlib is needed. The import graph is read from the source files, so it stays correct
if a module's imports change.
"""
import ast
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "reports", "project_structure_workflow.pdf")
PACKAGES = ["data_preprocessing", "novel_preprocessing", "ablation", "ml_models", "dl_models", "cost",
            "error_analysis", "pipeline"]

W, H = 8.27, 11.69
LM, RM = 0.07, 0.93
ACCENT = "#1f4e79"
GREY = "#555555"
COLORS = {"data_preprocessing": "#dbe9f6", "novel_preprocessing": "#e2f0d9", "ablation": "#fff2cc",
          "ml_models": "#fce4d6", "dl_models": "#ead1f5", "cost": "#f8d7da", "error_analysis": "#d9f2f2",
          "pipeline": "#e7e6e6", "notebooks": "#ffffff"}


# ---- read the internal imports from the source ----

def internal_imports():
    """{module: set of imported internal modules}, e.g. 'ml_models.m02_default' -> {'data_preprocessing.config', ...}."""
    graph = {}
    for pkg in PACKAGES:
        for name in sorted(os.listdir(os.path.join(REPO, pkg))):
            if not name.endswith(".py") or name == "__init__.py":
                continue
            mod = f"{pkg}.{name[:-3]}"
            tree = ast.parse(open(os.path.join(REPO, pkg, name)).read())
            deps = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top not in PACKAGES:
                        continue
                    if node.module in PACKAGES:      # from pkg import a, b
                        deps |= {f"{node.module}.{a.name}" for a in node.names}
                    else:                            # from pkg.mod import X
                        deps.add(".".join(node.module.split(".")[:2]))
            deps.discard(mod)
            graph[mod] = deps
    return graph


GRAPH = internal_imports()


def package_edges():
    edges = {}
    for mod, deps in GRAPH.items():
        src = mod.split(".")[0]
        for d in deps:
            dst = d.split(".")[0]
            if dst != src:
                edges[(src, dst)] = edges.get((src, dst), 0) + 1
    return edges


# ---- page helpers ----

class Page:
    def __init__(self, pdf, number):
        self.pdf = pdf
        self.fig = plt.figure(figsize=(W, H))
        self.y = 0.94
        self.fig.text(LM, 0.025, "Early Sepsis Prediction: project structure and workflow", fontsize=7, color=GREY)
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

    def code(self, lines, size=7.4, bg="#f4f4f4"):
        line_h = size / 72 / H * 1.42
        height = line_h * len(lines) + 0.012
        self.fig.add_artist(FancyBboxPatch((LM, self.y - height), RM - LM, height, boxstyle="round,pad=0.002",
                                           transform=self.fig.transFigure, fc=bg, ec="#cccccc", lw=0.5))
        y = self.y - 0.006
        for line in lines:
            self.fig.text(LM + 0.012, y, line, fontsize=size, family="monospace", va="top", color="#111111")
            y -= line_h
        self.y -= height + 0.012

    def table(self, rows, header, col_widths, size=7.2, row_h=0.0175):
        n = len(rows) + 1
        height = n * row_h
        ax = self.fig.add_axes([LM, self.y - height, RM - LM, height])
        ax.axis("off")
        t = ax.table(cellText=rows, colLabels=header, loc="upper left", cellLoc="left", colWidths=col_widths,
                     bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(size)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor("#bbbbbb")
            cell.set_linewidth(0.4)
            cell.PAD = 0.02
            if r == 0:
                cell.set_facecolor("#dde6f0")
                cell.set_text_props(weight="bold")
        self.y -= height + 0.014

    def save(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def box(fig, x, y, w, h, title, body="", color="#ffffff", title_size=8.2, body_size=6.6, ec="#666666"):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004", transform=fig.transFigure,
                                  fc=color, ec=ec, lw=0.7))
    fig.text(x + w / 2, y + h - 0.006, title, ha="center", va="top", fontsize=title_size, weight="bold")
    if body:
        fig.text(x + w / 2, y + h - 0.006 - title_size / 72 / H * 1.6, body, ha="center", va="top",
                 fontsize=body_size, family="monospace", linespacing=1.3, color="#222222")


def arrow(fig, start, end, color="#444444", lw=0.9, style="-|>", rad=0.0, ls="-"):
    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle=style, mutation_scale=9,
                                   color=color, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


# ---- pages ----

def page_overview(pdf):
    p = Page(pdf, 1)
    p.title("Early Sepsis Prediction: Project Structure and Workflow", 17)
    p.para("CSE445 course project. PhysioNet/CinC Challenge 2019: hourly ICU records of 40,336 patients from two "
           "hospitals (about 1.5 million rows). The goal is to warn of sepsis hours before onset. This document "
           "explains how the code is organised, how the Python modules import each other, how one notebook run "
           "moves through the pipeline, and where each result is stored.")
    p.heading("The idea in one sentence")
    p.para("All the logic is in plain .py modules (one module per step). The notebooks contain almost no logic: "
           "they set a few switches, then call each module's run() function. Every run() saves a checkpoint, so "
           "the whole pipeline can be stopped (for example when the battery dies) and resumed without "
           "losing work.")

    # three-layer picture
    fig = p.fig
    top = p.y - 0.01
    box(fig, 0.10, top - 0.075, 0.80, 0.075, "1. Notebooks  (what you run in VS Code / Colab)",
        "00_full_ablation.ipynb  runs everything\n01 ... 05  one part each, for presenting a part on its own",
        COLORS["notebooks"])
    arrow(fig, (0.5, top - 0.075), (0.5, top - 0.100))
    fig.text(0.515, top - 0.088, "calls sections.section_N()", fontsize=7, color=GREY, va="center")
    box(fig, 0.10, top - 0.165, 0.80, 0.065, "2. pipeline/sections.py  (the run order)",
        "section_0 ... section_8: each one imports the step modules it needs\n"
        "and calls  module.run(force=...)  in the right order, timing each step", COLORS["pipeline"])
    arrow(fig, (0.5, top - 0.165), (0.5, top - 0.190))
    fig.text(0.515, top - 0.178, "imports and calls run()", fontsize=7, color=GREY, va="center")
    box(fig, 0.10, top - 0.290, 0.80, 0.100, "3. Step modules  (the real work, 7 packages, 52 files)",
        "data_preprocessing  s01-s13   faculty preprocessing (assignment tasks 1-2)\n"
        "novel_preprocessing n00-n09   leakage-free NOVEL feature families\n"
        "ablation            a01-a04   splits, train/eval, statistics, plots\n"
        "ml_models m01-m06 | dl_models d01-d05 | cost c01+oac | error_analysis e01",
        COLORS["data_preprocessing"])
    arrow(fig, (0.5, top - 0.290), (0.5, top - 0.315))
    fig.text(0.515, top - 0.303, "read config paths, save through utils/storage", fontsize=7, color=GREY,
             va="center")
    box(fig, 0.10, top - 0.385, 0.80, 0.070, "4. Storage root  (SEPSIS_DRIVE_ROOT / Google Drive)",
        "Sepsis Detection/ raw/  preprocessed_data_01/  training/run_01/  results/run_01/\n"
        "checkpoints (.parquet, .pkl, .pt) + '.done' markers  ->  resumable runs",
        "#f2f2f2")
    p.y = top - 0.405

    p.heading("The five ablations (what the project actually studies)")
    p.table([
        ["1", "Section 3", "Preprocessing x split strategy x horizon", "BASE vs NOVEL; splits S1-S4; 6-48 h ahead"],
        ["2", "Section 4", "ML models (assignment tasks 3-8)", "6 models, default vs tuned, resamplers, LIME"],
        ["3", "Section 5", "Deep learning models", "MLP, GRU, LSTM, TCN, Transformer on 24 h windows"],
        ["4", "Section 6", "Cost functions", "BCE, weighted BCE, focal, Onset-Aware Cost (OAC)"],
        ["5", "Section 7", "Error analysis E1-E7", "lead time, false alarms, subgroups, calibration, ..."],
        ["-", "Section 8", "Cross-hospital + final ranking", "train on hospital A, test on B, and back"],
    ], ["#", "Notebook 00", "Ablation", "What changes"], [0.04, 0.13, 0.36, 0.47])
    p.save()


TREE = [
    ("early-sepsis-prediction/", "", 0),
    ("data_preprocessing/", "core + faculty pipeline (assignment tasks 1-2)", 1),
    ("config.py", "ALL settings and paths; reads SEPSIS_DRIVE_ROOT, SEPSIS_QUICK_MODE", 2),
    ("storage.py", "atomic saves (.tmp then rename), manifest.json, resume summaries", 2),
    ("utils.py", "load/save/is_done helpers, show() for notebook tables", 2),
    ("s01 ... s04", "read zip, drop duplicates, drop sparse columns, impute nulls", 2),
    ("s05 ... s11", "EDA plots: scatter, KDE, histogram, boxplot, IQR outliers, swarm, violin", 2),
    ("s12, s13", "scaling and encoding  ->  sepsis_final.parquet", 2),
    ("novel_preprocessing/", "NOVEL features, all computed from past hours only", 1),
    ("common.py", "patient table, hourly grid loader shared by n00-n09", 2),
    ("n00 / n01", "observation-rate EDA / labels for each prediction horizon", 2),
    ("n02 ... n06", "BASE features, P1 observation process, P3 baseline, P4 scores, P5 trend", 2),
    ("n07 / n08 / n09", "fitted transforms (train-only fits) / data fixes / site screening", 2),
    ("ablation/", "ablation 1 and the shared train/evaluate code", 1),
    ("a01 ... a04", "patient splits S1-S4, train+eval, bootstrap/DeLong stats, plots", 2),
    ("ml_models/", "ablation 2: classical ML (Track A)", 1),
    ("m01 ... m06", "feature matrices, default, tuned, resampling, evaluation, LIME", 2),
    ("dl_models/", "ablation 3: deep learning (Track B, PyTorch, Apple MPS)", 1),
    ("d01 ... d05", "24 h sequences, networks, training loop, DL ablation, final compare", 2),
    ("cost/", "ablation 4", 1),
    ("oac.py, c01_ablation.py", "Onset-Aware Cost targets/weights; the loss-function ablation", 2),
    ("error_analysis/e01_error_analysis.py", "ablation 5: E1-E7 on the best models", 1),
    ("pipeline/sections.py", "section_0 ... section_8 = the run order of notebook 00", 1),
    ("notebooks/", "00 full run, 01 faculty prep, 02 novel prep, 03 splits, 04 ML, 05 DL", 1),
    ("tests/", "8 test scripts: leakage, causality, storage, OAC, model safety, ...", 1),
    ("reports/", "PDF reports and the scripts that build them", 1),
    ("data/data_store/", "local storage root (not in git) -> 'Sepsis Detection/'", 1),
    ("requirements.txt, README.md", "", 1),
]


def page_tree(pdf):
    p = Page(pdf, 2)
    p.title("Folder structure of the repository")
    p.para("Each package is one stage of the project. Inside a package, the files are numbered in the order they "
           "run (s01, s02, ...), and every step module has the same shape: a run(force=False) function that "
           "loads its checkpoint if it exists, otherwise computes, saves and returns its result.")
    y = p.y - 0.005
    for name, desc, depth in TREE:
        x = LM + 0.01 + depth * 0.025
        is_dir = name.endswith("/") or depth == 1
        pkg = name.split("/")[0]
        if depth == 1 and pkg in COLORS:
            p.fig.add_artist(FancyBboxPatch((LM, y - 0.0145), RM - LM, 0.0168, boxstyle="square,pad=0",
                                            transform=p.fig.transFigure, fc=COLORS[pkg], ec="none"))
        prefix = "" if depth == 0 else ("├─ " if depth == 1 else "│   ├─ ")
        p.fig.text(x, y, prefix + name, fontsize=7.8, family="monospace", va="top",
                   weight="bold" if is_dir else "normal")
        p.fig.text(0.46, y, desc, fontsize=7.4, va="top", color="#333333")
        y -= 0.0185
    p.y = y - 0.01
    p.heading("Why so many files?")
    p.bullets([
        "One file per step keeps each step short and testable, and lets a group member own a file (author names "
        "are in the file headers).",
        "Each step saves its own checkpoint, so a crash only loses the step that was running.",
        "The same modules are used by notebook 00 (everything) and by notebooks 01-05 (one part each), so no code "
        "is copied between notebooks.",
    ])
    p.save()


PKG_POS = {  # x, y (bottom-left), w, h in figure coordinates
    "pipeline": (0.30, 0.775, 0.40, 0.050),
    "error_analysis": (0.08, 0.680, 0.36, 0.055),
    "cost": (0.56, 0.680, 0.36, 0.055),
    "dl_models": (0.56, 0.575, 0.36, 0.060),
    "ml_models": (0.08, 0.575, 0.36, 0.060),
    "ablation": (0.08, 0.465, 0.36, 0.060),
    "novel_preprocessing": (0.56, 0.465, 0.36, 0.060),
    "data_preprocessing": (0.08, 0.335, 0.84, 0.080),
}
PKG_BODY = {
    "pipeline": "sections.py",
    "error_analysis": "e01_error_analysis",
    "cost": "c01_ablation, oac",
    "dl_models": "d01 d02 d03 d04 d05",
    "ml_models": "m01 m02 m03 m04 m05 m06",
    "ablation": "a01 a02 a03 a04",
    "novel_preprocessing": "common n00 ... n09",
    "data_preprocessing": "config  ->  storage  ->  utils       (core, used by every module)\n"
                          "s01 ... s13                          (faculty steps)",
}


def anchor(pkg, side):
    x, y, w, h = PKG_POS[pkg]
    return {"top": (x + w / 2, y + h), "bottom": (x + w / 2, y), "left": (x, y + h / 2),
            "right": (x + w, y + h / 2)}[side]


def page_imports(pdf):
    p = Page(pdf, 3)
    p.title("How the .py imports fit together")
    p.para("Arrows point from the importing package to the package it imports. Read the picture bottom-up: "
           "everything stands on data_preprocessing's three core files, and each later stage reuses the earlier "
           "ones instead of re-implementing them. Numbers on arrows = how many import links (from the source).")
    fig = p.fig
    edges = package_edges()
    for pkg, (x, y, w, h) in PKG_POS.items():
        box(fig, x, y, w, h, pkg + "/", PKG_BODY[pkg], COLORS[pkg], title_size=8.6, body_size=6.8)
    # draw the edges that matter, routed by hand so the picture stays readable
    routes = [
        ("error_analysis", "cost", anchor("error_analysis", "right"), anchor("cost", "left"), 0),
        ("error_analysis", "ml_models", anchor("error_analysis", "bottom"), anchor("ml_models", "top"), 0),
        ("error_analysis", "dl_models", (0.40, 0.680), (0.60, 0.635), 0),
        ("cost", "dl_models", anchor("cost", "bottom"), anchor("dl_models", "top"), 0),
        ("cost", "ml_models", (0.60, 0.680), (0.40, 0.635), 0),
        ("dl_models", "ml_models", anchor("dl_models", "left"), anchor("ml_models", "right"), 0),
        ("ml_models", "ablation", anchor("ml_models", "bottom"), anchor("ablation", "top"), 0),
        ("ml_models", "novel_preprocessing", (0.40, 0.575), (0.62, 0.525), 0),
        ("ablation", "novel_preprocessing", (0.44, 0.502), (0.56, 0.502), 0),
        ("novel_preprocessing", "ablation", (0.56, 0.485), (0.44, 0.485), 0),
        ("ablation", "data_preprocessing", anchor("ablation", "bottom"), (0.26, 0.415), 0),
        ("novel_preprocessing", "data_preprocessing", anchor("novel_preprocessing", "bottom"), (0.74, 0.415), 0),
    ]
    drawn = set()
    for src, dst, a, b, rad in routes:
        n = edges.get((src, dst), 0)
        if not n:
            continue
        drawn.add((src, dst))
        arrow(fig, a, b, rad=rad)
        fig.text((a[0] + b[0]) / 2 + 0.008, (a[1] + b[1]) / 2, str(n), fontsize=6.5, color="#a33", va="center")
    # pipeline imports every package: one fan of short arrows
    for pkg in ["error_analysis", "cost"]:
        arrow(fig, anchor("pipeline", "left" if pkg == "error_analysis" else "right"), anchor(pkg, "top"),
              rad=0.15 if pkg == "error_analysis" else -0.15, color="#999999", ls="--")
    fig.text(0.50, 0.768, "imports all 7 packages (one per section)", ha="center", va="top", fontsize=6.6,
             color=GREY, style="italic")
    rest = sorted((s_, d, n) for (s_, d), n in edges.items()
                  if (s_, d) not in drawn and s_ != "pipeline" and d != "data_preprocessing")
    fig.text(LM, 0.322, "Also imported but not drawn (to keep the picture readable): "
             + "; ".join(f"{s_} -> {d} ({n})" for s_, d, n in rest), fontsize=6.6, color=GREY, va="top",
             wrap=True)
    # every package uses the core: one bracket instead of 7 arrows
    fig.text(0.50, 0.432, "every package also imports  config, utils  (and most use storage)",
             ha="center", fontsize=7, color=GREY, style="italic")
    fig.text(0.50, 0.842, "notebooks/00_full_ablation.ipynb  ->  from pipeline import sections",
             ha="center", fontsize=7.6, family="monospace")
    arrow(fig, (0.5, 0.836), (0.5, 0.825))

    p.y = 0.300
    p.heading("What actually happens when a module is imported")
    p.bullets([
        "The notebook's setup cell moves to the repository root and puts it on sys.path, so "
        "'from ml_models import m02_default' works like importing an installed library. Every package has an "
        "__init__.py, which is what makes the folder importable.",
        "The first 'from data_preprocessing import config' runs config.py once: it reads SEPSIS_DRIVE_ROOT and "
        "SEPSIS_QUICK_MODE, builds every folder path (TRACK_A_DIR, RESULTS_DIR, ...) and creates the folders. "
        "Python caches the module, so every later import sees the same paths. That is why QUICK_MODE only "
        "changes after a kernel restart.",
        "Modules never hard-code a path; they use config.X, and they save only through utils.save / "
        "storage, which write to a .tmp file and rename it. So a crash cannot leave a half-written checkpoint.",
        "ablation.a02 imports novel_preprocessing.n07, and n07 imports ablation.a01. This is not a circular "
        "import, because a01 (the patient splits) only imports the core files.",
        "Heavy steps (one model fit) run in a child process with a time limit (m02.run_with_timeout), so a "
        "stuck fit is killed and retried instead of freezing the notebook.",
    ], size=8.2)
    p.save()


def deps_of(mod):
    return sorted(d.split(".")[1] for d in GRAPH.get(mod, ()))


def page_modules(pdf):
    p = Page(pdf, 4)
    p.title("Module by module: what each file imports")
    p.para("Read straight from the source code. Core = config, storage, utils. Use this table when someone asks "
           "\"where does this number come from?\": follow the imports downwards. Step modules are shown by their "
           "number (a02 = ablation/a02_train_eval.py, n07 = novel_preprocessing/n07_fitted_transforms.py, ...).")
    rows = []
    core = {"config", "storage", "utils"}
    for mod in sorted(GRAPH):
        pkg, name = mod.split(".")
        if pkg == "data_preprocessing" and name not in ("config", "storage", "utils") and name > "s04" \
                and name < "s12":
            continue  # s05-s11 are plots with the same imports; summarised in one row below
        deps = deps_of(mod)
        uses_core = [d for d in deps if d in core]
        other = [d for d in deps if d not in core]
        short = [d.split("_")[0] if d[:1] in "asnmdce" and d[1:3].isdigit() else d for d in other]
        if pkg == "pipeline":
            short = ["every step module (sections 0-8)"]
        rows.append([f"{pkg}/{name}.py", ", ".join(uses_core) or "-", ", ".join(short) or "-"])
        if mod == "data_preprocessing.s04_impute_nulls":
            rows.append(["data_preprocessing/s05 ... s11", "config, utils", "- (plots only)"])
    p.table(rows, ["module", "core it uses", "other project modules it imports"], [0.36, 0.20, 0.44],
            size=6.5, row_h=0.0152)
    p.save()


SECTIONS = [
    ["0", "Setup", "environment, layout, resume summary", "storage, utils", "-"],
    ["1", "Faculty preprocessing", "s01 -> s13, n01 labels, m01 split", "raw zip",
     "faculty/*.parquet, split table"],
    ["2", "Novel preprocessing", "n00 -> n06, a01, n07, n08, m01.run", "faculty parquets",
     "novel/*.parquet, novel/ml/ matrices"],
    ["3", "Ablation 1", "a01 -> a02 -> a03 -> a04", "splits + features",
     "ablation_results.csv, stats_*.csv"],
    ["4", "Ablation 2 (ML)", "m02 -> m03 -> m04 -> m05 -> m06", "novel/ml matrices",
     "track_a/jobs, ml_results.csv"],
    ["5", "Ablation 3 (DL)", "d04 (uses d01, d02, d03)", "novel/ml matrices",
     "track_b/checkpoints, dl_results.csv"],
    ["6", "Ablation 4 (cost)", "c01 (uses oac, m03, d03)", "matrices + best params",
     "cost_ablation/, cost_results.csv"],
    ["7", "Ablation 5 (errors)", "e01 (E1 ... E7)", "saved predictions",
     "error_analysis/E1 ... E7 csv"],
    ["8", "Cross-hospital", "d05 (S4 fold 0 and 1)", "best ML + DL models",
     "model_comparison.csv"],
]


def page_workflow(pdf):
    p = Page(pdf, 5)
    p.title("Workflow: one run of notebook 00, top to bottom")
    p.para("The notebook has one code cell per section, each guarded by a switch (RUN_SECTION_N). Every cell "
           "calls one function in pipeline/sections.py, which calls the step modules in order. Outputs of a "
           "section are the inputs of the next.")
    p.table(SECTIONS, ["§", "section", "modules called (in order)", "reads", "writes"],
            [0.04, 0.17, 0.30, 0.18, 0.31], size=6.7, row_h=0.019)

    # data flow diagram
    fig = p.fig
    y0 = p.y - 0.005
    p.heading("Data flow")
    y0 = p.y
    stages = [
        ("raw/", "challenge-2019-\ntraining.zip"),
        ("faculty/", "sepsis_raw ->\nnodup -> clean\n-> final.parquet"),
        ("novel/", "labels, base,\np1, p3, p4, p5\nsplits.parquet"),
        ("novel/ml/", "BASE and NOVEL\nfeature matrices\nper split"),
        ("training/run_01/", "jobs: saved\npredictions,\nmodels, searches"),
        ("results/run_01/", "*.csv tables\nfigures/*.png\nPDF reports"),
    ]
    bw, gap = 0.125, (RM - LM - 6 * 0.125) / 5
    for i, (t, b) in enumerate(stages):
        x = LM + i * (bw + gap)
        box(fig, x, y0 - 0.085, bw, 0.085, t, b, "#eef3f8", title_size=7.4, body_size=6.2)
        if i:
            arrow(fig, (x - gap + 0.002, y0 - 0.042), (x - 0.002, y0 - 0.042))
    labels = ["s01", "s02-s13", "n00-n08", "m01", "m02-m05\nd03-d05\nc01, e01"]
    for i, lab in enumerate(labels):
        x = LM + (i + 1) * (bw + gap) - gap / 2
        fig.text(x, y0 - 0.092, lab, ha="center", va="top", fontsize=6, color="#a33")
    p.y = y0 - 0.135

    p.heading("Inside one step: the run(force) pattern every module follows")
    p.code([
        "def run(force=False):",
        "    if utils.is_done(OUTPUT_PATH) and not force:      # checkpoint exists (built with current settings)",
        "        print('loaded checkpoint:', ...)",
        "        return utils.load(OUTPUT_PATH)                 # skip the work, reuse the saved result",
        "    result = compute(...)                              # the actual step",
        "    utils.save(result, OUTPUT_PATH)                    # atomic: write .tmp, then rename",
        "    return result",
    ])
    p.para("Model training goes one level finer: each (feature set, split, horizon, model, variant, resampler) "
           "is one job with its own prediction file and a .done marker written last. That is why, after the "
           "battery died, Run All skipped the finished jobs and continued instead of starting again.", size=8.2)
    p.save()


def page_storage(pdf):
    p = Page(pdf, 6)
    p.title("Where everything is stored")
    p.para("The data are not in the git repository. config.py finds the storage root from the environment "
           "variable SEPSIS_DRIVE_ROOT (set in the notebook's first cell), else Colab's MyDrive, else the Google "
           "Drive app on the Mac. Locally the root is data/data_store/.")
    p.code([
        "<storage root>/Sepsis Detection/",
        "├── raw/challenge-2019-training.zip         downloaded once, 40,336 .psv files",
        "├── preprocessed_data_01/                   bump PREPROCESS_VERSION -> a new folder is built",
        "│   ├── manifest.json                       rows, columns, settings of every saved file",
        "│   ├── faculty/   sepsis_raw ... sepsis_final.parquet       (s01-s13)",
        "│   └── novel/     labels, base, p1-p5, splits.parquet, ml/  (n01-n08, a01, m01)",
        "├── training/run_01/                        everything a model produced",
        "│   ├── split_ablation/  jobs/ preds/       ablation 1",
        "│   ├── track_a/  jobs/ searches/ reports/  ablation 2: ML jobs, tuning searches, reports",
        "│   ├── track_b/  jobs/ checkpoints/        ablation 3: DL jobs and model weights",
        "│   ├── cost_ablation/                      ablation 4",
        "│   └── error_analysis/                     ablation 5 inputs (selection.json, ...)",
        "└── results/run_01/                         what goes in the report",
        "    ├── ablation_results.csv, stats_*.csv   ablation 1",
        "    ├── ml_results.csv, ml_best_params.json ablation 2",
        "    ├── dl_results.csv, cost_results.csv    ablations 3 and 4",
        "    ├── error_analysis/E1 ... E7 *.csv      ablation 5",
        "    ├── model_comparison.csv                section 8, final ranking",
        "    └── figures/                            every plot (ml/, dl/, ablation, ...)",
    ], size=7.0)
    p.heading("Run settings (top of notebook 00)")
    p.table([
        ["QUICK_MODE", "True: 4,000-patient sample -> run_01_quick (smoke test). False: all patients -> run_01."],
        ["FORCE", "True: recompute every step even if its checkpoint exists. Normally False."],
        ["RUN_SECTION_0 ... 8", "Switch single sections on or off."],
        ["RUN_V2, RUN_H48", "Extra v2 feature arms and the 48 h horizon (off by default)."],
        ["DRIVE_ROOT", "Storage root; exported as SEPSIS_DRIVE_ROOT before config is imported."],
    ], ["setting", "effect"], [0.20, 0.80], size=7.0, row_h=0.024)
    p.heading("How the quick test and the full run were done")
    p.bullets([
        "Smoke test: QUICK_MODE = True, Run All. It checks every section end to end in minutes "
        "(reports/smoke_test_summary.pdf).",
        "Full run: QUICK_MODE = False, restart the kernel (config is read once per kernel), Run All. "
        "After the power loss, a second Run All skipped every finished job (reports/full_training_report.pdf).",
        "Presenting: notebook 04 loads the saved results without retraining; with FORCE = False, every "
        "cell only reads the .done checkpoints.",
    ], size=8.2)
    p.save()


TESTS = [
    ["test_leakage.py", "every fitted transform (n07) saw exactly the training patients, none outside"],
    ["test_causality.py", "features at hour t are identical when all hours after t are cut off (past only)"],
    ["test_p2_site_leak.py", "P2 features do not make the hospital easier to identify than raw values do"],
    ["test_eval_sets.py", "BASE and NOVEL are tested on exactly the same rows with the same labels"],
    ["test_model_safety.py", "no patient overlap; resampling on train only; selection never uses test"],
    ["test_oac.py", "Onset-Aware Cost weights are finite and positive; soft labels are correct"],
    ["test_storage.py", "atomic saves work and the manifest refuses mismatched settings"],
    ["test_error_analysis.py", "E1-E7 inputs use past data only; bin edges come from training data"],
]


def page_tests(pdf):
    p = Page(pdf, 7)
    p.title("Safety checks: the tests/ folder")
    p.para("The modules are small, so each important rule has its own test. Run them from the repository root "
           "with, for example:  python -m tests.test_leakage   (each file has a run() function and asserts).")
    p.table(TESTS, ["file", "what it guards"], [0.28, 0.72], size=7.4, row_h=0.022)
    p.heading("Summary for the presentation")
    p.bullets([
        "Notebooks = the switches and the storytelling; pipeline/sections.py = the order; packages = the work.",
        "Imports go from later stages down to earlier ones, with config/storage/utils at the bottom (the only "
        "sideways link is a01 <-> n07, and it is not circular). So each stage can be explained, run and "
        "tested on its own.",
        "Every step and every model job saves a checkpoint, so the many-hour full run could survive a dead "
        "battery and resume where it stopped.",
        "Data and results live outside git in one storage root with a fixed layout, so Colab and the Mac "
        "produce the same folders.",
        "Leakage is the main risk in sepsis prediction, so it is checked by tests, not just by care: patient "
        "splits, train-only fits, past-only features, and no hospital give-aways.",
    ], size=8.4)
    p.save()


def main():
    with PdfPages(OUT) as pdf:
        page_overview(pdf)
        page_tree(pdf)
        page_imports(pdf)
        page_modules(pdf)
        page_workflow(pdf)
        page_storage(pdf)
        page_tests(pdf)
    print("saved", OUT)


if __name__ == "__main__":
    main()
