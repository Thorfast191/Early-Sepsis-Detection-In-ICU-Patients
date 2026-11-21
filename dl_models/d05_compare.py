import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preprocessing import config, utils
from dl_models import d01_sequences, d02_models, d04_ablation
from ml_models import m01_data, m02_default, m03_tuned, m04_resampling, m05_evaluate

N_CROSS = 2


def best_configs(results, n, horizon):
    """Top n distinct models by validation AUPRC (mean over BASE and NOVEL); test is not used."""
    val = results[(results["split"] == "MODEL") & (results["horizon"] == horizon)
                  & (results["metric"] == "val_auprc") & results["feature_set"].isin(["BASE", "NOVEL"])
                  & ~results["variant"].str.startswith("tuned_seq")]
    mean = val.groupby(["model", "variant", "resampler"])["value"].mean().sort_values(ascending=False)
    picked, seen = [], set()
    for (model, variant, resampler), score in mean.items():
        if model not in seen:
            picked.append({"model": model, "variant": variant, "resampler": resampler, "val_auprc": score})
            seen.add(model)
        if len(picked) == n:
            break
    return picked


def run_cross_ml(horizon):
    results = pd.read_csv(config.ML_RESULTS_CSV)
    picked = best_configs(results, N_CROSS, horizon)
    print("cross-hospital ML models (by validation AUPRC):", picked)
    for key in config.MODEL_CROSS_KEYS:
        for fs in m01_data.FEATURE_SETS:
            sets = m01_data.load_sets(fs, key, horizon)
            for best in picked:
                # tuned parameters come from the holdout split; there is no new search
                params = m03_tuned.best_params(fs, horizon) if best["variant"].startswith("tuned") else {}
                params = {n: params[n] for n in m02_default.ML_MODELS} if params else {}
                sampler = None if best["resampler"] == "none" else m04_resampling.make_sampler(best["resampler"])
                part = "train_all" if best["variant"].endswith("allrows") else "train"
                name = m02_default.job_name(fs, key, horizon, best["model"], best["variant"], best["resampler"])
                m02_default.run_job(name, best["model"], params, sampler, sets, train_part=part)
    return picked


def run_cross_dl(horizon):
    results = pd.read_csv(config.DL_RESULTS_CSV)
    picked = best_configs(results, N_CROSS, horizon)
    print("cross-hospital DL models (by validation AUPRC):", picked)
    for key in config.MODEL_CROSS_KEYS:
        for fs in m01_data.FEATURE_SETS:
            arrays = d01_sequences.load_arrays(fs, key, horizon)
            for best in picked:
                cfg = (d04_ablation.tuned_config(fs, horizon, best["model"]) if best["variant"] == "tuned"
                       else d02_models.DEFAULT_CONFIG)
                # the tuned configuration from the holdout split is reused, there is no new search
                d04_ablation.run_model(fs, key, horizon, best["model"], arrays, best["variant"], cfg)
            del arrays
    return picked


def final_table(horizon):
    parts = []
    for track, path in [("ML", config.ML_RESULTS_CSV), ("DL", config.DL_RESULTS_CSV),
                        ("COST", config.COST_RESULTS_CSV)]:
        if not utils.is_done(path):
            continue
        r = pd.read_csv(path)
        r = r[r["horizon"] == horizon]
        r["track"] = track
        parts.append(r)
    r = pd.concat(parts)
    keys = ["track", "split", "model", "variant", "resampler"]
    w = r.pivot_table(index=keys, columns=["feature_set", "metric"], values="value")
    rows = []
    for idx, row in w.iterrows():
        out = dict(zip(keys, idx))
        for fs in ["BASE", "NOVEL"]:
            for metric in ["auroc", "auprc"]:
                v, lo, hi = (row.get((fs, m), np.nan) for m in [metric, f"{metric}_lo", f"{metric}_hi"])
                out[f"{fs} {metric.upper()}"] = v
                out[f"{fs} {metric.upper()} [CI]"] = f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if not np.isnan(v) else ""
            out[f"{fs} inference ms / 1000 rows"] = row.get((fs, "predict_ms_per_1000_rows"), np.nan)
        for metric in ["auroc", "auprc"]:
            d, lo, hi = (row.get(("NOVEL-BASE", m), np.nan) for m in [f"{metric}_diff", f"{metric}_diff_lo",
                                                                     f"{metric}_diff_hi"])
            out[f"NOVEL-BASE {metric.upper()} [CI]"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" if not np.isnan(d) else ""
        rows.append(out)
    table = pd.DataFrame(rows)
    # rank within each split by the mean of the BASE and NOVEL test AUPRC (reporting only); rows with
    # only one feature set (the sequence-length runs use each set's own best recurrent model) get no rank
    table["rank AUPRC"] = (table[["BASE AUPRC", "NOVEL AUPRC"]].mean(axis=1, skipna=False)
                           .groupby(table["split"]).rank(ascending=False, method="min"))
    table = table.drop(columns=[c for c in table.columns if c == "class_weighting"])
    order = {"MODEL": 0, "S4_0": 1, "S4_1": 2}
    table = table.sort_values(["split", "rank AUPRC"], key=lambda s: s.map(order) if s.name == "split" else s,
                              na_position="last")
    return table


def final_figure(table, horizon):
    main = table[(table["split"] == "MODEL") & table["track"].isin(["ML", "DL"])
                 & table["variant"].isin(["default", "tuned"])
                 & (table["resampler"] == "none")].copy()
    main["label"] = main["track"] + " " + main["model"] + " (" + main["variant"] + ")"
    main = main.sort_values("NOVEL AUPRC")
    fig, axes = plt.subplots(1, 2, figsize=(18, 0.35 * len(main) + 2), sharey=True)
    y = np.arange(len(main))
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        for i, (fs, color) in enumerate([("BASE", "tab:blue"), ("NOVEL", "tab:red")]):
            ci = main[f"{fs} {metric} [CI]"].str.extract(r"\[([-\d.]+), ([-\d.]+)\]").astype(float)
            v = main[f"{fs} {metric}"].to_numpy()
            ax.barh(y + (i - 0.5) * 0.4, v, 0.4, xerr=np.vstack([v - ci[0], ci[1] - v]), capsize=2,
                    color=color, label=fs)
        ax.set_yticks(y, main["label"])
        ax.set_title(f"Test {metric} (95% patient bootstrap CI)")
        ax.set_xlabel(metric)
        ax.set_ylabel("Model")
        ax.legend()
    utils.finish_plot(f"All ML and DL models, BASE vs NOVEL ({horizon} h horizon, holdout test set)", None, None,
                      f"d05_model_comparison_H{horizon}.png")


def run(force=False, horizon=None):
    horizon = config.PRIMARY_HORIZON if horizon is None else horizon
    run_cross_ml(horizon)
    run_cross_dl(horizon)
    ml = m05_evaluate.evaluate(m02_default.JOBS_DIR)
    utils.save_csv(ml, config.ML_RESULTS_CSV, index=False)
    d04_ablation.evaluate()
    table = final_table(horizon)
    utils.save_csv(table, config.MODEL_COMPARE_CSV, index=False)
    final_figure(table, horizon)
    cols = ["track", "split", "model", "variant", "resampler", "BASE AUROC [CI]", "NOVEL AUROC [CI]",
            "BASE AUPRC [CI]", "NOVEL AUPRC [CI]", "NOVEL-BASE AUPRC [CI]", "NOVEL inference ms / 1000 rows",
            "rank AUPRC"]
    utils.show(table[cols].round(3))
    return table


if __name__ == "__main__":
    run()
