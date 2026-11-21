import os
import time

from tqdm.auto import tqdm

from data_preprocessing import config, storage, utils
from dl_models import d01_sequences, d02_models, d03_train
from ml_models import m01_data, m02_default, m05_evaluate

JOBS_DIR = os.path.join(config.DL_RESULTS_DIR, "jobs")
RECURRENT = ["GRU", "LSTM"]


def save_job(name, model, state, arrays, seq_len, cfg, kind, jobs_dir=JOBS_DIR, extra=None):
    """Predictions on all training rows, validation and test, in the same format as the ML jobs."""
    start = time.time()
    p_test = d03_train.predict(model, arrays, arrays["rows"]["test"], seq_len)
    predict_seconds = time.time() - start
    for part in ["test", "val", "train"]:
        rows = arrays["rows"][part]
        p = p_test if part == "test" else d03_train.predict(model, arrays, rows, seq_len)
        frame = arrays["meta"].iloc[rows].reset_index(drop=True)
        frame["y"] = arrays["y"][rows]
        frame["p"] = p.astype("float32")
        storage.save_parquet(frame, os.path.join(jobs_dir, f"{name}__{part}.parquet"))
    info = {"name": name, "model": kind, "train_part": "train_all", "train_rows": len(arrays["rows"]["train"]),
            "fit_seconds": sum(h["seconds"] for h in state["history"]), "predict_seconds": predict_seconds,
            "test_rows": len(arrays["rows"]["test"]), "params": {**cfg, "seq_len": seq_len},
            "device": str(arrays["X"].device), "epochs": state["epoch"], "best_val_auprc": state["best_auprc"],
            "history": state["history"], **(extra or {})}
    m02_default.finish_job(name, info, jobs_dir)
    print(f"{name}: val AUPRC {state['best_auprc']:.4f}, {state['epoch']} epochs, {info['fit_seconds']:.0f}s")


def load_best():
    return storage.load_json(config.DL_BEST_PARAMS_JSON, {})


def checkpoint_path(name):
    return os.path.join(config.DL_CKPT_DIR, name + ".pt")


def job_status(name):
    status = m02_default.job_status(name, JOBS_DIR)
    if status == "pending" and (os.path.exists(checkpoint_path(name))
                                or os.path.isdir(os.path.join(config.DL_CKPT_DIR, name))):
        return "partial"
    return status


def run_model(fs, key, horizon, kind, arrays, variant, cfg=None, seq_len=None):
    seq_len = config.SEQ_LEN if seq_len is None else seq_len
    name = m02_default.job_name(fs, key, horizon, kind, variant)
    if m02_default.job_done(name, JOBS_DIR):
        return
    if variant == "tuned" and cfg is None:
        ckpt_dir = os.path.join(config.DL_CKPT_DIR, name)
        os.makedirs(ckpt_dir, exist_ok=True)
        ((cfg, model, state), trials), used = d03_train.with_fallback(
            name, arrays, lambda a: d03_train.tune(kind, a, seq_len, ckpt_dir))
        best = load_best()
        best.setdefault(fs, {}).setdefault(str(horizon), {})[kind] = {**cfg, "trials": trials}
        utils.save_json(best, config.DL_BEST_PARAMS_JSON, indent=2, default=float)
    else:
        cfg = cfg or d02_models.DEFAULT_CONFIG
        (model, state), used = d03_train.with_fallback(
            name, arrays, lambda a: d03_train.train(kind, cfg, a, seq_len, checkpoint_path(name), label=name))
    save_job(name, model, state, used, seq_len, cfg, kind)


def tuned_config(fs, horizon, kind):
    cfg = load_best()[fs][str(horizon)][kind]
    return {k: cfg[k] for k in d03_train.SEARCH_SPACE}


def best_recurrent(fs, horizon):
    trials = load_best()[fs][str(horizon)]
    scores = {k: max(t["val_auprc"] for t in trials[k]["trials"]) for k in RECURRENT}
    return max(scores, key=scores.get)


def planned_jobs(horizons=None):
    horizons = config.MODEL_HORIZONS if horizons is None else horizons
    names = []
    best = load_best()
    for h in horizons:
        for fs in m01_data.FEATURE_SETS:
            names += [m02_default.job_name(fs, m01_data.MODEL_KEY, h, k, v) for k in d02_models.DL_MODELS
                      for v in ["default", "tuned"]]
            if all(k in best.get(fs, {}).get(str(h), {}) for k in RECURRENT):
                kind = best_recurrent(fs, h)
                names += [m02_default.job_name(fs, m01_data.MODEL_KEY, h, kind, f"tuned_seq{s}")
                          for s in config.DL_SEQ_LENS if s != config.SEQ_LEN]
    return names


def evaluate():
    results = m05_evaluate.evaluate(JOBS_DIR, os.path.join(config.DL_RESULTS_DIR, "reports"))
    utils.save_csv(results, config.DL_RESULTS_CSV, index=False)
    index = m05_evaluate.job_index(JOBS_DIR)
    for h in sorted(results["horizon"].unique()):
        m05_evaluate.bars_default_vs_tuned(results, h, d02_models.DL_MODELS, config.DL_MODEL_FIG_PREFIX)
        m05_evaluate.overfitting_bars(results, h, d02_models.DL_MODELS, config.DL_MODEL_FIG_PREFIX)
        m05_evaluate.confusion_grids(index, JOBS_DIR, h, d02_models.DL_MODELS, config.DL_MODEL_FIG_PREFIX)
        print(f"\nDL results, horizon {h} h:")
        utils.show(m05_evaluate.summary_table(results, h))
    return results


def run(force=False, horizons=None):
    os.makedirs(JOBS_DIR, exist_ok=True)
    horizons = config.MODEL_HORIZONS if horizons is None else horizons
    print("device:", d01_sequences.device())
    storage.resume_summary("Track B (DL)", {n: job_status(n) for n in planned_jobs(horizons)})
    key = m01_data.MODEL_KEY
    n_seq = len([s for s in config.DL_SEQ_LENS if s != config.SEQ_LEN])
    bar = tqdm(total=len(horizons) * len(m01_data.FEATURE_SETS) * (2 * len(d02_models.DL_MODELS) + n_seq),
               desc="Track B", unit="model")
    for h in horizons:
        for fs in m01_data.FEATURE_SETS:
            arrays = d01_sequences.load_arrays(fs, key, h)
            for kind in d02_models.DL_MODELS:
                run_model(fs, key, h, kind, arrays, "default")
                bar.update()
                run_model(fs, key, h, kind, arrays, "tuned")
                bar.update()
            # sequence length ablation for the best recurrent model (tuned config)
            kind = best_recurrent(fs, h)
            for seq_len in config.DL_SEQ_LENS:
                if seq_len != config.SEQ_LEN:
                    run_model(fs, key, h, kind, arrays, f"tuned_seq{seq_len}", tuned_config(fs, h, kind), seq_len)
                    bar.update()
            del arrays
    bar.close()
    return evaluate()


if __name__ == "__main__":
    run()
