import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE

from tqdm.auto import tqdm

from data_preprocessing import config, storage, utils
from ml_models import m01_data, m02_default, m03_tuned

RESAMPLERS = ["SMOTE", "ADASYN", "BorderlineSMOTE"]


def make_sampler(name):
    if name == "SMOTE":
        return SMOTE(random_state=config.RANDOM_STATE)
    if name == "ADASYN":
        return ADASYN(random_state=config.RANDOM_STATE)
    if name == "BorderlineSMOTE":
        return BorderlineSMOTE(random_state=config.RANDOM_STATE)
    raise ValueError(name)


def check_resample(name, sets):
    """Resample the training sample once to show the class counts, and check that the
    output is the training rows plus synthetic rows only (nothing from validation/test)."""
    X, y = sets["X_train"], sets["y_train"]
    X_res, y_res = make_sampler(name).fit_resample(X, y)
    n = len(y)
    # imblearn keeps the original rows first, then appends the synthetic ones
    assert np.array_equal(X_res[:n], X) and np.array_equal(y_res[:n], y), "original rows changed"
    assert (y_res[n:] == 1).all(), "synthetic rows must all be positive"
    synthetic = {r.tobytes() for r in X_res[n:]}
    for part in ["val", "test"]:
        assert not synthetic & {r.tobytes() for r in sets[f"X_{part}"]}, f"{part} rows in the resampled data"
    return {"resampler": name, "before 0": int((y == 0).sum()), "before 1": int((y == 1).sum()),
            "after 0": int((y_res == 0).sum()), "after 1": int((y_res == 1).sum()), "synthetic": len(y_res) - n}


def planned_jobs(feature_sets=None, horizons=None):
    horizons = config.MODEL_HORIZONS if horizons is None else horizons
    return [m02_default.job_name(fs, m01_data.MODEL_KEY, h, m, "tuned", r)
            for fs in feature_sets or m01_data.FEATURE_SETS for h in horizons for r in RESAMPLERS
            for m in m02_default.ML_MODELS + m02_default.ENSEMBLES]


def run(force=False, horizons=None, feature_sets=None):
    horizons = config.MODEL_HORIZONS if horizons is None else horizons
    names = planned_jobs(feature_sets, horizons)
    storage.resume_summary("Track A resampled models", {n: m02_default.job_status(n) for n in names})
    bar = tqdm(total=len(names), desc="Track A resampling", unit="job")
    for fs in feature_sets or m01_data.FEATURE_SETS:
        for h in horizons:
            sets = m01_data.load_sets(fs, m01_data.MODEL_KEY, h)
            print(f"{fs}, horizon {h} h, class counts of the training sample before and after resampling:")
            utils.show(pd.DataFrame([check_resample(r, sets) for r in RESAMPLERS]).set_index("resampler"))
            params = {n: m03_tuned.best_params(fs, h)[n] for n in m02_default.ML_MODELS}
            for resampler in RESAMPLERS:
                for model in m02_default.ML_MODELS + m02_default.ENSEMBLES:
                    # tuned parameters are reused; the sampler sits inside an imblearn pipeline,
                    # so in Stacking/Blending it resamples only each fold's training part
                    name = m02_default.job_name(fs, m01_data.MODEL_KEY, h, model, "tuned", resampler)
                    m02_default.run_job(name, model, params, make_sampler(resampler), sets)
                    bar.update()
    bar.close()


if __name__ == "__main__":
    run()
