import numpy as np
import pandas as pd

from data_preprocessing import config
from dl_models import d01_sequences, d05_compare
from ml_models import m01_data, m04_resampling, m06_lime

TEST_METRICS = ["auroc", "auprc", "auroc_lo", "auroc_hi", "auprc_lo", "auprc_hi", "test_accuracy",
                "balanced_accuracy", "recall_0.5", "precision_0.5", "f1_0.5", "sensitivity_spec90"]


def check_split():
    for key in [m01_data.MODEL_KEY] + config.MODEL_CROSS_KEYS:
        sets = m01_data.load_sets("BASE", key, config.PRIMARY_HORIZON)
        train = set(sets["meta_train_all"]["patient_id"])
        for part in ["val", "test"]:
            assert not train & set(sets[f"meta_{part}"]["patient_id"]), f"{key}: {part} shares patients with train"
        assert (sets["meta_train"]["role"] == "train").all()
    print("split OK: training, validation and test patients are disjoint, the sample is training-only")


def check_resampling():
    sets = m01_data.load_sets("NOVEL", m01_data.MODEL_KEY, config.PRIMARY_HORIZON)
    for name in m04_resampling.RESAMPLERS:
        counts = m04_resampling.check_resample(name, sets)
        print(f"{name}: only the training sample was resampled ({counts['synthetic']} synthetic rows)")


def check_selection():
    """Shuffling every test metric must not change which model is chosen."""
    for path, select in [(config.ML_RESULTS_CSV, "ml"), (config.DL_RESULTS_CSV, "dl")]:
        results = pd.read_csv(path)
        shuffled = results.copy()
        test_rows = shuffled["metric"].isin(TEST_METRICS)
        rng = np.random.default_rng(0)
        shuffled.loc[test_rows, "value"] = rng.permutation(shuffled.loc[test_rows, "value"].to_numpy())
        if select == "ml":
            for fs in m01_data.FEATURE_SETS:
                a = m06_lime.select_best(results, fs, config.PRIMARY_HORIZON)
                b = m06_lime.select_best(shuffled, fs, config.PRIMARY_HORIZON)
                assert a == b, "LIME best-model selection depends on test metrics"
        a = d05_compare.best_configs(results, 2, config.PRIMARY_HORIZON)
        b = d05_compare.best_configs(shuffled, 2, config.PRIMARY_HORIZON)
        assert a == b, f"{select} cross-hospital model choice depends on test metrics"
    print("selection OK: best models are chosen on validation AUPRC, test metrics are never used")


def check_lime():
    sets = m01_data.load_sets("NOVEL", m01_data.MODEL_KEY, config.PRIMARY_HORIZON)
    explainer = m06_lime.make_explainer(sets)
    # LIME keeps, per feature, the quartile-bin frequencies and the mean value in each bin;
    # together they give back the column means of the data it was built from
    X = sets["X_train"].astype("float64")
    for f in range(X.shape[1]):
        values, freqs = explainer.feature_values[f], explainer.feature_frequencies[f]
        means = explainer.discretizer.means[f]
        rebuilt = sum(means[int(v)] * fr for v, fr in zip(values, freqs))
        assert np.isclose(rebuilt, X[:, f].mean(), atol=1e-4), \
            "the LIME explainer was not built from the training sample"
    print("LIME OK: the explainer statistics come from the training sample")


def check_windows():
    arrays = d01_sequences.load_arrays("BASE", m01_data.MODEL_KEY, config.PRIMARY_HORIZON,
                                       d01_sequences.torch.device("cpu"))
    rng = np.random.default_rng(0)
    patients = arrays["meta"]["patient_id"].to_numpy()
    X = arrays["X"].numpy()
    rows = rng.choice(len(patients), 500, replace=False)
    x, mask = d01_sequences.gather(arrays, rows, config.SEQ_LEN)
    for k, row in enumerate(rows):
        first = row
        while first > 0 and patients[first - 1] == patients[row] and row - first + 1 < config.SEQ_LEN:
            first -= 1
        n = row - first + 1
        assert mask[k].sum().item() == n and mask[k, -n:].all()
        assert np.array_equal(x[k, -n:].numpy(), X[first:row + 1]), "window is not the patient's past rows"
        assert (x[k, :-n].numpy() == 0).all() if n < config.SEQ_LEN else True
    print("DL windows OK: each window holds only the same patient's current and earlier rows")


def run():
    check_split()
    check_resampling()
    check_selection()
    check_lime()
    check_windows()


if __name__ == "__main__":
    run()
