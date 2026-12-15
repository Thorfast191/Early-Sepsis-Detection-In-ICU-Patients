import os
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def adjust_for_label_shift(
    probs: np.ndarray,
    train_prior: float,
    target_prior: float = 0.5,
    tau: float = 1.0,
) -> np.ndarray:
    eps = 1e-6
    p = np.clip(probs, eps, 1.0 - eps)
    pi_tr = np.clip(train_prior, eps, 1.0 - eps)
    pi_te = np.clip(target_prior, eps, 1.0 - eps)

    logits = np.log(p / (1.0 - p)) / tau
    shift = np.log((1.0 - pi_tr) / pi_tr) + np.log(pi_te / (1.0 - pi_te))
    return 1.0 / (1.0 + np.exp(-(logits + shift)))


class TabICLDistPFNClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        use_distpfn: bool = True,
        target_prior: float = 0.5,
        tau: float = 1.0,
        predict_batch_size: int = 5000,
        **tabicl_kwargs,
    ):
        self.use_distpfn = use_distpfn
        self.target_prior = target_prior
        self.tau = tau
        self.predict_batch_size = predict_batch_size
        self.tabicl_kwargs = tabicl_kwargs
        self.model_ = None
        self.train_prior_ = None

    def fit(self, X, y):
        from tabicl import TabICLClassifier

        y_arr = np.asarray(y)
        self.train_prior_ = float(y_arr.mean())
        self.classes_ = np.unique(y_arr)
        self.model_ = TabICLClassifier(**self.tabicl_kwargs)
        self.model_.fit(X, y_arr)
        return self

    def predict_proba(self, X):
        chunks = []
        n = len(X)
        for start in range(0, n, self.predict_batch_size):
            end = min(start + self.predict_batch_size, n)
            X_chunk = X.iloc[start:end] if hasattr(X, "iloc") else X[start:end]
            chunks.append(self.model_.predict_proba(X_chunk))
        probs = np.vstack(chunks)

        if not self.use_distpfn:
            return probs

        p1 = adjust_for_label_shift(
            probs[:, 1],
            train_prior=self.train_prior_,
            target_prior=self.target_prior,
            tau=self.tau,
        )
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_tabicl_model(use_distpfn: bool = False, target_prior: float = 0.5, tau: float = 1.0, **kwargs):
    os.makedirs("/tmp/tabicl_offload", exist_ok=True)
    defaults = dict(
        n_estimators=4,
        disk_offload_dir="/tmp/tabicl_offload",
    )
    defaults.update(kwargs)
    return TabICLDistPFNClassifier(
        use_distpfn=use_distpfn,
        target_prior=target_prior,
        tau=tau,
        **defaults,
    )


def make_xrfm_model(**kwargs):
    from xrfm import xRFM

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", xRFM(**kwargs)),
    ])


def get_2026_models(include_distpfn: bool = True) -> dict:
    models = {
        "TabICLv2": make_tabicl_model(use_distpfn=False),
        "xRFM": make_xrfm_model(),
    }
    if include_distpfn:
        models["TabICLv2_DistPFN"] = make_tabicl_model(use_distpfn=True, target_prior=0.5)
    return models
