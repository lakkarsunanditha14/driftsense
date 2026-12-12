"""Phase 4, Steps P4.2-P4.3: the three classic baselines.

Every model has the same interface:  fit(train, val, seed) -> self,  score(split) -> scores,
where a "split" is a SplitData bundle and a higher score means "more anomalous".

    PCA              learns the "normal subspace" of TF-IDF vectors; the anomaly score is
                     the squared reconstruction error (SPE). Classic: Xu et al., SOSP 2009.
    IsolationForest  anomalies are easier to isolate with random splits, so they get shorter
                     tree paths.
    Both run in two settings (`train_on`), reported separately, never cherry-picked:
        "normal"  semi-supervised: fit on train sessions labelled normal
        "all"     unsupervised: fit on all train sessions, labels never used
    LightGBM         supervised gradient-boosted trees on counts + session stats, with early
                     stopping on validation PR-AUC. The strongest classic baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


@dataclass
class SplitData:
    counts: np.ndarray  # raw template counts
    tfidf: np.ndarray  # TF-IDF weighted counts
    stats: np.ndarray  # log-scaled session statistics
    labels: np.ndarray  # 0 = normal, 1 = anomaly

    @property
    def tabular(self) -> np.ndarray:
        """log-counts + stats: the feature matrix for the tree models."""
        return np.hstack([np.log1p(self.counts), self.stats])


def _fit_rows(data: SplitData, train_on: str) -> np.ndarray:
    if train_on == "normal":
        return data.labels == 0
    if train_on == "all":
        return np.ones(len(data.labels), dtype=bool)
    raise ValueError("train_on must be 'normal' or 'all'")


class PCABaseline:
    name = "pca"
    deterministic = True

    def __init__(self, variance: float = 0.95, train_on: str = "normal"):
        self.variance = variance
        self.train_on = train_on

    def fit(self, train: SplitData, val: SplitData, seed: int = 0) -> PCABaseline:
        rows = train.tfidf[_fit_rows(train, self.train_on)]
        self.mean_ = rows.mean(axis=0)
        self.pca_ = PCA(n_components=self.variance, svd_solver="full").fit(rows - self.mean_)
        return self

    def score(self, data: SplitData) -> np.ndarray:
        centered = data.tfidf - self.mean_
        reconstructed = self.pca_.inverse_transform(self.pca_.transform(centered))
        return np.sum((centered - reconstructed) ** 2, axis=1)

    def params(self) -> dict:
        return {
            "variance": self.variance,
            "train_on": self.train_on,
            "n_components": int(self.pca_.n_components_),
        }


class IsolationForestBaseline:
    name = "iforest"
    deterministic = False

    def __init__(self, n_estimators: int = 200, train_on: str = "normal"):
        self.n_estimators = n_estimators
        self.train_on = train_on

    def fit(self, train: SplitData, val: SplitData, seed: int = 0) -> IsolationForestBaseline:
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators, random_state=seed, n_jobs=-1
        ).fit(train.tabular[_fit_rows(train, self.train_on)])
        return self

    def score(self, data: SplitData) -> np.ndarray:
        return -self.model_.score_samples(data.tabular)  # flip: higher = more anomalous

    def params(self) -> dict:
        return {"n_estimators": self.n_estimators, "train_on": self.train_on}


class LightGBMBaseline:
    name = "lightgbm"
    deterministic = False

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        early_stopping_rounds: int = 50,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, train: SplitData, val: SplitData, seed: int = 0) -> LightGBMBaseline:
        self.model_ = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.model_.fit(
            train.tabular,
            train.labels,
            eval_X=(val.tabular,),
            eval_y=(val.labels,),
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
        )
        return self

    def score(self, data: SplitData) -> np.ndarray:
        return self.model_.predict_proba(data.tabular)[:, 1]

    def params(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "best_iteration": int(self.model_.best_iteration_ or self.n_estimators),
        }


MODELS = {
    "pca": PCABaseline,
    "iforest": IsolationForestBaseline,
    "lightgbm": LightGBMBaseline,
}
