import numpy as np
import polars as pl
import pytest

from driftsense.evaluate.metrics import best_f1_threshold, bootstrap_ci, evaluate
from driftsense.features.counts import CountVectorizer, session_stats
from driftsense.models.baselines import MODELS, SplitData


def _sessions(template_lists, labels=None):
    n = len(template_lists)
    return pl.DataFrame(
        {
            "template_ids": template_lists,
            "gaps_s": [[0.0] + [1.0] * (len(t) - 1) for t in template_lists],
            "n_lines": [len(t) for t in template_lists],
            "n_unknown": [sum(1 for x in t if x == -1) for t in template_lists],
            "duration_s": [len(t) - 1 for t in template_lists],
            "label": labels if labels is not None else [0] * n,
        },
        schema_overrides={"template_ids": pl.List(pl.Int32)},
    )


def test_vocab_is_learned_from_train_only():
    train = _sessions([[1, 2, 2], [1, 3]])
    vec = CountVectorizer().fit(train)
    assert vec.vocab == [1, 2, 3, -1]

    test = _sessions([[1, 9, 9]])  # template 9 never seen in train -> UNKNOWN column
    counts = vec.counts(test)
    assert counts.tolist() == [[1.0, 0.0, 0.0, 2.0]]


def test_tfidf_upweights_rare_templates():
    train = _sessions([[1, 2], [1], [1], [1]])
    vec = CountVectorizer().fit(train)
    tfidf = vec.tfidf(_sessions([[1, 2]]))[0]
    assert tfidf[1] > tfidf[0]  # template 2 is rarer than template 1


def test_session_stats_shape():
    stats = session_stats(_sessions([[1, 2, 3], [1]]))
    assert stats.shape == (2, 6)
    assert np.all(stats >= 0)


def test_best_threshold_and_metrics_on_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr = best_f1_threshold(y, s)
    m = evaluate(y, s, thr)
    assert m["f1"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["false_alarm_rate"] == 0.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = y + rng.normal(0, 0.8, 500)
    thr = best_f1_threshold(y, s)
    ci = bootstrap_ci(y, s, thr, n_resamples=200)
    point = evaluate(y, s, thr)
    assert ci["pr_auc_ci"][0] <= point["pr_auc"] <= ci["pr_auc_ci"][1]


@pytest.mark.parametrize("name", list(MODELS))
def test_every_baseline_separates_an_easy_problem(name):
    rng = np.random.default_rng(0)

    def make(n_normal, n_anom):
        # Anomalies use template 0 far more often than normal sessions do. (Note: a
        # column that is constant in normal data would be invisible to Isolation Forest,
        # which only splits on features that vary in its training sample.)
        normal = rng.poisson(5, size=(n_normal, 6)).astype(np.float32)
        anom = rng.poisson(5, size=(n_anom, 6)).astype(np.float32)
        anom[:, 0] = rng.poisson(40, size=n_anom)
        counts = np.vstack([normal, anom])
        labels = np.array([0] * n_normal + [1] * n_anom, dtype=np.int8)
        stats = np.log1p(counts.sum(axis=1, keepdims=True)).repeat(6, axis=1)
        tfidf = counts / counts.sum(axis=1, keepdims=True)
        return SplitData(counts=counts, tfidf=tfidf, stats=stats, labels=labels)

    train, val, test = make(400, 40), make(200, 20), make(200, 20)
    params = {"n_estimators": 50} if name in ("iforest", "lightgbm") else {}
    if name == "pca":
        # The toy tf-idf rows sum to 1, so they span only 5 directions, and 95% variance
        # keeps all 5: the residual is then rounding noise and differs between Windows and
        # Linux. Keeping 60% (3 directions) leaves a real residual to score.
        params = {"variance": 0.6}
    model = MODELS[name](**params).fit(train, val, seed=0)
    thr = best_f1_threshold(val.labels, model.score(val))
    assert (
        evaluate(test.labels, model.score(test), thr)["pr_auc"] > 0.5
    )  # chance level is about 0.09
