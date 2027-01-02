__author__ = "satvshr"
__all__ = ["Benchmarking"]

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_validate


class Benchmarking:
    """
    Benchmark estimators using cross-validation.

    You can:

    - pass `X, y` (feature matrix and labels/targets) along with `cv`
      to use any cross-validation strategy;
    - if you want a fixed train/test split, pass a `PredefinedSplit`
      object as `cv`.

    Parameters
    ----------
    estimators : list[estimator] | estimator
        List of sklearn-like estimators implementing `fit` and `predict`.
    metrics : list[callable] | callable
        List of callables with signature `(y_true, y_pred) -> float`.
        Metrics sharing a `__name__`, such as two `functools.partial`
        wrappers of the same function, are suffixed `_0`, `_1` in the
        results index, in the order they are passed.
    X : array-like
        Feature matrix.
    y : array-like
        Target vector.
    cv : int, CV splitter, or None, default=None
        Cross-validation strategy. If `None`, defaults to 5-fold CV.
        If you want to use an explicit train/test split, pass a
        `PredefinedSplit` object.

    Attributes
    ----------
    results : pd.DataFrame
        DataFrame produced by :meth:`run`.

        - Index: pandas.MultiIndex with two levels (names shown in parentheses)
            - level 0 "estimator": estimator name
            - level 1 "metric": evaluator name
        - Columns: ["train", "test"] (both floats)
        - Cell values: mean scores (float) computed across CV folds:
            - "train" = mean of cross_validate(...)[f"train_{metric}"]
            - "test"  = mean of cross_validate(...)[f"test_{metric}"]

    Example
    -------
    >>> import numpy as np
    >>> from sklearn.metrics import accuracy_score
    >>> from sklearn.model_selection import PredefinedSplit
    >>> from pyaptamer.benchmarking._base import Benchmarking
    >>> from pyaptamer.aptanet import AptaNetPipeline
    >>> aptamer_seq = "AGCTTAGCGTACAGCTTAAAAGGGTTTCCCCTGCCCGCGTAC"
    >>> protein_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    >>> # dataset: 20 aptamer–protein pairs
    >>> X = [(aptamer_seq, protein_seq) for _ in range(20)]
    >>> y = np.array([0] * 10 + [1] * 10, dtype=np.float32)
    >>> clf = AptaNetPipeline(k=4)
    >>> # define a fixed train/test split
    >>> test_fold = np.ones(len(y)) * -1
    >>> test_fold[-2:] = 0
    >>> cv = PredefinedSplit(test_fold)
    >>> bench = Benchmarking(
    ...     estimators=[clf],
    ...     metrics=[accuracy_score],
    ...     X=X,
    ...     y=y,
    ...     cv=cv,
    ... )
    >>> summary = bench.run()  # doctest: +SKIP
    """

    def __init__(self, estimators, metrics, X, y, cv=None):
        self.estimators = estimators if isinstance(estimators, list) else [estimators]
        self.metrics = metrics if isinstance(metrics, list) else [metrics]
        self.X = X
        self.y = y
        self.cv = cv
        self.results = None

    def _to_scorers(self, metrics):
        """Convert metric callables to a dict of scorers.

        Metrics that resolve to the same name - two ``functools.partial``
        objects or two lambdas, for example - are suffixed ``_0``, ``_1``,
        so that none is silently dropped. This mirrors how :meth:`run`
        names several estimators of the same class.
        """
        names = []
        name_counts = {}
        for metric in metrics:
            if not callable(metric):
                raise ValueError("Each metric should be a callable.")
            base = (
                metric.__name__
                if hasattr(metric, "__name__")
                else metric.__class__.__name__
            )
            names.append(base)
            name_counts[base] = name_counts.get(base, 0) + 1

        scorers = {}
        name_indices = {}
        for metric, base in zip(metrics, names, strict=True):
            if name_counts[base] > 1:
                idx = name_indices.get(base, 0)
                name_indices[base] = idx + 1
                name = f"{base}_{idx}"
            else:
                name = base
            scorers[name] = make_scorer(metric)
        return scorers

    def _to_df(self, results):
        """Convert nested results to a unified DataFrame."""
        records = []
        index = []

        for est_name, est_scores in results.items():
            for metric_name, scores in est_scores.items():
                records.append(scores)
                index.append((est_name, metric_name))

        index = pd.MultiIndex.from_tuples(index, names=["estimator", "metric"])
        return pd.DataFrame(records, index=index, columns=["train", "test"])

    def run(self):
        """
        Train each estimator and evaluate with cross-validation.

        Returns
        -------
        results : pd.DataFrame

            - Index: pandas.MultiIndex with two levels (names shown in parentheses)
                - level 0 "estimator": estimator name
                - level 1 "metric": evaluator name
            - Columns: ["train", "test"] (both floats)
            - Cell values: mean scores (float) computed across CV folds:
                - "train" = mean of cross_validate(...)[f"train_{metric}"]
                - "test"  = mean of cross_validate(...)[f"test_{metric}"]

        """
        self.scorers_ = self._to_scorers(self.metrics)

        X = self.X
        y = self.y

        results = {}

        # pre-cout class names so samclass estimaters get unique keys
        name_counts = {}
        for estimator in self.estimators:
            base = estimator.__class__.__name__
            name_counts[base] = name_counts.get(base, 0) + 1

        X_inner, y_inner = self._coerce_x_y(X, y)

        name_indices = {}
        for estimator in self.estimators:
            base = estimator.__class__.__name__
            if name_counts[base] > 1:
                idx = name_indices.get(base, 0)
                est_name = f"{base}_{idx}"
                name_indices[base] = idx + 1
            else:
                est_name = base

            cv_results = cross_validate(
                estimator,
                X_inner,
                y_inner,
                cv=self.cv,
                scoring=self.scorers_,
                return_train_score=True,
            )

            # average across folds
            est_scores = {}
            for metric in self.scorers_.keys():
                est_scores[metric] = {
                    "train": float(np.mean(cv_results[f"train_{metric}"])),
                    "test": float(np.mean(cv_results[f"test_{metric}"])),
                }

            results[est_name] = est_scores

        self.results = self._to_df(results)
        return self.results

    def _coerce_x_y(self, X, y):
        """Coerce X and y to internally supported types."""
        if isinstance(X, list):
            X = pd.DataFrame(X)
        if isinstance(y, list):
            y = pd.DataFrame(y)
        return X, y
