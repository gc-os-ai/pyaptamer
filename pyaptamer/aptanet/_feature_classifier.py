__author__ = ["nennomp", "satvshr"]
__all__ = ["AptaNetClassifier", "AptaNetRegressor"]

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data
from torch import optim

from pyaptamer.aptanet._aptanet_nn import AptaNetMLP


class AptaNetClassifier(ClassifierMixin, BaseEstimator):
    """
    AptaNet-style binary classifier for aptamer–protein interaction prediction.

    This estimator applies a tree-based `SelectFromModel` (RandomForest)
    to filter input features, then trains a skorch-wrapped multi-layer
    perceptron (`AptaNetMLP`) with BCE-with-logits loss. [1]_

    Equivalent to ``Pipeline`` of ``SelectFromModel(selector)`` and ``classifier``.

    This classifier builds an internal sklearn `Pipeline` and delegates `fit`,
    `predict`, and other methods to it, while exposing convenient knobs for both
    the selector and the neural network.

    The estimator is non-deterministic and only supports binary classification.

    Parameters
    ----------
    selector : sklearn regressor instance or None, default=None
        Estimator used for feature selection in ``SelectFromModel`` step. When
        ``None``, a ``RandomForestRegressor`` with
        ``n_estimators=self.n_estimators``, ``max_depth=self.max_depth``, and
        ``random_state=self.random_state`` is used. When a custom ``selector``
        is provided, ``n_estimators`` and ``max_depth`` are ignored.

        The ``threshold`` parameter of ``SelectFromModel`` can be configured
        directly via the ``threshold`` parameter of this class.

    estimator : sklearn classifier instance or None, default=None
        Estimator used for the classification step in the pipeline.
        Default (None) is a ``NeuralNetBinaryClassifier`` instance using
        ``module=AptaNetMLP``.
        For convenience, nested parameters of this classifier can be directly
        configured through this class:

        * Parameters of ``AptaNetMLP`` can be directly set via ``input_dim``,
          ``hidden_dim``, ``n_hidden`` and ``dropout``.
        * ``optimizer`` parameters can be directly set via ``alpha``, ``eps``,
          and ``weight_decay``.
        * Remaining parameters ``criterion``, ``max_epochs``, ``lr``, ``verbose``
          are parameters of ``NeuralNetBinaryClassifier``

        If ``estimator`` is not ``NeuralNetBinaryClassifier`` but an ``sklearn``
        classifier instance, the remaining parameters of this class are ignored;
        classifier parameters should be set directly, in the classifier.

    threshold : str or float, default="mean"
        Threshold passed to ``SelectFromModel`` (e.g. ``"mean"`` or a float).

    input_dim : int or None, default=None
        Size of the input layer in the neural net. If `None`, it is inferred
        from the feature matrix shape by the underlying module.
    hidden_dim : int, default=128
        Number of units in each hidden layer of the neural net.
    n_hidden : int, default=7
        Number of hidden layers in the neural net.
    dropout : float, default=0.3
        Dropout probability used in the neural net.
    max_epochs : int, default=200
        Maximum number of training epochs for the neural net.
    lr : float, default=0.00014
        Learning rate for the optimizer.
    alpha : float, default=0.9
        Discounting factor (rho) for the squared-gradient moving average
        in RMSprop. Only used when ``optimizer`` is ``torch.optim.RMSprop``.
    eps : float, default=1e-08
        Epsilon value for numerical stability in the optimizer.
    weight_decay : float, default=0.0
        L2 regularisation (weight decay) applied by the optimizer. Increasing
        this value helps prevent the neural network from overfitting.
    n_estimators : int, default=300
        Number of trees in the default ``RandomForestRegressor`` used for
        feature selection when ``selector`` is ``None``. Does not override a
        user-provided custom ``selector``.
    max_depth : int or None, default=9
        Maximum depth of each tree in the default ``RandomForestRegressor``
        used for feature selection when ``selector`` is ``None``. Does not
        override a user-provided custom ``selector``.
    optimizer : torch.optim.Optimizer class, default=torch.optim.RMSprop
        PyTorch optimizer class to use for training the neural network.
    device : str or None, default=None
        Device string passed to skorch (e.g. ``"cpu"``, ``"cuda"``,
        ``"cuda:1"``). When ``None``, the device is selected automatically:
        ``"cuda"`` if a GPU is available, otherwise ``"cpu"``.
    random_state : int or None, default=None
        Random seed for reproducibility. When set, both NumPy and Torch seeds
        are fixed.
    verbose : int, default=0
        Verbosity level for the underlying skorch neural net.

    References
    ----------
    .. [1] Emami, N., Ferdousi, R. AptaNet as a deep learning approach for
       aptamer–protein interaction prediction. Sci Rep 11, 6074 (2021).
       https://doi.org/10.1038/s41598-021-85629-0
    .. [2] https://github.com/nedaemami/AptaNet
    .. [3] https://www.nature.com/articles/s41598-021-85629-0.pdf
    """

    def __init__(
        self,
        selector=None,
        estimator=None,
        threshold="mean",
        input_dim=None,
        hidden_dim=128,
        n_hidden=7,
        dropout=0.3,
        max_epochs=200,
        lr=0.00014,
        alpha=0.9,
        eps=1e-08,
        weight_decay=0.0,
        n_estimators=300,
        max_depth=9,
        optimizer=None,
        device=None,
        random_state=None,
        verbose=0,
    ):
        self.selector = selector
        self.estimator = estimator
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_hidden = n_hidden
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.lr = lr
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.optimizer = optimizer
        self.device = device
        self.estimator = estimator
        self.random_state = random_state
        self.threshold = threshold
        self.verbose = verbose

    def _build_pipeline(self):
        from skorch import NeuralNetBinaryClassifier

        if self.selector is None:
            base_estimator = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )
        else:
            base_estimator = clone(self.selector)
        selector = SelectFromModel(estimator=base_estimator, threshold=self.threshold)

        if self.estimator is not None:
            return Pipeline([("select", selector), ("est", clone(self.estimator))])

        optimizer = self.optimizer if self.optimizer is not None else optim.RMSprop
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")

        net = NeuralNetBinaryClassifier(
            module=AptaNetMLP,
            module__input_dim=self.input_dim,
            module__hidden_dim=self.hidden_dim,
            module__n_hidden=self.n_hidden,
            module__dropout=self.dropout,
            module__output_dim=1,
            module__use_lazy=True,
            criterion=nn.BCEWithLogitsLoss,
            max_epochs=self.max_epochs,
            lr=self.lr,
            optimizer=optimizer,
            optimizer__alpha=self.alpha,
            optimizer__eps=self.eps,
            optimizer__weight_decay=self.weight_decay,
            device=device,
            torch_load_kwargs={"weights_only": False},
            verbose=self.verbose,
        )
        return Pipeline([("select", selector), ("est", net)])

    def fit(self, X, y):
        """
        Fit the classifier on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Binary class labels (0/1).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = validate_data(self, X, y)
        y_type = type_of_target(y, input_name="y", raise_unknown=True)
        if y_type != "binary":
            raise ValueError(
                f"Only binary classification is supported. Got target type {y_type}."
            )

        self.classes_, y = np.unique(y, return_inverse=True)
        with torch.random.fork_rng(enabled=self.random_state is not None):
            if self.random_state is not None:
                torch.manual_seed(self.random_state)
            self.pipeline_ = self._build_pipeline()
            self.pipeline_.fit(
                X.astype(np.float32, copy=False), y.astype(np.float32, copy=False)
            )
        return self

    def predict_proba(self, X):
        """
        Predict class probabilities for samples in `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probability estimates for each class.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(np.float32, copy=False)
        return self.pipeline_.predict_proba(X)

    def predict(self, X):
        """
        Predict binary class labels for samples in `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(np.float32, copy=False)
        y = self.pipeline_.predict(X).astype(int, copy=False)
        return self.classes_[y]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        tags.classifier_tags.poor_score = True
        tags.non_deterministic = True
        return tags


class AptaNetRegressor(RegressorMixin, BaseEstimator):
    """
    AptaNet-style regressor for aptamer–protein interaction prediction.

    This estimator applies a tree-based `SelectFromModel` (RandomForest)
    to filter input features, then trains a skorch-wrapped multi-layer
    perceptron (`AptaNetMLP`) with mean squared error loss. [1]_

    This regressor builds an internal sklearn `Pipeline` and delegates `fit`,
    `predict`, and other methods to it, while exposing convenient knobs for both
    the selector and the neural network.

    The estimator is non-deterministic and supports continuous regression targets.

    References
    ----------
    .. [1] Emami, N., Ferdousi, R. AptaNet as a deep learning approach for
       aptamer–protein interaction prediction. Sci Rep 11, 6074 (2021).
       https://doi.org/10.1038/s41598-021-85629-0
    .. [2] https://github.com/nedaemami/AptaNet
    .. [3] https://www.nature.com/articles/s41598-021-85629-0.pdf

    Parameters
    ----------
    selector : sklearn regressor instance or None, default=None
        Estimator used for feature selection in ``SelectFromModel`` step. When
        ``None``, a ``RandomForestRegressor`` with
        ``n_estimators=self.n_estimators``, ``max_depth=self.max_depth``, and
        ``random_state=self.random_state`` is used. When a custom ``selector``
        is provided, ``n_estimators`` and ``max_depth`` are ignored.

        The ``threshold`` parameter of ``SelectFromModel`` can be configured
        directly via the ``threshold`` parameter of this class.

    estimator : sklearn regressor instance or None, default = None
        Estimator used for the regression step in the pipeline.
        Default (None) is a ``NeuralNetBinaryRegressor`` instance using
        ``module=AptaNetMLP``.
        For convenience, nested parameters of this regressor can be directly
        configured through this class:

        * Parameters of ``AptaNetMLP`` can be directly set via ``input_dim``,
          ``hidden_dim``, ``n_hidden`` and ``dropout``.
        * ``optimizer`` parameters can be directly set via ``alpha``, ``eps``,
          and ``weight_decay``.
        * Remaining parameters ``criterion``, ``max_epochs``, ``lr``, ``verbose``
          are parameters of ``NeuralNetBinaryRegressor``

        If ``estimator`` is not ``NeuralNetBinaryRegressor`` but an ``sklearn``
        regressor instance, the remaining parameters of this class are ignored;
        regressor parameters should be set directly, in the regressor.

    threshold : str or float, default="mean"
        Threshold passed to ``SelectFromModel`` (e.g. ``"mean"`` or a float).

    input_dim : int or None, default=None
        Size of the input layer in the neural net. If `None`, it is inferred
        from the feature matrix shape by the underlying module.
    hidden_dim : int, default=128
        Number of units in each hidden layer of the neural net.
    n_hidden : int, default=7
        Number of hidden layers in the neural net.
    dropout : float, default=0.3
        Dropout probability used in the neural net.
    max_epochs : int, default=200
        Maximum number of training epochs for the neural net.
    lr : float, default=0.00014
        Learning rate for the optimizer.
    alpha : float, default=0.9
        Discounting factor (rho) for the squared-gradient moving average
        in RMSprop. Only used when ``optimizer`` is ``torch.optim.RMSprop``.
    eps : float, default=1e-08
        Epsilon value for numerical stability in the optimizer.
    weight_decay : float, default=0.0
        L2 regularisation (weight decay) applied by the optimizer. Increasing
        this value helps prevent the neural network from overfitting.
    n_estimators : int, default=300
        Number of trees in the default ``RandomForestRegressor`` used for
        feature selection when ``selector`` is ``None``. Does not override a
        user-provided custom ``selector``.
    max_depth : int or None, default=9
        Maximum depth of each tree in the default ``RandomForestRegressor``
        used for feature selection when ``selector`` is ``None``. Does not
        override a user-provided custom ``selector``.
    optimizer : torch.optim.Optimizer class, default=torch.optim.RMSprop
        PyTorch optimizer class to use for training the neural network.
    device : str or None, default=None
        Device string passed to skorch (e.g. ``"cpu"``, ``"cuda"``,
        ``"cuda:1"``). When ``None``, the device is selected automatically:
        ``"cuda"`` if a GPU is available, otherwise ``"cpu"``.
    random_state : int or None, default=None
        Random seed for reproducibility. When set, both NumPy and Torch seeds
        are fixed.
        Seed for the feature selector and for Torch during ``fit``. The global
        NumPy and Torch random states are left unchanged.
    verbose : int, default=0
        Verbosity level for the underlying skorch neural net.
    """

    def __init__(
        self,
        selector=None,
        estimator=None,
        threshold="mean",
        input_dim=None,
        hidden_dim=128,
        n_hidden=7,
        dropout=0.3,
        max_epochs=200,
        lr=0.00014,
        alpha=0.9,
        eps=1e-08,
        weight_decay=0.0,
        n_estimators=300,
        max_depth=9,
        optimizer=None,
        device=None,
        random_state=None,
        verbose=0,
    ):
        self.estimator = estimator
        self.selector = selector
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_hidden = n_hidden
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.lr = lr
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.optimizer = optimizer
        self.device = device
        self.random_state = random_state
        self.threshold = threshold
        self.verbose = verbose

    def _build_pipeline(self):
        from skorch import NeuralNetRegressor

        if self.selector is None:
            base_estimator = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )
        else:
            base_estimator = clone(self.selector)
        selector = SelectFromModel(estimator=base_estimator, threshold=self.threshold)

        if self.estimator is not None:
            return Pipeline([("select", selector), ("est", clone(self.estimator))])

        optimizer = self.optimizer if self.optimizer is not None else optim.RMSprop
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")

        net = NeuralNetRegressor(
            module=AptaNetMLP,
            module__input_dim=self.input_dim,
            module__hidden_dim=self.hidden_dim,
            module__n_hidden=self.n_hidden,
            module__dropout=self.dropout,
            module__output_dim=1,
            module__use_lazy=True,
            criterion=nn.MSELoss,
            max_epochs=self.max_epochs,
            lr=self.lr,
            optimizer=optimizer,
            optimizer__alpha=self.alpha,
            optimizer__eps=self.eps,
            optimizer__weight_decay=self.weight_decay,
            device=device,
            torch_load_kwargs={"weights_only": False},
            verbose=self.verbose,
        )

        return Pipeline([("select", selector), ("est", net)])

    def fit(self, X, y):
        """
        Fit the regressor on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Continuous regression targets.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = validate_data(self, X, y)
        y = y.reshape(-1, 1)

        with torch.random.fork_rng(enabled=self.random_state is not None):
            if self.random_state is not None:
                torch.manual_seed(self.random_state)
            self.pipeline_ = self._build_pipeline()
            self.pipeline_.fit(
                X.astype(np.float32, copy=False), y.astype(np.float32, copy=False)
            )
        return self

    def predict(self, X):
        """
        Predict continuous values for samples in `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted continuous values.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False).astype(np.float32, copy=False)
        return self.pipeline_.predict(X).reshape(-1)

    def score(self, X, y):
        from sklearn.metrics import r2_score

        return r2_score(y, self.predict(X))

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.regressor_tags.poor_score = True
        tags.non_deterministic = True
        return tags
