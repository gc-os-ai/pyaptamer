import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from torch import optim

from pyaptamer.aptanet import AptaNetClassifier, AptaNetRegressor


def test_aptanet_classifier_hyperparameter_propagation():
    """
    Integration test to ensure that exposed hyperparameters are correctly
    propagated to the underlying selector and skorch model in AptaNetClassifier.
    """
    # Custom hyperparameters
    n_estimators = 50
    max_depth = 5
    lr = 0.001
    weight_decay = 0.01
    optimizer = optim.RMSprop

    clf = AptaNetClassifier(
        selector=RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
        ),
        lr=lr,
        weight_decay=weight_decay,
        optimizer=optimizer,
        random_state=42,
    )

    # Create dummy data
    X = np.random.rand(20, 10).astype(np.float32)
    y = np.random.randint(0, 2, 20).astype(np.float32)

    # Fit the classifier to build the internal pipeline
    clf.fit(X, y)

    # Access the internal pipeline
    pipeline = clf.pipeline_
    selector = pipeline.named_steps["select"]
    net = pipeline.named_steps["est"]

    # Check selector parameters
    assert selector.estimator.n_estimators == n_estimators
    assert selector.estimator.max_depth == max_depth
    assert selector.estimator.random_state is None

    # Check skorch (net) parameters
    assert net.lr == lr
    assert net.optimizer == optimizer
    assert net.optimizer__weight_decay == weight_decay
    # alpha and eps are defaults but we can check they exist
    assert net.optimizer__alpha == 0.9
    assert net.optimizer__eps == 1e-08

    clf2 = AptaNetClassifier(
        estimator=RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
        ),
        lr=lr,
        weight_decay=weight_decay,
        optimizer=optimizer,
        random_state=42,
    )

    # Fit the classifier to build the internal pipeline
    clf2.fit(X, y)

    pipeline = clf2.pipeline_
    est = pipeline.named_steps["est"]
    # Check selector parameters
    assert est.n_estimators == n_estimators
    assert est.max_depth == max_depth


def test_aptanet_regressor_hyperparameter_propagation():
    """
    Integration test to ensure that exposed hyperparameters are correctly
    propagated to the underlying selector and skorch model in AptaNetRegressor.
    """
    # Custom hyperparameters
    n_estimators = 40
    max_depth = 3
    lr = 0.0005
    weight_decay = 0.05
    optimizer = optim.RMSprop

    reg = AptaNetRegressor(
        selector=RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
        ),
        lr=lr,
        weight_decay=weight_decay,
        optimizer=optimizer,
        random_state=42,
    )

    # Create dummy data
    X = np.random.rand(20, 10).astype(np.float32)
    y = np.random.rand(20).astype(np.float32)

    # Fit the regressor to build the internal pipeline
    reg.fit(X, y)

    # Access the internal pipeline
    pipeline = reg.pipeline_
    selector = pipeline.named_steps["select"]
    net = pipeline.named_steps["est"]

    # Check selector parameters
    assert selector.estimator.n_estimators == n_estimators
    assert selector.estimator.max_depth == max_depth

    # Check skorch (net) parameters
    assert net.lr == lr
    assert net.optimizer == optimizer
    assert net.optimizer__weight_decay == weight_decay


def test_aptanet_hyperparameters_edge_cases():
    """
    Test that AptaNet components correctly handle edge-case hyperparameter inputs,
    such as `max_depth=None` (infinite depth for Random Forest).
    """
    clf = AptaNetClassifier(
        selector=RandomForestRegressor(
            max_depth=None,
            n_estimators=10,
        ),
        random_state=42,
    )

    # Create dummy data
    X = np.random.rand(20, 10).astype(np.float32)
    y = np.random.randint(0, 2, 20).astype(np.float32)

    # Ensure fitting does not raise an exception with max_depth=None
    clf.fit(X, y)

    # Verify the selector propagated None correctly
    pipeline = clf.pipeline_
    selector = pipeline.named_steps["select"]
    assert selector.estimator.max_depth is None


def test_classifier_default_selector_hyperparameter_propagation():
    """
    Regression test ensuring n_estimators, max_depth, and random_state are
    propagated to the default RandomForestRegressor selector in
    AptaNetClassifier.
    """
    clf = AptaNetClassifier(
        selector=None,
        n_estimators=5,
        max_depth=2,
        max_epochs=1,
        random_state=42,
    )

    rng = np.random.default_rng(42)
    X = rng.random((20, 10)).astype(np.float32)
    y = np.array([0, 1] * 10, dtype=np.float32)

    clf.fit(X, y)

    forest = clf.pipeline_.named_steps["select"].estimator_
    assert forest.n_estimators == 5
    assert forest.max_depth == 2
    assert forest.random_state == 42


def test_regressor_default_selector_hyperparameter_propagation():
    """
    Regression test ensuring n_estimators, max_depth, and random_state are
    propagated to the default RandomForestRegressor selector in
    AptaNetRegressor.
    """
    reg = AptaNetRegressor(
        selector=None,
        n_estimators=5,
        max_depth=2,
        max_epochs=1,
        random_state=42,
    )

    rng = np.random.default_rng(42)
    X = rng.random((20, 10)).astype(np.float32)
    y = rng.random(20).astype(np.float32)

    reg.fit(X, y)

    forest = reg.pipeline_.named_steps["select"].estimator_
    assert forest.n_estimators == 5
    assert forest.max_depth == 2
    assert forest.random_state == 42
