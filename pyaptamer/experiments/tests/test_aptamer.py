"""Test suite for the AptamerEval experiment classes."""

__author__ = ["nennomp", "siddharth7113"]

import numpy
import pytest
from skbase._exceptions import NotFittedError
from sklearn.dummy import DummyClassifier

from pyaptamer.aptatrans import AptaTransClassifier, AptaTransPipeline
from pyaptamer.data import MoleculeLoader
from pyaptamer.experiments import AptamerEvalAptaNet, AptamerEvalAptaTrans


class MockPipeline:
    """Mock fitted pipeline with fixed binding probabilities."""

    def __init__(self, fixed_score=0.7, aptamer_col="aptamer", protein_col="protein"):
        self.fixed_score = fixed_score
        self.aptamer_col = aptamer_col
        self.protein_col = protein_col
        self.is_fitted = True

    def predict_proba(self, X):
        """
        Mock predict method that returns fixed scores for binary classification (no
        binding, binding).

        ``X`` is a :class:`~pyaptamer.data.loader.MoleculeLoader`; materialize it
        to learn how many pairs to score.
        """
        n = len(X.to_dataframe())
        # return probability scores as a list
        return numpy.array([[1 - self.fixed_score, self.fixed_score]] * n)

    def fit(self, X, y):
        """Mock fit method."""
        self.is_fitted = True
        return self


@pytest.fixture
def pipeline():
    return MockPipeline()


@pytest.fixture
def target():
    return "ACDEFGHIKLMNPQRSTVWY"


class TestAptamerEvalConcrete:
    """Test suite for concrete AptamerEval implementations (AptaTrans and AptaNet)."""

    @pytest.fixture
    def experiment(self, request, target, pipeline):
        """Return an AptamerEval instance of the class named by the parameter."""
        return request.param(target=target, pipeline=pipeline)

    @pytest.mark.parametrize(
        "experiment", [AptamerEvalAptaNet, AptamerEvalAptaTrans], indirect=True
    )
    def test_evaluate(self, experiment):
        """Check that the experiment's evaluation method works correctly."""
        aptamer_candidate = "ACGU"
        score = experiment.evaluate(aptamer_candidate)
        assert isinstance(score, numpy.float64)


class RecordingPipeline(MockPipeline):
    """Mock pipeline that records the column names it is asked to score."""

    def predict_proba(self, X):
        self.columns = X.to_dataframe().columns.tolist()
        return super().predict_proba(X)


@pytest.mark.parametrize("eval_cls", [AptamerEvalAptaNet, AptamerEvalAptaTrans])
def test_evaluate_uses_the_pipeline_column_names(eval_cls, target):
    """The pair is built with the column names the pipeline was configured with."""
    pipeline = RecordingPipeline(aptamer_col="apt", protein_col="target")
    eval_cls(target=target, pipeline=pipeline).evaluate("ACGU")
    assert pipeline.columns == ["apt", "target"]


@pytest.fixture(scope="module")
def fitted_aptatrans_pipeline():
    """Small fitted AptaTransPipeline using AptaTransClassifier with batch_size=16."""
    aptamer = "AGCUUAGCGUACAGCUUAAA"
    protein = "ACDEFGHIKACDEFGHIK"
    X = MoleculeLoader(data={"aptamer": [aptamer] * 8, "protein": [protein] * 8})
    y = numpy.array([0, 1] * 4)
    clf = AptaTransClassifier(
        apta_max_len=8,
        in_dim=8,
        n_heads=2,
        n_encoder_layers=1,
        conv_layers=[1, 1, 1],
        max_epochs=1,
        batch_size=16,
        random_state=0,
    )
    pipe = AptaTransPipeline(
        prot_words={"ACD": 2.0, "EFG": 2.0, "A": 0.0},
        apta_max_len=8,
        prot_max_len=8,
        estimator=clf,
    )
    return pipe.fit(X, y), protein


def test_aptatrans_evaluate_uses_single_candidate_path(
    fitted_aptatrans_pipeline, monkeypatch
):
    """AptamerEvalAptaTrans calls _predict_proba_single with one row."""
    pipe, protein = fitted_aptatrans_pipeline
    candidate = "AUGGCUAG"
    clf = pipe.pipeline_[-1]

    expected_loader = MoleculeLoader(
        data={pipe.aptamer_col: [candidate], pipe.protein_col: [protein]}
    )
    expected_proba = pipe.predict_proba(expected_loader)

    single_calls = []
    padded_calls = []
    orig_single = clf._predict_proba_single

    def spy_single(tokens):
        single_calls.append(tokens.shape[0])
        return orig_single(tokens)

    def fail_predict_proba(*args, **kwargs):
        padded_calls.append("called")
        raise AssertionError(
            "predict_proba should not be called for AptaTransClassifier"
        )

    model_batch_sizes = []

    def hook(_module, args):
        model_batch_sizes.append((args[0].shape[0], args[1].shape[0]))

    monkeypatch.setattr(clf, "_predict_proba_single", spy_single)
    monkeypatch.setattr(pipe, "predict_proba", fail_predict_proba)
    monkeypatch.setattr(clf, "predict_proba", fail_predict_proba)
    handle = clf.model_.register_forward_pre_hook(hook)
    try:
        score = AptamerEvalAptaTrans(target=protein, pipeline=pipe).evaluate(candidate)
    finally:
        handle.remove()

    assert single_calls == [1]
    assert padded_calls == []
    assert model_batch_sizes == [(1, 1)]
    assert isinstance(score, numpy.float64)
    numpy.testing.assert_allclose(score, expected_proba[0, 1], atol=1e-6, rtol=1e-6)

    dna_score = AptamerEvalAptaTrans(target=protein, pipeline=pipe).evaluate(
        candidate.replace("U", "T")
    )
    assert dna_score == score


def test_aptatrans_evaluate_falls_back_for_other_estimator(target, monkeypatch):
    """Non-AptaTransClassifier estimators still use pipeline.predict_proba()."""
    aptamer = "AGCUUAGCGUACAGCUUAAA"
    X = MoleculeLoader(data={"aptamer": [aptamer] * 4, "protein": [target] * 4})
    y = numpy.array([0, 1, 1, 1])
    pipe = AptaTransPipeline(
        prot_words={"ACD": 2.0, "EFG": 2.0, "A": 0.0},
        apta_max_len=8,
        prot_max_len=8,
        estimator=DummyClassifier(strategy="prior"),
    ).fit(X, y)

    calls = []
    orig_predict_proba = pipe.predict_proba

    def spy_predict_proba(*args, **kwargs):
        calls.append(True)
        return orig_predict_proba(*args, **kwargs)

    monkeypatch.setattr(pipe, "predict_proba", spy_predict_proba)
    score = AptamerEvalAptaTrans(target=target, pipeline=pipe).evaluate("AUGGC")

    assert calls == [True]
    assert isinstance(score, numpy.float64)
    assert score == numpy.float64(0.75)


def test_aptatrans_evaluate_raises_when_pipeline_not_fitted(
    fitted_aptatrans_pipeline, monkeypatch
):
    """evaluate checks _is_fitted even when pipeline_ is still attached."""
    pipe, protein = fitted_aptatrans_pipeline
    monkeypatch.setattr(pipe, "_is_fitted", False)
    with pytest.raises(NotFittedError):
        AptamerEvalAptaTrans(target=protein, pipeline=pipe).evaluate("AUGGCUAG")


def test_aptatrans_evaluate_respects_predict_proba_override(monkeypatch):
    """A subclass overriding predict_proba() is not bypassed by the fast path."""
    override_calls = []

    class CustomAptaTransPipeline(AptaTransPipeline):
        def predict_proba(self, X):
            override_calls.append(True)
            return numpy.array([[0.2, 0.8]])

    aptamer = "AGCUUAGCGUACAGCUUAAA"
    protein = "ACDEFGHIKACDEFGHIK"
    X = MoleculeLoader(data={"aptamer": [aptamer] * 8, "protein": [protein] * 8})
    y = numpy.array([0, 1] * 4)
    clf = AptaTransClassifier(
        apta_max_len=8,
        in_dim=8,
        n_heads=2,
        n_encoder_layers=1,
        conv_layers=[1, 1, 1],
        max_epochs=1,
        batch_size=16,
        random_state=0,
    )
    pipe = CustomAptaTransPipeline(
        prot_words={"ACD": 2.0, "EFG": 2.0, "A": 0.0},
        apta_max_len=8,
        prot_max_len=8,
        estimator=clf,
    ).fit(X, y)

    def fail_single(*args, **kwargs):
        raise AssertionError("_predict_proba_single should not bypass override")

    monkeypatch.setattr(pipe.pipeline_[-1], "_predict_proba_single", fail_single)
    score = AptamerEvalAptaTrans(target=protein, pipeline=pipe).evaluate("AUGGCUAG")

    assert override_calls == [True]
    assert isinstance(score, numpy.float64)
    assert score == numpy.float64(0.8)
