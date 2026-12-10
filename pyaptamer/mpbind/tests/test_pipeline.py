"""Tests for MpBindPipeline."""

__author__ = ["RaffaelKrug"]

import pandas as pd
import pytest
from skbase._exceptions import NotFittedError

from pyaptamer.data import MoleculeLoader
from pyaptamer.mpbind import AptamerScores, MotifScores, MpBindPipeline
from pyaptamer.transformations.encode import MotifCounts
from pyaptamer.transformations.transform import SequenceCounts


def _reads():
    """Three rounds: GG disappears, AA and AC appear and take over."""
    return pd.DataFrame(
        {
            "seq": ["GGGG", "GGGG", "AAAC", "AAAC", "AAAC"],
            "round": [0, 1, 1, 2, 2],
        }
    )


def _scorer(motif_length=2, **kwargs):
    """The AptamerScores the pipeline builds for the same parameters."""
    return AptamerScores(
        motif_scores=MotifScores(
            motif_counter=MotifCounts(motif_length=motif_length, **kwargs),
            sequence_counter=SequenceCounts(),
        )
    )


def test_scores_match_the_steps_of_the_pipeline():
    """The pipeline gives the scores of AptamerScores with the same counters."""
    pipeline = MpBindPipeline(motif_length=2)

    pd.testing.assert_frame_equal(
        pipeline.fit_transform(_reads()), _scorer().fit_transform(_reads())
    )


def test_transform_before_fit_raises():
    """transform and scores_ need a fitted pipeline."""
    with pytest.raises(NotFittedError):
        MpBindPipeline(motif_length=2).transform(_reads())

    with pytest.raises(NotFittedError):
        _ = MpBindPipeline(motif_length=2).scores_


def test_fit_transform_is_fit_then_transform():
    """fit_transform returns what fit followed by transform returns."""
    pipeline = MpBindPipeline(motif_length=2)

    pd.testing.assert_frame_equal(
        pipeline.fit_transform(_reads()), pipeline.transform(_reads())
    )


def test_scores_attribute_holds_the_last_result():
    """scores_ is the table transform returned."""
    pipeline = MpBindPipeline(motif_length=2)
    scores = pipeline.fit_transform(_reads())

    assert pipeline.scores_ is scores
    assert pipeline.scores_.index.tolist() == ["AAAC"]


def test_default_motif_length_is_six():
    """The default motif_length is 6, so short reads have no motif and score 0."""
    scores = MpBindPipeline().fit_transform(
        pd.DataFrame({"seq": ["AA", "AAA", "AA", "AAA"], "round": [0, 1, 2, 2]})
    )

    assert scores["score"].tolist() == [0.0, 0.0]


def test_motif_length_is_forwarded():
    """A different motif_length changes the motifs and the scores."""
    short = MpBindPipeline(motif_length=2).fit_transform(_reads())
    long = MpBindPipeline(motif_length=3).fit_transform(_reads())

    assert short.loc["AAAC", "score"] != long.loc["AAAC", "score"]


def test_reads_is_forwarded():
    """reads="redundant" counts every read, reads="unique" every sequence once."""
    unique = MpBindPipeline(motif_length=2, reads="unique").fit_transform(_reads())
    redundant = MpBindPipeline(motif_length=2, reads="redundant").fit_transform(
        _reads()
    )

    assert unique.loc["AAAC", "score"] != redundant.loc["AAAC", "score"]
    assert redundant.equals(_scorer(reads="redundant").fit_transform(_reads()))


def test_last_round_is_forwarded():
    """last_round picks the round whose aptamers are scored."""
    scores = MpBindPipeline(motif_length=2, last_round=1).fit_transform(_reads())

    assert scores.index.tolist() == ["GGGG", "AAAC"]


def test_group_col_is_forwarded():
    """group_col picks the column of the rounds."""
    X = _reads().rename(columns={"round": "cycle"})

    scores = MpBindPipeline(motif_length=2, group_col="cycle").fit_transform(X)

    assert scores.index.tolist() == ["AAAC"]


def test_molecule_loader_gives_the_same_scores():
    """A MoleculeLoader with one row per read scores like the frame."""
    loader = MoleculeLoader(data=_reads(), tiling="samples")

    pd.testing.assert_frame_equal(
        MpBindPipeline(motif_length=2).fit_transform(loader),
        MpBindPipeline(motif_length=2).fit_transform(_reads()),
    )


def test_parameters_are_gettable_and_settable():
    """The pipeline has the usual get_params and set_params of a base estimator."""
    pipeline = MpBindPipeline()

    assert pipeline.get_params()["motif_length"] == 6
    pipeline.set_params(motif_length=2, reads="redundant")
    assert pipeline.motif_length == 2
    assert pipeline.reads == "redundant"


def test_test_params_fit():
    """Every parameter set of get_test_params builds a usable pipeline."""
    for params in MpBindPipeline.get_test_params():
        scores = MpBindPipeline(**params).fit_transform(_reads())

        assert not scores.isna().any().any()
