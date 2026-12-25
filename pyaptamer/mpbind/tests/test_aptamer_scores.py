"""Tests for AptamerScores."""

__author__ = ["RaffaelKrug"]

import pandas as pd
import pytest

from pyaptamer.data import MoleculeLoader
from pyaptamer.mpbind import AptamerScores, MotifScores
from pyaptamer.transformations.encode import MotifCounts
from pyaptamer.transformations.transform import SequenceCounts


def _motif_scores(motif_length=2, **kwargs):
    """MotifScores with the usual counters."""
    return MotifScores(
        motif_counter=MotifCounts(motif_length=motif_length),
        sequence_counter=SequenceCounts(),
        **kwargs,
    )


def _scorer(motif_length=2, **kwargs):
    """AptamerScores over MotifScores with the usual counters."""
    return AptamerScores(motif_scores=_motif_scores(motif_length, **kwargs))


def _reads():
    """Three rounds: GG disappears, AA and AC appear and take over."""
    return pd.DataFrame(
        {
            "seq": ["GGGG", "GGGG", "AAAC", "AAAC", "AAAC"],
            "round": [0, 1, 1, 2, 2],
        }
    )


def test_score_of_one_aptamer():
    """AAAC scores (AA + AA + AC) / sqrt(3) from the motif scores.

    ``MotifScores`` gives AA 8.42, AC 8.0 and GG -16.0 for these data.
    """
    scores = _scorer().fit_transform(_reads())

    assert scores.index.tolist() == ["AAAC"]
    assert scores.loc["AAAC", "score"] == pytest.approx(14.342317)


def test_every_motif_position_counts():
    """A motif at every position adds its score, not just once."""
    X = pd.DataFrame(
        {
            "seq": ["GGGG", "GGGG", "AAAA", "AAAC", "AAAA", "AAAC"],
            "round": [0, 2, 1, 1, 2, 2],
        }
    )
    scores = _scorer().fit_transform(X)
    motif_scores = _motif_scores().fit_transform(X)["z_combined"]

    # AAAA has AA three times, so sqrt(3) times the AA score.
    assert scores.index.tolist() == ["GGGG", "AAAA", "AAAC"]
    assert scores.loc["AAAA", "score"] == pytest.approx(3 * motif_scores["AA"] / 3**0.5)


def test_score_matches_the_motif_table():
    """The score is the sum of the z_combined of the aptamer's motifs."""
    X = _reads()
    motif_scores = _motif_scores().fit_transform(X)["z_combined"]

    scores = _scorer().fit_transform(X)
    expected = (motif_scores["AA"] + motif_scores["AA"] + motif_scores["AC"]) / 3**0.5

    assert scores.loc["AAAC", "score"] == pytest.approx(expected)


def test_only_distinct_aptamers_of_the_last_round():
    """Each sequence of the last round appears once, earlier rounds not at all."""
    scores = _scorer().fit_transform(_reads())

    assert len(scores) == 1
    assert "GGGG" not in scores.index


def test_last_round_can_be_chosen():
    """last_round of motif_scores picks the round whose aptamers are scored."""
    scores = _scorer(last_round=1).fit_transform(_reads())

    assert scores.index.tolist() == ["GGGG", "AAAC"]


def test_sequences_are_upper_cased():
    """Aptamers are upper-cased like the sequences the motifs are counted in."""
    X = _reads().assign(seq=lambda X: X["seq"].str.lower())

    scores = _scorer().fit_transform(X)

    assert scores.index.tolist() == ["AAAC"]


def test_aptamer_without_motifs_scores_zero():
    """A sequence shorter than motif_length has no motif and scores 0."""
    X = pd.DataFrame({"seq": ["AA", "AAA", "AA", "AAA"], "round": [0, 1, 2, 2]})

    scores = _scorer(motif_length=6).fit_transform(X)

    assert scores["score"].tolist() == [0.0, 0.0]


def test_output_shape():
    """One column score over an index named aptamer, without NaN."""
    scores = _scorer().fit_transform(_reads())

    assert scores.index.name == "aptamer"
    assert scores.columns.tolist() == ["score"]
    assert not scores.isna().any().any()


def test_molecule_loader_gives_the_same_scores_as_a_frame():
    """A MoleculeLoader with one row per read scores like the frame."""
    loader = MoleculeLoader(data=_reads(), tiling="samples")

    pd.testing.assert_frame_equal(
        _scorer().fit_transform(loader), _scorer().fit_transform(_reads())
    )


def test_fitted_motif_scores_are_kept():
    """motif_scores_ is the fitted MotifScores behind the scores."""
    scorer = _scorer()
    scores = scorer.fit_transform(_reads())

    assert scorer.scores_ is scores
    assert scorer.motif_scores_.scores_.index.tolist() == ["AA", "AC", "GG"]


def test_motif_scores_has_to_be_motif_scores():
    """The motif_scores parameter has to be a MotifScores."""
    with pytest.raises(TypeError, match="motif_scores must be a MotifScores"):
        AptamerScores(motif_scores=SequenceCounts()).fit_transform(_reads())


def test_motif_counter_needs_a_motif_length():
    """A motif counter without an int motif_length raises."""
    motif_scores = _motif_scores()
    motif_scores.motif_counter = SequenceCounts()

    with pytest.raises(TypeError, match="must have an int motif_length"):
        AptamerScores(motif_scores=motif_scores).fit_transform(_reads())
