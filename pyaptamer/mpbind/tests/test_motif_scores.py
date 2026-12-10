"""Tests for MotifScores."""

__author__ = ["RaffaelKrug"]

import pandas as pd
import pytest

from pyaptamer.data import MoleculeLoader
from pyaptamer.mpbind import MotifScores, fisher_z, spearman_z
from pyaptamer.transformations.encode import MotifCounts
from pyaptamer.transformations.transform import SequenceCounts

_COLUMNS = [
    "z_fisher_occurrences",
    "z_fisher_sequences",
    "z_spearman_occurrences",
    "z_spearman_sequences",
    "z_combined",
]


def _scores(motif_counter=None, **kwargs):
    """MotifScores with the usual counters and motif_length 2."""
    if motif_counter is None:
        motif_counter = MotifCounts(motif_length=2)
    return MotifScores(
        motif_counter=motif_counter,
        sequence_counter=SequenceCounts(),
        **kwargs,
    )


def _reads():
    """Three rounds: GG disappears, AA and AC appear and take over."""
    return pd.DataFrame(
        {
            "seq": ["GGGG", "GGGG", "AAAC", "AAAC", "AAAC"],
            "round": [0, 1, 1, 2, 2],
        }
    )


def test_scores_match_hand_computed_values():
    """The four Z scores match Fisher and Spearman on hand-written tables.

    ``GGGG`` is the only sequence of round 0, ``AAAC`` the only distinct
    sequence of round 2, so the per-round totals are 3 motif occurrences and
    1 distinct sequence each. ``AAAC`` is read twice in rounds 1 and 2. The
    trends run over rounds 1 and 2, without the control round 0.
    """
    scores = _scores().fit_transform(_reads())

    expected = pd.DataFrame(
        {
            "z_fisher_occurrences": [
                fisher_z(2, 1, 0, 3),  # AA: 2 of 3 against 0 of 3
                fisher_z(1, 2, 0, 3),  # AC: 1 of 3 against 0 of 3
                fisher_z(0, 3, 3, 0),  # GG: 0 of 3 against 3 of 3
            ],
            "z_fisher_sequences": [
                fisher_z(1, 0, 0, 1),  # AA: 1 of 1 sequences against 0 of 1
                fisher_z(1, 0, 0, 1),  # AC
                fisher_z(0, 1, 1, 0),  # GG: 0 of 1 against 1 of 1
            ],
            "z_spearman_occurrences": [
                spearman_z([0, 1], [2 / 6, 2 / 3]),  # AA
                spearman_z([0, 1], [1 / 6, 1 / 3]),  # AC
                spearman_z([0, 1], [3 / 6, 0]),  # GG
            ],
            "z_spearman_sequences": [
                spearman_z([0, 1], [1 / 2, 1]),  # AA
                spearman_z([0, 1], [1 / 2, 1]),  # AC
                spearman_z([0, 1], [1 / 2, 0]),  # GG
            ],
        },
        index=pd.Index(["AA", "AC", "GG"], name="motif"),
    )
    expected["z_combined"] = expected.sum(axis=1) / 2.0

    pd.testing.assert_frame_equal(scores, expected[_COLUMNS])


def test_output_shape_and_order():
    """One sorted row per motif with the five score columns."""
    scores = _scores().fit_transform(_reads())

    assert scores.index.name == "motif"
    assert scores.index.tolist() == ["AA", "AC", "GG"]
    assert scores.columns.tolist() == _COLUMNS
    assert not scores.isna().any().any()


def test_z_combined_is_the_mean_scaled_by_two():
    """The combined score is the sum of the four scores divided by 2."""
    scores = _scores().fit_transform(_reads())
    four = scores[_COLUMNS[:-1]]

    pd.testing.assert_series_equal(
        scores["z_combined"], four.sum(axis=1) / 2.0, check_names=False
    )


def test_missing_motif_counts_as_zero():
    """A motif that is absent in a round contributes 0, not NaN."""
    scores = _scores().fit_transform(_reads())

    # AA is absent in round 0 and GG in round 2, both still have a row.
    assert "AA" in scores.index and "GG" in scores.index
    assert scores.loc["AA", "z_fisher_occurrences"] == fisher_z(2, 1, 0, 3)
    assert scores.loc["GG", "z_fisher_occurrences"] == fisher_z(0, 3, 3, 0)


def test_two_rounds_besides_the_control_are_needed():
    """The control round does not count for the trends, so two more are needed."""
    X = pd.DataFrame({"seq": ["GGGG", "AAAC", "AAAC", "AAAG"], "round": [0, 2, 2, 2]})

    with pytest.raises(ValueError, match="at least two rounds"):
        _scores().fit_transform(X)


def test_without_a_control_round_only_the_trends_are_combined():
    """Without round 0 the Fisher tests are skipped, as in original MPBind."""
    X = pd.DataFrame({"seq": ["AAAC", "GGGG", "AAAC", "AAAC"], "round": [1, 1, 2, 2]})

    scores = _scores().fit_transform(X)

    assert scores["z_fisher_occurrences"].isna().all()
    assert scores["z_fisher_sequences"].isna().all()
    assert scores.loc["AA", "z_spearman_occurrences"] == 8.0
    assert scores.loc["GG", "z_spearman_occurrences"] == -8.0
    assert scores.loc["AA", "z_combined"] == 8.0 * 2 / 2**0.5


def test_default_control_round_is_round_zero():
    """The default control is round 0, not the lowest round of the input."""
    without_zero = pd.DataFrame(
        {"seq": ["GGGG", "AAAC", "AAAC", "AAAG"], "round": [1, 2, 2, 3]}
    )
    with_zero = _reads()

    assert _scores().fit_transform(without_zero)["z_fisher_occurrences"].isna().all()
    assert not _scores().fit_transform(with_zero)["z_fisher_occurrences"].isna().any()


def test_trend_rounds_leave_out_the_control():
    """trend_rounds_ holds the rounds of the trends, without the control."""
    transformer = _scores()
    transformer.fit_transform(_reads())

    assert transformer.trend_rounds_ == [1, 2]
    assert transformer.control_round_ == 0


def test_redundant_reads_use_the_number_of_reads_as_totals():
    """With reads="redundant" the Fisher test counts reads, not sequences."""
    X = pd.DataFrame(
        {
            "seq": ["AAAC", "AAAC", "AAAC", "AAAG", "AAAG", "AAAG"],
            "round": [0, 0, 0, 1, 2, 2],
        }
    )
    unique = _scores().fit_transform(X)
    redundant = _scores(MotifCounts(motif_length=2, reads="redundant")).fit_transform(X)

    # AA is in the one distinct sequence of round 0 and of round 2 ...
    assert unique.loc["AA", "z_fisher_sequences"] == fisher_z(1, 0, 1, 0)
    # ... but in all 3 reads of round 0 and both reads of round 2.
    assert redundant.loc["AA", "z_fisher_sequences"] == fisher_z(2, 0, 3, 0)
    assert redundant.loc["AA", "z_fisher_occurrences"] == fisher_z(4, 2, 6, 3)


def test_control_and_last_round_can_be_chosen():
    """control_round and last_round pick the two rounds of the Fisher test."""
    scores = _scores(control_round=1, last_round=2).fit_transform(_reads())

    # AA has 2 occurrences in round 1 and 2 in round 2, out of 6 and 3.
    assert scores.loc["AA", "z_fisher_occurrences"] == fisher_z(2, 1, 2, 4)


def test_rounds_are_sorted_by_their_values():
    """The rounds are ordered by value, not by their first appearance."""
    X = pd.DataFrame(
        {
            "seq": ["AAAC", "GGGG", "AAAC", "AAAC", "GGGG"],
            "round": [2, 0, 1, 2, 1],
        }
    )
    shuffled = _scores().fit_transform(X)
    ordered = _scores().fit_transform(_reads())

    pd.testing.assert_frame_equal(shuffled, ordered)


def test_intermediate_tables_are_kept():
    """motif_counts_, sequence_counts_ and scores_ hold the joined results."""
    scores_transformer = _scores()
    scores = scores_transformer.fit_transform(_reads())

    assert scores_transformer.scores_ is scores
    assert scores_transformer.motif_counts_.index.names == ["round", "motif"]
    assert scores_transformer.sequence_counts_.index.names[0] == "round"


def test_molecule_loader_gives_the_same_scores_as_a_frame():
    """A MoleculeLoader with one row per read scores like the frame."""
    loader = MoleculeLoader(data=_reads(), tiling="samples")

    pd.testing.assert_frame_equal(
        _scores().fit_transform(loader), _scores().fit_transform(_reads())
    )


def test_missing_group_column_raises():
    """A group column that is not in X raises a ValueError."""
    X = _reads().rename(columns={"round": "cycle"})

    with pytest.raises(ValueError, match="'round' is not a column"):
        _scores().fit_transform(X)


def test_several_sequence_columns_raise():
    """A second column besides the group column raises a ValueError."""
    X = _reads().assign(other="AAAA")

    with pytest.raises(ValueError, match="one column of sequences"):
        _scores().fit_transform(X)


def test_group_col_must_be_a_column_name():
    """group_col has to be a str column name, not a position."""
    with pytest.raises(TypeError, match="group_col must be one column name"):
        _scores(group_col=0).fit_transform(_reads())


def test_missing_round_values_raise():
    """A missing round value raises instead of being sorted in."""
    X = _reads()
    X.loc[0, "round"] = None

    with pytest.raises(ValueError, match="must not have missing values"):
        _scores().fit_transform(X)


def test_one_round_raises():
    """A Fisher test needs a second round."""
    X = _reads().assign(round=0)

    with pytest.raises(ValueError, match="at least two rounds"):
        _scores().fit_transform(X)


def test_unknown_round_raises():
    """A round that is not in X raises a ValueError."""
    with pytest.raises(ValueError, match="is not a round of X"):
        _scores(control_round=99).fit_transform(_reads())


def test_control_round_after_last_round_raises():
    """The control round has to come before the last round."""
    with pytest.raises(ValueError, match="must come before"):
        _scores(control_round=2, last_round=2).fit_transform(_reads())


def test_motif_counter_must_be_a_transformer():
    """The counters have to be transformers."""
    with pytest.raises(TypeError, match="motif_counter must be a BaseTransform"):
        _scores(motif_counter=MotifCounts).fit_transform(_reads())


def test_unknown_reads_parameter_raises():
    """The reads parameter of the motif counter has to be known."""
    counter = MotifCounts(motif_length=2, reads="unique")
    counter.reads = "weighted"

    with pytest.raises(ValueError, match="reads parameter of motif_counter"):
        _scores(motif_counter=counter).fit_transform(_reads())
