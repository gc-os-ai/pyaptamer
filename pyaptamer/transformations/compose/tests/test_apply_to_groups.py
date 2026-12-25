"""Tests for ApplyToGroups."""

__author__ = ["RaffaelKrug"]

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from pyaptamer.transformations.base import BaseTransform
from pyaptamer.transformations.compose import ApplyToGroups
from pyaptamer.transformations.transform import DNAToRNA, PrimerTrimmer, SequenceCounts


class _RowCounter(BaseTransform):
    """Transformer with fitted state, to check that each group is fitted alone."""

    _tags = {"property:fit_is_empty": False}

    def _fit(self, X, y=None):
        self.n_rows_ = len(X)
        return self

    def _transform(self, X):
        return pd.DataFrame({"n_rows": [self.n_rows_] * len(X)}, index=X.index)


def _reads():
    return pd.DataFrame(
        {
            "seq": ["ACGT", "ACGT", "AAAA", "GGGG", "AAAA"],
            "round": [0, 0, 3, 3, 6],
        },
        index=["a", "b", "c", "d", "e"],
    )


def test_groups_are_counted_separately():
    """Each round is counted on its own, not over the whole table."""
    Xt = ApplyToGroups(SequenceCounts(), group_col="round").fit_transform(_reads())
    assert Xt.index.tolist() == [(0, "a"), (3, "c"), (3, "d"), (6, "e")]
    assert Xt["seq"].tolist() == ["ACGT", "AAAA", "GGGG", "AAAA"]
    assert Xt["n_reads"].tolist() == [2, 1, 1, 1]


def test_group_col_is_the_outer_index_level():
    """The group values name the outer index level, the input labels stay inner."""
    Xt = ApplyToGroups(SequenceCounts(), group_col="round").fit_transform(_reads())
    assert Xt.index.names == ["round", None]
    assert set(Xt.index.get_level_values("round")) == {0, 3, 6}


def test_each_group_is_fitted_on_its_own_rows():
    """Every group gets its own clone, fitted only on the rows of that group."""
    X = pd.DataFrame({"seq": ["ACGT", "ACGT", "ACGT", "GGGG"], "round": [0, 0, 0, 6]})
    Xt = ApplyToGroups(_RowCounter(), group_col="round").fit_transform(X)
    assert Xt.loc[0, "n_rows"].tolist() == [3, 3, 3]
    assert Xt.loc[6, "n_rows"].tolist() == [1]


def test_inner_transformer_is_cloned():
    """fit works on clones; the transformer passed in stays unfitted."""
    inner = SequenceCounts()
    wrapper = ApplyToGroups(inner, group_col="round").fit(_reads())
    assert inner.is_fitted is False
    assert all(t.is_fitted for t in wrapper.transformers_.values())


def test_steps_of_one_round_are_chained():
    """An inner pipeline runs index-preserving steps round by round."""
    X = pd.DataFrame(
        {"seq": ["AAACGTATTT", "AAACGTATTT", "AAACGTAATT"], "round": [0, 5, 5]}
    )
    steps = Pipeline(
        [
            (
                "trim",
                PrimerTrimmer(start_primer="AAA", end_primer="TTT", variable_length=4),
            ),
            ("rna", DNAToRNA()),
        ]
    )
    Xt = ApplyToGroups(steps, group_col="round").fit_transform(X)
    assert Xt["seq"].tolist() == ["CGUA", "CGUA"]
    assert Xt.index.tolist() == [(0, 0), (5, 1)]


def test_unseen_group_raises():
    """A group that did not occur in fit cannot be transformed."""
    fitted = ApplyToGroups(SequenceCounts(), group_col="round").fit(_reads())
    X = pd.DataFrame({"seq": ["ACGT"], "round": [99]})
    with pytest.raises(ValueError, match="99"):
        fitted.transform(X)


def test_missing_group_col_raises():
    """A group column that X does not have is an error."""
    with pytest.raises(ValueError, match="not a column"):
        ApplyToGroups(SequenceCounts(), group_col="cycle").fit(_reads())


def test_group_col_must_be_one_name():
    """group_col must be a single column name, not a list."""
    with pytest.raises(TypeError, match="one column name"):
        ApplyToGroups(SequenceCounts(), group_col=["round"]).fit(_reads())


def test_more_than_one_other_column_raises():
    """The inner transformer gets one column; a wider table points to ApplyToCols."""
    X = _reads().assign(gc=0.5)
    with pytest.raises(ValueError, match="ApplyToCols"):
        ApplyToGroups(SequenceCounts(), group_col="round").fit_transform(X)


def test_empty_input_keeps_the_output_columns():
    """An input without rows returns an empty table with the same columns."""
    wrapper = ApplyToGroups(SequenceCounts(), group_col="round").fit(_reads())
    empty = _reads().iloc[:0]
    Xt = wrapper.transform(empty)
    assert Xt.empty
    assert Xt.columns.tolist() == ["seq", "n_reads"]
    assert Xt.index.names == ["round", None]
