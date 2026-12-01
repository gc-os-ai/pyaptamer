"""Tests for the SequenceCounts transformer."""

__author__ = ["RaffaelKrug"]

import pandas as pd

from pyaptamer.transformations.transform import SequenceCounts


def _frame(*seqs):
    return pd.DataFrame({"seq": list(seqs)})


def test_duplicates_count_together_and_keep_first_index():
    """Each distinct sequence stays at its first row with its number of reads."""
    X = pd.DataFrame({"seq": ["ACGT", "AAAA", "ACGT", "AAAA"]}, index=[10, 11, 12, 13])
    Xt = SequenceCounts().fit_transform(X)
    assert Xt.index.tolist() == [10, 11]
    assert Xt["seq"].tolist() == ["ACGT", "AAAA"]
    assert Xt["n_reads"].tolist() == [2, 2]


def test_case_matters():
    """ACGT and acgt are different sequences."""
    Xt = SequenceCounts().fit_transform(_frame("ACGT", "acgt"))
    assert Xt["seq"].tolist() == ["ACGT", "acgt"]
    assert Xt["n_reads"].tolist() == [1, 1]


def test_column_name_is_kept():
    """The sequence column keeps its name and n_reads is appended."""
    X = pd.DataFrame({"aptamer": ["ACGT", "ACGT"]})
    Xt = SequenceCounts().fit_transform(X)
    assert Xt.columns.tolist() == ["aptamer", "n_reads"]
