"""Tests for the SequenceCounts transformer."""

__author__ = ["RaffaelKrug"]

import pandas as pd
import pytest

from pyaptamer.data import MoleculeLoader
from pyaptamer.transformations.transform import SequenceCounts


def test_duplicates_count_together_and_keep_first_index():
    """Each distinct sequence is in its first row with its number of reads."""
    X = pd.DataFrame({"seq": ["ACGT", "AAAA", "ACGT", "AAAA"]}, index=[10, 11, 12, 13])
    Xt = SequenceCounts().fit_transform(X)
    assert Xt.index.tolist() == [10, 11]
    assert Xt["seq"].tolist() == ["ACGT", "AAAA"]
    assert Xt["n_reads"].tolist() == [2, 2]


def test_case_is_ignored():
    """ACGT and acgt are one sequence, returned in upper case."""
    X = pd.DataFrame({"seq": ["ACGT", "acgt"]})
    Xt = SequenceCounts().fit_transform(X)
    assert Xt["seq"].tolist() == ["ACGT"]
    assert Xt["n_reads"].tolist() == [2]


def test_column_name_is_kept():
    """The sequence column keeps its name and n_reads is the second column."""
    X = pd.DataFrame({"aptamer": ["ACGT", "ACGT"]})
    Xt = SequenceCounts().fit_transform(X)
    assert Xt.columns.tolist() == ["aptamer", "n_reads"]


def test_input_column_named_n_reads_raises():
    """An input column named n_reads raises ValueError."""
    X = pd.DataFrame({"n_reads": ["ACGT", "ACGT"]})
    with pytest.raises(ValueError, match="n_reads"):
        SequenceCounts().fit_transform(X)


def test_several_reads_per_cell_raises():
    """A loader with the default tiling raises TypeError naming tiling="samples"."""
    X = MoleculeLoader(data={"sequence": ["pyaptamer/datasets/data/sample.fastq"]})
    with pytest.raises(TypeError, match='tiling="samples"'):
        SequenceCounts().fit_transform(X)
