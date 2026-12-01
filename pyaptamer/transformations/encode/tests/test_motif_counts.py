"""Tests for the MotifCounts transformer."""

__author__ = ["RaffaelKrug"]

import pandas as pd
import pytest

from pyaptamer.transformations.encode import MotifCounts
from pyaptamer.transformations.transform import SequenceCounts


def _frame(*seqs):
    return pd.DataFrame({"seq": list(seqs)})


def _counts(*seqs):
    return SequenceCounts().fit_transform(_frame(*seqs))


def test_overlapping_windows():
    """AAAA holds AA three times, but in one distinct sequence."""
    motifs = MotifCounts(motif_length=2).fit_transform(_counts("AAAA"))
    assert int(motifs.loc["AA", ("occurrences", "unique")]) == 3
    assert int(motifs.loc["AA", ("sequences", "unique")]) == 1


def test_unique_and_redundant_counts_from_n_reads():
    """n_reads drives the redundant counts; unique counts ignore duplicates."""
    motifs = MotifCounts(motif_length=2).fit_transform(
        _counts("ACGT", "ACGT", "ACGT", "AAAA")
    )
    assert motifs.index.tolist() == ["AA", "AC", "CG", "GT"]
    assert int(motifs.loc["AC", ("occurrences", "unique")]) == 1
    assert int(motifs.loc["AC", ("occurrences", "redundant")]) == 3
    assert int(motifs.loc["AC", ("sequences", "redundant")]) == 3


def test_short_sequence_has_no_motif():
    """A sequence without a full window adds nothing to the motif table."""
    motifs = MotifCounts(motif_length=3).fit_transform(_counts("AC", "A"))
    assert motifs.empty


def test_letters_are_not_normalized():
    """Lowercase letters form motifs of their own."""
    motifs = MotifCounts(motif_length=2).fit_transform(_counts("acgt"))
    assert motifs.index.tolist() == ["ac", "cg", "gt"]


def test_missing_n_reads_raises():
    """The transformer expects the output of SequenceCounts."""
    with pytest.raises(ValueError, match="n_reads"):
        MotifCounts(motif_length=2).fit_transform(_frame("ACGT"))


@pytest.mark.parametrize("motif_length", [0, -1])
def test_invalid_motif_length_raises(motif_length):
    """Lengths below 1 cannot form a non-empty motif."""
    with pytest.raises(ValueError, match="at least 1"):
        MotifCounts(motif_length=motif_length)
