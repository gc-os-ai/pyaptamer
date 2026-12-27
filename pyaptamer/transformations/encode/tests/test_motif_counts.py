"""Tests for the MotifCounts transformer."""

__author__ = ["RaffaelKrug"]

import numpy as np
import pandas as pd
import pytest

from pyaptamer.data import MoleculeLoader
from pyaptamer.transformations.encode import MotifCounts


def _frame(*seqs):
    return pd.DataFrame({"seq": list(seqs)})


def test_unique_counts_each_distinct_sequence_once():
    """reads="unique": 3 reads of ACGT are counted as 1 sequence."""
    X = _frame("ACGT", "ACGT", "ACGT", "AAAA")
    motifs = MotifCounts(motif_length=2, reads="unique").fit_transform(X)
    assert motifs.index.tolist() == ["AA", "AC", "CG", "GT"]
    assert motifs["n_occurrences"].tolist() == [3, 1, 1, 1]
    assert motifs["n_sequences"].tolist() == [1, 1, 1, 1]


def test_redundant_counts_every_read():
    """reads="redundant": 3 reads of ACGT are counted 3 times."""
    X = _frame("ACGT", "ACGT", "ACGT", "AAAA")
    motifs = MotifCounts(motif_length=2, reads="redundant").fit_transform(X)
    assert motifs.index.tolist() == ["AA", "AC", "CG", "GT"]
    assert motifs["n_occurrences"].tolist() == [3, 3, 3, 3]
    assert motifs["n_sequences"].tolist() == [1, 3, 3, 3]


def test_sequences_of_different_length():
    """AC and GTTT give AC, GT and TT; no motif is read past the end of AC."""
    motifs = MotifCounts(motif_length=2).fit_transform(_frame("AC", "GTTT"))
    assert motifs.index.tolist() == ["AC", "GT", "TT"]
    assert motifs["n_occurrences"].tolist() == [1, 1, 2]


def test_short_sequence_has_no_motif():
    """Sequences shorter than motif_length give an empty motif table."""
    motifs = MotifCounts(motif_length=3).fit_transform(_frame("AC", "A"))
    assert motifs.empty


def test_lowercase_gives_uppercase_motifs():
    """acgt gives the motifs AC, CG and GT."""
    motifs = MotifCounts(motif_length=2).fit_transform(_frame("acgt"))
    assert motifs.index.tolist() == ["AC", "CG", "GT"]


def test_chunk_size_does_not_change_counts():
    """chunk_size=1: AC in ACGT and AC in AC are added to 2 occurrences."""
    X = _frame("ACGT", "AC")
    motifs = MotifCounts(motif_length=2, chunk_size=1).fit_transform(X)
    assert motifs.index.tolist() == ["AC", "CG", "GT"]
    assert motifs["n_occurrences"].tolist() == [2, 1, 1]
    assert motifs["n_sequences"].tolist() == [2, 1, 1]


@pytest.mark.parametrize("motif_length", [0, -1])
def test_invalid_motif_length_raises(motif_length):
    """A motif_length below 1 raises ValueError."""
    with pytest.raises(ValueError, match="motif_length"):
        MotifCounts(motif_length=motif_length).fit_transform(_frame("ACGT"))


@pytest.mark.parametrize("motif_length", [27, np.int64(27)])
def test_motif_length_too_large_for_the_letters_raises(motif_length):
    """motif_length=27 with the 4 letters ACGT raises ValueError."""
    X = _frame("ACGT" * 10)
    with pytest.raises(ValueError, match="motif_length"):
        MotifCounts(motif_length=motif_length).fit_transform(X)


def test_invalid_chunk_size_raises():
    """A chunk_size below 1 raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size"):
        MotifCounts(motif_length=2, chunk_size=0).fit_transform(_frame("ACGT"))


def test_invalid_reads_raises():
    """A reads value other than unique or redundant raises ValueError."""
    with pytest.raises(ValueError, match="reads"):
        MotifCounts(motif_length=2, reads="both").fit_transform(_frame("ACGT"))


def test_several_reads_per_cell_raises():
    """A loader with the default tiling raises TypeError naming tiling="samples"."""
    X = MoleculeLoader(data={"sequence": ["pyaptamer/datasets/data/sample.fastq"]})
    with pytest.raises(TypeError, match='tiling="samples"'):
        MotifCounts(motif_length=2).fit_transform(X)
