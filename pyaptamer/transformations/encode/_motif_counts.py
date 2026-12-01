"""Counts of motifs (k-mers of fixed length) in SELEX sequences."""

__author__ = ["RaffaelKrug"]
__all__ = ["MotifCounts"]


from collections import Counter

from pandas import DataFrame

from pyaptamer.transformations.base import BaseTransform


class MotifCounts(BaseTransform):
    """Count motifs of a fixed length in counted SELEX sequences.

    A motif is a substring of length ``motif_length``. Each sequence is read
    with a window that moves one letter at a time, so windows overlap: ``AAAA``
    holds the motif ``AA`` three times.

    The input is the output of ``SequenceCounts``: one column of distinct
    sequences and a column ``n_reads`` with the number of reads that carry
    each sequence. ``transform`` returns one table with one row per motif that
    occurs in the data, sorted by motif. Its columns have two levels.

    The first level says what is counted:

    - ``occurrences``: how often the motif occurs in total.
    - ``sequences``: in how many sequences it occurs, each sequence counted
      at most once.

    The second level says how duplicate reads are treated:

    - ``unique``: every distinct sequence counts once.
    - ``redundant``: every read counts, so a sequence that occurs ``n`` times
      counts ``n`` times.

    Parameters
    ----------
    motif_length : int
        Length of the motifs, for example 6. Must be at least 1.

    Notes
    -----
    The input must have one row per distinct sequence and an ``n_reads``
    column. Use ``SequenceCounts`` first to create it.

    The sequences themselves are not validated. Every window is counted as it
    is, so letters other than ``ACGT``, lowercase letters or a window with an
    ``N`` create motifs of their own. Missing values are not supported.

    A sequence shorter than ``motif_length`` has no windows and adds nothing
    to the table. Only motifs that occur in the data have a row.

    Examples
    --------
    >>> import pandas as pd
    >>> from pyaptamer.transformations.encode import MotifCounts
    >>> from pyaptamer.transformations.transform import SequenceCounts
    >>> X = pd.DataFrame({"seq": ["ACGT", "ACGT", "ACGT", "AAAA"]})
    >>> counts = SequenceCounts().fit_transform(X)
    >>> motifs = MotifCounts(motif_length=2).fit_transform(counts)
    >>> motifs.index.tolist()
    ['AA', 'AC', 'CG', 'GT']
    >>> int(motifs.loc["AC", ("occurrences", "redundant")])
    3
    >>> int(motifs.loc["AC", ("occurrences", "unique")])
    1
    >>> int(motifs.loc["AA", ("occurrences", "unique")])
    3
    >>> int(motifs.loc["AA", ("sequences", "redundant")])
    1
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
        "capability:aggregation": True,
        "capability:multivariate": True,
        "property:fit_is_empty": True,
    }

    def __init__(self, motif_length: int):
        if motif_length < 1:
            raise ValueError("motif_length must be at least 1")
        self.motif_length = motif_length
        super().__init__()

    def _transform(self, X: DataFrame) -> DataFrame:
        """Count the motifs of every distinct sequence in X.

        Parameters
        ----------
        X : pd.DataFrame
            Output of ``SequenceCounts``: one row per distinct sequence in the
            first column and an ``n_reads`` column with the number of reads.

        Returns
        -------
        pd.DataFrame
            One row per motif, indexed by ``motif`` and sorted. The columns
            have two levels: (``occurrences`` or ``sequences``, ``unique`` or
            ``redundant``).
        """
        if "n_reads" not in X.columns:
            raise ValueError(
                "X must have an 'n_reads' column, for example from SequenceCounts."
            )

        sequences = X.iloc[:, 0]
        n_reads = X["n_reads"]

        occurrences_per_motif_redundant = Counter()
        sequences_per_motif_redundant = Counter()
        occurrences_per_motif_unique = Counter()
        sequences_per_motif_unique = Counter()

        for sequence, reads in zip(sequences, n_reads, strict=True):
            counted_motifs = self._count_motifs(sequence)

            occurrences_per_motif_redundant.update(
                {motif: count * reads for motif, count in counted_motifs.items()}
            )
            sequences_per_motif_redundant.update(dict.fromkeys(counted_motifs, reads))

            occurrences_per_motif_unique.update(counted_motifs)
            sequences_per_motif_unique.update(counted_motifs.keys())

        return (
            DataFrame(
                {
                    ("occurrences", "unique"): occurrences_per_motif_unique,
                    ("sequences", "unique"): sequences_per_motif_unique,
                    ("occurrences", "redundant"): occurrences_per_motif_redundant,
                    ("sequences", "redundant"): sequences_per_motif_redundant,
                }
            )
            .sort_index()
            .rename_axis("motif")
        )

    def _count_motifs(self, sequence: str) -> Counter:
        """Count the overlapping windows of length ``motif_length`` in a sequence.

        Parameters
        ----------
        sequence : str
            The sequence to scan.

        Returns
        -------
        collections.Counter
            Number of occurrences of each motif in the sequence. Empty if the
            sequence is shorter than ``motif_length``.
        """
        counts = Counter()

        for i in range(len(sequence) - self.motif_length + 1):
            window = sequence[i : i + self.motif_length]
            counts[window] += 1

        return counts

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared transformer tests."""
        return [{"motif_length": 2}, {"motif_length": 3}]
