"""Counts of motifs in SELEX sequences."""

__author__ = ["RaffaelKrug"]
__all__ = ["MotifCounts"]

import numpy as np
import pandas as pd

from pyaptamer.transformations.base import BaseTransform


class MotifCounts(BaseTransform):
    """Count the motifs in a column of sequences.

    A motif is a substring of exactly ``motif_length`` letters. Motifs are
    counted at every position of a sequence, so they overlap: ``AAAA`` has
    the motif ``AA`` 3 times. Sequences are upper-cased first.

    Input is a one-column DataFrame or ``MoleculeLoader`` of strings. The
    output has one row per motif in the data, sorted by motif, with the motif
    as index and two columns:

    - ``n_occurrences``: the number of times the motif occurs.
    - ``n_sequences``: the number of sequences with the motif at least once.

    A sequence shorter than ``motif_length`` has no motifs. The letters are
    not checked against an alphabet, so a motif with ``N`` has a row.

    Parameters
    ----------
    motif_length : int
        Number of letters in a motif, for example 6. At least 1. The largest
        value depends on the number of distinct letters in the data: 26 for
        4 letters, 14 for 20 letters.
    reads : {"unique", "redundant"}, default="unique"
        How reads with the same sequence are counted.

        - "unique" : each distinct sequence is counted once.
        - "redundant" : each read is counted. A sequence with 5 reads is
          counted 5 times.
    chunk_size : int, default=50000
        Number of distinct sequences that are counted at a time. The result
        does not depend on it. At least 1.

    Examples
    --------
    >>> import pandas as pd
    >>> from pyaptamer.transformations.encode import MotifCounts
    >>> X = pd.DataFrame({"seq": ["ACGT", "ACGT", "ACGT", "AAAA"]})
    >>> MotifCounts(motif_length=2).fit_transform(X)  # doctest: +NORMALIZE_WHITESPACE
           n_occurrences  n_sequences
    motif
    AA                 3            1
    AC                 1            1
    CG                 1            1
    GT                 1            1

    With ``reads="redundant"`` the 3 reads of ``ACGT`` are all counted:

    >>> counter = MotifCounts(motif_length=2, reads="redundant")
    >>> counter.fit_transform(X)  # doctest: +NORMALIZE_WHITESPACE
           n_occurrences  n_sequences
    motif
    AA                 3            1
    AC                 3            3
    CG                 3            3
    GT                 3            3

    Reads from a FASTQ file come in through a ``MoleculeLoader``. These
    motifs of 6 letters are in all 10 reads of the bundled sample file:

    >>> from pyaptamer.datasets import load_sample_fastq
    >>> motifs = MotifCounts(motif_length=6).fit_transform(load_sample_fastq())
    >>> motifs[motifs["n_sequences"] == 10].head(3)  # doctest: +NORMALIZE_WHITESPACE
            n_occurrences  n_sequences
    motif
    AATACG             10           10
    ACGACT             10           10
    ACTATA             10           10
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
        "property:fit_is_empty": True,
        "property:replaces_index": True,
        "capability:multivariate": False,
    }

    def __init__(
        self, motif_length: int, reads: str = "unique", chunk_size: int = 50_000
    ):
        self.motif_length = motif_length
        self.reads = reads
        self.chunk_size = chunk_size
        super().__init__()

    def _validate_params(self):
        """Check the constructor arguments, raising ValueError if unusable."""
        if self.motif_length < 1:
            raise ValueError(
                f"motif_length must be at least 1, got {self.motif_length}."
            )

        valid_reads = {"unique", "redundant"}
        if self.reads not in valid_reads:
            raise ValueError(
                f"reads must be one of {sorted(valid_reads)}, got {self.reads!r}."
            )

        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {self.chunk_size}.")

    def _check_sequences(self, X):
        """Check that the first column of X holds one str sequence per row.

        Missing cells are ignored here.

        Parameters
        ----------
        X : pd.DataFrame
            Input data. Only the first column is read.

        Raises
        ------
        TypeError
            If the first column of X does not hold str sequences.
        """
        kind = pd.api.types.infer_dtype(X.iloc[:, 0], skipna=True)
        if kind not in ("string", "empty"):
            raise TypeError(
                f"{type(self).__name__} expects one str sequence per row, but "
                f"column {X.columns[0]!r} is {kind!r}. If it holds several "
                "sequences per cell, the MoleculeLoader was built with the "
                'default tiling="bag" - use tiling="samples" so each sequence '
                "is one row."
            )

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Count the motifs of every sequence in the single column of X.

        Parameters
        ----------
        X : pd.DataFrame
            One column of strings.

        Returns
        -------
        pd.DataFrame
            One row per motif, indexed by ``motif`` and sorted, with the
            columns ``n_occurrences`` and ``n_sequences``.
        """
        self._validate_params()
        self._check_sequences(X)

        sequences = X.iloc[:, 0].str.upper()
        if self.reads == "unique":
            sequences = sequences.drop_duplicates()
        n_reads = sequences.value_counts(sort=False)

        alphabet = np.array(["", *sorted(set("".join(n_reads.index)))])
        if len(alphabet) ** int(self.motif_length) > 2**62:
            raise ValueError(
                f"motif_length={self.motif_length} is too large for sequences "
                f"with {len(alphabet) - 1} distinct letters. Use a smaller "
                "motif_length."
            )

        chunks = [
            self._count_chunk(n_reads.iloc[start : start + self.chunk_size], alphabet)
            for start in range(0, max(len(n_reads), 1), self.chunk_size)
        ]
        counts = pd.concat(chunks).groupby(level="motif").sum()
        counts.index = self._to_strings(counts.index.to_numpy(), alphabet)
        return counts

    def _count_chunk(self, n_reads, alphabet):
        """Count the motifs of some sequences, with motifs given as numbers.

        ``n_reads`` has the sequences as index and their weights as values.
        ``alphabet`` has an empty string first and then every letter. A motif
        number is the motif written with the position of each letter in
        ``alphabet`` as its digit.
        """
        k = self.motif_length
        lengths = n_reads.index.str.len().to_numpy()
        longest = lengths.max(initial=0)
        n_windows = longest - k + 1
        if n_windows < 1:
            return pd.DataFrame(
                {"n_occurrences": [], "n_sequences": []},
                index=pd.Index([], name="motif", dtype="int64"),
                dtype="int64",
            )

        letters = n_reads.index.to_numpy(dtype=f"U{longest}")
        letters = letters.view("U1").reshape(len(n_reads), longest)
        digits = np.searchsorted(alphabet.view(np.uint32), letters.view(np.uint32))

        place_values = len(alphabet) ** np.arange(k - 1, -1, -1)
        windows = np.lib.stride_tricks.sliding_window_view(digits, k, axis=1)
        ends_inside = np.arange(n_windows) + k <= lengths[:, None]
        numbers = np.where(ends_inside, windows @ place_values, -1)
        numbers.sort(axis=1)
        is_motif = numbers >= 0
        is_first = is_motif.copy()
        is_first[:, 1:] &= numbers[:, 1:] != numbers[:, :-1]

        weights = np.broadcast_to(n_reads.to_numpy()[:, None], numbers.shape)
        n_occurrences = pd.Series(weights[is_motif]).groupby(numbers[is_motif]).sum()
        n_sequences = pd.Series(weights[is_first]).groupby(numbers[is_first]).sum()
        counts = pd.DataFrame(
            {"n_occurrences": n_occurrences, "n_sequences": n_sequences}
        )
        return counts.rename_axis("motif")

    def _to_strings(self, numbers, alphabet):
        """Return the motifs of motif numbers as an index of strings."""
        k = self.motif_length
        place_values = len(alphabet) ** np.arange(k - 1, -1, -1)
        letters = np.empty((len(numbers), k), dtype="U1")
        for position, place_value in enumerate(place_values):
            letters[:, position] = alphabet[numbers // place_value % len(alphabet)]
        motifs = letters.view(f"U{k}").ravel()
        return pd.Index(motifs, name="motif", dtype=str)

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared transformer tests."""
        return [{"motif_length": 2}, {"motif_length": 3, "reads": "redundant"}]
