"""Number of reads per distinct sequence."""

__author__ = ["RaffaelKrug"]
__all__ = ["SequenceCounts"]

from pandas import DataFrame
from pandas.api.types import infer_dtype

from pyaptamer.transformations.base import BaseTransform


class SequenceCounts(BaseTransform):
    """Count the reads of each distinct sequence.

    Each distinct sequence is kept once, in the row of its first read. The
    new column ``n_reads`` is the number of reads with that sequence.
    Sequences are upper-cased first, so ``ACGT`` and ``acgt`` are the same
    sequence.

    Input is a one-column DataFrame or ``MoleculeLoader`` of strings. The
    output has the input column and ``n_reads``, and the index of the rows
    that are kept.

    Examples
    --------
    >>> import pandas as pd
    >>> from pyaptamer.transformations.transform import SequenceCounts
    >>> X = pd.DataFrame({"seq": ["ACGT", "ACGT", "ACGT", "AAAA"]})
    >>> SequenceCounts().fit_transform(X)
        seq  n_reads
    0  ACGT        3
    3  AAAA        1

    The input can also be a ``MoleculeLoader``:

    >>> from pyaptamer.data import MoleculeLoader
    >>> X = MoleculeLoader(data={"aptamer": ["ACGT", "ACGT", "ACGT", "AAAA"]})
    >>> SequenceCounts().fit_transform(X)
      aptamer  n_reads
    0    ACGT        3
    3    AAAA        1
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
        "property:fit_is_empty": True,
        "capability:multivariate": False,
    }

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
        kind = infer_dtype(X.iloc[:, 0], skipna=True)
        if kind not in ("string", "empty"):
            raise TypeError(
                f"{type(self).__name__} expects one str sequence per row, but "
                f"column {X.columns[0]!r} is {kind!r}. If it holds several "
                "sequences per cell, the MoleculeLoader was built with the "
                'default tiling="bag" - use tiling="samples" so each sequence '
                "is one row."
            )

    def _transform(self, X: DataFrame) -> DataFrame:
        """Count the reads of every distinct sequence in the single column of X.

        Parameters
        ----------
        X : pd.DataFrame
            One column of strings.

        Returns
        -------
        pd.DataFrame
            The column of X in upper case and the column ``n_reads``, one row
            per distinct sequence, indexed by the first row of each sequence.
        """
        column = X.columns[0]
        if column == "n_reads":
            raise ValueError(
                "The input column is named 'n_reads', which is the name of the "
                "count column in the output. Rename the input column, for example "
                "X.rename(columns={'n_reads': 'sequence'})."
            )
        self._check_sequences(X)

        sequences = X[column].str.upper()
        n_reads = sequences.map(sequences.value_counts())
        Xt = DataFrame({column: sequences, "n_reads": n_reads})
        return Xt.drop_duplicates(subset=column)

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared transformer tests."""
        return [{}]
