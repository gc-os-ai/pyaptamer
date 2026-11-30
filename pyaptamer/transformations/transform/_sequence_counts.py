"""Number of reads per distinct sequence."""

__author__ = ["RaffaelKrug"]
__all__ = ["SequenceCounts"]

from pandas import DataFrame

from pyaptamer.transformations.base import BaseTransform


class SequenceCounts(BaseTransform):
    """Count how often each distinct sequence occurs.

    SELEX data contains many reads with the same sequence. This transformer
    keeps each distinct sequence once and adds the column ``n_reads`` with the
    number of reads that carry it.

    The input is one column of sequences. The output has the same column and
    the column ``n_reads``. Each distinct sequence appears once, in the row
    where it occurs first, and that row keeps its index label. The output rows
    are therefore a subset of the input rows, in the original order.

    Notes
    -----
    Sequences are compared as they are: ``ACGT`` and ``acgt`` are different
    sequences. Missing values are not supported.

    Examples
    --------
    >>> import pandas as pd
    >>> from pyaptamer.transformations.transform import SequenceCounts
    >>> X = pd.DataFrame({"seq": ["ACGT", "ACGT", "ACGT", "AAAA"]})
    >>> Xt = SequenceCounts().fit_transform(X)
    >>> Xt["seq"].tolist()
    ['ACGT', 'AAAA']
    >>> Xt["n_reads"].tolist()
    [3, 1]
    >>> Xt.index.tolist()
    [0, 3]
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
        "property:fit_is_empty": True,
        "capability:multivariate": False,
    }

    def _transform(self, X: DataFrame) -> DataFrame:
        """Keep each distinct sequence once and add its number of reads.

        Parameters
        ----------
        X : pd.DataFrame
            One column of strings.

        Returns
        -------
        pd.DataFrame
            The first row of each distinct sequence, with the column
            ``n_reads``. The index labels of the input rows are kept.
        """
        sequences = X.iloc[:, 0]
        n_reads = sequences.map(sequences.value_counts())
        return X.assign(n_reads=n_reads).drop_duplicates(subset=X.columns[0])

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared transformer tests."""
        return [{}]
