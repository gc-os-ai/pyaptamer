"""Apply a transformer separately to every group of rows."""

__author__ = ["RaffaelKrug"]
__all__ = ["ApplyToGroups"]

import pandas as pd
from sklearn.base import clone

from pyaptamer.transformations.base import BaseTransform


class ApplyToGroups(BaseTransform):
    """Run a transformer on each group of rows and keep the group in the output.

    SELEX data holds several rounds in one table, told apart by a column such
    as ``round``. This wrapper splits the table by that column, runs the
    transformer on each group on its own, and joins the results again. The
    transformer therefore sees one round at a time, although the input has all
    rounds.

    The transformer is fitted once per group: each group gets its own clone,
    fitted only on the rows of that group, so nothing carries over between
    groups. That matters for transformers that learn from the data, and it
    changes nothing for transformers that do not.

    ``group_col`` stays in the input but not in the output. The group value
    becomes the outermost level of the output index, so a row of the output
    says which group it came from, for example ``("R3", "ACGT")`` when the
    inner transformer kept the input index labels, or ``("R3", "ACG")`` when
    it returns a table indexed by a new key.

    Because the transformer sees one column and works on parts of the table,
    the output does not line up row by row with the input. This wrapper is for
    aggregating transformers such as ``SequenceCounts`` or ``MotifCounts``.

    Parameters
    ----------
    transformer : BaseTransform
        The transformer to run on each group. Every group works on its own
        clone, so the object you pass in is not changed.
    group_col : str
        The column whose values define the groups, for example ``"round"``.
        The column must not be the only column besides the sequence column.

    Notes
    -----
    ``y`` is not passed on to the inner transformer; aggregating transformers
    do not use it.

    Examples
    --------
    Two rounds of reads, counted per round:

    >>> import pandas as pd
    >>> from pyaptamer.transformations.compose import ApplyToGroups
    >>> from pyaptamer.transformations.transform import SequenceCounts
    >>> X = pd.DataFrame(
    ...     {"seq": ["ACGT", "ACGT", "AAAA", "AAAA"], "round": [0, 0, 3, 3]}
    ... )
    >>> Xt = ApplyToGroups(SequenceCounts(), group_col="round").fit_transform(X)
    >>> Xt.index.tolist()
    [(0, 0), (3, 2)]
    >>> Xt["n_reads"].tolist()
    [2, 2]

    Motif counts come out with one level per round. ``MotifCounts`` counts
    duplicate reads itself with ``reads="redundant"``, so it is the only step
    that works on one round:

    >>> from pyaptamer.transformations.encode import MotifCounts
    >>> counter = MotifCounts(motif_length=2, reads="redundant")
    >>> Xt = ApplyToGroups(counter, group_col="round").fit_transform(X)
    >>> list(Xt.index.names)
    ['round', 'motif']
    >>> int(Xt.loc[(3, "AA"), "n_occurrences"])
    6
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
        "capability:multivariate": True,
        "capability:grouping": True,
        "property:replaces_index": True,
        "property:fit_is_empty": False,
    }

    def __init__(self, transformer, group_col):
        self.transformer = transformer
        self.group_col = group_col
        super().__init__()

    def _check_group_col(self, X):
        """Return the name of the one column the inner transformer works on.

        Raises
        ------
        TypeError
            If ``group_col`` is not a single column name.
        ValueError
            If ``group_col`` is not a column of X, or if X has columns other
            than the group column and the one column to transform.
        """
        if not isinstance(self.group_col, str):
            raise TypeError(
                f"group_col must be one column name as a str, got {self.group_col!r}."
            )
        if self.group_col not in X.columns:
            raise ValueError(
                f"{self.group_col!r} is not a column of X. X has columns "
                f"{list(X.columns)}."
            )

        others = [col for col in X.columns if col != self.group_col]
        if len(others) != 1:
            raise ValueError(
                f"{type(self).__name__} passes one column to "
                f"{type(self.transformer).__name__}, but X has the columns "
                f"{others} besides {self.group_col!r}. Select the column with "
                "pyaptamer.transformations.compose.ApplyToCols first."
            )
        return others[0]

    def _fit(self, X, y=None):
        column = self._check_group_col(X)

        self.transformers_ = {}
        self.groups_ = []
        for group, X_group in X.groupby(self.group_col, sort=False, dropna=False):
            transformer = clone(self.transformer)
            transformer.fit(X_group[[column]])
            self.transformers_[group] = transformer
            self.groups_.append(group)

        return self

    def _transform(self, X):
        column = self._check_group_col(X)

        parts = []
        for group, X_group in X.groupby(self.group_col, sort=False, dropna=False):
            if group not in self.transformers_:
                raise ValueError(
                    f"{type(self).__name__} was not fitted on the group "
                    f"{group!r} of {self.group_col!r}. Fitted groups: "
                    f"{self.groups_}."
                )
            Xt = self.transformers_[group].transform(X_group[[column]])
            index = pd.MultiIndex.from_arrays(
                [[group] * len(Xt), Xt.index],
                names=[self.group_col, Xt.index.name],
            )
            parts.append(Xt.set_axis(index, axis=0))

        if not parts:
            return self._transform_empty(X, column)

        return pd.concat(parts, axis=0)

    def _transform_empty(self, X, column):
        """Transform an input without rows, keeping the columns of the output."""
        transformers = list(self.transformers_.values())
        if not transformers:
            raise ValueError(
                f"{type(self).__name__} was fitted without rows, so the "
                "columns of the output are unknown."
            )
        Xt = transformers[0].transform(X[[column]])
        index = pd.MultiIndex.from_arrays(
            [[], []], names=[self.group_col, Xt.index.name]
        )
        return Xt.set_axis(index, axis=0)

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared transformer tests."""
        from pyaptamer.transformations.transform import SequenceCounts

        return [{"transformer": SequenceCounts(), "group_col": "round"}]
