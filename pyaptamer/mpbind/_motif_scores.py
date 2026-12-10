"""MPBind scores of motifs over the rounds of a SELEX experiment."""

__author__ = ["RaffaelKrug"]
__all__ = ["MotifScores"]

import pandas as pd
from sklearn.base import clone

from pyaptamer.mpbind._statistics import fisher_z, spearman_z
from pyaptamer.transformations.base import BaseTransform
from pyaptamer.transformations.compose import ApplyToGroups


def _sequence_column(X, group_col, owner):
    """Return the name of the one column of sequences in X.

    Parameters
    ----------
    X : pd.DataFrame
        Input with the sequences and ``group_col``.
    group_col : str
        The column that tells the rounds apart.
    owner : str
        Name of the caller, used in the error message.

    Raises
    ------
    ValueError
        If ``group_col`` is not a column of X, or if X has columns other than
        the group column and the one column of sequences.
    """
    if group_col not in X.columns:
        raise ValueError(
            f"group_col {group_col!r} is not a column of X. X has "
            f"columns {list(X.columns)}."
        )

    others = [col for col in X.columns if col != group_col]
    if len(others) != 1:
        raise ValueError(
            f"{owner} expects one column of sequences and "
            f"the column {group_col!r}, but X has the columns "
            f"{others} besides {group_col!r}. Select the columns "
            "before, for example X[['seq', 'round']]."
        )
    return others[0]


class MotifScores(BaseTransform):
    """Score every motif of a SELEX experiment from motif and read counts.

    MPBind scores a motif four times and combines the four scores into one.
    The two Fisher scores need a control round, the two trends do not:

    - ``z_fisher_occurrences``: is the motif more frequent in the last round
      than in the control round? A Fisher exact test on the motif occurrences.
    - ``z_fisher_sequences``: is the motif in more reads of the last round
      than of the control round? A Fisher exact test on the sequences with the
      motif.
    - ``z_spearman_occurrences``: does the share of the motif among all motif
      occurrences grow over the rounds? A one-sided Spearman trend.
    - ``z_spearman_sequences``: does the share of reads with the motif grow
      over the rounds? A one-sided Spearman trend.

    With a control round, ``z_combined`` is the sum of the four scores divided
    by 2. Without one, only the two trends are combined, as in the original
    MPBind without a control file: ``z_combined`` is their sum divided by
    ``sqrt(2)``, and the two Fisher columns are missing.

    Input is a table with one row per read: a column of sequences and a column
    that tells the rounds apart, for example the output of
    ``MoleculeLoader(data={"selex": [...], "round": [0, 0, 3]}, tiling="samples")``.
    Both counters are run on the same input, one round at a time through
    ``ApplyToGroups``:

    - ``motif_counter`` counts the motifs of every round.
    - ``sequence_counter`` counts the reads of every distinct sequence, which
      gives the number of reads and of distinct sequences per round. The
      Fisher test needs these totals as the "rest" of the table.

    Output is one row per motif, sorted by motif, with the motif as index. A
    motif that does not occur in a round counts as 0 in that round.

    Parameters
    ----------
    motif_counter : BaseTransform
        Counts the motifs of one round, for example
        ``MotifCounts(motif_length=6)``. Its ``reads`` parameter decides what
        the Fisher tests and the trends count: ``"unique"`` counts distinct
        sequences, ``"redundant"`` counts reads.
    sequence_counter : BaseTransform
        Counts the reads of each distinct sequence of one round, for example
        ``SequenceCounts()``. Must return the column ``n_reads``.
    group_col : str, default="round"
        The column that tells the rounds apart. The rounds are sorted by their
        values; round ``0`` is the control and the last round is the last round
        unless ``control_round`` and ``last_round`` say otherwise.
    control_round : optional
        The round the last round is compared to. Defaults to round ``0`` if the
        input has it; without round ``0`` there is no control round. Both
        rounds must be values of ``group_col``, and the control round must
        come before the last round.
    last_round : optional
        The round whose enrichment is scored. Defaults to the last round.

    Attributes
    ----------
    motif_counts_ : pd.DataFrame
        The motif counts of ``motif_counter`` per round, indexed by
        ``(round, motif)``.
    sequence_counts_ : pd.DataFrame
        The sequence counts of ``sequence_counter`` per round.
    scores_ : pd.DataFrame
        The table that ``transform`` returns.
    sequence_col_ : str
        The column of sequences in the input.
    rounds_ : list
        The rounds of the input, sorted.
    control_round_, last_round_ : object
        The two rounds the Fisher tests compare. ``control_round_`` is None
        without a control round.
    trend_rounds_ : list
        The rounds of the Spearman trends, the control round excepted.

    Notes
    -----
    The scores follow MPBind. A control round is optional: by default the
    Fisher tests compare the last round with round 0, and without a round 0
    there is no control round. Then only the two trends are computed, the
    Fisher columns are NaN, and ``z_combined`` is their sum divided by
    ``sqrt(2)``, as in the original MPBind without a control file. With a
    control round, ``z_combined`` is the sum of all four scores divided by 2.

    - The Fisher tests compare the last round with the control round. The
      "rest" cells of the 2x2 table are the occurrences or the reads of the
      round without the motif, so the totals of a round are part of the test.
      They come from ``sequence_counter`` (reads and distinct sequences) and
      from the motif counts (occurrences).
    - With ``reads="redundant"`` in ``motif_counter`` the Fisher tests count
      reads, with ``reads="unique"`` they count distinct sequences.
    - The Spearman trends run over every round except the control round; the
      control is no part of the selection series. At least two rounds besides
      the control are needed, so at least three rounds in total with a control
      round; fewer raise a ``ValueError``. Without a control round two rounds
      are enough, but then only the trends are scored.
    - A non-positive trend scores ``-8``, so only a rising share earns a
      positive score, as in the Java version of MPBind.
    - With exactly two rounds a trend is exact: a rising share scores ``8``,
      anything else ``-8``.
    - A motif that does not occur in a round counts as 0 in that round.
    - The scores are capped at ``-8`` and ``8``; see ``fisher_z`` and
      ``spearman_z``.
    - The original MPBind only skips the Fisher test when no control round is
      given. Here the same happens when the input has no round 0 and no
      ``control_round`` is passed.

    Examples
    --------
    Three rounds in which ``AA`` takes over and ``GG`` disappears:

    >>> import pandas as pd
    >>> from pyaptamer.mpbind import MotifScores
    >>> from pyaptamer.transformations.encode import MotifCounts
    >>> from pyaptamer.transformations.transform import SequenceCounts
    >>> X = pd.DataFrame(
    ...     {
    ...         "seq": ["GGGG", "GGGG", "AAAC", "AAAC", "AAAC"],
    ...         "round": [0, 1, 1, 2, 2],
    ...     }
    ... )
    >>> scores = MotifScores(
    ...     motif_counter=MotifCounts(motif_length=2),
    ...     sequence_counter=SequenceCounts(),
    ... ).fit_transform(X)
    >>> print(scores.round(2).T.to_string())  # doctest: +NORMALIZE_WHITESPACE
    motif                     AA   AC    GG
    z_fisher_occurrences    0.84  0.0  -8.0
    z_fisher_sequences      0.00  0.0  -8.0
    z_spearman_occurrences  8.00  8.0  -8.0
    z_spearman_sequences    8.00  8.0  -8.0
    z_combined              8.42  8.0 -16.0
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
        "capability:multivariate": True,
        "capability:grouping": True,
        "property:replaces_index": True,
        "property:fit_is_empty": True,
    }

    def __init__(
        self,
        motif_counter,
        sequence_counter,
        group_col="round",
        control_round=None,
        last_round=None,
    ):
        self.motif_counter = motif_counter
        self.sequence_counter = sequence_counter
        self.group_col = group_col
        self.control_round = control_round
        self.last_round = last_round
        super().__init__()

    def _validate_params(self):
        """Check the constructor arguments, raising ValueError if unusable."""
        for name, counter in (
            ("motif_counter", self.motif_counter),
            ("sequence_counter", self.sequence_counter),
        ):
            if not isinstance(counter, BaseTransform):
                raise TypeError(
                    f"{name} must be a BaseTransform, got {type(counter).__name__}."
                )

        reads = getattr(self.motif_counter, "reads", "unique")
        if reads not in {"unique", "redundant"}:
            raise ValueError(
                "The reads parameter of motif_counter must be 'unique' or "
                f"'redundant', got {reads!r}."
            )

        if not isinstance(self.group_col, str):
            raise TypeError(
                f"group_col must be one column name as a str, got {self.group_col!r}."
            )

    def _sequence_column(self, X):
        """Return the name of the one column of sequences in X.

        Raises
        ------
        ValueError
            If ``group_col`` is not a column of X, or if X has columns other
            than the group column and the one column of sequences.
        """
        return _sequence_column(X, self.group_col, type(self).__name__)

    def _rounds(self, X):
        """Return the rounds of X in order.

        Raises
        ------
        ValueError
            If the round column has missing values or values that cannot be
            sorted, or if X has fewer than two rounds.
        """
        values = X[self.group_col]
        if values.isna().any():
            raise ValueError(
                f"The column {self.group_col!r} must not have missing values."
            )
        try:
            rounds = sorted(values.unique())
        except TypeError as exc:
            raise ValueError(
                f"The values of {self.group_col!r} must be sortable, got "
                f"{values.unique().tolist()}."
            ) from exc

        if len(rounds) < 2:
            raise ValueError(
                f"{type(self).__name__} needs at least two rounds, but "
                f"{self.group_col!r} has only {rounds}. A Fisher test compares "
                "the last round with a control round."
            )
        return rounds

    def _round_bounds(self, rounds):
        """Return the control round, the last round and the trend rounds.

        The control round defaults to round ``0`` if the input has it and to
        no control round otherwise. The trends run over every round but the
        control.
        """
        control = 0 if self.control_round is None else self.control_round
        if control not in rounds:
            if self.control_round is None:
                control = None
            else:
                raise ValueError(
                    f"control_round={control!r} is not a round of X. "
                    f"The rounds are {rounds}."
                )

        last = rounds[-1] if self.last_round is None else self.last_round
        if last not in rounds:
            raise ValueError(
                f"last_round={last!r} is not a round of X. The rounds are {rounds}."
            )
        if control is not None and rounds.index(control) >= rounds.index(last):
            raise ValueError(
                f"control_round={control!r} must come before last_round={last!r}."
            )

        trend_rounds = [value for value in rounds if value != control]
        if len(trend_rounds) < 2:
            raise ValueError(
                "A Spearman trend needs at least two rounds besides the control "
                f"round, but {self.group_col!r} has only {rounds}. Pass a "
                "control_round that leaves two rounds for the trend."
            )
        return control, last, trend_rounds

    @staticmethod
    def _per_round(counts, column, rounds):
        """Return the values of ``column`` per round as a table, motifs by round.

        Rounds without the motif are filled with 0.
        """
        table = counts[column].unstack(level=0)
        return table.reindex(columns=rounds, fill_value=0).fillna(0)

    @staticmethod
    def _fisher(counts, totals, control, last):
        """Score every row of ``counts`` with a Fisher test, last vs control."""
        last_values = counts[last].astype(int).tolist()
        control_values = counts[control].astype(int).tolist()
        total_last = int(totals[last])
        total_control = int(totals[control])

        return [
            fisher_z(a, total_last - a, c, total_control - c)
            for a, c in zip(last_values, control_values, strict=True)
        ]

    @staticmethod
    def _spearman(counts, totals, rounds):
        """Score every row of ``counts`` with a Spearman trend over the rounds."""
        positions = list(range(len(rounds)))
        frequencies = counts.div(totals.where(totals > 0), axis=1).fillna(0.0)
        return [
            spearman_z(positions, values) for values in frequencies[rounds].to_numpy()
        ]

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Score the motifs of every round in X.

        Parameters
        ----------
        X : pd.DataFrame
            One column of sequences and the column ``group_col``.

        Returns
        -------
        pd.DataFrame
            One row per motif, indexed by ``motif`` and sorted, with the four
            Z scores and their combination.
        """
        self._validate_params()
        sequence_col = self._sequence_column(X)
        rounds = self._rounds(X)
        control, last, trend_rounds = self._round_bounds(rounds)

        reads = X[[sequence_col, self.group_col]]
        motif_counts = ApplyToGroups(
            clone(self.motif_counter), group_col=self.group_col
        ).fit_transform(reads)
        sequence_counts = ApplyToGroups(
            clone(self.sequence_counter), group_col=self.group_col
        ).fit_transform(reads)

        occurrences = self._per_round(motif_counts, "n_occurrences", rounds)
        sequences = self._per_round(motif_counts, "n_sequences", rounds)

        total_occurrences = (
            motif_counts["n_occurrences"]
            .groupby(level=0)
            .sum()
            .reindex(rounds, fill_value=0)
        )
        total_reads = (
            sequence_counts["n_reads"]
            .groupby(level=0)
            .sum()
            .reindex(rounds, fill_value=0)
        )
        total_sequences = (
            sequence_counts.groupby(level=0).size().reindex(rounds, fill_value=0)
        )
        if getattr(self.motif_counter, "reads", "unique") == "redundant":
            total_sequences = total_reads

        scores = pd.DataFrame(index=occurrences.index)
        if control is None:
            scores["z_fisher_occurrences"] = float("nan")
            scores["z_fisher_sequences"] = float("nan")
        else:
            scores["z_fisher_occurrences"] = self._fisher(
                occurrences, total_occurrences, control, last
            )
            scores["z_fisher_sequences"] = self._fisher(
                sequences, total_sequences, control, last
            )
        scores["z_spearman_occurrences"] = self._spearman(
            occurrences, total_occurrences, trend_rounds
        )
        scores["z_spearman_sequences"] = self._spearman(
            sequences, total_sequences, trend_rounds
        )

        trends = scores[["z_spearman_occurrences", "z_spearman_sequences"]].sum(axis=1)
        if control is None:
            scores["z_combined"] = trends / 2.0**0.5
        else:
            scores["z_combined"] = (
                scores[
                    [
                        "z_fisher_occurrences",
                        "z_fisher_sequences",
                        "z_spearman_occurrences",
                        "z_spearman_sequences",
                    ]
                ].sum(axis=1)
                / 2.0
            )

        self.sequence_col_ = sequence_col
        self.rounds_ = rounds
        self.control_round_ = control
        self.last_round_ = last
        self.trend_rounds_ = trend_rounds
        self.motif_counts_ = motif_counts
        self.sequence_counts_ = sequence_counts
        self.scores_ = scores
        return scores

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared transformer tests."""
        from pyaptamer.transformations.encode import MotifCounts
        from pyaptamer.transformations.transform import SequenceCounts

        return [
            {
                "motif_counter": MotifCounts(motif_length=2),
                "sequence_counter": SequenceCounts(),
            },
            {
                "motif_counter": MotifCounts(motif_length=2, reads="redundant"),
                "sequence_counter": SequenceCounts(),
                "control_round": 0,
                "last_round": 3,
            },
        ]
