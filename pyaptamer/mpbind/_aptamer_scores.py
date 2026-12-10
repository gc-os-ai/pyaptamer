"""MPBind scores of aptamers from the scores of their motifs."""

__author__ = ["RaffaelKrug"]
__all__ = ["AptamerScores"]

from math import sqrt

import pandas as pd
from sklearn.base import clone

from pyaptamer.mpbind._motif_scores import MotifScores
from pyaptamer.transformations.base import BaseTransform


class AptamerScores(BaseTransform):
    """Score each aptamer of the last round from the scores of its motifs.

    MPBind scores an aptamer by its motifs: every motif of the aptamer
    contributes the ``z_combined`` of ``MotifScores``, and the aptamer score is
    the sum divided by the square root of the number of motifs:

    ``score = sum(z_combined of the motifs) / sqrt(number of motifs)``

    This is the combination the original MPBind uses for aptamers. The motifs
    are counted at every position, so ``AAAA`` with ``motif_length=2``
    contributes ``AA`` three times. An aptamer without motifs, for example one
    shorter than ``motif_length``, scores 0.

    Input is the same table as for ``MotifScores``: one row per read, with a
    column of sequences and a column that tells the rounds apart. The motif
    scores are computed on the same input, one round at a time, through
    ``MotifScores``. The aptamers are the distinct sequences of the last round,
    upper-cased like the motif counts.

    Output has one row per distinct aptamer sequence, in the order of its first
    read, indexed by ``aptamer`` and with the column ``score``.

    Parameters
    ----------
    motif_scores : MotifScores
        The transformer that scores the motifs, for example
        ``MotifScores(MotifCounts(motif_length=6), SequenceCounts())``. Its
        ``last_round`` selects the round whose sequences are scored; the
        default is the last round.

    Attributes
    ----------
    motif_scores_ : MotifScores
        The fitted clone of ``motif_scores``, with its tables and rounds.
    scores_ : pd.DataFrame
        The table that ``transform`` returns.

    Examples
    --------
    >>> import pandas as pd
    >>> from pyaptamer.mpbind import AptamerScores, MotifScores
    >>> from pyaptamer.transformations.encode import MotifCounts
    >>> from pyaptamer.transformations.transform import SequenceCounts
    >>> X = pd.DataFrame(
    ...     {
    ...         "seq": ["GGGG", "GGGG", "AAAC", "AAAC", "AAAC"],
    ...         "round": [0, 1, 1, 2, 2],
    ...     }
    ... )
    >>> scorer = AptamerScores(
    ...     motif_scores=MotifScores(
    ...         motif_counter=MotifCounts(motif_length=2),
    ...         sequence_counter=SequenceCounts(),
    ...     )
    ... )
    >>> scorer.fit_transform(X).round(2)  # doctest: +NORMALIZE_WHITESPACE
         score
    aptamer
    AAAC   14.34

    The motif scores behind it are ``AA`` 8.42, ``AC`` 8.0 and ``GG`` -16.0,
    so ``AAAC`` scores ``(8.42 + 8.42 + 8.0) / sqrt(3) = 14.34``.
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
        "capability:multivariate": True,
        "capability:grouping": True,
        "property:replaces_index": True,
        "property:fit_is_empty": True,
    }

    def __init__(self, motif_scores):
        self.motif_scores = motif_scores
        super().__init__()

    def _validate_params(self):
        """Check the constructor arguments, raising ValueError if unusable."""
        if not isinstance(self.motif_scores, MotifScores):
            raise TypeError(
                "motif_scores must be a MotifScores, got "
                f"{type(self.motif_scores).__name__}."
            )

        motif_length = getattr(self.motif_scores.motif_counter, "motif_length", None)
        if not isinstance(motif_length, int):
            raise TypeError(
                "The motif_counter of motif_scores must have an int "
                "motif_length, got "
                f"{type(self.motif_scores.motif_counter).__name__}."
            )

    @staticmethod
    def _score(sequence, motif_length, motif_scores):
        """Score one aptamer from the motifs at every position of its sequence."""
        n_motifs = len(sequence) - motif_length + 1
        if n_motifs < 1:
            return 0.0
        total = sum(
            motif_scores[sequence[start : start + motif_length]]
            for start in range(n_motifs)
        )
        return total / sqrt(n_motifs)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Score the distinct aptamers of the last round of X.

        Parameters
        ----------
        X : pd.DataFrame
            One column of sequences and the column ``group_col`` of
            ``motif_scores``.

        Returns
        -------
        pd.DataFrame
            One row per distinct aptamer, indexed by ``aptamer``, with the
            column ``score``.
        """
        self._validate_params()

        motif_scores_transformer = clone(self.motif_scores)
        motif_scores_table = motif_scores_transformer.fit_transform(X)
        motif_scores = motif_scores_table["z_combined"].to_dict()
        motif_length = self.motif_scores.motif_counter.motif_length

        last_round = motif_scores_transformer.last_round_
        is_last_round = X[motif_scores_transformer.group_col] == last_round
        reads = X.loc[is_last_round, motif_scores_transformer.sequence_col_]
        aptamers = reads.dropna().str.upper().drop_duplicates()

        scores = pd.DataFrame(
            {
                "score": [
                    self._score(sequence, motif_length, motif_scores)
                    for sequence in aptamers
                ]
            },
            index=pd.Index(aptamers, name="aptamer"),
        )

        self.motif_scores_ = motif_scores_transformer
        self.scores_ = scores
        return scores

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared transformer tests."""
        from pyaptamer.transformations.encode import MotifCounts
        from pyaptamer.transformations.transform import SequenceCounts

        return [
            {
                "motif_scores": MotifScores(
                    motif_counter=MotifCounts(motif_length=2),
                    sequence_counter=SequenceCounts(),
                )
            }
        ]
