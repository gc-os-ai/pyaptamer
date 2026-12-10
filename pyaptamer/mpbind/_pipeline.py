"""MPBind pipeline for the standard case: SELEX reads to aptamer scores."""

__author__ = ["RaffaelKrug"]
__all__ = ["MpBindPipeline"]

from skbase.base import BaseEstimator

from pyaptamer.mpbind._aptamer_scores import AptamerScores
from pyaptamer.mpbind._motif_scores import MotifScores
from pyaptamer.transformations.encode import MotifCounts
from pyaptamer.transformations.transform import SequenceCounts


class MpBindPipeline(BaseEstimator):
    """Score the aptamers of a SELEX run with MPBind, after Jiang et al.

    This is the default way to run MPBind: hand it the reads of all rounds and
    get one score per aptamer of the last round. It wraps ``AptamerScores``,
    which runs ``MotifScores`` on the same reads, so the steps are

    1. count the motifs of every round (``MotifCounts``),
    2. count the reads and distinct sequences of every round (``SequenceCounts``),
    3. score every motif with a Fisher test on the last round against the
       control round and a Spearman trend over the rounds (``MotifScores``),
    4. score every aptamer of the last round from the scores of its motifs
       (``AptamerScores``).

    Every step is a transformer of its own and can be used without this
    pipeline, for example to look at the motif scores or to change a single
    step. The pipeline only builds them with the usual parameters.

    Input is one row per read with a column of sequences and a column that
    tells the rounds apart, as a DataFrame or a ``MoleculeLoader`` built with
    ``tiling="samples"``. A ``MoleculeLoader`` from a FASTQ file holds the
    reads already; trim the primers with ``PrimerTrimmer`` before, if the reads
    still carry them.

    Output has one row per distinct aptamer of the last round, indexed by
    ``aptamer``, with the column ``score``. The scores are sorted by aptamer,
    not by score; sort them to rank the aptamers.

    Parameters
    ----------
    motif_length : int, default=6
        Number of letters in a motif, for example 6 as in the original MPBind.
    reads : {"unique", "redundant"}, default="unique"
        How reads with the same sequence are counted.

        - "unique" : each distinct sequence is counted once.
        - "redundant" : each read is counted, so a sequence with 5 reads
          counts 5 times.
    group_col : str, default="round"
        The column that tells the rounds apart. The rounds are sorted by their
        values; round ``0`` is the control and the last round is the last round
        unless ``control_round`` and ``last_round`` say otherwise.
    control_round : optional
        The round the last round is compared to. Defaults to round ``0`` if the
        input has it; without round ``0`` there is no control round. With a
        control round the input needs at least three rounds, the control plus
        two rounds for the trend; without one, two rounds are enough.
    last_round : optional
        The round whose aptamers are scored. Defaults to the last round.

    Attributes
    ----------
    pipeline_ : AptamerScores
        The fitted scorer behind the results.
    scores_ : pd.DataFrame
        The table that ``transform`` returns.

    References
    ----------
    .. [1] Jiang P, Meyer S, Hou Z, Propson NE, Soh HT, Thomson JA, Stewart R.
       MPBind: a meta-motif based statistical framework and pipeline to predict
       binding potential of SELEX-derived aptamers. Bioinformatics.
       2014;30(18):2665-2667.

    Examples
    --------
    >>> import pandas as pd
    >>> from pyaptamer.mpbind import MpBindPipeline
    >>> X = pd.DataFrame(
    ...     {
    ...         "seq": ["GGGG", "GGGG", "AAAC", "AAAC", "AAAC"],
    ...         "round": [0, 1, 1, 2, 2],
    ...     }
    ... )
    >>> scores = MpBindPipeline(motif_length=2).fit_transform(X)
    >>> scores.round(2)  # doctest: +NORMALIZE_WHITESPACE
                 score
    aptamer
    AAAC     14.34
    """

    _tags = {
        "authors": ["RaffaelKrug"],
        "maintainers": ["RaffaelKrug"],
    }

    def __init__(
        self,
        motif_length=6,
        reads="unique",
        group_col="round",
        control_round=None,
        last_round=None,
    ):
        self.motif_length = motif_length
        self.reads = reads
        self.group_col = group_col
        self.control_round = control_round
        self.last_round = last_round
        super().__init__()

    def _build_pipeline(self):
        """Return the unfitted scorer built from the parameters.

        Returns
        -------
        AptamerScores
            The scorer over a ``MotifScores`` with the usual counters.
        """
        motif_scores = MotifScores(
            motif_counter=MotifCounts(motif_length=self.motif_length, reads=self.reads),
            sequence_counter=SequenceCounts(),
            group_col=self.group_col,
            control_round=self.control_round,
            last_round=self.last_round,
        )
        return AptamerScores(motif_scores=motif_scores)

    def fit(self, X, y=None):
        """Build and fit the scorer. MPBind learns nothing, so this is cheap.

        Parameters
        ----------
        X : MoleculeLoader or pd.DataFrame
            One row per read with the columns ``group_col`` and the sequences.
        y : ignored
            Not used, MPBind is unsupervised.

        Returns
        -------
        self : MpBindPipeline
            The fitted pipeline.
        """
        self.pipeline_ = self._build_pipeline()
        self.pipeline_.fit(X)
        self._is_fitted = True
        return self

    def transform(self, X):
        """Score the aptamers of the last round of X.

        Parameters
        ----------
        X : MoleculeLoader or pd.DataFrame
            One row per read with the columns ``group_col`` and the sequences.

        Returns
        -------
        pd.DataFrame
            One row per distinct aptamer, indexed by ``aptamer``, with the
            column ``score``.
        """
        self.check_is_fitted(method_name="transform")
        return self.pipeline_.transform(X)

    def fit_transform(self, X, y=None):
        """Fit the pipeline and score the aptamers of the last round of X.

        Parameters
        ----------
        X : MoleculeLoader or pd.DataFrame
            One row per read with the columns ``group_col`` and the sequences.
        y : ignored
            Not used, MPBind is unsupervised.

        Returns
        -------
        pd.DataFrame
            One row per distinct aptamer, indexed by ``aptamer``, with the
            column ``score``.
        """
        return self.fit(X).transform(X)

    @property
    def scores_(self):
        """The table that ``transform`` returned last, for reading results."""
        self.check_is_fitted(method_name="scores_")
        return self.pipeline_.scores_

    @classmethod
    def get_test_params(cls):
        """Return parameter sets for the shared tests."""
        return [{"motif_length": 2}, {"motif_length": 3, "reads": "redundant"}]
