"""
AptaTrans' complete pipeline for for aptamer-protein interaction prediction and
candidate aptamers recommendation.
"""

__author__ = ["nennomp"]
__all__ = ["AptaTransPipeline"]

import warnings

import torch
from torch import Tensor

from pyaptamer import logger
from pyaptamer.aptatrans import AptaTrans
from pyaptamer.experiments import AptamerEvalAptaTrans
from pyaptamer.mcts import MCTS
from pyaptamer.utils import (
    generate_nplets,
)
from pyaptamer.utils._base import filter_words


class AptaTransPipeline:
    """AptaTrans pipeline for aptamer affinity prediction, by Shin et al.

    Algorithm as originally described in Shin et al [1]_.

    Reimplemented based on the publication and the original codebase.

    Original implementation: https://github.com/PNUMLB/AptaTrans.

    The AptaTrans pipeline combines leverages AptaTrans' deep neural network for
    aptamer-protein interaction prediction and, by combining it with Apta-MCTS [2]_,
    recommends candidate aptamers for a given target protein.

    Parameters
    ----------
    device : torch.device
        The device on which to run the model.
    model : AptaTrans
        An instance of the AptaTrans() class.
    prot_words : dict[str, float]
        A dictionary mapping protein n-mer protein subsequences to a unique integer ID.
        Used to encode protein sequences into their numerical representions. The
        subsequences and their frequency should come from the same dataset used for
        pretraining the protein encoder.
    depth : int, optional, default=20
        The depth of the tree in the Monte Carlo Tree Search (MCTS) algorithm. Also
        defines the length of the generated aptamer candidates. Must be equal or
        greater than 3 since preprocessing uses triplet encoding (3-mers), which
        requires sequences of at least 3 nucleotides to extract overlapping triplets.
    n_iterations : int, optional, default=1000
        The number of iterations for the MCTS algorithm.

    Attributes
    ----------
    apta_words, prot_words : dict[str, int]
        A dictionary mapping aptamer 3-mer subsequences to unique indices, and protein
        words to their frequency. In particular, `prot_words` now contains only protein
        words with above-average frequency, mapped to unique integer IDs

    References
    ----------
    .. [1] Shin, Incheol, et al. "AptaTrans: a deep neural network for predicting
    aptamer-protein interaction using pretrained encoders." BMC bioinformatics 24.1
    (2023): 447.
    .. [2] Lee, Gwangho, et al. "Predicting aptamer sequences that interact with target
    proteins using an aptamer-protein interaction classifier and a Monte Carlo tree
    search approach." PloS one 16.6 (2021): e0253760.

    Examples
    --------
    >>> import torch
    >>> from pyaptamer.aptatrans import (
    ...     AptaTrans,
    ...     AptaTransPipeline,
    ...     EncoderPredictorConfig,
    ... )
    >>> device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    >>> apta_embedding = EncoderPredictorConfig(128, 16, max_len=100)
    >>> prot_embedding = EncoderPredictorConfig(128, 16, max_len=100)
    >>> prot_words = {"DHR": 0.5, "AIQ": 0.5, "AAG": 0.2}
    >>> target = "DHRNENIAIQ"
    >>> model = AptaTrans(apta_embedding, prot_embedding)
    >>> pipeline = AptaTransPipeline(device, model, prot_words, depth=5, n_iterations=5)
    >>> aptamer = "ACGUA"
    >>> imap = pipeline.get_interaction_map(aptamer, target)
    >>> candidates = pipeline.recommend(target, n_candidates=1, verbose=False)
    """

    def __init__(
        self,
        device: torch.device,
        model: AptaTrans,
        prot_words: dict[str, float],
        depth: int = 20,
        n_iterations: int = 1000,
    ) -> None:
        """
        Raises
        ------
        ValueError
            If `depth` is less than 3.
        """
        if depth < 3:
            raise ValueError(
                f"Invalid depth value: {depth}. Must be greater than or equal to 3."
            )

        self.device = device
        self.model = model.to(device)
        self.depth = depth
        self.n_iterations = n_iterations

        self.apta_words, self.prot_words = self._init_words(prot_words)

    def _init_words(
        self,
        prot_words: dict[str, float],
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Initialize aptamer and protein word vocabularies.

        For aptamers, creates a mapping between all possible 3-mer RNA subsequences and
        integer indices. For proteins, load protein words mapped to their frequency,
        filter out those with below-average frequency, and assign unique integer IDs.

        Parameters
        ----------
        prot_words : dict[str, float]
            A dictionary containing protein 3-mer subsequences and their frequencies.

        Returns
        -------
        tuple[dict[str, int], dict[str, int]]
            A tuple of dictionaries mapping aptamer 3-mer subsequences to unique
            indices and protein words to their frequencies, respectively.
        """
        # generate all possible RNA triplets (5^3 -> 125 total)
        apta_words = generate_nplets(letters=["A", "C", "G", "U", "N"], repeat=3)

        # filter out protein words with below average frequency and assign unique
        # integer IDs
        prot_words = filter_words(prot_words)

        return (apta_words, prot_words)

    def _init_aptamer_experiment(self, target: str) -> AptamerEvalAptaTrans:
        """Initialize the aptamer recommendation experiment."""
        experiment = AptamerEvalAptaTrans(
            target=target,
            model=self.model,
            device=self.device,
            prot_words=self.prot_words,
        )
        return experiment

    def get_interaction_map(self, candidate: str, target: str) -> Tensor:
        # TODO: to make the interaction map ready for plotting (at least if we were to
        # follow the original paper), there are additional steps. Need to decide if put
        # it here or elsewhere (e.g., in plotting code). For now, TBD.
        # Personally, I would leave this as is, to provide an "untouched" interaction
        # map.
        """Generate the aptamer-protein interaction map.

        Parameters
        ----------
        candidate : str
            The candidate aptamer sequence.
        target : str
            The target protein sequence.

        Returns
        -------
        Tensor
            A tensor containing the interaction map, of shape (batch_size, 1,
            seq_len_apta, seq_len_prot).
        """
        experiment = self._init_aptamer_experiment(target)
        return experiment.evaluate(candidate, return_interaction_map=True)

    def predict(self, candidate: str, target: str) -> Tensor:
        """Predict aptamer-protein interaction (API) score for a given target protein.

        This methods initializes a new aptamer experiment for the given aptamer
        candidate and target protein. Finally, it predict the interaction score using
        the AptaTrans' deep neural network.

        Parameters
        ----------
        candidate : str
            The candidate aptamer sequence.
        target : str
            The target protein sequence.

        Returns
        -------
        Tensor
            A tensor containing the predicted interaction score.
        """
        experiment = self._init_aptamer_experiment(target)
        return experiment.evaluate(candidate)

    @torch.no_grad()
    def recommend(
        self,
        target: str,
        n_candidates: int = 10,
        max_attempts: int | None = None,
        max_stalled: int | None = None,
        verbose: bool = True,
    ) -> set[tuple[str, str, float]]:
        """Recommend aptamer candidates for a given target protein.

        The Monte Carlo Tree Search (MCTS) algorithm is used to generate candidate
        aptamers. Then, AptaTrans' deep neural network is used as a scoring function to
        evaluate the candidates, inside the Aptamer() experiment. The process stops when
        `n_candidates` unique candidates are generated, `max_stalled` consecutive runs
        return a duplicate, or `max_attempts` MCTS runs have been exhausted.

        Parameters
        ----------
        target : str
            The target protein sequence.
        n_candidates : int, optional, default=10
            The number of candidate aptamers to generate.
        max_attempts : int or None, optional, default=None
            Maximum number of MCTS runs before stopping. Prevents an infinite loop
            when the search space is degenerate and MCTS keeps returning duplicate
            candidates.
            If None, defaults to ``max(100, 10 * n_candidates)``. If the limit is
            reached before collecting ``n_candidates`` unique candidates, a
            ``UserWarning`` is issued and the partial results collected so far are
            returned.
        max_stalled : int or None, optional, default=None
            Maximum number of consecutive MCTS runs that may return an already seen
            candidate before stopping. The counter resets whenever a new unique
            candidate is found. This stops a degenerate search early, instead of running
            every one of the ``max_attempts`` runs, each of which is expensive. If None,
            defaults to ``max(10, 3 * n_candidates)``. Reaching this limit warns and
            returns partial results, as ``max_attempts`` does.
        verbose : bool, optional, default=True
            If True, enables print statements for debugging and progress tracking.

        Returns
        -------
        set[tuple[str, str, float]]
            A set of tuples containing reconstructed and unrecontructed candidate
            aptamer sequence, and the corresponding score.
        """
        if max_attempts is None:
            max_attempts = max(100, 10 * n_candidates)
        if max_stalled is None:
            max_stalled = max(10, 3 * n_candidates)

        experiment = self._init_aptamer_experiment(target)

        # initialize MCTS with the experiment
        mcts = MCTS(
            experiment=experiment,
            depth=self.depth,
            n_iterations=self.n_iterations,
        )

        # generate aptamer candidates
        candidates = {}
        attempts = 0
        stalled = 0
        while len(candidates) < n_candidates and attempts < max_attempts:
            result = mcts.run(verbose=verbose)
            candidate, sequence, score = tuple(result.values())
            attempts += 1
            if candidate not in candidates:
                candidates[candidate] = (candidate, sequence, score.item())
                stalled = 0
            else:
                stalled += 1
                if stalled >= max_stalled:
                    break

        if len(candidates) < n_candidates:
            if stalled >= max_stalled:
                reason = f"max_stalled={max_stalled} consecutive duplicate candidates"
            else:
                reason = f"max_attempts={max_attempts} MCTS runs"
            warnings.warn(
                f"recommend() stopped after {reason}, before collecting "
                f"{n_candidates} unique candidates. "
                f"Returning {len(candidates)} candidate(s). "
                "Consider increasing max_attempts, max_stalled or n_iterations.",
                UserWarning,
                stacklevel=2,
            )

        if verbose:
            for candidate, sequence, score in candidates.values():
                logger.info(
                    "Candidate: %s, Sequence: %s, Score: %.4f",
                    candidate,
                    sequence,
                    score,
                )

        return set(candidates.values())
