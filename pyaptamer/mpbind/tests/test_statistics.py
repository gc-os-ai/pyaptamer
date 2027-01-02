"""Tests for the MPBind statistics helpers."""

__author__ = ["RaffaelKrug"]

import pytest

from pyaptamer.mpbind._statistics import (
    fisher_p,
    fisher_z,
    spearman_p,
    spearman_z,
    z_from_p,
)


def test_z_from_p_uses_the_upper_tail():
    """A right-tail probability of 2.275 % is a Z score of 2."""
    assert z_from_p(0.02275013194817921) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (1e-16, 8.0),
        (1.0, -8.0),
    ],
)
def test_z_from_p_clips_extreme_probabilities(p, expected):
    """MPBind caps extreme Z scores at plus or minus eight."""
    assert z_from_p(p) == expected


def test_z_from_p_rejects_nan():
    """A missing probability must not silently become a score."""
    with pytest.raises(ValueError, match="not a number"):
        z_from_p(float("nan"))


@pytest.mark.parametrize("p", [-0.1, 1.1])
def test_z_from_p_rejects_probabilities_outside_unit_interval(p):
    """A probability outside [0, 1] is a programming error, not an edge case."""
    with pytest.raises(ValueError, match="between 0 and 1"):
        z_from_p(p)


def test_fisher_p_matches_right_tail_example():
    """Four motif sequences in the last round give p = 1 / 42."""
    assert fisher_p(4, 1, 0, 5) == pytest.approx(1 / 42)


def test_fisher_p_without_motif_in_either_round():
    """No motif anywhere gives p = 1."""
    assert fisher_p(0, 10, 0, 10) == 1.0


def test_fisher_z_matches_right_tail_example():
    """Four motif sequences in five reads score above zero in the last round.

    With four successes in the last round and none in the control, the table
    is [[4, 1], [0, 5]]. Its right-tail probability is
    C(4, 4) * C(6, 1) / C(10, 5) = 1 / 42, so Z is about 1.98.
    """
    assert fisher_z(4, 1, 0, 5) == pytest.approx(1.9807523966472789)


def test_fisher_z_without_motif_in_either_round():
    """No motif anywhere gives p = 1 and therefore the negative cap."""
    assert fisher_z(0, 10, 0, 10) == -8.0


def test_fisher_z_clips_strong_enrichment():
    """A very small right-tail probability gives the positive cap."""
    assert fisher_z(30, 0, 0, 30) == 8.0


@pytest.mark.parametrize(
    "counts",
    [
        (-1, 1, 1, 1),
        (1, -1, 1, 1),
        (1, 1, -1, 1),
        (1, 1, 1, -1),
        (1.5, 1, 1, 1),
    ],
)
def test_fisher_helpers_reject_invalid_counts(counts):
    """Counts must be non-negative integers for both p and Z helpers."""
    with pytest.raises(ValueError, match="non-negative integers"):
        fisher_p(*counts)
    with pytest.raises(ValueError, match="non-negative integers"):
        fisher_z(*counts)


def test_spearman_z_uses_the_right_tail():
    """A moderate positive trend gives a positive Z from the greater p-value."""
    x = [0, 1, 2, 3, 4]
    y = [0, 1, 2, 4, 3]
    assert spearman_z(x, y) == pytest.approx(2.081522864880448)


def test_spearman_z_perfect_increasing_trend():
    """A perfect increase gives p = 0 and therefore the positive cap."""
    assert spearman_z([0, 1, 2, 3], [0, 1, 2, 3]) == 8.0


def test_spearman_z_perfect_decreasing_trend():
    """A perfect decrease gives p = 1 and therefore the negative cap."""
    assert spearman_z([0, 1, 2, 3], [3, 2, 1, 0]) == -8.0


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        ([0, 1, 2, 3], [1, 1, 1, 1], -8.0),  # constant series -> NaN correlation
        ([0, 1, 2, 3, 4], [4, 2, 3, 1, 0], -8.0),  # slightly falling
        ([0, 1], [0, 1], 8.0),  # two rounds: exact, rising
        ([0, 1], [1, 0], -8.0),  # two rounds: exact, falling
    ],
)
def test_spearman_z_treats_a_non_positive_trend_as_the_floor(x, y, expected):
    """As in the Java version, only a rising trend scores above the floor."""
    assert spearman_z(x, y) == expected


def test_spearman_p_matches_right_tail():
    """The p-value comes from the one-sided Spearman/t approximation."""
    x = [0, 1, 2, 3, 4]
    y = [0, 1, 2, 4, 3]
    assert spearman_p(x, y) == pytest.approx(0.01869303673424937)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        ([0, 1, 2, 3], [1, 1, 1, 1], 1.0),  # constant series -> NaN correlation
        ([0, 1, 2, 3, 4], [4, 2, 3, 1, 0], 1.0),  # slightly falling
        ([0, 1, 2, 3], [3, 2, 1, 0], 1.0),  # perfectly falling
        ([0, 1], [0, 1], 0.0),  # two rounds: exact, rising
        ([0, 1], [1, 0], 1.0),  # two rounds: exact, falling
    ],
)
def test_spearman_p_treats_a_non_positive_trend_as_one(x, y, expected):
    """As in the Java version, only a rising trend has a p-value below one."""
    assert spearman_p(x, y) == expected


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([0, 1], [1, 2, 0]),  # two rounds, y longer
        ([0, 1], [5]),  # two rounds, y shorter
        ([0], [1, 2, 3]),  # one round
        ([], [1]),  # no rounds
        ([0, 1, 2], [1, 2]),  # t approximation path
    ],
)
def test_spearman_helpers_reject_unequal_lengths(x, y):
    """x and y must pair up round by round for both p and Z helpers."""
    with pytest.raises(ValueError, match="equal length"):
        spearman_p(x, y)
    with pytest.raises(ValueError, match="equal length"):
        spearman_z(x, y)
