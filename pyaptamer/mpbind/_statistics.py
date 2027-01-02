"""Statistical helpers for MPBind."""

__author__ = ["RaffaelKrug"]
__all__ = ["fisher_p", "fisher_z", "spearman_p", "spearman_z", "z_from_p"]

from math import isnan, sqrt
from operator import index
from warnings import catch_warnings, simplefilter

from scipy.stats import fisher_exact, norm, spearmanr
from scipy.stats import t as t_dist

_CLIP = 8.0
_CLIP_THRESHOLD = 1e-15


def z_from_p(p: float) -> float:
    """Convert a right-tail p-value into a Z score.

    Parameters
    ----------
    p : float
        Probability of observing a result at least as extreme as the one seen,
        under the null hypothesis. Must be between 0 and 1.

    Returns
    -------
    float
        The upper-tail standard normal quantile. Values below ``1e-15`` are
        capped at ``8.0`` and values above ``1 - 1e-15`` at ``-8.0``

    Raises
    ------
    ValueError
        If ``p`` is not a finite number between 0 and 1.

    Examples
    --------
    >>> from pyaptamer.mpbind import z_from_p
    >>> round(z_from_p(0.02275013194817921), 6)
    2.0
    >>> z_from_p(1e-16)
    8.0
    >>> z_from_p(1.0)
    -8.0
    """
    p = float(p)
    if isnan(p):
        raise ValueError("p is not a number (NaN).")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be between 0 and 1, got {p!r}.")

    if p < _CLIP_THRESHOLD:
        return _CLIP
    if p > 1.0 - _CLIP_THRESHOLD:
        return -_CLIP
    return float(norm.isf(p))


def fisher_p(a: int, b: int, c: int, d: int) -> float:
    """Compute the right-tail p-value of a 2x2 Fisher exact test.

    The table is ``[[a, b], [c, d]]``. In MPBind, ``a`` and ``c`` count
    sequences with a motif in the last SELEX round and in the control round;
    ``b`` and ``d`` count the remaining sequences. The test is one-sided: it
    asks whether the motif is more frequent in the last round.

    Parameters
    ----------
    a, b, c, d : int
        Non-negative cell counts of the 2x2 table.

    Returns
    -------
    float
        Probability of a result at least as extreme in the first group,
        under the null hypothesis.

    Raises
    ------
    ValueError
        If any count is not a non-negative integer.

    Examples
    --------
    Four motif sequences in five reads of the last round, none in five reads
    of the control, give ``p = 1 / 42``:

    >>> from pyaptamer.mpbind import fisher_p
    >>> round(fisher_p(4, 1, 0, 5), 6)
    0.02381
    >>> fisher_p(0, 10, 0, 10)
    1.0
    """
    try:
        counts = [index(value) for value in (a, b, c, d)]
    except TypeError as exc:
        raise ValueError("counts must be non-negative integers") from exc
    if any(value < 0 for value in counts):
        raise ValueError("counts must be non-negative integers")

    a, b, c, d = counts

    # Both groups lack the motif: no enrichment, p = 1 even for empty tables.
    if a == 0 and c == 0:
        return 1.0

    return float(fisher_exact([[a, b], [c, d]], alternative="greater")[1])


def fisher_z(a: int, b: int, c: int, d: int) -> float:
    """Score a 2x2 Fisher exact test as a Z score.

    This is ``z_from_p(fisher_p(a, b, c, d))``. It is kept as a convenience
    wrapper for the MPBind pipeline.

    Examples
    --------
    >>> from pyaptamer.mpbind import fisher_z
    >>> round(fisher_z(4, 1, 0, 5), 3)
    1.981
    >>> fisher_z(0, 10, 0, 10)
    -8.0
    """
    return z_from_p(fisher_p(a, b, c, d))


def spearman_p(x, y) -> float:
    """Compute the right-tail p-value of a one-sided Spearman trend.

    A non-positive rank correlation counts as no evidence for a rising trend,
    so it gives ``1``. Otherwise the p-value comes from the t approximation
    with ``n - 2`` degrees of freedom, as in the Java version of MPBind. A
    perfect rise gives ``0``, and with exactly two rounds the trend is exact:
    a rising pair gives ``0`` and any other pair ``1``. An NA correlation,
    for example from a constant series, gives ``1``.

    Parameters
    ----------
    x, y : sequence of float
        Values ordered by SELEX round. Both sequences must have equal length.

    Returns
    -------
    float
        Right-tail p-value for a positive trend.

    Raises
    ------
    ValueError
        If ``x`` and ``y`` have different lengths.

    Examples
    --------
    >>> from pyaptamer.mpbind import spearman_p
    >>> round(spearman_p([0, 1, 2, 3, 4], [0, 1, 2, 4, 3]), 6)
    0.018693
    >>> spearman_p([0, 1, 2, 3, 4], [4, 2, 3, 1, 0])
    1.0
    >>> spearman_p([0, 1, 2, 3], [1, 1, 1, 1])
    1.0
    """
    if len(x) != len(y):
        raise ValueError(f"x and y must have equal length, got {len(x)} and {len(y)}.")
    if len(x) < 2:
        return 1.0
    if len(x) == 2:
        rising = (x[1] - x[0]) * (y[1] - y[0])
        return 0.0 if rising > 0 else 1.0

    with catch_warnings():
        simplefilter("ignore")
        rho = float(spearmanr(x, y).statistic)

    if isnan(rho) or rho <= 0.0:
        return 1.0
    if rho >= 1.0:
        return 0.0

    n = len(x)
    t_value = rho * sqrt((n - 2) / (1.0 - rho * rho))
    return float(t_dist.sf(t_value, n - 2))


def spearman_z(x, y) -> float:
    """Score a one-sided Spearman trend as a Z score.

    This is ``z_from_p(spearman_p(x, y))``. It is kept as a convenience wrapper
    for the MPBind pipeline.

    Examples
    --------
    >>> from pyaptamer.mpbind import spearman_z
    >>> round(spearman_z([0, 1, 2, 3, 4], [0, 1, 2, 4, 3]), 3)
    2.082
    >>> spearman_z([0, 1, 2, 3, 4], [4, 2, 3, 1, 0])
    -8.0
    >>> spearman_z([0, 1, 2, 3], [1, 1, 1, 1])
    -8.0
    """
    return z_from_p(spearman_p(x, y))
