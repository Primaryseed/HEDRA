"""
HEDRA.utils
-----------
General-purpose utility functions used across the HEDRA framework.

Contents
--------
Binning utilities
    BinToMid(bin_bou, log=False)   : bin boundaries -> bin centres
    MidToBin(bin_mid, log=False)   : bin centres -> bin boundaries

Array search
    find_closest_index_value(x, xs): find index and value closest to x

Numerical differentiation
    derivative_from_samples(x, xs, fs): derivative of f at x given samples
"""

import numpy as np
from scipy.interpolate import lagrange


# ════════════════════════════════════════════════════════════════════════════
# Binning utilities
# ════════════════════════════════════════════════════════════════════════════

def BinToMid(bin_bou: np.ndarray, log: bool = False) -> np.ndarray:
    """
    Convert bin boundaries to bin centres.

    Parameters
    ----------
    bin_bou : array-like, shape (N+1,)
        Bin boundary values.
    log : bool, optional (default False)
        False -> arithmetic midpoint:  mid = (b[i] + b[i+1]) / 2
        True  -> geometric midpoint:   mid = sqrt(b[i] * b[i+1])
                 Equivalent to the arithmetic midpoint in log10 space,
                 appropriate for logarithmically spaced bins.

    Returns
    -------
    bin_mid : ndarray, shape (N,)
        Bin centre values.
    """
    bin_bou = np.asarray(bin_bou, dtype=float)
    if log:
        log_bou = np.log10(bin_bou)
        return 10.0 ** (0.5 * (log_bou[:-1] + log_bou[1:]))
    else:
        return 0.5 * (bin_bou[:-1] + bin_bou[1:])


def MidToBin(bin_mid: np.ndarray, log: bool = False) -> np.ndarray:
    """
    Convert bin centres to bin boundaries.

    The first and last boundaries are extrapolated by assuming the same
    spacing as the first and last bin interval respectively.

    .. note::
        This function assumes **uniformly spaced** bin centres (arithmetic
        spacing when ``log=False``, geometric spacing when ``log=True``).
        For non-uniform grids the extrapolated boundaries will be incorrect.

    Parameters
    ----------
    bin_mid : array-like, shape (N,)
        Bin centre values.
    log : bool, optional (default False)
        False -> treat centres as arithmetically spaced.
        True  -> treat centres as geometrically spaced (operates in
                 log10 space internally).

    Returns
    -------
    bin_bou : ndarray, shape (N+1,)
        Bin boundary values.
    """
    bin_mid = np.asarray(bin_mid, dtype=float)

    if log:
        # Work in log10 space, then transform back
        return 10.0 ** MidToBin(np.log10(bin_mid), log=False)

    n = len(bin_mid)
    bin_bou = np.empty(n + 1, dtype=float)
    half_step = 0.5 * np.diff(bin_mid)              # shape (N-1,)

    bin_bou[1:-1] = bin_mid[:-1] + half_step        # interior boundaries
    bin_bou[0]    = bin_mid[0]   - half_step[0]     # left extrapolation
    bin_bou[-1]   = bin_mid[-1]  + half_step[-1]    # right extrapolation

    return bin_bou


# ════════════════════════════════════════════════════════════════════════════
# Array search
# ════════════════════════════════════════════════════════════════════════════

def find_closest_index_value(x: float, xs: np.ndarray) -> tuple:
    """
    Find the index and value of the element in ``xs`` closest to ``x``.

    Parameters
    ----------
    x : float
        Query value.
    xs : array-like
        1-D array to search.

    Returns
    -------
    idx : int
        Index of the closest element.
    value : float
        Value of ``xs[idx]``.
    """
    xs  = np.asarray(xs, dtype=float)
    idx = int(np.abs(xs - x).argmin())
    return idx, xs[idx]


# ════════════════════════════════════════════════════════════════════════════
# Numerical differentiation
# ════════════════════════════════════════════════════════════════════════════

def derivative_from_samples(x: float, xs: np.ndarray, fs: np.ndarray) -> float:
    """
    Estimate the derivative of a sampled function f at a point x.

    Uses a three-point Lagrange interpolating polynomial built from the
    samples nearest to x, then evaluates the analytical derivative of that
    polynomial at x.

    The three points are selected as follows:
    - Interior point : the nearest sample and its two immediate neighbours.
    - Left boundary  : the first three samples.
    - Right boundary : the last three samples.

    Parameters
    ----------
    x : float
        Point at which to evaluate the derivative.
    xs : array-like, shape (N,)
        Sample locations.  Need not be uniformly spaced, but should be
        sorted in ascending order.
    fs : array-like, shape (N,)
        Function values at the sample locations.

    Returns
    -------
    dfdx : float
        Estimated derivative f'(x).

    Notes
    -----
    Accuracy is O(h^2) for a uniform grid with spacing h.  For higher
    accuracy on a fixed sample grid, consider using
    ``scipy.interpolate.CubicSpline`` and caching the spline object when
    querying multiple points with the same (xs, fs).
    """
    xs = np.asarray(xs, dtype=float)
    fs = np.asarray(fs, dtype=float)
    n  = len(xs)

    ix, _ = find_closest_index_value(x, xs)

    # Select three-point stencil, clamped to array bounds
    if ix == 0:
        imin, imax = 0, 2
    elif ix == n - 1:
        imin, imax = n - 3, n - 1
    else:
        imin, imax = ix - 1, ix + 1

    poly = lagrange(xs[imin:imax + 1], fs[imin:imax + 1])
    return float(poly.deriv()(x))