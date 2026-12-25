"""Construct depletion-radius catalogues from periodic halo samples."""

from operator import index

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["build"]


def build(position, mass, radius, boxsize, *, rid_factor=2.0, chunk_size=None):
    """Return retained indices, removed indices and final hosts in input order.

    position is (N, 3), mass and radius are (N,). Supply virial masses
    in Msun/h and comoving coordinates, virial radii and cubic box side
    in Mpc/h. All input rows participate, including removed neighbours.
    chunk_size limits the number of query points per tree lookup.
    """
    pos, mass, radius = map(np.asarray, (position, mass, radius))
    n = mass.size
    if pos.shape != (n, 3) or mass.shape != (n,) or radius.shape != (n,):
        raise ValueError("Expected position (N, 3), mass (N,) and radius (N,)")
    for name, arr in (("position", pos), ("mass", mass), ("radius", radius)):
        if arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
            raise ValueError(f"{name} must contain finite real numbers")
    if np.any(radius < 0) or np.any(mass < 0):
        raise ValueError("Mass and radius must be nonnegative")
    boxsize, rid_factor = float(boxsize), float(rid_factor)
    if not (np.isfinite(boxsize) and boxsize > 0 and
            np.isfinite(rid_factor) and rid_factor > 0):
        raise ValueError("boxsize and rid_factor must be positive and finite")
    step = 16384 if chunk_size is None else index(chunk_size)
    if step < 1:
        raise ValueError("chunk_size must be positive")
    host = np.arange(n)
    if n:
        pos = np.mod(pos, boxsize)
        # A float32 wrap near zero can round up to the box boundary.
        pos[pos == boxsize] = 0
        if radius.dtype.kind in "iu":
            radius = radius.astype(float)
        tree = cKDTree(pos, boxsize=boxsize)
        eps = max((0.01 * radius.min())**2, 1e-6)
        largest = radius.max()
        for start in range(0, n, step):
            stop = min(start + step, n)
            _assign(tree, pos, mass, radius, boxsize, rid_factor, eps,
                    largest, host, start, stop)

    keep = host == np.arange(n)
    # Strictly increasing mass along every edge excludes cycles.
    while not keep[host].all():
        host = host[host]
    return dict(host_catalog=np.flatnonzero(keep),
                removal_catalog=np.flatnonzero(~keep), host_of=host,
                host_mask=keep, rid_factor=rid_factor)


def _assign(tree, pos, mass, radius, side, factor, eps, largest, host, start, stop):
    """Find direct parents using all neighbours, independent of chunk order."""
    reach = factor * (radius[start:stop] + largest)
    neighbours = tree.query_ball_point(pos[start:stop], reach, return_sorted=True)
    counts = np.fromiter(map(len, neighbours), dtype=np.intp, count=stop-start)
    i = np.repeat(np.arange(start, stop), counts)
    j = np.concatenate(neighbours)
    bigger = mass[j] > mass[i]
    i, j = i[bigger], j[bigger]
    if not i.size:
        return
    delta = pos[i] - pos[j]
    delta -= np.round(delta / side) * side
    dist = np.linalg.norm(delta, axis=1)
    overlap = dist < factor * (radius[i] + radius[j])
    i, j = i[overlap], j[overlap]
    if not i.size:
        return
    strength = mass[j] / (dist[overlap]**2 + eps)
    # Query pairs are grouped by i and sorted by j. Take the first maximum.
    starts = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    maxima = np.maximum.reduceat(strength, starts)
    winners = strength == np.repeat(maxima, np.diff(np.r_[starts, len(i)]))
    best = np.minimum.reduceat(np.where(winners, j, len(host)), starts)
    host[i[starts]] = best
