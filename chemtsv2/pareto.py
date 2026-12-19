"""Maximization-only Pareto primitives for an isolated PMMG-inspired search."""
import numpy as np


def normalize_pic50(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite objective')
    # Fixed, strictly increasing transform; independent of generated population.
    return 1.0 / (1.0 + np.exp(-np.clip(values - 6.0, -700, 700)))


class ParetoFeedback(float):
    """Float is a CSV/logging diagnostic only; tree decisions use objectives."""
    def __new__(cls, objectives):
        vector = np.asarray(objectives, dtype=float)
        obj = super().__new__(cls, float(vector.mean()))
        obj.objectives = vector.copy()
        return obj

    def __mul__(self, scale):
        return type(self)(self.objectives * scale)

    __rmul__ = __mul__

    def __reduce__(self):
        return type(self), (self.objectives,)


def front_indices(values):
    """Strict Pareto dominance: >= in all dimensions and > in at least one.

    Equal vectors remain non-dominated. Positive infinity supports unvisited UCB.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or np.isnan(values).any():
        raise ValueError('Expected a matrix without NaNs')
    if len(values) == 0:
        return np.array([], dtype=int)
    if values.shape[1] == 2:
        order = np.lexsort((-values[:, 1], -values[:, 0]))
        result = []
        best_y, best_x = -np.inf, None
        for idx in order:
            x, y = values[idx]
            if best_x is None or y > best_y or (y == best_y and x == best_x):
                result.append(idx)
                if y > best_y or best_x is None:
                    best_y, best_x = y, x
        return np.sort(np.asarray(result, dtype=int))
    keep = []
    for i, row in enumerate(values):
        if keep:
            archive = values[keep]
            if np.any(np.all(archive >= row, axis=1) & np.any(archive > row, axis=1)):
                continue
            dominated = np.all(row >= archive, axis=1) & np.any(row > archive, axis=1)
            keep = [idx for idx, drop in zip(keep, dominated) if not drop]
        keep.append(i)
    return np.asarray(keep, dtype=int)


def ranks_and_crowding(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Ranking requires finite objective values')
    ranks = np.zeros(len(values), dtype=int)
    distances = np.zeros(len(values), dtype=float)
    remaining = np.arange(len(values))
    rank = 0
    while len(remaining):
        indices = remaining[front_indices(values[remaining])]
        ranks[indices] = rank
        for dimension in range(values.shape[1]):
            ordered = indices[np.argsort(values[indices, dimension], kind='stable')]
            span = values[ordered[-1], dimension] - values[ordered[0], dimension]
            if span == 0:
                continue
            distances[ordered[[0, -1]]] = np.inf
            if len(ordered) > 2:
                distances[ordered[1:-1]] += (values[ordered[2:], dimension] - values[ordered[:-2], dimension]) / span
        remaining = remaining[~np.isin(remaining, indices)]
        rank += 1
    return ranks, distances


def hypervolume_2d(values, reference=(0.0, 0.0)):
    points = np.asarray(values, dtype=float).reshape(-1, 2)
    reference = np.asarray(reference)
    points = points[np.all(points > reference, axis=1)]
    if not len(points):
        return 0.0
    points = points[front_indices(points)]
    points = points[np.argsort(points[:, 0])]
    area, previous = 0.0, reference[0]
    for x, y in points:
        area += (x - previous) * (y - reference[1])
        previous = x
    return float(area)


def hypervolume_estimate(values, power=13, seed=20260826):
    """Fixed scrambled Sobol estimate on [0,1]^d; never report as exact HV."""
    from scipy.stats import qmc
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Hypervolume estimator requires finite unit-cube objectives')
    samples = qmc.Sobol(d=values.shape[1], scramble=True, seed=seed).random_base2(power)
    covered = np.zeros(len(samples), dtype=bool)
    for start in range(0, len(values), 32):
        covered |= np.any(np.all(values[start:start+32, None, :] >= samples[None, :, :], axis=2), axis=0)
    return float(covered.mean())
